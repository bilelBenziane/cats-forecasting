"""Runners of the four foundation models. Each follows the official GIFT-Eval notebook of its model.

Every runner has set_task(task) and predict(entry) -> array (9 quantile levels, horizon, variates). An entry is a dictionary
with "target" (values, or variates x values for a multivariate model), "start" (pandas Period) and "item_id".
The models need different versions of transformers, so give each one its own Python environment (see docs/foundation_models.md).
"""
import os
import random
import sys

import numpy as np

from cats import LEVELS


def _quantiles(forecast):
    return np.stack([np.asarray(forecast.quantile(q)) for q in LEVELS])[:, :, None]


class Chronos2:
    """amazon/chronos-2. The variates of one item are given together."""
    multivariate = True

    def __init__(self, checkpoint="amazon/chronos-2", device="cuda"):
        from chronos import BaseChronosPipeline
        self.pipe = BaseChronosPipeline.from_pretrained(checkpoint, device_map=device, torch_dtype="float32")

    def set_task(self, task):
        self.horizon = task.horizon

    def predict(self, entry):
        q, _ = self.pipe.predict_quantiles(inputs=[{"target": entry["target"]}], prediction_length=self.horizon, batch_size=1,
                                           quantile_levels=LEVELS, predict_batches_jointly=True)
        return q[0].permute(2, 1, 0).float().cpu().numpy()


class PatchTSTFM:
    """ibm-research/patchtst-fm-r1, with the predictor of the granite-tsfm branch patchtst-fm-gift.

    GRANITE_TSFM_SRC: folder of a clone of that branch.
    """
    multivariate = False

    def __init__(self, checkpoint="ibm-research/patchtst-fm-r1", device="cuda"):
        sys.path.append(os.path.join(os.environ["GRANITE_TSFM_SRC"], "notebooks/hfdemo/patchtst_fm"))
        from tsfm_public import PatchTSTFMForPrediction
        self.model = PatchTSTFMForPrediction.from_pretrained(checkpoint, device_map=device)

    def set_task(self, task):
        from patchtst_fm_predictor import PatchTSTFMEvalPredictor
        self.predictor = PatchTSTFMEvalPredictor(model=self.model, prediction_length=task.horizon, dataset_name=task.like,
                                                 quantile_levels=LEVELS)

    def predict(self, entry):
        return _quantiles(next(iter(self.predictor.predict([entry], batch_size=1))))


class Sundial:
    """thuml/sundial-base-128m: 100 sampled paths, at most 2,880 points of history, last-value imputation, seed 1.

    Adapted from the Sundial notebook of GIFT-Eval (Apache-2.0). Needs transformers 4.40.1.
    """
    multivariate = False
    CONTEXT, SAMPLES = 2880, 100

    def __init__(self, checkpoint="thuml/sundial-base-128m", device="cuda:0"):
        from transformers import AutoModelForCausalLM, set_seed
        set_seed(1)
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(checkpoint, trust_remote_code=True).to(device)

    def set_task(self, task):
        self.horizon = task.horizon

    def predict(self, entry):
        import torch
        from gluonts.model.forecast import SampleForecast
        from gluonts.transform import LastValueImputation
        x = np.asarray(entry["target"], dtype=np.float32)[-self.CONTEXT:]
        if np.isnan(x).any():
            x = LastValueImputation()(x)
        x = torch.tensor(np.asarray(x)[None]).to(self.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = self.model.generate(x, max_new_tokens=self.horizon, revin=True, num_samples=self.SAMPLES)
        return _quantiles(SampleForecast(samples=out.detach().cpu().numpy()[0], start_date=entry["start"] + len(entry["target"])))


class FlowState:
    """ibm-research/flowstate, revision r1.1, with the wrapper of the granite-tsfm branch gift-flowstate.

    FLOWSTATE_SRC: folder of a clone of that branch.
    """
    multivariate = False

    def __init__(self, checkpoint="ibm-research/flowstate", revision="r1.1", device="cuda"):
        sys.path.insert(0, os.environ["FLOWSTATE_SRC"])
        from notebooks.hfdemo.flowstate.gift_wrapper import FlowState_Gift_Wrapper
        from tsfm_public import FlowStateForPrediction
        self.cls, self.wrapper, self.checkpoint, self.revision, self.device = FlowStateForPrediction, FlowState_Gift_Wrapper, checkpoint, revision, device

    def set_task(self, task):
        import torch
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        model = self.cls.from_pretrained(self.checkpoint, revision=self.revision).to(self.device)
        model.config.min_context = 0
        model.config.device = self.device
        # the wrapper gives every quarterly frequency the same scale but misreads "Q-OCT" (ends in T) as minutes
        freq = "Q-DEC" if task.freq.startswith("Q-") else task.freq
        self.w = self.wrapper(model, task.horizon, n_ch=1, batch_size=1, f=freq, device=self.device, domain=task.domain, no_daily=task.no_daily)

    def predict(self, entry):
        try:
            return _quantiles(self.w.predict([entry])[0])
        except IndexError:
            # the wrapper fails on a history of one point: repeat its first value up to 10 points, as its own fill rule does
            y = np.asarray(entry["target"], dtype=np.float32)
            y = y[~np.isnan(y)]
            y = y if len(y) else np.zeros(1, np.float32)
            y = np.concatenate([np.full(max(10 - len(y), 0), y[0]), y]).astype(np.float32)
            return _quantiles(self.w.predict([dict(entry, target=y)])[0])


class StandIn:
    """Stand-ins for the four models, without a GPU: seasonal naive, drift, mean and last value with an error band.

    Only for the demo and the tests. They let every command run on a laptop in seconds.
    """
    multivariate = False

    def __init__(self, kind):
        self.kind = kind

    def set_task(self, task):
        self.horizon, self.season = task.horizon, task.season

    def predict(self, entry):
        y = np.asarray(entry["target"], dtype=float)
        y = y[~np.isnan(y)][-512:]
        y = y if len(y) else np.zeros(1)
        H, m, step = self.horizon, self.season, np.arange(1, self.horizon + 1)
        last = np.full(H, y[-1])
        point = {"chronos2": np.resize(y[-m:], H) if len(y) >= m else last,
                 "patchtst_fm": np.full(H, y[-min(len(y), max(m, 8)):].mean()),
                 "sundial": last,
                 "flowstate": last + step * (y[-1] - y[0]) / max(len(y) - 1, 1)}[self.kind]
        band = np.abs(np.diff(y)).mean() if len(y) > 1 else 1.0
        z = np.array([-1.28, -0.84, -0.52, -0.25, 0.0, 0.25, 0.52, 0.84, 1.28])
        return (point[None] + z[:, None] * band)[:, :, None]


RUNNERS = {"chronos2": Chronos2, "patchtst_fm": PatchTSTFM, "sundial": Sundial, "flowstate": FlowState}
