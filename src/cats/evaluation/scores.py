"""Collect scores per configuration and turn them into the numbers of the paper."""
from collections import defaultdict

import numpy as np
import pandas as pd

from cats.evaluation import metrics


def config_sums(mase, ql, abs_y, n_obs):
    """Sums of one configuration: weighted MASE, observations, quantile loss, |y|."""
    a, b = np.isfinite(mase), np.isfinite(ql)
    return np.array([(mase[a] * n_obs[a]).sum(), n_obs[a].sum(), ql[b].sum(), abs_y[b].sum()], dtype=float)


def geometric_mean_ratio(scores, reference):
    """Geometric mean over configurations of score / reference."""
    return float(np.exp(np.mean(np.log(np.asarray(scores, float) / np.asarray(reference, float)))))


class Scoreboard:
    """One row per method and configuration, with accuracy, model runs and times.

    add() takes either weights W over the models or a finished quantile forecast F.
    """

    def __init__(self):
        self._sums = defaultdict(lambda: np.zeros(4))
        self._cost = defaultdict(lambda: np.zeros(5))   # windows, model runs, model ms, characteristics ms, selection ms

    def add(self, method, fset, W=None, F=None, valid=None, runs=None, char_ms=0.0, select_ms=0.0, extra_model_ms=0.0):
        if F is None:
            r = metrics.score_weights(W, fset.Q, fset.finite, fset.Y, fset.scale)
        else:
            r = metrics.score_forecast(F, fset.finite.all(1) if valid is None else valid, fset.Y, fset.scale)
        self._sums[(method, fset.config)] += config_sums(*r)
        runs = (W > 0) if runs is None else runs
        n = len(fset)
        self._cost[(method, fset.config)] += [n, runs.sum(), (runs * fset.ms).sum() + extra_model_ms, char_ms * n, select_ms * n]

    def per_config(self):
        rows = []
        for (method, config), s in self._sums.items():
            c = self._cost[(method, config)]
            rows.append(dict(method=method, config=config, mase=s[0] / s[1] if s[1] else np.nan, crps=s[2] / s[3] if s[3] else np.nan,
                             windows=int(c[0]), model_runs=c[1], model_ms=c[2], char_ms=c[3], select_ms=c[4]))
        return pd.DataFrame(rows)


def summary(per_config, reference):
    """Table with one row per method. reference: DataFrame indexed by configuration with columns mase and crps."""
    rows = []
    for method, g in per_config.groupby("method", sort=False):
        ref = reference.loc[g.config]
        n = g.windows.sum()
        rows.append(dict(method=method, mase=geometric_mean_ratio(g.mase, ref.mase), crps=geometric_mean_ratio(g.crps, ref.crps),
                         models_per_window=g.model_runs.sum() / n, characteristics_ms=g.char_ms.sum() / n,
                         selection_ms=g.select_ms.sum() / n, inference_ms=g.model_ms.sum() / n,
                         total_ms=(g.char_ms.sum() + g.select_ms.sum() + g.model_ms.sum()) / n, windows=int(n), configs=len(g)))
    return pd.DataFrame(rows).set_index("method")
