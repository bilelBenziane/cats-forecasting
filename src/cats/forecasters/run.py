"""Run one foundation model on the windows of a benchmark and store its forecasts.

One file per configuration in forecasts/<benchmark>/<split>/<model>/: one row per window with the keys, the 9 x H quantile
forecast (column q), the MASE, and the time of the window. Windows are forecast one at a time, so that the time of each
one is measured. Finished files are skipped, so a run can be stopped and started again.
"""
import logging
import time
from itertools import groupby

import numpy as np
import pandas as pd

from cats import MODELS, paths
from cats.benchmarks.synthetic import Synthetic
from cats.evaluation.metrics import model_mase, seasonal_error
from cats.forecasters.models import RUNNERS, StandIn

log = logging.getLogger("cats")


def _entry(task, windows):
    """Input of a model: one window, or the same window of all variates of an item."""
    w = windows[0]
    x = np.stack([v.context for v in windows]) if len(windows) > 1 else w.context
    return {"target": x.astype(np.float32), "start": pd.Period(w.start, freq=task.freq), "item_id": w.item_id}


def _sync(gpu):
    if gpu:
        import torch
        torch.cuda.synchronize()


def _rows(runner, task, group, gpu):
    entry = _entry(task, group)
    _sync(gpu)
    t0 = time.perf_counter()
    q = np.asarray(runner.predict(entry), dtype=np.float32)
    _sync(gpu)
    ms = (time.perf_counter() - t0) * 1000
    for v, w in enumerate(group):
        scale = np.array([seasonal_error(w.context, task.season)])
        qv = q[:, :, v]
        mase = model_mase(qv[None, None], np.array([[np.isfinite(qv).all()]]), w.label[None], scale)[0, 0]
        yield dict(item_id=w.item_id, variate=w.variate, window=w.window, origin=w.origin, mase=mase, n_obs=int((~np.isnan(w.label)).sum()),
                   scale=scale[0], inference_ms=ms, q=qv.ravel())


def _groups(benchmark, runner, windows):
    """Windows that go into the model together."""
    if not (benchmark.joint_variates and runner.multivariate):
        for w in windows:
            yield [w]
        return
    for _, item in groupby(windows, key=lambda w: w.item_id):
        by_window = {}
        for w in item:
            by_window.setdefault((w.window, w.origin), []).append(w)
        yield from by_window.values()


def _run(todo, runner, gpu, benchmark):
    """todo: iterable of (output file, list of (task, windows))."""
    import contextlib
    guard = contextlib.nullcontext
    if gpu:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA GPU found; the foundation models need one (use --stand-in to try the commands without)")
        torch.set_num_threads(1)
        guard = torch.inference_mode
    current = None
    for out, blocks in todo:
        t0, rows = time.time(), []
        with guard():
            for task, windows in blocks:
                if task != current:
                    runner.set_task(task)
                    current = task
                for group in _groups(benchmark, runner, windows):
                    rows += _rows(runner, task, group, gpu)
        d = pd.DataFrame(rows, columns=["item_id", "variate", "window", "origin", "mase", "n_obs", "scale", "inference_ms", "q"])
        paths.write_parquet(d, out)
        log.info("%s: %d windows, %.1f ms per window (%.0f s)", out.stem, len(d), d.inference_ms.mean() if len(d) else 0.0, time.time() - t0)


def forecast(benchmark, model, split="test", configs=None, stand_in=False, overwrite=False):
    """Store the forecasts of one model on one split of a benchmark (for synthetic series, on every series)."""
    if model not in MODELS:
        raise ValueError(f"unknown model {model}; choose from {MODELS}")
    configs = [c for c in configs or benchmark.present() if overwrite or not benchmark.forecast_file(model, c, split).exists()]
    if not configs:
        log.info("%s: nothing to do", model)
        return
    runner = StandIn(model) if stand_in else RUNNERS[model]()
    if isinstance(benchmark, Synthetic):
        todo = ((benchmark.forecast_file(model, c), _by_task(benchmark, c)) for c in configs)
    else:
        todo = ((benchmark.forecast_file(model, c, split), [(benchmark.task(c), benchmark.windows(c, split))]) for c in configs)
    _run(todo, runner, not stand_in, benchmark)


def _by_task(synthetic, chunk):
    """Windows of a file grouped by task, because some models are slow to switch."""
    blocks = {}
    for task, w in synthetic.windows_with_task(chunk):
        blocks.setdefault(task.name, (task, []))[1].append(w)
    return list(blocks.values())
