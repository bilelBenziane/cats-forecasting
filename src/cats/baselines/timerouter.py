"""TimeRouter: the released router (huggingface.co/nkh/timerouter-v1) applied to our stored forecasts.

For each test window, the router reads the last 4,096 values of the history, the forecasts of the four models and their
error on the previous window. It either runs one model or, when unsure, averages the four with inverse-error weights.
"""
import json
import os
from functools import lru_cache

import numpy as np

from cats.baselines.previous import previous_rows
from cats.baselines.timerouter_vendor._features import POOL, build_feature_vector, compute_diversity
from cats.baselines.timerouter_vendor._router import cv_inverse_weighted_quantiles, decide, load_ensemble, predict_proba_ova, resolve_ckpt_dir

HISTORY = 4096
OUR_NAME = {"chronos": "chronos2", "flowstate": "flowstate", "patchtst_fm": "patchtst_fm", "sundial": "sundial"}


@lru_cache(maxsize=1)
def load_router(folder=None):
    """The router and its thresholds; downloaded from Hugging Face unless TIMEROUTER_DIR points to a local copy."""
    d = resolve_ckpt_dir(folder or os.environ.get("TIMEROUTER_DIR", "nkh/timerouter-v1"))
    meta = json.loads((d / "pool_metadata.json").read_text())
    return load_ensemble(d), meta["tau_m"], meta["tau_d"]


def _error(y, forecast, scale):
    ok = ~np.isnan(y)
    if not ok.any() or not np.isfinite(scale) or scale <= 0 or not np.isfinite(forecast).all():
        return np.nan
    return float(np.mean(np.abs(y[ok] - forecast[ok])) / scale)


def timerouter(benchmark, test, validation, router=None):
    """Quantile forecasts of the test windows and the row of each previous window."""
    ensemble, tau_m, tau_d = router or load_router()
    at = {t: test.models.index(OUR_NAME[t]) for t in POOL}
    prev = previous_rows(test, validation)
    med = lambda f: np.where(f.finite[:, :, None], f.Q[:, :, 4].astype(np.float64), np.nan)
    medians, Y = np.concatenate([med(test), med(validation)]), np.concatenate([test.Y, validation.Y])
    row = {k: i for i, k in enumerate(test.keys[["item_id", "variate", "window"]].itertuples(index=False, name=None))}
    task, n = benchmark.task(test.config), len(test)
    X, diversity, errors = [None] * n, np.zeros(n), [None] * n
    for w in benchmark.windows(test.config, "test"):
        i = row.get((w.item_id, w.variate, w.window))
        if i is None:
            continue
        p, ctx = prev[i], w.context[-HISTORY:]
        errors[i] = {t: _error(Y[p], medians[p, j], test.scale[i]) if p >= 0 else np.nan for t, j in at.items()}
        point = {t: test.Q[i, j, 4] for t, j in at.items()}
        X[i] = build_feature_vector(ctx, task.horizon, task.freq, point, errors[i])
        diversity[i] = compute_diversity(ctx, point)
    d = decide(predict_proba_ova(ensemble, np.stack(X), K=len(POOL)), diversity, tau_m=tau_m, tau_d=tau_d)
    F = np.zeros((n,) + test.Q.shape[2:])
    for i in range(n):
        q = {t: test.Q[i, j] for t, j in at.items() if test.finite[i, j]}
        pick = POOL[int(d["picks"][i])]
        F[i] = cv_inverse_weighted_quantiles(q, errors[i]) if d["gated"][i] or pick not in q else q[pick]
    return F, prev
