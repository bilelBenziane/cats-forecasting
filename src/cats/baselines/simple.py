"""Methods without training: one model alone, averages, the oracle and FairAMO."""
import numpy as np


def single(f, model):
    """Weights that always run one model."""
    return np.tile(np.eye(f.Q.shape[1])[model], (len(f), 1))


def equal_average(f):
    """Equal weights over the models that returned a usable forecast."""
    W = f.finite.astype(float)
    return W / np.maximum(W.sum(1, keepdims=True), 1)


def median(f):
    """Quantile forecast: median of the models at each level, sorted so that the quantiles do not cross."""
    if f.finite.all():
        return np.sort(np.median(f.Q.astype(np.float64), 1), 1)
    Q = np.where(f.finite[:, :, None, None], f.Q.astype(np.float64), np.nan)
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(np.sort(np.nanmedian(Q, 1), 1))


def oracle(f):
    """Weights that run, for each window, the model with the lowest MASE. Not usable in practice."""
    m = f.mase()
    return np.eye(m.shape[1])[np.where(np.isfinite(m), m, np.inf).argmin(1)]


def fairamo(past, default=3):
    """FairAMO (argmin): index of the model with the lowest average MASE on the past windows of the configuration.

    past: list of ForecastSet (three past windows in the paper). default: FlowState, when there is no past window.
    """
    past = [p for p in past if len(p)]
    if not past:
        return default
    M = np.concatenate([p.mase() for p in past])
    N = np.concatenate([(~np.isnan(p.Y)).sum(1) for p in past])[:, None]
    ok = np.isfinite(M)
    if not ok.any(0).all():
        return default
    return int(((np.where(ok, M, 0.0) * N).sum(0) / (ok * N).sum(0)).argmin())
