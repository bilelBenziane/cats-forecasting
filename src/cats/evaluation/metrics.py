"""MASE and CRPS of forecast windows, with the GIFT-Eval definitions.

MASE of a window = mean absolute error of the median / seasonal error of the history before the window.
CRPS of a configuration = sum of the quantile losses (9 levels) / sum of |y|.
Missing true values are left out.
"""
import numpy as np

from cats import LEVELS


def seasonal_error(history, season):
    """Mean |y_t - y_(t-season)| of the history (lag 1 when the history is not longer than one season)."""
    history = np.asarray(history, dtype=np.float64)
    lag = season if len(history) > season else 1
    d = np.abs(history[lag:] - history[:-lag])
    d = d[~np.isnan(d)]
    return float(d.mean()) if len(d) else np.nan


def score_forecast(F, valid, Y, scale):
    """Score combined quantile forecasts.

    F (n, 9, H) forecasts, valid (n,) rows that can be scored, Y (n, H) true values, scale (n,) seasonal errors.
    Returns (mase, quantile loss, sum |y|, number of observed values), one value per window.
    """
    ok = ~np.isnan(Y)
    n_obs = ok.sum(1)
    t = np.where(ok, Y, 0.0)
    err = np.where(ok, np.abs(t - F[:, 4]), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mase = err.sum(1) / np.maximum(n_obs, 1) / scale
    mase = np.where(valid & (n_obs > 0) & np.isfinite(scale) & (scale > 0), mase, np.nan)
    lv = np.asarray(LEVELS)[None, :, None]
    ql = np.where(ok[:, None], 2 * np.abs((t[:, None] - F) * ((t[:, None] <= F) - lv)), 0.0).sum(2).mean(1)
    return mase, np.where(valid, ql, np.nan), np.abs(t).sum(1), n_obs


def score_weights(W, Q, finite, Y, scale):
    """Score the weighted average of the models. W (n, M) weights, Q (n, M, 9, H) forecasts, finite (n, M)."""
    valid = ~((W > 0) & ~finite).any(1)
    F = np.einsum("nm,nmqh->nqh", W.astype(np.float32), np.asarray(Q, dtype=np.float32)).astype(np.float64)
    return score_forecast(F, valid, Y, scale)


def model_mase(Q, finite, Y, scale):
    """MASE of every model on every window, (n, M)."""
    ok = ~np.isnan(Y)
    n_obs = ok.sum(1)
    err = np.where(ok[:, None], np.abs(np.where(ok, Y, 0.0)[:, None] - np.asarray(Q[:, :, 4], dtype=np.float64)), 0.0).sum(2)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = err / np.maximum(n_obs, 1)[:, None] / scale[:, None]
    good = finite & (n_obs > 0)[:, None] & (np.isfinite(scale) & (scale > 0))[:, None]
    return np.where(good, m, np.nan)


def seasonal_naive(history, horizon, season):
    """Repeat the last season. The same values are used for the 9 quantile levels."""
    h = np.asarray(history, dtype=np.float64)
    h = h[~np.isnan(h)]
    h = h if len(h) else np.zeros(1)
    f = np.resize(h[-season:], horizon) if len(h) >= season else np.full(horizon, h[-1])
    return np.tile(f, (len(LEVELS), 1))
