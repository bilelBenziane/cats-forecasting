"""Building blocks of the characteristics: tsfeatures with fast autocorrelations, STL, shifts, unit-root differences.

Every function takes the history before the forecast origin. Values that cannot be computed are NaN.
"""
import warnings

import numpy as np
import pandas as pd
import tsfeatures as tf
from scipy.stats import norm
from statsmodels.regression.linear_model import OLS
from statsmodels.tsa import stattools as _st
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss

from cats.characteristics.frequency import season_length

warnings.filterwarnings("ignore")

MIN_LEN = 10               # below this many points, only the summary statistics are computed
TIMEROUTER_CONTEXT = 4096  # points used by the characteristics taken from TimeRouter

__all__ = ["MIN_LEN", "TIMEROUTER_CONTEXT", "adfuller", "ffill", "season_length", "tf"]


# tsfeatures calls the slow versions of acf and pacf (O(n * lags)). The FFT gives the same values much faster.
def _acf_fft(x, nlags=None, fft=False, **kw):
    return _st.acf(x, nlags=nlags, fft=True, **kw)


def _pacf_ldb_fft(x, nlags=None, method="ldb", **kw):
    acv = _st.acovf(x, adjusted=False, fft=True)
    return _st.levinson_durbin(acv, nlags=nlags, isacov=True)[2]


tf.acf_features.__globals__["acf"] = _acf_fft
tf.pacf_features.__globals__["pacf"] = _pacf_ldb_fft


tf.acf_features.__globals__["acf"] = _acf_fft
tf.pacf_features.__globals__["pacf"] = _pacf_ldb_fft


def ffill(x):
    """Forward fill (last-value imputation); leading NaNs take the first valid value; all-NaN -> zeros."""
    x = np.asarray(x, dtype=np.float64).copy()
    ok = ~np.isnan(x)
    if ok.all():
        return x
    if not ok.any():
        return np.zeros_like(x)
    idx = np.where(ok, np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    x = x[idx]
    x[: np.argmax(ok)] = x[np.argmax(ok)]
    return x


def _roll(x, w, fn):
    r = getattr(pd.Series(x).rolling(w, min_periods=1), fn)()
    return r.to_numpy()[w - 1:]


def _shift_features(x, width):
    """max_level_shift / max_var_shift / max_kl_shift, as in R tsfeatures."""
    out = dict(max_level_shift=np.nan, max_var_shift=np.nan, max_kl_shift=np.nan)
    n = len(x)
    if n > width:
        rm = _roll(x, width, "mean")
        d = np.abs(rm[width:] - rm[:-width]) if len(rm) > width else np.array([])
        out["max_level_shift"] = float(np.nanmax(d)) if len(d) else np.nan
        rv = _roll(x, width, "var")
        d = np.abs(rv[width:] - rv[:-width]) if len(rv) > width else np.array([])
        out["max_var_shift"] = float(np.nanmax(d)) if len(d) else np.nan
    if n > 2 * width:
        gw = 100
        xgrid = np.linspace(np.nanmin(x), np.nanmax(x), gw)
        grid = xgrid[1] - xgrid[0]
        sd = x.std(ddof=1)
        iqr = np.subtract(*np.percentile(x, [75, 25]))
        lo = min(sd, iqr / 1.34) if iqr > 0 else sd
        bw = 0.9 * (lo if lo > 0 else (sd if sd > 0 else 1.0)) * n ** -0.2  # R stats::bw.nrd0
        dens = np.maximum(norm.pdf(xgrid[None, :], loc=x[:, None], scale=bw), norm.pdf(38))
        cs = np.cumsum(np.vstack([np.zeros((1, gw)), dens]), axis=0)
        rmean = np.full_like(dens, np.nan)
        rmean[width - 1:] = (cs[width:] - cs[:-width]) / width
        a, b = rmean[np.arange(0, n - width)], rmean[np.arange(width, n)]
        kl = np.nansum(a * (np.log(a) - np.log(b)) * grid, axis=1)
        dk = np.diff(kl)
        out["max_kl_shift"] = float(np.nanmax(dk)) if len(dk) else 0.0
    return out


def _stl_block(x, m):
    """STL(period=m, seasonal=13) once; trend/seasonal strength, spike, linearity, curvature, remainder ACF, peak/trough, shares."""
    fit = STL(x, period=m, seasonal=13).fit()
    trend0, seasonal, remainder = fit.trend, fit.seasonal, fit.resid
    n = len(x)
    varx, vare = np.nanvar(x, ddof=1), np.nanvar(remainder, ddof=1)
    vardeseason, varrs = np.nanvar(x - seasonal, ddof=1), np.nanvar(remainder + seasonal, ddof=1)
    eps = np.finfo(float).eps
    trend = 0 if varx < eps or vardeseason / varx < 1e-10 else max(0, min(1, 1 - vare / vardeseason))
    season = 0 if varx < eps or varrs < eps else max(0, min(1, 1 - vare / varrs))
    peak = (np.argmax(seasonal) + 1) % m or m
    trough = (np.argmin(seasonal) + 1) % m or m
    d = (remainder - np.nanmean(remainder)) ** 2
    varloo = (vare * (n - 1) - d) / (n - 2)
    coefs = OLS(trend0, tf.add_constant(tf.poly(np.arange(n) + 1, 2))).fit().params
    acfr = tf.acf_features(remainder, m)
    vt, vs, vr = np.nanvar(trend0), np.nanvar(seasonal), np.nanvar(remainder)
    tot = vt + vs + vr
    return dict(trend=trend, spike=float(np.nanvar(varloo, ddof=1)), linearity=float(coefs[1]), curvature=float(-coefs[2]),
                e_acf1=acfr["x_acf1"], e_acf10=acfr["x_acf10"], seasonal_strength=season, peak=int(peak), trough=int(trough),
                trend_share=vt / tot if tot > 0 else np.nan, seasonal_share=vs / tot if tot > 0 else np.nan,
                remainder_share=vr / tot if tot > 0 else np.nan)


def _ndiffs(x, max_d=2):
    d, z = 0, x
    while d < max_d and len(z) > 10:
        try:
            if kpss(z, regression="c", nlags="auto")[1] >= 0.05:
                break
        except Exception:
            break
        z = np.diff(z)
        d += 1
    return d


def _slope(v):
    n = len(v)
    x = np.arange(n, dtype=np.float64)
    xc = x - x.mean()
    denom = np.sum(xc ** 2)
    return float(np.sum(xc * (v - v.mean())) / denom) if denom > 1e-12 else 0.0


def _acf1(v):
    if len(v) < 3:
        return 0.0
    c = v - v.mean()
    var = np.var(v)
    return float(np.clip(np.mean(c[1:] * c[:-1]) / var, -1, 1)) if var > 1e-12 else 0.0


def _max_drawdown(v):
    return float(np.max(np.maximum.accumulate(v) - v)) if len(v) else 0.0
