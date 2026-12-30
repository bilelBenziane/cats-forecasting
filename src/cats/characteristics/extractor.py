"""All candidate characteristics of the history of a forecast window, with the time each one takes.

A *unit* is one function call that returns one or more characteristics (one STL decomposition gives 12 values). It is
timed once per window (column ms__<unit>). Preparation steps shared by several units have their own column
(ms__shared_<step>). Sources:

    ours         summary statistics, intermittency, tsfeatures (autocorrelation, STL, unit roots, ...), the statistics
                 used by TimeRouter, and metadata (frequency, term, domain, horizon)
    landmark     naive, seasonal naive, mean and drift forecasts of the last horizon of the history: MASE and sMAPE
    tsfeatures   further functions of the package and a few compengine features
    catch22      the 22 features of catch22, plus mean and standard deviation
    tsfresh      the EfficientFCParameters set of tsfresh

Only the last 4,096 points before the origin are used. Missing values are forward filled for the shape features.

    fe = FeatureExtractor()                                 # everything
    fe = FeatureExtractor(characteristics=[...])            # only what these need
    values, ms = fe.extract(history, horizon, freq, term, domain)

Note: tsfeatures.intervals() sets the positive values of its input to 1 in place, and the tsfresh units read the same
array afterwards. The values of the paper were computed with this side effect, so it is kept on purpose. This is why
"tsf_intervals" always runs before a tsfresh unit.
"""
import time
import warnings

import numpy as np
import pandas as pd

import cats  # noqa: F401  (thread limits)
from cats.characteristics import functions as cf
from cats.characteristics.functions import (_acf1, _max_drawdown, _ndiffs, _roll, _shift_features, _slope, _stl_block,
                                            adfuller, ffill, season_length, tf)

warnings.filterwarnings("ignore")
MAX_CONTEXT = 4096
try:
    import pycatch22
except ImportError:
    pycatch22 = None
try:
    from tsfresh.feature_extraction import EfficientFCParameters
    from tsfresh.feature_extraction import feature_calculators as fc
except ImportError:
    EfficientFCParameters = None

GROUPS = {
    "acf_features": ["x_acf1", "x_acf10", "diff1_acf1", "diff1_acf10", "diff2_acf1", "diff2_acf10", "seas_acf1"],
    "pacf_features": ["x_pacf5", "diff1x_pacf5", "diff2x_pacf5", "seas_pacf"],
    "stl": ["trend", "seasonal_strength", "spike", "linearity", "curvature", "e_acf1", "e_acf10", "peak", "trough",
            "trend_share", "seasonal_share", "remainder_share"],
    "shifts": ["max_level_shift", "max_var_shift", "max_kl_shift"],
}
OURS_TSF = ["acf_features", "pacf_features", "crossing_points", "entropy", "flat_spots", "lumpiness", "stability",
            "hurst", "nonlinearity", "unitroot_kpss", "unitroot_pp"]


def _time_shifts(z, width):
    """Index (time) of the max level / variance / KL shift, as R tsfeatures time_*_shift."""
    out = dict(time_level_shift=np.nan, time_var_shift=np.nan, time_kl_shift=np.nan)
    n = len(z)
    if n > width:
        rm = _roll(z, width, "mean")
        d = np.abs(rm[width:] - rm[:-width]) if len(rm) > width else np.array([])
        if len(d):
            out["time_level_shift"] = float(np.nanargmax(d) + width)
        rv = _roll(z, width, "var")
        d = np.abs(rv[width:] - rv[:-width]) if len(rv) > width else np.array([])
        if len(d):
            out["time_var_shift"] = float(np.nanargmax(d) + width)
    if n > 2 * width:  # same KL construction as _shift_features
        gw = 100
        xgrid = np.linspace(np.nanmin(z), np.nanmax(z), gw); grid = xgrid[1] - xgrid[0]
        sd = z.std(ddof=1); iqr = np.subtract(*np.percentile(z, [75, 25]))
        lo = min(sd, iqr / 1.34) if iqr > 0 else sd
        bw = 0.9 * (lo if lo > 0 else (sd if sd > 0 else 1.0)) * n ** -0.2
        from scipy.stats import norm
        dens = np.maximum(norm.pdf(xgrid[None, :], loc=z[:, None], scale=bw), norm.pdf(38))
        cs = np.cumsum(np.vstack([np.zeros((1, gw)), dens]), axis=0)
        rmean = np.full_like(dens, np.nan); rmean[width - 1:] = (cs[width:] - cs[:-width]) / width
        a, b = rmean[np.arange(0, n - width)], rmean[np.arange(width, n)]
        kl = np.nansum(a * (np.log(a) - np.log(b)) * grid, axis=1)
        dk = np.diff(kl)
        if len(dk):
            out["time_kl_shift"] = float(np.nanargmax(dk) + width)
    return out


# ---------------------------------------------------------------- per-characteristic functions (separable ones)
def _outlier_ratio(v):
    if len(v) == 0:
        return np.nan
    q1, q3 = np.percentile(v, [25, 75]); iqr = q3 - q1
    return float(((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).mean()) if iqr > 0 else 0.0


def _adi(v):
    if len(v) == 0:
        return np.nan
    nz = v[v != 0]
    return len(v) / len(nz) if len(nz) else np.inf


def _cv2(v):
    nz = v[v != 0]
    return float((nz.std(ddof=1) / nz.mean()) ** 2) if len(nz) > 1 and nz.mean() != 0 else np.nan


def _demand_class(v):
    if len(v) == 0:
        return None
    adi, cv2 = _adi(v), _cv2(v)
    if np.isfinite(adi) and np.isfinite(cv2):
        return ("smooth" if cv2 < 0.49 else "erratic") if adi < 1.32 else ("intermittent" if cv2 < 0.49 else "lumpy")
    return None


def _skew(v):
    from scipy import stats
    return float(stats.skew(v)) if len(v) > 2 else np.nan


def _kurt(v):
    from scipy import stats
    return float(stats.kurtosis(v)) if len(v) > 3 else np.nan


RAW_STATS = {  # one function per characteristic
    "length": lambda c: len(c["h"]),
    "missing_ratio": lambda c: float(np.isnan(c["h"]).mean()) if len(c["h"]) else np.nan,
    "mean": lambda c: c["mu"],
    "var": lambda c: c["sd"] ** 2 if c["sd"] == c["sd"] else np.nan,
    "std": lambda c: c["sd"],
    "cv": lambda c: (c["sd"] / abs(c["mu"]) if c["mu"] != 0 else np.nan) if len(c["v"]) else np.nan,
    "min": lambda c: float(c["v"].min()) if len(c["v"]) else np.nan,
    "max": lambda c: float(c["v"].max()) if len(c["v"]) else np.nan,
    "skewness": lambda c: _skew(c["v"]),
    "kurtosis": lambda c: _kurt(c["v"]),
    "zero_ratio": lambda c: float((c["v"] == 0).mean()) if len(c["v"]) else np.nan,
    "outlier_ratio": lambda c: _outlier_ratio(c["v"]),
    "adi": lambda c: _adi(c["v"]),
    "cv2": lambda c: _cv2(c["v"]),
    "demand_class": lambda c: _demand_class(c["v"]),
}


def _tr(c, n_min, fn):
    t = c["tr"]
    return fn(t) if t["n"] >= n_min else 0.0


def _tr_seg(t):
    n_seg = min(8, t["n"] // 4)
    if n_seg < 2:
        return 0.0
    seg = t["n"] // n_seg
    means = [float(np.mean(t["y"][i * seg:(i + 1) * seg])) for i in range(n_seg)]
    return max(abs(means[i + 1] - means[i]) for i in range(n_seg - 1)) / t["gstd"]


def _tr_acf(t, lag):
    return float(np.clip(np.mean(t["yc"][lag:] * t["yc"][:-lag]) / t["var"], -1, 1)) if lag < t["n"] and t["var"] > 1e-12 else 0.0


def _tr_ks(t):
    from scipy.stats import ks_2samp
    try:
        return float(ks_2samp(t["h1"], t["h2"]).statistic)
    except Exception:
        return 0.0


def _energy(t):
    e1 = float(np.sum(np.diff(t["h1"]) ** 2) / max(len(t["h1"]) - 1, 1))
    e2 = float(np.sum(np.diff(t["h2"]) ** 2) / max(len(t["h2"]) - 1, 1))
    return e2 / max(e1, 1e-8)


TR_FEATURES = {  # one function per characteristic; 0.0 when the history is too short
    "tr_range": lambda c: _tr(c, 3, lambda t: float(np.max(t["y"]) - np.min(t["y"]))),
    "tr_iqr": lambda c: _tr(c, 3, lambda t: float(np.percentile(t["y"], 75) - np.percentile(t["y"], 25))),
    "tr_acf_lag1": lambda c: _tr(c, 3, lambda t: _tr_acf(t, 1)),
    "tr_acf_lag5": lambda c: _tr(c, 3, lambda t: _tr_acf(t, 5)),
    "tr_acf_lag10": lambda c: _tr(c, 3, lambda t: _tr_acf(t, 10)),
    "tr_trend_slope": lambda c: _tr(c, 3, lambda t: _slope(t["y"]) / t["s"]),
    "tr_diff_std": lambda c: _tr(c, 3, lambda t: float(np.std(t["d"]))),
    "tr_diff_mean_abs": lambda c: _tr(c, 3, lambda t: float(np.mean(np.abs(t["d"])))),
    "tr_zero_crossings": lambda c: _tr(c, 3, lambda t: float(np.sum(np.sign(t["yc"])[1:] != np.sign(t["yc"])[:-1]) / max(t["n"] - 1, 1))),
    "tr_turning_points": lambda c: _tr(c, 3, lambda t: float(np.sum(t["d"][1:] * t["d"][:-1] < 0) / max(t["n"] - 2, 1))),
    "tr_rs_mean_shift": lambda c: _tr(c, 10, lambda t: abs(float(np.mean(t["h2"])) - float(np.mean(t["h1"]))) / t["gstd"]),
    "tr_rs_std_ratio": lambda c: _tr(c, 10, lambda t: max(float(np.std(t["h2"])), 1e-8) / max(float(np.std(t["h1"])), 1e-8)),
    "tr_rs_trend_change": lambda c: _tr(c, 10, lambda t: abs(_slope(t["h2"]) - _slope(t["h1"])) / t["gstd"]),
    "tr_rs_acf1_change": lambda c: _tr(c, 10, lambda t: abs(_acf1(t["h2"]) - _acf1(t["h1"]))),
    "tr_rs_level_shift": lambda c: _tr(c, 10, _tr_seg),
    "tr_rs_ks_stat": lambda c: _tr(c, 10, _tr_ks),
    "tr_rs_max_drawdown_ratio": lambda c: _tr(c, 10, lambda t: _max_drawdown(t["h2"]) / max(_max_drawdown(t["h1"]), 1e-8)),
    "tr_rs_energy_ratio": lambda c: _tr(c, 10, _energy),
}
META = {"frequency": lambda c: c["freq"], "term": lambda c: c["term"], "domain": lambda c: c["domain"],
        "tr_horizon": lambda c: float(c["H"]),
        "tr_horizon_to_length": lambda c: float(c["H"]) / max(len(c["hist"][-cf.TIMEROUTER_CONTEXT:]), 1)}


def _lm_one(c, k):
    p = c["lm"]
    if p is None:
        return {}
    f = p["fc"][k]
    e = np.abs(p["te"] - f)
    den = np.abs(p["te"]) + np.abs(f)
    mase = float(e.mean() / p["scale"]) if p["scale"] and p["scale"] > 0 else np.nan
    p["mase"][k] = mase
    return {f"lm_{k}_mase": mase, f"lm_{k}_smape": float(np.mean(np.where(den > 0, 2 * e / np.where(den > 0, den, 1), 0.0)))}


def _lm_ratio(c, k):
    p = c["lm"]
    if p is None:
        return {}
    n0 = p["mase"].get("naive")
    return {f"lm_{k}_mase_ratio": p["mase"][k] / n0 if n0 and n0 > 0 and k in p["mase"] else np.nan}


def _firstmin(c):
    a = c["_acf50"]
    if a is None:
        return np.nan
    neg = np.where(np.diff(a) > 0)[0] if len(a) > 2 else []
    return float(neg[0]) if len(neg) else np.nan


COMPENGINE = {
    "ac_9": ("acf50", lambda c: float(c["_acf50"][9]) if c["_acf50"] is not None and len(c["_acf50"]) > 9 else np.nan),
    "firstmin_ac": ("acf50", _firstmin),
    "trev_num": ("zscore", lambda c: float(np.mean(np.diff(c["z"]) ** 3)) if len(c["z"]) > 2 else np.nan),
    "std1st_der": ("zscore", lambda c: float(np.std(np.diff(c["z"]), ddof=1)) if len(c["z"]) > 2 else np.nan),
    "embed2_incircle_1": ("zscore", lambda c: float(np.mean(c["z"][:-1] ** 2 + c["z"][1:] ** 2 < 1)) if len(c["z"]) > 2 else np.nan),
    "embed2_incircle_2": ("zscore", lambda c: float(np.mean(c["z"][:-1] ** 2 + c["z"][1:] ** 2 < 2)) if len(c["z"]) > 2 else np.nan),
}


class FeatureExtractor:
    """Registry + extraction with per-unit timing."""

    def __init__(self, characteristics=None):
        self.units = {}      # unit -> (source, shared step or None, callable(ctx) -> dict)
        self.REGISTRY = {}   # characteristic -> dict(source, unit, shared)
        self._build()
        if characteristics is not None:
            self._keep(list(characteristics))

    def _keep(self, names):
        unknown = [c for c in names if c not in self.REGISTRY]
        if unknown:
            raise KeyError(f"unknown characteristics (is catch22 or tsfresh missing?): {unknown[:5]}")
        units = {self.REGISTRY[c]["unit"] for c in names}
        if any(u.startswith("lm_") and u.endswith("_mase_ratio") for u in units):   # ratios need the MASE of both forecasts
            units |= {"lm_naive"} | {u.replace("_mase_ratio", "") for u in units if u.endswith("_mase_ratio")}
        if any(u.startswith("tsfresh_") for u in units):
            units.add("tsf_intervals")                                              # see the note at the top
        self.units = {u: v for u, v in self.units.items() if u in units}

    def _add(self, unit, source, shared, fn, names):
        self.units[unit] = (source, shared, fn)
        for nm in names:
            self.REGISTRY[nm] = dict(source=source, unit=unit, shared=shared or "")

    def _build(self):
        # ---- ours
        for nm, f in RAW_STATS.items():
            self._add(f"ours_{nm}", "ours", "nonnan", (lambda f, nm: (lambda c: {nm: f(c)}))(f, nm), [nm])
        for fn in OURS_TSF:
            names = GROUPS.get(fn, [fn])
            self._add(f"ours_{fn}", "ours", "zscore", (lambda f: (lambda c: f(c["z"], c["mm"]) if c["z"] is not None else {}))(getattr(tf, fn)), names)
        self._add("ours_stl", "ours", "zscore",
                  lambda c: (_stl_block(c["z"], c["m"]) if c["seasonal_ok"] else tf.stl_features(c["z"], 1)) if c["z"] is not None else {},
                  GROUPS["stl"])
        self._add("ours_shifts", "ours", "zscore", lambda c: _shift_features(c["z"], c["w"]) if c["z"] is not None else {}, GROUPS["shifts"])
        self._add("ours_adf", "ours", "zscore", lambda c: {"adf_stat": float(adfuller(c["z"], autolag="AIC")[0])} if c["z"] is not None else {}, ["adf_stat"])
        self._add("ours_ndiffs", "ours", "zscore", lambda c: {"ndiffs": _ndiffs(c["z"])} if c["z"] is not None else {}, ["ndiffs"])
        for nm, f in TR_FEATURES.items():
            self._add(f"ours_{nm}", "ours", "tr_prep", (lambda f, nm: (lambda c: {nm: f(c)}))(f, nm), [nm])
        for nm, f in META.items():
            self._add(f"ours_{nm}", "ours", None, (lambda f, nm: (lambda c: {nm: f(c)}))(f, nm), [nm])
        # ---- landmarkers
        for k in ["naive", "snaive", "mean", "drift"]:   # one forecast -> its MASE and sMAPE (shared timing)
            self._add(f"lm_{k}", "landmark", "lm_prep", (lambda k: (lambda c: _lm_one(c, k)))(k), [f"lm_{k}_mase", f"lm_{k}_smape"])
        for k in ["snaive", "mean", "drift"]:
            self._add(f"lm_{k}_mase_ratio", "landmark", "lm_prep", (lambda k: (lambda c: _lm_ratio(c, k)))(k), [f"lm_{k}_mase_ratio"])
        # ---- tsfeatures extras
        ext = {"arch_stat": ["arch_lm"], "heterogeneity": ["arch_acf", "garch_acf", "arch_r2", "garch_r2"],
               "holt_parameters": ["alpha", "beta"], "hw_parameters": ["hw_alpha", "hw_beta", "hw_gamma"],
               "sparsity": ["sparsity"], "guerrero": ["guerrero"], "count_entropy": ["count_entropy"],
               "intervals": ["intervals_mean", "intervals_sd"]}
        for fn, names in ext.items():
            shared = None if fn in ("sparsity", "intervals", "count_entropy") else "zscore"
            key = "x" if shared is None else "z"
            self._add(f"tsf_{fn}", "tsfeatures", shared,
                      (lambda f, k: (lambda c: f(c[k], c["mm"]) if c[k] is not None else {}))(getattr(tf, fn), key),
                      [f"tsf_{n}" if n in ("alpha", "beta") else n for n in names])
        self._add("tsf_time_shifts", "tsfeatures", "zscore", lambda c: _time_shifts(c["z"], c["w"]) if c["z"] is not None else {},
                  ["time_level_shift", "time_var_shift", "time_kl_shift"])
        for nm, (shared, f) in COMPENGINE.items():
            self._add(f"tsf_{nm}", "tsfeatures", shared, (lambda f, nm: (lambda c: {nm: f(c)} if c["z"] is not None else {}))(f, nm), [nm])
        # ---- catch22 (each feature separately)
        if pycatch22 is not None:
            names = pycatch22.catch22_all(list(np.random.default_rng(0).normal(size=50)), catch24=True)["names"]
            for nm in names:
                fn = getattr(pycatch22, nm)
                self._add(f"c22_{nm}", "catch22", "ffill", (lambda f: (lambda c: {f"c22_{f.__name__}": f(c["xl"])}))(fn), [f"c22_{nm}"])
        # ---- tsfresh EfficientFCParameters (each calculator separately)
        if EfficientFCParameters is not None:
            for calc, params in EfficientFCParameters().items():
                f = getattr(fc, calc)
                names = self._tsfresh_names(calc, params)
                self._add(f"tsfresh_{calc}", "tsfresh", "ffill", (lambda f, calc, params: (lambda c: self._tsfresh_call(f, calc, params, c["x"])))(f, calc, params), names)

    @staticmethod
    def _tsfresh_names(calc, params):
        if params is None:
            return [f"tsfresh__{calc}"]
        return [f"tsfresh__{calc}__" + "__".join(f"{k}_{v}" for k, v in p.items()) for p in params]

    @staticmethod
    def _tsfresh_call(f, calc, params, x):
        if params is None:
            return {f"tsfresh__{calc}": f(x)}
        if getattr(f, "fctype", "simple") == "combiner":
            return {f"tsfresh__{calc}__{k}": v for k, v in f(x, params)}
        return {f"tsfresh__{calc}__" + "__".join(f"{k}_{v}" for k, v in p.items()): f(x, **p) for p in params}

    def extract(self, history, horizon, freq, term="", domain=""):
        """Values (dict) and timings in ms (dict: ms__<unit>, ms__shared_<step>) for one window."""
        ms = {}
        hist = np.asarray(history, dtype=np.float64)
        h = hist[-MAX_CONTEXT:]
        m = season_length(freq)
        t0 = time.perf_counter()
        x = ffill(h) if len(h) else h
        ms["ms__shared_ffill"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        z = None
        if len(h) >= cf.MIN_LEN and not np.isnan(h).all():
            sd = x.std()
            if sd > 0:
                z = (x - x.mean()) / sd
        ms["ms__shared_zscore"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        v = h[~np.isnan(h)]
        mu = float(v.mean()) if len(v) else np.nan
        sdv = float(v.std(ddof=1)) if len(v) > 1 else np.nan
        ms["ms__shared_nonnan"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        ctx_tr = hist[-cf.TIMEROUTER_CONTEXT:]
        y = ctx_tr[np.isfinite(ctx_tr)]; n = len(y)
        tr = dict(y=y, n=n)
        if n >= 3:
            mean = float(np.mean(y)); s = max(float(np.std(y, ddof=1)), 1e-8)
            tr.update(s=s, yc=y - mean, var=float(np.var(y)), d=np.diff(y))
        if n >= 10:
            tr.update(gstd=max(float(np.std(y)), 1e-8), h1=y[: n // 2], h2=y[n // 2:])
        ms["ms__shared_tr_prep"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        lm = None
        if len(h) >= horizon + max(m, 1) + 2 and not np.isnan(h).all():
            trn, te = x[:-horizon], x[-horizon:]
            lag = m if len(trn) > m else 1
            steps = np.arange(1, horizon + 1)
            lm = dict(te=te, mase={},
                      scale=np.mean(np.abs(trn[lag:] - trn[:-lag])) if len(trn) > lag else np.nan,
                      fc={"naive": np.full(horizon, trn[-1]),
                          "snaive": trn[-m:][(steps - 1) % m] if m > 1 and len(trn) >= m else np.full(horizon, trn[-1]),
                          "mean": np.full(horizon, trn.mean()),
                          "drift": trn[-1] + steps * (trn[-1] - trn[0]) / max(len(trn) - 1, 1)})
        ms["ms__shared_lm_prep"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        acf50 = tf.acf(z, nlags=min(len(z) - 1, 50), fft=True) if z is not None and len(z) > 10 else None
        ms["ms__shared_acf50"] = (time.perf_counter() - t0) * 1000
        seasonal_ok = z is not None and m > 1 and len(z) >= 2 * m
        ctx = dict(hist=hist, h=h, x=x, xl=list(x), z=z, v=v, mu=mu, sd=sdv, tr=tr, lm=lm, _acf50=acf50, m=m, mm=m if seasonal_ok else 1, seasonal_ok=seasonal_ok,
                   w=m if m > 1 else 10, H=horizon, freq=freq, term=term, domain=domain)
        vals = {}
        for unit, (source, shared, fn) in self.units.items():
            t0 = time.perf_counter()
            try:
                out = fn(ctx) or {}
            except Exception:
                out = {}
            ms[f"ms__{unit}"] = (time.perf_counter() - t0) * 1000
            for k, v in out.items():
                vals[k if k in self.REGISTRY or not (unit.startswith("tsf_") and k in ("alpha", "beta")) else f"tsf_{k}"] = v
        return {k: vals.get(k, np.nan) for k in self.REGISTRY}, ms

    def registry_table(self):
        """One row per characteristic: source, unit, timing column, shared step, and how many characteristics share
        that timing column (1 = own timing; >1 = one call returns them together and cannot be timed separately)."""
        df = pd.DataFrame([dict(characteristic=k, **v) for k, v in self.REGISTRY.items()])
        df["timing_column"] = "ms__" + df.unit
        df["n_sharing_timing"] = df.groupby("unit").characteristic.transform("size")
        df["own_timing"] = df.n_sharing_timing == 1
        df["shared_step_column"] = np.where(df.shared != "", "ms__shared_" + df.shared, "")
        return df
