"""Common interface of the benchmarks.

A benchmark is a list of configurations. A configuration has four splits, each made of forecast windows:

    extra        one window per series, three horizons before the first test window (used by two baselines only)
    training     one window per series, two horizons before the first test window
    validation   one window per series, just before the first test window
    test         the official test windows of the benchmark
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cats import LEVELS, MODELS, paths
from cats.evaluation.metrics import model_mase, seasonal_error, seasonal_naive

KEYS = ["item_id", "variate", "window"]


@dataclass
class Task:
    """What a forecasting model needs to know about a configuration."""
    name: str
    dataset: str
    freq: str
    domain: str
    term: str
    horizon: int
    season: int
    no_daily: bool = False
    like: str = ""      # GIFT-Eval dataset with the same frequency; PatchTST-FM reads its frequency from this name


@dataclass
class Window:
    """One window to forecast: everything before `origin` is known, `label` holds the next `horizon` values."""
    item_id: str
    variate: str
    window: int
    origin: int
    context: np.ndarray
    label: np.ndarray
    start: str = "2000-01-01"


@dataclass
class ForecastSet:
    """The stored forecasts of all models on one split of one configuration, with the true values."""
    config: str
    horizon: int
    keys: pd.DataFrame          # item_id, variate, window, origin
    Q: np.ndarray               # (n, M, 9, H) quantile forecasts, 0 where not finite
    finite: np.ndarray          # (n, M) the forecast is usable
    Y: np.ndarray               # (n, H) true values, NaN = missing
    scale: np.ndarray           # (n,) seasonal error of the history
    ms: np.ndarray              # (n, M) time of each model on each window
    naive: np.ndarray = None    # (n, 9, H) seasonal naive forecast
    scorable: np.ndarray = None  # (n,) windows that count in the scores
    models: list = field(default_factory=lambda: list(MODELS))

    def __len__(self):
        return len(self.keys)

    def take(self, rows):
        rows = np.asarray(rows)
        rows = np.where(rows)[0] if rows.dtype == bool else rows
        pick = lambda a: None if a is None else a[rows]
        return ForecastSet(self.config, self.horizon, self.keys.iloc[rows].reset_index(drop=True), self.Q[rows], self.finite[rows],
                           self.Y[rows], self.scale[rows], self.ms[rows], pick(self.naive), pick(self.scorable), self.models)

    def to_score(self):
        """Only the windows that count in the scores."""
        return self if self.scorable is None or self.scorable.all() else self.take(self.scorable)

    def mase(self):
        return model_mase(self.Q, self.finite, self.Y, self.scale)


class Benchmark:
    """Base class. A subclass gives configs(), task(config) and windows(config, split)."""
    name = ""
    drop_non_finite = False     # leave out a window for every method when one model fails on it
    joint_variates = False      # variates of one item can be given together to a multivariate model

    def configs(self):
        raise NotImplementedError

    def present(self):
        """Configurations whose data is on disk."""
        return self.configs()

    def task(self, config) -> Task:
        raise NotImplementedError

    def windows(self, config, split):
        raise NotImplementedError

    def reference(self, configs=None):
        """Seasonal naive MASE and CRPS per configuration, computed on the test windows."""
        from cats.evaluation.metrics import score_forecast
        from cats.evaluation.scores import config_sums
        rows = {}
        for cfg in configs or self.configs():
            f = self.load(cfg, "test").to_score()
            s = config_sums(*score_forecast(f.naive, np.ones(len(f), bool), f.Y, f.scale))
            rows[cfg] = dict(mase=s[0] / s[1], crps=s[2] / s[3])
        return pd.DataFrame(rows).T

    # ---- stored files
    def forecast_file(self, model, config, split):
        return paths.forecasts() / self.name / split / model / f"{paths.key(config)}.parquet"

    def characteristics_file(self, config, split, full=False):
        return paths.characteristics(self.name, split, full) / f"{paths.key(config)}.parquet"

    def available(self, split="test", models=MODELS):
        """Configurations whose forecasts are stored for every model."""
        return [c for c in self.configs() if all(self.forecast_file(m, c, split).exists() for m in models)]

    def characteristics(self, config, split, full=False):
        d = pd.read_parquet(self.characteristics_file(config, split, full))
        return d.astype({"item_id": str, "variate": str})

    def load(self, config, split, models=MODELS) -> ForecastSet:
        """Forecasts of all models on one split, aligned with the true values rebuilt from the data."""
        task = self.task(config)
        H = task.horizon
        rows, Y, S, N = [], [], [], []
        for w in self.windows(config, split):
            rows.append((w.item_id, w.variate, w.window, w.origin))
            Y.append(w.label)
            S.append(seasonal_error(w.context, task.season))
            N.append(seasonal_naive(w.context, H, task.season))
        keys = pd.DataFrame(rows, columns=KEYS + ["origin"])
        pos, Q, ms = np.arange(len(keys)), [], []
        for m in models:
            d = pd.read_parquet(self.forecast_file(m, config, split), columns=KEYS + ["q", "inference_ms"])
            d = d.astype({"item_id": str, "variate": str})
            at = keys[KEYS].merge(d[KEYS].assign(_row=np.arange(len(d))), on=KEYS, how="left", validate="one_to_one")._row.to_numpy()
            pos = pos[np.isfinite(at[pos])]
            Q.append((np.stack(d.q.to_numpy()).reshape(len(d), len(LEVELS), H), at))
            ms.append(d.inference_ms.to_numpy(float))
        Q_ = np.stack([q[at[pos].astype(int)] for q, at in Q], 1).astype(np.float32) if len(pos) else np.zeros((0, len(models), 9, H), np.float32)
        ms_ = np.stack([t[at[pos].astype(int)] for t, (_, at) in zip(ms, Q)], 1) if len(pos) else np.zeros((0, len(models)))
        finite = np.isfinite(Q_).all((2, 3))
        Y, S, N = np.array(Y, float).reshape(-1, H)[pos], np.array(S, float)[pos], np.array(N, float).reshape(-1, 9, H)[pos]
        out = ForecastSet(config, H, keys.iloc[pos].reset_index(drop=True), np.nan_to_num(Q_, nan=0.0, posinf=0.0, neginf=0.0), finite,
                          Y, S, ms_, N, models=list(models))
        out.scorable = np.ones(len(out), bool)
        if self.drop_non_finite:
            out.scorable = np.isfinite(S) & (S > 0) & (~np.isnan(Y)).any(1) & finite.all(1)
        return out

    def labels(self, config, split, models=MODELS):
        """MASE of every model on every window (keys + one column per model), without loading the forecasts."""
        out = None
        for m in models:
            d = pd.read_parquet(self.forecast_file(m, config, split), columns=KEYS + ["mase"]).astype({"item_id": str, "variate": str})
            d = d.rename(columns={"mase": m})
            out = d if out is None else out.merge(d, on=KEYS, how="inner", validate="one_to_one")
        return out
