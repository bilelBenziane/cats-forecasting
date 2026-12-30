"""Synthetic series seen as a benchmark: one window per series (its last H points), grouped by frequency and term."""
import numpy as np
import pandas as pd

from cats import LEVELS, MODELS, paths
from cats.benchmarks.base import Benchmark, ForecastSet, Task, Window
from cats.benchmarks.gift_eval_table import GIFT_EVAL_DATASETS
from cats.characteristics.frequency import season_length
from cats.evaluation.metrics import seasonal_error, seasonal_naive


class Synthetic(Benchmark):
    """kind: "generic" (random parameters) or "matched" (imitates GIFT-Eval). Files hold 100 series each."""
    name = "synthetic"

    def __init__(self, kind="generic"):
        self.kind = kind
        self.name = f"synthetic_{kind}"
        self.folder = paths.data() / "synthetic" / kind

    def files(self):
        return sorted(self.folder.glob("chunk_*.parquet"))

    def configs(self):
        """Each file is one unit of work for the forecasting models."""
        return [f.stem for f in self.files()]

    def series(self, chunk):
        return pd.read_parquet(self.folder / f"{chunk}.parquet")

    @staticmethod
    def task_of(config):
        """Task of a series, from the GIFT-Eval configuration that stands for its frequency and term."""
        i = GIFT_EVAL_DATASETS[config]
        return Task(config, i["folder"], i["freq"], i["domain"], i["term"], i["horizon"], season_length(i["freq"]), "l2c" in i["folder"], i["folder"])

    def windows_with_task(self, chunk):
        for r in self.series(chunk)[["target_id", "config", "horizon", "values"]].itertuples(index=False):
            y = np.asarray(r.values, dtype=np.float64)
            yield self.task_of(r.config), Window(str(r.target_id), "0", 0, len(y) - r.horizon, y[:-r.horizon], y[-r.horizon:])

    def forecast_file(self, model, config, split="training"):
        return paths.forecasts() / self.name / model / f"{config}.parquet"

    def load_series(self, n=None, start=0, characteristics=None, models=MODELS, with_forecasts=True):
        """Table of the series start .. start+n-1: characteristics, true values and the MASE of each model.

        Series that a model could not forecast are left out.
        """
        stop = np.inf if n is None else start + n
        files = [f for f in self.files() if start - 100 < int(f.stem.split("_")[1]) < stop]
        if not files:
            raise FileNotFoundError(f"no synthetic series in {self.folder}; run `cats generate` first")
        cols = None if characteristics is None else [f"char__{c}" for c in characteristics]
        base = ["target_id", "config", "horizon", "values"]
        S = pd.concat([pd.read_parquet(f, columns=None if cols is None else base + cols) for f in files], ignore_index=True)
        S = S[(S.target_id >= start) & (S.target_id < stop)].reset_index(drop=True)
        if n is not None and len(S) < n:
            raise ValueError(f"{len(S)} synthetic series found, {n} asked for (from number {start})")
        S = S.rename(columns={c: c[6:] for c in S.columns if c.startswith("char__")})
        want = ["item_id", "mase"] + (["n_obs", "scale", "q", "inference_ms"] if with_forecasts else [])
        for m in models:
            F = pd.concat([pd.read_parquet(self.forecast_file(m, f.stem), columns=want) for f in files], ignore_index=True)
            F["target_id"] = F.item_id.astype(int)
            F = F.drop(columns="item_id").rename(columns={c: f"{c}_{m}" for c in want if c != "item_id"})
            S = S.merge(F, on="target_id", how="left")
        ok = np.isfinite(S[[f"mase_{m}" for m in models]].to_numpy(float)).all(1)
        return S[ok].reset_index(drop=True)

    @staticmethod
    def forecast_sets(S, models=MODELS):
        """One ForecastSet per frequency and term, and the rows of S it holds."""
        for config, rows in S.groupby("config").indices.items():
            H = int(S.horizon.iloc[rows[0]])
            Q = np.stack([np.stack([np.asarray(S[f"q_{m}"].iloc[i], float).reshape(len(LEVELS), H) for m in models]) for i in rows])
            Y = np.stack([np.asarray(S["values"].iloc[i], float)[-H:] for i in rows])
            g = S.iloc[rows]
            season = season_length(GIFT_EVAL_DATASETS[config]["freq"])
            naive = np.stack([seasonal_naive(np.asarray(v, float)[:-H], H, season) for v in g["values"]])
            keys = pd.DataFrame(dict(item_id=g.target_id.astype(str).to_numpy(), variate="0", window=0, origin=[len(v) - H for v in g["values"]]))
            scale = np.array([seasonal_error(np.asarray(v, float)[:-H], season) for v in g["values"]])
            fset = ForecastSet(config, H, keys, Q, np.isfinite(Q).all((2, 3)), Y, scale,
                               np.stack([g[f"inference_ms_{m}"].to_numpy(float) for m in models], 1), naive, np.ones(len(rows), bool), list(models))
            yield fset, rows

