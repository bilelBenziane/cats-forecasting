"""Use a trained selector on new series: which models to run, and the blend of their forecasts."""
from pathlib import Path

import numpy as np
import pandas as pd

from cats import LEVELS
from cats.benchmarks.fev_bench import term_of

QUANTILES = [f"q{q}" for q in LEVELS]


def read(path):
    return pd.read_csv(path) if str(path).endswith(".csv") else pd.read_parquet(path)


def characteristics_of(series, horizon, freq, domain="", characteristics=None):
    """Characteristics of each history. series: {item_id: values}."""
    from cats.characteristics.extractor import FeatureExtractor
    fe, term = FeatureExtractor(characteristics), term_of(freq, horizon)
    return pd.DataFrame([dict(item_id=k, **fe.extract(np.asarray(y, dtype=np.float64).copy(), horizon, freq, term, domain)[0])
                         for k, y in series.items()])


def choose(selector, series, horizon, freq, domain=""):
    """One row per series: probability of each model, models to run and weights of their forecasts."""
    d = characteristics_of(series, horizon, freq, domain, selector.characteristics)
    return pd.concat([d[["item_id"]], selector.decide(d)], axis=1)


def blend(selector, choice, folder):
    """Weighted average of the forecasts of the chosen models. Only the models that a series needs must have its forecast."""
    parts = []
    for m in selector.models:
        w = choice.set_index("item_id")[f"w_{m}"]
        w = w[w > 0]
        if not len(w):
            continue
        f = Path(folder) / f"{m}.parquet"
        d = read(f if f.exists() else f.with_suffix(".csv"))
        d["item_id"] = d.item_id.astype(str)
        missing = set(w.index) - set(d.item_id)
        if missing:
            raise ValueError(f"{m} must run on {len(missing)} series that have no forecast in {folder}, e.g. {sorted(missing)[0]}")
        d = d[d.item_id.isin(w.index)]
        parts.append(pd.concat([d[["item_id", "step"]], d[QUANTILES].mul(d.item_id.map(w), axis=0)], axis=1))
    return pd.concat(parts).groupby(["item_id", "step"], as_index=False, sort=False)[QUANTILES].sum()


def predict_file(selector, path, horizon, freq, domain="", forecasts=None):
    d = read(path)
    if not {"item_id", "target"} <= set(d.columns):
        raise ValueError(f"{path} needs the columns item_id and target")
    d["item_id"] = d.item_id.astype(str)
    if "timestamp" in d:
        d = d.assign(timestamp=pd.to_datetime(d.timestamp)).sort_values(["item_id", "timestamp"], kind="stable")
    choice = choose(selector, {k: g.target.to_numpy(float) for k, g in d.groupby("item_id", sort=False)}, horizon, freq, domain)
    return choice if forecasts is None else blend(selector, choice, forecasts)
