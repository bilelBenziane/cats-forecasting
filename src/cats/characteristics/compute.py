"""Compute the characteristics of every window of a benchmark and turn them into the inputs of the selector."""
import logging
import time

import numpy as np
import pandas as pd

from cats import paths, settings

log = logging.getLogger("cats")
CATEGORICAL = ["frequency", "term", "domain", "demand_class"]


def timed_extract(extractor, *args):
    """extract(), with the timings set to NaN if the computer slept in the meantime."""
    w0, p0 = time.time(), time.perf_counter()
    values, ms = extractor.extract(*args)
    if abs((time.time() - w0) - (time.perf_counter() - p0)) > 1.0:
        ms = dict.fromkeys(ms, np.nan)
    return values, ms


def characterize(benchmark, split, configs=None, characteristics=None, full=False, overwrite=False, extractor=None):
    """Write one file per configuration: window keys, characteristics and times (ms__ columns)."""
    from cats.characteristics.extractor import FeatureExtractor
    names = None if full else list(characteristics or settings.characteristic_names())
    fe = extractor or FeatureExtractor(names)
    names = names or list(fe.REGISTRY)
    for config in configs or benchmark.present():
        out = benchmark.characteristics_file(config, split, full)
        if out.exists() and not overwrite:
            continue
        t0, task, rows = time.time(), benchmark.task(config), []
        for w in benchmark.windows(config, split):
            v, ms = timed_extract(fe, w.context, task.horizon, task.freq, task.term, task.domain)
            rows.append(dict(item_id=w.item_id, variate=w.variate, window=w.window) | {c: v[c] for c in names} | ms)
        d = pd.DataFrame(rows, columns=None if rows else ["item_id", "variate", "window"] + names)
        for c in d.columns.intersection(CATEGORICAL):
            d[c] = d[c].map(lambda x: None if x is None or x != x else str(x))
        paths.write_parquet(d, out)
        log.info("%s %s: characteristics of %d windows (%.0f s)", split, config, len(d), time.time() - t0)


def design_matrix(df, characteristics, categories=None):
    """Inputs of XGBoost: float32 columns, categorical columns with the fixed levels of configs/categories.json.

    A level that is not in the list (a frequency that GIFT-Eval does not have) becomes a missing value.
    """
    categories = categories or settings.categories()
    out = {}
    for c in characteristics:
        v = df[c]
        if c in categories:
            level = {k: i for i, k in enumerate(categories[c])}
            codes = [level.get(str(x), -1) if x is not None and x == x else -1 for x in v]
            out[c] = pd.Categorical.from_codes(codes, categories=categories[c])
        else:
            a = np.array(pd.to_numeric(v, errors="coerce"), dtype=np.float64, copy=True)
            a[~np.isfinite(a)] = np.nan
            out[c] = a.astype(np.float32)
    return pd.DataFrame(out)


def mean_ms(df):
    """Mean time (ms) of the characteristics of one window."""
    cols = [c for c in df.columns if c.startswith("ms__")]
    return float(df[cols].sum(axis=1).mean()) if cols and len(df) else 0.0
