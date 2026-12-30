"""Generic series: every parameter is drawn from a fixed range, and no benchmark data is read.

Series i uses its own random generator, so a set of 1,000 series is the beginning of a set of 30,000. The frequency and
term are drawn from 17 groups. Each group is named after a GIFT-Eval configuration that has the same frequency and horizon;
the name only tells the foundation models which frequency and horizon to use.
"""
import logging
import time

import numpy as np
import pandas as pd

from cats import paths, settings
from cats.benchmarks.gift_eval_table import GIFT_EVAL_DATASETS
from cats.synthetic.generator import BOUNDS, Generator

log = logging.getLogger("cats")
CHUNK = 100
GROUPS = {("5T", t): f"bitbrains_fast_storage/5T/{t}" for t in ("short", "medium", "long")}
GROUPS |= {("10T", t): f"jena_weather/10T/{t}" for t in ("short", "medium", "long")}
GROUPS |= {("15T", t): f"electricity/15T/{t}" for t in ("short", "medium", "long")}
GROUPS |= {("H", "short"): "bitbrains_fast_storage/H/short", ("H", "medium"): "bizitobs_l2c/H/medium", ("H", "long"): "bizitobs_l2c/H/long",
           ("D", "short"): "covid_deaths/D/short", ("W", "short"): "electricity/W/short", ("M", "short"): "car_parts/M/short",
           ("Q", "short"): "m4_quarterly/Q/short", ("A", "short"): "m4_yearly/A/short"}
SEED = 10_000_000


def draw(i):
    """Parameters of series number i."""
    rng = np.random.default_rng(SEED + i)
    group = list(GROUPS)[int(rng.integers(len(GROUPS)))]
    config = GROUPS[group]
    info = GIFT_EVAL_DATASETS[config]
    H = info["horizon"]
    length = int(round(10 ** rng.uniform(np.log10(max(3 * H, 100)), np.log10(4096))))
    parameters = np.array([rng.uniform(lo, hi) for lo, hi in BOUNDS])
    std = 10 ** rng.uniform(-1, 3)
    mean = std * rng.uniform(-1, 5)
    missing = 0.0 if rng.random() < 0.8 else rng.uniform(0, 0.2)
    return dict(config=config, freq=info["freq"], term=group[1], horizon=H, length=length, parameters=parameters, mean=mean, std=std,
                missing=missing, seed=int(rng.integers(2**31)))


def series(i):
    """Values of series number i (history + horizon) and its parameters."""
    d = draw(i)
    g = Generator(d["length"] + d["horizon"], d["horizon"], d["freq"], d["seed"])
    return g.series(d["parameters"], d["mean"], d["std"], d["missing"]), d


def row(i, y, d, extractor, characteristics):
    v, _ = extractor.extract(y[:-d["horizon"]], d["horizon"], d["freq"], d["term"], "")
    return dict(target_id=i, config=d["config"], freq=d["freq"], term=d["term"], horizon=d["horizon"], length=d["length"],
                parameters=np.asarray(d["parameters"]).tolist(), values=y.tolist()) | {f"char__{c}": v[c] for c in characteristics}


def generate(n, start=0, characteristics=None, folder=None):
    """Write series start .. start+n-1, with their characteristics, in files of 100. Existing files are skipped."""
    from cats.characteristics.extractor import FeatureExtractor
    names = [c for c in characteristics or settings.characteristic_names() if c != "domain"]
    fe = FeatureExtractor(names)
    folder = folder or paths.data() / "synthetic" / "generic"
    for c0 in range(start - start % CHUNK, start + n, CHUNK):
        out = folder / f"chunk_{c0:06d}.parquet"
        if out.exists() and len(pd.read_parquet(out, columns=["target_id"])) >= min(CHUNK, start + n - c0):
            continue
        t0 = time.time()
        rows = [row(i, *series(i), fe, names) for i in range(c0, min(c0 + CHUNK, start + n))]
        paths.write_parquet(pd.DataFrame(rows), out)
        log.info("series %d to %d (%.0f s)", c0, c0 + len(rows) - 1, time.time() - t0)
    return folder
