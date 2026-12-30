"""A small artificial world to try every command and notebook on a laptop, in about a minute and without a GPU.

The data is random and four simple methods stand in for the foundation models, so the scores mean nothing.
"""
import logging

import numpy as np
import pandas as pd
import pyarrow as pa

from cats import MODELS, SPLITS, paths
from cats.benchmarks import FevBench, GiftEval, Synthetic
from cats.benchmarks.gift_eval_table import GIFT_EVAL_DATASETS

log = logging.getLogger("cats")
GIFT = {"m4_hourly/H/short": 10, "hospital/M/short": 14, "covid_deaths/D/short": 10, "electricity/W/short": 8, "m4_quarterly/Q/short": 14}
FEV = {"hospital_admissions_1D": ("D", 28, 2, 8), "world_tourism": ("YS", 4, 1, 10), "ETT_1H": ("h", 48, 2, 6)}


def random_series(rng, n, season):
    """Trend, season, noise and, sometimes, zeros or missing values."""
    t = np.arange(n)
    y = 20 + rng.normal() * t / n * 10 + rng.uniform(0, 8) * np.sin(2 * np.pi * t / max(season, 2)) + rng.uniform(.3, 3) * rng.normal(size=n)
    y += rng.uniform(0, .6) * np.cumsum(rng.normal(size=n))
    if rng.random() < .2:
        y = np.where(rng.random(n) < .4, 0.0, np.abs(y))
    if rng.random() < .2:
        y[: n // 2][rng.random(n // 2) < .1] = np.nan
    return y


def write_gift_eval(rng):
    for config, count in GIFT.items():
        i = GIFT_EVAL_DATASETS[config]
        season = {"H": 24, "D": 7, "M": 12, "W": 52, "Q": 4}[i["freq"][0]]
        n = [int(i["horizon"] * (i["test_windows"] + 3) + rng.integers(60, 200)) for _ in range(count)]
        t = pa.table({"item_id": [f"s{k}" for k in range(count)], "start": ["2010-01-01"] * count,
                      "target": [random_series(rng, m, season).tolist() for m in n]})
        folder = paths.data() / "gift_eval" / i["folder"]
        folder.mkdir(parents=True, exist_ok=True)
        with pa.OSFile(str(folder / "data-00000-of-00001.arrow"), "wb") as f, pa.ipc.new_stream(f, t.schema) as w:
            w.write_table(t)


def write_fev_bench(rng):
    import yaml
    folder, tasks = paths.data() / "fev_bench", []
    for name, (freq, H, windows, count) in FEV.items():
        rows = []
        for k in range(count):
            n = H * (windows + 3) + int(rng.integers(60, 150))
            rows.append(dict(id=f"s{k}", timestamp=pd.date_range("2000-01-01" if freq != "YS" else "1700-01-01", periods=n, freq=freq).to_numpy()
                             .astype("datetime64[us]"), target=random_series(rng, n, {"D": 7, "h": 24}.get(freq, 1))))
        (folder / name).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(folder / name / "train.parquet", index=False)
        tasks.append(dict(dataset_config=name, horizon=H, num_windows=windows, target="target"))
    (folder / "tasks.yaml").write_text(yaml.safe_dump({"tasks": tasks}), encoding="utf-8")


def make(series=200, matched=40, full=True, seed=0):
    """Build the whole demo in the home folder: data, synthetic series, stand-in forecasts and characteristics."""
    from cats.characteristics.compute import characterize
    from cats.characteristics.extractor import FeatureExtractor
    from cats.forecasters.run import forecast
    from cats.synthetic import generic
    from cats.synthetic import matched as matching
    home = paths.home()
    if not paths.is_demo() and any((home / d).exists() and any(p.name != ".gitkeep" for p in (home / d).iterdir()) for d in ("data", "forecasts")):
        raise SystemExit(f"{home} already holds data; choose another folder with --home")
    home.mkdir(parents=True, exist_ok=True)
    (home / "DEMO").write_text("Artificial data made by `cats demo`. The scores computed here mean nothing.\n")
    rng = np.random.default_rng(seed)
    log.info("writing small GIFT-Eval and fev-bench data")
    write_gift_eval(rng)
    write_fev_bench(rng)
    benchmarks = [GiftEval(), FevBench()]
    for b in benchmarks:
        for split in SPLITS:
            characterize(b, split)
    if full:
        extractor = FeatureExtractor()
        for split in SPLITS[1:]:
            characterize(benchmarks[0], split, full=True, extractor=extractor)
    log.info("generating synthetic series")
    generic.generate(series)
    matching.generate(matched, evaluations=110)
    log.info("running the stand-in models")
    for m in MODELS:
        for b in benchmarks:
            for split in SPLITS:
                forecast(b, m, split, stand_in=True)
        for kind in ("generic", "matched"):
            forecast(Synthetic(kind), m, stand_in=True)
    log.info("demo ready in %s", home)
    return home
