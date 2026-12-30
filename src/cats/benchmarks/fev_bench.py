"""fev-bench: 100 tasks.

Expected files: data/fev_bench/tasks.yaml (the task list of the fev package) and data/fev_bench/<dataset_config>/*.parquet.
Test windows follow the rules of fev (cutoffs, minimum context). The past windows are the three horizons just before the
first test cutoff. Each target column is a univariate series and covariates are ignored. The three M5 tasks use the
same random sample of 5,000 items (seed 0).
"""
import numpy as np
import pandas as pd

from cats import paths
from cats.benchmarks.base import Benchmark, Task, Window
from cats.characteristics.frequency import season_length

M5_ITEMS, M5_SEED = 5000, 0
BASE_HORIZON = {"T": 48, "5T": 48, "10T": 48, "15T": 48, "30T": 48, "H": 48, "D": 30, "W": 8, "M": 12, "Q": 8, "A": 6}
# GIFT-Eval dataset with the same frequency
LIKE = {"T": "bitbrains_fast_storage/5T", "5T": "bitbrains_fast_storage/5T", "10T": "jena_weather/10T", "15T": "electricity/15T",
        "30T": "electricity/15T", "H": "bitbrains_fast_storage/H", "D": "covid_deaths", "W": "electricity/W", "M": "car_parts_with_missing",
        "Q": "m4_quarterly", "A": "m4_yearly"}
OFFSET = {"validation": 1, "training": 2, "extra": 3}
# closest GIFT-Eval domain, by the first letters of the dataset name
DOMAIN = [("proenfo", "Energy"), ("entsoe", "Energy"), ("epf_", "Energy"), ("ercot", "Energy"), ("solar", "Energy"),
          ("kdd_cup_2022", "Energy"), ("ETT", "Energy"),
          ("rohlik", "Sales"), ("rossmann", "Sales"), ("restaurant", "Sales"), ("hermes", "Sales"), ("walmart", "Sales"),
          ("m5_", "Sales"), ("hierarchical_sales", "Sales"), ("favorita", "Sales"),
          ("uci_air_quality", "Nature"), ("jena_weather", "Nature"), ("world_co2", "Nature"),
          ("LOOP_SEATTLE", "Transport"), ("M_DENSE", "Transport"), ("SZ_TAXI", "Transport"),
          ("redset", "Web/CloudOps"), ("bizitobs", "Web/CloudOps"), ("boomlet", "Web/CloudOps"),
          ("hospital", "Healthcare"), ("uk_covid", "Healthcare"), ("ecdc_ili", "Healthcare"), ("world_life", "Healthcare"),
          ("australian_tourism", "Econ/Fin"), ("world_tourism", "Econ/Fin"), ("fred_", "Econ/Fin"),
          ("us_consumption", "Econ/Fin"), ("gvar", "Econ/Fin")]
# tasks whose data source is also in GIFT-Eval
SHARED_WITH_GIFT_EVAL = ("ETT_", "bizitobs_l2c", "hierarchical_sales", "jena_weather", "LOOP_SEATTLE", "M_DENSE", "restaurant",
                         "solar_1D", "solar_1W", "SZ_TAXI")


def gluonts_frequency(f):
    """pandas frequency -> the style of the GIFT-Eval data (e.g. 15min -> 15T, MS -> M, QE-DEC -> Q-DEC)."""
    if f.endswith("min"):
        return "T" if f[:-3] in ("", "1") else f[:-3] + "T"
    if f in ("h", "H"):
        return "H"
    if f.startswith(("ME", "MS")):
        return "M"
    if f.startswith(("QE", "QS")):
        return "Q-" + f.split("-")[1] if "-" in f else "Q-DEC"
    if f.startswith(("YE", "YS")):
        return "A-" + f.split("-")[1] if "-" in f else "A-DEC"
    return f


def domain_of(dataset_config):
    for prefix, domain in DOMAIN:
        if dataset_config.startswith(prefix):
            return domain
    raise KeyError(f"no domain known for {dataset_config}")


def term_of(freq, horizon):
    """GIFT-Eval term from the number of base horizons."""
    r = horizon / BASE_HORIZON.get(freq, BASE_HORIZON.get(freq[0], 48))
    return "short" if r < 5.5 else ("medium" if r < 12.5 else "long")


class FevBench(Benchmark):
    name = "fev_bench"
    drop_non_finite = True

    def __init__(self):
        self.folder = paths.data() / "fev_bench"
        self._tasks = self._m5 = None
        self._cache = {}

    @property
    def tasks(self):
        if self._tasks is None:
            import yaml
            with open(self.folder / "tasks.yaml", encoding="utf-8") as f:
                self._tasks = {t.get("task_name", t["dataset_config"]): t for t in yaml.safe_load(f)["tasks"]}
        return self._tasks

    def configs(self):
        return list(self.tasks)

    def present(self):
        return [c for c, t in self.tasks.items() if self._files(t["dataset_config"])]

    def not_in_gift_eval(self):
        """Tasks that share no data source with GIFT-Eval (78 of 100)."""
        return [t for t in self.configs() if t != "hospital" and not t.startswith(SHARED_WITH_GIFT_EVAL)]

    def _files(self, dataset_config):
        return sorted((self.folder / dataset_config).glob("*.parquet"))

    def _m5_items(self):
        if self._m5 is None:
            ids = None
            for c in ("m5_1D", "m5_1W", "m5_1M"):
                s = set(pd.read_parquet(self._files(c)[0], columns=["id"]).id.astype(str))
                ids = s if ids is None else ids & s
            ids = np.array(sorted(ids))
            self._m5 = set(np.random.default_rng(M5_SEED).choice(ids, min(M5_ITEMS, len(ids)), replace=False))
        return self._m5

    def _pandas_frequency(self, config):
        t = self.tasks[config]
        col = t.get("timestamp_column", "timestamp")
        ts = pd.read_parquet(self._files(t["dataset_config"])[0], columns=[col])[col]
        return pd.infer_freq(pd.DatetimeIndex(ts.iloc[int(np.argmax(ts.map(len)))])[:1000])

    def task(self, config):
        if config not in self._cache:
            t = self.tasks[config]
            f = gluonts_frequency(self._pandas_frequency(config))
            self._cache[config] = Task(config, t["dataset_config"], f, domain_of(t["dataset_config"]), term_of(f, t["horizon"]),
                                       t["horizon"], season_length(f), "bizitobs_l2c" in t["dataset_config"], LIKE.get(f, LIKE.get(f[0])))
        return self._cache[config]

    def windows(self, config, split):
        t = self.tasks[config]
        H, nw = t["horizon"], t["num_windows"]
        step, least = t.get("window_step_size", H), t.get("min_context_length", 1)
        id_col, ts_col = t.get("id_column", "id"), t.get("timestamp_column", "timestamp")
        targets = t.get("target", "target")
        targets = targets if isinstance(targets, list) else [targets]
        df = pd.concat([pd.read_parquet(p, columns=[id_col, ts_col] + targets) for p in self._files(t["dataset_config"])], ignore_index=True)
        df[id_col] = df[id_col].astype(str)
        if t["dataset_config"].startswith("m5_"):
            df = df[df[id_col].isin(self._m5_items())]
        first = t.get("initial_cutoff")
        first = -H - (nw - 1) * step if first is None else first
        if isinstance(first, int):
            cuts = [first + k * step for k in range(nw)]
        else:
            offset = pd.tseries.frequencies.to_offset(self._pandas_frequency(config)) * step
            cuts = [pd.Timestamp(first) + (k * offset if k else pd.Timedelta(0)) for k in range(nw)]
        for _, r in df.iterrows():
            ts = pd.DatetimeIndex(r[ts_col])
            n = len(ts)
            if isinstance(first, int):
                idx = [int(np.clip(c if c >= 0 else n + c, 0, n)) for c in cuts]
            else:
                idx = [int(np.searchsorted(ts.values, np.datetime64(c), side="right")) for c in cuts]
            for v in targets:
                y = np.asarray(r[v], dtype=np.float64)
                if split == "test":
                    chosen = [(k, o) for k, o in enumerate(idx) if o >= least and n - o >= H]
                else:
                    chosen = [(0, idx[0] - OFFSET[split] * H)]
                for k, o in chosen:
                    if o >= 1 or split == "test":
                        yield Window(r[id_col], v, k, o, y[:o], y[o:o + H])
