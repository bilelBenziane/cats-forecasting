"""GIFT-Eval: 97 configurations (dataset, frequency, term).

For a series of length n, horizon H and w test windows, the test block is the last w * H points, the validation window
the H points before it, the training window the H points before that, and the extra window one horizon earlier.
Multivariate items are split into one univariate series per variate.
"""
import numpy as np
import pandas as pd
import pyarrow as pa

from cats import paths, settings
from cats.benchmarks.base import Benchmark, Task, Window
from cats.benchmarks.gift_eval_table import GIFT_EVAL_DATASETS
from cats.characteristics.frequency import season_length

OFFSET = {"validation": 1, "training": 2, "extra": 3}


class GiftEval(Benchmark):
    name = "gift_eval"
    joint_variates = True

    def __init__(self, table=None):
        """table: another dictionary with the same fields as GIFT_EVAL_DATASETS (used by the demo and the tests)."""
        self.table = table or GIFT_EVAL_DATASETS
        self.folder = paths.data() / "gift_eval"

    def configs(self):
        return sorted(self.table)

    def present(self):
        """Configurations whose data is in data/gift_eval."""
        return [c for c in self.configs() if self._file(c).exists()]

    def _file(self, config):
        return self.folder / self.table[config]["folder"] / "data-00000-of-00001.arrow"

    def task(self, config):
        i = self.table[config]
        return Task(config, i["folder"], i["freq"], i["domain"], i["term"], i["horizon"], season_length(i["freq"]), "l2c" in i["folder"], i["folder"])

    def series(self, config):
        """Yield (item_id, variate, start, values) of every univariate series."""
        with pa.memory_map(str(self._file(config))) as src:
            try:
                t = pa.ipc.open_stream(src).read_all()
            except pa.ArrowInvalid:
                t = pa.ipc.open_file(src).read_all()
        starts = t.column("start").to_pylist() if "start" in t.column_names else [None] * t.num_rows
        for item, start, target in zip(t.column("item_id").to_pylist(), starts, t.column("target").to_pylist()):
            start = str(start[0] if isinstance(start, list) else start or "2000-01-01")
            rows = target if target and isinstance(target[0], list) else [target]
            for v, y in enumerate(rows):
                yield str(item), str(v), start, np.asarray(y, dtype=np.float64)

    def windows(self, config, split):
        i = self.table[config]
        H, w = i["horizon"], i["test_windows"]
        for item, var, start, y in self.series(config):
            n = len(y)
            origins = [(k, n - H * (w - k)) for k in range(w)] if split == "test" else [(0, n - H * (w + OFFSET[split]))]
            for k, o in origins:
                if o >= 1:
                    yield Window(item, var, k, o, y[:o], y[o:o + H], start)

    def reference(self, configs=None):
        """Seasonal naive scores used by the paper (configs/gift_eval_seasonal_naive.csv); computed if not listed there."""
        configs = list(configs or self.configs())
        f = paths.configs() / "gift_eval_seasonal_naive.csv"
        stored = pd.read_csv(f).set_index("config") if f.exists() else pd.DataFrame(columns=["mase", "crps"])
        if not paths.is_demo() and self.table is GIFT_EVAL_DATASETS and set(configs) <= set(stored.index):
            return stored.loc[configs, ["mase", "crps"]]
        return super().reference(configs)

    def load(self, config, split, models=None):
        out = super().load(config, split, *([models] if models else []))
        if not paths.is_demo() and self.table is GIFT_EVAL_DATASETS and models is None:
            out.ms = np.tile(settings.model_ms("gift_eval"), (len(out), 1))   # one mean time per model, as in the paper
        return out
