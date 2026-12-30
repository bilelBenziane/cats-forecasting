"""Ablations 5.3.6 to 5.3.8: number of synthetic series, synthetic series added to past data, matched or generic series."""
import logging

import numpy as np
import pandas as pd

from cats import MODELS, paths, settings
from cats.benchmarks import Synthetic, get
from cats.evaluation.run import evaluate
from cats.experiments.common import LABEL, benchmarks_ready, budget, table
from cats.selector.model import Selector, fit_xgboost, predict
from cats.selector.training import labelled_windows, train_on_synthetic, tuning_windows
from cats.selector.tuning import C_GRID, T_GRID, choose_thresholds

log = logging.getLogger("cats")


def _test(selector, benchmark):
    t = table(evaluate(benchmark, {"x": selector}, baselines=False, models=False), benchmark).iloc[0]
    return dict(mase=t.mase, crps=t.crps, models=t.models_per_window)


def _tuned(kind, n, start, benchmarks, folder):
    """Train and tune one synthetic selector (or read it) and test it. Every step uses synthetic series only."""
    if (folder / "test.csv").exists():
        return pd.read_csv(folder / "test.csv")
    b = budget()
    s = train_on_synthetic(Synthetic(kind), n, start, tune=True, trials=b["trials"], max_rounds=b["max_rounds"], name=folder.name)
    s.save(folder)
    rows = pd.DataFrame([dict(benchmark=x.name, series=n, first_series=start, T=s.T, c=s.c, **_test(s, x)) for x in benchmarks])
    rows.to_csv(folder / "test.csv", index=False)
    return rows


def number_of_series(benchmarks=None):
    """Figure 6: CATS-Syn trained on 250 to 30,000 series, five samples per size, each one tuned again (100 trials).

    Sample k of size n starts at series k * (60,000 - n) / 4. Finished runs are read from results/synthetic_sizes, so the
    computation can be stopped and started again.
    """
    b, out = budget(), []
    for k in range(b["samples"]):
        for n in b["sizes"]:
            start = k * (b["pool"] - n) // max(b["samples"] - 1, 1)
            d = _tuned("generic", n, start, benchmarks or benchmarks_ready(), paths.results() / "synthetic_sizes" / f"n{n}_sample{k}")
            out.append(d.assign(sample=k))
    return pd.concat(out, ignore_index=True)


def matched_or_generic():
    """Figure 7, on GIFT-Eval: one training per size on matched series, compared with the generic runs of number_of_series()."""
    g = get("gift_eval")
    matched = pd.concat([_tuned("matched", n, 0, [g], paths.results() / "synthetic_matched" / f"n{n}") for n in budget()["matched"]],
                        ignore_index=True)
    generic = number_of_series()
    return generic[generic.benchmark == "gift_eval"], matched


def _synthetic_rows(selector, n):
    S = Synthetic().load_series(n, 0, selector.characteristics, with_forecasts=False)
    return selector.inputs(S), S[[f"mase_{m}" for m in MODELS]].to_numpy(float).argmin(1)


def _past_rows(selector, benchmark, splits, configs=None):
    D = pd.concat([labelled_windows(benchmark, s, configs) for s in splits], ignore_index=True)
    return selector.inputs(D), D.label.to_numpy()


def extra_training_data(benchmark):
    """Table 9: CATS trained on past data, with synthetic series or the other benchmark added.

    All rows use the 37 characteristics of CATS-Syn and the XGBoost settings of CATS. The number of rounds (at most 1,500)
    and the thresholds are chosen on the validation windows of the tested benchmark.
    """
    params, names = settings.load("cats_gift_eval")["params"], settings.load("cats_syn")["characteristics"]
    base = Selector(names, params, 1500)
    V = tuning_windows(benchmark, "validation", base)
    own = _past_rows(base, benchmark, ["training"])
    sizes = budget()["extra"]
    syn = {n: _synthetic_rows(base, n) for n in sizes}
    variants = {"Past data of the tested benchmark": [own]} | {f"+ {n:,} synthetic series": [own, syn[n]] for n in sizes}
    other = next((b for b in benchmarks_ready() if b.name != benchmark.name), None)
    if other is not None:
        if other.name == "fev_bench":       # only the tasks that share no data source with GIFT-Eval, all three past windows
            tasks = [t for t in other.not_in_gift_eval() if all(t in other.available(s) for s in ("extra", "training", "validation"))]
            extra = _past_rows(base, other, ["extra", "training", "validation"], tasks)
        else:
            extra = _past_rows(base, other, ["training", "validation"])
        variants["Past data of both benchmarks"] = [own, extra]
    rows, score = [], {}

    def run(name, parts):
        X, y = pd.concat([p[0] for p in parts], ignore_index=True), np.concatenate([p[1] for p in parts])
        s = Selector(names, params, 1500, name=name)
        s.model = fit_xgboost(X, y, params, 1500, V.X, V.y)
        s.T, s.c, grid = choose_thresholds(V, predict(s.model, V.X), T_GRID[::5], C_GRID)
        score[name] = grid.mase.min()
        rows.append(dict(method=name, training_windows=len(y), rounds=int(s.model.best_iteration + 1), T=s.T, c=s.c, **_test(s, benchmark)))
        log.info("%s, %s: done", LABEL[benchmark.name], name)

    for name, parts in variants.items():
        run(name, parts)
    if other is not None:
        n = min(sizes, key=lambda n: score[f"+ {n:,} synthetic series"])    # best size on the validation windows
        run(f"Both benchmarks + {n:,} synthetic series", [own, extra, syn[n]])
    return pd.DataFrame(rows).set_index("method")
