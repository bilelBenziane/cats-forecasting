"""What the experiments share: trained selectors, scored settings, amount of work."""
import logging

import pandas as pd

from cats import paths
from cats.benchmarks import Synthetic, get
from cats.evaluation.run import test_probabilities
from cats.evaluation.scores import Scoreboard, summary
from cats.evaluation.significance import compare
from cats.selector import Selector
from cats.selector.training import train_on_benchmark, train_on_synthetic

log = logging.getLogger("cats")
LABEL = {"gift_eval": "GIFT-Eval", "fev_bench": "fev-bench"}


def budget():
    """Optuna trials, sizes of the synthetic sets and samples of the paper; much smaller in a demo folder."""
    if paths.is_demo():
        return dict(trials=2, max_rounds=50, sizes=[60, 120], samples=2, pool=200, extra=[60, 120], matched=[40], steps=4)
    return dict(trials=100, max_rounds=500, sizes=[250, 500, 1000, 2000, 5000, 10000, 20000, 30000], samples=5, pool=60000,
                extra=[10000, 30000, 60000], matched=[1000, 5000, 10000, 20000, 30000], steps=None)


def cats_selector(benchmark, retrain=False):
    """CATS for a benchmark: read from results/selectors, or trained with the settings of the paper and saved there."""
    name = f"cats_{benchmark.name}"
    folder = paths.results() / "selectors" / name
    if (folder / "selector.json").exists() and not retrain:
        return Selector.load(folder)
    fev = benchmark.name == "fev_bench"
    s = train_on_benchmark(benchmark, early_stopping=fev, wide_c=not fev, name=name)
    s.save(folder)
    return s


def cats_syn_selector(retrain=False):
    """CATS-Syn, trained once on 30,000 synthetic series and used on both benchmarks."""
    folder = paths.results() / "selectors" / "cats_syn"
    if (folder / "selector.json").exists() and not retrain:
        return Selector.load(folder)
    n = len(Synthetic().files()) * 100
    s = train_on_synthetic(Synthetic(), min(n, 30000))
    s.save(folder)
    return s


def benchmarks_ready():
    """The benchmarks that have the test forecasts of the four models."""
    out = []
    for name in LABEL:
        try:
            b = get(name)
            if b.available("test"):
                out.append(b)
        except FileNotFoundError:
            pass
    if not out:
        raise FileNotFoundError("no benchmark has stored test forecasts; see the README, or run `cats demo` for a small example")
    return out


def score_rules(benchmark, selector, rules):
    """Score several ways to use the same probabilities on the test windows.

    rules: {name: function(P, ForecastSet, rows) -> (weights, models run)}. Returns the scores per configuration.
    """
    board = Scoreboard()
    for cfg in benchmark.available("test"):
        f = benchmark.load(cfg, "test").to_score()
        if not len(f):
            continue
        P, char_ms, select_ms = test_probabilities(benchmark, selector, f)
        for name, rule in rules.items():
            W, runs = rule(P, f)
            board.add(name, f, W=W, runs=runs, char_ms=char_ms, select_ms=select_ms)
    return board.per_config()


def threshold_rule(T, c):
    from cats.selector import rule
    return lambda P, f: (rule.weights(P, T, c, f.finite), rule.models_to_run(P, T, c))


def table(per_config, benchmark, against=None):
    """Summary of a benchmark, with the result of the paired bootstrap against one method if asked."""
    ref = benchmark.reference(sorted(per_config.config.unique()))
    t = summary(per_config, ref)
    if against is not None:
        r = compare(per_config, against, [m for m in t.index if m != against], ref).set_index(["against", "metric"]).result
        for m in ("MASE", "CRPS"):
            t[f"{against} vs. it, {m}"] = [r.get((x, m), "") for x in t.index]
    return t


def save(df, name):
    out = paths.results() / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv")
    return df


def side_by_side(tables, columns):
    """One table with a block of columns per benchmark."""
    return pd.concat({LABEL[k]: t[list(columns)].rename(columns=columns) for k, t in tables.items()}, axis=1)




COLUMNS = {"models_per_window": "Model runs", "mase": "MASE", "crps": "CRPS", "inference_ms": "Inference (ms)"}
