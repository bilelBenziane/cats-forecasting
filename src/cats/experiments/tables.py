"""Tables 1, 2 and 3: accuracy, time per test window, and what each method needs before its first forecast."""
import pandas as pd

from cats import MODELS, paths
from cats.benchmarks import Synthetic
from cats.evaluation.run import evaluate
from cats.evaluation.significance import compare
from cats.experiments.common import LABEL, benchmarks_ready, cats_selector, cats_syn_selector, table

ORDER = ["Sundial", "PatchTST-FM", "Chronos-2", "FlowState", "Oracle", "Equal average", "Median", "FairAMO", "TSOrchestra", "TimeRouter",
         "CATS-Syn", "CATS"]


def main_results(timerouter=True, retrain=False, recompute=False):
    """Scores of every method on every configuration of the benchmarks that are ready: {benchmark: per configuration}.

    The scores are stored in results/tables, because Tables 1 and 2 use the same run.
    """
    out = {}
    for b in benchmarks_ready():
        f = paths.results() / "tables" / f"main_{b.name}.csv"
        if f.exists() and not (retrain or recompute):
            out[b.name] = pd.read_csv(f)
            continue
        selectors = {"CATS": cats_selector(b, retrain)}
        if Synthetic().files():
            selectors["CATS-Syn"] = cats_syn_selector(retrain)
        out[b.name] = evaluate(b, selectors, timerouter=timerouter)
        f.parent.mkdir(parents=True, exist_ok=True)
        out[b.name].to_csv(f, index=False)
    return out


def _by_benchmark(results):
    from cats.benchmarks import get
    for name, per in results.items():
        yield name, table(per, get(name))


def table_1(results):
    """Model runs, MASE and CRPS."""
    out = {LABEL[n]: t.rename(columns=dict(models_per_window="Model runs", mase="MASE", crps="CRPS"))[["Model runs", "MASE", "CRPS"]]
           for n, t in _by_benchmark(results)}
    t = pd.concat(out, axis=1)
    return t.loc[[m for m in ORDER if m in t.index]]


def table_2(results):
    """Average time per test window (ms)."""
    names = dict(characteristics_ms="Characteristics", selection_ms="Selection", inference_ms="Inference", total_ms="Total")
    t = pd.concat({LABEL[n]: t.rename(columns=names)[list(names.values())] for n, t in _by_benchmark(results)}, axis=1)
    return t.loc[[m for m in ORDER if m in t.index and m != "Oracle"]]


def significance(results, method="CATS"):
    """Paired bootstrap of one method against all the others."""
    from cats.benchmarks import get
    out = []
    for name, per in results.items():
        others = [m for m in ORDER if m in set(per.method) and m not in (method, "Oracle")]
        out.append(compare(per, method, others, get(name).reference(sorted(per.config.unique()))).assign(benchmark=LABEL[name]))
    return pd.concat(out, ignore_index=True)


def _stored(files_of):
    """Windows and GPU hours of the four models in a list of stored forecast files."""
    n, ms = 0, 0.0
    for m in MODELS:
        for f in files_of(m):
            d = pd.read_parquet(f, columns=["inference_ms"])
            ms += float(d.inference_ms.sum())
            n += len(d) if m == MODELS[0] else 0
    return n, ms / 3.6e6


def table_3():
    """Training windows and GPU hours, counted in the stored forecasts of the past windows."""
    splits = {"FairAMO": ["extra", "training", "validation"], "TSOrchestra": ["validation"], "CATS": ["training", "validation"]}
    rows = {}
    for b in benchmarks_ready():
        for method, use in splits.items():
            n, h = _stored(lambda m: [f for s in use for c in b.present() if (f := b.forecast_file(m, c, s)).exists()])
            rows.setdefault(method, {}).update({(LABEL[b.name], "Training windows"): n, (LABEL[b.name], "Foundation models (GPU hours)"): h})
    s = Synthetic()
    files = s.files()[:300]
    if files:
        n, h = _stored(lambda m: [f for c in files if (f := s.forecast_file(m, c.stem)).exists()])
        rows["CATS-Syn (trained once, for both)"] = {(LABEL[b.name], k): v for b in benchmarks_ready()
                                                     for k, v in (("Training windows", n), ("Foundation models (GPU hours)", h))}
    return pd.DataFrame(rows).T


