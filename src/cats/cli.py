"""The `cats` command."""
import argparse
import logging
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from cats import MODELS, SPLITS, __version__, paths  # noqa: E402

BENCHMARKS = ["gift_eval", "fev_bench"]
log = logging.getLogger("cats")


def download(a):
    from cats.download import SOURCES
    print(f"data in {SOURCES[a.data]()}")


def generate(a):
    from cats.synthetic import generic, matched
    if a.kind == "generic":
        out = generic.generate(a.n, a.start)
    else:
        out = matched.generate(a.n, a.evaluations)
    log.info("series written to %s", out)


def forecast(a):
    from cats.benchmarks import get
    from cats.forecasters.run import forecast as run
    b = get(a.data)
    models = MODELS if a.model == "all" else [a.model]
    if len(models) > 1 and not a.stand_in:
        log.info("the models need different Python environments; run one --model at a time if an import fails")
    for m in models:
        for split in ["training"] if a.data.startswith("synthetic") else a.split:
            run(b, m, split, a.configs, a.stand_in, a.overwrite)


def characterize(a):
    from cats.benchmarks import get
    from cats.characteristics.compute import characterize as run
    for split in a.split:
        run(get(a.data), split, a.configs, full=a.all, overwrite=a.overwrite)


def train(a):
    from cats.benchmarks import Synthetic, get
    from cats.selector import training
    if a.on == "synthetic":
        s = training.train_on_synthetic(Synthetic(a.kind), a.n, a.start, tune=a.tune, trials=a.trials, max_rounds=a.max_rounds, name=a.name)
    else:
        fev = a.on == "fev_bench"
        s = training.train_on_benchmark(get(a.on), tune=a.tune, eliminate_first=a.eliminate, early_stopping=fev and not a.tune, trials=a.trials,
                                        max_rounds=a.max_rounds, configs=a.configs, name=a.name, wide_c=not fev)
    print(f"{len(s.characteristics)} characteristics, {s.rounds} rounds, T = {s.T:.2f}, c = {s.c:.2f}")
    print(f"saved to {s.save(paths.results() / 'selectors' / s.name)}")


def _selector(name):
    from cats.selector import Selector
    folder = paths.results() / "selectors" / name
    return Selector.load(folder if folder.exists() else name)


def predict(a):
    from cats.predict import predict_file
    out = predict_file(_selector(a.selector), a.input, a.horizon, a.freq, a.domain, a.forecasts)
    if a.output:
        out.to_csv(a.output, index=False) if a.output.endswith(".csv") else out.to_parquet(a.output, index=False)
        print(f"{len(out)} rows written to {a.output}")
    else:
        print(out.to_string(index=False))


def evaluate(a):
    from cats.benchmarks import get
    from cats.evaluation import compare, summary
    from cats.evaluation.run import evaluate as run
    b = get(a.on)
    per = run(b, {n.rstrip("/\\").replace("\\", "/").split("/")[-1]: _selector(n) for n in a.selector}, a.configs, a.baselines, a.timerouter)
    ref = b.reference(sorted(per.config.unique()))
    t = summary(per, ref)
    print(t.round(4).to_string())
    out = paths.results() / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    per.to_csv(out / f"{b.name}_per_config.csv", index=False)
    t.to_csv(out / f"{b.name}_summary.csv")
    if a.selector and len(t) > 1:
        first = t.index[-len(a.selector)]
        c = compare(per, first, [m for m in t.index if m not in (first, "Oracle")], ref)
        c.to_csv(out / f"{b.name}_significance.csv", index=False)
        if a.significance:
            print("\n" + c.round(4).to_string(index=False))
    print(f"\ntables saved in {out}")


def demo(a):
    from cats.demo import make
    make()
    print(f"\ndemo ready. Next:\n  cats train --on gift_eval --home {paths.home()}\n"
          f"  cats evaluate --on gift_eval --selector cats_gift_eval --baselines --home {paths.home()}")


def parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--home", help="folder that holds data/, forecasts/ and results/ (default: CATS_HOME, else the current folder)")
    p = argparse.ArgumentParser(prog="cats", description="CATS: choose among time series foundation models before running any of them.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, function, text):
        q = sub.add_parser(name, help=text, description=text, parents=[common])
        q.set_defaults(function=function)
        return q

    q = add("download", download, "download the data of a benchmark")
    q.add_argument("--data", required=True, choices=BENCHMARKS)

    q = add("generate", generate, "generate synthetic series")
    q.add_argument("--n", type=int, default=30000, help="number of series (default 30000)")
    q.add_argument("--start", type=int, default=0, help="number of the first series (generic only)")
    q.add_argument("--kind", choices=["generic", "matched"], default="generic",
                   help="generic: random parameters; matched: imitate GIFT-Eval validation windows (needs their characteristics)")
    q.add_argument("--evaluations", type=int, default=300, help="search effort for each matched series")

    q = add("forecast", forecast, "run a foundation model and store its forecasts")
    q.add_argument("--model", required=True, choices=MODELS + ["all"])
    q.add_argument("--data", required=True, choices=BENCHMARKS + ["synthetic", "synthetic_matched"])
    q.add_argument("--split", nargs="+", choices=SPLITS, default=["training", "validation", "test"],
                   help="windows to forecast (ignored for synthetic series); extra is only needed by the FairAMO baseline")
    q.add_argument("--configs", nargs="+", help="only these configurations or tasks")
    q.add_argument("--stand-in", action="store_true", help="simple method instead of the model, to try the command without a GPU")
    q.add_argument("--overwrite", action="store_true", help="compute again what is already stored")

    q = add("characterize", characterize, "compute the characteristics of the windows")
    q.add_argument("--data", required=True, choices=BENCHMARKS)
    q.add_argument("--split", nargs="+", choices=SPLITS, default=["training", "validation", "test"])
    q.add_argument("--configs", nargs="+", help="only these configurations or tasks")
    q.add_argument("--all", action="store_true", help="every candidate characteristic instead of the 38 of the paper (needed by --eliminate)")
    q.add_argument("--overwrite", action="store_true", help="compute again what is already stored")

    q = add("train", train, "train a selector and choose its thresholds")
    q.add_argument("--on", required=True, choices=BENCHMARKS + ["synthetic"], help="training data: past windows of a benchmark, or synthetic series")
    q.add_argument("--n", type=int, default=30000, help="synthetic series to use")
    q.add_argument("--start", type=int, default=0, help="first synthetic series to use")
    q.add_argument("--kind", choices=["generic", "matched"], default="generic", help="kind of synthetic series")
    q.add_argument("--tune", action="store_true", help="search the XGBoost settings again instead of using those of the paper")
    q.add_argument("--trials", type=int, default=100, help="Optuna trials with --tune")
    q.add_argument("--max-rounds", type=int, default=500, help="most boosting rounds with --tune")
    q.add_argument("--eliminate", action="store_true", help="start from the 885 characteristics and run the elimination")
    q.add_argument("--configs", nargs="+", help="only these configurations or tasks")
    q.add_argument("--name", help="name of the saved selector (default: cats_gift_eval, cats_fev_bench or cats_syn)")

    q = add("predict", predict, "choose the models for your own series")
    q.add_argument("--selector", required=True, help="name in results/selectors, or a folder")
    q.add_argument("--input", required=True, help="csv or parquet file with the columns item_id, timestamp (optional), target")
    q.add_argument("--horizon", type=int, required=True, help="number of steps to forecast")
    q.add_argument("--freq", required=True, help="frequency, in the style of GIFT-Eval: 5T, 15T, H, D, W-SUN, M, Q-DEC, A-DEC")
    q.add_argument("--domain", default="", help="Econ/Fin, Energy, Healthcare, Nature, Sales, Transport or Web/CloudOps (optional)")
    q.add_argument("--forecasts", help="folder with one <model>.parquet per model (item_id, step, q0.1 ... q0.9): also blend them")
    q.add_argument("--output", help="csv or parquet file to write (default: print)")

    q = add("evaluate", evaluate, "score selectors and baselines on the test windows")
    q.add_argument("--on", required=True, choices=BENCHMARKS)
    q.add_argument("--selector", nargs="*", default=[], help="names in results/selectors, or folders")
    q.add_argument("--baselines", action="store_true", help="also averages, oracle, FairAMO and TSOrchestra")
    q.add_argument("--timerouter", action="store_true", help="also TimeRouter, with --baselines (downloads its router, about 170 MB)")
    q.add_argument("--significance", action="store_true", help="print the paired bootstrap of the first selector against the others")
    q.add_argument("--configs", nargs="+", help="only these configurations or tasks")

    add("demo", demo, "build a small artificial example to try everything without a GPU")
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if a.home:
        os.environ["CATS_HOME"] = a.home
    try:
        a.function(a)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        sys.exit(f"cats {a.command}: {e}")


if __name__ == "__main__":
    main()
