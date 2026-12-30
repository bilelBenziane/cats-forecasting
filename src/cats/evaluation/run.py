"""Evaluate selectors and baselines on the test windows of a benchmark."""
import logging
import time

import numpy as np

from cats import MODEL_LABELS, MODELS
from cats.baselines import simple
from cats.baselines.previous import extra_ms
from cats.benchmarks.base import KEYS
from cats.characteristics.compute import mean_ms
from cats.evaluation.scores import Scoreboard

log = logging.getLogger("cats")
PAST = ["extra", "training", "validation"]


def test_probabilities(benchmark, selector, f, split="test"):
    """Probabilities of a selector on the windows of a ForecastSet, the time of the characteristics and of the prediction
    (ms per window)."""
    d = f.keys[KEYS].merge(benchmark.characteristics(f.config, split), on=KEYS, how="left", validate="one_to_one")
    t0 = time.perf_counter()
    P = selector.probabilities(d)
    return P, mean_ms(d), (time.perf_counter() - t0) * 1000 / max(len(f), 1)


def evaluate(benchmark, selectors=None, configs=None, baselines=True, timerouter=True, models=True):
    """Score everything on the test windows. selectors: {name: Selector}. Returns one row per method and configuration.

    baselines: averages, oracle, FairAMO and TSOrchestra (they need the forecasts of the past windows).
    timerouter: also the released router, downloaded from Hugging Face.
    """
    board = Scoreboard()
    configs = list(configs or benchmark.available("test"))
    if not configs:
        raise FileNotFoundError(f"no configuration of {benchmark.name} has the test forecasts of the four models; run `cats forecast`")
    for i, cfg in enumerate(configs):
        f = benchmark.load(cfg, "test").to_score()
        if not len(f):
            continue
        everything = np.ones((len(f), len(MODELS)), bool)
        if models:
            for j, m in enumerate(MODELS):
                board.add(MODEL_LABELS[m], f, W=simple.single(f, j))
            board.add("Oracle", f, W=simple.oracle(f))
        if baselines:
            board.add("Equal average", f, W=simple.equal_average(f), runs=everything)
            board.add("Median", f, F=simple.median(f), valid=f.finite.any(1), runs=everything)
            past = {s: benchmark.load(cfg, s).to_score() for s in PAST if cfg in set(benchmark.available(s))}
            board.add("FairAMO", f, W=simple.single(f, simple.fairamo(list(past.values()))))
            if "validation" in past:
                from cats.baselines.tsorchestra import tsorchestra
                t0 = time.perf_counter()
                F, valid, prev = tsorchestra(f, past["validation"])
                board.add("TSOrchestra", f, F=F, valid=valid, runs=everything, select_ms=(time.perf_counter() - t0) * 1000 / len(f),
                          extra_model_ms=extra_ms(f, past["validation"], prev))
                if timerouter:
                    from cats.baselines.timerouter import load_router
                    from cats.baselines.timerouter import timerouter as route
                    router = load_router()
                    t0 = time.perf_counter()
                    F, prev = route(benchmark, f, past["validation"], router)
                    board.add("TimeRouter", f, F=F, valid=f.finite.any(1), runs=everything,
                              select_ms=(time.perf_counter() - t0) * 1000 / len(f), extra_model_ms=extra_ms(f, past["validation"], prev))
        for name, s in (selectors or {}).items():
            P, char_ms, select_ms = test_probabilities(benchmark, s, f)
            board.add(name, f, W=s.weights(P, f.finite), runs=s.models_to_run(P), char_ms=char_ms, select_ms=select_ms)
        log.info("%d/%d %s: %d test windows scored", i + 1, len(configs), cfg, len(f))
    return board.per_config()
