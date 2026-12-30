"""Training recipes: CATS (past windows of a benchmark) and CATS-Syn (synthetic series only)."""
import logging

import numpy as np
import pandas as pd

from cats import MODELS, paths, settings
from cats.benchmarks.base import KEYS
from cats.characteristics.elimination import Costs, eliminate
from cats.selector.model import Selector, fit_xgboost, predict
from cats.selector.tuning import C_GRID, C_GRID_WIDE, Tuning, choose_thresholds, tune_xgboost

log = logging.getLogger("cats")


def labelled_windows(benchmark, split, configs=None, full=False):
    """Characteristics of the windows of a split, the MASE of each model and the label (index of the best model).

    Windows where one of the four models has no valid MASE are left out.
    """
    parts = []
    for cfg in configs or benchmark.available(split):
        M = benchmark.labels(cfg, split)
        M = M[np.isfinite(M[MODELS].to_numpy(float)).all(1)]
        d = benchmark.characteristics(cfg, split, full)
        d = d[[c for c in d.columns if not c.startswith("ms__")]].merge(M, on=KEYS, how="inner", validate="one_to_one")
        if len(d):
            parts.append(d.assign(config=cfg))
    if not parts:
        raise FileNotFoundError(f"no {split} windows of {benchmark.name} with stored forecasts; run `cats forecast` and `cats characterize`")
    D = pd.concat(parts, ignore_index=True)
    D["label"] = D[MODELS].to_numpy(float).argmin(1)
    return D


def tuning_windows(benchmark, split, selector, configs=None, full=False):
    """Validation windows with their forecasts, ready for tuning. Same filter as labelled_windows."""
    X, y, sets, n = [], [], [], 0
    for cfg in configs or benchmark.available(split):
        f = benchmark.load(cfg, split)
        f = f.take(np.isfinite(f.mase()).all(1))
        if not len(f):
            continue
        d = f.keys[KEYS].merge(benchmark.characteristics(cfg, split, full), on=KEYS, how="left", validate="one_to_one")
        X.append(selector.inputs(d))
        y.append(f.mase().argmin(1))
        sets.append((f, np.arange(n, n + len(f))))
        n += len(f)
    return Tuning(pd.concat(X, ignore_index=True), np.concatenate(y), sets)


def train_on_benchmark(benchmark, base="cats_gift_eval", tune=False, eliminate_first=False, early_stopping=False, trials=100, max_rounds=500,
                       configs=None, name=None, wide_c=True):
    """Train CATS on the training windows and choose T and c on the validation windows.

    Without options, the XGBoost settings and the 38 characteristics of configs/<base>.json are used.
    tune: search the XGBoost settings again. eliminate_first: start from the 885 characteristics and run the elimination
    (needs `cats characterize --all`). early_stopping: choose the number of rounds on the validation windows.
    """
    s = settings.load(base)
    table = settings.characteristic_costs()
    names = list(table.characteristic) if eliminate_first else s["characteristics"]
    sel = Selector(names, s["params"], s["rounds"], name=name or f"cats_{benchmark.name}")
    D = labelled_windows(benchmark, "training", configs, eliminate_first)
    V = tuning_windows(benchmark, "validation", sel, configs, eliminate_first)
    X, y = sel.inputs(D), D.label.to_numpy()
    log.info("%d training windows, %d validation windows, %d characteristics", len(D), len(V.X), len(names))
    if tune:
        out = paths.results() / "tuning"
        out.mkdir(parents=True, exist_ok=True)
        sel.params, sel.rounds, trials_ = tune_xgboost(X, y, V, trials, max_rounds, storage=f"sqlite:///{(out / (sel.name + '.db')).as_posix()}")
        trials_.to_csv(out / f"{sel.name}_trials.csv", index=False)
    if eliminate_first:
        sel.fit(D, y)
        T, c, _ = choose_thresholds(V, predict(sel.model, V.X), c_grid=C_GRID)
        steps, keep = eliminate(X, y, V, sel.params, sel.rounds, T, c, Costs(table))
        paths.results().mkdir(parents=True, exist_ok=True)
        steps.to_csv(paths.results() / f"{sel.name}_elimination.csv", index=False)
        sel.characteristics, V.X = keep, V.X[keep]
    if early_stopping:
        sel.model = fit_xgboost(sel.inputs(D), y, sel.params, 2000, V.X, V.y)
        sel.rounds = int(sel.model.best_iteration + 1)
    else:
        sel.fit(D, y)
    return finish(sel, V, wide_c, training_windows=len(D), validation_windows=len(V.X))


def finish(sel, tuning, wide_c=True, **info):
    sel.T, sel.c, grid = choose_thresholds(tuning, predict(sel.model, tuning.X), c_grid=C_GRID_WIDE if wide_c else C_GRID)
    sel.info = info
    sel.grid = grid
    log.info("%s: %d rounds, %d characteristics, T = %.2f, c = %.2f", sel.name, sel.rounds, len(sel.characteristics), sel.T, sel.c)
    return sel


def held_out(configs, share=0.2, seed=0):
    """Frequency and term groups kept for tuning (3 of 17 in the paper)."""
    configs = np.array(sorted(set(configs)))
    k = max(1, int(round(share * len(configs))))
    return set(np.random.default_rng(seed).choice(configs, size=k, replace=False).tolist())


def train_on_synthetic(synthetic, n=30000, start=0, base="cats_syn", tune=False, trials=100, max_rounds=500, name=None):
    """Train CATS-Syn. A fifth of the frequency and term groups is held out to choose the settings, T and c."""
    s = settings.load(base)
    S = synthetic.load_series(n, start, s["characteristics"])
    sel = Selector(s["characteristics"], s["params"], s["rounds"], name=name or "cats_syn")
    y = S[[f"mase_{m}" for m in MODELS]].to_numpy(float).argmin(1)
    out = held_out(S.config)
    va = S.config.isin(out).to_numpy()
    V_ = S[va].reset_index(drop=True)
    V = Tuning(sel.inputs(V_), y[va], list(synthetic.forecast_sets(V_)))
    log.info("%d synthetic series for training, %d for tuning (%s)", (~va).sum(), va.sum(), ", ".join(sorted(out)))
    if tune:
        sel.params, sel.rounds, trials_ = tune_xgboost(sel.inputs(S[~va]), y[~va], V, trials, max_rounds)
    sel.fit(S[~va], y[~va])
    return finish(sel, V, training_series=int((~va).sum()), tuning_series=int(va.sum()), held_out=sorted(out), first_series=start)
