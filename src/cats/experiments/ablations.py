"""Ablations 5.3.1 to 5.3.5: the confidence rule, the characteristics, the confidence, cheaper thresholds, a learned gate."""
import logging

import numpy as np
import pandas as pd

from cats import paths, settings
from cats.benchmarks.base import KEYS
from cats.characteristics.elimination import Costs, eliminate
from cats.evaluation.run import test_probabilities
from cats.evaluation.scores import Scoreboard, summary
from cats.experiments.common import COLUMNS, benchmarks_ready, budget, cats_selector, score_rules, side_by_side, table, threshold_rule
from cats.selector import gate, rule
from cats.selector.model import Selector, predict
from cats.selector.training import labelled_windows, tuning_windows
from cats.selector.tuning import C_GRID_STUDY, T_GRID_STUDY, threshold_grid

log = logging.getLogger("cats")
C_SWEEP = [0.0, 0.05, 0.10, 0.15, 0.175, 0.20, 0.21, 0.22, 0.23, 0.24, 0.25, 0.275, 0.30, 0.35, 0.40, 0.45, 0.50]
T_SWEEP = [0.0, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.44, 0.48, 0.51, 0.55, 0.60, 0.70, 2.0]
CUTOFF_SWEEP = [0.0, 0.20, 0.25, 0.30, 0.35, 0.40, 0.44, 0.48, 0.52, 0.56, 0.60, 0.65, 0.70, 0.80, 1.01]
BINS = [.25, .30, .35, .40, .45, .50, .55, .60, .65, .70, 1.01]


# ---------------------------------------------------------------- 5.3.1
def _equal(P, f):
    W = f.finite / np.maximum(f.finite.sum(1, keepdims=True), 1)
    return W, np.ones(P.shape, bool)


def confidence_rule():
    """Table 4. The same trained selector, with four ways to use its probabilities. Returns (table, significance)."""
    out, tests = {}, {}
    for b in benchmarks_ready():
        s = cats_selector(b)
        per = score_rules(b, s, {"Most likely model only": threshold_rule(0.0, 0.0), "All four, equal weights": _equal,
                                 "All four, probability weights": threshold_rule(2.0, 0.0), "Confidence rule (CATS)": threshold_rule(s.T, s.c)})
        out[b.name] = t = table(per, b, against="Confidence rule (CATS)")
        tests[b.name] = t[[c for c in t if " vs. " in c]].iloc[:-1]
    return side_by_side(out, COLUMNS), tests


# ---------------------------------------------------------------- 5.3.2
def number_of_characteristics(benchmark, T=0.39, c=0.20):
    """Table 5 and Figure 2. Runs the elimination again from the 885 characteristics and scores each step on the test windows.

    The step is chosen on the validation windows; the test scores are only reported. Needs `cats characterize --all` for
    the training, validation and test splits. T and c are the same at every step.
    """
    s = settings.load("cats_gift_eval")
    costs = settings.characteristic_costs()
    sel = Selector(costs.characteristic, s["params"], s["rounds"])
    D, V = labelled_windows(benchmark, "training", full=True), tuning_windows(benchmark, "validation", sel, full=True)
    tests = []
    for cfg in benchmark.available("test"):
        f = benchmark.load(cfg, "test").to_score()
        if len(f):
            d = f.keys[KEYS].merge(benchmark.characteristics(cfg, "test", True), on=KEYS, how="left", validate="one_to_one")
            tests.append((f, sel.inputs(d)))
    ref = benchmark.reference([f.config for f, _ in tests])

    def on_test(names, model):
        board = Scoreboard()
        for f, X in tests:
            P = predict(model, X[names])
            board.add("x", f, W=rule.weights(P, T, c, f.finite), runs=rule.models_to_run(P, T, c))
        t = summary(board.per_config(), ref).iloc[0]
        return dict(test_mase=t.mase, test_crps=t.crps, test_models=t.models_per_window, test_inference_ms=t.inference_ms)

    share = 0.10 if budget()["steps"] is None else 0.5
    steps, _ = eliminate(sel.inputs(D), D.label.to_numpy(), V, s["params"], s["rounds"], T, c, Costs(costs), share, on_test)
    out = paths.results() / "tables"
    out.mkdir(parents=True, exist_ok=True)
    steps.to_csv(out / "elimination.csv", index=False)
    return steps


# ---------------------------------------------------------------- 5.3.3
def _first_choice(benchmark):
    """Confidence, whether the first choice is the best model, and the series of every test window."""
    s, parts = cats_selector(benchmark), []
    for cfg in benchmark.available("test"):
        f = benchmark.load(cfg, "test").to_score()
        f = f.take(np.isfinite(f.mase()).all(1))
        if not len(f):
            continue
        P = test_probabilities(benchmark, s, f)[0]
        parts.append(pd.DataFrame(dict(series=cfg + "|" + f.keys.item_id + "|" + f.keys.variate, confidence=P.max(1).astype(float),
                                       win=(P.argmax(1) == f.mase().argmin(1)).astype(float))))
    return pd.concat(parts, ignore_index=True), s.T


def confidence_reliability(benchmark, resamples=1000):
    """Table 6 and Figure 3: how often the first choice is the best model, by confidence, with a bootstrap over series.

    Returns (table below and above T, table by confidence, T).
    """
    d, T = _first_choice(benchmark)
    g = pd.cut(d.confidence, BINS, right=False, labels=False).to_numpy()
    k, (_, series) = len(BINS) - 1, np.unique(d.series, return_inverse=True)
    S = series.max() + 1
    N = np.bincount(series * k + g, minlength=S * k).reshape(S, k)
    W = np.bincount(series * k + g, d.win, S * k).reshape(S, k)
    rng, B = np.random.default_rng(0), []
    with np.errstate(invalid="ignore", divide="ignore"):
        for _ in range(resamples):
            w = np.bincount(rng.integers(0, S, S), minlength=S).astype(float)
            B.append((w @ W) / (w @ N))
        n = N.sum(0)
        bins = pd.DataFrame(dict(windows=n, confidence=np.bincount(g, d.confidence, k) / n, win_rate=W.sum(0) / n))
    bins = bins.assign(low=np.nanpercentile(B, 2.5, axis=0), high=np.nanpercentile(B, 97.5, axis=0))[n > 0]
    masks = {"Below T": d.confidence < T, "At or above T": d.confidence >= T, "All": d.confidence > 0}
    halves = pd.DataFrame({k: {"Windows": int(m.sum()), "Share (%)": 100 * m.mean(), "Confidence (%)": 100 * d.confidence[m].mean(),
                               "First choice is the best (%)": 100 * d.win[m].mean()} for k, m in masks.items()}).T
    return halves, bins, T


# ---------------------------------------------------------------- 5.3.4
def _cheapest(grid, current, tolerance):
    """Cheapest row that loses at most `tolerance` on MASE and on CRPS on the validation windows; None if there is none."""
    ok = grid[(grid.mase <= current.mase * (1 + tolerance) + 1e-12) & (grid.crps <= current.crps * (1 + tolerance) + 1e-12)]
    return None if ok.empty else ok.sort_values(["models", "ms", "mase"]).iloc[0]


def _validation(benchmark, s):
    V = tuning_windows(benchmark, "validation", s)
    P = predict(s.model, V.X)
    g = threshold_grid(V, P, T_GRID_STUDY, C_GRID_STUDY)
    return V, P, g, g[np.isclose(g["T"], s.T) & np.isclose(g.c, s.c)].iloc[0]


def cheaper_thresholds(tolerance=0.005):
    """Table 7: the cheapest pair (T, c) that loses at most 0.5% on validation, measured on the test windows."""
    out, chosen = {}, {}
    for b in benchmarks_ready():
        s = cats_selector(b)
        _, _, g, current = _validation(b, s)
        x = _cheapest(g, current, tolerance)
        chosen[b.name] = (float(x["T"]), float(x.c))
        per = score_rules(b, s, {"CATS, cheaper thresholds": threshold_rule(*chosen[b.name]), "CATS": threshold_rule(s.T, s.c)})
        out[b.name] = table(per, b)
    return side_by_side(out, COLUMNS), chosen


def threshold_sweep(benchmark):
    """Figure 4: test error when c or T moves and the other stays at its value."""
    s = cats_selector(benchmark)
    rules = {("CATS", s.c): threshold_rule(s.T, s.c)}
    rules |= {("c", c): threshold_rule(s.T, c) for c in C_SWEEP} | {("T", T): threshold_rule(T, s.c) for T in T_SWEEP}
    per = score_rules(benchmark, s, {f"{k}|{v}": r for (k, v), r in rules.items()})
    return _curves(table(per, benchmark))


def _curves(t):
    t = t.reset_index()
    t[["curve", "value"]] = t.method.str.split("|", expand=True)
    return t.astype({"value": float})[["curve", "value", "models_per_window", "mase", "crps", "inference_ms"]]


# ---------------------------------------------------------------- 5.3.5
def learned_gate(benchmark, tolerance=0.005):
    """Table 8 and Figure 5: a second XGBoost decides when to blend.

    It is trained on the windows of the selector, with out-of-fold probabilities. The label (MASE, CRPS or both), the cutoff
    and c are chosen on validation: the cheapest gate that keeps both metrics, or else the cheapest within 0.5%.
    Returns (table, curve of the cutoff, the chosen gate).
    """
    s = cats_selector(benchmark)
    D = labelled_windows(benchmark, "training")
    X, y = s.inputs(D), D.label.to_numpy()
    P = gate.out_of_fold(X, y, s.params, s.rounds, gate.fold_of(D.config + "|" + D.item_id + "|" + D.variate))
    labels = {k: np.full(len(D), np.nan) for k in gate.LABELS}
    at = pd.MultiIndex.from_frame(D[["config"] + KEYS])
    for cfg in D.config.unique():
        f = benchmark.load(cfg, "training")
        rows = at.get_indexer(pd.MultiIndex.from_frame(f.keys[KEYS].assign(config=cfg)[["config"] + KEYS]))
        f, rows = f.take(rows >= 0), rows[rows >= 0]
        for k, v in gate.blend_wins(P[rows], f).items():
            labels[k][rows] = v
    Xg = gate.gate_inputs(X, P)
    gates = {k: gate.fit_gate(Xg, v, s.params, s.rounds) for k, v in labels.items() if len(np.unique(v[np.isfinite(v)])) == 2}
    V, Pv, _, current = _validation(benchmark, s)
    score = lambda k, X, P: gates[k].predict_proba(gate.gate_inputs(X, P))[:, 1]
    grid = pd.concat([gate.gate_grid(V, Pv, score(k, V.X, Pv)).assign(label=k) for k in gates], ignore_index=True)
    best = _cheapest(grid, current, 0.0)
    best = _cheapest(grid, current, tolerance) if best is None else best
    chosen = None if best is None else dict(label=best.label, cutoff=float(best.cutoff), c=float(best.c))
    k = chosen["label"] if chosen else next(iter(gates))
    board = Scoreboard()
    for cfg in benchmark.available("test"):
        f = benchmark.load(cfg, "test").to_score()
        if not len(f):
            continue
        d = f.keys[KEYS].merge(benchmark.characteristics(cfg, "test"), on=KEYS, how="left", validate="one_to_one")
        Xt = s.inputs(d)
        Pt = predict(s.model, Xt)
        g = score(k, Xt, Pt)
        board.add("CATS, threshold T", f, W=rule.weights(Pt, s.T, s.c, f.finite), runs=rule.models_to_run(Pt, s.T, s.c))
        settings_ = {f"gate|{t}": (t, 0.20) for t in CUTOFF_SWEEP} | ({"CATS, learned gate": (chosen["cutoff"], chosen["c"])} if chosen else {})
        for name, (t, c) in settings_.items():
            W, runs = gate.gate_weights(Pt, g, t, c, f.finite)
            board.add(name, f, W=W, runs=runs)
    t = table(board.per_config(), benchmark)
    main = [m for m in ("CATS, learned gate", "CATS, threshold T") if m in t.index]
    return t.loc[main, list(COLUMNS)].rename(columns=COLUMNS), _curves(t.drop(index=main)), chosen
