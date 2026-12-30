"""Learned gate (ablation 5.3.5): a second XGBoost decides between running the first choice and blending, instead of T."""
import zlib

import numpy as np
import pandas as pd

from cats.evaluation.metrics import score_weights
from cats.selector import rule
from cats.selector.model import fit_xgboost, predict
from cats.selector.tuning import C_GRID_STUDY, switch_sums, table_from_sums, window_terms

CUTOFFS = [round(x, 2) for x in np.arange(0.0, 1.0101, 0.01)]
LABELS = ["mase", "crps", "both"]
C_LABEL = 0.20


def fold_of(names, k=5):
    """Fold of each series, from its name, so that all windows of a series are in the same fold."""
    return np.array([zlib.crc32(str(x).encode()) % k for x in names])


def out_of_fold(X, y, params, rounds, folds):
    """Probabilities of the selector on its own training windows, each predicted by a model that did not see its series."""
    P = np.zeros((len(X), 4))
    for k in np.unique(folds):
        P[folds == k] = predict(fit_xgboost(X[folds != k], y[folds != k], params, rounds), X[folds == k])
    return P


def gate_inputs(X, P):
    """The characteristics and four numbers computed from the probabilities."""
    s = np.sort(P, 1)[:, ::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.nansum(np.where(P > 0, P * np.log(P), 0.0), 1)
    return pd.concat([X.reset_index(drop=True), pd.DataFrame({"gate_pmax": s[:, 0], "gate_p2": s[:, 1], "gate_gap": s[:, 0] - s[:, 1],
                                                              "gate_entropy": entropy})], axis=1)


def blend_wins(P, f):
    """1 where the blend (c = 0.20) has a lower error than the first choice, 0 where not, NaN if undefined."""
    def errors(W):
        mase, ql, abs_y, _ = score_weights(W, f.Q, f.finite, f.Y, f.scale)
        with np.errstate(invalid="ignore", divide="ignore"):
            return mase, np.where(abs_y > 0, ql / abs_y, np.nan)
    (m1, q1), (m2, q2) = errors(rule.first_choice(P)), errors(rule.weights(P, 2.0, C_LABEL, f.finite))
    ok = np.isfinite(m1) & np.isfinite(m2) & np.isfinite(q1) & np.isfinite(q2)
    a, b = m2 < m1 - 1e-12, q2 < q1 - 1e-12
    return {k: np.where(ok, v.astype(float), np.nan) for k, v in (("mase", a), ("crps", b), ("both", a & b))}


def fit_gate(X, y, params, rounds):
    import xgboost as xgb
    ok = np.isfinite(y)
    g = xgb.XGBClassifier(objective="binary:logistic", tree_method="hist", enable_categorical=True, nthread=1, n_jobs=1, random_state=0,
                          n_estimators=int(rounds), **params)
    return g.fit(X[ok], y[ok].astype(int), verbose=False)


def gate_grid(tuning, P, score):
    """MASE, CRPS, models and time of every (cutoff, c) on the validation windows. The blend runs when score >= cutoff."""
    sums, n = {}, 0
    for f, rows in tuning.sets:
        p, n = P[rows], n + len(f)
        first = rule.first_choice(p)
        single = window_terms(first, first > 0, f)
        blends = [window_terms(rule.weights(p, 2.0, c, f.finite), rule.models_to_run(p, 2.0, c), f) for c in C_GRID_STUDY]
        # switch_sums runs `single` above the cut, the gate runs it below: swap the roles for each c
        sums[f.config] = np.stack([switch_sums(score[rows], CUTOFFS, b, [single])[:, 0] for b in blends], 1)
    return table_from_sums(sums, tuning.reference(), n, CUTOFFS, C_GRID_STUDY, "cutoff")


def gate_weights(P, score, cutoff, c, finite=None):
    """Weights and models run with the gate."""
    blend = (score >= cutoff)[:, None]
    first = rule.first_choice(P)
    return np.where(blend, rule.weights(P, 2.0, c, finite), first), np.where(blend, rule.models_to_run(P, 2.0, c), first > 0)
