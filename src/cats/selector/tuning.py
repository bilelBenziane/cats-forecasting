"""Choose the XGBoost settings and the thresholds T and c on the validation windows."""
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cats import MODELS
from cats.evaluation.metrics import score_weights
from cats.evaluation.scores import config_sums, geometric_mean_ratio
from cats.selector import rule
from cats.selector.model import fit_xgboost, predict

log = logging.getLogger("cats")
T_GRID = [round(x, 2) for x in np.arange(0.30, 0.9501, 0.01)]
C_GRID = [0.0, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20]
C_GRID_WIDE = C_GRID + [0.25, 0.30, 0.35, 0.40]
# larger grids of the ablations 5.3.4 and 5.3.5
T_GRID_STUDY = [round(x, 2) for x in np.arange(0.25, 0.9501, 0.01)]
C_GRID_STUDY = C_GRID_WIDE + [0.45, 0.50]
REFERENCE = MODELS.index("flowstate")    # scores are ratios to this model; the choice does not depend on it


@dataclass
class Tuning:
    """Windows used to choose something: the inputs X and, per configuration, its forecasts and its rows in X."""
    X: pd.DataFrame
    y: np.ndarray
    sets: list          # [(ForecastSet, rows of X)]

    def reference(self):
        """MASE and CRPS of the reference model per configuration."""
        out = {}
        for f, _ in self.sets:
            s = config_sums(*score_weights(np.tile(np.eye(f.Q.shape[1])[REFERENCE], (len(f), 1)), f.Q, f.finite, f.Y, f.scale))
            out[f.config] = dict(mase=s[0] / s[1], crps=s[2] / s[3])
        return pd.DataFrame(out).T


def window_terms(W, runs, f):
    """Per window: MASE * observations, observations, quantile loss, |y|, models run, time of the models."""
    mase, ql, abs_y, n_obs = score_weights(W, f.Q, f.finite, f.Y, f.scale)
    a, b = np.isfinite(mase), np.isfinite(ql)
    return np.stack([np.where(a, mase * n_obs, 0.0), np.where(a, n_obs, 0.0), np.where(b, ql, 0.0), np.where(b, abs_y, 0.0),
                     runs.sum(1).astype(float), (runs * f.ms).sum(1)], 1)


def switch_sums(score, cuts, single, blends):
    """Sums over the windows when a window uses `single` if score >= cut and `blend` otherwise, for every cut and blend.

    One sort and cumulative sums give all cuts at once. Returns (len(cuts), len(blends), 6).
    """
    n, order = len(score), np.argsort(score, kind="stable")
    first = np.array([n - int((~(score < t)).sum()) for t in cuts])
    tail = lambda A: np.vstack([np.cumsum(A[order][::-1], 0)[::-1], np.zeros((1, A.shape[1]))])[first]
    out = np.zeros((len(cuts), len(blends), 6))
    s = tail(single)
    for j, b in enumerate(blends):
        out[:, j] = b.sum(0)[None] - tail(b) + s
    return out


def table_from_sums(sums, reference, n, cuts, c_grid, cut_name="T"):
    """Turn {config: (cuts, c, 6) sums} into one row per (cut, c) with MASE, CRPS, model runs and time."""
    A = np.stack(list(sums.values()))
    with np.errstate(invalid="ignore", divide="ignore"):
        mase, crps = A[..., 0] / A[..., 1], A[..., 2] / A[..., 3]
    r = reference.loc[list(sums)]
    g = lambda v, ref: np.exp(np.nanmean(np.log(v / ref.to_numpy(float)[:, None, None]), 0))
    g_mase, g_crps, total = g(mase, r.mase), g(crps, r.crps), A.sum(0)
    return pd.DataFrame([{cut_name: t, "c": c, "mase": g_mase[i, j], "crps": g_crps[i, j], "models": total[i, j, 4] / n, "ms": total[i, j, 5] / n}
                         for i, t in enumerate(cuts) for j, c in enumerate(c_grid)])


def threshold_grid(tuning, P, T_grid=T_GRID, c_grid=C_GRID_WIDE):
    """MASE, CRPS, models and time of every pair (T, c) on the tuning windows."""
    sums, n = {}, 0
    for f, rows in tuning.sets:
        p = P[rows]
        n += len(f)
        first = rule.first_choice(p)
        single = window_terms(first, first > 0, f)
        blends = [window_terms(rule.weights(p, 2.0, c, f.finite), rule.models_to_run(p, 2.0, c), f) for c in c_grid]
        sums[f.config] = switch_sums(p.max(1), T_grid, single, blends)
    return table_from_sums(sums, tuning.reference(), n, T_grid, c_grid)


def choose_thresholds(tuning, P, T_grid=T_GRID, c_grid=C_GRID_WIDE):
    """The pair (T, c) with the lowest MASE on the tuning windows (fewest models if equal), and the whole grid."""
    g = threshold_grid(tuning, P, T_grid, c_grid)
    b = g.sort_values(["mase", "models"], kind="stable").iloc[0]
    return float(b["T"]), float(b["c"]), g


def rule_score(tuning, P, T, c):
    """MASE ratio and models per window of one pair (T, c)."""
    g = threshold_grid(tuning, P, [T], [c]).iloc[0]
    return float(g.mase), float(g.models)


def first_choice_score(tuning, P):
    """MASE ratio when only the most likely model runs (used to compare XGBoost settings)."""
    scores, ref = {}, tuning.reference()
    for f, rows in tuning.sets:
        s = config_sums(*score_weights(rule.first_choice(P[rows]), f.Q, f.finite, f.Y, f.scale))
        scores[f.config] = s[0] / s[1]
    s = pd.Series(scores)
    return geometric_mean_ratio(s, ref.mase.loc[s.index])


def tune_xgboost(X, y, tuning, trials=100, max_rounds=500, seed=0, storage=None):
    """Optuna (TPE). Each trial trains on (X, y) and is scored on the tuning windows with its first choice only.

    storage: an Optuna storage address, e.g. sqlite:///results/optuna.db, to stop and resume.
    Returns (params, rounds, table of the trials).
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(study_name="cats", direction="minimize", storage=storage, load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=seed))

    def objective(trial):
        rounds = trial.suggest_int("n_estimators", min(50, max_rounds), max_rounds)
        params = dict(max_depth=trial.suggest_int("max_depth", 2, 10),
                      learning_rate=trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
                      subsample=trial.suggest_float("subsample", 0.5, 1.0),
                      colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
                      min_child_weight=trial.suggest_float("min_child_weight", 1, 100, log=True),
                      reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True))
        s = first_choice_score(tuning, predict(fit_xgboost(X, y, params, rounds), tuning.X))
        log.info("trial %d: validation score %.5f (%d rounds, depth %d)", trial.number, s, rounds, params["max_depth"])
        return s

    done = lambda: sum(t.state.name == "COMPLETE" for t in study.trials)
    while done() < trials:
        study.optimize(objective, n_trials=1)
    best = dict(study.best_trial.params)
    rounds = best.pop("n_estimators")
    return best, rounds, study.trials_dataframe()
