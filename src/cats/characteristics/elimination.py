"""Cost-aware backward elimination of characteristics (885 -> 38 in the paper).

At each step the selector is trained on the characteristics that are left and scored on the validation windows. The
timing groups are ranked by gain per millisecond and the lowest 10% are removed. Metadata is free and always kept.
The step with the best validation score gives the final set.
"""
import logging
from collections import defaultdict

import numpy as np
import pandas as pd

from cats.selector.model import fit_xgboost, predict
from cats.selector.tuning import rule_score

log = logging.getLogger("cats")
FREE = {"ours_frequency", "ours_term", "ours_domain", "ours_tr_horizon", "ours_tr_horizon_to_length"}


class Costs:
    """Time of each group and of the shared steps, from the table of the 885 characteristics."""

    def __init__(self, table):
        t = table.drop_duplicates("unit").set_index("unit")
        self.unit_of = dict(zip(table.characteristic, table.unit))
        self.unit_ms, self.shared_of = t.unit_ms.astype(float).to_dict(), t.shared.fillna("").to_dict()
        self.shared_ms = {s: float(v) for s, v in zip(t.shared, t.shared_ms) if s}

    def total(self, units):
        """Time (ms) per window of a set of groups, with their shared steps counted once."""
        shared = {self.shared_of[u] for u in units if self.shared_of.get(u)}
        return sum(self.unit_ms[u] for u in units) + sum(self.shared_ms.get(s, 0.0) for s in shared)


def eliminate(X, y, tuning, params, rounds, T, c, costs, share=0.10, after_step=None):
    """Run the whole elimination.

    X, y: training inputs (DataFrame with every candidate characteristic) and labels. tuning: cats.selector.tuning.Tuning
    on the validation windows. Returns (table of the steps, characteristics of the best step).
    after_step(names, model): called at each step, e.g. to score the test windows for a figure (never used to choose).
    """
    names = list(X.columns)
    units = sorted({costs.unit_of[f] for f in names})
    steps = []
    while True:
        keep = [f for f in names if costs.unit_of[f] in set(units)]
        model = fit_xgboost(X[keep], y, params, rounds)
        score, runs = rule_score(tuning, predict(model, tuning.X[keep]), T, c)
        row = dict(step=len(steps), groups=len(units), characteristics=len(keep), score=score, models_per_window=runs,
                   characteristics_ms=costs.total(units), names=";".join(keep))
        if after_step is not None:
            row.update(after_step(keep, model))
        steps.append(row)
        log.info("step %d: %d characteristics, validation score %.5f, %.2f models, %.2f ms", row["step"], len(keep), score, runs,
                 row["characteristics_ms"])
        removable = [u for u in units if u not in FREE]
        if not removable:
            break
        gain = defaultdict(float)
        for f, g in model.get_booster().get_score(importance_type="total_gain").items():
            gain[costs.unit_of[f]] += g
        order = sorted(removable, key=lambda u: (gain[u] > 0, gain[u] / max(costs.unit_ms[u], 1e-3), -costs.unit_ms[u]))
        drop = set(order[:max(1, int(round(share * len(removable))))])
        units = [u for u in units if u not in drop]
    steps = pd.DataFrame(steps)
    best = steps.score.to_numpy().argmin()
    steps["chosen"] = np.arange(len(steps)) == best
    return steps, steps.names[best].split(";")
