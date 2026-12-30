import numpy as np
import pandas as pd
import pytest

from cats.benchmarks.base import ForecastSet
from cats.evaluation.metrics import score_weights
from cats.evaluation.scores import config_sums
from cats.selector import gate, rule
from cats.selector.model import Selector
from cats.selector.tuning import Tuning, choose_thresholds, threshold_grid


@pytest.fixture
def tuning():
    rng, sets = np.random.default_rng(0), []
    for i in range(3):
        n = 40
        Y = rng.normal(size=(n, 6)) + 5
        Q = np.sort(Y[:, None, None] + rng.normal(size=(n, 4, 9, 6)), 2).astype(np.float32)
        keys = pd.DataFrame(dict(item_id=[str(k) for k in range(n)], variate="0", window=0, origin=50))
        sets.append((ForecastSet(f"c{i}", 6, keys, Q, np.ones((n, 4), bool), Y, np.ones(n), np.tile([1.0, 2, 3, 4], (n, 1))),
                     np.arange(i * n, (i + 1) * n)))
    return Tuning(pd.DataFrame(index=range(120)), np.zeros(120), sets), rng.dirichlet(np.ones(4), 120)


def direct(t, W_of, P):
    """MASE ratio computed one setting at a time."""
    ref, r = t.reference(), []
    for f, rows in t.sets:
        s = config_sums(*score_weights(W_of(P[rows], rows), f.Q, f.finite, f.Y, f.scale))
        r.append(np.log(s[0] / s[1] / ref.mase[f.config]))
    return np.exp(np.mean(r))


def test_fast_grid_equals_direct_scores(tuning):
    t, P = tuning
    g = threshold_grid(t, P, [0.3, 0.5, 0.7], [0.0, 0.2]).set_index(["T", "c"])
    for (T, c), row in g.iterrows():
        assert row.mase == pytest.approx(direct(t, lambda p, _: rule.weights(p, T, c), P), rel=1e-12)
        assert row.models == pytest.approx(rule.models_to_run(P, T, c).sum(1).mean())
    T, c, g = choose_thresholds(t, P)
    assert g.mase.min() == pytest.approx(g[(g["T"] == T) & (g.c == c)].mase.iloc[0])


def test_gate_grid_equals_direct_scores(tuning):
    t, P = tuning
    s = np.random.default_rng(1).random(len(P))
    g = gate.gate_grid(t, P, s).set_index(["cutoff", "c"])
    for cut, c in [(0.0, 0.2), (0.4, 0.1), (1.01, 0.2)]:
        assert g.mase[(cut, c)] == pytest.approx(direct(t, lambda p, r: gate.gate_weights(p, s[r], cut, c)[0], P), rel=1e-12)


def test_selector_learns_saves_and_loads(tmp_path):
    rng = np.random.default_rng(0)
    d = pd.DataFrame(dict(a=rng.normal(size=400), term=rng.choice(["short", "long"], 400)))
    y = np.where(d.a > 0, 0, 3)                     # two of the four models never win
    s = Selector(["a", "term"], dict(max_depth=3, learning_rate=0.3), 20, T=0.5, c=0.2).fit(d, y)
    P = s.probabilities(d)
    assert P.shape == (400, 4) and (P.argmax(1) == y).mean() > 0.98
    np.testing.assert_array_equal(P, Selector.load(s.save(tmp_path / "s")).probabilities(d))
    assert set(s.decide(d).run) == {"chronos2", "flowstate"}
