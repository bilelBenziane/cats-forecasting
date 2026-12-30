import numpy as np
import pandas as pd

from cats.baselines import simple
from cats.baselines.previous import previous_rows
from cats.baselines.tsorchestra import fit_weights, isotonic, tsorchestra
from cats.benchmarks.base import ForecastSet


def forecasts(windows, first, H=4, items=3):
    """Model 0 is perfect, the others are shifted."""
    keys = pd.DataFrame([(str(i), "0", w, first + w * H) for i in range(items) for w in range(windows)], columns=["item_id", "variate", "window", "origin"])
    Y = np.random.default_rng(0).normal(size=(len(keys), H)) + 10
    Q = np.stack([np.tile((Y + s)[:, None], (1, 9, 1)) for s in (0, 1, 2, 3)], 1).astype(np.float32)
    return ForecastSet("c", H, keys, Q, np.ones((len(keys), 4), bool), Y, np.ones(len(keys)), np.ones((len(keys), 4)))


def test_simple_methods():
    f = forecasts(2, 20)
    assert simple.fairamo([f]) == 0 and simple.fairamo([]) == 3
    assert (simple.oracle(f)[:, 0] == 1).all()
    np.testing.assert_allclose(simple.median(f)[:, 4], f.Y + 1.5, atol=1e-5)
    np.testing.assert_allclose(simple.equal_average(f), 0.25)


def test_previous_window():
    test, validation = forecasts(2, 20), forecasts(1, 16)
    assert previous_rows(test, validation).tolist() == [6, 0, 7, 2, 8, 4]
    assert previous_rows(test, forecasts(1, 15)).tolist() == [-1, 0, -1, 2, -1, 4]


def test_tsorchestra_finds_the_perfect_model():
    test, validation = forecasts(2, 20), forecasts(1, 16)
    F, valid, _ = tsorchestra(test, validation)
    np.testing.assert_allclose(F[:, 4], test.Y, atol=1e-2)
    assert valid.all() and isotonic([1, 3, 2]).tolist() == [1, 2.5, 2.5]
    np.testing.assert_allclose(fit_weights(np.full((1, 4, 2), np.nan), np.ones((1, 2))), 0.25)
