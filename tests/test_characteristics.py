import numpy as np
import pandas as pd
import pytest

from cats import settings
from cats.characteristics.compute import design_matrix
from cats.characteristics.extractor import FeatureExtractor


@pytest.fixture(scope="module")
def series():
    rng = np.random.default_rng(0)
    y = 10 + 3 * np.sin(np.arange(400) * 2 * np.pi / 24) + rng.normal(size=400)
    y[50:60] = np.nan
    return y


def test_settings():
    names = settings.characteristic_names()
    assert len(names) == 38 and [c for c in names if c != "domain"] == settings.load("cats_syn")["characteristics"]
    costs = settings.characteristic_costs()
    assert len(costs) == 885 and set(names) <= set(costs.characteristic)


def test_the_38_do_not_depend_on_the_others(series):
    names = settings.characteristic_names()
    args = (48, "H", "short", "Energy")
    few, _ = FeatureExtractor(names).extract(series.copy(), *args)
    everything, _ = FeatureExtractor().extract(series.copy(), *args)
    for c in names:
        a, b = few[c], everything[c]
        assert a == b or (a != a and b != b), c


def test_simple_values(series):
    v, ms = FeatureExtractor(["mean", "length", "missing_ratio"]).extract(series.copy(), 48, "H", "short", "Energy")
    assert v["mean"] == pytest.approx(np.nanmean(series)) and v["missing_ratio"] == pytest.approx(10 / 400)
    assert all(t >= 0 for t in ms.values())


@pytest.mark.parametrize("y", [[3.0], [np.nan, 1.0], [0.0] * 30, [np.nan] * 5])
def test_very_short_or_constant_series(y):
    v, _ = FeatureExtractor(settings.characteristic_names()).extract(np.array(y), 12, "M", "short", "Sales")
    assert set(settings.characteristic_names()) <= set(v)


def test_unknown_category_is_missing():
    X = design_matrix(pd.DataFrame(dict(frequency=["H", "7H"], mean=[1.0, np.inf])), ["frequency", "mean"])
    assert X.frequency.isna().tolist() == [False, True] and X["mean"].isna().tolist() == [False, True]
