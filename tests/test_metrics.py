import numpy as np
import pandas as pd
import pytest

from cats.evaluation import metrics, paired_bootstrap, summary


def test_seasonal_error_and_naive():
    y = np.array([1.0, 2, 3, 4, 6, 8])
    assert metrics.seasonal_error(y, 3) == pytest.approx((3 + 4 + 5) / 3)
    assert metrics.seasonal_error(y[:2], 3) == 1.0                      # short history: lag 1
    assert metrics.seasonal_naive(y, 5, 3)[4].tolist() == [4, 6, 8, 4, 6]


def test_perfect_forecast_scores_zero():
    Y = np.array([[1.0, 2, np.nan]])
    F = np.tile(np.nan_to_num(Y)[:, None], (1, 9, 1))
    mase, ql, abs_y, n = metrics.score_forecast(F, np.array([True]), Y, np.array([2.0]))
    assert (mase[0], ql[0], abs_y[0], n[0]) == (0, 0, 3, 2)


def test_mase_of_a_blend():
    Q = np.stack([np.full((9, 2), 1.0), np.full((9, 2), 3.0)])[None]
    W, Y = np.array([[0.5, 0.5]]), np.array([[4.0, 4.0]])
    finite = np.ones((1, 2), bool)
    assert metrics.score_weights(W, Q, finite, Y, np.array([1.0]))[0][0] == pytest.approx(2.0)
    assert np.isnan(metrics.score_weights(W, Q, ~finite, Y, np.array([1.0]))[0][0])
    assert metrics.model_mase(Q, finite, Y, np.array([2.0])).tolist() == [[1.5, 0.5]]


def test_summary_is_a_geometric_mean():
    per = pd.DataFrame(dict(method="a", config=["x", "y"], mase=[1.0, 4.0], crps=[1.0, 1.0], windows=[1, 3], model_runs=[1, 6],
                            model_ms=[10.0, 30], char_ms=0.0, select_ms=0.0))
    t = summary(per, pd.DataFrame(dict(mase=[1.0, 1.0], crps=[1.0, 1.0]), index=["x", "y"]))
    assert t.mase["a"] == pytest.approx(2) and t.models_per_window["a"] == 7 / 4 and t.inference_ms["a"] == 10


def test_bootstrap_of_equal_methods():
    x = np.array([1.0, 2, 3])
    assert paired_bootstrap(x, x, np.ones(3)) == (0, 0, 0)
