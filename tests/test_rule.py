import numpy as np

from cats.selector.rule import models_to_run, weights

P = np.array([[0.6, 0.2, 0.15, 0.05], [0.4, 0.3, 0.2, 0.1], [0.28, 0.24, 0.24, 0.24]])


def test_one_model_when_confident_else_blend():
    W = weights(P, T=0.5, c=0.2)
    assert W[0].tolist() == [1, 0, 0, 0]
    np.testing.assert_allclose(W[1], np.array([4, 3, 2, 0]) / 9)
    assert models_to_run(P, 0.5, 0.2).sum(1).tolist() == [1, 3, 4]


def test_first_choice_always_runs():
    assert weights(P, T=0.9, c=0.9).tolist() == np.eye(4)[[0, 0, 0]].tolist()


def test_failed_model_gets_no_weight():
    finite = np.array([[True, True, True, True], [True, False, True, True], [True, True, True, True]])
    W = weights(P, 0.5, 0.2, finite)
    np.testing.assert_allclose(W[1], np.array([4, 0, 2, 0]) / 6)
