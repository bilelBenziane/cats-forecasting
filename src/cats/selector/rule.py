"""The confidence rule: which models to run and with which weights.

If the highest probability reaches T, only that model runs. Otherwise every model with a probability of at least c runs
(the first choice always does) and their forecasts are averaged with the probabilities as weights.
"""
import numpy as np


def models_to_run(P, T, c):
    """Boolean mask (n, M) of the models that run."""
    P = np.asarray(P)
    first = np.arange(P.shape[1])[None] == P.argmax(1)[:, None]
    return np.where((P.max(1) >= T)[:, None], first, (P >= c) | first)


def weights(P, T, c, finite=None):
    """Weights (n, M) of the forecasts. finite: mask of the models that returned a usable forecast (all by default)."""
    P = np.asarray(P)
    n, m = P.shape
    top = P.argmax(1)
    finite = np.ones((n, m), bool) if finite is None else finite
    keep = (P >= c) | (np.arange(m)[None] == top[:, None])
    W = np.where(keep & finite, P, 0.0)
    s = W.sum(1, keepdims=True)
    W = np.where(s > 0, W / np.where(s > 0, s, 1), 0.0)
    single = np.where(~(P.max(1) < T))[0]
    W[single] = 0.0
    W[single, top[single]] = 1.0
    return W


def first_choice(P):
    """Weights that run only the most likely model."""
    return np.eye(np.shape(P)[1])[np.argmax(P, 1)]
