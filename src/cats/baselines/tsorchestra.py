"""TSOrchestra as in its released code (github.com/DC-research/TSorchestra), without its language model.

The weights of the models are fitted on the previous window of a batch of at most 128 series (mean absolute error of the
median, SLSQP, sum of the weights = 1) and fitted again for every test window. A batch never mixes test windows, because a
batch with several windows of one series would show future values to the fit.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from cats.baselines.previous import previous_rows

BATCH = 128


def fill_forward(Y):
    Y = Y.copy()
    for j in range(1, Y.shape[1]):
        m = np.isnan(Y[:, j])
        Y[m, j] = Y[m, j - 1]
    return Y


def fit_weights(medians, Y):
    """Weights that minimise the MAE. medians (n, M, H), Y (n, H). Equal weights if the fit fails."""
    m = medians.shape[1]
    X, y, equal = medians.transpose(0, 2, 1).reshape(-1, m), Y.reshape(-1), np.full(m, 1.0 / m)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    X, y = X[ok], y[ok]
    if not len(y):
        return equal
    r = minimize(lambda w: float(np.mean(np.abs(y - X @ w))), equal, method="SLSQP", bounds=[(0.0, 1.0)] * m,
                 constraints=({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},), options={"maxiter": 500})
    return r.x if r.success else equal


def isotonic(v):
    """Isotonic regression of a short vector (pool adjacent violators)."""
    blocks, i = [[float(x), 1] for x in v], 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            n = blocks[i][1] + blocks[i + 1][1]
            blocks[i] = [(blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / n, n]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.concatenate([[b[0]] * b[1] for b in blocks])


def tsorchestra(test, validation):
    """Quantile forecasts of the test windows, the mask of the valid ones, and the row of each previous window."""
    prev = previous_rows(test, validation)
    med = lambda f: np.where(f.finite[:, :, None], f.Q[:, :, 4].astype(np.float64), np.nan)
    medians, Y = np.concatenate([med(test), med(validation)]), np.concatenate([test.Y, validation.Y])
    series = pd.factorize(pd.MultiIndex.from_frame(test.keys[["item_id", "variate"]]))[0]
    window = test.keys.window.to_numpy()
    W = np.full((len(test), test.Q.shape[1]), 1.0 / test.Q.shape[1])
    for w in np.unique(window):
        rows = np.where(window == w)[0]
        rows = rows[np.argsort(series[rows], kind="stable")]
        for s in range(0, len(rows), BATCH):
            b = rows[s:s + BATCH]
            p = prev[b][prev[b] >= 0]
            if len(p):
                W[b] = fit_weights(medians[p], fill_forward(Y[p]))
    F = np.einsum("nm,nmqh->nqh", W, test.Q.astype(np.float64))
    for i, h in zip(*np.where((np.diff(F, axis=1) < 0).any(1))):
        F[i, :, h] = isotonic(F[i, :, h])
    return F, ~((W > 1e-12) & ~test.finite).any(1), prev
