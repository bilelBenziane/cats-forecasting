"""The window just before each test window, needed by TimeRouter and TSOrchestra."""
import numpy as np


def previous_rows(test, validation):
    """For each test window, the row of the window that ends where it starts: row i of the test set, len(test) + i for the
    validation set, or -1 when there is none."""
    n, H = len(test), test.horizon
    cols = ["item_id", "variate", "window", "origin"]
    T = {(i, v, w): (r, o) for r, (i, v, w, o) in enumerate(test.keys[cols].itertuples(index=False, name=None))}
    V = {(i, v): (n + r, o) for r, (i, v, _, o) in enumerate(validation.keys[cols].itertuples(index=False, name=None))}
    out = np.full(n, -1)
    for r, (i, v, w, o) in enumerate(test.keys[cols].itertuples(index=False, name=None)):
        p = T.get((i, v, w - 1)) if w > 0 else V.get((i, v))
        if p is not None and o - p[1] == H:
            out[r] = p[0]
    return out


def extra_ms(test, validation, previous):
    """Time of the four models on the windows before the first test window of each series.

    The later previous windows are test windows whose forecasts already exist, so they are not counted again.
    """
    rows = previous[previous >= len(test)] - len(test)
    return float(validation.ms[rows].sum())
