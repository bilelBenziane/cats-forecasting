"""Paired bootstrap over configurations (or tasks), as in the paper: 1,000 resamples, 95% interval, seed 0."""
import numpy as np
import pandas as pd


def paired_bootstrap(a, b, reference, n=1000, seed=0):
    """Difference (a - b) of the geometric means of the ratios to the reference, with its 95% interval."""
    a, b, reference = (np.asarray(x, float) for x in (a, b, reference))
    la, lb = np.log(a / reference), np.log(b / reference)
    idx = np.random.default_rng(seed).integers(0, len(a), size=(n, len(a)))
    d = np.exp(la[idx].mean(1)) - np.exp(lb[idx].mean(1))
    return float(np.exp(la.mean()) - np.exp(lb.mean())), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def verdict(low, high):
    return "lower error" if high < 0 else "higher error" if low > 0 else "tie"


def compare(per_config, method, others, reference):
    """Test one method against others on MASE and CRPS. per_config as returned by Scoreboard.per_config()."""
    P = {m: g.set_index("config") for m, g in per_config.groupby("method")}
    rows = []
    for other in others:
        cfgs = P[method].index
        for metric in ("mase", "crps"):
            d, lo, hi = paired_bootstrap(P[method].loc[cfgs, metric], P[other].loc[cfgs, metric], reference.loc[cfgs, metric])
            rows.append(dict(method=method, against=other, metric=metric.upper(), difference=d, low=lo, high=hi, result=verdict(lo, hi)))
    return pd.DataFrame(rows)
