"""Matched series (ablation 5.3.8): each one imitates the characteristics of a real GIFT-Eval validation window.

Targets: validation windows, spread over the 97 configurations; inside a configuration, each new target is the one farthest
from those already taken. For each target, differential evolution searches the 11 parameters of the generator. The distance
is the mean gap between the two series over the characteristics, each measured on its GIFT-Eval distribution (from 0 to 1).
The idea comes from GRATIS (Kang, Hyndman and Li, 2020).
"""
import logging
import time

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from cats import paths, settings
from cats.benchmarks.gift_eval_table import GIFT_EVAL_DATASETS
from cats.synthetic.generator import BOUNDS, Generator
from cats.synthetic.generic import CHUNK, row

log = logging.getLogger("cats")
DIRECT = ["length", "tr_horizon", "tr_horizon_to_length", "frequency", "term", "domain"]   # set, not searched


class Distribution:
    """Distribution of each characteristic over the GIFT-Eval validation windows; every configuration weighs the same."""

    def __init__(self, df, columns):
        w = 1.0 / df.groupby("config").config.transform("size").to_numpy()
        q = np.linspace(0, 1, 201)
        self.grid = {}
        for c in columns:
            x = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
            ok = np.isfinite(x)
            order = np.argsort(x[ok])
            xs, cw = x[ok][order], np.cumsum(w[ok][order])
            self.grid[c] = xs[np.minimum(np.searchsorted(cw / cw[-1], q), len(xs) - 1)]

    def __call__(self, c, x):
        g, x = self.grid[c], np.asarray(x, float)
        u = (np.searchsorted(g, x, "left") + np.searchsorted(g, x, "right")) / 2 / (len(g) - 1)   # middle of the ties
        return np.where(np.isfinite(x), np.clip(u, 0, 1), np.nan)


def make_targets(windows, n, seed=0, largest=20000):
    """n target windows. windows: characteristics of the validation windows with a column config."""
    columns = [c for c in settings.characteristic_names() if c not in DIRECT]
    dist, rng = Distribution(windows, columns), np.random.default_rng(seed)
    configs = [c for c in GIFT_EVAL_DATASETS if c in set(windows.config)]
    per = int(np.ceil(n / len(configs)))
    orders = []
    for cfg in configs:
        d = windows[windows.config == cfg].reset_index(drop=True)
        d = d.sample(largest, random_state=seed).reset_index(drop=True) if len(d) > largest else d
        U = np.column_stack([dist(c, pd.to_numeric(d[c], errors="coerce").to_numpy(float)) for c in columns])
        U = np.where(np.isnan(U), 0.5, U)
        pick = [int(rng.integers(len(d)))]
        gap = np.abs(U - U[pick[0]]).mean(1)
        for _ in range(min(per, len(d)) - 1):
            i = int(np.argmax(gap))
            pick.append(i)
            gap = np.minimum(gap, np.abs(U - U[i]).mean(1))
        orders.append(d.iloc[[pick[j % len(pick)] for j in range(per)]].reset_index(drop=True))   # small ones repeat, with a new seed
    T = pd.concat([o.iloc[[j]] for j in range(per) for o in orders], ignore_index=True).iloc[:n]
    return T.assign(target_id=np.arange(len(T)), seed=rng.integers(0, 2**31 - 1, len(T))), dist, columns


def imitate(target, dist, columns, extractor, evaluations=300):
    """Search the parameters whose series is closest to the target. Returns the values, the parameters and the distance."""
    info = GIFT_EVAL_DATASETS[target["config"]]
    H, finite = info["horizon"], lambda x, default: float(x) if np.isfinite(x) else default
    length, seed = int(target["length"]), int(target["seed"])
    g = Generator(length + H, H, info["freq"], seed)
    mean, missing = finite(target["mean"], 0.0), finite(target["missing_ratio"], 0.0)
    std = float(np.sqrt(target["var"])) if np.isfinite(target["var"]) and target["var"] > 0 else 1.0
    goal = np.array([float(dist(c, target[c])) for c in columns])
    ok = np.isfinite(goal)

    def distance(p):
        v, _ = extractor.extract(g.series(p, mean, std, missing)[:-H], H, info["freq"], info["term"], "")
        u = np.array([float(dist(c, v[c])) for c in columns])
        d = np.abs(np.where(np.isfinite(u), u, 0.5) - goal)[ok]
        return float(d.mean()) if len(d) else 0.0

    r = differential_evolution(distance, BOUNDS, popsize=5, maxiter=max(1, evaluations // (5 * len(BOUNDS)) - 1), polish=False, tol=0,
                               seed=seed, init="sobol")
    d = dict(config=target["config"], freq=info["freq"], term=info["term"], horizon=H, length=length, parameters=r.x)
    return g.series(r.x, mean, std, missing), d, float(r.fun)


def generate(n, evaluations=300, windows=None, folder=None):
    """Write n matched series. Needs the characteristics of the GIFT-Eval validation windows."""
    from cats.benchmarks import GiftEval
    from cats.characteristics.extractor import FeatureExtractor
    names = settings.characteristic_names()
    if windows is None:
        b = GiftEval()
        windows = pd.concat([b.characteristics(c, "validation")[names].assign(config=c) for c in b.configs()
                             if b.characteristics_file(c, "validation").exists()], ignore_index=True)
    T, dist, columns = make_targets(windows, n)
    fe, folder = FeatureExtractor(names), folder or paths.data() / "synthetic" / "matched"
    for c0 in range(0, n, CHUNK):
        out = folder / f"chunk_{c0:06d}.parquet"
        if out.exists():
            continue
        t0, rows = time.time(), []
        for _, t in T.iloc[c0:c0 + CHUNK].iterrows():
            y, d, gap = imitate(t, dist, columns, fe, evaluations)
            rows.append(row(int(t.target_id), y, d, fe, [c for c in names if c != "domain"]) | dict(distance=gap))
        paths.write_parquet(pd.DataFrame(rows), out)
        log.info("matched series %d to %d (%.0f s)", c0, c0 + len(rows) - 1, time.time() - t0)
    return folder
