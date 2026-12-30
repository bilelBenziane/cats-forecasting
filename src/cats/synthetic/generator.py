"""Series generator: trend, seasonality, AR(1), random walk, noise, spikes, level shifts, zeros and a Gaussian process.

The Gaussian process follows KernelSynth (Ansari et al., 2024): a random sum or product of up to four kernels.
"""
import numpy as np
from scipy.signal import lfilter

from cats.characteristics.frequency import season_length

PERIODS = {"A": [], "Q": [4], "M": [12], "W": [52], "D": [7, 365], "H": [24, 168], "T": [], "S": []}


def periods(freq):
    """The two seasonal periods of a frequency (0 = none)."""
    m = season_length(freq)
    base = "".join(ch for ch in freq.split("-")[0] if ch.isalpha()).upper()
    p = list(PERIODS.get(base, []))
    if base in ("T", "S") or (base == "H" and m != 24):
        p = [m, 7 * m] if m > 1 else []
    elif m > 1 and m not in p:
        p = [m] + p
    return (p + [0, 0])[:2]


def kernel_synth(n, freq, rng, grid=512):
    """KernelSynth-style GP sample (Ansari et al. 2024): random sum/product of up to 4 kernels, sampled on a coarse
    grid and linearly interpolated to n points; standardized."""
    t = np.linspace(0, 1, min(n, grid))
    pers = [p for p in periods(freq) if p] + [int(rng.integers(3, 30))]

    def k_one():
        kind = rng.choice(["periodic", "rbf", "rq", "lin", "white"], p=[0.4, 0.2, 0.15, 0.15, 0.1])
        d = np.abs(t[:, None] - t[None, :])
        if kind == "periodic":
            p = rng.choice(pers) / n; ls = rng.uniform(0.5, 2)
            return np.exp(-2 * np.sin(np.pi * d / max(p, 1.0 / len(t))) ** 2 / ls ** 2)
        if kind == "rbf":
            ls = 10 ** rng.uniform(-2, 0); return np.exp(-d ** 2 / (2 * ls ** 2))
        if kind == "rq":
            ls, a = 10 ** rng.uniform(-2, 0), rng.uniform(0.1, 10); return (1 + d ** 2 / (2 * a * ls ** 2)) ** -a
        if kind == "lin":
            c = rng.uniform(-1, 1); return (t[:, None] - c) * (t[None, :] - c)
        return np.eye(len(t)) * rng.uniform(0.01, 0.3)

    K = k_one()
    for _ in range(int(rng.integers(0, 4))):
        K = K + k_one() if rng.random() < 0.5 else K * k_one()
    K = K + 1e-6 * np.eye(len(t))
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(K); L = V * np.sqrt(np.clip(w, 0, None))
    s = L @ rng.normal(size=len(t))
    s = np.interp(np.linspace(0, 1, n), t, s)
    return (s - s.mean()) / (s.std() + 1e-12)


# limits of the parameters
PARAMETERS = ["trend", "slope change", "season 1", "season 2", "AR(1)", "random-walk share", "noise", "spike rate", "level shifts",
              "zero share", "Gaussian process weight"]
BOUNDS = [(-3, 3), (-3, 3), (0, 3), (0, 3), (-0.9, 0.99), (0, 1), (0.05, 2), (0, 0.05), (0, 3), (0, 0.95), (0, 2)]


class Generator:
    """All random draws of one series are made once here; series() combines them for given parameters."""

    def __init__(self, n, H, freq, seed):
        self.n, self.H, self.freq = n, H, freq
        rng = np.random.default_rng(seed)
        self.t = np.arange(n) / n
        self.p1, self.p2 = periods(freq)
        self.ph = rng.uniform(0, 2 * np.pi, 2)
        self.eps = rng.normal(size=n)
        self.spike_u, self.spike_z = rng.random(n), rng.normal(0, 5, n)
        self.cp = rng.uniform(0.3, 0.9)
        self.shift_pos = np.sort(rng.random(3)); self.shift_z = rng.normal(size=3)
        self.zero_u = rng.random(n)
        self.miss_u = rng.random(n)
        self.gp = kernel_synth(n, freq, rng)

    def series(self, k, mean, std, missing):
        tr, dslope, a1, a2, phi, rw, sig, ps, nsh, p0, wg = k
        t, n = self.t, self.n
        x = tr * t + dslope * np.maximum(t - self.cp, 0)
        if self.p1:
            x = x + a1 * np.sin(2 * np.pi * np.arange(n) / self.p1 + self.ph[0])
        if self.p2:
            x = x + a2 * np.sin(2 * np.pi * np.arange(n) / self.p2 + self.ph[1])
        e = lfilter([1.0], [1.0, -phi], self.eps)   # AR(1)
        e = e / (e.std() + 1e-12)
        e = (1 - rw) * e + rw * np.cumsum(self.eps) / np.sqrt(n)
        x = x + sig * e + wg * self.gp
        x = x + np.where(self.spike_u < ps, self.spike_z * sig, 0)
        for j in range(int(round(nsh))):
            x = x + self.shift_z[j] * (t >= self.shift_pos[j])
        x = (x - x.mean()) / (x.std() + 1e-12)
        y = mean + std * x                           # target level and spread
        if p0 > 0.02:                                # intermittent: zeros, non-negative
            y = np.where(self.zero_u < p0, 0.0, np.abs(y))
        y[:-self.H][self.miss_u[:-self.H] < missing] = np.nan   # missing values in the context only
        return y
