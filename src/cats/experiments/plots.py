"""Figures of the ablations, in the style of the paper."""
import matplotlib.pyplot as plt

from cats.experiments.common import LABEL
from cats.experiments.paper import BEST_SINGLE_MODEL, TIMEROUTER

BLUE, GREEN, ORANGE, PURPLE, GREY = "#1f5fa8", "#2a8a4a", "#d1661a", "#8e44ad", "#666666"
STYLE = {"font.family": "DejaVu Serif", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False}


def _axes(rows, cols, size, **kw):
    plt.rcParams.update(STYLE)
    fig, axs = plt.subplots(rows, cols, figsize=size, squeeze=False, **kw)
    for ax in axs.flat:
        ax.grid(axis="y", color="#ececec", lw=.7)
        ax.set_axisbelow(True)
    return fig, axs


def _size_axis(ax, sizes):
    """Log axis with a label at each size."""
    ax.set_xscale("log")
    ax.set_xticks(list(sizes), [f"{n // 1000}k" if n >= 1000 else str(n) for n in sizes], fontsize=7)
    ax.minorticks_off()


def _legend(fig, handles, labels, top=.92):
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8.8)
    fig.tight_layout(rect=(0, .03, 1, top))
    return fig


def characteristics(steps):
    """Figure 2: test error and time of the characteristics at each step of the elimination."""
    fig, axs = _axes(1, 3, (7.6, 2.75))
    kept = int(steps.characteristics[steps.chosen].iloc[0])
    tr = TIMEROUTER["gift_eval"]
    for ax, (title, col, ref) in zip(axs[0], [("MASE (lower is better)", "test_mase", tr["mase"]), ("CRPS (lower is better)", "test_crps", tr["crps"]),
                                              ("Characteristics time (ms)", "characteristics_ms", tr["characteristics_ms"])]):
        a, = ax.plot(steps.characteristics, steps[col], "-o", color=BLUE, lw=1.6, ms=3.6)
        b, c = ax.axhline(ref, color=GREY, ls="--", lw=1.2), ax.axvline(kept, color=ORANGE, ls=":", lw=1.6)
        most = int(steps.characteristics.max())
        _size_axis(ax, sorted({most, kept, 5} | {n for n in (300, 100, 20, 10) if n < most}))
        ax.invert_xaxis()
        ax.set_title(title, fontsize=9, fontweight="bold")
    axs[0, 2].set_yscale("log")
    fig.supxlabel("Number of characteristics kept (log scale)", fontsize=9)
    return _legend(fig, [a, b, c], ["CATS", "TimeRouter (paper)", f"{kept} characteristics (chosen on validation)"])


def confidence(results):
    """Figure 3. results: {benchmark: (bins, T)}."""
    fig, axs = _axes(1, len(results), (3.8 * len(results), 3.5), sharey=True)
    for ax, (name, (d, T)) in zip(axs[0], results.items()):
        a, = ax.plot([25, 80], [25, 80], ls="--", color=GREY, lw=1.2)
        b, c = ax.axhline(25, color="#b0b0b0", lw=1), ax.axvline(100 * T, color=ORANGE, ls=":", lw=1.6)
        e = ax.errorbar(100 * d.confidence, 100 * d.win_rate, yerr=[100 * (d.win_rate - d.low).clip(0), 100 * (d.high - d.win_rate).clip(0)],
                        fmt="-o", color=BLUE, lw=1.6, ms=4, elinewidth=1, capsize=2)
        ax.set_title(LABEL[name], fontsize=9.5, fontweight="bold")
    axs[0, 0].set_ylabel("First choice is the best model\n(% of windows)")
    fig.supxlabel("Confidence of CATS in its first choice (%)", fontsize=9)
    return _legend(fig, [e, a, c, b], ["CATS", "Perfect confidence", "Threshold T", "Random choice"])


def error_against_runs(curves, gates=None):
    """Figures 4 and 5. curves: {benchmark: threshold_sweep()}, gates: {benchmark: (curve of the cutoff, chosen table)}."""
    fig, axs = _axes(2, len(curves), (3.7 * len(curves), 5.1), sharex=True)
    for j, (name, d) in enumerate(curves.items()):
        star = d[d.curve == "CATS"].iloc[0]
        for i, m in enumerate(("mase", "crps")):
            ax, H, L = axs[i, j], [], []
            for key, color, mark in (("c", BLUE, "o"), ("T", GREEN, "s")):
                g = d[d.curve == key].sort_values("models_per_window")
                H += ax.plot(g.models_per_window, g[m], "-" + mark, color=color, lw=1.6, ms=3.6)
                L.append(f"Changing {key}")
            if gates:
                g = gates[name].sort_values("models_per_window")
                H += ax.plot(g.models_per_window, g[m], "-D", color=PURPLE, lw=1.8, ms=3.8)
                L.append("Changing the gate")
            H.append(ax.axhline(TIMEROUTER[name][m], color=GREY, ls="--", lw=1.2))
            H += ax.plot(star.models_per_window, star[m], "*", color=ORANGE, ms=13, mec="white", ls="none")
            ax.set_ylabel(m.upper() if j == 0 else "")
        axs[0, j].set_title(LABEL[name], fontsize=9.5, fontweight="bold")
    fig.supxlabel("Model runs per test window", fontsize=9)
    return _legend(fig, H, L + ["TimeRouter (paper)", "CATS"], .90 if gates else .93)


def number_of_series(runs):
    """Figure 6: average of the samples, with the lowest and the highest."""
    names = [n for n in LABEL if n in set(runs.benchmark)]
    fig, axs = _axes(len(names), 3, (7.6, 2.1 * len(names) + .4), sharex=True)
    for i, name in enumerate(names):
        for j, (m, title) in enumerate((("mase", "MASE"), ("crps", "CRPS"), ("models", "Model runs per test window"))):
            ax, a = axs[i, j], runs[runs.benchmark == name].groupby("series")[m].agg(["mean", "min", "max"])
            band = ax.fill_between(a.index, a["min"], a["max"], color=BLUE, alpha=.18, lw=0)
            line, = ax.plot(a.index, a["mean"], "-o", color=BLUE, lw=1.8, ms=4.5)
            tr = ax.axhline(TIMEROUTER[name][m], color=GREY, ls="--", lw=1.2)
            if m != "models":
                best = ax.axhline(BEST_SINGLE_MODEL[name][m], color="#b5541c", ls=":", lw=1.5)
            _size_axis(ax, a.index)
            ax.set_title(title if i == 0 else "", fontsize=9, fontweight="bold")
        axs[i, 0].set_ylabel(LABEL[name], fontweight="bold")
    fig.supxlabel("Number of synthetic training series (log scale)", fontsize=9)
    return _legend(fig, [line, band, best, tr], ["CATS-Syn, average", "Lowest to highest", "Best single model (paper)", "TimeRouter (paper)"])


def matched(generic, match):
    """Figure 7."""
    fig, axs = _axes(1, 3, (7.6, 2.75))
    for ax, (m, title) in zip(axs[0], (("mase", "MASE"), ("crps", "CRPS"), ("models", "Model runs per test window"))):
        a = generic.groupby("series")[m].agg(["mean", "min", "max"])
        band = ax.fill_between(a.index, a["min"], a["max"], color=BLUE, alpha=.18, lw=0)
        g, = ax.plot(a.index, a["mean"], "-o", color=BLUE, lw=1.8, ms=4.5)
        k, = ax.plot(match.series, match[m], "-s", color=GREEN, lw=1.8, ms=4.5)
        tr = ax.axhline(TIMEROUTER["gift_eval"][m], color=GREY, ls="--", lw=1.2)
        _size_axis(ax, match.series)
        ax.set_title(title, fontsize=9, fontweight="bold")
    fig.supxlabel("Number of synthetic training series (log scale)", fontsize=9)
    return _legend(fig, [g, band, k, tr], ["Generic series, average", "Lowest to highest", "Matched series", "TimeRouter (paper)"])
