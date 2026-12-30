"""Draws figures 4, 5, 7, 8 and 10 from the numbers in results/. Needs a LaTeX installation."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from common import load
from style import ERRORBAR, GRAY, GRID, INK, INK2, TEAL, TEXTWIDTH, WINE, panel_label, save_figure, use_style

use_style()
LINE = dict(lw=1.0, ms=3.5, zorder=3)
split = lambda v: (100 * v[0], 100 * (v[0] - v[1]), 100 * (v[2] - v[0]))  # value, error below, error above


def figure4():
    comparison, noise = load("kernel_comparison"), load("measurement_noise")
    rows = [("Gaussian on $(\\theta,\\alpha)$", comparison["gaussian_parameters"]),
            ("Gaussian on entries of $U$", comparison["gaussian_entries_of_U"]),
            ("Gaussian, symmetry built in", comparison["gaussian_symmetry_built_in"]),
            ("Overlap of output states", comparison["output_state_overlap"]),
            ("QKL, numerical simulation", comparison["qkl_simulation"]),
            ("QKL, experiment", noise["single_branch"]),
            ("QKL, experiment, cubed", noise["cubed"])]
    fig, ax = plt.subplots(figsize=(0.75 * TEXTWIDTH, 3.15))
    fig.subplots_adjust(left=0.35, right=0.975, bottom=0.115, top=0.9)
    h = 0.38
    for i, (_, d) in enumerate(rows):
        for dy, key, c in ((h / 2, "all", TEAL), (-h / 2, "upper", WINE)):
            y = len(rows) - 1 - i + dy
            v, lo, hi = split([d[key], *d[key + "_CI95"]])
            ax.barh(y, v, h - 0.05, color=c, zorder=3)
            ax.errorbar(v, y, xerr=[[lo], [hi]], fmt="none", zorder=4, **ERRORBAR)
    ax.axvline(50, color=INK2, lw=0.8, ls="--", zorder=2)  # chance
    ax.set_xlim(40, 100)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Balanced accuracy (\\%)")
    ax.xaxis.grid(True, **GRID)
    ax.set_yticks(range(len(rows))[::-1])
    ax.set_yticklabels([n for n, _ in rows])
    ax.tick_params(axis="y", length=0)
    fig.legend(handles=[Patch(color=TEAL, label="all test unitaries"), Patch(color=WINE, label="untrained upper half")],
               loc="upper center", bbox_to_anchor=(0.55, 0.995), ncol=2, frameon=False, handlelength=1.2,
               handletextpad=0.5, columnspacing=1.5, borderaxespad=0)
    save_figure(fig, "fig4_kernel_comparison")


def figure5():
    acc, precision = load("generalization_accuracy"), load("precision")
    fig = plt.figure(figsize=(TEXTWIDTH, 2.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1, 1], left=0.07, right=0.975, bottom=0.21, top=0.91, wspace=0.32)
    ax = fig.add_subplot(gs[0])
    bars = [("feature\nmap of the\nexperiment", "feature_map_of_experiment", GRAY),
            ("without\naverage", "without_average", GRAY), ("with\naverage", "with_average", TEAL)]
    for x, (_, k, c) in enumerate(bars):
        v, lo, hi = split(acc[k])
        ax.bar(x, v, 0.55, color=c, zorder=3)
        ax.errorbar(x, v, yerr=[[lo], [hi]], fmt="none", zorder=4, **ERRORBAR)
    ax.set_xticks(range(3))
    ax.set_xticklabels([b[0] for b in bars], linespacing=1.0)
    ax.tick_params(axis="x", length=0)
    ax.axhline(50, color=INK2, lw=0.8, ls="--", zorder=2)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylabel("Balanced accuracy (\\%)")
    panel_label(ax, "(a)", x=-0.14)

    bx = fig.add_subplot(gs[1])
    windings = [10, 30, 100, 300, 1000]
    v = np.array([split(acc["gradient"][str(n)]) for n in windings])
    bx.errorbar(windings, v[:, 0], yerr=v[:, 1:].T, fmt="-o", color=TEAL, elinewidth=0.8, capsize=2.0, capthick=0.8, **LINE)
    bx.axhline(100 * acc["with_average"][0], color=INK2, lw=0.8, ls="--", zorder=2)
    bx.set_xscale("log")
    bx.set_xlim(7, 1400)
    bx.set_xticks([10, 100, 1000])
    bx.set_xticklabels(["10", "100", "1000"])
    bx.set_xlabel("Phase windings")
    panel_label(bx, "(b)", x=-0.06)
    for a in (ax, bx):
        a.set_ylim(40, 100)
        a.set_yticks(range(40, 100, 10))
        a.yaxis.grid(True, **GRID)

    ax = fig.add_subplot(gs[2])
    r, y = np.array(precision["r_test"]), np.array(precision["y_test"])
    for label, c, name in ((0, GRAY, "non-entangling"), (1, TEAL, "entangling")):
        kw = dict(bins=np.linspace(0, 1, 21), weights=np.full((y == label).sum(), 1 / (y == label).sum()), color=c)
        ax.hist(r[y == label], alpha=0.55, lw=0, zorder=3, label=name, **kw)
        ax.hist(r[y == label], histtype="step", lw=1.0, zorder=4, **kw)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel("Bloch vector length $r$ of A")
    ax.set_ylabel("Fraction of unitaries")
    ax.yaxis.grid(True, **GRID)
    ax.legend(loc="upper left", frameon=False, handlelength=1.2, borderaxespad=0.3)
    panel_label(ax, "(c)", x=-0.06)
    save_figure(fig, "fig5_generalization")


def figure7():
    d, power = load("training_size_and_tau"), load("power_of_kernel")
    fig, axs = plt.subplots(1, 3, figsize=(TEXTWIDTH, 1.95))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.23, top=0.895, wspace=0.3)
    for ax, key, scale, label in ((axs[0], "training_size", 1, "Number of training unitaries"), (axs[1], "tau", 0.5, "$\\tau$")):
        for n, c in (("1", INK2), ("2", WINE), ("3", TEAL)):
            x = scale * np.array([float(k) for k in d[key][n]])  # tau in units of 1/J
            v = 100 * np.array(list(d[key][n].values()))
            ax.fill_between(x, v[:, 1], v[:, 2], color=c, alpha=0.18, lw=0, zorder=2)
            ax.plot(x, v[:, 0], "-o", color=c, lw=1.0, ms=2.5, zorder=3, label=f"{n}-branch")
        ax.axhline(50, color=INK2, lw=0.8, ls="--", zorder=1)
        ax.set_xlabel(label)
    axs[0].set_ylabel("Balanced accuracy (\\%)")
    axs[0].set_xlim(4, 62)
    axs[0].set_ylim(60, 100)
    axs[1].set_xlim(0, 0.52)
    axs[1].set_ylim(20, 102)
    axs[1].set_xticks([0, 1 / 8, 1 / 4, 3 / 8, 1 / 2])
    axs[1].set_xticklabels(["0", "$\\frac{1}{8J}$", "$\\frac{1}{4J}$", "$\\frac{3}{8J}$", "$\\frac{1}{2J}$"])
    axs[1].legend(loc="lower right", frameon=False, handlelength=1.6, borderaxespad=0, labelspacing=0.12)
    x = np.array([int(k) for k in power])
    for key, c, style in (("simulation", INK2, dict(ls="--", mfc="white")), ("experiment", INK, dict(ls="-"))):
        v = 100 * np.array([p[key] for p in power.values()])
        axs[2].fill_between(x, v[:, 1], v[:, 2], color=c, alpha=0.15, lw=0, zorder=2)
        axs[2].plot(x, v[:, 0], color=c, lw=1.0, marker="o", ms=2.5, zorder=3, label=key, **style)
    axs[2].set_xlim(0, 21)
    axs[2].set_xticks([1, 5, 10, 15, 20])
    axs[2].set_ylim(48, 102)
    axs[2].set_xlabel("Power $n$ of the kernel")
    axs[2].legend(loc="lower left", frameon=False, handlelength=1.8, borderaxespad=0, labelspacing=0.12)
    for ax, s in zip(axs, ("(a)", "(b)", "(c)")):
        ax.yaxis.grid(True, **GRID)
        panel_label(ax, s, x=-0.06)
    save_figure(fig, "fig7_accuracies")


def figure8():
    d = load("precision")
    fig, ax = plt.subplots(figsize=(0.6 * TEXTWIDTH, 2.3))
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.19, top=0.96)
    for key, c, label in (("single_scan", WINE, "single scan"), ("separate_measurements", TEAL, "144 separate measurements")):
        x = 100 * np.array([float(e) for e in d[key]])
        v = np.array([split(e) for e in d[key].values()])
        ax.errorbar(x, v[:, 0], yerr=v[:, 1:].T, fmt="-o", color=c, elinewidth=0.8, capsize=2.0, capthick=0.8, label=label, **LINE)
    ax.axhline(100 * d["without_errors"][0], color=INK2, lw=0.8, ls="--", zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(0.7, 300)
    ax.set_ylim(60, 95)
    ax.set_yticks(range(60, 100, 10))
    ax.set_xticks([1, 10, 100])
    ax.set_xticklabels(["1", "10", "100"])
    ax.set_xlabel("Error (\\% of the mean kernel value)")
    ax.set_ylabel("Balanced accuracy (\\%)")
    ax.yaxis.grid(True, **GRID)
    ax.legend(loc="lower left", frameon=False, handlelength=1.6, borderaxespad=0.3)
    save_figure(fig, "fig8_precision")


def figure10():
    d = load("encodings")
    n = np.array([int(k) for k in d])
    fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.5), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.155, top=0.80, wspace=0.12)
    lines = [("eq25_averaged", "equation (25), averaged", TEAL, True, -0.07),
             ("eq29_averaged", "equation (29), averaged", WINE, True, 0.07),
             ("eq25", "equation (25), not averaged", TEAL, False, -0.2),
             ("eq29", "equation (29), not averaged", WINE, False, 0.2)]
    for ax, key, s, title in zip(axs, ("family", "haar"), ("(a)", "(b)"), ("Two-parameter family", "Haar-random unitaries")):
        for k, label, c, averaged, dx in lines:
            v = np.array([split(e[k][key]) for e in d.values()])
            ax.errorbar(n + dx, v[:, 0], yerr=v[:, 1:].T, color=c, ls="-" if averaged else "--", marker="o", ms=3.8,
                        mfc=c if averaged else "white", mew=0.9, lw=1, elinewidth=0.7, capsize=1.8, zorder=3, label=label)
        ax.axhline(50, color=INK2, lw=0.8, ls=":", zorder=2)
        ax.yaxis.grid(True, **GRID)
        ax.set_xticks(n)
        ax.set_xlim(1.6, 10.4)
        ax.set_ylim(40, 102)
        ax.set_xlabel("Number of branches $n$")
        ax.set_title(title, fontsize=8, pad=4)
        panel_label(ax, s, x=-0.04)
    axs[0].set_ylabel("Balanced accuracy (\\%)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.53, 1.0),
               columnspacing=2, handlelength=2.6, borderaxespad=0, labelspacing=0.25)
    save_figure(fig, "fig10_encodings")


if __name__ == "__main__":
    for f in (figure4, figure5, figure7, figure8, figure10):
        f()
