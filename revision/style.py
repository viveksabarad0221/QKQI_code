"""Common style of the figures: LaTeX text at 8 pt, drawn at the printed width."""
import os

import matplotlib.pyplot as plt

from common import FIGURES

TEXTWIDTH = 153 / 25.4  # inches
TEAL, WINE, GRAY, INK, INK2 = "#44AA99", "#882255", "#9a9a9a", "#191919", "#666666"
GRID = dict(color="#e2e2e2", lw=0.6, zorder=0)
ERRORBAR = dict(ecolor=INK, elinewidth=0.8, capsize=2.0, capthick=0.8)


def use_style():
    plt.rcParams.update({
        "text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    })


def panel_label(ax, s, x):
    ax.text(x, 1.03, s, transform=ax.transAxes, ha="right", va="bottom")


def save_figure(fig, name, png_dpi=200):
    fig.savefig(os.path.join(FIGURES, name + ".pdf"))
    fig.savefig(os.path.join(FIGURES, name + ".png"), dpi=png_dpi)
    print("saved figures/" + name)
