"""Figure style shared by the surrogate figures (serif fonts, inward ticks on all sides)."""

import matplotlib as mpl
import matplotlib.pyplot as plt

BLACK, RED, BLUE, GREY = "k", "#d62728", "#1f77b4", "0.45"
WIDTH = 7.0  # inches, two-column figure


def set_style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIX Two Text", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.2,
        "lines.markersize": 4.5,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "xtick.minor.size": 2.0, "ytick.minor.size": 2.0,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def panel_label(ax, text):
    ax.set_title(text, loc="left", fontsize=10.5, pad=4)


def save(fig, path_no_ext):
    fig.savefig(str(path_no_ext) + ".pdf")
    fig.savefig(str(path_no_ext) + ".png", dpi=220)
    plt.close(fig)
