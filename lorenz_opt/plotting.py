"""Minimal paper-style plotting helpers."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def set_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10, "axes.labelsize": 11, "legend.fontsize": 9,
        "axes.linewidth": 0.8, "savefig.dpi": 300,
    })


def style_axes(ax):
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
    ax.tick_params(direction="in", which="both", top=True, right=True)
    return ax


def savefig(fig, path_no_ext):
    os.makedirs(os.path.dirname(path_no_ext) or ".", exist_ok=True)
    fig.savefig(path_no_ext + ".png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_overlay(t_ref, q_ref, t, q, path_no_ext, labels=("uncontrolled", "controlled")):
    """x, y, z histories: reference in black, controlled in red."""
    set_style()
    fig, axes = plt.subplots(3, 1, figsize=(6.0, 4.6), sharex=True)
    for i, (ax, name) in enumerate(zip(axes, ["x", "y", "z"])):
        ax.plot(t_ref, q_ref[i], color="black", lw=0.6, label=labels[0])
        if q is not None:
            ax.plot(t, q[i], color="tab:red", lw=0.7, label=labels[1])
        ax.set_ylabel(f"${name}(t)$")
        style_axes(ax)
    axes[0].legend(frameon=False, ncol=2, loc="upper right", fontsize=8)
    axes[-1].set_xlabel("$t$")
    fig.tight_layout(pad=0.4)
    savefig(fig, path_no_ext)


def plot_phase_xz(q_ref, q, path_no_ext):
    set_style()
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.plot(q_ref[0], q_ref[2], color="black", lw=0.4, label="uncontrolled")
    if q is not None:
        ax.plot(q[0], q[2], color="tab:red", lw=0.5, label="controlled")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$z$")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(pad=0.4)
    savefig(fig, path_no_ext)


def plot_history(history, path_no_ext, J0=None):
    """Objective components over evaluations (monotone best-so-far envelope)."""
    import numpy as np
    set_style()
    J = np.asarray(history["J"], dtype=float)
    if J.size == 0:
        return
    Jf = np.asarray(history["J_f"], dtype=float)
    Jp = np.asarray(history["J_p"], dtype=float)
    keep = [0] + [k for k in range(1, J.size) if J[k] < J[:k].min()]
    norm = J0 if J0 else 1.0
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    x = np.arange(len(keep))
    ax.semilogy(x, J[keep] / norm, "k-o", ms=3, label="$J$")
    ax.semilogy(x, np.maximum(Jf[keep], 1e-30) / norm, "-s", color="tab:blue", ms=3, label="$J_f$")
    ax.semilogy(x, np.maximum(Jp[keep], 1e-30) / norm, "-^", color="tab:red", ms=3, label="$J_p$")
    ax.set_xlabel("accepted iterate")
    ax.set_ylabel("$J/J_0$" if J0 else "$J$")
    style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout(pad=0.4)
    savefig(fig, path_no_ext)
