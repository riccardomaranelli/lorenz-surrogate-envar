"""Figures of the README, from the outputs of runners 03 to 07 (results/surrogate).

    python runners/08_make_figures.py            # writes figures/surrogate_*.{pdf,png}
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from _paths import REPO, RESULTS, load_state0
from lorenz_opt import make_control, solve_lorenz
from surrogate import load_field, rk4_rollout
from surrogate.plotting import BLACK, BLUE, GREY, RED, WIDTH, panel_label, save, set_style

RES = RESULTS / "surrogate"
FIG = REPO / "figures"
LAMBDA = 0.906


def load(name):
    return json.loads((RES / name).read_text())


def fig_chaotic_dynamics():
    d = np.load(RES / "surrogate_check_traj.npz")
    t, q_ref, q_sur = d["t"], d["q_ref"], d["q_sur"]
    chk = load("surrogate_check.json")
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.25), gridspec_kw={"width_ratios": [1.5, 1, 1]})

    m = t <= 25
    ax[0].plot(t[m], q_ref[0, m], color=BLACK, lw=0.9, label="Reference solver")
    ax[0].plot(t[m], q_sur[0, m], color=RED, lw=0.9, label="Surrogate")
    ax[0].set_xlabel("$t$")
    ax[0].set_ylabel("$x(t)$")
    ax[0].set_ylim(-22, 32)
    ax[0].legend(loc="upper center", ncol=2, handlelength=1.5, columnspacing=1.2)
    panel_label(ax[0], "(a)")

    ts = t[:len(d["sep_ref"])]
    ax[1].semilogy(ts, d["sep_ref"], color=BLACK, lw=0.9, label="Reference")
    ax[1].semilogy(ts, d["sep_sur"], color=RED, lw=0.9, label="Surrogate")
    ax[1].semilogy(ts, float(d["d0"]) * np.exp(LAMBDA * ts), "--", color=GREY, lw=1,
                   label=rf"$\delta_0 e^{{\lambda t}}$, $\lambda={LAMBDA}$")
    ax[1].set_ylim(1e-7, 1e3)
    ax[1].set_xlabel("$t$")
    ax[1].set_ylabel(r"Separation $\|\delta q\|$")
    ax[1].legend(loc="lower right", fontsize=7.5, handlelength=1.5)
    panel_label(ax[1], "(b)")

    s = slice(1000, None)
    for comp, ls, lab in ((0, "-", "x"), (2, "--", "z")):
        bins = np.linspace(-22, 22, 61) if comp == 0 else np.linspace(0, 50, 61)
        for q, c in ((q_ref, BLACK), (q_sur, RED)):
            pdf, e = np.histogram(q[comp, s], bins=bins, density=True)
            ax[2].plot(0.5 * (e[1:] + e[:-1]), pdf, ls, color=c, lw=1.0)
    ax[2].plot([], [], "-", color=GREY, label="$x$")
    ax[2].plot([], [], "--", color=GREY, label="$z$")
    ax[2].set_xlabel("State value")
    ax[2].set_ylabel("PDF ($t\\leq 1000$)")
    ax[2].set_ylim(0, 0.085)
    ax[2].legend(loc="upper left", handlelength=1.8)
    ax[2].text(0.97, 0.96, rf"$\lambda_{{\mathrm{{sur}}}}={chk['lyapunov_surrogate']:.3f}$" + "\n"
               + rf"$\lambda_{{\mathrm{{ref}}}}={chk['lyapunov_reference']:.3f}$",
               transform=ax[2].transAxes, ha="right", va="top", fontsize=8.5)
    panel_label(ax[2], "(c)")
    fig.tight_layout(w_pad=1.0)
    save(fig, FIG / "surrogate_chaotic_dynamics")


def fig_gradients():
    rows = load("gradients_vs_horizon.json")["rows"]
    T = np.array([r["T"] for r in rows])
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ra = [r for r in rows if "adjoint_reference_norm" in r]
    ax.semilogy([r["T"] for r in ra], [r["adjoint_reference_norm"] for r in ra], "-o", color=BLACK,
                mfc="white", label="Adjoint, reference solver")
    ax.semilogy(T, [r["backprop_norm"] for r in rows], "-^", color=RED, mfc="white",
                label="Backpropagation through surrogate")
    ax.semilogy(T, [r["envar_reference_norm"] for r in rows], "-o", color=BLUE, mfc="white", ms=3.5, lw=0.8,
                alpha=0.6, label="EnVar, reference solver")
    ax.semilogy(T, [r["envar_surrogate_norm"] for r in rows], "-s", color=BLUE, mfc="white",
                label="EnVar, surrogate")
    T0 = rows[1]["T"]
    ax.semilogy(T, rows[1]["adjoint_reference_norm"] * np.exp(LAMBDA * (T - T0)), "--", color=GREY, lw=1,
                label=rf"$Ce^{{\lambda T}}$, $\lambda={LAMBDA}$")
    ax.set_xlabel("Horizon $T$")
    ax.set_ylabel(r"Gradient norm $\|\nabla_\theta J_f\|$")
    ax.set_ylim(1e-1, 1e45)
    ax.legend(loc="upper left", fontsize=7.8)
    fig.tight_layout()
    save(fig, FIG / "surrogate_gradients_vs_horizon")


def fig_optimisation():
    opt = load("optimise_on_surrogate.json")
    chk = opt["reference_check"]
    env, bp = opt["envar_surrogate"], opt["backprop_surrogate"]
    J0 = chk["none"]["Jf_other_states_mean"]
    control = make_control("ampphase", M=5, omega0=0.5)
    state0 = load_state0()

    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.3), gridspec_kw={"width_ratios": [1, 0.9, 1.5]})
    henv = np.array([opt["J0_surrogate"]] + env["history"]) / opt["J0_surrogate"]
    ax[0].plot(np.arange(len(henv)), henv, "-s", color=BLUE, mfc="white", label="EnVar")
    hbp = np.array([opt["J0_surrogate"]] + (bp["history"] if bp else [])) / opt["J0_surrogate"]
    ax[0].plot(np.arange(len(hbp)), hbp, "-^", color=RED, mfc="white", ms=6, label="Backpropagation")
    ax[0].set_xlabel("Iteration")
    ax[0].set_ylabel(r"$J/J_0$ on the surrogate")
    ax[0].set_ylim(0, 1.1)
    ax[0].legend(loc="lower left")
    if bp:
        ax[0].annotate(rf"$\|\nabla J\|\approx 10^{{{np.log10(bp['grad_norms'][0]):.0f}}}$" + "\nline search fails",
                       xy=(0, 1.0), xytext=(2.2, 0.72), fontsize=8, color=RED,
                       arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
    panel_label(ax[0], "(a)")

    names = [("none", "None", GREY), ("backprop_surrogate", "Backprop", RED),
             ("envar_surrogate", "EnVar", BLUE)]
    vals = [chk[k]["Jf_other_states_mean"] / J0 for k, _, _ in names]
    ax[1].bar(range(3), vals, color=[c for *_, c in names], width=0.6)
    for i, v in enumerate(vals):
        ax[1].text(i, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax[1].set_xticks(range(3), [n for _, n, _ in names], fontsize=9)
    ax[1].set_xlabel("Control designed on the surrogate", fontsize=9)
    ax[1].tick_params(axis="x", length=0)
    ax[1].set_ylim(0, 1.25)
    ax[1].set_ylabel(r"$J_f/J_{f,0}$, reference solver")
    panel_label(ax[1], "(b)")

    t, q0 = solve_lorenz(control.theta_center, tf=100.0, dt=0.01, state0=state0, control=control)
    _, q1 = solve_lorenz(np.array(env["theta"]), tf=100.0, dt=0.01, state0=state0, control=control)
    field = load_field(RES / "surrogate.pt")
    with torch.no_grad():
        q1s = rk4_rollout(field, torch.tensor([state0], dtype=torch.float64),
                          torch.tensor(np.array(env["theta"]))[None], 10000, 0.01, 5, 0.5)[0].numpy().T
    s = t >= 20  # after the transient
    ax[2].plot(q0[0, s], q0[2, s], color=GREY, lw=0.3, alpha=0.7, label="Uncontrolled")
    ax[2].plot(q1[0, s], q1[2, s], color=RED, lw=0.8, label="Controlled, reference solver")
    ax[2].plot(q1s[0, s], q1s[2, s], "--", color=BLUE, lw=0.8, label="Controlled, surrogate")
    ax[2].set_xlabel("$x$")
    ax[2].set_ylabel("$z$")
    ax[2].set_ylim(0, 68)
    ax[2].set_xlim(-21, 21)
    ax[2].legend(loc="upper left", ncol=1, fontsize=7.3, handlelength=1.8, labelspacing=0.25)
    panel_label(ax[2], "(c)")
    fig.tight_layout(w_pad=0.8)
    save(fig, FIG / "surrogate_optimisation")


def fig_speedup_and_sensitivity():
    sp = load("speedup.json")["rows"]
    av_file = max(RES.glob("averaged_sensitivity_*.json"), key=lambda f: f.stat().st_mtime)
    av = load(av_file.name)
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH * 0.8, 2.5))
    N = np.array([r["N"] for r in sp])
    ax[0].loglog(N, [r["surrogate_s"] for r in sp], "-s", color=BLUE, mfc="white", label="Surrogate, one batch")
    rr = [r for r in sp if "reference_s" in r]
    ax[0].loglog([r["N"] for r in rr], [r["reference_s"] for r in rr], "-o", color=BLACK, mfc="white",
                 label="Reference solver, sequential")
    per = np.mean([r["reference_s"] / r["N"] for r in rr])
    ax[0].loglog(N, per * N, ":", color=BLACK, lw=0.9, label="Reference, linear extrapolation")
    ax[0].set_xlabel("Number of rollouts ($T=40$)")
    ax[0].set_ylabel("Wall-clock time [s]")
    ax[0].legend(loc="upper left", fontsize=7.5)
    panel_label(ax[0], "(a)")
    for r in rr[-1:]:
        ax[0].annotate(f"{r['reference_s'] / r['surrogate_s']:.0f}$\\times$", xy=(r["N"], np.sqrt(r["reference_s"] * r["surrogate_s"])),
                       xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5)

    rows = av["rows"]
    K = [r["K"] for r in rows]
    ax[1].semilogx(K, [r["cos_surrogate_vs_reference"] for r in rows], "-s", color=BLUE, mfc="white",
                   label="Surrogate vs reference")
    ax[1].semilogx(K, [r["cos_reference_setA_vs_setB"] for r in rows], "-o", color=BLACK, mfc="white",
                   label="Reference vs reference\n(disjoint initial states)")
    Kall = 2 * av["args"]["K_max"]
    ax[1].plot([Kall], [av["cos_surrogate_vs_reference_all"]], "*", color=BLUE, ms=9,
               label=f"Surrogate vs reference, {Kall} states")
    ax[1].set_xticks([1, 2, 4, 8, 16, 32, 64], ["1", "2", "4", "8", "16", "32", "64"])
    ax[1].minorticks_off()
    ax[1].set_xlabel("Initial states averaged $K$")
    ax[1].set_ylabel("Cosine of ensemble gradients")
    ax[1].set_ylim(0, 1.05)
    ax[1].legend(loc="lower right", fontsize=7.3)
    panel_label(ax[1], "(b)")
    fig.tight_layout(w_pad=1.2)
    save(fig, FIG / "surrogate_speedup_and_sensitivity")


def main():
    set_style()
    FIG.mkdir(exist_ok=True)
    fig_chaotic_dynamics()
    fig_gradients()
    fig_speedup_and_sensitivity()
    if (RES / "optimise_on_surrogate.json").exists():
        fig_optimisation()
    print("figures in", FIG)


if __name__ == "__main__":
    main()
