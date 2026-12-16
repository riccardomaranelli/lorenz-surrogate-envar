"""Gradients through the learned surrogate vs horizon T: backpropagation vs EnVar.

At theta = theta_e (no forcing), for the T = 100 control problem setting
(amplitude/phase forcing, M = 5, covariance scale 12, N_e = 9, eps = 1e-2):

  * backprop:  autodiff of J_f through the surrogate rollout (the adjoint of the network),
  * EnVar:     ensemble gradient on the surrogate, the 10 rollouts run as one batch,
  * reference: adjoint and EnVar gradients of the reference solver (lorenz_opt).

Reported: gradient norms, and the cosine between surrogate and reference gradients.

    python runners/04_gradients_vs_horizon.py --T 1 2 5 10 20 40 60 100
"""

import argparse
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch

from _paths import RESULTS, load_state0, save_json
from lorenz_opt import (EnVarOptimiser, build_covariance_from_control, build_E_from_covariance,
                        cost_and_adjoint_gradient, make_control)
from lorenz_opt.plotting import savefig, set_style, style_axes
from surrogate import fluctuation_observation, load_field, rk4_rollout

torch.set_default_dtype(torch.float64)
M, W0, H = 5, 0.5, 0.01


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--T", type=float, nargs="+", default=[1, 2, 5, 10, 20, 40, 60, 100])
    p.add_argument("--n-ens", type=int, default=9)
    p.add_argument("--eps-fd", type=float, default=1e-2)
    p.add_argument("--cov-scale", type=float, default=12.0)
    p.add_argument("--adjoint-max-T", type=float, default=60.0)
    a = p.parse_args()

    out = RESULTS / "surrogate"
    field = load_field(out / "surrogate.pt")
    state0 = load_state0()
    control = make_control("ampphase", M=M, omega0=W0)
    B, _, _ = build_covariance_from_control(control, scale=a.cov_scale)
    E, info = build_E_from_covariance(B, a.n_ens)
    lam = info["eigenvalues"][:a.n_ens]
    Et = torch.tensor(E)
    th_e = torch.tensor(control.theta_center)
    q0 = torch.tensor([state0])

    rows = []
    for T in a.T:
        n = int(round(T / H))
        # backpropagation through the surrogate rollout
        tic = perf_counter()
        theta = th_e.clone().reshape(1, -1).requires_grad_(True)
        Hs = fluctuation_observation(rk4_rollout(field, q0, theta, n, H, M, W0))
        Jf = 0.5 * (Hs ** 2).sum()
        (g_bp,) = torch.autograd.grad(Jf, theta)
        g_bp = g_bp.reshape(-1).numpy()
        t_bp = perf_counter() - tic

        # EnVar on the surrogate: base + N_e perturbed controls in one batch
        tic = perf_counter()
        with torch.no_grad():
            thetas = torch.cat([th_e[None], th_e[None] + a.eps_fd * Et.T])
            Hb = fluctuation_observation(rk4_rollout(field, q0.expand(len(thetas), -1), thetas, n, H, M, W0)).numpy()
        Y = (Hb[1:] - Hb[0]).T / a.eps_fd
        yth_sur = Y.T @ Hb[0]                                   # reduced gradient of J_f
        g_env_sur = E @ (yth_sur / ((a.n_ens - 1) * lam))         # mapped to theta-space
        t_env = perf_counter() - tic

        # reference EnVar (and adjoint for moderate T)
        env = EnVarOptimiser(control.theta_center, E, tf=T, dt=H, state0=state0, eps_fd=a.eps_fd, control=control)
        Yr, Hr = env.ensemble_sensitivity(np.zeros(a.n_ens))
        yth_ref = Yr.T @ Hr
        g_env_ref = E @ (yth_ref / ((a.n_ens - 1) * lam))
        row = {"T": T, "backprop_norm": float(np.linalg.norm(g_bp)),
               "envar_surrogate_norm": float(np.linalg.norm(g_env_sur)),
               "envar_reference_norm": float(np.linalg.norm(g_env_ref)),
               "cos_envar_surrogate_vs_reference": cosine(yth_sur, yth_ref),
               "Jf_surrogate": float(0.5 * Hb[0] @ Hb[0]), "Jf_reference": float(0.5 * Hr @ Hr),
               "seconds_backprop": t_bp, "seconds_envar_batch": t_env}
        if T <= a.adjoint_max_T:
            adj = cost_and_adjoint_gradient(control.theta_center, tf=T, dt=H, state0=state0,
                                            B_inv=None, control=control)
            row["adjoint_reference_norm"] = float(np.linalg.norm(adj["grad"]))
            row["cos_backprop_vs_adjoint"] = cosine(g_bp, adj["grad"])
        rows.append(row)
        print("  ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        save_json(out / "gradients_vs_horizon.json", {"args": vars(a), "rows": rows})

    T = np.array([r["T"] for r in rows])
    set_style()
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.semilogy(T, [r["backprop_norm"] for r in rows], "-o", color="tab:red", mfc="white", ms=4.5,
                label="Backprop through surrogate")
    ra = [r for r in rows if "adjoint_reference_norm" in r]
    ax.semilogy([r["T"] for r in ra], [r["adjoint_reference_norm"] for r in ra], "k--", lw=1,
                label="Adjoint, reference solver")
    ax.semilogy(T, [r["envar_surrogate_norm"] for r in rows], "-s", color="tab:blue", mfc="white", ms=4,
                label="EnVar on surrogate")
    ax.semilogy(T, [r["envar_reference_norm"] for r in rows], ":", color="tab:blue", lw=1.2,
                label="EnVar, reference solver")
    ax.set_xlabel("horizon $T$")
    ax.set_ylabel(r"$\|\nabla_\theta J_f\|$ at $\theta_e$")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout(pad=0.4)
    savefig(fig, str(out / "fig_gradients_vs_horizon"))
    print("outputs in", out)


if __name__ == "__main__":
    main()
