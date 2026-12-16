"""Ensemble sensitivity of a statistical quantity, averaged over initial conditions.

From a single chaotic trajectory, the ensemble (finite-difference) gradient of a
finite-time average is bounded but noisy. Averaging it over K initial conditions
on the attractor estimates the sensitivity of the mean cost E_q0[J_f]. The
surrogate runs all K x (N_e + 1) rollouts as one batch.

For each K, the averaged reduced gradient from the surrogate is compared with the
one from the reference solver on the same initial conditions, and the reference
noise level is measured by comparing two disjoint sets of initial conditions.

    python runners/05_averaged_sensitivity.py
"""

import argparse
from time import perf_counter

import numpy as np
import torch

from _paths import RESULTS, load_state0, save_json
from lorenz_opt import (EnVarOptimiser, build_covariance_from_control, build_E_from_covariance,
                        make_control, solve_lorenz)
from surrogate import fluctuation_observation, load_field, rk4_rollout

torch.set_default_dtype(torch.float64)
M, W0, H = 5, 0.5, 0.01


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--T", type=float, default=40.0)
    p.add_argument("--K-max", type=int, default=32, help="initial conditions per set (two sets are used)")
    p.add_argument("--n-ens", type=int, default=9)
    p.add_argument("--eps-fd", type=float, default=1e-2)
    p.add_argument("--cov-scale", type=float, default=12.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--base-scale", type=float, default=0.5,
                   help="evaluate at theta = base_scale * theta_opt (data/best_T100_theta_opt.txt)")
    a = p.parse_args()

    out = RESULTS / "surrogate"
    field = load_field(out / "surrogate.pt")
    control = make_control("ampphase", M=M, omega0=W0)
    B, _, _ = build_covariance_from_control(control, scale=a.cov_scale)
    E, _ = build_E_from_covariance(B, a.n_ens)
    from _common import DATA
    th_e = control.theta_center + a.base_scale * (np.loadtxt(DATA / "best_T100_theta_opt.txt") - control.theta_center)
    n = int(round(a.T / H))

    rng = np.random.default_rng(a.seed)
    _, pool = solve_lorenz(control.theta_center, tf=2000.0, dt=1.0, state0=load_state0(), control=control)
    pool = pool[:, 50:].T
    ics = pool[rng.choice(len(pool), 2 * a.K_max, replace=False)]

    thetas = np.vstack([th_e[None], th_e[None] + a.eps_fd * E.T])          # (N_e + 1, 30)
    n_c = len(thetas)

    # surrogate: all initial conditions x controls in one batch
    tic = perf_counter()
    q0 = torch.tensor(np.repeat(ics, n_c, axis=0))
    th = torch.tensor(np.tile(thetas, (len(ics), 1)))
    with torch.no_grad():
        Hs = fluctuation_observation(rk4_rollout(field, q0, th, n, H, M, W0)).numpy().reshape(len(ics), n_c, 3)
    t_sur = perf_counter() - tic

    # reference solver, same initial conditions and controls (sequential)
    tic = perf_counter()
    env = EnVarOptimiser(th_e, E, tf=a.T, dt=H, eps_fd=a.eps_fd, control=control)
    Hr = np.zeros_like(Hs)
    for i, q in enumerate(ics):
        env.kw["state0"] = list(q)
        for c in range(n_c):
            Hr[i, c] = env.evaluate(thetas[c])["H"]
    t_ref = perf_counter() - tic

    def reduced_grad(Hset):
        Y = (Hset[:, 1:] - Hset[:, :1]) / a.eps_fd                          # (K, N_e, 3)
        return np.einsum("kej,kj->ke", Y, Hset[:, 0])                        # per-IC Y^T H

    gs, gr = reduced_grad(Hs), reduced_grad(Hr)
    rows = []
    for K in [1, 2, 4, 8, 16, 32, 64, 128]:
        if K > a.K_max:
            break
        A, Bset = slice(0, K), slice(a.K_max, a.K_max + K)
        rows.append({"K": K,
                     "cos_surrogate_vs_reference": cosine(gs[A].mean(0), gr[A].mean(0)),
                     "cos_reference_setA_vs_setB": cosine(gr[A].mean(0), gr[Bset].mean(0)),
                     "cos_surrogate_setA_vs_setB": cosine(gs[A].mean(0), gs[Bset].mean(0)),
                     "Jf_mean_surrogate": float(0.5 * (Hs[A, 0] ** 2).sum(1).mean()),
                     "Jf_mean_reference": float(0.5 * (Hr[A, 0] ** 2).sum(1).mean())})
        r = rows[-1]
        print(f"K={K:3d}  cos(sur, ref)={r['cos_surrogate_vs_reference']:+.3f}  "
              f"cos(ref A, ref B)={r['cos_reference_setA_vs_setB']:+.3f}  "
              f"cos(sur A, sur B)={r['cos_surrogate_setA_vs_setB']:+.3f}  "
              f"Jf sur {r['Jf_mean_surrogate']:.1f} ref {r['Jf_mean_reference']:.1f}")
    allK = slice(0, 2 * a.K_max)
    summary = {"args": vars(a), "rows": rows,
               "cos_surrogate_vs_reference_all": cosine(gs[allK].mean(0), gr[allK].mean(0)),
               "rollouts": int(len(ics) * n_c), "seconds_surrogate_batch": t_sur,
               "seconds_reference_sequential": t_ref}
    print(f"all {2 * a.K_max} ICs: cos(sur, ref) = {summary['cos_surrogate_vs_reference_all']:+.3f}")
    print(f"{summary['rollouts']} rollouts: surrogate batch {t_sur:.0f} s, reference sequential {t_ref:.0f} s")
    save_json(out / f"averaged_sensitivity_T{a.T:g}_base{a.base_scale:g}.json", summary)


if __name__ == "__main__":
    main()
