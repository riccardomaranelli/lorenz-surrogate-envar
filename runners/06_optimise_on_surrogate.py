"""Design on the learned model, confirmation on the reference solver (T = 100).

Same control problem as the T = 100 case of lorenz-envar-adjoint (amplitude/phase forcing,
M = 5, omega0 = 0.5, covariance scale 12, N_e = 9, eps = 1e-2, L-BFGS-B in w):

  1. EnVar on the surrogate, on the cost averaged over --n-ic initial states: each
     gradient is one batched rollout of n_ic x (N_e + 1) trajectories.
  2. Backprop on the surrogate, in the same reduced space w (autodiff gradient).
  3. Both optimal controls, and the one from EnVar on the reference solver
     (data/best_T100_theta_opt.txt, from lorenz-envar-adjoint), are re-evaluated with the reference solver,
     from the optimisation initial state and from 16 other states on the attractor.

    python runners/06_optimise_on_surrogate.py
"""

import argparse
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import minimize

from _paths import RESULTS, load_state0, save_json
from _common import DATA
from lorenz_opt import build_covariance_from_control, build_E_from_covariance, make_control, solve_lorenz
from lorenz_opt.model import compute_fluctuation_cost_from_trajectory
from surrogate import fluctuation_observation, load_field, rk4_rollout

torch.set_default_dtype(torch.float64)
M, W0, H = 5, 0.5, 0.01


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--T", type=float, default=100.0)
    p.add_argument("--n-ens", type=int, default=9)
    p.add_argument("--eps-fd", type=float, default=1e-2)
    p.add_argument("--cov-scale", type=float, default=12.0)
    p.add_argument("--maxiter", type=int, default=40)
    p.add_argument("--n-check", type=int, default=16)
    p.add_argument("--n-ic", type=int, default=8, help="initial conditions averaged in the surrogate cost")
    p.add_argument("--skip-backprop", action="store_true")
    p.add_argument("--tag", default="")
    a = p.parse_args()

    out = RESULTS / "surrogate"
    field = load_field(out / "surrogate.pt")
    state0 = load_state0()
    control = make_control("ampphase", M=M, omega0=W0)
    B, _, _ = build_covariance_from_control(control, scale=a.cov_scale)
    E, _ = build_E_from_covariance(B, a.n_ens)
    th_e = control.theta_center
    Et, the = torch.tensor(E), torch.tensor(th_e)
    n = int(round(a.T / H))
    Ne = a.n_ens
    rng = np.random.default_rng(3)
    _, pool = solve_lorenz(th_e, tf=2000.0, dt=1.0, state0=state0, control=control)
    pool = pool[:, 50:].T
    draw = rng.choice(len(pool), a.n_check + a.n_ic, replace=False)
    check_states, train_states = pool[draw[:a.n_check]], pool[draw[a.n_check:]]
    q_train = torch.tensor([state0] + [list(q) for q in train_states[:a.n_ic - 1]])
    K = len(q_train)

    def obs(thetas):
        """Observation averaged over the K training initial states: returns (n_theta, 3K)/sqrt(K)."""
        nt = len(thetas)
        q0 = q_train.repeat(nt, 1)
        th = thetas.repeat_interleave(K, dim=0)
        Hk = fluctuation_observation(rk4_rollout(field, q0, th, n, H, M, W0))
        return Hk.reshape(nt, 3 * K) / K ** 0.5

    # --- 1. EnVar on the surrogate ----------------------------------------
    cache = {}

    def envar_eval(w):
        key = w.tobytes()
        if key not in cache:
            th0 = the + Et @ torch.tensor(w)
            with torch.no_grad():
                Hb = obs(torch.vstack([th0[None], th0[None] + a.eps_fd * Et.T])).numpy()
            Y = (Hb[1:] - Hb[0]).T / a.eps_fd
            J = 0.5 * Hb[0] @ Hb[0] + 0.5 * (Ne - 1) * w @ w
            cache.clear()
            cache[key] = (J, Y.T @ Hb[0] + (Ne - 1) * w)
        return cache[key]

    J0_sur = float(envar_eval(np.zeros(Ne))[0])
    hist_env = []
    tic = perf_counter()
    res_env = minimize(lambda w: envar_eval(w)[0], np.zeros(Ne), jac=lambda w: envar_eval(w)[1],
                       method="L-BFGS-B", callback=lambda w: hist_env.append(envar_eval(w)[0]),
                       options={"maxiter": a.maxiter, "ftol": 1e-10, "gtol": 1e-8, "maxls": 50})
    t_env = perf_counter() - tic
    theta_env = th_e + E @ res_env.x
    print(f"EnVar on surrogate: J = {res_env.fun:.3f} ({res_env.nit} it, {t_env:.0f} s)  {res_env.message}")

    # --- 2. backprop on the surrogate (same reduced space) --------------------
    hist_bp, grad_norms = [], []
    if a.skip_backprop:
        res_bp = None

    def bp_eval(w):
        wt = torch.tensor(w, requires_grad=True)
        Hb = obs((the + Et @ wt)[None])[0]
        J = 0.5 * (Hb ** 2).sum() + 0.5 * (Ne - 1) * (wt ** 2).sum()
        (g,) = torch.autograd.grad(J, wt)
        grad_norms.append(float(g.norm()))
        return float(J.detach()), g.numpy()

    tic = perf_counter()
    res_bp = None if a.skip_backprop else minimize(bp_eval, np.zeros(Ne), jac=True, method="L-BFGS-B",
                      callback=lambda w: hist_bp.append(bp_eval(w)[0]),
                      options={"maxiter": a.maxiter, "ftol": 1e-10, "gtol": 1e-8, "maxls": 50})
    t_bp = perf_counter() - tic
    theta_bp = th_e if res_bp is None else th_e + E @ res_bp.x
    if res_bp is not None:
        print(f"Backprop on surrogate: J = {res_bp.fun:.3f} ({res_bp.nit} it, {t_bp:.0f} s, "
              f"first |grad| = {grad_norms[0]:.2e})  {res_bp.message}")

    # --- 3. confirmation with the reference solver ----------------------------
    theta_ref = np.loadtxt(DATA / "best_T100_theta_opt.txt")
    starts = [list(state0)] + [list(q) for q in check_states]

    def ref_Jf(theta, q):
        t, traj = solve_lorenz(theta, tf=a.T, dt=H, state0=q, control=control)
        return compute_fluctuation_cost_from_trajectory(t, traj)[0]

    table = {}
    for name, theta in (("none", th_e), ("envar_surrogate", theta_env), ("backprop_surrogate", theta_bp),
                        ("envar_reference", theta_ref)):
        vals = np.array([ref_Jf(theta, q) for q in starts])
        table[name] = {"Jf_from_state0": float(vals[0]), "Jf_other_states_mean": float(vals[1:].mean()),
                       "Jf_other_states_max": float(vals[1:].max())}
    J0 = table["none"]
    for name, r in table.items():
        print(f"{name:20s} reference J_f/J_f0: from state0 {r['Jf_from_state0'] / J0['Jf_from_state0']:.3f}   "
              f"other states mean {r['Jf_other_states_mean'] / J0['Jf_other_states_mean']:.3f} "
              f"(max {r['Jf_other_states_max'] / J0['Jf_other_states_mean']:.3f})")

    save_json(out / f"optimise_on_surrogate{a.tag}.json", {
        "args": vars(a), "reference_check": table,
        "J0_surrogate": J0_sur,
        "envar_surrogate": {"J": res_env.fun, "nit": res_env.nit, "seconds": t_env, "history": hist_env,
                            "w": res_env.x, "theta": theta_env},
        "backprop_surrogate": None if res_bp is None else {"J": res_bp.fun, "nit": res_bp.nit, "seconds": t_bp, "history": hist_bp,
                               "grad_norms": grad_norms, "w": None if res_bp is None else res_bp.x,
                               "theta": theta_bp}})


if __name__ == "__main__":
    main()
