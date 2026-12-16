"""Is the surrogate a faithful chaotic emulator? Short-term error and long-term statistics.

Compares surrogate and reference solver on:
  * short-term error from the shared initial state (until trajectories decorrelate),
  * largest Lyapunov exponent (reference value about 0.91),
  * long-term statistics: mean and rms of x, y, z over 1000 time units,
  * the uncontrolled cost J0 of the T = 100 control problem.

    python runners/03_check_surrogate.py
"""

import numpy as np
import torch

from _paths import RESULTS, load_state0, save_json
from lorenz_opt import make_control, solve_lorenz
from lorenz_opt.model import compute_fluctuation_cost_from_trajectory
from surrogate import largest_lyapunov, load_field, rk4_rollout

torch.set_default_dtype(torch.float64)


def main():
    out = RESULTS / "surrogate"
    field = load_field(out / "surrogate.pt")
    control = make_control("ampphase", M=5, omega0=0.5)
    state0 = load_state0()
    h = 0.01
    zero = torch.zeros(1, control.n_params)

    # long run: statistics
    T_long = 1000.0
    t, q_ref = solve_lorenz(control.theta_center, tf=T_long, dt=h, state0=state0, control=control)
    with torch.no_grad():
        q_sur = rk4_rollout(field, torch.tensor([state0]), zero, int(round(T_long / h)), h, 5, 0.5)[0].numpy().T
    stats = {}
    for name, q in (("reference", q_ref), ("surrogate", q_sur)):
        stats[name] = {"mean": q[:, 1000:].mean(axis=1), "rms": q[:, 1000:].std(axis=1)}

    # short-term error: time until the error exceeds 10% of the attractor size
    err = np.linalg.norm(q_sur - q_ref, axis=0) / np.linalg.norm(q_ref.std(axis=1))
    t_dec = float(t[np.argmax(err > 0.1)])

    # J0 at T = 100
    J0 = {}
    for name, q in (("reference", q_ref[:, :10001]), ("surrogate", q_sur[:, :10001])):
        J0[name] = compute_fluctuation_cost_from_trajectory(t[:10001], q)[0]

    # separation of two nearby states, reference and surrogate (finite-time Lyapunov growth)
    d0 = 1e-6
    q1 = list(np.asarray(state0) + np.array([d0, 0.0, 0.0]))
    _, q_ref1 = solve_lorenz(control.theta_center, tf=40.0, dt=h, state0=q1, control=control)
    with torch.no_grad():
        q_sur1 = rk4_rollout(field, torch.tensor([q1]), zero, 4000, h, 5, 0.5)[0].numpy().T
    sep_ref = np.linalg.norm(q_ref1 - q_ref[:, :4001], axis=0)
    sep_sur = np.linalg.norm(q_sur1 - q_sur[:, :4001], axis=0)
    np.savez_compressed(out / "surrogate_check_traj.npz", t=t, q_ref=q_ref, q_sur=q_sur,
                        sep_ref=sep_ref, sep_sur=sep_sur, d0=d0)

    lam = largest_lyapunov(field, state0, h=h, n_steps=100_000)
    summary = {"lyapunov_surrogate": lam, "lyapunov_reference": 0.906,
               "error_10pct_time": t_dec, "stats": stats, "J0_T100": J0}
    save_json(out / "surrogate_check.json", summary)
    print(f"largest Lyapunov exponent: surrogate {lam:.3f}  (reference 0.906)")
    print(f"trajectory error reaches 10% of the attractor size at t = {t_dec:.2f}")
    for k in ("mean", "rms"):
        print(f"{k:5s} ref {np.round(stats['reference'][k], 2)}  sur {np.round(stats['surrogate'][k], 2)}")
    print(f"J0(T=100): reference {J0['reference']:.2f}  surrogate {J0['surrogate']:.2f}")


if __name__ == "__main__":
    main()
