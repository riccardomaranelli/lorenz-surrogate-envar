"""Training data for the surrogate: forced Lorenz trajectories from the reference solver.

Controls are drawn from the same prior as the T = 100 EnVar case (amplitude/phase
Fourier forcing, M = 5, omega0 = 0.5, covariance scale 12), with a random overall
strength in [0, 1], so the data cover both the uncontrolled and controlled regimes.

    python runners/01_make_data.py            # 300 trajectories of 20 time units
"""

import argparse

import numpy as np

from _paths import RESULTS, load_state0
from lorenz_opt import build_covariance_from_control, make_control, solve_lorenz


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-traj", type=int, default=300)
    p.add_argument("--T", type=float, default=20.0)
    p.add_argument("--dt", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    control = make_control("ampphase", M=5, omega0=0.5)
    B, _, _ = build_covariance_from_control(control, scale=12.0)
    L = np.linalg.cholesky(B)

    # pool of initial states on the attractor (uncontrolled spin-up)
    _, pool = solve_lorenz(control.theta_center, tf=400.0, dt=0.1, state0=load_state0(), control=control)
    pool = pool[:, 100:].T

    Q, TH = [], []
    for k in range(a.n_traj):
        strength = rng.uniform(0.0, 1.0) if k % 10 else 0.0  # every 10th trajectory is unforced
        theta = control.theta_center + strength * (L @ rng.standard_normal(control.n_params))
        q0 = pool[rng.integers(len(pool))]
        _, q = solve_lorenz(theta, tf=a.T, dt=a.dt, state0=q0, control=control)
        Q.append(q.T)
        TH.append(theta)
        if (k + 1) % 50 == 0:
            print(f"{k + 1}/{a.n_traj} trajectories")
    out = RESULTS / "surrogate"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "training_data.npz", q=np.array(Q), theta=np.array(TH), dt=a.dt)
    print("saved", out / "training_data.npz", np.array(Q).shape)


if __name__ == "__main__":
    main()
