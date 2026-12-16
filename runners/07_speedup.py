"""Wall-clock time of many rollouts: surrogate in one batch vs reference solver in sequence.

Each rollout is a T = 40 trajectory with its own initial state and control, as
in an ensemble sensitivity averaged over initial conditions. Both run on CPU.
The reference solver is timed up to --ref-max rollouts.

    python runners/07_speedup.py
"""

import argparse
from time import perf_counter

import numpy as np
import torch

from _paths import RESULTS, load_state0, save_json
from lorenz_opt import build_covariance_from_control, make_control, solve_lorenz
from surrogate import load_field, rk4_rollout

torch.set_default_dtype(torch.float64)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--T", type=float, default=40.0)
    p.add_argument("--N", type=int, nargs="+", default=[10, 40, 160, 640, 2560])
    p.add_argument("--ref-max", type=int, default=160)
    a = p.parse_args()

    out = RESULTS / "surrogate"
    field = load_field(out / "surrogate.pt")
    control = make_control("ampphase", M=5, omega0=0.5)
    B, _, _ = build_covariance_from_control(control, scale=12.0)
    L = np.linalg.cholesky(B)
    rng = np.random.default_rng(0)
    _, pool = solve_lorenz(control.theta_center, tf=3000.0, dt=1.0, state0=load_state0(), control=control)
    pool = pool[:, 50:].T
    n = int(round(a.T / 0.01))

    rows = []
    for N in a.N:
        q0 = pool[rng.integers(len(pool), size=N)]
        th = 0.3 * (L @ rng.standard_normal((control.n_params, N))).T
        tic = perf_counter()
        with torch.no_grad():
            rk4_rollout(field, torch.tensor(q0), torch.tensor(th), n, 0.01, 5, 0.5, every=n)
        row = {"N": N, "surrogate_s": perf_counter() - tic}
        if N <= a.ref_max:
            tic = perf_counter()
            for k in range(N):
                solve_lorenz(th[k], tf=a.T, dt=0.01, state0=list(q0[k]), control=control)
            row["reference_s"] = perf_counter() - tic
        rows.append(row)
        print("  ".join(f"{k}={v:.3g}" for k, v in row.items()))
    save_json(out / "speedup.json", {"args": vars(a), "rows": rows, "threads": torch.get_num_threads()})


if __name__ == "__main__":
    main()
