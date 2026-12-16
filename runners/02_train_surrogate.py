"""Train the neural-ODE surrogate on short rollouts of the reference trajectories.

Loss: normalised mean-squared error of a K-step RK4 rollout of the surrogate
(forcing included) against the reference samples. 10% of the trajectories are
held out for validation.

    python runners/02_train_surrogate.py
"""

import argparse
from time import perf_counter

import numpy as np
import torch

from _paths import RESULTS, save_json
from surrogate import VectorField, rk4_rollout
from surrogate.model import Q_SCALE


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--K", type=int, default=10, help="rollout length (time steps) in the loss")
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = RESULTS / "surrogate"
    d = np.load(out / "training_data.npz")
    Q = torch.tensor(d["q"], dtype=torch.float32)          # (n_traj, N, 3)
    TH = torch.tensor(d["theta"], dtype=torch.float32)     # (n_traj, 30)
    h = float(d["dt"])
    n_traj, N, _ = Q.shape
    idx = rng.permutation(n_traj)
    n_val = n_traj // 10
    val_ids, train_ids = idx[:n_val], idx[n_val:]

    def batch(ids, size):
        tr = torch.as_tensor(rng.choice(ids, size))
        s = torch.as_tensor(rng.integers(0, N - a.K - 1, size))
        win = torch.stack([Q[tr, s + k] for k in range(a.K + 1)], dim=1)
        return win, TH[tr], s.to(torch.float32) * h

    def loss_fn(field, win, theta, t0):
        # rollout with per-sample start times: shift the phases instead of t
        M, w0 = 5, 0.5
        m = torch.arange(1, M + 1, dtype=theta.dtype)
        th = theta.clone()
        th[:, 3 * M:] = th[:, 3 * M:] + (m * w0 * t0[:, None, None]).expand(-1, 3, M).reshape(-1, 3 * M)
        pred = rk4_rollout(field, win[:, 0], th, a.K, h, M, w0)
        return (((pred[:, 1:] - win[:, 1:]) / Q_SCALE) ** 2).mean()

    field = VectorField(a.width, a.depth)
    opt = torch.optim.Adam(field.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=1e-5)
    val_batch = batch(val_ids, 4096)
    history = []
    tic = perf_counter()
    for it in range(1, a.steps + 1):
        loss = loss_fn(field, *batch(train_ids, a.batch))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 500 == 0 or it == 1:
            with torch.no_grad():
                val = float(loss_fn(field, *val_batch))
            history.append({"step": it, "train": float(loss), "val": val})
            print(f"step {it:6d}  train {float(loss):.3e}  val {val:.3e}  ({perf_counter() - tic:.0f} s)")

    torch.save({"arch": {"width": a.width, "depth": a.depth}, "state_dict": field.state_dict()},
               out / "surrogate.pt")
    save_json(out / "training_summary.json", {"args": vars(a), "history": history,
                                               "n_train": len(train_ids), "n_val": len(val_ids),
                                               "n_parameters": sum(p.numel() for p in field.parameters()),
                                               "wall_seconds": perf_counter() - tic})
    print("saved", out / "surrogate.pt")


if __name__ == "__main__":
    main()
