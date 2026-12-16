"""Neural-ODE surrogate of the forced Lorenz-63 system, written in PyTorch.

The surrogate learns the unforced dynamics from trajectories,

    qdot = F_nn(q) + u(t; theta),

where u is the same open-loop forcing as in ``lorenz_opt.controls``
(amplitude/phase Fourier form). The forcing enters additively and is known, so
the network only has to learn the autonomous part. Time stepping is classical
RK4 with a fixed step, so a whole ensemble of controls is advanced as one batch.
"""

import math

import numpy as np
import torch
from torch import nn

# Normalisation of the Lorenz state (attractor centred near z = 25).
Q_SHIFT = torch.tensor([0.0, 0.0, 25.0])
Q_SCALE = torch.tensor([8.0, 9.0, 8.5])
F_SCALE = 80.0  # typical size of the vector field


class VectorField(nn.Module):
    """MLP approximating the autonomous Lorenz vector field F(q)."""

    def __init__(self, width=128, depth=3):
        super().__init__()
        layers, d = [], 3
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        layers.append(nn.Linear(d, 3))
        self.net = nn.Sequential(*layers)

    def forward(self, q):
        z = (q - Q_SHIFT.to(q)) / Q_SCALE.to(q)
        return F_SCALE * self.net(z)


def forcing_ampphase(t, theta, M, omega0):
    """u_i(t) = sum_m A_{i,m} sin(m omega0 t + phi_{i,m}) for a batch of theta.

    theta: (B, 6M) with layout [A (3 x M), phi (3 x M)] as in FourierAmplitudePhase.
    t: python float. Returns (B, 3).
    """
    A = theta[:, :3 * M].reshape(-1, 3, M)
    phi = theta[:, 3 * M:].reshape(-1, 3, M)
    m = torch.arange(1, M + 1, dtype=theta.dtype, device=theta.device)
    return (A * torch.sin(m * omega0 * t + phi)).sum(dim=-1)


def rk4_rollout(field, q0, theta, n_steps, h, M, omega0, t0=0.0, every=1):
    """Advance a batch of states with RK4; return samples (B, n_saved, 3).

    q0: (B, 3); theta: (B, 6M). Every ``every`` steps the state is stored.
    """
    q = q0
    out = [q]
    t = t0
    for n in range(n_steps):
        u0 = forcing_ampphase(t, theta, M, omega0)
        uh = forcing_ampphase(t + 0.5 * h, theta, M, omega0)
        u1 = forcing_ampphase(t + h, theta, M, omega0)
        k1 = field(q) + u0
        k2 = field(q + 0.5 * h * k1) + uh
        k3 = field(q + 0.5 * h * k2) + uh
        k4 = field(q + h * k3) + u1
        q = q + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
        if (n + 1) % every == 0:
            out.append(q)
    return torch.stack(out, dim=1)


def fluctuation_observation(traj, transient_fraction=0.2):
    """rms fluctuation per component after discarding the transient.

    traj: (B, N, 3). Returns H (B, 3) with 0.5 |H|^2 = J_f, as in lorenz_opt.envar.
    """
    i0 = int(transient_fraction * traj.shape[1])
    q = traj[:, i0:, :]
    qp = q - q.mean(dim=1, keepdim=True)
    return torch.sqrt(torch.clamp((qp ** 2).mean(dim=1), min=0.0))


def load_field(path, dtype=torch.float64):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    field = VectorField(**ckpt["arch"])
    field.load_state_dict(ckpt["state_dict"])
    field = field.to(dtype)
    field.eval()
    for p in field.parameters():
        p.requires_grad_(False)
    return field


def largest_lyapunov(field, q0, h=0.01, n_steps=200_000, renorm=10, d0=1e-8, dtype=torch.float64):
    """Benettin estimate of the largest Lyapunov exponent of the surrogate (no forcing)."""
    zero = torch.zeros(1, 30, dtype=dtype)
    q = torch.as_tensor(q0, dtype=dtype).reshape(1, 3)
    p = q + d0 * torch.tensor([[1.0, 0.0, 0.0]], dtype=dtype)
    acc, n_renorm = 0.0, 0
    with torch.no_grad():
        for k in range(n_steps // renorm):
            both = torch.cat([q, p])
            traj = rk4_rollout(field, both, zero.expand(2, -1), renorm, h, 5, 0.5, every=renorm)
            q, p = traj[0:1, -1], traj[1:2, -1]
            d = float(torch.linalg.norm(p - q))
            if k > 100:  # skip a short transient
                acc += math.log(d / d0)
                n_renorm += 1
            p = q + (p - q) * (d0 / d)
    return acc / (n_renorm * renorm * h)


def to_numpy(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
