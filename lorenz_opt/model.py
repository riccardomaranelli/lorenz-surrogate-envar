"""Forced Lorenz model, discrete fluctuation cost and covariance prior.

State model (open-loop forcing, additive):

    qdot = F(q) + u(t; theta)

Cost shared by the adjoint and EnVar optimisers:

    J(theta) = J_f + J_p
    J_f      = 1/(2 N_s) * sum_{j >= j_s} q'_j^T W q'_j     (discrete sample mean)
    J_p      = 1/2 (theta - theta_e)^T B^{-1} (theta - theta_e)

where q'_j = q_j - mean(q) over the retained window (the first
``transient_fraction`` of the samples is discarded).
"""

import numpy as np
from scipy.integrate import solve_ivp

from .controls import BASELINE

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0

# Forward ODE solver settings (module-level so runners can override them).
FORWARD_METHOD = "DOP853"
FORWARD_RTOL = 1e-10
FORWARD_ATOL = 1e-12


def lorenz_forced(t, state, theta, sigma=SIGMA, rho=RHO, beta=BETA, control=None):
    ctrl = BASELINE if control is None else control
    x, y, z = state
    fx, fy, fz = ctrl.force(t, theta)
    return np.array([
        sigma * (y - x) + fx,
        x * (rho - z) - y + fy,
        x * y - beta * z + fz,
    ])


def solve_lorenz(theta, sigma=SIGMA, rho=RHO, beta=BETA,
                 t0=0.0, tf=2.0, dt=0.001, state0=None,
                 rtol=None, atol=None, method=None, control=None):
    """Integrate the forced system; return samples on a uniform grid of step dt."""
    if state0 is None:
        state0 = [1.0, 1.0, 1.0]
    ctrl = BASELINE if control is None else control
    method = FORWARD_METHOD if method is None else method
    rtol = FORWARD_RTOL if rtol is None else rtol
    atol = FORWARD_ATOL if atol is None else atol

    t_eval = np.arange(t0, tf + 0.5 * dt, dt)
    t_eval = t_eval[t_eval <= tf]

    sol = solve_ivp(
        fun=lambda t, y: lorenz_forced(t, y, theta, sigma, rho, beta, control=ctrl),
        t_span=(t0, tf), y0=state0, t_eval=t_eval,
        method=method, rtol=rtol, atol=atol,
    )
    if not sol.success:
        raise RuntimeError("Lorenz integration failed: " + sol.message)
    return sol.t, sol.y


def compute_fluctuation_cost_from_trajectory(t, q, W=None, transient_fraction=0.2):
    if W is None:
        W = np.eye(3)
    i0 = int(transient_fraction * len(t))
    t_use = t[i0:]
    q_use = q[:, i0:]
    q_mean = np.mean(q_use, axis=1)
    q_prime = q_use - q_mean[:, None]
    density = np.einsum("it,ij,jt->t", q_prime, W, q_prime)
    J_fluct = 0.5 * float(np.mean(density))
    return J_fluct, q_mean, q_prime, t_use


def compute_prior(theta, B_inv=None, theta_prior_mean=None):
    theta = np.asarray(theta, dtype=float)
    if theta_prior_mean is None:
        theta_prior_mean = np.zeros_like(theta)
    dtheta = theta - theta_prior_mean
    if B_inv is None:
        return 0.0, np.zeros_like(theta)
    B_inv = np.asarray(B_inv, dtype=float)
    return float(0.5 * dtheta @ B_inv @ dtheta), B_inv @ dtheta


def compute_total_cost(t, q, theta, W=None, B_inv=None, theta_prior_mean=None,
                       transient_fraction=0.2):
    """Return (J, J_f, J_p, grad_prior, q_mean, q_prime, t_use)."""
    J_fluct, q_mean, q_prime, t_use = compute_fluctuation_cost_from_trajectory(
        t, q, W=W, transient_fraction=transient_fraction)
    J_prior, grad_prior = compute_prior(theta, B_inv=B_inv, theta_prior_mean=theta_prior_mean)
    return J_fluct + J_prior, J_fluct, J_prior, grad_prior, q_mean, q_prime, t_use


# ---------------------------------------------------------------------------
# Covariance prior B = D R D and ensemble matrix E
# ---------------------------------------------------------------------------

def nearest_spd_correlation(R, min_eig=1e-10):
    R = 0.5 * (R + R.T)
    eigvals, eigvecs = np.linalg.eigh(R)
    eigvals = np.maximum(eigvals, min_eig)
    R_spd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.maximum(np.diag(R_spd), min_eig))
    R_spd = R_spd / d[:, None] / d[None, :]
    return 0.5 * (R_spd + R_spd.T)


def build_covariance_from_control(control, scale=1.0,
                                  same_component_corr=0.3,
                                  same_harmonic_corr=0.2):
    """B = D R D with D = scale * diag(control.default_scales).

    Correlations: 0.3 between parameters acting on the same state component,
    0.2 between parameters of the same harmonic (max of the two if both hold).
    ``scale`` is the covariance knob gamma_B (B scales as gamma_B^2).
    Returns (B, std_devs, R).
    """
    meta = control.param_meta
    n = control.n_params
    scales = scale * np.asarray(control.default_scales, dtype=float)
    R = np.eye(n)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            r = 0.0
            if meta[i]["component"] == meta[j]["component"]:
                r = max(r, same_component_corr)
            if meta[i]["harmonic"] == meta[j]["harmonic"]:
                r = max(r, same_harmonic_corr)
            R[i, j] = r
    R = nearest_spd_correlation(R)
    B = np.diag(scales) @ R @ np.diag(scales)
    return 0.5 * (B + B.T), scales, R


def build_E_from_covariance(B, n_modes):
    """E = sqrt(N_e - 1) V_r Lambda_r^{1/2} from the leading eigenmodes of B.

    Then E E^T / (N_e - 1) = V_r Lambda_r V_r^T and, with theta = theta_e + E w,
    the prior becomes exactly 0.5 (N_e - 1) w^T w.
    Returns (E, info) with info["B_inv"] the pseudo-inverse of the rank-r B.
    """
    B = np.asarray(B, dtype=float)
    n_modes = int(min(n_modes, B.shape[0]))
    evals, evecs = np.linalg.eigh(0.5 * (B + B.T))
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    evecs = evecs[:, order]

    E = np.sqrt(max(n_modes - 1, 1)) * evecs[:, :n_modes] @ np.diag(np.sqrt(evals[:n_modes]))
    for j in range(E.shape[1]):  # deterministic sign convention
        if E[int(np.argmax(np.abs(E[:, j]))), j] < 0:
            E[:, j] *= -1.0

    B_red = E @ E.T / max(n_modes - 1, 1)
    info = {
        "B": B,
        "B_reduced": B_red,
        "B_inv": np.linalg.pinv(B_red, rcond=1e-12),
        "eigenvalues": evals,
        "n_modes": n_modes,
    }
    return E, info
