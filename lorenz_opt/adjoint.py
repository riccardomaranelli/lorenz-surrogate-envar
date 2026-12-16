"""Adjoint gradient and L-BFGS-B optimisation in full theta-space.

Backward adjoint (terminal condition lambda(T) = 0):

    -dlambda/dt = (dF/dq)^T lambda + W (q - mean(q)) / N_s   on the retained window

    grad_theta J_f = sum_j (du/dtheta)(t_j)^T lambda_j

The 1/N_s source normalisation is consistent with the sample-mean cost (no dt
factor in either place). The prior gradient B^{-1}(theta - theta_e) is added.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

from .controls import BASELINE
from .model import SIGMA, RHO, BETA, solve_lorenz, compute_total_cost

# Backward solver settings (RK45/1e-8 is accurate enough and much faster than DOP853).
ADJOINT_METHOD = "RK45"
ADJOINT_RTOL = 1e-8
ADJOINT_ATOL = 1e-10


def lorenz_jacobian_state(q, sigma=SIGMA, rho=RHO, beta=BETA):
    x, y, z = q
    return np.array([
        [-sigma, sigma, 0.0],
        [rho - z, -1.0, -x],
        [y, x, -beta],
    ])


def solve_adjoint(t, q, q_mean, W=None, sigma=SIGMA, rho=RHO, beta=BETA,
                  transient_fraction=0.2):
    if W is None:
        W = np.eye(3)
    i0 = int(transient_fraction * len(t))
    t_start_cost = t[i0]
    n_use = len(t) - i0

    def rhs(tt, lam):
        q_tt = np.array([np.interp(tt, t, q[k]) for k in range(3)])
        Fq = lorenz_jacobian_state(q_tt, sigma, rho, beta)
        dLdq = (W @ (q_tt - q_mean)) / float(n_use) if tt >= t_start_cost else np.zeros(3)
        return -Fq.T @ lam - dLdq

    sol = solve_ivp(rhs, (t[-1], t[0]), np.zeros(3), t_eval=t[::-1],
                    method=ADJOINT_METHOD, rtol=ADJOINT_RTOL, atol=ADJOINT_ATOL)
    if not sol.success:
        raise RuntimeError("Adjoint integration failed: " + sol.message)
    return sol.y[:, ::-1]


def cost_and_adjoint_gradient(theta, sigma=SIGMA, rho=RHO, beta=BETA,
                              t0=0.0, tf=2.0, dt=0.001, state0=None,
                              W=None, B_inv=None, theta_prior_mean=None,
                              transient_fraction=0.2, control=None):
    """Return dict with J, J_f, J_p, grad, grad_norm (and t, q, lambda)."""
    control = BASELINE if control is None else control
    theta = np.asarray(theta, dtype=float)
    if W is None:
        W = np.eye(3)
    if theta_prior_mean is None:
        theta_prior_mean = np.zeros_like(theta)

    t, q = solve_lorenz(theta, sigma, rho, beta, t0=t0, tf=tf, dt=dt,
                        state0=state0, control=control)
    J, J_f, J_p, grad_prior, q_mean, _, _ = compute_total_cost(
        t, q, theta, W=W, B_inv=B_inv, theta_prior_mean=theta_prior_mean,
        transient_fraction=transient_fraction)

    lam = solve_adjoint(t, q, q_mean, W=W, sigma=sigma, rho=rho, beta=beta,
                        transient_fraction=transient_fraction)

    grad_fluct = np.zeros(theta.size)
    for k, tk in enumerate(t):
        grad_fluct += lam[:, k] @ control.force_jacobian_theta(tk, theta)

    grad = grad_fluct + grad_prior
    return {"J": J, "J_f": J_f, "J_p": J_p, "grad": grad,
            "grad_norm": float(np.linalg.norm(grad)),
            "grad_fluct": grad_fluct, "grad_prior": grad_prior,
            "t": t, "q": q, "lam": lam}


class _AdjointBlowUp(Exception):
    pass


def optimise_with_adjoint(theta0, maxiter=30, blowup_threshold=1e8, verbose=True,
                          **kwargs):
    """L-BFGS-B on the full theta vector using the adjoint gradient.

    ``kwargs`` are forwarded to :func:`cost_and_adjoint_gradient`. If the very
    first gradient norm exceeds ``blowup_threshold`` the run is aborted and
    flagged as a blow-up (the long-horizon failure mode of the adjoint).
    Returns (theta_final, history, info).
    """
    theta0 = np.asarray(theta0, dtype=float)
    history = {"J": [], "J_f": [], "J_p": [], "grad_norm": []}
    info = {"blowup": False, "initial_grad_norm": None, "initial_J": None,
            "success": False, "message": ""}

    def objective(theta):
        r = cost_and_adjoint_gradient(theta, **kwargs)
        for key in history:
            history[key].append(r[key])
        if verbose:
            print(f"ADJ: J={r['J']:.8e}  Jf={r['J_f']:.8e}  Jp={r['J_p']:.8e}  "
                  f"|grad|={r['grad_norm']:.3e}")
        if info["initial_grad_norm"] is None:
            info["initial_grad_norm"] = r["grad_norm"]
            info["initial_J"] = r["J"]
            if r["grad_norm"] > blowup_threshold:
                raise _AdjointBlowUp()
        return r["J"], r["grad"]

    try:
        res = minimize(objective, theta0, method="L-BFGS-B", jac=True,
                       options={"maxiter": maxiter, "ftol": 1e-10, "gtol": 1e-8,
                                "maxls": 50})
        theta_final = res.x
        info["success"] = bool(res.success)
        info["message"] = str(res.message)
    except _AdjointBlowUp:
        theta_final = theta0.copy()
        info["blowup"] = True
        info["message"] = (f"ADJOINT BLOW-UP: |grad|={info['initial_grad_norm']:.3e} "
                           f"> {blowup_threshold:.1e} at first evaluation")
        if verbose:
            print(info["message"])

    history = {k: np.asarray(v) for k, v in history.items()}
    return theta_final, history, info
