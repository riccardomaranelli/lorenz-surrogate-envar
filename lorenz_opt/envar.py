"""Ensemble-variational (EnVar) optimisation in a reduced covariance subspace.

    theta(w) = theta_e + E w,         B_r = E E^T / (N_e - 1)

    J(w) = 1/2 H(theta)^T H(theta) + 1/2 (N_e - 1) w^T w

    grad_w J ~= Y^T H + (N_e - 1) w,
    Y[:, k]  = [H(theta + eps E[:, k]) - H(theta)] / eps     (one-sided FD)

The observation is the vector of rms fluctuations of the three components,
H_i = sqrt(mean_j q'_{i,j}^2), so that 1/2 H^T H = J_f. No hard bounds are
imposed on theta or w: admissibility is controlled by the prior alone.
"""

import os

import numpy as np
from scipy.optimize import minimize

from .controls import BASELINE
from .model import SIGMA, RHO, BETA, solve_lorenz, compute_fluctuation_cost_from_trajectory


def _observe(theta, sigma, rho, beta, t0, tf, dt, state0, transient_fraction, control):
    theta = np.asarray(theta, dtype=float)
    if np.any(~np.isfinite(theta)):
        return None
    try:
        t, q = solve_lorenz(theta, sigma, rho, beta, t0=t0, tf=tf, dt=dt,
                            state0=state0, control=control)
    except Exception:
        return None
    J_f, _, q_prime, _ = compute_fluctuation_cost_from_trajectory(
        t, q, transient_fraction=transient_fraction)
    H = np.sqrt(np.maximum(np.mean(q_prime ** 2, axis=1), 0.0))
    return {"H": H, "J_f": J_f, "t": t, "q": q}


class EnVarOptimiser:
    """EnVar with a finite-difference ensemble gradient and L-BFGS-B in w-space."""

    def __init__(self, theta_center, E,
                 sigma=SIGMA, rho=RHO, beta=BETA, t0=0.0, tf=2.0, dt=0.001,
                 state0=None, transient_fraction=0.2, eps_fd=1e-3,
                 control=None, output_dir=None, verbose=False):
        self.theta_center = np.asarray(theta_center, dtype=float)
        self.E = np.asarray(E, dtype=float)
        self.n_parameters, self.n_ens = self.E.shape
        if self.n_parameters != self.theta_center.size:
            raise ValueError("E and theta_center have inconsistent dimensions.")
        self.kw = dict(sigma=sigma, rho=rho, beta=beta, t0=t0, tf=tf, dt=dt,
                       state0=[1.0, 1.0, 1.0] if state0 is None else state0,
                       transient_fraction=transient_fraction,
                       control=BASELINE if control is None else control)
        self.eps_fd = float(eps_fd)
        self.output_dir = output_dir
        self.verbose = verbose
        self.n_getJ = 0
        self._last_w = None
        self._last_H = None
        self.history = {"J": [], "J_f": [], "J_p": [], "grad_norm": []}
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

    def theta_from_w(self, w):
        return self.theta_center + self.E @ np.asarray(w, dtype=float).reshape(-1)

    def evaluate(self, theta):
        return _observe(theta, **self.kw)

    # -- objective --------------------------------------------------------
    def getJ(self, w):
        self.n_getJ += 1
        w = np.asarray(w, dtype=float).reshape(-1)
        obs = self.evaluate(self.theta_from_w(w))
        if obs is None:
            self._last_w, self._last_H = None, None
            return 1e30
        H = obs["H"]
        J_obs = 0.5 * float(H @ H)
        J_prior = 0.5 * (self.n_ens - 1) * float(w @ w)
        J = J_obs + J_prior
        self._last_w, self._last_H = w.copy(), H.copy()
        self.history["J"].append(J)
        self.history["J_f"].append(J_obs)
        self.history["J_p"].append(J_prior)
        if self.verbose:
            print(f"ENV: eval {self.n_getJ:04d}  J={J:.8e}  Jf={J_obs:.8e}  Jp={J_prior:.8e}")
        if self.output_dir:
            with open(os.path.join(self.output_dir, "objective_history.txt"), "a",
                      encoding="utf-8") as f:
                f.write(f"{self.n_getJ}\t{J:.16e}\t{J_obs:.16e}\t{J_prior:.16e}\n")
        return J

    def ensemble_sensitivity(self, w):
        """Return (Y, H_base) at w; Y has one column per ensemble direction."""
        w = np.asarray(w, dtype=float).reshape(-1)
        if self._last_w is None or np.linalg.norm(w - self._last_w) > 1e-14:
            if self.getJ(w) >= 1e29:
                return None, None
        theta = self.theta_from_w(w)
        H_base = self._last_H.copy()
        Y = np.zeros((H_base.size, self.n_ens))
        for k in range(self.n_ens):
            obs_k = self.evaluate(theta + self.eps_fd * self.E[:, k])
            H_k = 1e15 * np.ones_like(H_base) if obs_k is None else obs_k["H"]
            Y[:, k] = (H_k - H_base) / self.eps_fd
        return Y, H_base

    def getdJ(self, w):
        w = np.asarray(w, dtype=float).reshape(-1)
        Y, H = self.ensemble_sensitivity(w)
        if Y is None:
            grad = 1e20 * np.ones(self.n_ens)
        else:
            grad = Y.T @ H + (self.n_ens - 1) * w
        self.history["grad_norm"].append(float(np.linalg.norm(grad)))
        return grad

    def physical_gradient(self, w, eigenvalues):
        """Map the reduced gradient Y^T H to theta-space (to compare with the adjoint).

        g_theta = E diag(1 / ((N_e - 1) lambda_k)) Y^T H
        """
        Y, H = self.ensemble_sensitivity(w)
        lam = np.asarray(eigenvalues[:self.n_ens], dtype=float)
        return self.E @ ((Y.T @ H) / ((self.n_ens - 1) * lam))

    # -- optimisation -----------------------------------------------------
    def optimise(self, w0=None, maxiter=30, ftol=1e-10, gtol=1e-8, maxls=50):
        w0 = np.zeros(self.n_ens) if w0 is None else np.asarray(w0, dtype=float)
        res = minimize(self.getJ, w0, jac=self.getdJ, method="L-BFGS-B",
                       options={"maxiter": maxiter, "ftol": ftol, "gtol": gtol,
                                "maxls": maxls})
        self.history = {k: np.asarray(v) for k, v in self.history.items()}
        return res
