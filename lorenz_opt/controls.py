"""
Open-loop control parametrisations for the forced Lorenz system.

All controls are *open-loop*: the forcing ``u(t)`` depends only on time and on a
parameter vector ``theta``, never on the state. The forcing enters the dynamics
additively,

    qdot = F(q) + u(t; theta),

so the adjoint method only ever needs two things from a control:

    force(t, theta)             -> u in R^3
    force_jacobian_theta(t, th) -> du/dtheta in R^{3 x n_params}

This module defines a small ``Control`` interface and three concrete
parametrisations:

    SingleHarmonicControl   baseline: u_i = A_i sin(w_i t + phi_i)         (9 params)
    FourierAmplitudePhase   u_i = sum_m A_{i,m} sin(m w0 t + phi_{i,m})    (6M params)
    FourierSinCos           u_i = sum_m a_{i,m} sin(m w0 t)+b_{i,m} cos    (6M params)

Design notes
------------
* The baseline keeps frequencies as free parameters, whose derivative contains a
  secular term ``A_i t cos(w_i t + phi_i)`` that grows linearly in ``t``. This
  is one mechanism by which the adjoint gradient blows up at long horizons.
* The Fourier forms use *fixed* frequencies ``w_m = m w0``; only the amplitudes
  and phases (or sin/cos coefficients) are optimised. The sin/cos form is
  linear in its parameters, giving especially clean, bounded gradients.
* Every control exposes ``theta_center`` (the reference giving zero forcing) and
  ``default_scales`` (per-parameter covariance scales), and parameter metadata
  (component, harmonic, kind) used to build/label the covariance ``B``.
"""

import numpy as np


class Control:
    """Abstract open-loop control interface."""

    name = "abstract"

    @property
    def n_params(self):
        raise NotImplementedError

    @property
    def param_names(self):
        raise NotImplementedError

    @property
    def theta_center(self):
        """Reference parameter vector. Must give zero forcing."""
        raise NotImplementedError

    @property
    def default_scales(self):
        """Per-parameter covariance scales (std-dev units)."""
        raise NotImplementedError

    @property
    def param_meta(self):
        """List of dicts: {'component': 0/1/2, 'harmonic': m, 'kind': str}."""
        raise NotImplementedError

    def force(self, t, theta):
        raise NotImplementedError

    def force_jacobian_theta(self, t, theta):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Baseline single harmonic (9 parameters)
# ---------------------------------------------------------------------------

class SingleHarmonicControl(Control):
    """u_i(t) = A_i sin(w_i t + phi_i), theta = [A, w, phi] (3 each)."""

    name = "single_harmonic"

    def __init__(self, scale=1.0):
        self._scale = float(scale)

    @property
    def n_params(self):
        return 9

    @property
    def param_names(self):
        return ["Ax", "Ay", "Az", "omegax", "omegay", "omegaz",
                "phix", "phiy", "phiz"]

    @property
    def theta_center(self):
        # amplitudes 0 -> zero forcing; unit frequencies as a non-degenerate base
        return np.array([0., 0., 0., 1., 1., 1., 0., 0., 0.], dtype=float)

    @property
    def default_scales(self):
        # amplitudes, frequencies, phases
        return self._scale * np.array([2.5, 2.5, 2.5, 2.5, 2.5, 2.5,
                                       2.5, 2.5, 2.5], dtype=float)

    @property
    def param_meta(self):
        meta = []
        for c in range(3):
            meta.append({"component": c, "harmonic": 1, "kind": "A"})
        for c in range(3):
            meta.append({"component": c, "harmonic": 1, "kind": "omega"})
        for c in range(3):
            meta.append({"component": c, "harmonic": 1, "kind": "phi"})
        return meta

    def force(self, t, theta):
        Ax, Ay, Az, ox, oy, oz, px, py, pz = theta
        return np.array([
            Ax * np.sin(ox * t + px),
            Ay * np.sin(oy * t + py),
            Az * np.sin(oz * t + pz),
        ])

    def force_jacobian_theta(self, t, theta):
        Ax, Ay, Az, ox, oy, oz, px, py, pz = theta
        J = np.zeros((3, 9))
        s = [np.sin(ox * t + px), np.sin(oy * t + py), np.sin(oz * t + pz)]
        c = [np.cos(ox * t + px), np.cos(oy * t + py), np.cos(oz * t + pz)]
        A = [Ax, Ay, Az]
        for i in range(3):
            J[i, i] = s[i]              # dA
            J[i, 3 + i] = A[i] * t * c[i]  # d omega (secular term ~ t)
            J[i, 6 + i] = A[i] * c[i]      # d phi
        return J


# ---------------------------------------------------------------------------
# Fourier amplitude / phase (6M parameters)
# ---------------------------------------------------------------------------

class FourierAmplitudePhase(Control):
    """u_i(t) = sum_{m=1}^M A_{i,m} sin(m w0 t + phi_{i,m}), fixed w_m = m w0.

    Parameter layout (length 6M): all amplitudes then all phases, each block
    ordered (component, harmonic) = (x:1..M, y:1..M, z:1..M).
    """

    name = "fourier_ampphase"

    def __init__(self, M=3, omega0=1.0, scale=1.0):
        self.M = int(M)
        self.omega0 = float(omega0)
        self._scale = float(scale)

    @property
    def n_params(self):
        return 6 * self.M

    @property
    def param_names(self):
        comps = ["x", "y", "z"]
        names = [f"A_{comps[c]}{m+1}" for c in range(3) for m in range(self.M)]
        names += [f"phi_{comps[c]}{m+1}" for c in range(3) for m in range(self.M)]
        return names

    @property
    def theta_center(self):
        return np.zeros(self.n_params)  # zero amplitudes -> zero forcing

    @property
    def default_scales(self):
        M = self.M
        # amplitudes decay with harmonic index; phases get a uniform-ish scale
        amp = np.array([2.5 / (m + 1) for c in range(3) for m in range(M)])
        phase = np.full(3 * M, np.pi)
        return self._scale * np.concatenate([amp, phase])

    @property
    def param_meta(self):
        meta = []
        for c in range(3):
            for m in range(self.M):
                meta.append({"component": c, "harmonic": m + 1, "kind": "A"})
        for c in range(3):
            for m in range(self.M):
                meta.append({"component": c, "harmonic": m + 1, "kind": "phi"})
        return meta

    def _split(self, theta):
        M = self.M
        A = theta[:3 * M].reshape(3, M)
        phi = theta[3 * M:].reshape(3, M)
        return A, phi

    def force(self, t, theta):
        A, phi = self._split(np.asarray(theta, float))
        m = np.arange(1, self.M + 1)
        out = np.zeros(3)
        for i in range(3):
            out[i] = np.sum(A[i] * np.sin(m * self.omega0 * t + phi[i]))
        return out

    def force_jacobian_theta(self, t, theta):
        A, phi = self._split(np.asarray(theta, float))
        M = self.M
        m = np.arange(1, M + 1)
        J = np.zeros((3, self.n_params))
        for i in range(3):
            ang = m * self.omega0 * t + phi[i]
            # dA_{i,m}
            J[i, i * M:(i + 1) * M] = np.sin(ang)
            # dphi_{i,m}
            J[i, 3 * M + i * M: 3 * M + (i + 1) * M] = A[i] * np.cos(ang)
        return J


# ---------------------------------------------------------------------------
# Fourier sin / cos (6M parameters), linear in parameters
# ---------------------------------------------------------------------------

class FourierSinCos(Control):
    """u_i(t) = sum_{m=1}^M a_{i,m} sin(m w0 t) + b_{i,m} cos(m w0 t).

    Parameter layout (length 6M): all sin-coefficients then all cos-coefficients,
    each block ordered (component, harmonic). Linear in theta, so the Jacobian is
    state- and parameter-independent (depends only on t).
    """

    name = "fourier_sincos"

    def __init__(self, M=3, omega0=1.0, scale=1.0):
        self.M = int(M)
        self.omega0 = float(omega0)
        self._scale = float(scale)

    @property
    def n_params(self):
        return 6 * self.M

    @property
    def param_names(self):
        comps = ["x", "y", "z"]
        names = [f"a_{comps[c]}{m+1}" for c in range(3) for m in range(self.M)]
        names += [f"b_{comps[c]}{m+1}" for c in range(3) for m in range(self.M)]
        return names

    @property
    def theta_center(self):
        return np.zeros(self.n_params)

    @property
    def default_scales(self):
        M = self.M
        dec = np.array([1.8 / (m + 1) for c in range(3) for m in range(M)])
        return self._scale * np.concatenate([dec, dec])

    @property
    def param_meta(self):
        meta = []
        for kind in ("a", "b"):
            for c in range(3):
                for m in range(self.M):
                    meta.append({"component": c, "harmonic": m + 1, "kind": kind})
        return meta

    def _split(self, theta):
        M = self.M
        a = theta[:3 * M].reshape(3, M)
        b = theta[3 * M:].reshape(3, M)
        return a, b

    def force(self, t, theta):
        a, b = self._split(np.asarray(theta, float))
        m = np.arange(1, self.M + 1)
        out = np.zeros(3)
        for i in range(3):
            out[i] = np.sum(a[i] * np.sin(m * self.omega0 * t)
                            + b[i] * np.cos(m * self.omega0 * t))
        return out

    def force_jacobian_theta(self, t, theta):
        M = self.M
        m = np.arange(1, M + 1)
        s = np.sin(m * self.omega0 * t)
        c = np.cos(m * self.omega0 * t)
        J = np.zeros((3, self.n_params))
        for i in range(3):
            J[i, i * M:(i + 1) * M] = s            # da_{i,m}
            J[i, 3 * M + i * M: 3 * M + (i + 1) * M] = c  # db_{i,m}
        return J


# ---------------------------------------------------------------------------
# factory + helpers
# ---------------------------------------------------------------------------

def make_control(kind, M=3, omega0=1.0, scale=1.0):
    kind = str(kind).lower()
    if kind in ("single", "single_harmonic", "baseline"):
        return SingleHarmonicControl(scale=scale)
    if kind in ("ampphase", "fourier_ampphase", "amplitude_phase"):
        return FourierAmplitudePhase(M=M, omega0=omega0, scale=scale)
    if kind in ("sincos", "fourier_sincos"):
        return FourierSinCos(M=M, omega0=omega0, scale=scale)
    raise ValueError(f"unknown control kind: {kind}")


def amplitude_phase_from_sincos(a, b):
    """Recover (A, phi) from sin/cos coefficients: a sin + b cos = A sin(.+phi)."""
    A = np.hypot(a, b)
    phi = np.arctan2(b, a)
    return A, phi


# Default baseline instance, used where a control is not explicitly supplied.
BASELINE = SingleHarmonicControl()
