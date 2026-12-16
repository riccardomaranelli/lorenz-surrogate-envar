# Ensemble sensitivities through a learned surrogate of a chaotic system

A small pilot study on the forced Lorenz-63 system. A neural surrogate is trained
in PyTorch on trajectories of a reference solver, then used to compute
sensitivities and to design an open-loop control, which is checked with the
reference solver.

The question is the one met by any learned model of chaotic dynamics:

- **Backpropagation** through a long rollout of the surrogate gives the exact adjoint
  of the network. If the surrogate is faithful to the chaotic dynamics, this gradient
  grows like `exp(λT)` and becomes unusable, as the adjoint of the original solver does.
- **Ensemble (EnVar) sensitivities** use only forward rollouts of perturbed controls.
  On a learned model these rollouts are cheap and run as one batch, so sensitivities of
  time-averaged quantities can be averaged over many trajectories.

The control problem, the reference solver and the EnVar algorithm come from
[lorenz-envar-adjoint](https://github.com/riccardomaranelli/lorenz-envar-adjoint)
(`lorenz_opt/`, unchanged). This repository adds the surrogate (`surrogate/`) and the tests.

## Problem

```
ẋ = σ(y − x)      + u_x(t; θ)
ẏ = x(ρ − z) − y  + u_y(t; θ)          (σ, ρ, β) = (10, 28, 8/3)
ż = xy − βz       + u_z(t; θ)
```

The open-loop forcing is `u_i = Σ_{m=1..5} A_{i,m} sin(m ω0 t + φ_{i,m})`, with
`ω0 = 0.5` (30 parameters θ). The cost over a horizon `T` is

```
J(θ) = J_f + J_p,   J_f = ½ mean_t(q'ᵀq'),   J_p = ½ (θ − θ_e)ᵀ B⁻¹ (θ − θ_e)
```

where `q'` are the fluctuations after discarding the first 20% of the window. EnVar
writes `θ = θ_e + E w`, with `E` the `N_e = 9` leading modes of the prior covariance
`B`, and estimates the gradient from `N_e` perturbed forward rollouts.

## Surrogate

The network learns the autonomous dynamics; the known forcing is added to it:

```
q̇ ≈ F_nn(q) + u(t; θ)
```

- `F_nn`: MLP, 3 hidden layers of 128 units, SiLU (33k parameters), on normalised states.
- Time stepping: RK4 with fixed step 0.01, written in PyTorch, so that a batch of
  initial states and controls is advanced at once and autodiff gives the adjoint.
- Training data: 300 trajectories of 20 time units from the reference solver
  (`scipy` DOP853, `rtol = 1e-10`), with controls drawn from the prior.
- Loss: error of 10-step rollouts, Adam with cosine learning-rate decay, about 5 min on CPU.

## Tests

### 1. Is the surrogate a faithful chaotic emulator?

![Chaotic dynamics](figures/surrogate_chaotic_dynamics.png)

Trajectories from the same initial state separate after about 5 time units (a), as two
reference runs from nearby states do. Nearby states separate at the same rate in both
models (b): the largest Lyapunov exponent is 0.908 for the surrogate and 0.906 for the
reference. Long-term statistics match (c): over 1,000 time units the rms of `x, y, z` agree
within 0.3%, and the means within 0.25.

### 2. Gradients through the surrogate

![Gradients vs horizon](figures/surrogate_gradients_vs_horizon.png)

Backpropagation through the surrogate reproduces the adjoint of the reference solver: the
two gradients are parallel (|cosine| = 1.00) at every horizon where both were computed,
up to `T = 60`. Beyond a few Lyapunov times both grow like `exp(λT)`, reaching about 1e38
at `T = 100`: a faithful surrogate inherits the gradient explosion. The EnVar estimate
stays bounded on both models.

### 3. Sensitivity of a statistical quantity, and cost

![Speedup and averaged sensitivity](figures/surrogate_speedup_and_sensitivity.png)

A bounded gradient is not necessarily a meaningful one. From a single chaotic
trajectory, the ensemble gradient of a finite-time average carries statistical noise: two
sets of initial states give different directions, even with the reference solver (b). The
quantity of interest is the sensitivity of the mean cost over initial states. Averaged
over 64 states, the surrogate and the reference give the same direction (cosine 0.97).

The averaging is where the surrogate pays off (a): all rollouts run as one batch. For 160
rollouts of `T = 40`, the batch takes 4 s against 56 s for the reference solver run
sequentially (14x), and 2,560 rollouts take 23 s.

### 4. Design on the surrogate, check with the reference solver

![Optimisation](figures/surrogate_optimisation.png)

The control is optimised on the surrogate at `T = 100`, with the cost averaged over 8
initial states (80 rollouts per gradient, one batch), and then re-evaluated with the reference
solver (b). Panel (c) shows the attractor without control and with the EnVar control,
computed with the reference solver and with the surrogate.

| Control designed on the surrogate | `J_f / J_f0`, reference solver (17 initial states) |
|---|---|
| None | 1.00 |
| Backpropagation, L-BFGS-B | 1.00: the first gradient has norm about 1e39 and the line search fails |
| EnVar, L-BFGS-B | 0.24 on every initial state (max 0.24) |

## Run

Python 3.9 or later, CPU only.

```bash
pip install -r requirements.txt
python runners/01_make_data.py             # training trajectories (about 1 min)
python runners/02_train_surrogate.py       # train the surrogate (about 5 min)
python runners/03_check_surrogate.py       # Lyapunov exponent and statistics
python runners/04_gradients_vs_horizon.py  # backprop vs adjoint vs EnVar
python runners/05_averaged_sensitivity.py  # averaged sensitivities (about 4 min)
python runners/06_optimise_on_surrogate.py # design on surrogate, check on reference (about 10 min)
python runners/07_speedup.py               # batch vs sequential timings
python runners/08_make_figures.py          # figures/surrogate_*.{pdf,png}
```

Outputs are written to `results/surrogate/` (not versioned). Every runner accepts `--help`.
Timings above were measured on a laptop CPU; they depend on the machine.

## Layout

```
lorenz_opt/   reference solver, controls, cost, adjoint, EnVar (from lorenz-envar-adjoint)
surrogate/    neural-ODE surrogate, batched RK4 rollouts, figure style
runners/      data, training, tests and figures
data/         initial state on the attractor, EnVar optimum of lorenz-envar-adjoint
figures/      figures shown in this README
```

## Limits

- Lorenz-63 is cheap to solve; the speedup comes from batching, and the reference uses a
  tight tolerance. The point is the method, which matters when each reference run is a
  large simulation.
- The surrogate learns only the autonomous dynamics, with the forcing added exactly.
- Larger ensembles, a smaller finite-difference step or restarts have not been explored.
