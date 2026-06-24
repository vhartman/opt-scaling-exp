"""
Manipulator energy-minimisation OCP — problem definition.

This file owns the *problem*: the augmented dynamics (q, qd, E), bounds, cost
weights, initial state / goal, and the inverse-dynamics initial guess.  Both
the SQP libs and the IPOPT direct-NLP sweeps import from here so the problem
is defined exactly once.

Simplified-energy variant (unconstrained E, torque-l2 power model) — see
manipulator_energy_ablation_ipopt.py for the variants we explored.

The base manipulator model (M(q), g(q), b_visc, dynamics, mechanical bounds)
lives in `manipulator_problem.py` and is reused here without modification.
"""

import numpy as np
import casadi as ca

from manipulator_problem import (
    N, T, dt, n_q, nu,
    M_diag, g_torque, b_visc,
    x0 as x0_mech, x_goal as x_goal_mech,
    x_lo as x_lo_mech, x_up as x_up_mech,
    u_lo, u_up, tau_max, qd_max, q_lim,
)


# ---------------------------------------------------------------------------
# Problem parameters
# ---------------------------------------------------------------------------
E0              = 1.0e6      # initial energy (and rough scale of E across the trajectory)
E_INIT_GUESS    = E0
TORQUE_L2_POWER = 2.5e5      # power model:  power(τ) = TORQUE_L2_POWER · ||τ/τ_max||²
TORQUE_REG      = 1e-4       # stage cost weight on τ²


# ---------------------------------------------------------------------------
# Augmented state layout:  X = [q (n_q), qd (n_q), E (1)]
# ---------------------------------------------------------------------------
nx    = 2 * n_q + 1
OFF_E = 2 * n_q


# ---------------------------------------------------------------------------
# Initial state, goal, bounds (full state, including E)
#   - E is unconstrained (-inf, +inf) — the "simplified" variant of the problem
#   - Mechanical components inherit limits from manipulator_problem
# ---------------------------------------------------------------------------
x0    = np.concatenate([x0_mech, [E0]])
x_lo  = np.concatenate([x_lo_mech, [-np.inf]])
x_up  = np.concatenate([x_up_mech, [ np.inf]])


# ---------------------------------------------------------------------------
# Dynamics:  Euler step on (q, qd) plus torque-l2 power on E
# ---------------------------------------------------------------------------
def dynamics_step(X, U, dt_):
    """Discrete-time dynamics for the augmented (q, qd, E) state."""
    q  = X[:n_q]
    qd = X[n_q:2 * n_q]
    E  = X[OFF_E]
    qdd   = (U - g_torque(q) - ca.DM(b_visc) * qd) / M_diag(q)
    power = TORQUE_L2_POWER * ca.sumsqr(U / tau_max)
    return ca.vertcat(q + dt_ * qd, qd + dt_ * qdd, E - dt_ * power)


# ---------------------------------------------------------------------------
# Cost (casadi expressions — usable by both IPOPT direct and SQP linearisation)
#
# The "linear" mode is the rocket-style cost.  The "l2" mode is a regularised
# version that gives QP-based solvers a non-trivial Hessian on E[N].  See
# `manipulator_energy_tolerance_sweep_osqp.py` for the comparison.
# ---------------------------------------------------------------------------
def stage_cost(_X_k, U_k):
    """Stage cost (one stage k=0..N-1). Quadratic in τ."""
    return TORQUE_REG * ca.sumsqr(U_k / tau_max)


def terminal_cost(X_N, cost_mode="linear", E_scale=1.0):
    """Terminal cost — the part of the objective that touches E[N]."""
    if cost_mode == "linear":
        return -X_N[OFF_E] / E_scale
    if cost_mode == "l2":
        return ((E0 - X_N[OFF_E]) / E0) ** 2
    raise ValueError(f"cost_mode must be 'linear' or 'l2', got {cost_mode!r}")


# ---------------------------------------------------------------------------
# Inverse-dynamics initial guess
#
# Linear-interp q from start to goal, qd matched to the q-trajectory by
# finite-difference (zero at endpoints to match the boundary conditions),
# τ from the rigid-body equation  τ = M(q) qdd + g(q) + b·qd.  This keeps
# the residual of the discrete dynamics at the guess small, which matters
# for SQP — naive (qd=0 everywhere) guesses make the first inner QP poorly
# conditioned and the SQP loop drifts on iter 2+.
# ---------------------------------------------------------------------------
def make_initial_guess():
    """Return (prev_X, prev_U) suitable as a SQP warm start and as an IPOPT
    `set_initial`. Shapes: prev_X (nx, N+1), prev_U (nu, N)."""
    q_start = x0_mech[:n_q]
    q_goal  = x_goal_mech[:n_q]

    prev_X = np.zeros((nx, N + 1))
    prev_X[:, 0] = x0
    for k in range(1, N + 1):
        alpha = k / N
        prev_X[:n_q, k] = q_start + alpha * (q_goal - q_start)
    prev_X[n_q:2 * n_q, 0] = 0.0
    prev_X[n_q:2 * n_q, N] = 0.0
    for k in range(1, N):
        prev_X[n_q:2 * n_q, k] = (prev_X[:n_q, k + 1] - prev_X[:n_q, k]) / dt

    prev_U = np.zeros((nu, N))
    for k in range(N):
        q_k     = prev_X[:n_q, k]
        qd_k    = prev_X[n_q:2 * n_q, k]
        qd_next = prev_X[n_q:2 * n_q, k + 1]
        qdd_k   = (qd_next - qd_k) / dt
        M_k     = np.array(M_diag(q_k)).flatten()
        g_k     = np.array(g_torque(q_k)).flatten()
        prev_U[:, k] = M_k * qdd_k + g_k + b_visc * qd_k

    prev_X[OFF_E, 0] = E0
    inv_tau_sq = 1.0 / (tau_max ** 2)
    for k in range(N):
        power_k = TORQUE_L2_POWER * float(np.sum(inv_tau_sq * prev_U[:, k] ** 2))
        prev_X[OFF_E, k + 1] = prev_X[OFF_E, k] - dt * power_k

    return prev_X, prev_U


# ---------------------------------------------------------------------------
# Per-stage variable scaling — used by both manual_S_diag and the IPOPT
# sweep's diag(S_x), diag(S_u) construction.  This is *column* scaling of A
# in the QP, i.e. it changes the units of each decision variable.
# ---------------------------------------------------------------------------
def stage_scale_vec():
    """Length nx + nu = 19. (q, qd, E, τ)."""
    return np.concatenate([q_lim, qd_max, [E0], tau_max])


# ---------------------------------------------------------------------------
# Row scaling for the state equations (dynamics + terminal equality).
#
# `(X[k+1] − f(X[k], U[k])) / row_scale == 0` is equivalent to multiplying
# the i-th equality row by 1/row_scale[i], i.e. *row* scaling of A.  The
# natural choice is the bound magnitude of each state component (E uses E0
# since the simplified variant doesn't bound it).  This is what the IPOPT
# sweep does today via `opti.subject_to((X[:, k+1] − x_next) / x_scale == 0)`;
# adding it to the SQP build closes the gap between the two formulations.
# ---------------------------------------------------------------------------
def row_scale_vec():
    """Length nx = 13.  Used for dynamics rows (full nx) and the terminal
    mechanical equality (first 2*n_q entries)."""
    return np.concatenate([
        np.maximum(np.abs(x_lo_mech), np.abs(x_up_mech)),
        [E0],
    ])


# ---------------------------------------------------------------------------
# E0 hot-swap — the energy probe (manipulator/_probe_energy_osqp.py) sweeps
# E0 across orders of magnitude.  Mutating only the cheap-to-recompute
# pieces here is safe because the dynamics don't depend on E0 (only the
# initial value of E and the scaling diagonal do).
# ---------------------------------------------------------------------------
def set_E0(E0_val):
    """Reset E0 and the E-dependent quantities (x0[OFF_E] and stage_scale)."""
    global E0, E_INIT_GUESS, x0
    E0 = float(E0_val)
    E_INIT_GUESS = E0
    x0 = np.concatenate([x0_mech, [E0]])
