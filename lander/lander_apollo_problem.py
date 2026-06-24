"""
Apollo-class moon-lander OCP — problem definition.

Self-contained problem statement: physical parameters, dynamics, bounds,
boundary conditions, cost weights, and a hover-tilted initial guess.  Both
the SQP libs and the IPOPT direct-NLP sweep import from here so the problem
is defined exactly once.

Loosely the Apollo Lunar Module (~100× smaller than the Starship-class
`lander_problem.py`), chosen because OSQP can actually solve the inner QPs
at this scale.
"""

import numpy as np
import casadi as ca


# ---------------------------------------------------------------------------
# Physical parameters
# ---------------------------------------------------------------------------
g_moon  = 1.62                # Moon surface gravity [m/s²]
g_earth = 9.81                # used in Isp → v_exhaust conversion
Isp     = 300.0
alpha   = 1.0 / (Isp * g_earth)   # mass-flow per unit thrust  [kg/(N·s)]

m_dry   = 5.0e3
m_init  = 1.5e4
T_max   = 5.0e4


# ---------------------------------------------------------------------------
# Discretisation
# ---------------------------------------------------------------------------
N         = 100
T_horizon = 200.0
dt        = T_horizon / N
nx, nu    = 5, 2


# ---------------------------------------------------------------------------
# Boundary conditions
#   x0:                 30 km up, off-target, residual orbital velocity
#   x_goal_pos_vel:     directly over target, on surface, at rest (mass free)
# ---------------------------------------------------------------------------
x0             = np.array([-5.0e3, 7.5e3, 100.0, -50.0, m_init])
x_goal_pos_vel = np.zeros(4)


# ---------------------------------------------------------------------------
# Box bounds  (physical units)
# ---------------------------------------------------------------------------
x_lo = np.array([-5.0e4, 0.0,    -300.0, -300.0, m_dry ])
x_up = np.array([ 5.0e4, 5.0e4,   300.0,  300.0, m_init])
u_lo = np.array([0.0, 0.0])
u_up = np.array([T_max, np.pi])


# ---------------------------------------------------------------------------
# Cost weights
#   W_EFFORT — min-effort proxy for min-fuel:  W·dt·||T_mag/T_max||²
#   W_SLACK  — quadratic penalty on soft-terminal slack
# ---------------------------------------------------------------------------
W_EFFORT = 1.0
W_SLACK  = 1e6


# ---------------------------------------------------------------------------
# Continuous-time dynamics → explicit Euler step
#
# State: [x, y, vx, vy, m]      Input: [T_mag, θ]   (polar thrust)
# ---------------------------------------------------------------------------
def dynamics_step(X, U, h):
    vx = X[2]; vy = X[3]; m = X[4]
    Tmag = U[0]; th = U[1]
    return X + h * ca.vertcat(
        vx, vy,
        Tmag * ca.cos(th) / m,
        Tmag * ca.sin(th) / m - g_moon,
        -alpha * Tmag,
    )


# ---------------------------------------------------------------------------
# Cost — pure min-fuel (linear) plus W_EFFORT regulariser.  Returning casadi
# expressions lets both the IPOPT sweep and the SQP-side hand-coded QP use
# the same parameters; the SQP build still writes the QP Hessian/gradient
# explicitly because it's a single line.
# ---------------------------------------------------------------------------
def stage_cost(_X_k, U_k):
    """Per-stage min-effort proxy. Quadratic in T_mag (U[0])."""
    return W_EFFORT * dt * (U_k[0] / T_max) ** 2


def terminal_cost(X_N):
    """Min-fuel terminal cost  −m[N]/m_init  (normalised so the printed
    objective is in the same ballpark across scaling configs)."""
    return -X_N[4] / m_init


# ---------------------------------------------------------------------------
# Initial guess — linear-interp pos/vel, mass held at m_init, hover-magnitude
# thrust slightly tilted off vertical.  Straight-vertical (θ = π/2 exact)
# collapses the Jacobian and the first SQP QP returns PrimalInfeasible — the
# 0.1-rad tilt avoids that singularity.
# ---------------------------------------------------------------------------
def make_initial_guess():
    """Return (prev_X, prev_U). Shapes: prev_X (nx, N+1), prev_U (nu, N)."""
    prev_X = np.zeros((nx, N + 1))
    for k in range(N + 1):
        s = k / N
        prev_X[:4, k] = (1 - s) * x0[:4] + s * x_goal_pos_vel
        prev_X[4, k]  = m_init
    prev_U = np.zeros((nu, N))
    prev_U[0, :] = m_init * g_moon            # hover magnitude
    prev_U[1, :] = np.pi / 2.0 + 0.1          # tilt off vertical
    return prev_X, prev_U


# ---------------------------------------------------------------------------
# Per-stage variable scaling — bound-based.
# ---------------------------------------------------------------------------
def stage_scale_vec():
    """Length nx + nu = 7."""
    return np.concatenate([
        np.maximum(np.abs(x_lo), np.abs(x_up)),
        np.maximum(np.abs(u_lo), np.abs(u_up)),
    ])
