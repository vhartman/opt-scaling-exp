"""
Shared problem definition for the 1-D rocket-ascent experiments.

This is the original example from the blog post and from main.py — a
mass-decrementing rocket climbing under gravity. The OCP has 4 of the
properties that combine to give IPOPT its 10× scaling story:

  * variable magnitudes span ~10⁸ (force) down to ~1 (control gradient)
  * cost is *linear* (just `m[0] - m[N]`), so the optimum is anchored
    only by the constraints
  * `v̇ = u/m` mixes very-large and very-small variables in one row of
    the constraint Jacobian
  * initial guess sets only the mass row to a wrong value (1e5 vs the
    required 5e5) — IPOPT crawls through the central path before
    becoming feasible

State X = [y, v, m]   (altitude, vertical velocity, current mass)
Input U = u           (thrust)

Dynamics (continuous):
    ẏ = v
    v̇ = u/m − g
    ṁ = −α u
"""

import argparse
import numpy as np
import casadi as ca


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--N", type=int,   default=100,  help="number of OCP steps")
_parser.add_argument("--T", type=float, default=100.0, help="horizon length [s]")
_args, _ = _parser.parse_known_args()
N  = _args.N
T  = _args.T
dt = T / N


# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
m0      = 5.0e5         # initial mass [kg]
yT      = 1.0e5         # target altitude [m]
g_grav  = 9.81          # gravity [m/s²]
alpha   = 1.0 / (300 * g_grav)   # mass-flow per unit thrust [kg/(N·s)]
u_max   = 1.0e8         # max thrust [N]


# ---------------------------------------------------------------------------
# Dimensions, bounds
#
# main.py is *minimally* constrained: only m ≥ 0 and 0 ≤ u ≤ u_max are
# enforced; y and v have no box. We keep the same convention here so the
# scaling behaviour matches main.py exactly. The "logical" bounds below
# are provided for the SQP files (OSQP / Clarabel) that need finite box
# bounds to be well-posed.
# ---------------------------------------------------------------------------
nx = 3
nu = 1

# Used by the IPOPT file: only m ≥ 0 and 0 ≤ u ≤ u_max
M_LO_ONLY  = 0.0
U_LO_ONLY  = 0.0
U_UP_ONLY  = u_max

# Used by the SQP files: full box for OSQP / Clarabel
x_lo = np.array([   0.0, -2000.0,   0.0])
x_up = np.array([3.0e5,  2000.0, m0  ])
u_lo = np.array([   0.0])
u_up = np.array([u_max])


# ---------------------------------------------------------------------------
# Dynamics (CasADi)
# ---------------------------------------------------------------------------
def _f_cont(X, u):
    y, v, m = X[0], X[1], X[2]
    return ca.vertcat(
        v,
        u / m - g_grav,
        -alpha * u,
    )


def dynamics_step(X_k, U_k, dt_):
    """Explicit Euler — matches the discretisation in main.py."""
    u = U_k if hasattr(U_k, 'shape') and U_k.shape == () else U_k[0]
    return X_k + dt_ * _f_cont(X_k, u)


# ---------------------------------------------------------------------------
# Boundary conditions
# ---------------------------------------------------------------------------
x0 = np.array([0.0, 0.0, m0])   # at the launch pad, at rest, full tank
