"""
Shared problem definition for the multi-step OCP / MPC experiments.

Edit this file to change the problem, and all three solver files
(mpc_experiment.py, mpc_experiment_ipopt.py, mpc_experiment_clarabel.py)
will pick it up via `from mpc_problem import *`.

Contains:
    - System choice (single / double integrator) + dynamics
    - Cost weights (Q, R), reference, box bounds
    - Initial state x0, problem dimensions (nx, nu, ns, nz)

What's intentionally NOT here:
    - Solver tolerances and max_iter (different meaning per solver)
    - Solver-specific option dicts
    - Variable scaling (each solver constructs S the same way from bounds,
      but applies it in its own form)
"""

import numpy as np


# ---------------------------------------------------------------------------
# Problem config — edit these
# ---------------------------------------------------------------------------
SYSTEM = "double"      # "single" or "double"
N      = 6             # number of independent integrators (axes of a mass-point)
H      = 100           # horizon length
dt     = 0.01


# ---------------------------------------------------------------------------
# Dynamics
# ---------------------------------------------------------------------------
def make_system(name, N, dt):
    """Return (A_dyn, B_dyn) for N independent copies of the chosen integrator.
    Convention: state stacked by type, [positions; velocities] for double.
    """
    if name == "single":
        # x[k+1] = x[k] + dt * u[k]    (state = N positions, input = N velocities)
        return np.eye(N), dt * np.eye(N)
    if name == "double":
        # state = [N positions; N velocities], input = N accelerations
        A = np.block([[np.eye(N),        dt * np.eye(N)],
                      [np.zeros((N, N)), np.eye(N)     ]])
        B = np.vstack([0.5 * dt**2 * np.eye(N), dt * np.eye(N)])
        return A, B
    raise ValueError(f"Unknown SYSTEM: {name!r}. Use 'single' or 'double'.")


A_dyn, B_dyn = make_system(SYSTEM, N, dt)
nx, nu = A_dyn.shape[0], B_dyn.shape[1]
ns     = nx + nu       # decision dim per stage
nz     = H * ns        # total decision dim


# ---------------------------------------------------------------------------
# Cost (Q on state, R on input), reference, box bounds
# Input meaning depends on SYSTEM:
#   single integrator -> u is velocity
#   double integrator -> u is acceleration
# ---------------------------------------------------------------------------
if SYSTEM == "single":
    Q_diag = np.full(N, 1.0)
    x_ref  = np.full(N, 1.0)
    x_lo   = np.full(N, -0.01)
    x_up   = np.full(N,  0.01)
    R_diag = np.full(N, 1e-4)
    u_lo   = np.full(N, -100.0)
    u_up   = np.full(N,  100.0)
else:  # double
    Q_diag = np.concatenate([np.full(N, 1.0),  np.full(N, 0.0)])
    x_ref  = np.concatenate([np.full(N, 1.0),  np.full(N, 0.0)])
    x_lo   = np.concatenate([np.full(N, -1.0), np.full(N, -100.0)])
    x_up   = np.concatenate([np.full(N,  1.0), np.full(N,  100.0)])
    # NB: a strictly positive R keeps OSQP's Hessian PD. IPOPT and Clarabel
    # tolerate R=0 thanks to internal regularisation; OSQP does not.
    R_diag = np.full(N, 1e-6)
    u_lo   = np.full(N, -100.0)
    u_up   = np.full(N,  100.0)

Q  = np.diag(Q_diag)
R  = np.diag(R_diag)
x0 = np.zeros(nx)
