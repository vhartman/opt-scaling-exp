"""
Shared problem definition for the single-step OCP experiments.

Edit this file to change the problem, and both solver files
(ocp_experiment.py, ocp_experiment_ipopt.py) will pick it up via
`from ocp_problem import *`.

Stage cost (single step):  0.5 (x_next - x_ref)' Q (x_next - x_ref) + 0.5 u' R u
Dynamics constraint:        x_next = A_dyn @ x0 + B_dyn @ u
Box bounds:                 x_lo <= x_next <= x_up,   u_lo <= u <= u_up
"""

import numpy as np


# ---------------------------------------------------------------------------
# Problem config — edit these
# ---------------------------------------------------------------------------
SYSTEM = "double"      # "single" or "double"
N      = 6             # number of independent integrators (N=2 -> 2D masspoint)
dt     = 0.1


# ---------------------------------------------------------------------------
# Dynamics
# ---------------------------------------------------------------------------
def make_system(name, N, dt):
    """N independent copies of the chosen integrator.
    Convention: state is stacked by type, [positions; velocities] for double.
    """
    if name == "single":
        # state = N positions, input = N velocities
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
    Q_diag = np.concatenate([np.full(N, 1.0),  np.full(N, 1.0)])
    x_ref  = np.concatenate([np.full(N, 1.0),  np.full(N, 1.0)])
    x_lo   = np.concatenate([np.full(N, -1.0), np.full(N, -10.0)])
    x_up   = np.concatenate([np.full(N,  1.0), np.full(N,  10.0)])
    R_diag = np.full(N, 1e-4)
    u_lo   = np.full(N, -100.0)
    u_up   = np.full(N,  100.0)

Q  = np.diag(Q_diag)
R  = np.diag(R_diag)
x0 = np.zeros(nx)
