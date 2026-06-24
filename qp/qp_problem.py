"""
Shared problem definition for the 2D QP experiments.

Edit this file to change the problem, and both solver files
(qp_experiment.py, qp_experiment_ipopt.py) will pick it up via
`from qp_problem import *`.

Setpoint-tracking form:  min 0.5 (x - x_ref)' R (x - x_ref) s.t. x_lo <= x <= x_up
Expanded:                min 0.5 x' R x + q' x,  q = -R @ x_ref  (plus constant)
"""

import numpy as np


# ---------------------------------------------------------------------------
# Problem (physical space)
# ---------------------------------------------------------------------------
R_diag = np.array([100.0, 1.0])
x_ref  = np.array([10.0, 1.0])
x_lo   = np.array([-1.0, -0.01])
x_up   = np.array([ 1.0,  0.01])

# x_lo   = np.array([-10000.0, -0.01])
# x_up   = np.array([ 10000.0,  0.01])

R = np.diag(R_diag)
q = -R @ x_ref


# ---------------------------------------------------------------------------
# Scaling: bound-based, so each scaled variable lives in [-1, 1]
# ---------------------------------------------------------------------------
S = np.diag(np.abs(x_lo))
