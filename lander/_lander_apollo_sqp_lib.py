"""
SQP scaffolding for the Apollo-class lander OCP.

Thin: only the SQP-specific machinery (stage layout including a trailing
slack vector, build_qp linearisation, unpack). The problem itself —
dynamics, bounds, cost weights, boundary conditions, initial-guess
heuristic — lives in `lander_apollo_problem.py`.

Decision layout per stage k = 0..N-1:  z_k = [X_{k+1}∈R^5; U_k∈R^2]   (7 per stage)
Plus a trailing length-4 slack vector for the soft terminal pos/vel equality.
"""

import os
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _sqp_common import linearise_factory  # noqa: E402

from lander_apollo_problem import (    # noqa: E402
    N, T_horizon, dt, nx, nu,
    m_init, m_dry, T_max, W_EFFORT, W_SLACK,
    x0, x_goal_pos_vel,
    x_lo, x_up, u_lo, u_up,
    dynamics_step,
    make_initial_guess,            # re-export for sweep scripts
    stage_scale_vec,
)


# ---------------------------------------------------------------------------
# Stage layout — z = [stage_0, stage_1, ..., stage_{N-1}, slack(4)]
# ---------------------------------------------------------------------------
n_stage = nx + nu          # 7
N_DYN   = N * n_stage      # 700
N_SLACK = 4
N_DEC   = N_DYN + N_SLACK  # 704
OFF_X   = 0
OFF_U   = nx
OFF_S   = N_DYN


# ---------------------------------------------------------------------------
# Dynamics linearisation
# ---------------------------------------------------------------------------
linearise = linearise_factory(dynamics_step, dt, nx, nu)


# ---------------------------------------------------------------------------
# Build the SQP QP (OSQP-style P, q, A, l, u) by linearising around (prev_x, prev_u)
# ---------------------------------------------------------------------------
def build_qp(prev_x, prev_u, S_diag, row_scale_state=None, cost_scale=1.0):
    """Cost: W_EFFORT·dt·sum(T_mag/T_max)² + W_SLACK·||slack||² + (-1/m_init)·m_N.

    row_scale_state:
      None → no row scaling.
      length-nx vector → divide each dynamics row (i out of nx, tiled across the
        N stages) and the soft-terminal equality rows (first N_SLACK entries) by
        row_scale_state[i]. Row scaling of A, applied before the column
        (variable) scaling so the two compose as (1/D_row)·A·D_col.

    cost_scale:
      Positive scalar multiplying the cost (both P_phys and q_phys). Doesn't
      move the minimiser; rescales the gradient the solver's tolerance sees.
    """
    Sinv = 1.0 / S_diag

    # --- Cost ---------------------------------------------------------------
    P_phys = np.zeros((N_DEC, N_DEC))
    q_phys = np.zeros(N_DEC)
    for k in range(N):
        P_phys[k * n_stage + OFF_U,     k * n_stage + OFF_U]     += 2.0 * W_EFFORT * dt / (T_max ** 2)
        P_phys[k * n_stage + OFF_U + 1, k * n_stage + OFF_U + 1] += 2e-6  # tiny θ reg
    q_phys[(N - 1) * n_stage + OFF_X + 4] += -1.0 / m_init       # min-fuel
    for j in range(N_SLACK):
        P_phys[OFF_S + j, OFF_S + j] += 2.0 * W_SLACK             # slack penalty

    # --- Dynamics equalities ------------------------------------------------
    A_dyn = np.zeros((N * nx, N_DEC))
    b_dyn = np.zeros(N * nx)
    for k in range(N):
        Ak, Bk, Kk = linearise(prev_x[:, k], prev_u[:, k])
        rs = k * nx
        for ii in range(nx):
            A_dyn[rs + ii, k * n_stage + OFF_X + ii] = 1.0
        A_dyn[rs:rs + nx, k * n_stage + OFF_U : k * n_stage + OFF_U + nu] = -Bk
        if k == 0:
            b_dyn[rs:rs + nx] = Ak @ x0 + Kk
        else:
            A_dyn[rs:rs + nx, (k - 1) * n_stage + OFF_X : (k - 1) * n_stage + OFF_X + nx] = -Ak
            b_dyn[rs:rs + nx] = Kk

    # --- Soft terminal: X[:4, N] - slack = 0 --------------------------------
    A_term = np.zeros((N_SLACK, N_DEC))
    last_off = (N - 1) * n_stage + OFF_X
    for j in range(N_SLACK):
        A_term[j, last_off + j] = 1.0
        A_term[j, OFF_S + j]    = -1.0

    # --- Row scaling on the equality rows (dynamics + soft terminal) --------
    if row_scale_state is not None:
        rs_state = np.asarray(row_scale_state, dtype=float)
        if rs_state.shape != (nx,):
            raise ValueError(f"row_scale_state must have shape ({nx},), got {rs_state.shape}")
        rs_dyn = np.tile(rs_state, N)                 # length N·nx
        A_dyn = A_dyn / rs_dyn[:, None]
        b_dyn = b_dyn / rs_dyn
        rs_term = rs_state[:N_SLACK]
        A_term = A_term / rs_term[:, None]            # RHS is 0, unchanged

    # --- Cost scaling -------------------------------------------------------
    if cost_scale != 1.0:
        P_phys = P_phys * cost_scale
        q_phys = q_phys * cost_scale

    # --- Box bounds ---------------------------------------------------------
    z_lo = np.full(N_DEC, -np.inf)
    z_up = np.full(N_DEC,  np.inf)
    for k in range(N):
        z_lo[k * n_stage + OFF_X : k * n_stage + OFF_X + nx] = x_lo
        z_up[k * n_stage + OFF_X : k * n_stage + OFF_X + nx] = x_up
        z_lo[k * n_stage + OFF_U : k * n_stage + OFF_U + nu] = u_lo
        z_up[k * n_stage + OFF_U : k * n_stage + OFF_U + nu] = u_up

    # --- Apply variable scaling z_phys = diag(S_diag) z_scaled --------------
    P_s = (P_phys * S_diag[None, :]) * S_diag[:, None]
    q_s = S_diag * q_phys
    A_eq = np.vstack([A_dyn * S_diag[None, :], A_term * S_diag[None, :]])
    A_full = sp.vstack([sp.csc_matrix(A_eq), sp.eye(N_DEC).tocsc()], format="csc")
    l_full = np.concatenate([b_dyn, np.zeros(N_SLACK), z_lo * Sinv])
    u_full = np.concatenate([b_dyn, np.zeros(N_SLACK), z_up * Sinv])

    return dict(P=sp.csc_matrix(0.5 * (P_s + P_s.T)), q=q_s,
                A=A_full, l=l_full, u=u_full)


def unpack(z_scaled, S_diag):
    """Reverse build_qp's stage layout: return (X, U) trajectories."""
    z_phys = S_diag * z_scaled
    X = np.zeros((nx, N + 1)); X[:, 0] = x0
    U = np.zeros((nu, N))
    for k in range(N):
        X[:, k + 1] = z_phys[k * n_stage + OFF_X : k * n_stage + OFF_X + nx]
        U[:, k]     = z_phys[k * n_stage + OFF_U : k * n_stage + OFF_U + nu]
    return X, U


# ---------------------------------------------------------------------------
# Scaling diagonals — manual_S_diag tiles the per-stage scaling vector from
# the problem file across N stages; slack components stay at 1.
# ---------------------------------------------------------------------------
def manual_S_diag():
    return np.concatenate([np.tile(stage_scale_vec(), N), np.ones(N_SLACK)])


def unscaled_S_diag():
    return np.ones(N_DEC)


# ---------------------------------------------------------------------------
# Row / cost scaling conventions for the row × cost study (Betts-style).
#   row_scale_vec : per-state bound magnitude, used to divide the dynamics rows.
#   COST_SCALE_ON : 1 / max(|state bounds|), matching the ocp/mpc convention.
# ---------------------------------------------------------------------------
def row_scale_vec():
    return np.maximum(np.abs(x_lo), np.abs(x_up))


COST_SCALE_ON = 1.0 / float(np.maximum(np.abs(x_lo), np.abs(x_up)).max())
