"""
SQP scaffolding for the 1-D rocket-ascent OCP (min-fuel).

Thin wrapper that lifts the QP build out of rocket_experiment_osqp.py /
rocket_experiment_clarabel.py (they share an identical build_qp) and adds the
row_scale_state + cost_scale hooks the row × cost study needs, so the sweep
scripts can drive it through the shared `_sqp_common.sqp_loop`.

Decision layout per stage k = 0..N-1:  z_k = [X_{k+1} ∈ R³; U_k ∈ R¹]  (4/stage)
Plus a trailing scalar slack for the soft terminal y[N] = yT.

The rocket is the most extreme problem in the study: state magnitudes span
y≈3e5, v≈2e3, m≈5e5, and the cost is *linear* in the resource (q[m_N] = −1/m0 ≈
−2e-6), so it stresses both row scaling (huge state spread) and cost scaling
(near-zero objective gradient).
"""

import os
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _sqp_common import linearise_factory  # noqa: E402

from rocket_problem import (              # noqa: E402
    N, dt, nx, nu,
    dynamics_step,
    x0, m0, yT,
    x_lo, x_up, u_lo, u_up,
)


INPUT_REG = 1e-8     # tiny quadratic on U so OSQP has a PD Hessian
W_SLACK   = 1e6      # soft-terminal penalty on |y[N] − yT|²

# Stage layout: [X_{k+1} (nx); U_k (nu)] per stage, then a trailing scalar slack.
n_stage = nx + nu          # 4
N_DYN   = N * n_stage
N_SLACK = 1
N_DEC   = N_DYN + N_SLACK
OFF_X   = 0
OFF_U   = nx
OFF_S   = N_DYN

M_INIT_GUESS = 1.0e5       # the famous "wrong-by-5×" mass guess (true m0 = 5e5)


linearise = linearise_factory(dynamics_step, dt, nx, nu)


def build_qp(prev_x, prev_u, S_diag, row_scale_state=None, cost_scale=1.0):
    """Linearise the rocket OCP around (prev_x, prev_u) → OSQP-style dict.

    row_scale_state:
      None → no row scaling.
      length-nx vector → divide each dynamics row (i out of nx, tiled across the
        N stages) and the soft-terminal row (scaled by row_scale_state[0], since
        the terminal constraint is on y = X[0]) by the matching magnitude. Row
        scaling of A, applied before the column (variable) scaling.

    cost_scale:
      Positive scalar multiplying the cost (P_phys, q_phys). Doesn't move the
      minimiser; rescales the gradient the solver's tolerance sees. The rocket's
      min-fuel gradient is −1/m0 ≈ 2e-6, so this is the lever that lifts it to
      order 1.
    """
    Sinv = 1.0 / S_diag

    # --- Cost: linear min-fuel on m[N] + tiny input reg + slack penalty -----
    P_phys = np.zeros((N_DEC, N_DEC))
    q_phys = np.zeros(N_DEC)
    i_mN = (N - 1) * n_stage + OFF_X + 2
    q_phys[i_mN] += -1.0 / m0
    for k in range(N):
        for j in range(nu):
            i = k * n_stage + OFF_U + j
            P_phys[i, i] += 2.0 * INPUT_REG
    P_phys[OFF_S, OFF_S] += 2.0 * W_SLACK

    # --- Dynamics equalities (N blocks of nx rows) --------------------------
    A_dyn = np.zeros((N * nx, N_DEC))
    b_dyn = np.zeros(N * nx)
    for k in range(N):
        Ak, Bk, Kk = linearise(prev_x[:, k], prev_u[:, k])
        rs = k * nx
        for ii in range(nx):
            A_dyn[rs + ii, k * n_stage + OFF_X + ii] = 1.0
        A_dyn[rs:rs + nx, k * n_stage + OFF_U:k * n_stage + OFF_U + nu] = -Bk
        if k == 0:
            b_dyn[rs:rs + nx] = Ak @ x0 + Kk
        else:
            A_dyn[rs:rs + nx, (k - 1) * n_stage + OFF_X:(k - 1) * n_stage + OFF_X + nx] = -Ak
            b_dyn[rs:rs + nx] = Kk

    # --- Soft terminal: y[N] − s = yT ---------------------------------------
    A_term = np.zeros((1, N_DEC))
    A_term[0, (N - 1) * n_stage + OFF_X + 0] = 1.0
    A_term[0, OFF_S]                          = -1.0
    b_term = np.array([yT])

    # --- Row scaling (dynamics + soft terminal), before column scaling ------
    if row_scale_state is not None:
        rs_state = np.asarray(row_scale_state, dtype=float)
        if rs_state.shape != (nx,):
            raise ValueError(f"row_scale_state must have shape ({nx},), got {rs_state.shape}")
        rs_dyn = np.tile(rs_state, N)             # length N·nx
        A_dyn = A_dyn / rs_dyn[:, None]
        b_dyn = b_dyn / rs_dyn
        A_term = A_term / rs_state[0]             # terminal is on y = X[0]
        b_term = b_term / rs_state[0]

    # --- Cost scaling -------------------------------------------------------
    if cost_scale != 1.0:
        P_phys = P_phys * cost_scale
        q_phys = q_phys * cost_scale

    # --- Box bounds ---------------------------------------------------------
    z_lo = np.full(N_DEC, -np.inf)
    z_up = np.full(N_DEC, np.inf)
    for k in range(N):
        z_lo[k * n_stage + OFF_X:k * n_stage + OFF_X + nx] = x_lo
        z_up[k * n_stage + OFF_X:k * n_stage + OFF_X + nx] = x_up
        z_lo[k * n_stage + OFF_U:k * n_stage + OFF_U + nu] = u_lo
        z_up[k * n_stage + OFF_U:k * n_stage + OFF_U + nu] = u_up

    # --- Column (variable) scaling ------------------------------------------
    P_s = (P_phys * S_diag[None, :]) * S_diag[:, None]
    q_s = S_diag * q_phys
    A_eq = np.vstack([A_dyn * S_diag[None, :], A_term * S_diag[None, :]])
    A_full = sp.vstack([sp.csc_matrix(A_eq), sp.eye(N_DEC).tocsc()], format="csc")
    l_full = np.concatenate([b_dyn, b_term, z_lo * Sinv])
    u_full = np.concatenate([b_dyn, b_term, z_up * Sinv])

    return dict(P=sp.csc_matrix(0.5 * (P_s + P_s.T)), q=q_s,
                A=A_full, l=l_full, u=u_full)


def unpack(z_scaled, S_diag):
    """Reverse build_qp's stage layout: return (X, U) trajectories."""
    z_phys = S_diag * z_scaled
    X = np.zeros((nx, N + 1)); X[:, 0] = x0
    U = np.zeros((nu, N))
    for k in range(N):
        X[:, k + 1] = z_phys[k * n_stage + OFF_X:k * n_stage + OFF_X + nx]
        U[:, k]     = z_phys[k * n_stage + OFF_U:k * n_stage + OFF_U + nu]
    return X, U


def make_initial_guess():
    """Bad-on-purpose guess matching main.py: mass row at 1e5, rest zero."""
    prev_x = np.zeros((nx, N + 1))
    prev_x[:, 0] = x0
    prev_x[2, :] = M_INIT_GUESS
    prev_u = np.zeros((nu, N))
    return prev_x, prev_u


# ---------------------------------------------------------------------------
# Scaling diagonals — manual_S_diag tiles the per-stage bound magnitudes across
# the N stages; the trailing slack stays at 1.
# ---------------------------------------------------------------------------
def manual_S_diag():
    stage_scale = np.concatenate([
        np.maximum(np.abs(x_lo), np.abs(x_up)),
        np.maximum(np.abs(u_lo), np.abs(u_up)),
    ])
    return np.concatenate([np.tile(stage_scale, N), [1.0]])


def unscaled_S_diag():
    return np.ones(N_DEC)


# ---------------------------------------------------------------------------
# Row / cost scaling conventions for the row × cost study (Betts-style).
# ---------------------------------------------------------------------------
def row_scale_vec():
    return np.maximum(np.abs(x_lo), np.abs(x_up))


COST_SCALE_ON = 1.0 / float(np.maximum(np.abs(x_lo), np.abs(x_up)).max())
