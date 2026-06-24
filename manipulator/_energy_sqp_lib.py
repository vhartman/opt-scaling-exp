"""
SQP scaffolding for the manipulator energy-minimisation OCP.

This file is intentionally thin: it only contains the SQP-specific machinery
(stage layout, build_qp linearisation, unpack). The OCP itself — dynamics,
cost, bounds, initial state, initial-guess heuristic — lives in
`manipulator_energy_problem.py` and is imported here without modification.

Per-stage decision layout:  z_k = [X[k+1] (nx=13); U[k] (nu=6)]   → 19 per stage
Total decision variables:   N · n_stage = 40 · 19 = 760.
"""

import os
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _sqp_common import linearise_factory  # noqa: E402

import manipulator_energy_problem as prob   # noqa: E402  (mutable for set_E0)
from manipulator_energy_problem import (    # noqa: E402
    N, dt, n_q, nu, nx, OFF_E,
    dynamics_step,
    x_lo, x_up, u_lo, u_up,
    x_goal_mech,
    tau_max,
    TORQUE_REG,
    make_initial_guess,         # re-export for sweep scripts
    stage_scale_vec,
    row_scale_vec,              # re-export
    set_E0,                     # re-export
)

# Re-export E0 lookup so sweep scripts can `from _energy_sqp_lib import E0`
# and still see updates from `prob.set_E0(...)`. They want to do something like
# `print(f"E0={E0:.0e}")` — and with the import-and-rebind below the printout
# reflects whatever set_E0 most recently set.
def __getattr__(name):
    if name in ("E0", "x0"):
        return getattr(prob, name)
    raise AttributeError(name)


# ---------------------------------------------------------------------------
# Stage layout (SQP-specific)
# ---------------------------------------------------------------------------
n_stage = nx + nu     # 19
N_DEC   = N * n_stage
OFF_X   = 0
OFF_U   = nx


# ---------------------------------------------------------------------------
# Dynamics linearisation via the shared casadi auto-diff helper
# ---------------------------------------------------------------------------
linearise_dynamics = linearise_factory(dynamics_step, dt, nx, nu)


# ---------------------------------------------------------------------------
# Build the SQP QP (OSQP-style P, q, A, l, u) by linearising around (prev_X, prev_U)
# ---------------------------------------------------------------------------
def build_qp(prev_X, prev_U, S_diag, cost_mode="linear",
             row_scale_state=None, cost_scale=1.0, l2_weight=0.0):
    """Linearise the energy OCP around (prev_X, prev_U) and return an OSQP-style dict.

    cost_mode:
      "linear" — terminal cost is -E[N] (rocket-style: linear in the resource)
      "l2"     — terminal cost is (E0 - E[N])² / E0²  (energy-used squared)

    row_scale_state:
      None → no row scaling (current default behaviour).
      length-nx vector → divide each dynamics row (i out of nx, repeated N
        times for the N stages) and the first 2·n_q entries of the terminal
        mechanical equality by row_scale_state[i].  This is *row* scaling of
        A in the QP and matches what the IPOPT sweep does via
        `(X[:, k+1] − x_next) / x_scale == 0`.

    cost_scale:
      Positive scalar.  Multiplies the cost (both P_phys and q_phys) by this
      constant.  Doesn't change the minimiser but shifts where the solver's
      tolerance lives relative to the cost gradient.  Default 1.0 = current
      behaviour.  Hook for future cost-scaling experiments.
    """
    E0_cur    = prob.E0      # read-through so set_E0() takes effect
    x0_cur    = prob.x0
    Sinv_diag = 1.0 / S_diag

    # --- Cost ----------------------------------------------------------------
    # 0.5 z' P z + q' z.  Stage cost is TORQUE_REG · ||τ/τ_max||²  (quadratic);
    # terminal cost touches E[N] only.
    P_phys = np.zeros((N_DEC, N_DEC))
    q_phys = np.zeros(N_DEC)
    inv_tau_sq = 1.0 / (tau_max ** 2)

    for k in range(N):
        for ii in range(nu):
            gi = k * n_stage + OFF_U + ii
            P_phys[gi, gi] += 2.0 * TORQUE_REG * inv_tau_sq[ii]

    gi_E = (N - 1) * n_stage + OFF_X + OFF_E
    if cost_mode == "linear":
        q_phys[gi_E] += -1.0
    elif cost_mode == "l2":
        P_phys[gi_E, gi_E] += 2.0 / (E0_cur ** 2)
        q_phys[gi_E]        += -2.0 / E0_cur
    else:
        raise ValueError(f"cost_mode must be 'linear' or 'l2', got {cost_mode!r}")
    # Continuous linear→quadratic knob: add l2_weight·(quadratic terminal-energy term)
    # on top of whatever cost_mode set. l2_weight=0 → unchanged; large → quadratic-dominated.
    if l2_weight:
        P_phys[gi_E, gi_E] += l2_weight * 2.0 / (E0_cur ** 2)
        q_phys[gi_E]        += l2_weight * (-2.0 / E0_cur)

    # --- Dynamics equalities (N blocks of nx rows) ---------------------------
    n_dyn = N * nx
    A_dyn = np.zeros((n_dyn, N_DEC))
    b_dyn = np.zeros(n_dyn)
    for k in range(N):
        Ak, Bk, Kk = linearise_dynamics(prev_X[:, k], prev_U[:, k])
        rs = k * nx
        for ii in range(nx):
            A_dyn[rs + ii, k * n_stage + OFF_X + ii] = 1.0
        A_dyn[rs:rs + nx,
              k * n_stage + OFF_U : k * n_stage + OFF_U + nu] = -Bk
        if k == 0:
            b_dyn[rs:rs + nx] = Kk + Ak @ x0_cur
        else:
            A_dyn[rs:rs + nx,
                  (k - 1) * n_stage + OFF_X : (k - 1) * n_stage + OFF_X + nx] = -Ak
            b_dyn[rs:rs + nx] = Kk

    # --- Terminal mechanical equality:  X[:2*n_q, N] == x_goal_mech ----------
    n_goal = 2 * n_q
    A_goal = np.zeros((n_goal, N_DEC))
    base = (N - 1) * n_stage + OFF_X
    for ii in range(n_goal):
        A_goal[ii, base + ii] = 1.0
    b_goal = x_goal_mech.copy()

    # --- Row scaling on state equations (dynamics + terminal equality) -------
    # Applied BEFORE the column (variable) scaling below, so the two compose
    # as (1/D_row) · A · D_col on the assembled matrix.
    if row_scale_state is not None:
        rs_state = np.asarray(row_scale_state, dtype=float)
        if rs_state.shape != (nx,):
            raise ValueError(f"row_scale_state must have shape ({nx},), got {rs_state.shape}")
        # Dynamics rows: tile the per-state scale across N stages.
        rs_dyn = np.tile(rs_state, N)                       # length n_dyn = N·nx
        A_dyn = A_dyn / rs_dyn[:, None]
        b_dyn = b_dyn / rs_dyn
        # Terminal: only first 2·n_q entries of row_scale_state apply.
        rs_term = rs_state[:n_goal]
        A_goal = A_goal / rs_term[:, None]
        b_goal = b_goal / rs_term

    # --- Cost scaling --------------------------------------------------------
    # Constant scalar; doesn't change the minimum but rescales the gradient
    # the solver sees. Hook for future cost-scaling experiments (e.g. picking
    # a constant so the cost gradient is order 1 at the optimum).
    if cost_scale != 1.0:
        P_phys = P_phys * cost_scale
        q_phys = q_phys * cost_scale

    # --- Box bounds ----------------------------------------------------------
    z_lo_phys = np.full(N_DEC, -np.inf)
    z_up_phys = np.full(N_DEC,  np.inf)
    for k in range(N):
        z_lo_phys[k * n_stage + OFF_X : k * n_stage + OFF_X + nx] = x_lo
        z_up_phys[k * n_stage + OFF_X : k * n_stage + OFF_X + nx] = x_up
        z_lo_phys[k * n_stage + OFF_U : k * n_stage + OFF_U + nu] = u_lo
        z_up_phys[k * n_stage + OFF_U : k * n_stage + OFF_U + nu] = u_up

    # --- Apply diagonal scaling: z_phys = diag(S_diag) z_scaled --------------
    P = (P_phys * S_diag[None, :]) * S_diag[:, None]
    qv = S_diag * q_phys
    A_eq = np.vstack([A_dyn, A_goal])
    b_eq = np.concatenate([b_dyn, b_goal])
    A_eq_s = A_eq * S_diag[None, :]
    A_box = sp.diags(np.ones(N_DEC), format="csc")
    l_box_s = z_lo_phys * Sinv_diag
    u_box_s = z_up_phys * Sinv_diag

    A_full = sp.vstack([sp.csc_matrix(A_eq_s), A_box], format="csc")
    l_full = np.concatenate([b_eq, l_box_s])
    u_full = np.concatenate([b_eq, u_box_s])

    P = 0.5 * (P + P.T)
    return dict(P=sp.csc_matrix(P), q=qv, A=A_full, l=l_full, u=u_full,
                S_diag=S_diag)


def unpack(z_scaled, S_diag):
    """Reverse build_qp's stage layout: return (X, U) trajectories."""
    z_phys = S_diag * z_scaled
    X = np.zeros((nx, N + 1)); X[:, 0] = prob.x0
    U = np.zeros((nu, N))
    for k in range(N):
        base = k * n_stage
        X[:, k + 1] = z_phys[base + OFF_X : base + OFF_X + nx]
        U[:, k]     = z_phys[base + OFF_U : base + OFF_U + nu]
    return X, U


# ---------------------------------------------------------------------------
# Scaling diagonals — manual_S_diag tiles the per-stage scaling vector from
# the problem file across N stages.
# ---------------------------------------------------------------------------
def manual_S_diag():
    return np.tile(stage_scale_vec(), N)


def unscaled_S_diag():
    return np.ones(N_DEC)
