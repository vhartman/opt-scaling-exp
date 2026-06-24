"""
Shared SQP scaffolding for the NMPCC tolerance sweeps.

Provides `build_qp`, `unpack`, and `make_initial_guess`, plus the variable-layout
constants (N_DEC, n_stage, OFF_*) and the dynamics/path linearisation helpers.
The QP is in OSQP-style form (P, q, A, l, u); Clarabel callers convert via the
same _to_clarabel helper that nmpcc_experiment_clarabel.py uses.

This file does NOT do any solving — that's left to each sweep script.
"""

import os
import sys

import numpy as np
import scipy.sparse as sp
import casadi as ca

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _sqp_common import linearise_factory  # noqa: E402, F401

from nmpcc_problem import (
    SYSTEM, TRACK, H, dt,
    dynamics_step, progress_step,
    nx_mp, nu_mp, nx_p, nu_p, n_pos,
    ref_path, ref_tangent, ref_path_np,
    q_lag, q_cont, q_progress, r_u, r_up,
    track_width, track_constraints_mode,
    track_constraint_linear_weight, track_constraint_quadratic_weight,
    x_lo, x_up, u_lo, u_up, p_lo, p_up, up_lo, up_up,
    x0_mp, x0_p,
)


u_max_vec  = np.maximum(np.abs(u_lo),  np.abs(u_up))
up_max_vec = np.maximum(np.abs(up_lo), np.abs(up_up))


# Row / cost scaling conventions for the row × cost study (Betts-style).
#   row_scale_vec : per-state bound magnitude (mp states then progress states),
#                   used to divide the dynamics rows.
#   COST_SCALE_ON : 1 / max(|state bounds|), matching the ocp/mpc convention.
def row_scale_vec():
    return np.concatenate([
        np.maximum(np.abs(x_lo), np.abs(x_up)),
        np.maximum(np.abs(p_lo), np.abs(p_up)),
    ])


COST_SCALE_ON = 1.0 / float(row_scale_vec().max())


linearise_dynamics = linearise_factory(dynamics_step, dt, nx_mp, nu_mp)


_p_sym   = ca.SX.sym("p",  nx_p)
_up_sym  = ca.SX.sym("up", nu_p)
_fp_sx   = progress_step(_p_sym, _up_sym, dt)
_dfp_dp  = ca.Function("dfp_dp", [_p_sym, _up_sym], [ca.jacobian(_fp_sx, _p_sym )])
_dfp_dup = ca.Function("dfp_dup",[_p_sym, _up_sym], [ca.jacobian(_fp_sx, _up_sym)])
A_p_np   = np.array(_dfp_dp (np.zeros(nx_p), np.zeros(nu_p)))
B_p_np   = np.array(_dfp_dup(np.zeros(nx_p), np.zeros(nu_p)))


_theta_sym = ca.SX.sym("theta_lin")
_dref_sx   = ca.jacobian(ref_path(_theta_sym), _theta_sym)
_dref_fn   = ca.Function("dref", [_theta_sym], [_dref_sx])


def path_derivative_np(theta):
    return np.array(_dref_fn(theta)).flatten()


SOFT    = (track_constraints_mode == "soft")
n_slack = 1 if SOFT else 0
n_stage = nx_mp + nx_p + nu_mp + nu_p + n_slack
N_DEC   = H * n_stage

OFF_X  = 0
OFF_P  = OFF_X  + nx_mp
OFF_U  = OFF_P  + nx_p
OFF_UP = OFF_U  + nu_mp
OFF_S  = OFF_UP + nu_p


def _stage_slice(k, offset, size):
    base = k * n_stage + offset
    return slice(base, base + size)


def build_qp(prev_x, prev_u, prev_p, prev_up, S_diag,
             row_scale_state=None, cost_scale=1.0):
    """Linearise around (prev_x, prev_u, prev_p) and return an OSQP-style dict.

    `prev_up` is accepted for protocol uniformity with the common SQP loop but
    isn't read: the progress dynamics are linear with constant Jacobians, so
    no linearisation point is needed for them.

    row_scale_state:
      None → no row scaling.
      length-(nx_mp + nx_p) vector → divide each dynamics row by the matching
        per-state magnitude (mp states first, then progress states), tiled
        across the H stages. The track-constraint rows are left untouched.
        Applied before the column (variable) scaling so the two compose as
        (1/D_row)·A·D_col.

    cost_scale:
      Positive scalar multiplying the cost (P_phys, q_phys). Doesn't move the
      minimiser; rescales the gradient the solver's tolerance sees.
    """
    del prev_up
    Sinv_diag = 1.0 / S_diag

    P_phys = np.zeros((N_DEC, N_DEC))
    q_phys = np.zeros(N_DEC)
    obj_const = 0.0

    n_dyn = H * (nx_mp + nx_p)
    A_dyn = np.zeros((n_dyn, N_DEC))
    b_dyn = np.zeros(n_dyn)

    A_tr = np.zeros((H, N_DEC))
    u_tr = np.zeros(H)

    z_lo_phys = np.full(N_DEC, -np.inf)
    z_up_phys = np.full(N_DEC,  np.inf)

    for k in range(H):
        x_prev_end = prev_x[:, k + 1]
        x_pos_prev = x_prev_end[:n_pos]
        theta_prev = prev_p[0, k + 1]
        ref_prev   = np.array(ref_path_np(theta_prev)).flatten()
        t_prev     = np.array(ref_tangent(theta_prev)).flatten()
        v_prev     = path_derivative_np(theta_prev)
        s_prev     = float(np.linalg.norm(v_prev))
        e_prev     = x_pos_prev - ref_prev

        a_vec = np.zeros(n_pos + 1)
        a_vec[:n_pos] = t_prev
        a_vec[n_pos]  = -s_prev
        c_const       = float(t_prev @ ref_prev - s_prev * theta_prev)

        H_lag = 2.0 * q_lag * np.outer(a_vec, a_vec)
        q_lag_lin = -2.0 * q_lag * c_const * a_vec

        idx_xpth = (list(range(k * n_stage + OFF_X, k * n_stage + OFF_X + n_pos))
                    + [k * n_stage + OFF_P])
        for ii, gi in enumerate(idx_xpth):
            q_phys[gi] += q_lag_lin[ii]
            for jj, gj in enumerate(idx_xpth):
                P_phys[gi, gj] += H_lag[ii, jj]
        obj_const += q_lag * c_const ** 2

        M = np.eye(n_pos) - np.outer(t_prev, t_prev)
        H_cont = 2.0 * q_cont * M
        q_cont_lin = -2.0 * q_cont * (M @ ref_prev)
        Mref = M @ ref_prev
        for ii in range(n_pos):
            gi = k * n_stage + OFF_X + ii
            q_phys[gi] += q_cont_lin[ii]
            for jj in range(n_pos):
                gj = k * n_stage + OFF_X + jj
                P_phys[gi, gj] += H_cont[ii, jj]
        obj_const += q_cont * float(Mref @ Mref)

        q_phys[k * n_stage + OFF_P + 1] -= q_progress

        for ii in range(nu_mp):
            gi = k * n_stage + OFF_U + ii
            P_phys[gi, gi] += 2.0 * r_u / (u_max_vec[ii] ** 2)
        for ii in range(nu_p):
            gi = k * n_stage + OFF_UP + ii
            P_phys[gi, gi] += 2.0 * r_up / (up_max_vec[ii] ** 2)

        if SOFT:
            gi = k * n_stage + OFF_S
            P_phys[gi, gi] += 2.0 * track_constraint_quadratic_weight
            q_phys[gi]      += track_constraint_linear_weight

        Ak, Bk, Kk = linearise_dynamics(prev_x[:, k], prev_u[:, k])
        rs = k * (nx_mp + nx_p)
        for ii in range(nx_mp):
            A_dyn[rs + ii, k * n_stage + OFF_X + ii] = 1.0
        A_dyn[rs:rs + nx_mp,
              k * n_stage + OFF_U : k * n_stage + OFF_U + nu_mp] = -Bk
        if k == 0:
            b_dyn[rs:rs + nx_mp] = Ak @ x0_mp + Kk
        else:
            A_dyn[rs:rs + nx_mp,
                  (k - 1) * n_stage + OFF_X : (k - 1) * n_stage + OFF_X + nx_mp] = -Ak
            b_dyn[rs:rs + nx_mp] = Kk

        rs2 = rs + nx_mp
        for ii in range(nx_p):
            A_dyn[rs2 + ii, k * n_stage + OFF_P + ii] = 1.0
        A_dyn[rs2:rs2 + nx_p,
              k * n_stage + OFF_UP : k * n_stage + OFF_UP + nu_p] = -B_p_np
        if k == 0:
            b_dyn[rs2:rs2 + nx_p] = A_p_np @ x0_p
        else:
            A_dyn[rs2:rs2 + nx_p,
                  (k - 1) * n_stage + OFF_P : (k - 1) * n_stage + OFF_P + nx_p] = -A_p_np

        for ii in range(n_pos):
            A_tr[k, k * n_stage + OFF_X + ii] = 2.0 * e_prev[ii]
        A_tr[k, k * n_stage + OFF_P + 0] = -2.0 * float(e_prev @ v_prev)
        if SOFT:
            A_tr[k, k * n_stage + OFF_S] = -1.0
        u_tr[k] = (track_width ** 2
                   - float(e_prev @ e_prev)
                   + 2.0 * float(e_prev @ x_pos_prev)
                   - 2.0 * float(e_prev @ v_prev) * theta_prev)

        z_lo_phys[_stage_slice(k, OFF_X,  nx_mp)] = x_lo
        z_up_phys[_stage_slice(k, OFF_X,  nx_mp)] = x_up
        z_lo_phys[_stage_slice(k, OFF_P,  nx_p )] = p_lo
        z_up_phys[_stage_slice(k, OFF_P,  nx_p )] = p_up
        z_lo_phys[_stage_slice(k, OFF_U,  nu_mp)] = u_lo
        z_up_phys[_stage_slice(k, OFF_U,  nu_mp)] = u_up
        z_lo_phys[_stage_slice(k, OFF_UP, nu_p )] = up_lo
        z_up_phys[_stage_slice(k, OFF_UP, nu_p )] = up_up
        if SOFT:
            z_lo_phys[k * n_stage + OFF_S] = 0.0
            z_up_phys[k * n_stage + OFF_S] = np.inf

    # --- Row scaling on the dynamics rows (mp + progress states) ------------
    if row_scale_state is not None:
        rs_state = np.asarray(row_scale_state, dtype=float)
        if rs_state.shape != (nx_mp + nx_p,):
            raise ValueError(
                f"row_scale_state must have shape ({nx_mp + nx_p},), got {rs_state.shape}")
        rs_full = np.tile(rs_state, H)               # length n_dyn = H·(nx_mp+nx_p)
        A_dyn = A_dyn / rs_full[:, None]
        b_dyn = b_dyn / rs_full

    # --- Cost scaling -------------------------------------------------------
    if cost_scale != 1.0:
        P_phys = P_phys * cost_scale
        q_phys = q_phys * cost_scale
        obj_const = obj_const * cost_scale

    P = (P_phys * S_diag[None, :]) * S_diag[:, None]
    qv = S_diag * q_phys
    A_eq_s  = A_dyn * S_diag[None, :]
    A_tr_s  = A_tr  * S_diag[None, :]
    A_box   = sp.diags(np.ones(N_DEC), format="csc")
    l_box_s = z_lo_phys * Sinv_diag
    u_box_s = z_up_phys * Sinv_diag

    A_full = np.vstack([A_eq_s, A_tr_s])
    A_full = sp.vstack([sp.csc_matrix(A_full), A_box], format="csc")
    l_full = np.concatenate([b_dyn, np.full(H, -np.inf), l_box_s])
    u_full = np.concatenate([b_dyn, u_tr,                u_box_s])

    P = 0.5 * (P + P.T)
    return dict(P=sp.csc_matrix(P), q=qv, A=A_full, l=l_full, u=u_full,
                S_diag=S_diag, obj_const=obj_const)


def unpack(z_scaled, S_diag):
    """Return state in the same (X, U, P, Up) order make_initial_guess uses.
    Slack is dropped — it's a solver-internal auxiliary, not part of state."""
    z_phys = S_diag * z_scaled
    X = np.zeros((nx_mp, H + 1));  X[:, 0] = x0_mp
    P = np.zeros((nx_p,  H + 1));  P[:, 0] = x0_p
    U = np.zeros((nu_mp, H))
    Up = np.zeros((nu_p, H))
    for k in range(H):
        b = k * n_stage
        X[:, k + 1] = z_phys[b + OFF_X : b + OFF_X + nx_mp]
        P[:, k + 1] = z_phys[b + OFF_P : b + OFF_P + nx_p ]
        U[:, k]     = z_phys[b + OFF_U : b + OFF_U + nu_mp]
        Up[:, k]    = z_phys[b + OFF_UP: b + OFF_UP + nu_p]
    return X, U, P, Up


SQP_INIT_THETA_DOT = 0.1


def make_initial_guess():
    """Pre-roll θ along the path so the SQP starts with a sensible
    linearisation point. Same as nmpcc_experiment_osqp/clarabel."""
    prev_x  = np.tile(x0_mp[:, None], (1, H + 1))
    prev_p  = np.zeros((nx_p, H + 1)); prev_p[:, 0] = x0_p
    prev_u  = np.zeros((nu_mp, H))
    prev_up = np.zeros((nu_p,  H))
    for k in range(1, H + 1):
        theta_k = x0_p[0] + k * dt * SQP_INIT_THETA_DOT
        prev_p[0, k] = theta_k
        prev_p[1, k] = SQP_INIT_THETA_DOT
        ref_k = np.array(ref_path_np(theta_k)).flatten()
        prev_x[:n_pos, k] = ref_k
        if SYSTEM == "racecar":
            v_k = path_derivative_np(theta_k)
            phi_k = float(np.arctan2(v_k[1], v_k[0]))
            speed = float(np.linalg.norm(v_k) * SQP_INIT_THETA_DOT)
            speed = float(np.clip(speed, x_lo[3] + 1e-3, x_up[3] - 1e-3))
            prev_x[2, k] = phi_k
            prev_x[3, k] = speed
    return prev_x, prev_u, prev_p, prev_up


# osqp_to_clarabel lives in _sqp_common.py — import it there directly.
