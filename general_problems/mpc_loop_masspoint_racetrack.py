"""
Closed-loop MPC: 2-D jerk-masspoint tracking the racetrack.

Receding horizon — solve the OCP, apply the first control, advance the (exact,
linear) dynamics one step, shift the warm start, repeat for N_STEPS steps —
recording the per-step solve time for {unscaled, scaled} x {OSQP, Clarabel (SQP),
IPOPT (NLP)}. Single tolerance (1e-6). Two views: the closed-loop trajectory on the
racetrack, and the per-step runtime as a DISTRIBUTION over the run.

Smarter SQP stop (OSQP/Clarabel): rather than a fixed iteration count, each step
runs the SQP until the APPLIED control (first stage u0/up0) settles — its
bound-fraction step drops below CTRL_TOL — capped at MAX_SQP. In receding horizon
only the first control is applied, and the far-horizon progress control limit-cycles
(an MPCC quirk), so converging on the whole horizon is both wrong and unreachable;
the first control settles in ~3-4 iters. IPOPT solves the full NLP each step (its own
interior-point convergence), warm-started by the shifted previous solution.
"""

import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import casadi as ca
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NMPCC = os.path.join(ROOT, "nmpcc")
SYS = os.environ.get("MPC_SYSTEM", "jerk_masspoint")
TRK = os.environ.get("MPC_TRACK", "racetrack")
sys.argv = [sys.argv[0], "--system", SYS, "--track", TRK]
sys.path.insert(0, ROOT); sys.path.insert(0, NMPCC)

import nmpcc_problem as P                                    # noqa: E402
import _nmpcc_sqp_lib as lib                                 # noqa: E402
from _sqp_common import make_osqp_solver, make_clarabel_solver, SolverWrapper  # noqa: E402

H, dt = lib.H, P.dt
EPS = 1e-6
# Contouring (centerline) penalty: lower it for a RACING LINE (cut corners) instead of
# hugging the centerline. build_qp reads q_cont from the lib's namespace, so override it
# there (and on the problem module for good measure).
_QCONT = float(os.environ.get("MPC_QCONT", str(lib.q_cont)))
lib.q_cont = _QCONT
P.q_cont = _QCONT
N_STEPS = int(os.environ.get("MPC_STEPS", "100"))
# SQP scheme per system:
#  - masspoint (linear): iterate to convergence of the applied control (the
#    "smarter stop", CTRL_TOL) with full steps — cheap and stable.
#  - racecar (nonlinear): a fixed number of DAMPED SQP iterations per step
#    (mixing 0.5) — the globalised recipe the racecar sweeps use. A single
#    undamped step (RTI) drifts the linearised QP into infeasibility within a
#    few MPC steps; damped multi-iteration laps the track cleanly.
MAX_SQP = int(os.environ.get("MPC_MAXSQP", "5" if SYS == "racecar" else "15"))
MIXING = float(os.environ.get("MPC_MIXING", "0.5" if SYS == "racecar" else "1.0"))
# CTRL_TOL=0 → never break early → do exactly MAX_SQP damped iterations (racecar).
CTRL_TOL = float(os.environ.get("MPC_CTRLTOL", "0.0" if SYS == "racecar" else "3e-3"))
# Unscaled OSQP on this problem is so ill-conditioned it only ever reaches
# "solved inaccurate" within any reasonable cap (~1-2s/step at 50k) — that IS the
# "scaling is mandatory" signal. We accept "solved inaccurate" as a (usable-for-MPC)
# solve below so the unscaled cost is shown rather than dropped as a failure.
OSQP_MAXIT = int(os.environ.get("MPC_OSQP_MAXIT", "50000"))

u_bound = np.concatenate([np.maximum(np.abs(P.u_lo), np.abs(P.u_up)),
                          np.maximum(np.abs(P.up_lo), np.abs(P.up_up))])
stage = np.concatenate([np.maximum(np.abs(P.x_lo), np.abs(P.x_up)),
                        np.maximum(np.abs(P.p_lo), np.abs(P.p_up)),
                        np.maximum(np.abs(P.u_lo), np.abs(P.u_up)),
                        np.maximum(np.abs(P.up_lo), np.abs(P.up_up))])
if lib.SOFT:
    stage = np.concatenate([stage, [1.0]])
S_SCALED = np.tile(stage, H)
S_UNSCALED = np.ones(lib.N_DEC)

# Row/cost scaling vectors (used only if opted in via MPC_ROWCOST=1; see below).
ROW = lib.row_scale_vec()                       # per-state-row bound magnitudes (nx_mp + nx_p)
COST = lib.COST_SCALE_ON                         # 1 / max(row magnitudes)
ROW_X = ROW[:P.nx_mp].reshape(-1, 1)
ROW_P = ROW[P.nx_mp:].reshape(-1, 1)
# "scaled" = variable (column) scaling only by default. Adding row+cost over-conditions
# the QP and makes OSQP fail on the racecar (false primal-infeasibility) while not
# helping elsewhere — set MPC_ROWCOST=1 to include them.
USE_ROWCOST = os.environ.get("MPC_ROWCOST", "0") == "1"


def shift(state):
    return tuple(np.concatenate([a[:, 1:], a[:, -1:]], axis=1) for a in state)


# ---------------------------------------------------------------------------
# SQP solvers (OSQP / Clarabel) — first-control convergence
# ---------------------------------------------------------------------------
import dataclasses                                            # noqa: E402


def _make_osqp():
    # Accept "solved inaccurate" too: unscaled OSQP can't reach full tolerance here,
    # but the (approximate) control is usable in closed loop — we want its real cost,
    # not a dropped step. A genuine "primal infeasible" still fails (racecar guard).
    sv = make_osqp_solver(EPS, False, max_iter=OSQP_MAXIT)
    return dataclasses.replace(
        sv, is_solved=lambda r: r.info.status in ("solved", "solved inaccurate"))


def _sp_to_dm(M):
    M = sp.csc_matrix(M); M.sort_indices()
    return ca.DM(ca.Sparsity(M.shape[0], M.shape[1], M.indptr.tolist(), M.indices.tolist()),
                 M.data.tolist())


def _make_ipopt_qp():
    # IPOPT as the inner QP solver, solving the SAME linearised QP (build_qp) the other
    # solvers do — so all three produce identical trajectories. Times opti.solve only.
    def solve_one_qp(qp, warm_x=None):
        n = qp["P"].shape[0]
        opti = ca.Opti(); z = opti.variable(n)
        Pm = _sp_to_dm(qp["P"]); Am = _sp_to_dm(qp["A"])
        opti.minimize(0.5 * ca.dot(z, Pm @ z) + ca.dot(ca.DM(np.asarray(qp["q"], float)), z))
        opti.subject_to(opti.bounded(ca.DM(np.asarray(qp["l"], float)), Am @ z,
                                     ca.DM(np.asarray(qp["u"], float))))
        if warm_x is not None:
            opti.set_initial(z, warm_x)
        opti.solver("ipopt", {"print_time": False},
                    {"print_level": 0, "sb": "yes", "tol": EPS, "max_iter": 3000})
        t = time.perf_counter()
        try:
            sol = opti.solve()
        except Exception:
            return {"ok": False}
        return {"ok": True, "z": np.array(sol.value(z)).flatten(),
                "iters": int(sol.stats()["iter_count"]), "time": time.perf_counter() - t}

    return SolverWrapper(
        solve_one_qp=solve_one_qp, is_solved=lambda r: r.get("ok", False),
        get_iters=lambda r: r.get("iters", -1), get_status=lambda r: "solved" if r.get("ok") else "fail",
        get_solution=lambda r: r.get("z"), get_solve_time=lambda r: r.get("time", 0.0))


SQP_SOLVERS = {
    "OSQP": _make_osqp,
    "Clarabel": lambda: make_clarabel_solver(EPS, False, max_iter=2000),
    "IPOPT": _make_ipopt_qp,
}

# Soft state constraints: the mp-state box bounds are HARD in build_qp, so an
# aggressive racing line makes the SQP's linearised QP infeasible (it wants to drive
# e.g. yaw-rate far past its limit). Restate them soft — x_lo−σ ≤ x ≤ x_up+σ, σ≥0,
# penalty w1·σ + w2·σ² on the PHYSICAL violation — so every QP is feasible. Controls
# stay hard (real actuator limits). Default on; MPC_SOFT_STATE=0 reverts to hard.
SOFT_STATE = os.environ.get("MPC_SOFT_STATE", "1") == "1"
STATE_SLACK_W1 = float(os.environ.get("MPC_STATE_W1", "1000.0"))
STATE_SLACK_W2 = float(os.environ.get("MPC_STATE_W2", "1000.0"))
_n_dyn = H * (P.nx_mp + P.nx_p)
_SIDX = np.array([k * lib.n_stage + lib.OFF_X + ii for k in range(H) for ii in range(P.nx_mp)])


def soften_state_bounds(qp, S_diag):
    """Return a copy of the QP with the mp-state box bounds replaced by soft ones
    (one slack per state per stage appended to z). Penalty is on the physical
    violation σ·S so it means the same scaled or unscaled."""
    Pm = qp["P"].tocsc(); A = qp["A"].tocsc()
    q = np.asarray(qp["q"], float).copy()
    l = np.asarray(qp["l"], float).copy(); u = np.asarray(qp["u"], float).copy()
    n = Pm.shape[0]; nrows = A.shape[0]; m = len(_SIDX)
    box0 = _n_dyn + H                                          # first box row
    lo = l[box0 + _SIDX].copy(); up = u[box0 + _SIDX].copy()   # scaled state bounds
    l[box0 + _SIDX] = -1e30; u[box0 + _SIDX] = 1e30            # widen the hard box
    Sj = S_diag[_SIDX]                                         # scaling of each softened state
    # cost: w1·(σ·S) linear + w2·(σ·S)² quad  → q_slack = w1·S, P_slack = 2·w2·S²
    P_aug = sp.block_diag([Pm, sp.diags(2.0 * STATE_SLACK_W2 * Sj**2)], format="csc")
    q_aug = np.concatenate([q, STATE_SLACK_W1 * Sj])
    A_top = sp.hstack([A, sp.csc_matrix((nrows, m))], format="csc")
    # per slack i (state z-index j): x_j − σ_i ≤ up_i ; x_j + σ_i ≥ lo_i
    r, c, d = [], [], []
    for i, j in enumerate(_SIDX):
        r += [2*i, 2*i, 2*i+1, 2*i+1]; c += [j, n+i, j, n+i]; d += [1.0, -1.0, 1.0, 1.0]
    A_soft = sp.csc_matrix((d, (r, c)), shape=(2*m, n+m))
    ls = np.empty(2*m); us = np.empty(2*m)
    ls[0::2] = -1e30; us[0::2] = up                           # x−σ ≤ up
    ls[1::2] = lo;    us[1::2] = 1e30                         # x+σ ≥ lo
    A_s = sp.hstack([sp.csc_matrix((m, n)), sp.eye(m, format="csc")], format="csc")  # σ ≥ 0
    A_aug = sp.vstack([A_top, A_soft, A_s], format="csc")
    return dict(P=sp.csc_matrix(P_aug), q=q_aug, A=A_aug,
                l=np.concatenate([l, ls, np.zeros(m)]),
                u=np.concatenate([u, us, np.full(m, 1e30)]))


def sqp_step(make_solver, S_diag, warm_state, row_scale, cost_scale):
    state = warm_state
    z_warm = None
    prev_u0 = None
    tot_time, n_sqp = 0.0, 0
    for _ in range(MAX_SQP):
        qp = lib.build_qp(*state, S_diag, row_scale_state=row_scale, cost_scale=cost_scale)
        if SOFT_STATE:
            qp = soften_state_bounds(qp, S_diag)             # restate state bounds soft
        solver = make_solver()
        try:
            res = solver.solve_one_qp(qp, warm_x=z_warm)
        except Exception:
            return None                                      # e.g. OSQP rejects an indefinite QP
        tot_time += solver.get_solve_time(res)
        n_sqp += 1
        if not solver.is_solved(res):
            return None                                      # QP infeasible/failed → step failed
        z_full = solver.get_solution(res)
        if z_full is None or not np.isfinite(z_full).all():
            return None
        z_warm = z_full
        z = z_full[:lib.N_DEC]                               # drop the appended state slacks
        new_state = lib.unpack(z, S_diag)
        if n_sqp == 1 or MIXING >= 1.0:                      # full first step, then damp
            state = new_state
        else:
            state = tuple(MIXING * n + (1.0 - MIXING) * o for n, o in zip(new_state, state))
        U, Up = state[1], state[3]
        u0 = np.concatenate([U[:, 0], Up[:, 0]])             # applied control (after damping)
        if prev_u0 is not None and np.max(np.abs((u0 - prev_u0) / u_bound)) < CTRL_TOL:
            break
        prev_u0 = u0
    return dict(time=tot_time, sqp_iters=n_sqp, state=state)


def run_sqp(solver_name, S_diag, row_scale, cost_scale):
    lib.x0_mp = P.x0_mp.copy(); lib.x0_p = P.x0_p.copy()
    state = lib.make_initial_guess()
    make_solver = SQP_SOLVERS[solver_name]
    times, sqp_iters, pos = [], [], [P.x0_mp[:2].copy()]
    for _ in range(N_STEPS):
        r = sqp_step(make_solver, S_diag, state, row_scale, cost_scale)
        if r is None:
            times.append(np.nan); break
        X, U, Pp, Up = r["state"]
        # advance with the TRUE (possibly nonlinear) dynamics — exact for the
        # masspoint, required for the racecar
        x_mp_next = np.array(P.dynamics_step(lib.x0_mp, U[:, 0], dt)).flatten()
        x_p_next = np.array(P.progress_step(lib.x0_p, Up[:, 0], dt)).flatten()
        lib.x0_mp = x_mp_next; lib.x0_p = x_p_next
        pos.append(x_mp_next[:2].copy())
        state = shift(r["state"])
        times.append(r["time"]); sqp_iters.append(r["sqp_iters"])
    return np.array(times) * 1e3, np.array(pos), sqp_iters


# ---------------------------------------------------------------------------
# IPOPT — full NLP per step, parameterised on current state, warm-started
# ---------------------------------------------------------------------------
def build_ipopt(scaled):
    nx_mp, nu_mp, nx_p, nu_p, n_pos = P.nx_mp, P.nu_mp, P.nx_p, P.nu_p, P.n_pos
    soft = (P.track_constraints_mode == "soft")
    Sx = np.diag(np.maximum(np.abs(P.x_lo), np.abs(P.x_up))) if scaled else np.eye(nx_mp)
    Su = np.diag(np.maximum(np.abs(P.u_lo), np.abs(P.u_up))) if scaled else np.eye(nu_mp)
    Sp = np.diag(np.maximum(np.abs(P.p_lo), np.abs(P.p_up))) if scaled else np.eye(nx_p)
    Sup = np.diag(np.maximum(np.abs(P.up_lo), np.abs(P.up_up))) if scaled else np.eye(nu_p)
    u_max_vec = np.maximum(np.abs(P.u_lo), np.abs(P.u_up)).reshape(-1, 1)
    up_max_vec = np.maximum(np.abs(P.up_lo), np.abs(P.up_up)).reshape(-1, 1)

    row_div_x = ROW_X if (scaled and USE_ROWCOST) else np.ones((nx_mp, 1))   # row scaling (opt-in)
    row_div_p = ROW_P if (scaled and USE_ROWCOST) else np.ones((nx_p, 1))
    cs = COST if (scaled and USE_ROWCOST) else 1.0                           # cost scaling (opt-in)

    opti = ca.Opti()
    Xs = opti.variable(nx_mp, H + 1); Us = opti.variable(nu_mp, H)
    Ps = opti.variable(nx_p, H + 1); Ups = opti.variable(nu_p, H)
    Slack = opti.variable(1, H) if soft else None
    X = ca.DM(Sx) @ Xs; U = ca.DM(Su) @ Us; Pp = ca.DM(Sp) @ Ps; Up = ca.DM(Sup) @ Ups
    x0p = opti.parameter(nx_mp); p0p = opti.parameter(nx_p)
    opti.subject_to(X[:, 0] == x0p); opti.subject_to(Pp[:, 0] == p0p)
    cost = 0
    for k in range(H):
        opti.subject_to((X[:, k+1] - P.dynamics_step(X[:, k], U[:, k], dt)) / row_div_x == 0)
        opti.subject_to((Pp[:, k+1] - P.progress_step(Pp[:, k], Up[:, k], dt)) / row_div_p == 0)
        theta = Pp[0, k+1]; err = X[:n_pos, k+1] - P.ref_path(theta)
        tangent = P.ref_tangent(theta); e_lag = ca.dot(tangent, err)
        cost += (P.q_lag * e_lag**2 + P.q_cont * ca.sumsqr(err - e_lag * tangent)
                 - P.q_progress * Pp[1, k+1])
        cost += P.r_u * ca.sumsqr(U[:, k] / u_max_vec) + P.r_up * ca.sumsqr(Up[:, k] / up_max_vec)
        if soft:
            s_k = Slack[0, k]; opti.subject_to(s_k >= 0)
            opti.subject_to(ca.sumsqr(err) <= P.track_width**2 + s_k)
            cost += P.track_constraint_linear_weight * s_k + P.track_constraint_quadratic_weight * s_k**2
        else:
            opti.subject_to(ca.sumsqr(err) <= P.track_width**2)
    opti.minimize(cs * cost)
    for k in range(1, H + 1):
        opti.subject_to(opti.bounded(P.x_lo, X[:, k], P.x_up))
        opti.subject_to(opti.bounded(P.p_lo, Pp[:, k], P.p_up))
    for k in range(H):
        opti.subject_to(opti.bounded(P.u_lo, U[:, k], P.u_up))
        opti.subject_to(opti.bounded(P.up_lo, Up[:, k], P.up_up))
    opti.solver("ipopt", {"print_time": False},
                {"nlp_scaling_method": "none", "print_level": 0, "sb": "yes",
                 "tol": EPS, "max_iter": 3000})
    return dict(opti=opti, Xs=Xs, Us=Us, Ps=Ps, Ups=Ups, Slack=Slack,
                X=X, U=U, Pp=Pp, Up=Up, x0p=x0p, p0p=p0p, Sx=Sx, Sp=Sp, soft=soft)


def run_ipopt(scaled):
    M = build_ipopt(scaled); opti = M["opti"]
    Sx_inv = np.diag(1.0 / np.diag(M["Sx"])); Sp_inv = np.diag(1.0 / np.diag(M["Sp"]))
    x_mp, x_p = P.x0_mp.copy(), P.x0_p.copy()
    ws = None
    times, pos = [], [x_mp[:2].copy()]
    for step in range(N_STEPS):
        opti.set_value(M["x0p"], x_mp); opti.set_value(M["p0p"], x_p)
        if ws is None:
            opti.set_initial(M["Xs"], np.tile((Sx_inv @ x_mp)[:, None], (1, H + 1)))
            opti.set_initial(M["Ps"], np.tile((Sp_inv @ x_p)[:, None], (1, H + 1)))
            opti.set_initial(M["Us"], np.zeros((P.nu_mp, H)))
            opti.set_initial(M["Ups"], np.zeros((P.nu_p, H)))
        else:
            for key, var in [("Xs", M["Xs"]), ("Us", M["Us"]), ("Ps", M["Ps"]), ("Ups", M["Ups"])]:
                opti.set_initial(var, ws[key])
            if M["soft"] and "Slack" in ws:
                opti.set_initial(M["Slack"], ws["Slack"])
        try:
            t = time.perf_counter(); sol = opti.solve(); dt_s = time.perf_counter() - t
        except Exception:
            times.append(np.nan); break
        def r2d(v, rows):
            a = np.array(v); return a if a.ndim == 2 else a.reshape(rows, -1)
        Xv = r2d(sol.value(M["X"]), P.nx_mp); Uv = r2d(sol.value(M["U"]), P.nu_mp)
        Upv = r2d(sol.value(M["Up"]), P.nu_p)
        if step > 0:                                     # skip step 0 (casadi codegen outlier)
            times.append(dt_s)
        x_mp = np.array(P.dynamics_step(x_mp, Uv[:, 0], dt)).flatten()
        x_p = np.array(P.progress_step(x_p, Upv[:, 0], dt)).flatten()
        pos.append(x_mp[:2].copy())
        # shifted warm start (scaled coords)
        def sh(a): return np.concatenate([a[:, 1:], a[:, -1:]], axis=1)
        ws = {"Xs": sh(np.array(sol.value(M["Xs"])).reshape(P.nx_mp, -1)),
              "Us": sh(np.array(sol.value(M["Us"])).reshape(P.nu_mp, -1)),
              "Ps": sh(np.array(sol.value(M["Ps"])).reshape(P.nx_p, -1)),
              "Ups": sh(np.array(sol.value(M["Ups"])).reshape(P.nu_p, -1))}
        ws["Xs"][:, 0] = Sx_inv @ x_mp; ws["Ps"][:, 0] = Sp_inv @ x_p
        if M["soft"]:
            ws["Slack"] = sh(np.array(sol.value(M["Slack"])).reshape(1, -1))
    return np.array(times) * 1e3, np.array(pos)


# ---------------------------------------------------------------------------
# Run all cases
# ---------------------------------------------------------------------------
CASES = [("OSQP", "unscaled"), ("OSQP", "scaled"),
         ("Clarabel", "unscaled"), ("Clarabel", "scaled"),
         ("IPOPT", "unscaled"), ("IPOPT", "scaled")]
times = {}; traj = {}
print(f"Closed-loop MPC — {SYS} on {TRK}, H={H}, dt={dt}, {N_STEPS} steps, eps={EPS:.0e}")
for sname, scl in CASES:
    if scl == "scaled":                                     # all 3 solvers, same SQP loop, same QPs
        t, pos, _ = run_sqp(sname, S_SCALED,                 # variable scaling (+ row/cost if opted in)
                            ROW if USE_ROWCOST else None, COST if USE_ROWCOST else 1.0)
    else:
        t, pos, _ = run_sqp(sname, S_UNSCALED, None, 1.0)
    times[(sname, scl)] = t; traj[(sname, scl)] = pos
    print(f"  {sname:8s} {scl:8s}: median={np.nanmedian(t):8.2f}ms  "
          f"p90={np.nanpercentile(t,90):8.2f}ms  max={np.nanmax(t):8.2f}ms")

# ---------------------------------------------------------------------------
# Plot: racetrack trajectory (left) + runtime distribution (right)
# ---------------------------------------------------------------------------
col = {"OSQP": "C3", "Clarabel": "C0", "IPOPT": "C2"}
fig, (axL, axR) = plt.subplots(1, 2, figsize=(17, 7))

# left: racetrack centerline + corridor + closed-loop (scaled) trajectories
ths = np.linspace(P._theta_range[0], P._theta_range[1], 600)
ref = np.array([P.ref_path_np(th) for th in ths]).T
axL.plot(ref[0], ref[1], "k--", alpha=0.5, label="track centerline")
try:
    tang = np.array([np.array(P.ref_tangent(th)).flatten() for th in ths])
    nrm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    for s in (+1, -1):
        b = ref.T + s * P.track_width * nrm
        axL.plot(b[:, 0], b[:, 1], color="gray", lw=0.8, alpha=0.6)
except Exception:
    pass
for sname in ("OSQP", "Clarabel", "IPOPT"):
    a, b = traj[(sname, "scaled")], traj[(sname, "unscaled")]   # plot whichever ran longest
    pos, which = (a, "scaled") if len(a) >= len(b) else (b, "unscaled")
    axL.plot(pos[:, 0], pos[:, 1], ".-", color=col[sname], ms=4, lw=1.2, label=f"{sname} ({which})")
axL.plot(P.x0_mp[0], P.x0_mp[1], "ko", ms=9, label="start")
axL.set_aspect("equal"); axL.set_xlabel("px"); axL.set_ylabel("py")
axL.set_title(f"Closed-loop trajectory on the racetrack ({N_STEPS} steps)")
axL.legend(fontsize=8); axL.grid(alpha=0.3)

# right: per-step runtime distribution (robust to cases that failed → empty)
labels = [f"{s}\n{c}" for s, c in CASES]
data = [times[(s, c)][np.isfinite(times[(s, c)])] for s, c in CASES]
nonempty = [k for k, d in enumerate(data) if len(d) > 0]
if nonempty:
    parts = axR.violinplot([data[k] for k in nonempty], positions=[k + 1 for k in nonempty],
                           showmedians=True, showextrema=False)
    for idx, k in enumerate(nonempty):
        parts["bodies"][idx].set_facecolor(col[CASES[k][0]])
        parts["bodies"][idx].set_alpha(0.3 if CASES[k][1] == "scaled" else 0.55)
for k, d in enumerate(data):
    if len(d) == 0:
        axR.text(k + 1, np.nanmedian(np.concatenate([dd for dd in data if len(dd)])) if nonempty else 1,
                 "FAIL", ha="center", va="center", color="red", fontsize=9, rotation=90, fontweight="bold")
        continue
    x = np.random.default_rng(k).normal(k + 1, 0.06, len(d))
    axR.scatter(x, d, s=7, color=col[CASES[k][0]], alpha=0.45, zorder=3)
axR.set_yscale("log"); axR.set_xticks(range(1, len(CASES) + 1)); axR.set_xticklabels(labels, fontsize=8)
axR.set_ylabel("per-MPC-step solve time [ms]  (log)")
axR.set_title("Closed-loop runtime distribution per step")
axR.grid(alpha=0.3, axis="y", which="both")
fig.suptitle(f"Closed-loop MPC — {SYS} on {TRK} ({N_STEPS} steps, eps={EPS:.0e}): "
             "scaled = variable scaling; runtime effect huge for first-order (OSQP), small for IPM (Clarabel/IPOPT)",
             fontsize=12)
plt.tight_layout()
_SUFFIX = os.environ.get("MPC_OUT_SUFFIX", "")               # e.g. "_qcont100" for a variant
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"mpc_loop_{SYS}_{TRK}{_SUFFIX}.png")
plt.savefig(out, dpi=130); print(f"\nSaved {out}")
