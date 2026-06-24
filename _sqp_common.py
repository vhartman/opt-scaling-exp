"""
Shared SQP scaffolding for the tolerance-sweep experiments.

What lives here:
  - `linearise_factory(dynamics_step, dt, nx, nu)` — build a casadi-backed
    (x, u) → (A, B, K) linearisation function.
  - `osqp_to_clarabel(qp)` — convert OSQP-style (P, q, A, l, u) to Clarabel form.
  - `make_osqp_solver`, `make_clarabel_solver` — return a `SolverWrapper` that
    the SQP loop drives uniformly.
  - `sqp_loop(...)` — generic outer SQP loop with damped step. The first
    iteration is always a full step (mixing=1) so a heuristic warm start can
    flip to the QP solution without getting half-pulled back.

What each per-problem lib must provide (the protocol the SQP loop expects):
  - `make_initial_guess() -> tuple` of state arrays.
  - `build_qp(*state, S_diag, **kwargs) -> dict(P=…, q=…, A=…, l=…, u=…)`.
    Build the linearised QP around the state. Extra kwargs (e.g. cost_mode)
    are forwarded through `build_qp_kwargs` on `sqp_loop`.
  - `unpack(z_scaled, S_diag) -> tuple` of the same shape as the initial guess.

Future work: trust-region requires `build_qp` to accept previous-z + radius;
the loop here doesn't pass them yet, but adding it is a single-keyword change.
"""

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import casadi as ca
import numpy as np
import scipy.sparse as sp


# ---------------------------------------------------------------------------
# Linearisation factory — same pattern in every problem lib
# ---------------------------------------------------------------------------
def linearise_factory(dynamics_step_fn, dt, nx, nu):
    """Return a function (x_prev, u_prev) -> (A, B, K) for the discrete-time
    dynamics_step_fn(x, u, dt) linearised around (x_prev, u_prev)."""
    x_sym = ca.SX.sym("x", nx)
    u_sym = ca.SX.sym("u", nu)
    f_sx = dynamics_step_fn(x_sym, u_sym, dt)
    A_sx = ca.jacobian(f_sx, x_sym)
    B_sx = ca.jacobian(f_sx, u_sym)
    K_sx = f_sx - A_sx @ x_sym - B_sx @ u_sym
    lin_fn = ca.Function("lin", [x_sym, u_sym], [A_sx, B_sx, K_sx])

    def linearise(x_prev, u_prev):
        A, B, K = lin_fn(x_prev, u_prev)
        return np.array(A), np.array(B), np.array(K).flatten()

    return linearise


# ---------------------------------------------------------------------------
# OSQP-style (P, q, A, l, u) → Clarabel (P, q, A, b, cones)
# ---------------------------------------------------------------------------
def osqp_to_clarabel(qp):
    import clarabel

    A = qp["A"].toarray() if sp.issparse(qp["A"]) else qp["A"]
    l = qp["l"]
    u = qp["u"]

    eq = np.isclose(l, u) & np.isfinite(l)
    A_eq = sp.csc_matrix(A[eq])
    b_eq = l[eq]

    ineq = ~eq
    A_in = A[ineq]
    l_in = l[ineq]
    u_in = u[ineq]
    fl = np.isfinite(l_in)
    fu = np.isfinite(u_in)
    # Clarabel: Ax + s = b, s ∈ K. For NonnegativeCone: b - Ax ≥ 0.
    #   l ≤ Ax  →  Ax ≥ l  →  -Ax ≤ -l  →  row -A, b=-l
    #   Ax ≤ u  →  u - Ax ≥ 0  →  row +A, b=u
    A_lo = -sp.csc_matrix(A_in[fl])
    b_lo = -l_in[fl]
    A_up = sp.csc_matrix(A_in[fu])
    b_up = u_in[fu]

    A_full = sp.vstack([A_eq, A_lo, A_up], format="csc")
    b_full = np.concatenate([b_eq, b_lo, b_up])
    cones = [
        clarabel.ZeroConeT(A_eq.shape[0]),
        clarabel.NonnegativeConeT(A_lo.shape[0]),
        clarabel.NonnegativeConeT(A_up.shape[0]),
    ]
    return qp["P"], qp["q"], A_full, b_full, cones


# ---------------------------------------------------------------------------
# Solver wrappers — unified interface the SQP loop drives
# ---------------------------------------------------------------------------
@dataclass
class SolverWrapper:
    """Uniform façade over OSQP/Clarabel result shapes."""
    solve_one_qp: Callable[..., Any]           # (qp, warm_x=None) -> raw_result
    is_solved:    Callable[[Any], bool]
    get_iters:    Callable[[Any], int]
    get_status:   Callable[[Any], str]
    get_solution: Callable[[Any], np.ndarray]  # returns z_scaled (or None)
    # Solver-reported solve time (seconds) — excludes the Python-side QP
    # assembly ("model building"), so it measures the solver's own work only.
    get_solve_time: Callable[[Any], float] = lambda _res: 0.0


def make_osqp_solver(eps, internal, max_iter=50000, internal_rounds=10):
    """Return a SolverWrapper for OSQP at the given tolerance & internal Ruiz
    setting. `internal=True` uses `scaling=internal_rounds` (OSQP default 10);
    False uses `scaling=0` (Ruiz off, so manual scaling is studied in isolation)."""
    import osqp

    opts = dict(
        polish=False,
        scaling=internal_rounds if internal else 0,
        warm_starting=True,
        verbose=False,
    )

    def solve_one_qp(qp, warm_x=None):
        prob = osqp.OSQP()
        prob.setup(
            P=qp["P"], q=qp["q"], A=qp["A"], l=qp["l"], u=qp["u"],
            eps_abs=eps, eps_rel=eps, max_iter=max_iter,
            check_termination=1, **opts,
        )
        if warm_x is not None:
            prob.warm_start(x=warm_x, y=np.zeros(qp["A"].shape[0]))
        return prob.solve()

    return SolverWrapper(
        solve_one_qp=solve_one_qp,
        is_solved=lambda res: res.info.status == "solved",
        get_iters=lambda res: res.info.iter,
        get_status=lambda res: res.info.status,
        get_solution=lambda res: res.x,
        get_solve_time=lambda res: res.info.run_time,   # setup + ADMM solve
    )


def make_clarabel_solver(eps, internal, max_iter=500):
    """Return a SolverWrapper for Clarabel. `internal` toggles
    `equilibrate_enable`. No warm-starting (Clarabel is single-shot IPM)."""
    import clarabel

    def solve_one_qp(qp, warm_x=None):  # warm_x ignored
        P, q, A, b, cones = osqp_to_clarabel(qp)
        s = clarabel.DefaultSettings()
        s.verbose = False
        s.max_iter = max_iter
        s.tol_feas = eps
        s.tol_gap_abs = eps
        s.tol_gap_rel = eps
        s.equilibrate_enable = internal
        return clarabel.DefaultSolver(P, q, A, b, cones, s).solve()

    def _status_str(sol):
        return str(sol.status).split(".")[-1]

    return SolverWrapper(
        solve_one_qp=solve_one_qp,
        is_solved=lambda sol: _status_str(sol) in ("Solved", "AlmostSolved"),
        get_iters=lambda sol: sol.iterations,
        get_status=_status_str,
        get_solution=lambda sol: np.array(sol.x),
        get_solve_time=lambda sol: sol.solve_time,
    )


# ---------------------------------------------------------------------------
# Extra solver families for the broadened comparison: DAQP (dense active-set,
# a Newton method that is NOT interior-point) and SCS (first-order PDHG, a
# different first-order method than OSQP's ADMM). Both expose iteration counts.
# ---------------------------------------------------------------------------
def _osqp_to_qpsolvers(qp):
    """Split OSQP-style (P,q,A,l,u) into qpsolvers form (P,q,G,h,A_eq,b_eq).
    Equality rows are those with l==u; everything else becomes two-sided
    inequalities G x <= h (the identity box rows included)."""
    A = qp["A"].toarray() if sp.issparse(qp["A"]) else np.asarray(qp["A"], float)
    l = np.asarray(qp["l"], float); u = np.asarray(qp["u"], float)
    eq = np.isclose(l, u) & np.isfinite(l)
    A_eq = A[eq]; b_eq = l[eq]
    A_in = A[~eq]; l_in = l[~eq]; u_in = u[~eq]
    fu = np.isfinite(u_in); fl = np.isfinite(l_in)
    G = np.vstack([A_in[fu], -A_in[fl]]) if (fu.any() or fl.any()) else np.zeros((0, A.shape[1]))
    h = np.concatenate([u_in[fu], -l_in[fl]])
    P = qp["P"].toarray() if sp.issparse(qp["P"]) else np.asarray(qp["P"], float)
    return P, np.asarray(qp["q"], float), G, h, A_eq, b_eq


def make_daqp_solver(eps, internal, max_iter=2000, reg_levels=(1e-9, 1e-7, 1e-5)):
    """Dense active-set QP (semismooth Newton, no barrier). `eps`/`internal` are
    accepted for a uniform interface but DAQP solves to its (tight) default and
    has no Ruiz-style equilibration, so the `internal` axis is a no-op. Because it
    is an *exact* solver (finds the optimal active set, not an eps-accurate point),
    its iteration count is also insensitive to the tolerance axis — DAQP lines are
    expected to be flat across `eps`.

    DAQP factorises the full KKT system and requires a strictly positive-definite
    Hessian. OCP costs are routinely only positive-*semi*definite (uncosted states
    in a higher-order integrator, zero terminal weight): the joint problem's scaled
    Hessian, for instance, has ~390 of 840 eigenvalues at or just below zero. Under
    variable scaling the floating-point noise on those flat directions turns
    slightly negative, so DAQP's KKT factorisation reports an overdetermined /
    nonconvex working set (exitflag -6) and bails. DAQP's native `eps_prox`
    (proximal-point) path does *not* engage here — the -6 check fires first — so
    the only remedy is a tiny Tikhonov shift `H + r*max|diag H|*I`.

    The shift is applied *surgically and minimally*: a config that solves clean is
    returned untouched (no perturbation of a working, marginal solve), and on
    failure we escalate r through `reg_levels` and stop at the smallest value that
    solves. r only lifts the uncosted/degenerate subspace (the constraints pin the
    physical variables), leaving the objective unchanged to ~8 significant figures.
    Genuinely infeasible configs (exitflag -1) are unaffected by any r and are
    reported as failures, which is correct."""
    import daqp

    def _solve(H, f, Amat, bu, bl, sense):
        x, fval, exitflag, info = daqp.solve(H, f, Amat, bu, bl, sense)
        return dict(x=x, exitflag=int(exitflag), info=info)

    def solve_one_qp(qp, warm_x=None):
        H0 = np.ascontiguousarray(
            qp["P"].toarray() if sp.issparse(qp["P"]) else np.asarray(qp["P"], float))
        Amat = np.ascontiguousarray(qp["A"].toarray() if sp.issparse(qp["A"]) else np.asarray(qp["A"], float))
        f = np.ascontiguousarray(np.asarray(qp["q"], float))
        bu = np.ascontiguousarray(np.asarray(qp["u"], float)); bl = np.ascontiguousarray(np.asarray(qp["l"], float))
        sense = np.zeros(Amat.shape[0], dtype=np.int32)
        dmax = float(np.abs(np.diag(H0)).max()) or 1.0
        res = _solve(H0.copy(), f, Amat, bu, bl, sense)
        for r in reg_levels:                          # escalate only until it solves
            if res["exitflag"] == 1:
                break
            Hr = H0.copy(); Hr[np.diag_indices_from(Hr)] += r * dmax
            res = _solve(np.ascontiguousarray(Hr), f, Amat, bu, bl, sense)
        return res

    return SolverWrapper(
        solve_one_qp=solve_one_qp,
        is_solved=lambda r: r["exitflag"] == 1,
        get_iters=lambda r: int(r["info"]["iterations"]),
        get_status=lambda r: "solved" if r["exitflag"] == 1 else f"daqp_flag={r['exitflag']}",
        get_solution=lambda r: r["x"],
        get_solve_time=lambda r: float(r["info"].get("solve_time", 0.0)),
    )


def make_scs_solver(eps, internal, max_iter=100000):
    """SCS — first-order conic solver (PDHG). `internal` toggles SCS's own
    `normalize` (its internal equilibration)."""
    import qpsolvers

    def solve_one_qp(qp, warm_x=None):
        P, q, G, h, A_eq, b_eq = _osqp_to_qpsolvers(qp)
        prob = qpsolvers.Problem(
            sp.csc_matrix(P), q,
            sp.csc_matrix(G) if G.shape[0] else None, h if G.shape[0] else None,
            sp.csc_matrix(A_eq) if A_eq.shape[0] else None, b_eq if A_eq.shape[0] else None)
        return qpsolvers.solve_problem(prob, solver="scs", eps_abs=eps, eps_rel=eps,
                                       normalize=bool(internal), max_iters=max_iter, verbose=False)

    return SolverWrapper(
        solve_one_qp=solve_one_qp,
        is_solved=lambda s: bool(s.found),
        get_iters=lambda s: int(s.extras.get("iter", -1)) if s.extras else -1,
        get_status=lambda s: (s.extras or {}).get("status", "?"),
        get_solution=lambda s: s.x,
        # SCS reports solve_time in MILLISECONDS (unlike OSQP/Clarabel in s) → convert
        get_solve_time=lambda s: float((s.extras or {}).get("solve_time", 0.0)) / 1000.0,
    )


def make_proxqp_solver(eps, internal, max_iter=10000):
    """ProxQP (proxsuite) — primal-dual PROXIMAL augmented-Lagrangian QP solver.
    A distinct algorithm from the barrier interior-points (Clarabel/IPOPT): it
    solves a sequence of proximally-regularised KKT systems. `internal` toggles
    ProxQP's own Ruiz preconditioner (`compute_preconditioner`), the analogue of
    the `internal` equilibration axis for the other solvers — OFF isolates the
    effect of manual scaling. Iteration count is the outer proximal-iteration count
    (`info.iter`)."""
    import qpsolvers

    def solve_one_qp(qp, warm_x=None):
        P, q, G, h, A_eq, b_eq = _osqp_to_qpsolvers(qp)
        prob = qpsolvers.Problem(
            sp.csc_matrix(P), q,
            sp.csc_matrix(G) if G.shape[0] else None, h if G.shape[0] else None,
            sp.csc_matrix(A_eq) if A_eq.shape[0] else None, b_eq if A_eq.shape[0] else None)
        t0 = time.perf_counter()
        s = qpsolvers.solve_problem(prob, solver="proxqp", eps_abs=eps,
                                    compute_preconditioner=bool(internal),
                                    max_iter=max_iter, verbose=False)
        # ProxQP via qpsolvers does not populate info.run_time/solve_time (all 0.0),
        # so record a wall-clock solve time ourselves (setup+solve, excl. our build).
        if s.extras is None:
            s.extras = {}
        s.extras["wall_time"] = time.perf_counter() - t0
        return s

    def _info(s, attr, default):
        info = (s.extras or {}).get("info") if s.extras else None
        return getattr(info, attr, default) if info is not None else default

    return SolverWrapper(
        solve_one_qp=solve_one_qp,
        is_solved=lambda s: bool(s.found),
        get_iters=lambda s: int(_info(s, "iter", -1)),
        # info.status is a proxsuite enum like QPSolverOutput.PROXQP_SOLVED → "solved"
        get_status=lambda s: ("solved" if s.found
                              else str(_info(s, "status", "?")).split(".")[-1].replace("PROXQP_", "").lower()),
        get_solution=lambda s: s.x,
        get_solve_time=lambda s: float((s.extras or {}).get("wall_time", 0.0)),
    )


# ---------------------------------------------------------------------------
# The SQP outer loop
# ---------------------------------------------------------------------------
def _apply_trust_region(qp: Dict[str, Any], prev_z_scaled: np.ndarray,
                         radius: float, n_box: int) -> Dict[str, Any]:
    """Tighten the trailing-N_DEC box bounds to ||z − prev_z||_∞ ≤ radius.

    This works without touching any per-problem build_qp because every lib
    in this repo follows the same QP convention: the last N_DEC rows of A
    are the identity, with bounds living in the last N_DEC entries of l/u.
    Trust region is just an extra box constraint intersected with those.

    Returns a shallow copy of the qp dict with l, u replaced.
    """
    l = qp["l"].copy()
    u = qp["u"].copy()
    l[-n_box:] = np.maximum(l[-n_box:], prev_z_scaled - radius)
    u[-n_box:] = np.minimum(u[-n_box:], prev_z_scaled + radius)
    out = dict(qp)
    out["l"] = l
    out["u"] = u
    return out


def sqp_loop(
    build_qp:            Callable,
    make_initial_guess:  Callable,
    unpack:              Callable,
    solver:              SolverWrapper,
    S_diag:              np.ndarray,
    sqp_iters:           int = 5,
    mixing:              float = 1.0,
    build_qp_kwargs:     Optional[Dict[str, Any]] = None,
    trust_radius:        Optional[float] = None,
    trust_adaptive:      bool = False,
    trust_shrink_factor: float = 0.5,
    trust_grow_factor:   float = 1.5,
    trust_radius_min:    float = 1e-4,
    trust_radius_max:    float = 10.0,
    return_time:         bool = False,
) -> Tuple[int, str, bool]:
    """Generic SQP loop. Returns `(total_inner_iters, status, ok)`, or
    `(total_inner_iters, status, ok, total_solve_time)` when `return_time=True`
    — `total_solve_time` is the sum of the solver's own reported solve time
    across the SQP iterations (excludes the Python-side QP assembly).

    Args:
      build_qp(*state, S_diag, **kwargs) -> qp_dict.  State arity matches the
        tuple returned by `make_initial_guess`. Extra build_qp_kwargs forwarded.
      make_initial_guess() -> tuple of state arrays.
      unpack(z_scaled, S_diag) -> tuple of same shape as the initial guess.
      solver: SolverWrapper.
      S_diag: per-variable scaling diagonal (length matching the QP).
      sqp_iters: number of outer SQP iterations.
      mixing: damping factor in (0, 1].  First iter is always a full step
        regardless of `mixing` — the heuristic warm start is rarely good
        enough to be worth blending with.

    Trust region (∞-norm in scaled coordinates, applied after iter 0):
      trust_radius: initial Δ. `None` disables the TR entirely. Interpreted
        in *scaled* coordinates — so a value of e.g. 0.1 with bound-based
        manual scaling means each variable can move ≤ 10 % of its bound
        magnitude per SQP step.
      trust_adaptive: if True, Δ grows by `trust_grow_factor` on accepted
        steps and shrinks by `trust_shrink_factor` on solver failure.
        Crude — uses solver status as the quality oracle rather than the
        ρ = actual/predicted ratio. Good enough as a first cut; a real
        ρ-update needs a callback evaluating the NLP cost at each iterate.
      trust_radius_{min,max}: clamps for the adaptive update.
    """
    if build_qp_kwargs is None:
        build_qp_kwargs = {}

    state = make_initial_guess()
    z_warm = None
    prev_z_scaled = None
    radius = trust_radius
    n_box = len(S_diag)
    total = 0
    total_time = 0.0
    status = "ok"

    for it in range(sqp_iters):
        if not all(np.isfinite(arr).all() for arr in state):
            status = "non-finite"
            break

        qp = build_qp(*state, S_diag, **build_qp_kwargs)

        # Apply trust region on iter ≥ 1.  Iter 0 uses the unconstrained
        # box bounds — the heuristic warm start may be far from where the
        # QP wants to land and we want the first big jump.
        if radius is not None and prev_z_scaled is not None:
            qp = _apply_trust_region(qp, prev_z_scaled, radius, n_box)

        try:
            res = solver.solve_one_qp(qp, warm_x=z_warm)
        except Exception:
            status = "setup-fail"
            break

        total += solver.get_iters(res)
        total_time += solver.get_solve_time(res)

        if not solver.is_solved(res):
            if trust_adaptive and radius is not None:
                # Solver failed under current Δ → shrink and retry next iter
                # from the same linearisation point. (No state update.)
                radius = max(radius * trust_shrink_factor, trust_radius_min)
                continue
            status = solver.get_status(res)[:14]
            break

        z = solver.get_solution(res)
        if z is None or not np.isfinite(z).all():
            status = "non-finite-x"
            break

        z_warm = z
        prev_z_scaled = z
        new_state = unpack(z, S_diag)

        if it == 0 or mixing >= 1.0:
            state = new_state
        else:
            m = mixing
            state = tuple(m * new + (1 - m) * old
                          for new, old in zip(new_state, state))

        # Grow Δ on successful step.
        if trust_adaptive and radius is not None:
            radius = min(radius * trust_grow_factor, trust_radius_max)

    if return_time:
        return total, status, status == "ok", total_time
    return total, status, status == "ok"
