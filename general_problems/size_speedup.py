"""
Does the scaling speedup grow with problem size — and does "scale-invariant" make
DAQP the fastest?

If a first-order method's iteration count scales like sqrt(cond), and the MPC
condition number grows with the horizon, the speedup from scaling should *grow*
with problem size. We sweep the MPC horizon H (= number of decision variables) on
the `mpc_problem` system (the hard one: pos bound 1 vs vel bound 100, Q=0 on vel,
R=1e-6) and measure unscaled-vs-scaled behaviour for all five solver classes:
OSQP & SCS (first-order), Clarabel & IPOPT (interior-point), DAQP (dense
active-set), regulating from x0=0 to the setpoint x_ref.

Predictions:
  * OSQP/SCS scaling speedup climbs with size then saturates; Clarabel/IPOPT barely
    move (interior-point is ~scale- and size-robust).
  * DAQP's ITERATION count is ~scale-invariant (speedup ~1) — but it is a DENSE
    active-set solver, so its WALL-CLOCK explodes with size (~O(n^3) factorisation)
    and crosses above the sparse solvers. "Fewer iterations" is not "faster":
    the third panel makes that concrete rather than asserted.

The two expensive/dense solvers (DAQP, IPOPT) are run until a single solve exceeds
TIME_BUDGET, then skipped for larger sizes (logged, not silently truncated).
"""

import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
import osqp
import clarabel
import qpsolvers
import casadi as ca
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "mpc"))
from _sqp_common import (osqp_to_clarabel, make_daqp_solver, make_scs_solver,  # noqa: E402
                         _osqp_to_qpsolvers)
from mpc_problem import (A_dyn, B_dyn, nx, nu, Q, R, x_ref, x_lo, x_up,  # noqa: E402
                         u_lo, u_up, x0)

EPS = 1e-6
TIME_BUDGET = 8.0               # stop running a dense/expensive solver past this
stage_scale = np.concatenate([np.maximum(np.abs(x_lo), np.abs(x_up)),
                              np.maximum(np.abs(u_lo), np.abs(u_up))])


def build(H, scaled):
    ns = nx + nu; ND = H * ns
    S = np.tile(stage_scale, H) if scaled else np.ones(ND)
    P = sla.block_diag(*[sla.block_diag(Q, R)] * H)
    P = (P * S[None, :]) * S[:, None]
    q = np.tile(np.concatenate([-Q @ x_ref, np.zeros(nu)]), H) * S
    Ae = np.zeros((H * nx, ND)); b = np.zeros(H * nx)
    for k in range(H):
        rs = k * nx
        Ae[rs:rs+nx, k*ns:k*ns+nx] = np.eye(nx)
        Ae[rs:rs+nx, k*ns+nx:(k+1)*ns] = -B_dyn
        if k == 0:
            b[:nx] = A_dyn @ x0
        else:
            Ae[rs:rs+nx, (k-1)*ns:(k-1)*ns+nx] = -A_dyn
    Ae = Ae * S[None, :]
    A = sp.vstack([sp.csc_matrix(Ae), sp.eye(ND)], format="csc")
    zl = np.tile(np.concatenate([x_lo, u_lo]), H) / S
    zu = np.tile(np.concatenate([x_up, u_up]), H) / S
    return dict(P=sp.csc_matrix(0.5 * (P + P.T)), q=q, A=A,
                l=np.concatenate([b, zl]), u=np.concatenate([b, zu]))


def _sp_to_dm(M):                               # scipy sparse -> casadi sparse DM (CCS)
    M = sp.csc_matrix(M); M.sort_indices()
    spar = ca.Sparsity(M.shape[0], M.shape[1], M.indptr.tolist(), M.indices.tolist())
    return ca.DM(spar, M.data.tolist())


def osqp_it(qp):
    t = time.perf_counter()
    p = osqp.OSQP()
    p.setup(P=qp["P"], q=qp["q"], A=qp["A"], l=qp["l"], u=qp["u"], eps_abs=EPS,
            eps_rel=EPS, max_iter=300000, scaling=0, polish=False, verbose=False)
    r = p.solve(); dt = time.perf_counter() - t
    ok = r.info.status == "solved"
    return (r.info.iter if ok else np.nan), (dt if ok else np.nan)


def scs_it(qp):
    sv = make_scs_solver(EPS, internal=False)
    t = time.perf_counter()
    s = sv.solve_one_qp(qp); dt = time.perf_counter() - t
    ok = sv.is_solved(s)
    return (sv.get_iters(s) if ok else np.nan), (dt if ok else np.nan)


def proxqp_it(qp):                              # proximal augmented-Lagrangian (sparse)
    P, q, G, h, Ae, be = _osqp_to_qpsolvers(qp)
    prob = qpsolvers.Problem(
        sp.csc_matrix(P), q,
        sp.csc_matrix(G) if G.shape[0] else None, h if G.shape[0] else None,
        sp.csc_matrix(Ae) if Ae.shape[0] else None, be if Ae.shape[0] else None)
    t = time.perf_counter()
    s = qpsolvers.solve_problem(prob, solver="proxqp", eps_abs=EPS, verbose=False,
                                compute_preconditioner=False)   # internal equil. OFF
    dt = time.perf_counter() - t
    ok = bool(s.found)
    return (int(s.extras["info"].iter) if ok else np.nan), (dt if ok else np.nan)


def clar_it(qp):
    t = time.perf_counter()
    P, q, A, b, cones = osqp_to_clarabel(qp)
    s = clarabel.DefaultSettings(); s.verbose = False; s.max_iter = 500
    s.tol_feas = EPS; s.tol_gap_abs = EPS; s.tol_gap_rel = EPS; s.equilibrate_enable = False
    sol = clarabel.DefaultSolver(P, q, A, b, cones, s).solve(); dt = time.perf_counter() - t
    ok = str(sol.status).split(".")[-1] in ("Solved", "AlmostSolved")
    return (sol.iterations if ok else np.nan), (dt if ok else np.nan)


def ipopt_it(qp):
    n = qp["P"].shape[0]
    t = time.perf_counter()
    opti = ca.Opti(); x = opti.variable(n)
    P_dm = _sp_to_dm(qp["P"]); A_dm = _sp_to_dm(qp["A"])
    opti.minimize(0.5 * ca.dot(x, P_dm @ x) + ca.dot(ca.DM(qp["q"]), x))
    opti.subject_to(opti.bounded(ca.DM(qp["l"]), A_dm @ x, ca.DM(qp["u"])))
    opti.set_initial(x, 0.0)
    opti.solver("ipopt", {"print_time": False},
                {"nlp_scaling_method": "none", "print_level": 0, "sb": "yes",
                 "tol": EPS, "max_iter": 3000})
    try:
        sol = opti.solve(); dt = time.perf_counter() - t
        return sol.stats()["iter_count"], dt
    except Exception:
        return np.nan, np.nan


def daqp_it(qp):
    sv = make_daqp_solver(EPS, internal=False)   # surgical reg handles the PSD cost
    t = time.perf_counter()
    r = sv.solve_one_qp(qp); dt = time.perf_counter() - t
    ok = sv.is_solved(r)
    return (sv.get_iters(r) if ok else np.nan), (dt if ok else np.nan)


Hs = [3, 6, 12, 25, 50, 100, 200]
nvars = [H * (nx + nu) for H in Hs]
# (name, fn, class, budget_guarded)
SOLVERS = [("OSQP", osqp_it, "first-order", False),
           ("SCS", scs_it, "first-order", False),
           ("Clarabel", clar_it, "interior-point", False),
           ("ProxQP", proxqp_it, "proximal-AL", False),
           ("IPOPT", ipopt_it, "interior-point", True),
           ("DAQP", daqp_it, "active-set", True)]
import json                                            # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "size_speedup_cache.json")
FORCE = os.environ.get("SIZE_FORCE", "0") == "1"


def _k(s, sc):
    return f"{s}|{sc}"


if not FORCE and os.path.exists(CACHE):                 # re-plot instantly from cached sweep
    cj = json.load(open(CACHE))
    Hs = cj["Hs"]; nvars = cj["nvars"]
    it_data = {(s, sc): [np.nan if v is None else v for v in cj["it"][_k(s, sc)]]
               for s, *_ in SOLVERS for sc in ("unscaled", "scaled")}
    t_data = {(s, sc): [np.nan if v is None else v for v in cj["t"][_k(s, sc)]]
              for s, *_ in SOLVERS for sc in ("unscaled", "scaled")}
    print(f"using cache {CACHE}  (SIZE_FORCE=1 to recompute)")
else:
    it_data = {(s, sc): [] for s, *_ in SOLVERS for sc in ("unscaled", "scaled")}
    t_data = {(s, sc): [] for s, *_ in SOLVERS for sc in ("unscaled", "scaled")}
    alive = {s: True for s, *_ in SOLVERS}
    hdr = f"{'H':>4s} {'#vars':>6s} | " + " | ".join(f"{s+' it(u/s) sp':>22s}" for s, *_ in SOLVERS)
    print(hdr)
    for H in Hs:
        qu, qs = build(H, False), build(H, True)
        cells = []
        for sname, fn, _, guarded in SOLVERS:
            if guarded and not alive[sname]:
                iu = is_ = tu = ts = np.nan
            else:
                iu, tu = fn(qu); is_, ts = fn(qs)
                if guarded and np.nanmax([tu, ts]) > TIME_BUDGET:
                    alive[sname] = False             # this size kept, skip larger ones
            it_data[(sname, "unscaled")].append(iu); it_data[(sname, "scaled")].append(is_)
            t_data[(sname, "unscaled")].append(tu); t_data[(sname, "scaled")].append(ts)
            sp_ = iu / is_ if (is_ and np.isfinite(iu) and np.isfinite(is_)) else np.nan
            cells.append(f"{iu:6.0f}/{is_:<6.0f} {sp_:4.1f}x")
        print(f"{H:4d} {H*(nx+nu):6d} | " + " | ".join(cells))
    for s, *_ , guarded in SOLVERS:
        finite = [n for n, v in zip(nvars, it_data[(s, "scaled")]) if np.isfinite(v)]
        if guarded and finite and len(finite) < len(nvars):
            print(f"\n[note] {s} skipped beyond {max(finite)} vars "
                  f"(single solve exceeded {TIME_BUDGET:.0f}s).")
    _enc = lambda d: {_k(s, sc): [None if not np.isfinite(v) else float(v) for v in d[(s, sc)]]
                      for s, *_ in SOLVERS for sc in ("unscaled", "scaled")}
    json.dump({"Hs": Hs, "nvars": nvars, "it": _enc(it_data), "t": _enc(t_data)}, open(CACHE, "w"))
    print(f"cached → {CACHE}")


col = {"OSQP": "C3", "SCS": "C1", "Clarabel": "C0", "ProxQP": "C6", "IPOPT": "C2", "DAQP": "C4"}


def draw_iters(ax):
    for s, *_ in SOLVERS:
        ax.loglog(nvars, it_data[(s, "unscaled")], "o-",  color=col[s], label=f"{s} unscaled")
        ax.loglog(nvars, it_data[(s, "scaled")],   "s--", color=col[s], alpha=0.55, label=f"{s} scaled")
    ax.set_xlabel("# decision variables (MPC horizon)"); ax.set_ylabel("iterations")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7, ncol=2)


def draw_speedup(ax):
    for s, *_ in SOLVERS:
        sp_ = np.array(it_data[(s, "unscaled")]) / np.array(it_data[(s, "scaled")])
        ax.semilogx(nvars, sp_, "o-", color=col[s], label=s)
    ax.axhline(1.0, color="k", ls=":", alpha=0.5)
    ax.set_xlabel("# decision variables (MPC horizon)")
    ax.set_ylabel("scaling speedup  (unscaled / scaled)")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)


def draw_wall(ax):
    for s, *_ in SOLVERS:
        ax.loglog(nvars, t_data[(s, "unscaled")], "o-",  color=col[s], alpha=0.45, label=f"{s} unscaled")
        ax.loglog(nvars, t_data[(s, "scaled")],   "s--", color=col[s], label=f"{s} scaled")
    ax.set_xlabel("# decision variables (MPC horizon)"); ax.set_ylabel("wall-clock solve time [s]")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7, ncol=2)


PANELS = {
    "iters":   (draw_iters,   "Iterations vs problem size"),
    "speedup": (draw_speedup, "Scaling speedup vs size:\nfirst-order grows, IPM & active-set flat"),
    "wall":    (draw_wall,    "Wall-clock vs size (unscaled & scaled):\n"
                              "dense active-set (DAQP) blows up; sparse solvers stay cheap"),
}


def plot(keys, titles, outname):
    fig, axes = plt.subplots(1, len(keys), figsize=(6.7 * len(keys), 5.8), squeeze=False)
    for ax, key in zip(axes[0], keys):
        drawer, title = PANELS[key]
        drawer(ax)
        if titles:
            ax.set_title(title)
    if titles:
        fig.suptitle("Scaling speedup grows with size for first-order; DAQP is scale-invariant in "
                     "ITERATIONS but dense, so it loses on WALL-CLOCK as the problem grows", fontsize=12)
    fig.tight_layout()
    out = os.path.join(HERE, outname)
    fig.savefig(out, dpi=130); print(f"Saved {out}")
    plt.close(fig)


plot(["iters", "speedup", "wall"], True, "size_speedup.png")               # original (all 3, titled)
plot(["iters", "wall"], False, "size_speedup_notitle.png")                  # iterations + wall-clock, no titles
