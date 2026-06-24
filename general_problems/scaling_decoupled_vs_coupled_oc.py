"""
OSQP (splitting) vs Clarabel (KKT-solving), iterations vs VARIABLE-RANGE SPREAD, on two
systems side by side:
  left  — DECOUPLED box QP (no coupling): bounds Bᵢ = logspace(0, log10(spread), N),
          cost fixed → both solvers flat (the range doesn't bite without coupling).
  right — COUPLED triple-integrator MPC: partial change of variables x = Dᵅ x̂ (D = bounds)
          drives the spread 1000→1; OSQP tracks the spread, Clarabel stays flat.
The box OSQP curve is the median over a few random seeds (its adaptive-ρ restarts make a
single seed noisy).  Shared y-axis: coupling is what makes splitting blow up.
"""
import os, sys
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
import osqp
import clarabel
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _sqp_common import osqp_to_clarabel, make_scs_solver  # noqa: E402

N, TOL, MAXIT = 40, 1e-6, 300000
EPS, H, CAP = 1e-6, 40, 200000


# ---------- box QP: fixed disparate bounds, partial-scaled like the MPC ----------
DBOX = np.logspace(0, 3, N)              # fixed natural bounds (spread 1000) — NOT changed in construction
def make_box_base(rng, kappa=20.0):
    Qm, _ = np.linalg.qr(rng.standard_normal((N, N)))
    P = (Qm * np.logspace(0, np.log10(kappa), N)) @ Qm.T; P = 0.5 * (P + P.T)
    return P, rng.standard_normal(N)
def scale_box(P, q, alpha):              # x = DBOX^alpha x̂  — same change of variables as the MPC
    S = DBOX ** alpha
    return (P * S[None, :]) * S[:, None], q * S, -DBOX / S, DBOX / S


def osqp_box(P, q, lo, up):
    p = osqp.OSQP()
    p.setup(P=sp.csc_matrix(P), q=q, A=sp.eye(N, format="csc"), l=lo, u=up,
            eps_abs=TOL, eps_rel=TOL, max_iter=MAXIT, scaling=0, polish=False, verbose=False)
    r = p.solve(); return r.info.iter if r.info.status == "solved" else MAXIT


def clar_box(P, q, lo, up):
    Pm, qm, Am, bm, cones = osqp_to_clarabel(dict(P=sp.csc_matrix(P), q=q, A=sp.eye(N, format="csc"), l=lo, u=up))
    st = clarabel.DefaultSettings(); st.verbose = False; st.max_iter = 500
    st.tol_feas = TOL; st.tol_gap_abs = TOL; st.tol_gap_rel = TOL; st.equilibrate_enable = False
    sol = clarabel.DefaultSolver(Pm, qm, Am, bm, cones, st).solve()
    return sol.iterations if str(sol.status).split(".")[-1] in ("Solved", "AlmostSolved") else MAXIT


def scs_box(P, q, lo, up):
    sv = make_scs_solver(TOL, False, max_iter=MAXIT)
    r = sv.solve_one_qp(dict(P=sp.csc_matrix(P), q=q, A=sp.eye(N, format="csc"), l=lo, u=up))
    return sv.get_iters(r) if sv.is_solved(r) else MAXIT


# ---------- coupled MPC ----------
def triple(dt=0.1):
    A = np.array([[1, dt, dt**2/2], [0, 1, dt], [0, 0, 1]]); B = np.array([[dt**3/6], [dt**2/2], [dt]])
    xu = np.array([1.0, 10.0, 100.0])
    return dict(A=A, B=B, nx=3, nu=1, Q=np.diag([1.0, 0, 0]), R=np.diag([1e-6]),
                x_ref=np.array([1.0, 0, 0]), x0=np.zeros(3), x_lo=-xu, x_up=xu,
                u_lo=np.array([-1000.0]), u_up=np.array([1000.0]))


def build(s):
    nx, nu, ns = s["nx"], s["nu"], s["nx"]+s["nu"]; ND = H*ns
    P = sla.block_diag(*[sla.block_diag(s["Q"], s["R"])]*H)
    q = np.tile(np.concatenate([-s["Q"]@s["x_ref"], np.zeros(nu)]), H)
    Ae = np.zeros((H*nx, ND)); b = np.zeros(H*nx)
    for k in range(H):
        rs = k*nx; Ae[rs:rs+nx, k*ns:k*ns+nx] = np.eye(nx); Ae[rs:rs+nx, k*ns+nx:(k+1)*ns] = -s["B"]
        if k == 0:
            b[:nx] = s["A"]@s["x0"]
        else:
            Ae[rs:rs+nx, (k-1)*ns:(k-1)*ns+nx] = -s["A"]
    A = np.vstack([Ae, np.eye(ND)])
    return dict(P=0.5*(P+P.T), q=q, A=A,
                l=np.concatenate([b, np.tile(np.concatenate([s["x_lo"], s["u_lo"]]), H)]),
                u=np.concatenate([b, np.tile(np.concatenate([s["x_up"], s["u_up"]]), H)]), n_dyn=H*nx)


def stage_bound(s):
    return np.concatenate([np.maximum(np.abs(s["x_lo"]), np.abs(s["x_up"])),
                           np.maximum(np.abs(s["u_lo"]), np.abs(s["u_up"]))])


def scale(qp, D):
    nd = qp["n_dyn"]; A = np.array(qp["A"], float); l = np.array(qp["l"], float); u = np.array(qp["u"], float)
    A[:nd] = A[:nd]*D[None, :]; A[nd:] = np.eye(len(D)); l[nd:] = qp["l"][nd:]/D; u[nd:] = qp["u"][nd:]/D
    return dict(P=(qp["P"]*D[None, :])*D[:, None], q=qp["q"]*D, A=A, l=l, u=u, n_dyn=nd)


def osqp_mpc(qp):
    p = osqp.OSQP()
    p.setup(P=sp.csc_matrix(qp["P"]), q=qp["q"], A=sp.csc_matrix(qp["A"]), l=qp["l"], u=qp["u"],
            eps_abs=EPS, eps_rel=EPS, max_iter=CAP, scaling=0, polish=False, verbose=False)
    r = p.solve(); return r.info.iter if r.info.status == "solved" else CAP


def clar_mpc(qp):
    Pm, qm, Am, bm, cones = osqp_to_clarabel(dict(qp, P=sp.csc_matrix(qp["P"]), A=sp.csc_matrix(qp["A"])))
    st = clarabel.DefaultSettings(); st.verbose = False; st.max_iter = 500
    st.tol_feas = EPS; st.tol_gap_abs = EPS; st.tol_gap_rel = EPS; st.equilibrate_enable = False
    sol = clarabel.DefaultSolver(Pm, qm, Am, bm, cones, st).solve()
    return sol.iterations if str(sol.status).split(".")[-1] in ("Solved", "AlmostSolved") else CAP


def scs_mpc(qp):
    sv = make_scs_solver(EPS, False, max_iter=CAP)
    r = sv.solve_one_qp(dict(qp, P=sp.csc_matrix(qp["P"]), A=sp.csc_matrix(qp["A"])))
    return sv.get_iters(r) if sv.is_solved(r) else CAP


ALPHAS = np.linspace(0.0, 1.0, 7)
SPREAD = (DBOX.max() / DBOX.min()) ** (1 - ALPHAS)       # 1000^(1-alpha): 1000 → 1, same as the MPC
# box QP: ONE problem (per seed), partial-scaled x = DBOX^alpha x̂ — identical problem across the x-axis
box_bases = [make_box_base(np.random.default_rng(sd)) for sd in range(7)]
box_o, box_s, box_c = [], [], []
for a in ALPHAS:
    oo, ss, cc = [], [], []
    for P, q in box_bases:
        Ph, qh, lo, up = scale_box(P, q, a)
        oo.append(osqp_box(Ph, qh, lo, up)); ss.append(scs_box(Ph, qh, lo, up)); cc.append(clar_box(Ph, qh, lo, up))
    box_o.append(np.median(oo)); box_s.append(np.median(ss)); box_c.append(np.median(cc))
# coupled MPC (same partial-scaling change of variables)
s = triple(); qp0 = build(s); sb = np.tile(stage_bound(s), H)
mpc_vr, mpc_o, mpc_s, mpc_c = [], [], [], []
for a in ALPHAS:
    D = sb ** a; sc = scale(qp0, D); vr = (sb / D); vr = vr[vr > 0]
    mpc_vr.append(vr.max()/vr.min()); mpc_o.append(osqp_mpc(sc)); mpc_s.append(scs_mpc(sc)); mpc_c.append(clar_mpc(sc))

print(f"{'spread':>9s} | {'box OSQP':>8s} {'box SCS':>7s} {'box Clar':>8s} || "
      f"{'mpc OSQP':>8s} {'mpc SCS':>7s} {'mpc Clar':>8s}")
for i in range(7):
    print(f"{SPREAD[i]:9.1e} | {box_o[i]:8.0f} {box_s[i]:7.0f} {box_c[i]:8.0f} || "
          f"{mpc_o[i]:8d} {mpc_s[i]:7d} {mpc_c[i]:8d}")

fig, (axl, axr) = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
axl.loglog(SPREAD, box_o, "o-", color="C3", label="OSQP")
axl.loglog(SPREAD, box_s, "^-", color="C1", label="SCS")
axl.loglog(SPREAD, box_c, "s--", color="C0", label="Clarabel")
axl.set_title("box QP", fontsize=12)
axr.loglog(mpc_vr, mpc_o, "o-", color="C3", label="OSQP")
axr.loglog(mpc_vr, mpc_s, "^-", color="C1", label="SCS")
axr.loglog(mpc_vr, mpc_c, "s--", color="C0", label="Clarabel")
axr.set_title("triple-integrator MPC", fontsize=12)
for ax in (axl, axr):
    ax.set_xlabel("variable-range spread  (max / min variable bound)")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=10)
axl.set_ylabel("solver iterations")
HERE = os.path.dirname(os.path.abspath(__file__))
sup = fig.suptitle("Splitting vs KKT-solving, iterations vs variable-range spread: coupling is what "
                   "makes the spread bite the splitting solver", fontsize=11)
fig.tight_layout()
out = os.path.join(HERE, "scaling_decoupled_vs_coupled_oc.png")
fig.savefig(out, dpi=140, bbox_inches="tight"); print(f"\nSaved {out}")
# notitle version for the blog (suptitle removed; panel subtitles kept)
sup.set_visible(False); fig.tight_layout()
out2 = os.path.join(HERE, "scaling_decoupled_vs_coupled_oc_notitle.png")
fig.savefig(out2, dpi=140, bbox_inches="tight"); print(f"Saved {out2}")
