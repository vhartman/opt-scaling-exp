"""
Sweep Clarabel convergence tolerance from 1e-4 to 1e-8 for the 2D QP defined
in qp_problem.py. Matrix of 4 configurations:
    manual scaling    : off (S = I)   /  on (S from qp_problem)
    Clarabel scaling  : off (equilibrate_enable=False)  /  on (=True)
"""

import numpy as np
import scipy.sparse as sp
import clarabel
import matplotlib.pyplot as plt

from qp_problem import R, q, x_lo, x_up, S as S_manual


MAX_ITER = 500


def build_qp(S_mat):
    Sdiag = np.diag(S_mat)
    P_s = S_mat.T @ R @ S_mat
    q_s = S_mat.T @ q
    l_s = x_lo / Sdiag
    u_s = x_up / Sdiag

    n = R.shape[0]
    I = sp.eye(n, format="csc")
    A_full = sp.vstack([-I, I], format="csc")
    b_full = np.concatenate([-l_s, u_s])
    cones = [clarabel.NonnegativeConeT(n), clarabel.NonnegativeConeT(n)]
    return sp.csc_matrix(P_s), q_s, A_full, b_full, cones


def solve_iters(P, q_vec, A, b, cones, eps, internal):
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = MAX_ITER
    settings.tol_feas = eps
    settings.tol_gap_abs = eps
    settings.tol_gap_rel = eps
    settings.equilibrate_enable = internal
    solver = clarabel.DefaultSolver(P, q_vec, A, b, cones, settings)
    sol = solver.solve()
    return sol.iterations, str(sol.status).split(".")[-1]


I = np.eye(R.shape[0])
P_u, q_u, A_u, b_u, c_u = build_qp(I)
P_s, q_s, A_s, b_s, c_s = build_qp(S_manual)

configs = [
    ("manual=off, internal=off", P_u, q_u, A_u, b_u, c_u, False),
    ("manual=off, internal=on",  P_u, q_u, A_u, b_u, c_u, True),
    ("manual=on,  internal=off", P_s, q_s, A_s, b_s, c_s, False),
    ("manual=on,  internal=on",  P_s, q_s, A_s, b_s, c_s, True),
]

tols = np.logspace(-4, -8, 9)

results = {label: [] for label, *_ in configs}
print(f"{'eps':>8s} | " + " | ".join(f"{lbl:>22s}" for lbl, *_ in configs))
print("-" * (10 + 25 * len(configs)))
for eps in tols:
    row = [f"{eps:.0e}"]
    for lbl, P, qv, A, b, cs, internal in configs:
        it, st = solve_iters(P, qv, A, b, cs, eps, internal)
        results[lbl].append(it)
        row.append(f"{it:5d} ({st[:14]})")
    print(f"{row[0]:>8s} | " + " | ".join(f"{r:>22s}" for r in row[1:]))


fig, ax = plt.subplots(figsize=(8, 5.5))
styles = {
    "manual=off, internal=off": "ro-",
    "manual=off, internal=on":  "r^--",
    "manual=on,  internal=off": "bs-",
    "manual=on,  internal=on":  "bv--",
}
for lbl, *_ in configs:
    ax.loglog(tols, results[lbl], styles[lbl], label=lbl, markersize=7)
ax.invert_xaxis()
ax.set_xlabel("Clarabel tol (feas = gap_abs = gap_rel)")
ax.set_ylabel("Clarabel iterations")
ax.set_title("Iterations vs tolerance — 2D QP (Clarabel)")
ax.legend(fontsize=9)
ax.grid(alpha=0.3, which="both")
plt.tight_layout()

out = "qp/qp_tolerance_sweep_clarabel.png"
plt.savefig(out, dpi=130)
print(f"\nSaved {out}")
