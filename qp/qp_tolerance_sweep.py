"""
Sweep OSQP convergence tolerance from 1e-4 to 1e-8 for the 2D QP defined in
qp_problem.py. Matrix of 4 configurations:
    manual scaling  : off (S = I)   /  on (S from qp_problem)
    OSQP scaling    : off (scaling=0)  /  on (scaling=10, default Ruiz)
"""

import numpy as np
import osqp
import scipy.sparse as sp
import matplotlib.pyplot as plt

from qp_problem import R, q, x_lo, x_up, S as S_manual


MAX_ITER = 50000
OSQP_INTERNAL_ROUNDS = 10   # default Ruiz iterations when "on"


def build_qp(R_mat, q_vec, lo, up):
    n = R_mat.shape[0]
    return dict(
        P=sp.csc_matrix(R_mat),
        q=q_vec,
        A=sp.eye(n, format="csc"),
        l=lo,
        u=up,
    )


def solve_iters(qp_args, eps, internal):
    opts = dict(
        polish=False,
        scaling=OSQP_INTERNAL_ROUNDS if internal else 0,
        warm_starting=True,
        verbose=False,
    )
    prob = osqp.OSQP()
    prob.setup(**qp_args, eps_abs=eps, eps_rel=eps,
               max_iter=MAX_ITER, check_termination=1, **opts)
    n = qp_args["P"].shape[0]
    m = qp_args["A"].shape[0]
    prob.warm_start(x=np.zeros(n), y=np.zeros(m))
    res = prob.solve()
    return res.info.iter, res.info.status


qp_unscaled = build_qp(R, q, x_lo, x_up)
qp_scaled   = build_qp(S_manual.T @ R @ S_manual,
                       S_manual.T @ q,
                       x_lo / np.diag(S_manual),
                       x_up / np.diag(S_manual))

configs = [
    ("manual=off, internal=off", qp_unscaled, False),
    ("manual=off, internal=on",  qp_unscaled, True),
    ("manual=on,  internal=off", qp_scaled,   False),
    ("manual=on,  internal=on",  qp_scaled,   True),
]

tols = np.logspace(-4, -8, 9)

results = {label: [] for label, *_ in configs}
print(f"{'eps':>8s} | " + " | ".join(f"{lbl:>22s}" for lbl, *_ in configs))
print("-" * (10 + 25 * len(configs)))
for eps in tols:
    row = [f"{eps:.0e}"]
    for lbl, qp_args, internal in configs:
        it, st = solve_iters(qp_args, eps, internal)
        results[lbl].append(it)
        row.append(f"{it:6d} ({st[:13]})")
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
ax.set_xlabel("OSQP eps (abs = rel)")
ax.set_ylabel("OSQP iterations")
ax.set_title("Iterations vs tolerance — 2D QP (OSQP)")
ax.legend(fontsize=9)
ax.grid(alpha=0.3, which="both")
plt.tight_layout()

out = "qp/qp_tolerance_sweep.png"
plt.savefig(out, dpi=130)
print(f"\nSaved {out}")
