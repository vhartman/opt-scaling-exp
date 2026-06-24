"""
Sweep IPOPT convergence tolerance from 1e-4 to 1e-8 for the 2D QP defined in
qp_problem.py. Matrix of 4 configurations:
    manual scaling  : off (S = I)   /  on (S from qp_problem)
    IPOPT scaling   : off ('none')  /  on ('gradient-based')
"""

import numpy as np
import casadi as ca
import matplotlib.pyplot as plt

from qp_problem import R, q, x_lo, x_up, S as S_manual


MAX_ITER = 5000


def solve_iters(R_, q_, lo, up, eps, internal):
    n = R_.shape[0]
    opti = ca.Opti()
    x = opti.variable(n)
    cost = 0.5 * ca.mtimes([x.T, ca.DM(R_), x]) + ca.dot(ca.DM(q_), x)
    opti.minimize(cost)
    opti.subject_to(opti.bounded(lo, x, up))
    opti.set_initial(x, np.zeros(n))

    opts = {
        "nlp_scaling_method": "gradient-based" if internal else "none",
        "print_level": 0,
        "sb": "yes",
        "tol": eps,
        "max_iter": MAX_ITER,
    }
    opti.solver("ipopt", {"print_time": False}, opts)
    sol = opti.solve()
    return sol.stats()["iter_count"], sol.stats()["return_status"]


# Two formulations
R_unscaled, q_unscaled, lo_unscaled, up_unscaled = R, q, x_lo, x_up
R_scaled = S_manual.T @ R @ S_manual
q_scaled = S_manual.T @ q
lo_scaled = x_lo / np.diag(S_manual)
up_scaled = x_up / np.diag(S_manual)

configs = [
    ("manual=off, internal=off", R_unscaled, q_unscaled, lo_unscaled, up_unscaled, False),
    ("manual=off, internal=on",  R_unscaled, q_unscaled, lo_unscaled, up_unscaled, True),
    ("manual=on,  internal=off", R_scaled,   q_scaled,   lo_scaled,   up_scaled,   False),
    ("manual=on,  internal=on",  R_scaled,   q_scaled,   lo_scaled,   up_scaled,   True),
]

tols = np.logspace(-4, -8, 9)

results = {label: [] for label, *_ in configs}
print(f"{'eps':>8s} | " + " | ".join(f"{lbl:>22s}" for lbl, *_ in configs))
print("-" * (10 + 25 * len(configs)))
for eps in tols:
    row = [f"{eps:.0e}"]
    for lbl, Rm, qv, lo, up, internal in configs:
        it, st = solve_iters(Rm, qv, lo, up, eps, internal)
        results[lbl].append(it)
        row.append(f"{it:5d} ({st[:14]})")
    print(f"{row[0]:>8s} | " + " | ".join(f"{r:>22s}" for r in row[1:]))


fig, ax = plt.subplots(figsize=(8, 5.5))
styles = {
    "manual=off, internal=off": ("ro-",  "manual=off, internal=off"),
    "manual=off, internal=on":  ("r^--", "manual=off, internal=on"),
    "manual=on,  internal=off": ("bs-",  "manual=on,  internal=off"),
    "manual=on,  internal=on":  ("bv--", "manual=on,  internal=on"),
}
for lbl, *_ in configs:
    style, legend = styles[lbl]
    ax.loglog(tols, results[lbl], style, label=legend, markersize=7)
ax.invert_xaxis()
ax.set_xlabel("IPOPT tol")
ax.set_ylabel("IPOPT iterations")
ax.set_title("Iterations vs tolerance — 2D QP (IPOPT)")
ax.legend(fontsize=9)
ax.grid(alpha=0.3, which="both")
plt.tight_layout()

out = "qp/qp_tolerance_sweep_ipopt.png"
plt.savefig(out, dpi=130)
print(f"\nSaved {out}")
