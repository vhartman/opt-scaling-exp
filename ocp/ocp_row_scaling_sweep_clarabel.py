"""
Single-step OCP — row × cost × variable × internal scaling grid with Clarabel.
Same convention as ocp_row_scaling_sweep_osqp.py.
"""

import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
import clarabel
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _sqp_common import osqp_to_clarabel  # noqa: E402

from ocp_problem import (
    SYSTEM, nx, nu,
    A_dyn, B_dyn,
    Q, R, x_ref, x_lo, x_up, u_lo, u_up, x0,
)


MAX_ITER = 500

COST_SCALE_ON = 1.0 / float(max(np.abs(x_lo).max(), np.abs(x_up).max()))
ROW_SCALE_ON  = np.maximum(np.abs(x_lo), np.abs(x_up))


def build_qp(S=None, row_scale=None, cost_scale=1.0):
    nx_ = Q.shape[0]; nu_ = R.shape[0]; nz  = nx_ + nu_
    if S is None: S = np.eye(nz)
    Sdiag = np.diag(S)

    P_phys = cost_scale * sla.block_diag(Q, R)
    q_phys = cost_scale * np.concatenate([-Q @ x_ref, np.zeros(nu_)])
    P = S.T @ P_phys @ S
    q = S.T @ q_phys

    A_eq_phys = np.hstack([np.eye(nx_), -B_dyn])
    b_eq = A_dyn @ x0
    if row_scale is not None:
        rs = np.asarray(row_scale, dtype=float)
        A_eq_phys = A_eq_phys / rs[:, None]
        b_eq = b_eq / rs
    A_eq = A_eq_phys @ S

    z_lo = np.concatenate([x_lo, u_lo]) / Sdiag
    z_up = np.concatenate([x_up, u_up]) / Sdiag

    A_box = np.eye(nz)
    A_full = np.vstack([A_eq, A_box])
    l_full = np.concatenate([b_eq, z_lo])
    u_full = np.concatenate([b_eq, z_up])

    return dict(P=sp.csc_matrix(P), q=q, A=sp.csc_matrix(A_full),
                l=l_full, u=u_full)


def solve_iters(qp, eps, internal):
    P, q, A, b, cones = osqp_to_clarabel(qp)
    s = clarabel.DefaultSettings()
    s.verbose = False; s.max_iter = MAX_ITER
    s.tol_feas = eps; s.tol_gap_abs = eps; s.tol_gap_rel = eps
    s.equilibrate_enable = internal
    sol = clarabel.DefaultSolver(P, q, A, b, cones, s).solve()
    return sol.iterations, str(sol.status).split(".")[-1], sol.solve_time


S_manual = np.diag(np.concatenate([np.abs(x_lo), np.abs(u_lo)]))
inner_configs = [
    ("var=off, int=off", None,    False),
    ("var=off, int=on ", None,    True),
    ("var=on,  int=off", S_manual, False),
    ("var=on,  int=on ", S_manual, True),
]
row_options  = [("row=off", None), ("row=on", ROW_SCALE_ON)]
cost_options = [("cost=off", 1.0), ("cost=on", COST_SCALE_ON)]
tols = np.logspace(-4, -8, 9)
results = {(r, c, v): [] for r, _ in row_options for c, _ in cost_options for v, *_ in inner_configs}
results_t = {(r, c, v): [] for r, _ in row_options for c, _ in cost_options for v, *_ in inner_configs}

print(f"OCP ({SYSTEM!r}, nx={nx}, nu={nu}), "
      f"cost_scale_on={COST_SCALE_ON:.2e}, row_scale_on max={ROW_SCALE_ON.max():.1f}")

for r_lbl, rs_vec in row_options:
    for c_lbl, cs_val in cost_options:
        print(f"\n=== {r_lbl}, {c_lbl} ===")
        print(f"{'eps':>8s} | " + " | ".join(f"{lbl:>22s}" for lbl, *_ in inner_configs))
        print("-" * (10 + 25 * len(inner_configs)))
        for eps in tols:
            row = [f"{eps:.0e}"]
            for v_lbl, S, internal in inner_configs:
                qp = build_qp(S=S, row_scale=rs_vec, cost_scale=cs_val)
                it, st, rt = solve_iters(qp, eps, internal)
                ok = st in ("Solved", "AlmostSolved")
                results[(r_lbl, c_lbl, v_lbl)].append(float(it) if ok else np.nan)
                results_t[(r_lbl, c_lbl, v_lbl)].append(rt if ok else np.nan)
                row.append(f"{it:6d} (ok)" if ok else f"{'--':>6s} ({st[:13]:>13s})")
            print(f"{row[0]:>8s} | " + " | ".join(f"{r:>22s}" for r in row[1:]))


fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharex=True, sharey=True)
styles = {
    "var=off, int=off": "ro-",
    "var=off, int=on ": "r^--",
    "var=on,  int=off": "bs-",
    "var=on,  int=on ": "bv--",
}
for i, (r_lbl, _) in enumerate(row_options):
    for j, (c_lbl, _) in enumerate(cost_options):
        ax = axes[i, j]
        for v_lbl, *_ in inner_configs:
            vals = np.array(results[(r_lbl, c_lbl, v_lbl)], dtype=float)
            ax.loglog(tols, vals, styles[v_lbl], label=v_lbl, markersize=7)
        if i == 0 and j == 0: ax.invert_xaxis()
        ax.set_title(f"{r_lbl}, {c_lbl}")
        ax.grid(alpha=0.3, which="both")
        if i == 1: ax.set_xlabel("Clarabel tol")
        if j == 0: ax.set_ylabel("Clarabel iterations")
        if i == 0 and j == 1: ax.legend(fontsize=9, loc="best")
fig.suptitle(f"Row × cost scaling on single-step OCP ({SYSTEM}, Clarabel)", fontsize=13)
plt.tight_layout()
out = "ocp/ocp_row_cost_sweep_clarabel.png"
plt.savefig(out, dpi=130)
print(f"\nSaved {out}")


fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharex=True, sharey=True)
styles = {
    "var=off, int=off": "ro-",
    "var=off, int=on ": "r^--",
    "var=on,  int=off": "bs-",
    "var=on,  int=on ": "bv--",
}
for i, (r_lbl, _) in enumerate(row_options):
    for j, (c_lbl, _) in enumerate(cost_options):
        ax = axes[i, j]
        for v_lbl, *_ in inner_configs:
            vals = np.array(results_t[(r_lbl, c_lbl, v_lbl)], dtype=float)
            ax.loglog(tols, vals, styles[v_lbl], label=v_lbl, markersize=7)
        if i == 0 and j == 0: ax.invert_xaxis()
        ax.set_title(f"{r_lbl}, {c_lbl}")
        ax.grid(alpha=0.3, which="both")
        if i == 1: ax.set_xlabel("Clarabel tol")
        if j == 0: ax.set_ylabel("solve wall-time (s)")
        if i == 0 and j == 1: ax.legend(fontsize=9, loc="best")
fig.suptitle(f"Row × cost scaling on single-step OCP ({SYSTEM}, Clarabel) — runtime", fontsize=13)
plt.tight_layout()
out_rt = out.replace("_row_cost_sweep_", "_row_cost_runtime_")
plt.savefig(out_rt, dpi=130)
print(f"\nSaved {out_rt}")
