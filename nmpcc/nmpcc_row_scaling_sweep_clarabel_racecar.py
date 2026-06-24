"""
NMPCC (racecar + racetrack) — row × cost × var × internal scaling
grid with Clarabel/SQP.

2×2 outer grid (row=off/on × cost=off/on); each panel = the 4-config {var,
internal} inner matrix. `row=on` divides each dynamics row (mp then progress
states) by its bound magnitude; `cost=on` multiplies the cost by 1/max(|state
bounds|). Track-constraint rows are left untouched.
"""

import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt

# Force racecar + racetrack defaults before any nmpcc_problem import
sys.argv = [sys.argv[0], "--system", "racecar", "--track", "racetrack"] + sys.argv[1:]

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _sqp_common import make_clarabel_solver, sqp_loop  # noqa: E402

from _nmpcc_sqp_lib import (  # noqa: E402
    H, dt, N_DEC, build_qp, unpack, make_initial_guess,
    x_lo, x_up, u_lo, u_up, p_lo, p_up, up_lo, up_up, SOFT,
    row_scale_vec, COST_SCALE_ON,
)


SYSTEM_LABEL = "racecar+racetrack"
OUT          = "nmpcc/nmpcc_row_cost_sweep_clarabel_racecar.png"
SQP_ITERS    = 5
SQP_MIXING   = 0.5     # damped step — racecar dynamics need globalisation
MAX_ITER     = 500


def sqp_total_iters(S_diag, eps, internal, row_scale, cost_scale):
    solver = make_clarabel_solver(eps, internal, max_iter=MAX_ITER)
    return sqp_loop(
        build_qp=build_qp,
        make_initial_guess=make_initial_guess,
        unpack=unpack,
        solver=solver,
        S_diag=S_diag,
        sqp_iters=SQP_ITERS,
        mixing=SQP_MIXING,
        build_qp_kwargs=dict(row_scale_state=row_scale, cost_scale=cost_scale),
        return_time=True,
    )


stage_scale = np.concatenate([
    np.maximum(np.abs(x_lo),  np.abs(x_up)),
    np.maximum(np.abs(p_lo),  np.abs(p_up)),
    np.maximum(np.abs(u_lo),  np.abs(u_up)),
    np.maximum(np.abs(up_lo), np.abs(up_up)),
])
if SOFT:
    stage_scale = np.concatenate([stage_scale, [1.0]])
S_scaled   = np.tile(stage_scale, H)
S_unscaled = np.ones(N_DEC)

tols = np.logspace(-4, -8, 9)
inner_configs = [
    ("var=off, int=off", S_unscaled, False),
    ("var=off, int=on ", S_unscaled, True),
    ("var=on,  int=off", S_scaled,   False),
    ("var=on,  int=on ", S_scaled,   True),
]
row_options  = [("row=off", None), ("row=on", row_scale_vec())]
cost_options = [("cost=off", 1.0), ("cost=on", COST_SCALE_ON)]

results = {(r, c, v): [] for r, _ in row_options for c, _ in cost_options for v, *_ in inner_configs}
results_t = {(r, c, v): [] for r, _ in row_options for c, _ in cost_options for v, *_ in inner_configs}

print(f"NMPCC {SYSTEM_LABEL}, H={H}, dt={dt}, Clarabel/SQP, {SQP_ITERS} SQP iters, "
      f"mixing={SQP_MIXING}, cost_scale_on={COST_SCALE_ON:.2e}, "
      f"row_scale max={row_scale_vec().max():.1f}")

for r_lbl, rs_vec in row_options:
    for c_lbl, cs_val in cost_options:
        print(f"\n=== {r_lbl}, {c_lbl} ===")
        print(f"{'eps':>8s} | " + " | ".join(f"{lbl:>22s}" for lbl, *_ in inner_configs))
        print("-" * (10 + 25 * len(inner_configs)))
        for eps in tols:
            row = [f"{eps:.0e}"]
            for v_lbl, S_diag, internal in inner_configs:
                it, st, ok, rt = sqp_total_iters(S_diag, eps, internal, rs_vec, cs_val)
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
        if i == 0 and j == 0:
            ax.invert_xaxis()
        ax.set_title(f"{r_lbl}, {c_lbl}")
        ax.grid(alpha=0.3, which="both")
        if i == 1:
            ax.set_xlabel("Clarabel tol")
        if j == 0:
            ax.set_ylabel(f"Total Clarabel iters ({SQP_ITERS} SQP)")
        if i == 0 and j == 1:
            ax.legend(fontsize=9, loc="best")
fig.suptitle(f"Row × cost scaling on NMPCC {SYSTEM_LABEL} (Clarabel/SQP)", fontsize=13)
plt.tight_layout()
plt.savefig(OUT, dpi=130)
print(f"\nSaved {OUT}")


OUT_RT = OUT.replace("_row_cost_sweep_", "_row_cost_runtime_")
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
        if i == 0 and j == 0:
            ax.invert_xaxis()
        ax.set_title(f"{r_lbl}, {c_lbl}")
        ax.grid(alpha=0.3, which="both")
        if i == 1:
            ax.set_xlabel("Clarabel tol")
        if j == 0:
            ax.set_ylabel("solve wall-time (s)")
        if i == 0 and j == 1:
            ax.legend(fontsize=9, loc="best")
fig.suptitle(f"Row × cost scaling on NMPCC {SYSTEM_LABEL} (Clarabel/SQP) — runtime", fontsize=13)
plt.tight_layout()
plt.savefig(OUT_RT, dpi=130)
print(f"\nSaved {OUT_RT}")
