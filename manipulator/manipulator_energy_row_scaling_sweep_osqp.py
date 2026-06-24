"""
Manipulator energy OCP — full row + cost + variable + internal scaling grid
with OSQP/SQP.

Four scaling axes:
    var  : column scaling of A (S_diag)
    row  : row scaling of A on the dynamics + terminal-equality rows
    cost : multiplicative scaling of the cost (both P and q by the same constant)
    int  : OSQP's internal Ruiz equilibration

Plot layout (2×2 subplots = the {row, cost} grid, each subplot = the 4-config
{var, internal} inner matrix):

    row=off, cost=off  |  row=off, cost=on
    -------------------+-------------------
    row=on,  cost=off  |  row=on,  cost=on

`cost=on` uses `cost_scale = E0`, picked so the gradient on E[N] in the L2 cost
mode is order 1 in physical units after both row and column scaling (see notes
at the bottom of the script).
"""

import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _sqp_common import make_osqp_solver, sqp_loop  # noqa: E402

from _energy_sqp_lib import (
    N, dt, build_qp, unpack, make_initial_guess,
    manual_S_diag, unscaled_S_diag, E0,
    row_scale_vec,
)


SQP_ITERS  = 5
SQP_MIXING = 0.5
MAX_ITER   = 50000
COST_MODE  = "l2"
COST_SCALE_ON = 1.0 / float(E0)     # multiplier when cost=on


def sqp_total_iters(S_diag, eps, internal, row_scale, cost_scale):
    solver = make_osqp_solver(eps, internal, max_iter=MAX_ITER)
    return sqp_loop(
        build_qp=build_qp,
        make_initial_guess=make_initial_guess,
        unpack=unpack,
        solver=solver,
        S_diag=S_diag,
        sqp_iters=SQP_ITERS,
        mixing=SQP_MIXING,
        build_qp_kwargs=dict(
            cost_mode=COST_MODE,
            row_scale_state=row_scale,
            cost_scale=cost_scale,
        ),
        return_time=True,
    )


tols = np.logspace(-4, -8, 9)

# Inner 4-config matrix (var × internal).
inner_configs = [
    ("var=off, int=off", unscaled_S_diag(), False),
    ("var=off, int=on ", unscaled_S_diag(), True),
    ("var=on,  int=off", manual_S_diag(),   False),
    ("var=on,  int=on ", manual_S_diag(),   True),
]

# Outer 2×2 grid: row × cost.
row_options  = [("row=off", None),                  ("row=on",  row_scale_vec())]
cost_options = [("cost=off", 1.0),                  ("cost=on", COST_SCALE_ON)]

results = {}
for r_lbl, _ in row_options:
    for c_lbl, _ in cost_options:
        for v_lbl, *_ in inner_configs:
            results[(r_lbl, c_lbl, v_lbl)] = []

results_t = {}
for r_lbl, _ in row_options:
    for c_lbl, _ in cost_options:
        for v_lbl, *_ in inner_configs:
            results_t[(r_lbl, c_lbl, v_lbl)] = []

print(f"Manipulator energy SQP+OSQP, N={N}, dt={dt}, E0={E0:.0e}, "
      f"{SQP_ITERS} SQP iters, mixing={SQP_MIXING}, cost_mode={COST_MODE!r}, "
      f"cost_scale_on={COST_SCALE_ON:.0e} (= 1/E0)")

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


# --- Plot: 2×2 subplots ---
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
            ax.set_xlabel("OSQP eps (abs = rel)")
        if j == 0:
            ax.set_ylabel(f"Total OSQP iters ({SQP_ITERS} SQP)")
        if i == 0 and j == 1:
            ax.legend(fontsize=9, loc="best")
fig.suptitle(
    f"Row × cost scaling on manipulator energy OCP (OSQP/SQP, cost_mode={COST_MODE!r})",
    fontsize=13,
)
plt.tight_layout()
out = "manipulator/manipulator_energy_row_cost_sweep_osqp.png"
plt.savefig(out, dpi=130)
print(f"\nSaved {out}")


# --- Plot: 2×2 subplots (runtime) ---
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
            ax.set_xlabel("OSQP eps (abs = rel)")
        if j == 0:
            ax.set_ylabel("solve wall-time (s)")
        if i == 0 and j == 1:
            ax.legend(fontsize=9, loc="best")
fig.suptitle(
    f"Row × cost scaling on manipulator energy OCP (OSQP/SQP, cost_mode={COST_MODE!r}) — runtime",
    fontsize=13,
)
plt.tight_layout()
out_rt = out.replace("_row_cost_sweep_", "_row_cost_runtime_")
plt.savefig(out_rt, dpi=130)
print(f"\nSaved {out_rt}")


# ---------------------------------------------------------------------------
# Why cost_scale = E0?
# ---------------------------------------------------------------------------
# In L2 cost mode the per-stage cost coefficients in physical units are
#     q[E_N] = -2/E0,   P[E_N, E_N] = 2/E0²
# (tiny — both go to zero as E0 grows).  Row scaling divides the dynamics
# rows by E0, which makes the constraint residuals order 1 but doesn't touch
# the cost — so OSQP sees an order-1 feasibility test against a near-zero
# objective gradient and returns dual_infeasible (false unbounded
# certificate).  Multiplying the cost by E0 rebalances:
#     q' = E0 · (-2/E0) = -2,    P' = E0 · (2/E0²) = 2/E0
# Now the cost gradient is order 1, comparable to the row-scaled constraint
# rows.  (`sqrt(E0)` would land the gradient at order 1/sqrt(E0); for the
# linear-cost mode you'd want different constants — try those if you want
# the full picture.)
