"""
Manipulator energy OCP — row × cost × var × internal scaling grid with IPOPT
(direct NLP).

IPOPT formulation differs from the SQP one: row scaling is implemented as
`(X[k+1] − x_next) / row_scale == 0` and cost scaling is a multiplicative
factor on the minimised objective. We decouple the two so we can put the
same 2×2 grid up against OSQP/Clarabel.

Same outer grid as the SQP versions: rows = row=off/on, cols = cost=off/on.
"""

import time

import numpy as np
import casadi as ca
import matplotlib.pyplot as plt

from manipulator_problem import (
    N, T, dt, n_q, nu,
    u_lo, u_up, tau_max, qd_max, q_lim,
    x_lo as x_lo_mech, x_up as x_up_mech,
    x_goal as x_goal_mech,
)
from manipulator_energy_problem import (
    nx, OFF_E,
    E0, E_INIT_GUESS, TORQUE_REG,
    x0,
    dynamics_step,
    stage_cost, terminal_cost,
    row_scale_vec,
)


MAX_ITER       = 5000
COST_SCALE_ON  = 1.0 / float(E0)


def solve_iters(S_x, S_u, row_scale_arr, cost_scale, eps, internal):
    """row_scale_arr is None (no row scaling) or a length-nx ndarray.
    cost_scale is a positive scalar applied multiplicatively to the cost."""
    if S_x is None:
        S_x = np.eye(nx)
    if S_u is None:
        S_u = np.eye(nu)
    x_scale = np.diag(S_x)

    # Row scaling on equality constraints: divide each equality row by
    # row_scale[i] when given. If None, all rows divided by 1.
    if row_scale_arr is None:
        row_div_dyn  = np.ones(nx)
        row_div_term = np.ones(2 * n_q)
    else:
        row_div_dyn  = row_scale_arr
        row_div_term = row_scale_arr[:2 * n_q]

    opti = ca.Opti()
    X_s = opti.variable(nx, N + 1)
    U_s = opti.variable(nu, N)
    X = ca.DM(S_x) @ X_s
    U = ca.DM(S_u) @ U_s

    # Initial state equality (no row scaling here — it's an equality on
    # decision variables, not a residual)
    opti.subject_to(X[:, 0] / x_scale == x0 / x_scale)
    # Terminal mechanical equality with row scaling
    opti.subject_to(X[:2 * n_q, N] / row_div_term == x_goal_mech / row_div_term)

    # cost_mode="l2" to match the OSQP/Clarabel SQP sweeps (same objective on
    # all three solvers): terminal cost = ((E0 - E_N)/E0)^2.
    cost = cost_scale * (terminal_cost(X[:, N], cost_mode="l2"))
    for k in range(N):
        x_next = dynamics_step(X[:, k], U[:, k], dt)
        opti.subject_to((X[:, k + 1] - x_next) / row_div_dyn == 0)
        cost += cost_scale * stage_cost(X[:, k], U[:, k])
    opti.minimize(cost)

    for k in range(N + 1):
        opti.subject_to(opti.bounded(
            x_lo_mech / x_scale[:2 * n_q],
            X[:2 * n_q, k] / x_scale[:2 * n_q],
            x_up_mech / x_scale[:2 * n_q]))
    for k in range(N):
        opti.subject_to(opti.bounded(u_lo / np.diag(S_u), U[:, k] / np.diag(S_u), u_up / np.diag(S_u)))

    x_guess = np.zeros((nx, N + 1))
    x0_mech = x0[:2 * n_q]
    for k in range(N + 1):
        x_guess[:2 * n_q, k] = x0_mech + (x_goal_mech - x0_mech) * k / N
    x_guess[OFF_E, :] = E_INIT_GUESS
    S_x_inv = np.diag(1.0 / np.diag(S_x))
    opti.set_initial(X_s, S_x_inv @ x_guess)
    opti.set_initial(U_s, np.zeros((nu, N)))

    opts = {
        "nlp_scaling_method": "gradient-based" if internal else "none",
        "print_level": 0, "sb": "yes",
        "tol": eps, "max_iter": MAX_ITER,
    }
    opti.solver("ipopt", {"print_time": False}, opts)
    try:
        t0 = time.perf_counter()
        sol = opti.solve()
        rt = time.perf_counter() - t0
        st = sol.stats()
        return st["iter_count"], st["return_status"], rt
    except Exception:
        st = opti.stats()
        return st.get("iter_count", -1), st.get("return_status", "failed"), float("nan")


S_x_bd = np.diag(np.concatenate([q_lim, qd_max, [E0]]))
S_u_bd = np.diag(tau_max)

inner_configs = [
    ("var=off, int=off", None,    None,   False),
    ("var=off, int=on ", None,    None,   True),
    ("var=on,  int=off", S_x_bd, S_u_bd, False),
    ("var=on,  int=on ", S_x_bd, S_u_bd, True),
]
row_options  = [("row=off", None), ("row=on", row_scale_vec())]
cost_options = [("cost=off", 1.0), ("cost=on", COST_SCALE_ON)]
tols = np.logspace(-4, -8, 9)

results = {(r, c, v): [] for r, _ in row_options for c, _ in cost_options for v, *_ in inner_configs}
results_t = {(r, c, v): [] for r, _ in row_options for c, _ in cost_options for v, *_ in inner_configs}

print(f"Manipulator energy OCP (IPOPT direct NLP), N={N}, T={T}s, "
      f"E0={E0:.0e}, cost_scale_on={COST_SCALE_ON:.0e} (= 1/E0)")

for r_lbl, rs_vec in row_options:
    for c_lbl, cs_val in cost_options:
        print(f"\n=== {r_lbl}, {c_lbl} ===")
        print(f"{'eps':>8s} | " + " | ".join(f"{lbl:>22s}" for lbl, *_ in inner_configs))
        print("-" * (10 + 25 * len(inner_configs)))
        for eps in tols:
            row = [f"{eps:.0e}"]
            for v_lbl, S_x, S_u, internal in inner_configs:
                it, st, rt = solve_iters(S_x, S_u, rs_vec, cs_val, eps, internal)
                ok = "Solve_Succeeded" in st or "Solved" in st
                results[(r_lbl, c_lbl, v_lbl)].append(float(it) if ok else np.nan)
                results_t[(r_lbl, c_lbl, v_lbl)].append(rt if ok else np.nan)
                row.append(f"{it:5d} (ok)" if ok else f"{'--':>5s} ({st[:13]:>13s})")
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
            ax.set_xlabel("IPOPT tol")
        if j == 0:
            ax.set_ylabel("IPOPT iterations")
        if i == 0 and j == 1:
            ax.legend(fontsize=9, loc="best")
fig.suptitle("Row × cost scaling on manipulator energy OCP (IPOPT direct NLP)", fontsize=13)
plt.tight_layout()
out = "manipulator/manipulator_energy_row_cost_sweep_ipopt.png"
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
        if i == 0 and j == 0:
            ax.invert_xaxis()
        ax.set_title(f"{r_lbl}, {c_lbl}")
        ax.grid(alpha=0.3, which="both")
        if i == 1:
            ax.set_xlabel("IPOPT tol")
        if j == 0:
            ax.set_ylabel("solve wall-time (s)")
        if i == 0 and j == 1:
            ax.legend(fontsize=9, loc="best")
fig.suptitle("Row × cost scaling on manipulator energy OCP (IPOPT direct NLP) — runtime", fontsize=13)
plt.tight_layout()
out_rt = out.replace("_row_cost_sweep_", "_row_cost_runtime_")
plt.savefig(out_rt, dpi=130)
print(f"\nSaved {out_rt}")
