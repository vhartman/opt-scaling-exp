"""
1-D rocket-ascent OCP — row × cost × var × internal scaling grid with IPOPT
(direct NLP).

Row scaling is `(residual) / row_scale == 0` on the dynamics and terminal
equalities; cost scaling is a multiplicative factor on the objective. The cost
is the faithful rocket cost — *linear* min-fuel `(m[0] − m[N]) / m0`, no input
regulariser (that's the whole point of the rocket example). Same 2×2 outer grid
as the OSQP/Clarabel SQP variants.

Two figures: iteration count and (opti.solve-only) solve time.
"""

import time

import numpy as np
import casadi as ca
import matplotlib.pyplot as plt

from rocket_problem import (
    N, T, dt, nx, nu,
    dynamics_step,
    x0, m0, yT, u_max,
    x_lo, x_up, u_lo, u_up,
)


MAX_ITER      = 3000
ROW_SCALE_ON  = np.maximum(np.abs(x_lo), np.abs(x_up))
COST_SCALE_ON = 1.0 / float(ROW_SCALE_ON.max())
M_INIT_GUESS  = 1.0e5   # bad-on-purpose mass guess (true m0 = 5e5)


def solve_iters(S_x, S_u, row_scale_arr, cost_scale, eps, internal):
    if S_x is None: S_x = np.eye(nx)
    if S_u is None: S_u = np.eye(nu)

    if row_scale_arr is None:
        row_div_dyn  = np.ones(nx)
        row_div_term = 1.0
    else:
        row_div_dyn  = row_scale_arr
        row_div_term = row_scale_arr[0]      # terminal is on y = X[0]

    opti = ca.Opti()
    X_s = opti.variable(nx, N + 1)
    U_s = opti.variable(nu, N)
    X = ca.DM(S_x) @ X_s
    U = ca.DM(S_u) @ U_s

    opti.subject_to(X[:, 0] == x0)
    opti.subject_to((X[0, N] - yT) / row_div_term == 0)

    cost = cost_scale * (x0[2] - X[2, N]) / m0     # linear min-fuel
    for k in range(N):
        x_next = dynamics_step(X[:, k], U[:, k], dt)
        opti.subject_to((X[:, k + 1] - x_next) / row_div_dyn == 0)
    opti.minimize(cost)

    for k in range(N + 1):
        opti.subject_to(opti.bounded(x_lo / np.diag(S_x), X_s[:, k], x_up / np.diag(S_x)))
    for k in range(N):
        opti.subject_to(opti.bounded(u_lo / np.diag(S_u), U_s[:, k], u_up / np.diag(S_u)))

    x_guess = np.zeros((nx, N + 1)); x_guess[:, 0] = x0; x_guess[2, :] = M_INIT_GUESS
    opti.set_initial(X_s, np.diag(1.0 / np.diag(S_x)) @ x_guess)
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


S_x_bd = np.diag(ROW_SCALE_ON)
S_u_bd = np.diag(np.maximum(np.abs(u_lo), np.abs(u_up)))

inner_configs = [
    ("var=off, int=off", None,    None,   False),
    ("var=off, int=on ", None,    None,   True),
    ("var=on,  int=off", S_x_bd, S_u_bd, False),
    ("var=on,  int=on ", S_x_bd, S_u_bd, True),
]
row_options  = [("row=off", None), ("row=on", ROW_SCALE_ON)]
cost_options = [("cost=off", 1.0), ("cost=on", COST_SCALE_ON)]
tols = np.logspace(-4, -8, 9)

results   = {(r, c, v): [] for r, _ in row_options for c, _ in cost_options for v, *_ in inner_configs}
results_t = {(r, c, v): [] for r, _ in row_options for c, _ in cost_options for v, *_ in inner_configs}

print(f"Rocket IPOPT (direct NLP), N={N}, T={T}s, m0={m0:.1e}, yT={yT:.1e}, "
      f"cost_scale_on={COST_SCALE_ON:.2e}, row_scale max={ROW_SCALE_ON.max():.1e}")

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


styles = {
    "var=off, int=off": "ro-",
    "var=off, int=on ": "r^--",
    "var=on,  int=off": "bs-",
    "var=on,  int=on ": "bv--",
}


def make_grid(data, ylabel, suptitle, out):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharex=True, sharey=True)
    for i, (r_lbl, _) in enumerate(row_options):
        for j, (c_lbl, _) in enumerate(cost_options):
            ax = axes[i, j]
            for v_lbl, *_ in inner_configs:
                vals = np.array(data[(r_lbl, c_lbl, v_lbl)], dtype=float)
                ax.loglog(tols, vals, styles[v_lbl], label=v_lbl, markersize=7)
            if i == 0 and j == 0:
                ax.invert_xaxis()
            ax.set_title(f"{r_lbl}, {c_lbl}")
            ax.grid(alpha=0.3, which="both")
            if i == 1:
                ax.set_xlabel("IPOPT tol")
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 0 and j == 1:
                ax.legend(fontsize=9, loc="best")
    fig.suptitle(suptitle, fontsize=13)
    plt.tight_layout()
    plt.savefig(out, dpi=130)
    print(f"\nSaved {out}")


make_grid(results, "IPOPT iterations",
          "Row × cost scaling on rocket OCP (IPOPT direct NLP)",
          "rocket/rocket_row_cost_sweep_ipopt.png")
make_grid(results_t, "solve wall-time (s)",
          "Row × cost scaling on rocket OCP (IPOPT direct NLP) — runtime",
          "rocket/rocket_row_cost_runtime_ipopt.png")
