"""
Single-step OCP — row × cost × variable × internal scaling grid with IPOPT
(direct NLP — but the OCP is linear, so this is really just a QP).
"""

import time

import numpy as np
import casadi as ca
import matplotlib.pyplot as plt

from ocp_problem import (
    SYSTEM, nx, nu,
    A_dyn, B_dyn,
    Q, R, x_ref, x_lo, x_up, u_lo, u_up, x0,
)


MAX_ITER = 3000
COST_SCALE_ON = 1.0 / float(max(np.abs(x_lo).max(), np.abs(x_up).max()))
ROW_SCALE_ON  = np.maximum(np.abs(x_lo), np.abs(x_up))


def solve_iters(S_x, S_u, row_scale, cost_scale, eps, internal):
    if S_x is None: S_x = np.eye(nx)
    if S_u is None: S_u = np.eye(nu)
    row_div = np.ones(nx) if row_scale is None else np.asarray(row_scale, dtype=float)

    opti = ca.Opti()
    z_s = opti.variable(nx + nu)
    x_next = ca.DM(S_x) @ z_s[:nx]
    u      = ca.DM(S_u) @ z_s[nx:]

    cost = cost_scale * (0.5 * (x_next - x_ref).T @ ca.DM(Q) @ (x_next - x_ref)
                         + 0.5 * u.T @ ca.DM(R) @ u)
    opti.minimize(cost)

    opti.subject_to((x_next - ca.DM(A_dyn) @ x0 - ca.DM(B_dyn) @ u) / row_div == 0)
    opti.subject_to(opti.bounded(x_lo / np.diag(S_x), z_s[:nx], x_up / np.diag(S_x)))
    opti.subject_to(opti.bounded(u_lo / np.diag(S_u), z_s[nx:], u_up / np.diag(S_u)))
    opti.set_initial(z_s, np.zeros(nx + nu))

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


S_x_bd = np.diag(np.abs(x_lo)) if np.all(np.abs(x_lo) > 0) else np.diag(np.maximum(np.abs(x_lo), np.abs(x_up)))
S_u_bd = np.diag(np.abs(u_lo)) if np.all(np.abs(u_lo) > 0) else np.diag(np.maximum(np.abs(u_lo), np.abs(u_up)))

inner_configs = [
    ("var=off, int=off", None,    None,   False),
    ("var=off, int=on ", None,    None,   True),
    ("var=on,  int=off", S_x_bd, S_u_bd, False),
    ("var=on,  int=on ", S_x_bd, S_u_bd, True),
]
row_options  = [("row=off", None), ("row=on", ROW_SCALE_ON)]
cost_options = [("cost=off", 1.0), ("cost=on", COST_SCALE_ON)]
tols = np.logspace(-4, -8, 9)
results = {(r, c, v): [] for r, _ in row_options for c, _ in cost_options for v, *_ in inner_configs}
results_t = {(r, c, v): [] for r, _ in row_options for c, _ in cost_options for v, *_ in inner_configs}

print(f"OCP ({SYSTEM!r}, nx={nx}, nu={nu}) IPOPT direct, "
      f"cost_scale_on={COST_SCALE_ON:.2e}, row_scale_on max={ROW_SCALE_ON.max():.1f}")

for r_lbl, rs_vec in row_options:
    for c_lbl, cs_val in cost_options:
        print(f"\n=== {r_lbl}, {c_lbl} ===")
        print(f"{'eps':>8s} | " + " | ".join(f"{lbl:>22s}" for lbl, *_ in inner_configs))
        print("-" * (10 + 25 * len(inner_configs)))
        for eps in tols:
            row = [f"{eps:.0e}"]
            for v_lbl, S_x, S_u, internal in inner_configs:
                it, st, rt = solve_iters(S_x, S_u, rs_vec, cs_val, eps, internal)
                ok = "Solve_Succeeded" in st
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
        if i == 0 and j == 0: ax.invert_xaxis()
        ax.set_title(f"{r_lbl}, {c_lbl}")
        ax.grid(alpha=0.3, which="both")
        if i == 1: ax.set_xlabel("IPOPT tol")
        if j == 0: ax.set_ylabel("IPOPT iterations")
        if i == 0 and j == 1: ax.legend(fontsize=9, loc="best")
fig.suptitle(f"Row × cost scaling on single-step OCP ({SYSTEM}, IPOPT)", fontsize=13)
plt.tight_layout()
out = "ocp/ocp_row_cost_sweep_ipopt.png"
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
        if i == 1: ax.set_xlabel("IPOPT tol")
        if j == 0: ax.set_ylabel("solve wall-time (s)")
        if i == 0 and j == 1: ax.legend(fontsize=9, loc="best")
fig.suptitle(f"Row × cost scaling on single-step OCP ({SYSTEM}, IPOPT) — runtime", fontsize=13)
plt.tight_layout()
out_rt = out.replace("_row_cost_sweep_", "_row_cost_runtime_")
plt.savefig(out_rt, dpi=130)
print(f"\nSaved {out_rt}")
