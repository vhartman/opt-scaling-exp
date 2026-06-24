"""
NMPCC (joint_jerk_masspoint + joint_traj) — row × cost × var × internal scaling
grid with IPOPT (direct NLP).

Row scaling divides the dynamics equalities by the per-state bound magnitude
(`(X[:, k+1] − f(·)) / row_div_x == 0`, likewise for the progress states);
cost scaling multiplies the objective. Track inequalities and the initial-state
equalities are left untouched. Same 2×2 outer grid as the SQP variants.
"""

import sys
import time
import numpy as np
import casadi as ca
import matplotlib.pyplot as plt

sys.argv = [sys.argv[0], "--system", "joint_jerk_masspoint", "--track", "joint_traj"] + sys.argv[1:]

from nmpcc_problem import (  # noqa: E402
    SYSTEM, TRACK, H, dt,
    dynamics_step, progress_step,
    nx_mp, nu_mp, nx_p, nu_p, n_pos,
    ref_path, ref_tangent,
    q_lag, q_cont, q_progress, r_u, r_up,
    track_width, track_constraints_mode,
    track_constraint_linear_weight, track_constraint_quadratic_weight,
    x_lo, x_up, u_lo, u_up, p_lo, p_up, up_lo, up_up,
    x0_mp, x0_p,
)


SYSTEM_LABEL = "joint_jerk_masspoint+joint_traj"
OUT          = "nmpcc/nmpcc_row_cost_sweep_ipopt_joint.png"
MAX_ITER     = 3000

u_max_vec  = np.maximum(np.abs(u_lo),  np.abs(u_up)).reshape(-1, 1)
up_max_vec = np.maximum(np.abs(up_lo), np.abs(up_up)).reshape(-1, 1)

ROW_SCALE_X   = np.maximum(np.abs(x_lo), np.abs(x_up))
ROW_SCALE_P   = np.maximum(np.abs(p_lo), np.abs(p_up))
COST_SCALE_ON = 1.0 / float(max(ROW_SCALE_X.max(), ROW_SCALE_P.max()))


def solve_iters(S_x, S_u, S_p, S_up, row_scale, cost_scale, eps, internal):
    if S_x  is None: S_x  = np.eye(nx_mp)
    if S_u  is None: S_u  = np.eye(nu_mp)
    if S_p  is None: S_p  = np.eye(nx_p)
    if S_up is None: S_up = np.eye(nu_p)

    if row_scale:
        row_div_x = ROW_SCALE_X.reshape(-1, 1)
        row_div_p = ROW_SCALE_P.reshape(-1, 1)
    else:
        row_div_x = np.ones((nx_mp, 1))
        row_div_p = np.ones((nx_p, 1))

    opti = ca.Opti()
    X_s  = opti.variable(nx_mp, H + 1)
    U_s  = opti.variable(nu_mp, H)
    P_s  = opti.variable(nx_p,  H + 1)
    Up_s = opti.variable(nu_p,  H)
    Slack = opti.variable(1, H) if track_constraints_mode == "soft" else None

    X  = ca.DM(S_x)  @ X_s
    U  = ca.DM(S_u)  @ U_s
    P  = ca.DM(S_p)  @ P_s
    Up = ca.DM(S_up) @ Up_s

    opti.subject_to(X[:, 0] == x0_mp)
    opti.subject_to(P[:, 0] == x0_p)

    cost = 0
    for k in range(H):
        opti.subject_to((X[:, k+1] - dynamics_step(X[:, k], U[:, k], dt)) / row_div_x == 0)
        opti.subject_to((P[:, k+1] - progress_step(P[:, k], Up[:, k], dt)) / row_div_p == 0)

        theta   = P[0, k+1]
        x_pos   = X[:n_pos, k+1]
        err     = x_pos - ref_path(theta)
        tangent = ref_tangent(theta)
        e_lag   = ca.dot(tangent, err)
        e_perp_vec = err - e_lag * tangent

        cost += q_lag  * e_lag ** 2
        cost += q_cont * ca.sumsqr(e_perp_vec)
        cost -= q_progress * P[1, k+1]
        cost += r_u  * ca.sumsqr(U[:, k]  / u_max_vec)
        cost += r_up * ca.sumsqr(Up[:, k] / up_max_vec)

        if track_constraints_mode == "soft":
            s_k = Slack[0, k]
            opti.subject_to(s_k >= 0)
            opti.subject_to(ca.sumsqr(err) <= track_width**2 + s_k)
            cost += track_constraint_linear_weight    * s_k
            cost += track_constraint_quadratic_weight * s_k**2
        else:
            opti.subject_to(ca.sumsqr(err) <= track_width**2)

    opti.minimize(cost_scale * cost)

    for k in range(1, H + 1):
        opti.subject_to(opti.bounded(x_lo / np.diag(S_x), X_s[:, k], x_up / np.diag(S_x)))
        opti.subject_to(opti.bounded(p_lo / np.diag(S_p), P_s[:, k], p_up / np.diag(S_p)))
    for k in range(H):
        opti.subject_to(opti.bounded(u_lo / np.diag(S_u),   U_s[:, k],  u_up / np.diag(S_u)))
        opti.subject_to(opti.bounded(up_lo / np.diag(S_up), Up_s[:, k], up_up / np.diag(S_up)))

    S_x_inv = np.diag(1.0 / np.diag(S_x))
    S_p_inv = np.diag(1.0 / np.diag(S_p))
    x0_scaled = (S_x_inv @ x0_mp)[:, None]
    p0_scaled = (S_p_inv @ x0_p )[:, None]
    opti.set_initial(X_s,  np.tile(x0_scaled, (1, H + 1)))
    opti.set_initial(P_s,  np.tile(p0_scaled, (1, H + 1)))
    opti.set_initial(U_s,  np.zeros((nu_mp, H)))
    opti.set_initial(Up_s, np.zeros((nu_p,  H)))
    if Slack is not None:
        opti.set_initial(Slack, np.zeros((1, H)))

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


S_x_bd  = np.diag(ROW_SCALE_X)
S_u_bd  = np.diag(np.maximum(np.abs(u_lo),  np.abs(u_up)))
S_p_bd  = np.diag(ROW_SCALE_P)
S_up_bd = np.diag(np.maximum(np.abs(up_lo), np.abs(up_up)))

inner_configs = [
    ("var=off, int=off", None,    None,    None,    None,    False),
    ("var=off, int=on ", None,    None,    None,    None,    True),
    ("var=on,  int=off", S_x_bd, S_u_bd, S_p_bd, S_up_bd, False),
    ("var=on,  int=on ", S_x_bd, S_u_bd, S_p_bd, S_up_bd, True),
]
row_options  = [("row=off", False), ("row=on", True)]
cost_options = [("cost=off", 1.0), ("cost=on", COST_SCALE_ON)]
tols = np.logspace(-4, -8, 9)

results = {(r, c, v): [] for r, _ in row_options for c, _ in cost_options for v, *_ in inner_configs}
results_t = {(r, c, v): [] for r, _ in row_options for c, _ in cost_options for v, *_ in inner_configs}

print(f"NMPCC {SYSTEM_LABEL}, H={H}, dt={dt} (IPOPT direct NLP), "
      f"cost_scale_on={COST_SCALE_ON:.2e}, "
      f"row_scale max={max(ROW_SCALE_X.max(), ROW_SCALE_P.max()):.1f}")

for r_lbl, rs_flag in row_options:
    for c_lbl, cs_val in cost_options:
        print(f"\n=== {r_lbl}, {c_lbl} ===")
        print(f"{'eps':>8s} | " + " | ".join(f"{lbl:>22s}" for lbl, *_ in inner_configs))
        print("-" * (10 + 25 * len(inner_configs)))
        for eps in tols:
            row = [f"{eps:.0e}"]
            for v_lbl, S_x, S_u, S_p, S_up, internal in inner_configs:
                it, st, rt = solve_iters(S_x, S_u, S_p, S_up, rs_flag, cs_val, eps, internal)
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
fig.suptitle(f"Row × cost scaling on NMPCC {SYSTEM_LABEL} (IPOPT direct NLP)", fontsize=13)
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
            ax.set_xlabel("IPOPT tol")
        if j == 0:
            ax.set_ylabel("solve wall-time (s)")
        if i == 0 and j == 1:
            ax.legend(fontsize=9, loc="best")
fig.suptitle(f"Row × cost scaling on NMPCC {SYSTEM_LABEL} (IPOPT direct NLP) — runtime", fontsize=13)
plt.tight_layout()
plt.savefig(OUT_RT, dpi=130)
print(f"\nSaved {OUT_RT}")
