"""
Multi-step MPC — row × cost × variable × internal scaling grid with OSQP.

`cost=on` uses cost_scale = 1/max(|state bounds|).
`row=on` divides each dynamics row by the bound magnitude of that state
dimension, tiled across H stages.
"""

import time

import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
import osqp
import matplotlib.pyplot as plt

from mpc_problem import (
    SYSTEM, H,
    A_dyn, B_dyn, nx, nu,
    Q, R, x_ref, x_lo, x_up, u_lo, u_up, x0,
)


MAX_ITER = 100000
OSQP_INTERNAL_ROUNDS = 10
COST_SCALE_ON = 1.0 / float(max(np.abs(x_lo).max(), np.abs(x_up).max()))
ROW_SCALE_ON  = np.maximum(np.abs(x_lo), np.abs(x_up))


def build_qp(S=None, row_scale=None, cost_scale=1.0):
    nx_ = Q.shape[0]; nu_ = R.shape[0]; ns_ = nx_ + nu_; nz_ = H * ns_
    if S is None: S = np.eye(nz_)
    Sdiag = np.diag(S)

    P_stage = cost_scale * sla.block_diag(Q, R)
    q_stage = cost_scale * np.concatenate([-Q @ x_ref, np.zeros(nu_)])
    P_phys  = sla.block_diag(*[P_stage] * H)
    q_phys  = np.tile(q_stage, H)
    P = S.T @ P_phys @ S
    q = S.T @ q_phys

    A_eq = np.zeros((H * nx_, nz_))
    b_eq = np.zeros(H * nx_)
    for k in range(H):
        rs = k * nx_
        A_eq[rs:rs+nx_, k*ns_:k*ns_+nx_] = np.eye(nx_)
        A_eq[rs:rs+nx_, k*ns_+nx_:(k+1)*ns_] = -B_dyn
        if k == 0:
            b_eq[rs:rs+nx_] = A_dyn @ x0
        else:
            A_eq[rs:rs+nx_, (k-1)*ns_:(k-1)*ns_+nx_] = -A_dyn

    if row_scale is not None:
        rs_vec = np.asarray(row_scale, dtype=float)
        rs_full = np.tile(rs_vec, H)
        A_eq = A_eq / rs_full[:, None]
        b_eq = b_eq / rs_full
    A_eq = A_eq @ S

    z_lo = np.tile(np.concatenate([x_lo, u_lo]), H) / Sdiag
    z_up = np.tile(np.concatenate([x_up, u_up]), H) / Sdiag
    A_box = np.eye(nz_)
    A_full = np.vstack([A_eq, A_box])
    l_full = np.concatenate([b_eq, z_lo])
    u_full = np.concatenate([b_eq, z_up])

    return dict(P=sp.csc_matrix(P), q=q, A=sp.csc_matrix(A_full),
                l=l_full, u=u_full)


def solve_iters(qp, eps, internal):
    opts = dict(polish=False,
                scaling=OSQP_INTERNAL_ROUNDS if internal else 0,
                warm_starting=True, verbose=False)
    prob = osqp.OSQP()
    prob.setup(**qp, eps_abs=eps, eps_rel=eps, max_iter=MAX_ITER,
               check_termination=1, **opts)
    n = qp["P"].shape[0]; m = qp["A"].shape[0]
    prob.warm_start(x=np.zeros(n), y=np.zeros(m))
    res = prob.solve()
    return res.info.iter, res.info.status, res.info.run_time


S_stage_diag = np.concatenate([np.abs(x_lo), np.abs(u_lo)])
S_manual = np.diag(np.tile(S_stage_diag, H))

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

print(f"MPC ({SYSTEM!r}, nx={nx}, nu={nu}, H={H}), OSQP, "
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
                ok = st == "solved"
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
        if i == 1: ax.set_xlabel("OSQP eps (abs = rel)")
        if j == 0: ax.set_ylabel("OSQP iterations")
        if i == 0 and j == 1: ax.legend(fontsize=9, loc="best")
fig.suptitle(f"Row × cost scaling on MPC ({SYSTEM}, H={H}, OSQP)", fontsize=13)
plt.tight_layout()
out = "mpc/mpc_row_cost_sweep_osqp.png"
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
        if i == 1: ax.set_xlabel("OSQP eps (abs = rel)")
        if j == 0: ax.set_ylabel("solve wall-time (s)")
        if i == 0 and j == 1: ax.legend(fontsize=9, loc="best")
fig.suptitle(f"Row × cost scaling on MPC ({SYSTEM}, H={H}, OSQP) — runtime", fontsize=13)
plt.tight_layout()
out_rt = out.replace("_row_cost_sweep_", "_row_cost_runtime_")
plt.savefig(out_rt, dpi=130)
print(f"\nSaved {out_rt}")
