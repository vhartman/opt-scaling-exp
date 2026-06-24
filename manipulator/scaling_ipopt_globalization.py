"""
Test the theory: scaling affects IPOPT on a NONLINEAR problem through its GLOBALIZATION
(filter line search / step damping / restoration / barrier schedule), which is NOT
affine-invariant — the Newton *direction* is, but the machinery that decides how far to
move and when to accept is not.

Testbed: manipulator energy-state NLP (huge resource state E0=1e8 coupled into the
dynamics chain).  IPOPT solves the full NLP; nlp_scaling_method='none' so we see manual
scaling only.  mode 'none' = unscaled, 'both' = variable+residual scaling.

Three things:
 (1) convergence plot inf_pr/inf_du + accepted step length alpha_pr per iteration,
     unscaled vs scaled  → does the globalization thrash more unscaled?
 (2) globalization-activity counters (damped steps, line-search backtracks, restoration
     iters, Hessian regularizations), unscaled vs scaled.
 (3) lever sweep: turn globalization knobs and see whether the scaled/unscaled gap closes.
     If 'accept_every_trial_step' (no line search) collapses the gap, globalization is it.
"""
import os, re
import numpy as np
import casadi as ca
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402

from manipulator_problem import (                        # noqa: E402
    T, n_q, nu, M_diag, g_torque, x0 as x0_mech, x_goal as x_goal_mech,
    x_lo as x_lo_mech, x_up as x_up_mech, u_lo, u_up, tau_max, qd_max, q_lim, b_visc,
)

EPS, POWER_EPS, MOTOR_LOSS_POWER, TORQUE_REG = 1e-6, 1.0, 2.5e5, 1e-4
nx, OFF_E, N0, E0 = 2*n_q + 1, 2*n_q, 30, 1.0e8
HERE = os.path.dirname(os.path.abspath(__file__))


def _power(qd, tau):
    return ca.sum1(ca.sqrt((tau*qd)**2 + POWER_EPS**2) - POWER_EPS) + MOTOR_LOSS_POWER*ca.sumsqr(tau/tau_max)


def _step(X_k, U_k, dt):
    q, qd, E = X_k[:n_q], X_k[n_q:2*n_q], X_k[OFF_E]
    qdd = (U_k - g_torque(q) - ca.DM(b_visc)*qd) / M_diag(q)
    return ca.vertcat(q + dt*qd, qd + dt*qdd, E - dt*_power(qd, U_k))


def solve(mode, ipopt_extra, logpath, N=N0):
    dt = T/N; use_var = mode in ("var", "both"); use_constr = mode in ("constr", "both")
    S_x = np.concatenate([q_lim, qd_max, [E0]]) if use_var else np.ones(nx)
    S_u = tau_max if use_var else np.ones(nu)
    xr = np.concatenate([q_lim, qd_max, [E0]]) if use_constr else np.ones(nx)
    x0 = np.concatenate([x0_mech, [E0]])
    opti = ca.Opti(); X_s = opti.variable(nx, N+1); U_s = opti.variable(nu, N)
    X = ca.DM(np.diag(S_x)) @ X_s; U = ca.DM(np.diag(S_u)) @ U_s
    opti.subject_to(X[:, 0]/xr == x0/xr)
    opti.subject_to(X[:2*n_q, N]/xr[:2*n_q] == x_goal_mech/xr[:2*n_q])
    cost = 0
    for k in range(N):
        opti.subject_to((X[:, k+1] - _step(X[:, k], U[:, k], dt))/xr == 0)
        cost += TORQUE_REG*ca.sumsqr(U[:, k]/tau_max)
    cost += (X[OFF_E, 0] - X[OFF_E, N]) / E0
    opti.minimize(cost)
    for k in range(N+1):
        opti.subject_to(opti.bounded(x_lo_mech/xr[:2*n_q], X[:2*n_q, k]/xr[:2*n_q], x_up_mech/xr[:2*n_q]))
    for k in range(N):
        opti.subject_to(opti.bounded(u_lo/S_u, U[:, k]/S_u, u_up/S_u))
    guess = np.zeros((nx, N+1))
    for k in range(N+1):
        guess[:2*n_q, k] = x0_mech + (x_goal_mech - x0_mech)*k/N
    guess[OFF_E, :] = E0
    opti.set_initial(X_s, np.diag(1.0/S_x) @ guess); opti.set_initial(U_s, np.zeros((nu, N)))
    opts = {"nlp_scaling_method": "none", "print_level": 0, "sb": "yes", "tol": EPS,
            "max_iter": 2000, "output_file": logpath, "file_print_level": 5}
    opts.update(ipopt_extra)
    opti.solver("ipopt", {"print_time": False}, opts)
    try:
        st = opti.solve().stats()
    except Exception:
        st = opti.stats()
    return st.get("iter_count", -1), ("ok" if st.get("return_status") == "Solve_Succeeded" else "fail")


def parse(path):
    it, ipr, idu, alpha, ls, restor, reg = [], [], [], [], [], 0, 0
    with open(path) as f:
        for line in f:
            t = line.split()
            if len(t) < 10 or not t[0][0].isdigit():
                continue
            try:
                k = int(re.match(r"\d+", t[0]).group())
                ipr.append(float(t[2])); idu.append(float(t[3]))
                a = float(re.match(r"[\d.eE+-]+", t[8]).group()); alpha.append(a); ls.append(int(t[9]))
                it.append(k)
            except (ValueError, AttributeError):
                continue
            if t[0][-1].isalpha():
                restor += 1
            if t[6] != "-":
                reg += 1
    return (np.array(it), np.array(ipr), np.array(idu), np.array(alpha), np.array(ls), restor, reg)


# ---- (1)+(2) baseline convergence + globalization counters ----
lu = os.path.join(HERE, "_glob_none.log"); ls_ = os.path.join(HERE, "_glob_both.log")
itu, niu = solve("none", {}, lu); its, nis = solve("both", {}, ls_)
iu, pru, duu, au, lsu, ru, gu = parse(lu)
isc, prs, dus, asc, lss, rs, gs = parse(ls_)
print(f"Robot-arm energy NLP (E0={E0:.0e}, N={N0}), IPOPT, nlp_scaling=none:")
print(f"  baseline iters:  unscaled={niu} ({itu})   scaled={nis} ({its})")
print("\nGlobalization activity (excluding iter 0):")
print(f"  {'':<22s} | {'unscaled':>8s} | {'scaled':>6s}")
print(f"  {'total iterations':<22s} | {len(iu):>8d} | {len(isc):>6d}")
print(f"  {'damped steps (α<1)':<22s} | {int((au[1:] < 1).sum()):>8d} | {int((asc[1:] < 1).sum()):>6d}")
print(f"  {'line-search backtracks':<22s} | {int((lsu[1:]-1).clip(0).sum()):>8d} | {int((lss[1:]-1).clip(0).sum()):>6d}")
print(f"  {'restoration iters':<22s} | {ru:>8d} | {rs:>6d}")
print(f"  {'Hessian regularizations':<22s} | {gu:>8d} | {gs:>6d}")

# ---- (3) lever sweep ----
LEVERS = [
    ("baseline (filter LS)", {}),
    ("no line search (accept_every)", {"accept_every_trial_step": "yes"}),
    ("penalty line search", {"line_search_method": "penalty"}),
    ("no 2nd-order corr (max_soc=0)", {"max_soc": 0}),
    ("adaptive mu", {"mu_strategy": "adaptive"}),
]
print("\nLever sweep — does turning globalization knobs close the unscaled/scaled gap?")
print(f"  {'lever':<32s} | {'unscaled':>13s} | {'scaled':>11s} | {'ratio':>5s}")
print("  " + "-"*70)
for name, ex in LEVERS:
    a, sa = solve("none", ex, os.path.join(HERE, "_lv_n.log"))
    b, sb = solve("both", ex, os.path.join(HERE, "_lv_b.log"))
    ratio = a/max(b, 1) if a > 0 else float("nan")
    print(f"  {name:<32s} | {a:>6d} ({sa:>4s}) | {b:>4d} ({sb:>4s}) | {ratio:>5.1f}")
# bonus: IPOPT's OWN scaling on the unscaled problem
ag, sg = solve("none", {"nlp_scaling_method": "gradient-based"}, os.path.join(HERE, "_lv_g.log"))
print(f"  {'unscaled + IPOPT auto-scaling':<32s} | {ag:>6d} ({sg:>4s}) | {'(n/a)':>11s} |")

# ---- plot ----
fig, (axr, axa) = plt.subplots(1, 2, figsize=(13, 5.2))
axr.semilogy(iu, np.maximum(pru, 1e-14), "-", color="C3", label="inf_pr, unscaled")
axr.semilogy(iu, np.maximum(duu, 1e-14), "--", color="C3", alpha=0.7, label="inf_du, unscaled")
axr.semilogy(isc, np.maximum(prs, 1e-14), "-", color="C0", label="inf_pr, scaled")
axr.semilogy(isc, np.maximum(dus, 1e-14), "--", color="C0", alpha=0.7, label="inf_du, scaled")
axr.axhline(EPS, color="C7", ls=":", label=f"tol {EPS:.0e}")
axr.set_xlabel("IPOPT iteration"); axr.set_ylabel("infeasibility")
axr.set_title(f"Robot-arm energy NLP: convergence\nunscaled {niu} it vs scaled {nis} it", fontsize=9.5)
axr.grid(alpha=0.3, which="both"); axr.legend(fontsize=8)
axa.plot(iu[1:], au[1:], "-o", color="C3", ms=2.5, label="α_pr accepted, unscaled")
axa.plot(isc[1:], asc[1:], "-o", color="C0", ms=2.5, label="α_pr accepted, scaled")
axa.axhline(1.0, color="C7", ls=":", label="full step (α=1)")
axa.set_xlabel("IPOPT iteration"); axa.set_ylabel("accepted step length α_pr")
axa.set_title("Globalization activity: unscaled takes many damped/short steps\n(line search fighting the bad scaling); scaled mostly full steps", fontsize=9)
axa.grid(alpha=0.3); axa.legend(fontsize=8); axa.set_ylim(-0.05, 1.1)
fig.suptitle("Does globalization drive IPOPT's scaling sensitivity on a nonlinear problem?", fontsize=11)
fig.tight_layout()
out = os.path.join(HERE, "scaling_ipopt_globalization.png")
fig.savefig(out, dpi=140, bbox_inches="tight"); print(f"\nSaved {out}")
for f in ["_glob_none.log", "_glob_both.log", "_lv_n.log", "_lv_b.log", "_lv_g.log"]:
    p = os.path.join(HERE, f)
    if os.path.exists(p):
        os.remove(p)
