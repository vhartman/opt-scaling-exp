"""
1-D rocket-ascent OCP with IPOPT — manual scaling × IPOPT auto-scaling.

Direct port of the original `main.py` at the project root. Same problem,
same scaling convention (variable + constraint + cost all normalised by
x_nom), same bad initial guess, same headline 10× speedup story.

Four experiments are run:
  * 4-way baseline:        {manual scaling on/off} × {IPOPT auto on/off}
  * per-variable ablation: scale only y, only v, only m, only u, or all
  * rocket-mass sweep:     vary m0 over ~8 decades (u_max scaled along
                           to preserve thrust-to-weight)
  * goal-position sweep:   vary yT across the feasible range to check
                           that the speed-up isn't specific to yT=1e5

Run with `--save` to dump the blog figures as PNGs (default: next to this
script; set ASSETS_DIR=<dir> to redirect); `--no-ablations` to skip the two
ablation experiments.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import casadi as ca
import matplotlib.pyplot as plt

from rocket_problem import (
    N, T, dt, nx, nu,
    m0, yT, u_max, g_grav, alpha,
    M_LO_ONLY, U_LO_ONLY, U_UP_ONLY,
)


EPS, MAX_ITER = 1e-6, 3000
M_INIT_GUESS = 1.0e5     # main.py's deliberately-wrong mass guess

# default: save next to this script (in-place); override with ASSETS_DIR
DEFAULT_SAVE_DIR = Path(os.environ.get("ASSETS_DIR", Path(__file__).resolve().parent))

ALL_VARS = ("y", "v", "m", "u")
NOM_VALUES = dict(y=1.0e5, v=2.0e3, m=3.0e5, u=1.0e8)

# (scaled_set, ipopt_scaling) → display label, color, linestyle
BASELINE_VARIANTS = [
    (frozenset(),           False, "neither",     "#d62728", "--"),
    (frozenset(),           True,  "IPOPT only",  "#ff7f0e", "-."),
    (frozenset(ALL_VARS),   False, "manual only", "#2ca02c", ":"),
    (frozenset(ALL_VARS),   True,  "both",        "#1f77b4", "-"),
]

PER_VAR_VARIANTS = [
    ("none",   frozenset()),
    ("y only", frozenset({"y"})),
    ("v only", frozenset({"v"})),
    ("m only", frozenset({"m"})),
    ("u only", frozenset({"u"})),
    ("all",    frozenset(ALL_VARS)),
]

ROCKET_MASS_VALUES = [5e0, 5e1, 5e2, 5e3, 5e4, 5e5, 5e6, 5e7, 5e8]
GOAL_POSITION_VALUES = [1e4, 2e4, 3e4, 4e4, 5e4, 6e4, 7e4, 8e4, 9e4, 1e5]


def make_noms(scaled_vars):
    """scaled_vars: iterable naming which of y/v/m/u to scale."""
    return {k: (NOM_VALUES[k] if k in scaled_vars else 1.0) for k in ALL_VARS}


def scaled_noms_for(m0_val, u_max_val):
    """Manual scaling for a problem with given rocket mass / max thrust,
    keeping the same magnitude ratios as the default problem."""
    return dict(y=yT, v=2000.0, m=m0_val * 0.6, u=u_max_val)


def jacobian_stats(J):
    """Conditioning summary of a numerical Jacobian.

    Returns the max-to-min ratio of |nonzero entries| (a cheap proxy for
    how spread out the matrix entries are) and the effective condition
    number κ = σ_max / σ_min (filtered for numerical rank)."""
    Jf = np.asarray(J, dtype=float)
    abs_J = np.abs(Jf)
    nz = abs_J[abs_J > 1e-30]
    if nz.size == 0:
        return dict(max_min_ratio=np.nan, cond=np.nan)
    max_min_ratio = float(nz.max() / nz.min())
    sv = np.linalg.svd(Jf, compute_uv=False)
    tol = max(Jf.shape) * sv.max() * np.finfo(float).eps
    eff = sv[sv > tol]
    cond = float(eff.max() / eff.min()) if eff.size else float("inf")
    return dict(max_min_ratio=max_min_ratio, cond=cond)


def solve_rocket(noms, ipopt_scaling=False, init_guess=M_INIT_GUESS,
                 m0_val=m0, u_max_val=u_max, yT_val=yT):
    y_nom, v_nom, m_nom, u_nom = noms["y"], noms["v"], noms["m"], noms["u"]
    x_nom = np.array([[y_nom], [v_nom], [m_nom]])

    opti = ca.Opti()
    x = ca.repmat(ca.DM(x_nom), 1, N + 1) * opti.variable(nx, N + 1)
    y_var = x[0, :]; v_var = x[1, :]; m_var = x[2, :]
    u = u_nom * opti.variable(nu, N)

    def rocket_ode(x_, u_):
        return ca.vertcat(x_[1], u_/x_[2] - g_grav, -alpha*u_)

    for k in range(N):
        x_next = x[:, k] + rocket_ode(x[:, k], u[0, k]) * dt
        opti.subject_to(x[:, k + 1] / x_nom == x_next / x_nom)

    opti.subject_to(x[:, 0] / x_nom == ca.vertcat(0, 0, m0_val) / x_nom)
    opti.subject_to(y_var[N] / y_nom == yT_val / y_nom)

    opti.subject_to(m_var / m_nom >= M_LO_ONLY / m_nom)
    opti.subject_to(u / u_nom >= U_LO_ONLY / u_nom)
    opti.subject_to(u / u_nom <= u_max_val / u_nom)

    cost = (m_var[0] - m_var[N]) / m_nom
    opti.minimize(cost)

    opti.set_initial(x[2, :], init_guess)

    # Conditioning at the initial point — w.r.t. the variables IPOPT
    # actually sees (i.e. the scaled decision vector opti.x). Layout:
    # opti.x = [z_x flattened col-major (nx·(N+1) entries),
    #          z_u flattened col-major (nu·N entries)].
    # Only the (scaled) mass row has a non-zero initial value.
    try:
        n_total = opti.x.numel()
        x_init_val = np.zeros(n_total)
        x_init_val[2 : nx * (N + 1) : nx] = init_guess / m_nom

        J_sym = ca.jacobian(opti.g, opti.x)
        J_fn = ca.Function("J_init", [opti.x], [J_sym])
        J_init = np.array(J_fn(x_init_val)).astype(float)
        jac = jacobian_stats(J_init)
    except Exception:
        jac = dict(max_min_ratio=np.nan, cond=np.nan)

    nlp_scaling = "gradient-based" if ipopt_scaling else "none"
    opti.solver("ipopt", {"print_time": False},
                {"nlp_scaling_method": nlp_scaling,
                 "print_level": 0, "sb": "yes",
                 "tol": EPS, "max_iter": MAX_ITER})
    try:
        sol = opti.solve()
        st = sol.stats(); it = st["iterations"]
        return dict(
            y=np.array(sol.value(y_var)).flatten(),
            v=np.array(sol.value(v_var)).flatten(),
            m=np.array(sol.value(m_var)).flatten(),
            u=np.array(sol.value(u)).flatten(),
            obj=float(sol.value(cost)),
            iters=st["iter_count"],
            status=st["return_status"],
            jac=jac,
            trace=dict(
                iter=np.arange(len(it["obj"])),
                pri_res=np.array(it["inf_pr"]),
                dua_res=np.array(it["inf_du"]),
                obj=np.array(it["obj"]),
            ),
        )
    except Exception:
        st = opti.stats()
        return dict(status=st.get("return_status", "unknown"),
                    iters=st.get("iter_count", -1), jac=jac, trace=None)


# ---------------------------------------------------------------------------
# Baseline 4-way experiment
# ---------------------------------------------------------------------------

def run_baseline():
    results = {}
    for vars_set, ipopt_scaling, *_ in BASELINE_VARIANTS:
        results[(vars_set, ipopt_scaling)] = solve_rocket(
            make_noms(vars_set), ipopt_scaling=ipopt_scaling)
    return results


def print_baseline(results):
    print(f"\nBaseline 4-way — N={N}, T={T}s, dt={dt}s, init mass guess={M_INIT_GUESS:g}")
    print(f"{'variant':>14s} | {'iters':>6s} | {'obj':>14s} | {'status':>20s}")
    print("-" * 65)
    for vars_set, ipopt_scaling, label, *_ in BASELINE_VARIANTS:
        r = results[(vars_set, ipopt_scaling)]
        obj_s = f"{r['obj']:14.6e}" if r.get("obj") is not None else "       --      "
        print(f"{label:>14s} | {r['iters']:>6d} | {obj_s} | {r['status']:>20s}")
    baseline = results[(frozenset(), False)]["iters"]
    if baseline > 0:
        print("\nIteration speed-up vs (neither):")
        for vars_set, ipopt_scaling, label, *_ in BASELINE_VARIANTS:
            it = results[(vars_set, ipopt_scaling)]["iters"]
            if it > 0:
                print(f"  {label:>14s}: {baseline / it:5.2f}x   ({it} it.)")


def plot_states(results):
    t_x = np.arange(N + 1) * dt
    t_u = np.arange(N)     * dt
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))

    def overlay(ax, ys, ys_label, *, kind="plot"):
        plotter = ax.step if kind == "step" else ax.plot
        kw_step = dict(where="post") if kind == "step" else {}
        ts = t_u if kind == "step" else t_x
        for vars_set, ipopt_scaling, label, color, ls in BASELINE_VARIANTS:
            r = results[(vars_set, ipopt_scaling)]
            if r.get("trace") is None:
                continue
            plotter(ts, ys(r), color=color, linestyle=ls, alpha=0.85,
                    label=label, **kw_step)
        ax.set_xlabel("time [s]"); ax.set_ylabel(ys_label)
        ax.grid(alpha=0.3); ax.legend(loc="best", fontsize=8)

    overlay(axes[0, 0], lambda r: r["y"], "altitude [m]")
    axes[0, 0].axhline(yT, color="k", linestyle=":", alpha=0.4)
    axes[0, 0].set_title("Altitude")

    overlay(axes[0, 1], lambda r: r["v"], "velocity [m/s]")
    axes[0, 1].set_title("Velocity")

    overlay(axes[1, 0], lambda r: r["m"], "mass [kg]")
    axes[1, 0].set_title("Mass")

    overlay(axes[1, 1], lambda r: r["u"], "thrust [N]", kind="step")
    axes[1, 1].axhline(u_max, color="k", linestyle=":", alpha=0.4)
    axes[1, 1].set_title("Thrust")

    fig.tight_layout()
    return fig


def plot_convergence(results):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))

    def conv(ax, key_metric, ylabel, title):
        for vars_set, ipopt_scaling, label, color, ls in BASELINE_VARIANTS:
            r = results[(vars_set, ipopt_scaling)]
            if r.get("trace") is None:
                continue
            ax.semilogy(r["trace"]["iter"],
                        np.maximum(r["trace"][key_metric], 1e-16),
                        color=color, linestyle=ls,
                        label=f"{label} ({r['iters']} it.)")
        ax.axhline(EPS, color="k", linestyle=":", alpha=0.4,
                   label=f"tol = {EPS:.0e}")
        ax.set_xlabel("iteration"); ax.set_ylabel(ylabel)
        ax.set_title(title); ax.grid(alpha=0.3, which="both")
        ax.legend(loc="best", fontsize=8)

    conv(axes[0], "pri_res", "primal infeasibility", "Primal convergence")
    conv(axes[1], "dua_res", "dual infeasibility",  "Dual convergence")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Per-variable scaling ablation
# ---------------------------------------------------------------------------

def run_per_variable_ablation():
    """Scale exactly one variable at a time (plus 'none' and 'all' baselines)."""
    return [
        (label, vars_set, solve_rocket(make_noms(vars_set), ipopt_scaling=False))
        for label, vars_set in PER_VAR_VARIANTS
    ]


def print_per_variable(results):
    print("\nPer-variable scaling ablation (IPOPT auto-scaling off):")
    print(f"{'scaled':>10s} | {'iters':>6s} | {'speed-up':>9s} | "
          f"{'|J|_max/|J|_min':>15s} | {'κ(J)':>9s}")
    print("-" * 73)
    baseline = results[0][2]["iters"]
    for label, _, r in results:
        speedup = baseline / r["iters"] if r["iters"] > 0 else float("nan")
        mmr  = r["jac"]["max_min_ratio"]
        cond = r["jac"]["cond"]
        print(f"{label:>10s} | {r['iters']:>6d} | {speedup:>8.2f}x | "
              f"{mmr:>15.2e} | {cond:>9.2e}")


def _color_for(it, baseline):
    if it <= 0 or it >= baseline:
        return "#d62728"
    if it < 30:
        return "#2ca02c"
    return "#ff7f0e"


def plot_per_variable_ablation(results):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    labels = [r[0] for r in results]
    iters  = [r[2]["iters"] for r in results]
    conds  = [r[2]["jac"]["cond"] for r in results]
    baseline = iters[0]
    colors = [_color_for(it, baseline) for it in iters]
    y_pos = np.arange(len(labels))

    def annotated_bars(ax, values, fmt, xlabel, title):
        bars = ax.barh(y_pos, values, color=colors, alpha=0.85)
        ax.set_yticks(y_pos); ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel); ax.set_title(title)
        ax.set_xscale("log")
        xlim = ax.get_xlim()
        for bar, v in zip(bars, values):
            ax.text(v * 1.1, bar.get_y() + bar.get_height() / 2,
                    fmt(v), va="center", fontsize=9)
        ax.set_xlim(xlim[0], xlim[1] * 2.5)
        ax.grid(alpha=0.3, axis="x", which="both")

    annotated_bars(axes[0], iters, lambda v: f"{v:d}",
                   "IPOPT iterations", "Iterations to convergence")
    annotated_bars(axes[1], conds, lambda v: f"{v:.1e}",
                   "κ(J) at initial point",
                   "Constraint-Jacobian conditioning")
    fig.suptitle("Per-variable scaling ablation", y=1.02)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Rocket-mass sweep
# ---------------------------------------------------------------------------

def run_rocket_mass_sweep(masses=ROCKET_MASS_VALUES):
    """Vary the actual rocket mass m0. To keep the problem feasible across
    scales, u_max scales with m0 (constant thrust-to-weight ratio); the
    initial guess stays "wrong by 5×" (M_INIT = m0/5) to preserve the bad-
    guess character of the original problem."""
    results = {"unscaled": [], "scaled": []}
    for m0_val in masses:
        u_max_val = u_max * (m0_val / m0)
        init_guess = m0_val / 5.0
        kw = dict(init_guess=init_guess, m0_val=m0_val, u_max_val=u_max_val,
                  ipopt_scaling=False)

        r_u = solve_rocket(make_noms(set()), **kw)
        r_s = solve_rocket(scaled_noms_for(m0_val, u_max_val), **kw)
        results["unscaled"].append((m0_val, r_u))
        results["scaled"  ].append((m0_val, r_s))
    return results


def print_rocket_mass_sweep(results):
    print("\nRocket-mass sweep (IPOPT auto-scaling off, "
          "u_max ∝ m0, init guess = m0/5):")
    print(f"{'m0 [kg]':>10s} | {'unscaled':>10s} | {'scaled':>8s} | {'speed-up':>9s}")
    print("-" * 50)
    for (m, ru), (_, rs) in zip(results["unscaled"], results["scaled"]):
        iu = ru["iters"]; isc = rs["iters"]
        speedup = iu / isc if (iu > 0 and isc > 0) else float("nan")
        iu_s  = f"{iu:>10d}" if iu  > 0 else f"{'fail':>10s}"
        is_s  = f"{isc:>8d}" if isc > 0 else f"{'fail':>8s}"
        print(f"{m:>10.0e} | {iu_s} | {is_s} | {speedup:>8.2f}x")


def plot_rocket_mass_sweep(results):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for key, color, ls, label in [
        ("unscaled", "#d62728", "--", "unscaled"),
        ("scaled",   "#1f77b4", "-",  "scaled"),
    ]:
        ms  = [m for m, _ in results[key]]
        its = [r["iters"] if r["iters"] > 0 else np.nan for _, r in results[key]]
        ax.loglog(ms, its, color=color, linestyle=ls, marker="o", label=label)
    ax.axvline(m0, color="k", linestyle=":", alpha=0.5, label=f"default m₀ = {m0:g}")
    ax.set_xlabel("rocket mass m₀ [kg]")
    ax.set_ylabel("IPOPT iterations")
    ax.set_title("Sensitivity to rocket mass")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Goal-position sweep
# ---------------------------------------------------------------------------

def run_goal_position_sweep(goals=GOAL_POSITION_VALUES):
    """Vary the target altitude yT to verify the scaling speed-up isn't
    specific to one choice of goal state."""
    results = {"unscaled": [], "scaled": []}
    for yT_val in goals:
        kw = dict(yT_val=yT_val, ipopt_scaling=False)
        r_u = solve_rocket(make_noms(set()),     **kw)
        r_s = solve_rocket(make_noms(ALL_VARS),  **kw)
        results["unscaled"].append((yT_val, r_u))
        results["scaled"  ].append((yT_val, r_s))
    return results


def _iter_summary(samples):
    arr = np.array([s for s in samples if s > 0], dtype=float)
    if arr.size == 0:
        return dict(median=np.nan, p25=np.nan, p75=np.nan,
                    lo=np.nan, hi=np.nan)
    return dict(median=float(np.median(arr)),
                p25=float(np.percentile(arr, 25)),
                p75=float(np.percentile(arr, 75)),
                lo=float(arr.min()), hi=float(arr.max()))


def print_goal_position_sweep(results):
    print("\nGoal-position sweep (IPOPT auto-scaling off):")
    print(f"{'yT [m]':>10s} | {'unscaled':>10s} | {'scaled':>8s} | {'speed-up':>9s}")
    print("-" * 50)
    for (g, ru), (_, rs) in zip(results["unscaled"], results["scaled"]):
        iu = ru["iters"]; isc = rs["iters"]
        speedup = iu / isc if (iu > 0 and isc > 0) else float("nan")
        iu_s  = f"{iu:>10d}" if iu  > 0 else f"{'fail':>10s}"
        is_s  = f"{isc:>8d}" if isc > 0 else f"{'fail':>8s}"
        print(f"{g:>10.0e} | {iu_s} | {is_s} | {speedup:>8.2f}x")

    iters_u = [r["iters"] for _, r in results["unscaled"]]
    iters_s = [r["iters"] for _, r in results["scaled"]]
    su = _iter_summary(iters_u)
    ss = _iter_summary(iters_s)
    print(f"\n{'':>10s} | {'median':>7s} | {'p25–p75':>11s} | {'min–max':>11s}")
    print("-" * 50)
    print(f"{'unscaled':>10s} | {su['median']:>7.0f} | "
          f"{su['p25']:>4.0f}–{su['p75']:<4.0f}  | "
          f"{su['lo']:>4.0f}–{su['hi']:<4.0f}")
    print(f"{'scaled':>10s} | {ss['median']:>7.0f} | "
          f"{ss['p25']:>4.0f}–{ss['p75']:<4.0f}  | "
          f"{ss['lo']:>4.0f}–{ss['hi']:<4.0f}")
    if su['median'] > 0 and ss['median'] > 0:
        print(f"\nmedian speed-up: {su['median'] / ss['median']:.2f}x")


def plot_goal_position_sweep(results):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for key, color, ls, label in [
        ("unscaled", "#d62728", "--", "unscaled"),
        ("scaled",   "#1f77b4", "-",  "scaled"),
    ]:
        gs  = np.array([g for g, _ in results[key]])
        its = np.array([r["iters"] if r["iters"] > 0 else np.nan
                        for _, r in results[key]])
        ax.semilogy(gs / 1e3, its, color=color, linestyle=ls,
                    marker="o", label=label)
        # IQR / median annotation as horizontal band
        s = _iter_summary([r["iters"] for _, r in results[key]])
        ax.axhspan(s["p25"], s["p75"], color=color, alpha=0.08)
        ax.axhline(s["median"], color=color, linestyle=":", alpha=0.5)
    ax.axvline(yT / 1e3, color="k", linestyle=":", alpha=0.4,
               label=f"default yT = {yT/1e3:g} km")
    ax.set_xlabel("target altitude yT [km]")
    ax.set_ylabel("IPOPT iterations")
    ax.set_title("Sensitivity to goal position\n(bands = p25–p75, dotted = median)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", nargs="?", const=str(DEFAULT_SAVE_DIR),
                    default=None,
                    help=f"save figures as PNG to DIR (default: {DEFAULT_SAVE_DIR})")
    ap.add_argument("--show", action="store_true",
                    help="show plots interactively (default if --save not given)")
    ap.add_argument("--no-ablations", dest="ablations", action="store_false",
                    help="skip per-variable and initial-guess ablations")
    args, _ = ap.parse_known_args()

    baseline = run_baseline()
    print_baseline(baseline)
    figs = {
        "rocket_ipopt_states.png":      plot_states(baseline),
        "rocket_ipopt_convergence.png": plot_convergence(baseline),
    }

    if args.ablations:
        per_var = run_per_variable_ablation()
        print_per_variable(per_var)
        figs["rocket_ipopt_per_variable.png"] = plot_per_variable_ablation(per_var)

        mass_sweep = run_rocket_mass_sweep()
        print_rocket_mass_sweep(mass_sweep)
        figs["rocket_ipopt_mass_sweep.png"] = plot_rocket_mass_sweep(mass_sweep)

        goal_sweep = run_goal_position_sweep()
        print_goal_position_sweep(goal_sweep)
        figs["rocket_ipopt_goal_sweep.png"] = plot_goal_position_sweep(goal_sweep)

    if args.save is not None:
        out = Path(args.save)
        out.mkdir(parents=True, exist_ok=True)
        print()
        for name, fig in figs.items():
            path = out / name
            fig.savefig(path, dpi=200, bbox_inches="tight")
            print(f"Saved: {path}")

    if args.show or args.save is None:
        plt.show()


if __name__ == "__main__":
    main()
