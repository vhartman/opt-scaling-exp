"""Main blog figure: a scaling-speedup heatmap (reads the table cache, instant).

Two panels — solve time and iteration count.  Rows = problems, columns = solvers.
Each cell is the speedup from the full scaling recipe (unscaled -> var+row+cost),
on a log-diverging color scale: green = scaling helps (>1x), white ~ no change,
red = scaling hurts (<1x).  This is the at-a-glance companion to the detailed
tables produced by make_blog_table.py (same blog_table_cache_tol{TOL}.json).

    python general_problems/make_blog_heatmap.py
    TABLE_SOLVERS=osqp,clarabel,ipopt python general_problems/make_blog_heatmap.py   # the default

(scs/proxqp/daqp sweep variants live in archive/, so selecting them yields empty cells.)
"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.colors import TwoSlopeNorm           # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOL = os.environ.get("TABLE_TOL", "1e-6")
SOLVERS = os.environ.get("TABLE_SOLVERS", "osqp,clarabel,ipopt").split(",")
SOL_LABEL = {"osqp": "OSQP", "scs": "SCS", "clarabel": "Clarabel",
             "proxqp": "ProxQP", "ipopt": "IPOPT", "daqp": "DAQP"}
CACHE = os.path.join(ROOT, "general_problems", f"blog_table_cache_tol{TOL}.json")
OUT = os.path.join(ROOT, "general_problems", "scaling_heatmap.png")

PROBLEMS = [("qp", "QP"), ("ocp", "OCP"), ("mpc", "MPC"),
            ("manipulator", "Robot arm"), ("nmpcc_joint", "MPCC masspoint"),
            ("nmpcc_racecar", "MPCC racecar"), ("lander", "Apollo lander"),
            ("rocket", "Rocket")]
QP_KEYS = {"qp", "ocp", "mpc"}                        # direct QPs; the rest are SQP/NLP

VMIN, VMAX = 0.5, 50.0                                # color clip: 0.5x (hurts) .. 50x (helps)
cache = json.load(open(CACHE))


def speedup(res, mi, which="manual"):
    """(value, lower_bound, kind) for metric mi (1=time, 0=iters).
    which='manual' = full recipe (else col); which='internal' = the solver's own scaling.
    kind: 'val' ratio, 'req' unscaled never converged (scaling required), 'na' no data."""
    if res is None:
        return (np.nan, False, "na")
    scaled = res.get("internal") if which == "internal" else (res.get("full") or res.get("col"))
    uns = res.get("unscaled")
    if uns is None or scaled is None or scaled[mi] is None or not scaled[mi]:
        return (np.nan, False, "na")
    if uns[mi] is None:                              # unscaled has no value (failed outright)
        return (np.inf, True, "req") if not uns[2] else (np.nan, False, "na")
    return (uns[mi] / scaled[mi], not uns[2], "val")  # lower bound if unscaled didn't converge


def panel(ax, mi, which="manual", title=None):
    """Transposed heatmap: rows = solvers, columns = problems."""
    n_p, n_s = len(PROBLEMS), len(SOLVERS)
    L = np.full((n_s, n_p), np.nan)                  # [solver, problem]
    ann = [["" for _ in range(n_p)] for _ in range(n_s)]
    for i, (pk, _) in enumerate(PROBLEMS):
        for j, s in enumerate(SOLVERS):
            v, lb, kind = speedup(cache.get(f"{pk}|{s}"), mi, which)
            if kind == "na":
                ann[j][i] = "✗"                      # no result even scaled (never converges)
            elif kind == "req":
                L[j, i] = np.log10(VMAX); ann[j][i] = "req."
            else:
                L[j, i] = np.clip(np.log10(v), np.log10(VMIN), np.log10(VMAX))
                ann[j][i] = f"{'>' if lb else ''}{v:.1f}×"
    norm = TwoSlopeNorm(vmin=np.log10(VMIN), vcenter=0.0, vmax=np.log10(VMAX))
    ax.set_facecolor("0.85")                         # nan (no-result) cells show as gray
    ax.imshow(L, cmap="RdYlGn", norm=norm, aspect="auto")
    ax.xaxis.tick_top()                              # problem titles along the top
    ax.set_xticks(range(n_p)); ax.set_xticklabels([lbl for _, lbl in PROBLEMS],
                                                   rotation=30, ha="left")
    ax.set_yticks(range(n_s)); ax.set_yticklabels([SOL_LABEL.get(s, s) for s in SOLVERS])
    ax.set_xticks(np.arange(-.5, n_p, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n_s, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    for j in range(n_s):
        for i in range(n_p):
            val = L[j, i]
            color = "0.35" if np.isnan(val) else ("white" if abs(val) > 0.85 else "black")
            ax.text(i, j, ann[j][i], ha="center", va="center", color=color, fontsize=9)
    if title:
        ax.set_title(title, fontsize=12, pad=26)

    # --- QP | NLP grouping: divider in the matrix + brackets below it ---------
    n_qp = sum(1 for k, _ in PROBLEMS if k in QP_KEYS)   # leading QP block (qp/ocp/mpc)
    ax.plot([n_qp - 0.5, n_qp - 0.5], [-0.5, n_s - 0.5], color="0.15", lw=2.5)

    def _bracket(x0, x1, lbl):
        yy = (n_s - 0.5) + 0.16                           # just below the matrix (y grows downward)
        ax.plot([x0, x1], [yy, yy], "k-", lw=1.3, clip_on=False)
        ax.plot([x0, x0], [yy, yy - 0.07], "k-", lw=1.3, clip_on=False)
        ax.plot([x1, x1], [yy, yy - 0.07], "k-", lw=1.3, clip_on=False)
        ax.text((x0 + x1) / 2, yy + 0.10, lbl, ha="center", va="top",
                fontsize=12, fontweight="bold", clip_on=False)

    _bracket(-0.5 + 0.06, n_qp - 0.5 - 0.06, "QP")
    _bracket(n_qp - 0.5 + 0.06, n_p - 0.5 - 0.06, "NLP")
    ax.set_xlim(-0.5, n_p - 0.5); ax.set_ylim(n_s - 0.5, -0.5)   # keep axes box on the matrix only


# main figure: iteration-count speedup from the full manual recipe
fig, ax = plt.subplots(figsize=(11, 3.2))
panel(ax, 0)
fig.savefig(OUT, dpi=140, bbox_inches="tight")
print(f"Saved {OUT}")

# the solver's OWN internal scaling, same layout as the main figure — shows the
# built-in scalers do not reproduce what the manual recipe buys (esp. for OSQP).
OUT2 = os.path.join(ROOT, "general_problems", "scaling_internal.png")
fig2, ax2 = plt.subplots(figsize=(11, 3.2))
panel(ax2, 0, "internal")
fig2.savefig(OUT2, dpi=140, bbox_inches="tight")
print(f"Saved {OUT2}")
