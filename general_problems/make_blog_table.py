"""Generate the consolidated scaling tables for the blog.

Two decoupled phases so re-styling never re-runs the solves:
  1. DATA  — run each problem×solver sweep's own solver fn (via the worker) for the
     3 scaling configs, best-of-N timing.  Cached to blog_table_cache_tol{TOL}.json.
  2. RENDER — read the cache, emit grouped-header HTML tables (time + iterations).

Re-run anytime to re-render from the cache (instant).  TABLE_FORCE=1 recomputes the
data; adding a solver to TABLE_SOLVERS only computes the new cells.

Usage:
    python general_problems/make_blog_table.py
    TABLE_TOL=1e-8 python general_problems/make_blog_table.py
    TABLE_SOLVERS=osqp,clarabel,ipopt python general_problems/make_blog_table.py
    TABLE_FORCE=1 python general_problems/make_blog_table.py    # recompute the cache

The blog uses osqp,clarabel,ipopt (the default).  The scs/proxqp/daqp sweep
variants were moved to archive/, so selecting those solvers yields empty cells.
"""
import os
import sys
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(ROOT, "general_problems", "_blog_table_worker.py")
PY = os.path.join(ROOT, ".venv", "bin", "python")
TOL = os.environ.get("TABLE_TOL", "1e-6")
SOLVERS = os.environ.get("TABLE_SOLVERS", "osqp,clarabel,ipopt").split(",")
FORCE = os.environ.get("TABLE_FORCE", "0") == "1"
CACHE = os.path.join(ROOT, "general_problems", f"blog_table_cache_tol{TOL}.json")
SOL_LABEL = {"osqp": "OSQP", "scs": "SCS", "clarabel": "Clarabel",
             "proxqp": "ProxQP", "ipopt": "IPOPT", "daqp": "DAQP"}
SUB = [("unscaled", "unscaled", True),                    # (config key, header, is_unscaled)
       ("internal", "internal", False),                   # solver's own scaling (no manual)
       ("col", "col-scaled", False),
       ("full", "full-scaled", False)]

# (key, blog label).  Order = table rows.
PROBLEMS = [
    ("qp",            "Quadratic program"),
    ("ocp",           "Constrained control (single-step OCP)"),
    ("mpc",           "MPC (double integrator)"),
    ("manipulator",   "Robot arm trajectory (energy min.)"),
    ("nmpcc_joint",   "MPCC with a masspoint"),
    ("nmpcc_racecar", "MPCC with a racecar"),
    ("lander",        "Apollo lander"),
    ("rocket",        "Landing a rocket"),
]


def script_for(problem, solver):
    if problem == "qp":
        return "qp/qp_tolerance_sweep.py" if solver == "osqp" else f"qp/qp_tolerance_sweep_{solver}.py"
    tmpl = {
        "ocp":           "ocp/ocp_row_scaling_sweep_{s}.py",
        "mpc":           "mpc/mpc_row_scaling_sweep_{s}.py",
        "manipulator":   "manipulator/manipulator_energy_row_scaling_sweep_{s}.py",
        "rocket":        "rocket/rocket_row_scaling_sweep_{s}.py",
        "lander":        "lander/lander_apollo_row_scaling_sweep_{s}.py",
        "nmpcc_joint":   "nmpcc/nmpcc_row_scaling_sweep_{s}_joint.py",
        "nmpcc_racecar": "nmpcc/nmpcc_row_scaling_sweep_{s}_racecar.py",
    }[problem]
    return tmpl.format(s=solver)


def run_one(problem, solver):
    path = os.path.join(ROOT, script_for(problem, solver))
    if not os.path.exists(path):
        return (problem, solver, None)
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    try:
        out = subprocess.run([PY, WORKER, path, TOL], cwd=ROOT, env=env,
                             capture_output=True, text=True, timeout=900).stdout
        line = next((l for l in out.splitlines() if l.startswith("RESULT ")), None)
        return (problem, solver, json.loads(line[len("RESULT "):]) if line else None)
    except Exception as e:                                # noqa: BLE001
        sys.stderr.write(f"  [{problem}/{solver}] {e}\n")
        return (problem, solver, None)


# --- phase 1: data (cached) --------------------------------------------------
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
todo = [(p, s) for p, _ in PROBLEMS for s in SOLVERS if FORCE or f"{p}|{s}" not in cache]
if todo:
    print(f"computing {len(todo)} cells (tol={TOL}, best-of-{os.environ.get('TABLE_REPEATS', '3')}) ...",
          file=sys.stderr)
    with ThreadPoolExecutor(max_workers=max(1, (os.cpu_count() or 4) // 2)) as ex:
        for p, s, res in ex.map(lambda a: run_one(*a), todo):
            cache[f"{p}|{s}"] = res
            print(f"  {p}/{s}: {res}", file=sys.stderr)
    json.dump(cache, open(CACHE, "w"))
    print(f"cached → {CACHE}", file=sys.stderr)
else:
    print(f"using cache {CACHE}  (TABLE_FORCE=1 to recompute)", file=sys.stderr)
data = {(p, s): cache.get(f"{p}|{s}") for p, _ in PROBLEMS for s in SOLVERS}


# --- phase 2: render (grouped-header HTML) -----------------------------------
def _num(v, mi):
    if mi == 0:
        return f"{int(round(v))}"
    ms = v * 1e3
    return f"{ms:.1f}" if ms < 10 else f"{ms:.0f}"


def _esc(s):
    return s.replace("<", "&lt;").replace(">", "&gt;")


def cell(res, config, mi, is_uns):
    """(display, bold_value) — bold_value is the converged time used to pick the
    fastest cell in a row (None if not eligible)."""
    if res is None or res.get(config) is None:
        return ("—", None)
    e = res[config]
    v, ok = e[mi], e[2]
    if not ok:                                            # did not converge → dash (no value, no multiplier)
        return ("—", None)
    if v is None:                                         # converged but no value for this metric
        # time table: solved but too fast to time (qp) → "<0.1"
        return ("<0.1", None) if (mi == 1 and e[0] is not None) else ("—", None)
    if is_uns:
        disp = _num(v, mi)
    else:
        uns_v, uns_ok = res["unscaled"][mi], res["unscaled"][2]
        if uns_v is None or not v or not uns_ok:          # no converged baseline → no multiplier
            disp = _num(v, mi)                            # (unscaled cell already shows —)
        else:
            disp = f"{_num(v, mi)} ({uns_v / v:.1f}×)"
    bold_v = v if (mi == 1 and ok) else None              # best-time only among converged solves
    return (disp, bold_v)


def _sep(i):
    return ' class="sol-sep"' if i > 0 else ''            # thicker rule before each new solver


def build_html(mi, unit):
    head1 = ('<tr><th></th>'
             + "".join(f'<th colspan="{len(SUB)}"{_sep(i)}>{SOL_LABEL.get(s, s)}{unit}</th>'
                       for i, s in enumerate(SOLVERS)) + '</tr>')
    head2 = ('<tr><th>Problem</th>'
             + "".join("".join(f'<th{_sep(i) if j == 0 else ""}>{h}</th>'
                               for j, (_, h, _) in enumerate(SUB))
                       for i in range(len(SOLVERS))) + '</tr>')
    rows = []
    for key, label in PROBLEMS:
        raw = []                                          # (display, bold_v, sep_class)
        for i, s in enumerate(SOLVERS):
            res = data.get((key, s))
            for j, (cfg, _, is_uns) in enumerate(SUB):
                disp, bv = cell(res, cfg, mi, is_uns)
                raw.append((disp, bv, _sep(i) if j == 0 else ''))
        vals = [bv for _, bv, _ in raw if bv is not None]
        rmin = min(vals) if vals else None
        tds = []
        for disp, bv, sc in raw:
            html = _esc(disp)
            if rmin is not None and bv == rmin:
                html = f"<strong>{html}</strong>"
            tds.append(f"<td{sc}>{html}</td>")
        rows.append(f"<tr><td>{label}</td>" + "".join(tds) + "</tr>")
    return ('<table class="results-table">\n<thead>\n' + head1 + "\n" + head2
            + "\n</thead>\n<tbody>\n" + "\n".join(rows) + "\n</tbody>\n</table>")


LEGEND = ("Each solver: unscaled absolute, then col-/full-scaled = scaled value with the "
          "speedup (unscaled/scaled) in parens — &gt;1 helps, &lt;1 hurts.  col-scaled = "
          "column/variable scaling, full-scaled = var+row+cost; internal = the solver's own "
          "built-in scaling (OSQP Ruiz / Clarabel-IPOPT equilibration), no manual scaling.  "
          "Times are wall-clock "
          "(perf_counter) around the solve, measured identically for every solver — problem "
          "pre-built, warm, best of 3 (so IPOPT, an NLP solver invoked via casadi, is compared "
          "on the same footing rather than by its lean internal counter).  "
          "Where the unscaled solve did not converge, no speedup is shown (no valid baseline).  "
          "Bold = fastest solver on that problem.  "
          "— = did not converge / not applicable; &lt;0.1 = solved but too fast to time.")


def detail_block(summary, html):
    """One <details> block (breaks out to the table's width when opened, via the
    results-details CSS).  The legend is a classed <p> so it wraps to the table width
    instead of forcing the break-out wider than the table."""
    return ('<details class="results-details" markdown="1">\n'
            f'<summary>{summary}</summary>\n\n{html}\n\n'
            f'<p class="results-legend">{LEGEND}</p>\n</details>\n')


# The at-a-glance heatmap (make_blog_heatmap.py) is the main figure; the full numbers
# live in two collapsed <details> blocks beneath it.
FIGURE = (
    '<figure>\n'
    '<img src="{{ site.url }}/assets/opt-scaling/scaling_heatmap.png" style="width:100%; padding:5px">\n'
    '<figcaption>Iteration-count speedup from the full scaling recipe (unscaled → '
    'var+row+cost), per problem × solver. Green = scaling helps, red = it hurts; “req.” = the unscaled '
    'problem never converges (so any scaled result is an unbounded win); ✗ = no '
    'convergence even when scaled. First-order solvers (OSQP) need scaling badly; the '
    'KKT-factorizing solvers (Clarabel, IPOPT) are far more robust to it.</figcaption>\n'
    '</figure>\n')

doc = (FIGURE + "\n"
       + detail_block(f"Solve time — full numbers per solver &amp; scaling config (tol={TOL})",
                      build_html(1, " (ms)"))
       + "\n"
       + detail_block(f"Iteration counts — full numbers per solver &amp; scaling config (tol={TOL})",
                      build_html(0, "")))
print(doc)

out_md = os.path.join(ROOT, "general_problems", f"blog_speedup_tables_tol{TOL}.md")
with open(out_md, "w") as f:
    f.write(doc)
print(f"\nSaved {out_md}", file=sys.stderr)
