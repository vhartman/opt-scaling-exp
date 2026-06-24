"""Worker: compute iteration counts for the 3 blog scaling configs of ONE sweep
script, at one tolerance. Run as a subprocess (one per problem×solver) so each
gets a clean import of its problem module.

    python _blog_table_worker.py <sweep_script.py> <tol>

Prints one line:  RESULT {"unscaled":N, "col":N, "full":N}
(values are iteration counts, or null where the solver failed / N/A.)

It execs the sweep script's PREFIX (everything before its sweep loop) to get that
script's own per-solver iter function + config vectors, then calls it for:
  unscaled   = var=off, row=off, cost=off
  col-scaled = var=on,  row=off, cost=off      (column / variable scaling only)
  full       = var=on,  row=on,  cost=on       (full var+row+cost recipe)
"""
import os
import re
import sys
import json
import time

import numpy as np  # noqa: F401  (scripts reference np at module scope)

script = os.path.abspath(sys.argv[1])
TOL = float(sys.argv[2])
d = os.path.dirname(script)
root = os.path.dirname(d)

# nmpcc scripts pick system/track from sys.argv at import; they prepend their own,
# so a clean argv is fine. Put the script dir + repo root on the path like the script does.
sys.path.insert(0, root)
sys.path.insert(0, d)

src = open(script).read()
lines = src.split("\n")
cut = len(lines)
for i, ln in enumerate(lines):                       # stop before the sweep loop / results dict
    if re.match(r"^(results\s*=|for\s+\w)", ln):
        cut = i
        break
ns = {"__file__": script, "__name__": "_worker"}
exec(compile("\n".join(lines[:cut]), script, "exec"), ns)

is_box = "inner_configs" not in ns                   # qp box sweep uses `configs`, no row/cost
is_ipopt = "ipopt" in os.path.basename(script)
is_sqp = "sqp_total_iters" in ns
ic = ns["configs"] if is_box else ns["inner_configs"]
row_opts = ns.get("row_options")
cost_opts = ns.get("cost_options")


def _row(on):                                         # row-scaling argument (off / on)
    return row_opts[1][1] if on else row_opts[0][1]


def _cost(on):
    return cost_opts[1][1] if on else cost_opts[0][1]


def _extract(ret, sqp):
    """Return (iters, solve_time, converged).  iters is NaN unless it converged, but
    solve_time is captured whenever it's a valid positive number — even on a
    non-converged solve (e.g. hit the iteration cap), so the time table can show the
    wall-clock spent rather than 'fail'."""
    if ret is None:
        return (float("nan"), float("nan"), False)
    it = ret[0]
    if sqp:                                           # (it, status, ok, time)
        ok = bool(ret[2]); t = ret[3] if len(ret) > 3 else float("nan")
    else:                                             # (it, status, time)
        st = str(ret[1]).lower()
        ok = ("solve" in st) or st in ("ok", "optimal") or "succeed" in st
        t = ret[2] if len(ret) > 2 else float("nan")
    iv = float(it) if (ok and it is not None and it >= 0) else float("nan")
    try:
        tv = float(t)
    except Exception:                                 # noqa: BLE001
        tv = float("nan")
    if not (np.isfinite(tv) and tv > 0):
        tv = float("nan")
    return (iv, tv, ok)


REPEATS = int(os.environ.get("TABLE_REPEATS", "3"))   # best-of-N: take the min solve time


def _solve_timed(cfg, row_on, cost_on):
    """Run one solve and return (ret, solve_wall_seconds).

    The wall time is measured the SAME way for every solver: perf_counter around the
    solve call only, with the problem (QP matrices / casadi Opti) already constructed,
    so we time the solver's work, not problem construction.  For IPOPT the sweep itself
    already measures perf_counter around opti.solve and returns it, so we use that — it
    is exactly the same boundary as the wrap below.  (For the SQP problems the solve is
    the whole SQP loop, which inherently includes its relinearisations; that is the fair
    'time to solve via SQP' to compare against IPOPT solving the NLP directly.)"""
    internal = bool(cfg[-1])                          # config's own int=on/off flag (last tuple field)
    if is_box:                                        # qp: configs hold pre-built QP components
        t0 = time.perf_counter()
        ret = ns["solve_iters"](*cfg[1:-1], TOL, internal)
        return ret, time.perf_counter() - t0
    if is_ipopt:                                      # S_x, S_u, [S_p, S_up], row, cost, eps, internal
        ret = ns["solve_iters"](*cfg[1:-1], _row(row_on), _cost(cost_on), TOL, internal)
        try:                                          # ret[2] = perf_counter around opti.solve
            w = float(ret[2])
        except Exception:                             # noqa: BLE001
            w = float("nan")
        return ret, w
    if is_sqp:
        t0 = time.perf_counter()
        ret = ns["sqp_total_iters"](cfg[1], TOL, internal, _row(row_on), _cost(cost_on))
        return ret, time.perf_counter() - t0
    # direct OCP/MPC: build the QP first (untimed), then time only the solve
    qp = ns["build_qp"](S=cfg[1], row_scale=_row(row_on), cost_scale=_cost(cost_on))
    t0 = time.perf_counter()
    ret = ns["solve_iters"](qp, TOL, internal)
    return ret, time.perf_counter() - t0


def compute(cfg_idx, row_on, cost_on):
    cfg = ic[cfg_idx]
    it = float("nan"); times = []; ok_any = False
    for _ in range(REPEATS):                          # iters are deterministic; min over the times
        try:
            ret, wall = _solve_timed(cfg, row_on, cost_on)
        except Exception as e:                        # noqa: BLE001
            sys.stderr.write(f"  [worker] {os.path.basename(script)} cfg{cfg_idx} "
                             f"r{row_on} c{cost_on}: {e}\n")
            return (float("nan"), float("nan"), False)
        iv, _tv, ok = _extract(ret, sqp=is_sqp)       # iters + convergence from the return
        if not (isinstance(iv, float) and np.isnan(iv)):
            it = iv
        if ok:
            ok_any = True
        if np.isfinite(wall) and wall > 0:            # consistent wall time, even if not converged
            times.append(wall)
    return (it, min(times) if times else float("nan"), ok_any)


def _jn(x):
    return None if (x is None or (isinstance(x, float) and np.isnan(x))) else x


def _jc(v):                                            # (iters, time, ok) -> [iters, time, ok]
    return [_jn(v[0]), _jn(v[1]), bool(v[2])]


if is_ipopt:
    compute(2, False, False)                          # warm up casadi codegen/cache so the
    compute(0, False, False)                          # timed solves below are all warm (fair)

unscaled = compute(0, False, False)                   # cfg 0: var=off, int=off (nothing)
internal = compute(1, False, False)                   # cfg 1: var=off, int=on  (solver's own scaling)
col = compute(2, False, False)                        # cfg 2: var=on,  int=off (manual column scaling)
full = None if is_box else compute(2, True, True)     # cfg 2 + row + cost (manual full recipe)

print("RESULT " + json.dumps({"unscaled": _jc(unscaled), "internal": _jc(internal), "col": _jc(col),
                              "full": (_jc(full) if full is not None else None)}))
