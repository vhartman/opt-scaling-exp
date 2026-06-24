# opt-scaling

Code behind the blog post **"You should manually scale your optimal control
problem"** (`/scaling-your-opt-problem/`).

The post asks a simple question: rescaling the optimization variables can't change
the *optimum*, but how much does it change how fast (or whether) a solver gets
there? Across a set of optimal-control QPs/NLPs and three solvers — **OSQP**
(splitting/ADMM), **Clarabel** (interior-point), **IPOPT** (interior-point NLP) —
the answer is "a lot": speedups up to ~1000×, and several problems that only solve
*at all* once scaled. This repo reproduces every figure, table, and animation in
the post.

## The one-paragraph story

First-order / splitting solvers (OSQP, SCS) factor the cost once and update the
variables in their raw, physical units with a single scalar step size — so a
disparity in variable *magnitudes* (here, box bounds spanning ~1000×) directly
slows them down, and rescaling the variables removes it. KKT-factorizing solvers
(Clarabel, IPOPT) solve the full coupled system each step, which is affine-
invariant, so they're robust on the QPs; on the *NLPs* they still benefit from
scaling, but through their **globalization** (line search, barrier μ schedule,
Hessian regularization), which is not affine-invariant — IPOPT's `mu_strategy=
adaptive` nearly closes that gap.

## Setup

Uses [uv](https://github.com/astral-sh/uv):

```bash
uv sync
```

(or `pip install -e .`; needs `casadi`, `osqp`, `clarabel`, `scs`, `matplotlib`,
`numpy`. IPOPT comes via casadi.)

> **Keep solver runs to a couple of cores** — the sweeps spawn BLAS threads that
> can otherwise saturate the machine. Prefix runs with
> `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2`.

## Layout

Each **problem directory** holds a self-contained problem definition plus the
scaling sweeps for it:

| dir | blog problem | files |
|---|---|---|
| `qp/` | Quadratic program | `qp_problem.py`, `qp_tolerance_sweep*.py` |
| `ocp/` | Constrained control (single-step OCP) | `ocp_problem.py`, `ocp_row_scaling_sweep_*.py` |
| `mpc/` | MPC (double integrator) | `mpc_problem.py`, `mpc_row_scaling_sweep_*.py` |
| `manipulator/` | Robot arm trajectory (energy min.) | `manipulator_energy_problem.py`, `_energy_sqp_lib.py`, sweeps, `scaling_ipopt_globalization.py` |
| `nmpcc/` | MPCC (masspoint / racecar) | `nmpcc_problem.py`, `_nmpcc_sqp_lib.py`, `nmpcc_row_scaling_sweep_*_{joint,racecar}.py` |
| `lander/` | Apollo lander | `lander_apollo_problem.py`, `_lander_apollo_sqp_lib.py`, sweeps |
| `rocket/` | Landing a rocket | `rocket_problem.py`, `_rocket_sqp_lib.py`, sweeps, `rocket_experiment_ipopt.py` |

The sweep scripts come in `osqp` / `clarabel` / `ipopt` variants and share their
scaling math through `_sqp_common.py` (the solver wrappers + SQP loop) at the
repo root.

`general_problems/` holds the **blog-figure pipeline** and the figure/animation
generators (see below).

`archive/` holds earlier exploratory analysis (other solvers, non-OCP QPs,
mechanism write-ups) that the post doesn't use — kept for reference, not
maintained. `main.py` is the original standalone rocket prototype.

## Reproducing the blog artifacts

All commands assume the repo root and the thread cap above. By default each
script writes its PNGs/GIFs **next to itself** (in `general_problems/`, etc.). To
collect them somewhere else (e.g. a blog assets folder), set `ASSETS_DIR`:

```bash
ASSETS_DIR=~/some/assets/dir python general_problems/make_rocket_lander_anims.py
```

### Speedup heatmap + the detailed tables

Two decoupled phases so re-styling never re-runs the solves:

```bash
# 1. DATA — run every problem×solver sweep for the 3 scaling configs, cache it.
#    (slow; runs each cell in its own subprocess. TABLE_FORCE=1 recomputes.)
python general_problems/make_blog_table.py

# 2. RENDER — instant, from the cache:
python general_problems/make_blog_heatmap.py   # -> scaling_heatmap.png, scaling_internal.png
```

`make_blog_table.py` also writes the HTML tables (`blog_table_tol1e-6.md`,
`blog_speedup_tables_tol1e-6.md`) read from the same
`blog_table_cache_tol1e-6.json`. Default solvers are `osqp,clarabel,ipopt`.

### Standalone figures

```bash
python general_problems/scaling_2d_illustration.py        # -> scaling_2d_illustration*.png
python general_problems/scaling_decoupled_vs_coupled_oc.py # -> scaling_decoupled_vs_coupled_oc*.png
python general_problems/size_speedup.py                   # -> size_speedup*.png
python rocket/rocket_experiment_ipopt.py --save          # -> rocket_ipopt_{states,convergence,mass_sweep}.png
python manipulator/scaling_ipopt_globalization.py         # IPOPT globalization ops/lever tables
```

### Animations

```bash
python general_problems/make_rocket_lander_anims.py  # -> rocket_ascent_anim.gif, lander_descent_anim.gif
python general_problems/make_racecar_anim.py         # -> racecar_lap_anim.gif (fast SQP closed loop)
python general_problems/make_robotarm_anim.py        # -> robotarm_energy_anim.gif (3-D arm)
```
