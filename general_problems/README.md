# general_problems — does the scaling story generalise beyond optimal control?

The main study is entirely optimal-control-shaped: dynamics equalities + box
bounds, with the magnitude disparity living in the **variable bounds**. This
folder probes whether the conclusions carry to a structurally different,
**non-OCP** convex QP.

## `portfolio_scaling.py` — Markowitz min-variance portfolio

`min 0.5 wᵀΣw  s.t.  1ᵀw=1,  μᵀw≥r,  0≤w≤1`, with `Σ = diag(vol)·C·diag(vol)`,
volatilities spanning 1000× (`cond(Σ)≈4.5e7`, `cond(C)≈1.1e3`). Crucially, the
**variables (weights) are already O(1)** — the disparity is in the *cost Hessian*,
not the variable magnitudes. The "natural" column scaling `S = diag(1/vol)` turns
the Hessian into the well-conditioned correlation matrix `C`.

### Result (sweep solver tolerance, unscaled vs col-scaled)

| solver | unscaled (tol 1e-9) | col-scaled (tol 1e-9) |
|---|---|---|
| **OSQP** | 375 | **20 925**  ← ~50× WORSE |
| Clarabel | 13 | 16 |
| IPOPT | 14 | 15 |

### Takeaways (these *refine* the main study)

1. **The OCP recipe does not transfer naively — and naive scaling can backfire.**
   Column-scaling to fix the Hessian wrecks the *constraints*: the budget row
   becomes `Σ vᵢ/volᵢ = 1` (coefficients spanning 1000×) and the box becomes
   `0 ≤ vᵢ ≤ volᵢ` (bounds spanning 1000×). For OSQP — which is preconditioned by
   the whole KKT — trading well-scaled constraints for an ill-scaled cost is a net
   **loss** (375 → 20 925). You must equilibrate the *whole* problem (cost AND
   constraints, i.e. add row scaling), not just the variables. Same lesson as the
   OCP "row + cost as a pair", in a new guise: **don't fix one block and unbalance
   another.**

2. **Variable scaling is only the right lever when the disparity is in the
   variables.** Here the weights are already balanced; the ill-conditioning is in
   the cost and is *not* removable by diagonal variable scaling without damaging
   the constraints. The Betts recipe ("make variables O(1)") correctly implies
   *no* variable scaling is needed — and applying it anyway hurts.

3. **The solver-class hierarchy holds and generalises.** Clarabel and IPOPT are
   almost untouched (13→16, 14→15) — robust to this re-parameterisation, exactly
   as on the OCP problems; only the first-order solver (OSQP) is sensitive, and
   here sensitive in the *adverse* direction.

> One-line: scaling is equilibration of the *whole* KKT, not "make the Hessian
> nice." Get the variables right *and* the constraints right, or a first-order
> solver will punish you — a non-OCP confirmation of the row+cost-as-a-pair rule.

### The backfire is pure disequilibrium — and re-equilibration rescues it

Adding internal scaling confirms the mechanism (OSQP @ tol 1e-8):

| | int=off | int=on (Ruiz) |
|---|---|---|
| unscaled | 325 | 375 |
| col-scaled | **14 775** (backfire) | **175** (rescued — *best overall*) |

OSQP's internal Ruiz equilibration *fixes* the col-scaling backfire (14 775 → 175)
and the result is the **best** config of all: column scaling removes the
irreducible cost ill-conditioning, Ruiz then removes the reducible constraint
disparity it introduced → fully equilibrated → fast. So the backfire is not
"scaling is bad", it's "you equilibrated *half* the problem"; pairing it with a
full (manual row scaling, or the solver's internal) re-equilibration is the win.
Clarabel/IPOPT are flat (~12) regardless. *(Contrast: internal Ruiz did NOT rescue
the unscaled MPC — there the disparity wasn't a clean diagonal Ruiz could catch;
here it is.)*

## `synthetic_qp.py` — separating reducible disparity from irreducible conditioning

A controlled QP where the two kinds of ill-conditioning are dialed independently:
- **reducible disparity `D`** — a diagonal reparameterisation `x = D y` (units),
  which scaling can undo;
- **irreducible conditioning `kappa`** — the well-scaled Hessian `H0 = Q·diag(
  logspace(0..kappa))·Qᵀ` has eigenvalue spread `kappa` in a *random* (non-diagonal)
  basis, so NO diagonal scaling can remove it.

### Result (the cleanest statement of the mechanism)

- **Vary reducible disparity (kappa fixed):** OSQP unscaled explodes
  `50 → 1 575 → 80 050 → fails`; **OSQP scaled is flat at 50.** Scaling removes the
  disparity-induced iterations *entirely*. Clarabel/IPOPT rise only mildly
  (6→18, 6→13) and flatten when scaled.
- **Vary irreducible kappa from 1 to 1e8 (disparity fixed):** **every curve is
  flat** — irreducible conditioning barely changes *any* solver's iteration count
  (scaled OSQP ~50 throughout; Clarabel 11, IPOPT ~10).

### Why this is the answer to "if not the condition number, what?"

OSQP's iteration count is driven by the **reducible diagonal disequilibrium**, not
by the condition number. The SVD cond(KKT) is dominated by the *irreducible*
(non-diagonal) part — which this experiment shows barely affects iterations — so
cond is the wrong predictor. Scaling = removing the diagonal disequilibrium;
what's left (the irreducible kappa) the solvers handle fine via their
regularisation/active-set. Interior-point solvers (Clarabel/IPOPT) are only mildly
disparity-sensitive and essentially kappa-insensitive — robust on both axes.
See `synthetic_qp.png`.

## `scaling_2d_illustration.py` — the geometry, in 2-D

The iteration-count experiment above needs dimension to bite (a 2-variable QP
solves in a handful of *solver* iterations regardless). But the **geometry** is
the whole point and 2-D draws it perfectly — using **gradient descent** (the
conceptual first-order method) on a quadratic's elliptical level sets:

| | unscaled | diagonally scaled |
|---|---|---|
| **reducible** (axis-aligned ellipse) | 11 GD steps | **circle → 1 step** |
| **irreducible** (tilted 40° ellipse) | 127 steps | **still tilted → 129 steps** |

Diagonal scaling rescales the *axes*: it turns the axis-aligned ellipse into a
circle (cond 25 → **1.0**), so steepest descent goes straight to the optimum; but
it **cannot un-rotate** the tilted ellipse (cond 25 → **24.3**), so the zigzag
persists. That is the visual essence of "reducible vs irreducible", and of why
scaling = *diagonal* preconditioning helps only the part that's diagonal. (With GD
the step-count effect is already visible in 2-D — 11→1 vs 127→129 — it's only the
production solvers that hide it on such a tiny problem.) See
`scaling_2d_illustration.png`.

## `first_order_baseline.py` — the whole solver spectrum, from scratch

Iterations to converge a box QP (irreducible κ=100), sweeping a reducible
disparity D, for four methods — two of which we implement ourselves:

| D | proj-GD | Nesterov | **our-ActiveSet** | **our-IPM** | OSQP |
|---|---|---|---|---|---|
| 1   | 1 294 | 1 401 | **2** | 10 | 50 |
| 1e2 | 975 855 | 345 859 | **2** | 12 | 75 |
| 1e4 | 2 000 000 (cap) | 2 000 000 | **2** | 15 | 500 |
| scaled (any D) | 1 294 | 1 401 | 2 | 10 | 50 |

- **proj-GD** (projected gradient = "GD with the bounds") — the barest first-order
  method; unscaled iterations explode with D, scaled flat at the κ-floor. *Most*
  scaling-critical.
- **Nesterov/FISTA** — momentum improves the rate (`cond → √cond`) so it explodes
  *less*, but acceleration is **not** a substitute for scaling.
- **our-ActiveSet** — a from-scratch **Newton method that is NOT an interior-point
  method**: primal-dual active set (= semismooth Newton, no barrier). Each step
  guesses the active bounds and solves the *exact* reduced KKT for the free
  variables. **2 iterations, flat across all disparity** (verified vs Clarabel to
  1e-7); iterates live on the boundary, no μ→0. Each step is a Newton/KKT solve →
  scale-robust, like the IPM.
- **our-IPM** — a from-scratch primal-dual interior-point (Newton) solver: forms &
  solves the Newton normal-equations system each step, fraction-to-boundary line
  search, barrier μ→0. **~12 Newton steps regardless of conditioning or
  disparity** — Newton is affine-invariant, hence scale-robust (the affine
  preconditioner is *inside* the step).
- **OSQP** — the hybrid middle (factorises the cost, splits the constraints).

Reading the table top-to-bottom is the mechanism in one place: scaling-sensitivity
falls as the method uses more second-order information.

## `solver_zoo.py` — survey of 8 real QP solvers (via `qpsolvers`)

Median solve time vs reducible disparity D, for clarabel/daqp/ecos/osqp/piqp/
proxqp/quadprog/scs. Findings: **active-set (daqp, quadprog) are fastest and
perfectly scale-flat** (the small-dense-MPC workhorse); interior-point
**clarabel/piqp robust**; first-order **scs grows** with D; and — a useful warning
— **not all IPMs are equally robust**: **ecos and proxqp *failed* on the
badly-scaled problem** while clarabel/piqp solved it. (Time on N=150 partly masks
the first-order blowup; iteration counts on a larger problem sharpen it.)

## Ideas for further non-OCP problems (not yet implemented)

- **SVM / soft-margin dual QP** — box + one equality, disparate feature scales.
- **A nonlinear least-squares / bundle-adjustment** (Gauss–Newton/LM) — the
  classic non-OCP setting where scaling is folklore-important.
