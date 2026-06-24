"""
Shared problem definition for the NMPCC (Nonlinear MPC with Contouring) scaling
experiments.

Same idea as the linear-MPC files in mpc/, but the cost decomposes the path
tracking error into lateral ("contouring") and longitudinal ("lag") components
that depend nonlinearly on a virtual "progress" variable θ — that's what makes
it nonlinear and a good fit for IPOPT.

Five systems are supported via the SYSTEM flag at the top:

  "masspoint"            — 4-D double-integrator in 2D, 2-D accel input.
                           Position = X[:2].
  "jerk_masspoint"       — 6-D triple-integrator in 2D, 2-D jerk input.
                           State = [px, py, vx, vy, ax, ay]. Position = X[:2].
  "joint_masspoint"      — 12-D double-integrator in 6-D joint space, 6-D accel
                           input. Position = X[:6] (one per joint).
  "joint_jerk_masspoint" — 18-D triple-integrator in 6-D joint space, 6-D jerk
                           input. Position = X[:6].
  "racecar"              — 8-D AMZ-style racecar (Pacejka tires + drivetrain),
                           2-D rate input (throttle rate, steering rate).
                           Position = X[:2]; rest is body-frame state.

Use a 2-D TRACK ("circle", "fig8", "racetrack") with the 2-D systems and the
6-D "joint_traj" with the joint systems.

Progress in both cases:
    state p  = [θ, θ̇]   (1-D double integrator)
    input up = [θ̈]

The experiment file treats dynamics through a single dispatch:
    X_{k+1} = dynamics_step(X_k, U_k, dt)
so swapping SYSTEM doesn't require any change there.
"""

import argparse
import os
import numpy as np
import casadi as ca


# ---------------------------------------------------------------------------
# Problem config
#
# Defaults are the in-file values below; override from the command line:
#     python nmpcc/nmpcc_experiment_ipopt.py  --system racecar  --track fig8
#     python nmpcc/nmpcc_mpc_loop_ipopt.py    --system joint_masspoint --track joint_traj
#
# We use parse_known_args so any extra flags the calling script adds (e.g. its
# own --H, --T_SIM) are left alone for the script's own parser to read.
# ---------------------------------------------------------------------------
_VALID_SYSTEMS = ("masspoint", "jerk_masspoint",
                  "joint_masspoint", "joint_jerk_masspoint", "racecar")
_VALID_TRACKS  = ("circle", "fig8", "square", "racetrack",
                  "joint_traj", "joint_square", "joint_helix")

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--system", default="joint_jerk_masspoint",
                     choices=_VALID_SYSTEMS)
_parser.add_argument("--track",  default="joint_traj",
                     choices=_VALID_TRACKS)
_parser.add_argument("--H",  type=int,   default=30,
                     help="horizon length (number of MPC steps)")
_parser.add_argument("--dt", type=float, default=0.1,
                     help="discretisation step [s]")
_args, _ = _parser.parse_known_args()

SYSTEM = _args.system
TRACK  = _args.track
H      = _args.H
dt     = _args.dt


# ---------------------------------------------------------------------------
# Linear integrator dynamics (parameterised by n_dof) — discrete form
#   double integrator: state = [pos (n_dof); vel (n_dof)],  input = accel
#   triple integrator: state = [pos; vel; acc],             input = jerk
# ---------------------------------------------------------------------------
def _double_integrator_A_B(dt, n_dof):
    I_n = np.eye(n_dof)
    Z_n = np.zeros((n_dof, n_dof))
    A = np.block([[I_n, dt * I_n],
                  [Z_n, I_n     ]])
    B = np.vstack([0.5 * dt**2 * I_n, dt * I_n])
    return A, B


def _triple_integrator_A_B(dt, n_dof):
    I_n = np.eye(n_dof)
    Z_n = np.zeros((n_dof, n_dof))
    A = np.block([[I_n, dt * I_n,    0.5 * dt**2 * I_n],
                  [Z_n, I_n,         dt * I_n          ],
                  [Z_n, Z_n,         I_n               ]])
    B = np.vstack([(1.0 / 6.0) * dt**3 * I_n,
                              0.5 * dt**2 * I_n,
                                    dt * I_n])
    return A, B


def _make_linear_step(A_B_fn, n_dof):
    """Closure: return a CasADi-friendly dynamics_step(x, u, dt)."""
    def step(X_k, U_k, dt):
        A, B = A_B_fn(dt, n_dof)
        return ca.DM(A) @ X_k + ca.DM(B) @ U_k
    return step


# ---------------------------------------------------------------------------
# Racecar (AMZ-style) continuous dynamics + RK4 discretisation
#
# State:  x, y, phi, v_x, v_y, omega, d, delta            (8-D)
# Input:  d_dot, delta_dot                                (2-D)
#
# Pacejka tire model + simple drivetrain. The original blog.py blends a
# kinematic and dynamic model at low speed; here we keep only the dynamic
# model and enforce v_x ≥ a small positive value via state bounds, so the
# arctan2 arguments stay well away from zero and the model is smooth.
# ---------------------------------------------------------------------------
def _racecar_continuous(state, u):
    x, y, phi, v_x, v_y, omega, d, delta = ca.vertsplit(state)
    d_dot, delta_dot = ca.vertsplit(u)

    # Parameters (matched to AMZRacecar in nu-nmpc/systems.py)
    m   = 0.041
    I_z = 27.8e-6
    l_f = 0.029
    l_r = 0.033
    C_m_1, C_m_2 = 0.287,  0.0545
    Cr0,   Cr2   = 0.0518, 0.00035
    B_r, C_r, D_r = 3.3852, 1.2691, 0.1737
    B_f, C_f, D_f = 2.579,  1.2,    0.192

    # Slip angles (v_x > 0 by state bound, so atan2 is smooth)
    alpha_f = -ca.atan2(omega * l_f + v_y, v_x) + delta
    alpha_r =  ca.atan2(omega * l_r - v_y, v_x)

    # Tire forces (Pacejka 'magic formula')
    F_f_y = D_f * ca.sin(C_f * ca.atan(B_f * alpha_f))
    F_r_y = D_r * ca.sin(C_r * ca.atan(B_r * alpha_r))
    # Longitudinal force on rear (driven) axle
    F_r_x = (C_m_1 - C_m_2 * v_x) * d - Cr0 - Cr2 * v_x**2

    # Equations of motion
    x_dot     = v_x * ca.cos(phi) - v_y * ca.sin(phi)
    y_dot     = v_x * ca.sin(phi) + v_y * ca.cos(phi)
    phi_dot   = omega
    v_x_dot   = (F_r_x - F_f_y * ca.sin(delta) + m * v_y * omega) / m
    v_y_dot   = (F_r_y + F_f_y * ca.cos(delta) - m * v_x * omega) / m
    omega_dot = (F_f_y * l_f * ca.cos(delta) - F_r_y * l_r) / I_z

    return ca.vertcat(x_dot, y_dot, phi_dot,
                      v_x_dot, v_y_dot, omega_dot,
                      d_dot, delta_dot)


def _racecar_step(X_k, U_k, dt):
    """RK4 single step."""
    k1 = _racecar_continuous(X_k,             U_k)
    k2 = _racecar_continuous(X_k + dt/2 * k1, U_k)
    k3 = _racecar_continuous(X_k + dt/2 * k2, U_k)
    k4 = _racecar_continuous(X_k + dt   * k3, U_k)
    return X_k + dt/6 * (k1 + 2*k2 + 2*k3 + k4)


# ---------------------------------------------------------------------------
# System dispatch — bounds, dimensions, initial state, dynamics function
# ---------------------------------------------------------------------------
if SYSTEM == "masspoint":
    n_pos = 2
    nx_mp, nu_mp = 4, 2
    dynamics_step = _make_linear_step(_double_integrator_A_B, n_pos)
    # Box bounds:                  px      py      vx      vy
    x_lo = np.array([-10.0,  -10.0,  -2.0,  -2.0])
    x_up = np.array([ 10.0,   10.0,   2.0,   2.0])
    u_lo = np.array([-10.0, -10.0])
    u_up = np.array([ 10.0,  10.0])

elif SYSTEM == "jerk_masspoint":
    n_pos = 2
    nx_mp, nu_mp = 6, 2
    dynamics_step = _make_linear_step(_triple_integrator_A_B, n_pos)
    # Box bounds:                  px      py      vx      vy      ax       ay
    x_lo = np.array([-10.0,  -10.0,  -2.0,  -2.0,  -50.0,  -50.0])
    x_up = np.array([ 10.0,   10.0,   2.0,   2.0,   50.0,   50.0])
    u_lo = np.array([-1000.0, -1000.0])
    u_up = np.array([ 1000.0,  1000.0])

elif SYSTEM == "joint_masspoint":
    # 6-D joint-space double integrator (e.g. 6-DoF robot arm).
    n_pos = 6
    nx_mp, nu_mp = 2 * n_pos, n_pos    # 12, 6
    dynamics_step = _make_linear_step(_double_integrator_A_B, n_pos)
    pos_lim, vel_lim, acc_lim = 3.14, 3.0, 30.0   # rad, rad/s, rad/s²
    x_lo = np.concatenate([np.full(n_pos, -pos_lim), np.full(n_pos, -vel_lim)])
    x_up = np.concatenate([np.full(n_pos,  pos_lim), np.full(n_pos,  vel_lim)])
    u_lo = np.full(n_pos, -acc_lim)
    u_up = np.full(n_pos,  acc_lim)

elif SYSTEM == "joint_jerk_masspoint":
    # 6-D joint-space triple integrator (jerk input).
    n_pos = 6
    nx_mp, nu_mp = 3 * n_pos, n_pos    # 18, 6
    dynamics_step = _make_linear_step(_triple_integrator_A_B, n_pos)
    pos_lim, vel_lim, acc_lim, jerk_lim = 3.14, 3.0, 30.0, 2000.0
    x_lo = np.concatenate([np.full(n_pos, -pos_lim),
                           np.full(n_pos, -vel_lim),
                           np.full(n_pos, -acc_lim)])
    x_up = np.concatenate([np.full(n_pos,  pos_lim),
                           np.full(n_pos,  vel_lim),
                           np.full(n_pos,  acc_lim)])
    u_lo = np.full(n_pos, -jerk_lim)
    u_up = np.full(n_pos,  jerk_lim)

elif SYSTEM == "racecar":
    n_pos = 2
    nx_mp, nu_mp = 8, 2
    dynamics_step = _racecar_step
    # Bounds from AMZRacecar:   x      y      phi   v_x         v_y    omega  d           delta
    x_lo = np.array([-20.0, -20.0, -20.0,  0.1, -2.0, -7.0, -0.1, -0.35])
    x_up = np.array([ 20.0,  20.0,  20.0,  3.5,  2.0,  7.0,  1.0,  0.35])
    u_lo = np.array([-5.0, -5.0])
    u_up = np.array([ 5.0,  5.0])

else:
    raise ValueError(
        f"Unknown SYSTEM: {SYSTEM!r}. Use 'masspoint', 'jerk_masspoint', "
        "'joint_masspoint', 'joint_jerk_masspoint', or 'racecar'."
    )


# ---------------------------------------------------------------------------
# Progress dynamics (independent of SYSTEM)
# ---------------------------------------------------------------------------
def _progress_A_B(dt):
    A = np.array([[1.0, dt], [0.0, 1.0]])
    B = np.array([[0.5 * dt**2], [dt]])
    return A, B


def _progress_step(P_k, Up_k, dt):
    A, B = _progress_A_B(dt)
    return ca.DM(A) @ P_k + ca.DM(B) @ Up_k


A_p, B_p   = _progress_A_B(dt)
nx_p, nu_p = A_p.shape[0], B_p.shape[1]
progress_step = _progress_step


# ---------------------------------------------------------------------------
# Reference path — pick one with TRACK
#   "circle"     : analytical circle, centred at (PATH_CX, PATH_CY), radius PATH_R
#   "fig8"       : analytical figure-8 (lemniscate of Gerono), scale PATH_R
#   "racetrack"  : data-driven track (CasADi B-spline of track_center.txt)
# Each track exposes the same interface:  ref_path(θ), ref_tangent(θ),
# ref_normal(θ), ref_path_np(θ).  Tangent and normal are computed via
# auto-diff so any new path you add just has to define ref(θ).
# ---------------------------------------------------------------------------
def _make_path(track):
    """Return (ref, ref_np, theta_range) for the chosen track."""
    if track == "circle":
        PATH_R, PATH_CX, PATH_CY = 2.0, 3.0, 0.0
        def ref(theta):
            return ca.vertcat(PATH_CX + PATH_R * ca.cos(theta),
                              PATH_CY + PATH_R * ca.sin(theta))
        def ref_np(theta):
            return np.array([PATH_CX + PATH_R * np.cos(theta),
                             PATH_CY + PATH_R * np.sin(theta)])
        return ref, ref_np, (0.0, 2 * np.pi)

    if track == "fig8":
        # Lemniscate of Gerono:  (r sin θ, r sin θ cos θ)
        r = 2.0
        def ref(theta):
            return ca.vertcat(r * ca.sin(theta),
                              r * ca.sin(theta) * ca.cos(theta))
        def ref_np(theta):
            return np.array([r * np.sin(theta),
                             r * np.sin(theta) * np.cos(theta)])
        return ref, ref_np, (0.0, 2 * np.pi)

    if track == "square":
        # Axis-aligned square of side 2 centred at the origin, traversed
        # counter-clockwise starting from the bottom-right corner (1, -1).
        # θ ∈ [0, 4) parameterises one lap so each unit of θ traverses one
        # unit of arc length: path speed |v(θ)| = 2 everywhere except at
        # the four corners (θ ∈ {0,1,2,3}), where the tangent direction
        # flips discontinuously. We use ca.if_else with strict-less-than
        # tests so the tangent at a corner is well-defined (taken from the
        # outgoing edge), avoiding a (0, 0) auto-diff result.
        side  = 2.0
        half  = 0.5 * side
        period = 4.0

        def _wrap(theta):
            t = ca.fmod(theta, period)
            return ca.if_else(t < 0, t + period, t)

        def _wrap_np(theta):
            return float(np.mod(theta, period))

        def ref(theta):
            tw = _wrap(theta)
            # right edge (going up), top edge (left), left edge (down), bottom (right)
            x = ca.if_else(tw < 1,  half,
                ca.if_else(tw < 2,  half - side * (tw - 1),
                ca.if_else(tw < 3, -half,
                                   -half + side * (tw - 3))))
            y = ca.if_else(tw < 1, -half + side * tw,
                ca.if_else(tw < 2,  half,
                ca.if_else(tw < 3,  half - side * (tw - 2),
                                   -half)))
            return ca.vertcat(x, y)

        def ref_np(theta):
            tw = _wrap_np(theta)
            if tw < 1:    return np.array([ half,        -half + side*tw    ])
            if tw < 2:    return np.array([ half - side*(tw-1),  half       ])
            if tw < 3:    return np.array([-half,         half - side*(tw-2)])
            return                np.array([-half + side*(tw-3), -half       ])

        return ref, ref_np, (0.0, period)

    if track == "joint_traj":
        # 6-D joint-space reference: each joint follows a sinusoid with its
        # own amplitude / frequency so the trajectory exercises the whole arm.
        # Periodic in θ with period 2π (joints with integer frequencies all
        # return to start). Modify JOINT_AMP / JOINT_FREQ to taste.
        JOINT_AMP  = np.array([0.8, 0.6, 0.4, 0.5, 0.3, 0.2])
        JOINT_FREQ = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
        def ref(theta):
            return ca.vertcat(*[JOINT_AMP[i] * ca.sin(JOINT_FREQ[i] * theta)
                                for i in range(6)])
        def ref_np(theta):
            return np.array([JOINT_AMP[i] * np.sin(JOINT_FREQ[i] * theta)
                             for i in range(6)])
        return ref, ref_np, (0.0, 2 * np.pi)

    if track == "joint_square":
        # 6-D joint-space "square" — piecewise-linear path cycling through
        # four 6-D corner configurations. θ ∈ [0, 4) traverses one edge per
        # unit of θ, so the path has *sharp tangent flips* at θ = 1, 2, 3
        # (the joint-space analogue of the 2-D `square` track). This is the
        # aggressive option for the joint systems: every corner forces all
        # six joints to reverse direction at once.
        CORNERS = np.array([
            [ 1.2,  0.8,  0.6,  1.0,  0.5,  0.3],
            [-1.2,  0.8,  0.6, -1.0, -0.5,  0.3],
            [-1.2, -0.8, -0.6, -1.0,  0.5, -0.3],
            [ 1.2, -0.8, -0.6,  1.0, -0.5, -0.3],
        ])
        period = 4.0

        def _wrap(theta):
            t = ca.fmod(theta, period)
            return ca.if_else(t < 0, t + period, t)

        def _wrap_np(theta):
            return float(np.mod(theta, period))

        def _seg_ca(tw, j):
            d01, d12 = CORNERS[1, j] - CORNERS[0, j], CORNERS[2, j] - CORNERS[1, j]
            d23, d30 = CORNERS[3, j] - CORNERS[2, j], CORNERS[0, j] - CORNERS[3, j]
            return ca.if_else(tw < 1, CORNERS[0, j] + d01 * tw,
                   ca.if_else(tw < 2, CORNERS[1, j] + d12 * (tw - 1),
                   ca.if_else(tw < 3, CORNERS[2, j] + d23 * (tw - 2),
                                       CORNERS[3, j] + d30 * (tw - 3))))

        def ref(theta):
            tw = _wrap(theta)
            return ca.vertcat(*[_seg_ca(tw, j) for j in range(6)])

        def ref_np(theta):
            tw = _wrap_np(theta)
            if   tw < 1: i = 0
            elif tw < 2: i = 1
            elif tw < 3: i = 2
            else:        i = 3
            t_local = tw - i
            return CORNERS[i] + (CORNERS[(i + 1) % 4] - CORNERS[i]) * t_local

        return ref, ref_np, (0.0, period)

    if track == "joint_helix":
        # 6-D "rotated circle" — a 2-D unit circle embedded into the 6-D joint
        # space via a fixed 6×2 orthonormal mapping M (random-but-seeded for
        # reproducibility). All six joints move in *coordinated* sinusoidal
        # motion at the same frequency. Smoother than `joint_square` but the
        # joint amplitudes / phases are non-trivial — you can't decouple the
        # joints, which exercises the cross-coupling in the Hessian.
        R = 1.0
        rng = np.random.default_rng(seed=0)
        M, _ = np.linalg.qr(rng.standard_normal((6, 2)))   # orthonormal cols
        M = M * R

        def ref(theta):
            circle = ca.vertcat(ca.cos(theta), ca.sin(theta))
            return ca.DM(M) @ circle

        def ref_np(theta):
            return M @ np.array([np.cos(theta), np.sin(theta)])

        return ref, ref_np, (0.0, 2 * np.pi)

    if track == "racetrack":
        # Load (2, N) of (x, y) along the centre line and B-spline it.
        # Parameter convention matches blog.py: θ ∈ [0, 4] over one lap.
        # Wrap θ mod 4 inside ref() — outside [0, 4] the bspline extrapolates,
        # which produces garbage / NaN in IPOPT. The MPC loop can easily push
        # the prediction horizon past θ=4 (one lap), so this wrap is needed.
        data = np.loadtxt(os.path.join(os.path.dirname(__file__),
                                       "track_center.txt"))
        N = data.shape[1]
        period = 4.0
        knots = np.linspace(0.0, period, N).tolist()
        spline_x = ca.interpolant("trk_x", "bspline", [knots], data[0].tolist())
        spline_y = ca.interpolant("trk_y", "bspline", [knots], data[1].tolist())

        def _wrap(theta):
            # ca.fmod returns sign(dividend) * |fmod|; ensure result is in [0, period)
            t = ca.fmod(theta, period)
            return ca.if_else(t < 0, t + period, t)

        def _wrap_np(theta):
            return float(np.mod(theta, period))

        def ref(theta):
            tw = _wrap(theta)
            return ca.vertcat(spline_x(tw), spline_y(tw))

        def ref_np(theta):
            tw = _wrap_np(theta)
            return np.array([float(spline_x(tw)), float(spline_y(tw))])

        return ref, ref_np, (0.0, period)

    raise ValueError(f"Unknown TRACK: {track!r}. "
                     "Use 'circle', 'fig8', 'square', 'racetrack' (2-D) or "
                     "'joint_traj', 'joint_square', 'joint_helix' (6-D).")


# Build path + derived tangent once at import time
ref_path, ref_path_np, _theta_range = _make_path(TRACK)

# Auto-diff the unit tangent so any path with ref(θ) defined works in any
# dimension. We drop the normal here; the experiment files compute the
# orthogonal-error magnitude as ‖err − (tangent·err)·tangent‖², which is
# dimension-agnostic.
_theta_sym  = ca.SX.sym("theta")
_dref       = ca.jacobian(ref_path(_theta_sym), _theta_sym)
_tangent_sx = _dref / ca.norm_2(_dref)
_tangent_fn = ca.Function("ref_tangent", [_theta_sym], [_tangent_sx])


def ref_tangent(theta):
    """Unit tangent at θ (CasADi-compatible, works for any path dimension)."""
    return _tangent_fn(theta)


# ---------------------------------------------------------------------------
# Cost weights — values are deliberately spread across orders of magnitude,
# matching the typical NMPCC pattern (lag ≫ cont, small progress reward).
# ---------------------------------------------------------------------------
q_lag      = 2000.0
q_cont     = 100.0
q_progress = 5.0
r_u        = 1e-2
r_up       = 1e-8


# ---------------------------------------------------------------------------
# Track-width constraint
#
# Two modes:
#   "hard": ‖x_pos − ref(θ)‖² ≤ track_width²
#   "soft": ‖x_pos − ref(θ)‖² ≤ track_width² + s,   slack s ≥ 0,
#           cost += track_constraint_linear_weight * s
#                 + track_constraint_quadratic_weight * s²
#           (matches the blog's L1+L2 penalty; the linear term gives an exact
#            penalty as long as the linear weight dominates the would-be
#            Lagrange multiplier of the hard constraint.)
# ---------------------------------------------------------------------------
track_width                        = 0.15
track_constraints_mode             = "soft"     # "hard" or "soft"
track_constraint_linear_weight     = 1000.0
track_constraint_quadratic_weight  = 2000.0


# ---------------------------------------------------------------------------
# Progress box bounds (same regardless of SYSTEM)
# ---------------------------------------------------------------------------
p_lo  = np.array([0.0, 0.1])           # θ ≥ 0, θ̇ ≥ 0.1 — small minimum forward
                                       # speed so the optimum cannot "park" the
                                       # vehicle at a tricky corner (a known
                                       # NMPCC degeneracy with full-NLP solvers).
p_up  = np.array([10.0, 5.0])
up_lo = np.array([-5.0])
up_up = np.array([ 5.0])


# ---------------------------------------------------------------------------
# Initial state — vehicle sits at the path position for θ = 0, at rest,
# heading along the path tangent (for the racecar, with a small v_x).
# ---------------------------------------------------------------------------
x0_p  = np.array([0.0, 0.0])                        # θ = 0, θ̇ = 0

_start_pos = ref_path_np(x0_p[0])                   # n_pos-D point on the path
_tangent0  = np.array(ref_tangent(x0_p[0])).flatten()

if SYSTEM == "masspoint":
    x0_mp = np.concatenate([_start_pos, np.zeros(n_pos)])    # pos, vel=0
elif SYSTEM == "jerk_masspoint":
    x0_mp = np.concatenate([_start_pos, np.zeros(2 * n_pos)])  # pos + (vel, acc)=0
elif SYSTEM == "joint_masspoint":
    x0_mp = np.concatenate([_start_pos, np.zeros(n_pos)])
elif SYSTEM == "joint_jerk_masspoint":
    x0_mp = np.concatenate([_start_pos, np.zeros(2 * n_pos)])
elif SYSTEM == "racecar":
    # Start with a small forward velocity so we're inside v_x's lower bound,
    # and heading aligned with the path tangent.
    phi0 = float(np.arctan2(_tangent0[1], _tangent0[0]))
    x0_mp = np.array([
        _start_pos[0], _start_pos[1],                          # x, y
        phi0,                                                  # phi
        0.3,  0.0,  0.0,                                       # v_x, v_y, omega
        0.0,  0.0,                                             # d, delta
    ])
