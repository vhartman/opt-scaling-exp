"""
2-D powered-descent / Moon-lander trajectory optimisation.

Same algebraic structure as the rocket example in main.py — `v̇ = u / m`
with a fuel-burn cost that decreases the lander mass over time — but in
two spatial dimensions, so the controller has to steer as well as throttle.

State X = [x, y, vx, vy, m] ∈ R⁵      (position, velocity, current mass)
Input U = [T_mag, θ]  ∈ R²            (thrust magnitude + thrust angle)

We parameterise thrust in *polar* coordinates rather than Cartesian
(Tx, Ty) for one reason: with a Cartesian parameterisation the magnitude
limit `Tx² + Ty² ≤ T_max²` is a quadratic inequality, and the optimal
min-fuel trajectory is bang-bang in `‖T‖`, so this constraint is *active*
during burns and *inactive* during coasts. IPOPT thrashes around at the
active-set switches and stalls at the 1500-iter cap (verified empirically
in the project history). Replacing the disk constraint with a plain box
bound `0 ≤ T_mag ≤ T_max` removes the quadratic active-set headache and
the OCP solves cleanly in both scaled and unscaled forms.

Continuous-time dynamics (Moon gravity, no drag, exhaust-mass rocket eq):
    ẋ  = vx
    ẏ  = vy
    v̇x = T_mag · cos θ / m
    v̇y = T_mag · sin θ / m − g_moon
    ṁ  = − T_mag / (Isp · g_earth)

Constraints:
  * thrust magnitude   0 ≤ T_mag ≤ T_max     (box — see polar note above)
  * thrust angle       0 ≤ θ   ≤ π           (engine only thrusts upward)
  * altitude           y ≥ 0                 (no subsurface flight)
  * mass               m ≥ m_dry             (no negative fuel)

Cost: maximise terminal mass, i.e. minimise fuel used → flat *linear*
cost like the rocket, anchored only by constraints.

Catalogue magnitudes (Starship-HLS / heavy-lift-lander class — large
enough to reproduce the rocket's ~10⁷× variable-magnitude span):
  - dry mass m_dry ≈ 2e5 kg, initial mass m0 ≈ 1e6 kg (800t propellant)
  - max thrust T_max ≈ 1e7 N (10 MN, ~3 Raptors at deep throttle)
  - specific impulse Isp ≈ 300 s
  - initial altitude y0 ≈ 3e4 m (30 km — start of powered descent)
  - horizontal offset x0 ≈ −3e4 m, vx0 ≈ 500 m/s, vy0 ≈ −100 m/s

Empirically, this reproduces the rocket's scaling story: at T = 200-500 s
manual variable scaling gives IPOPT a ~2.5× iteration speedup, holding
across both the rocket's "bad initial guess" pattern (only m row set,
positions/velocities/thrusts left at zero) and the linear min-fuel cost.
"""

import argparse
import numpy as np
import casadi as ca


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--N", type=int,   default=100,  help="number of OCP steps")
_parser.add_argument("--T", type=float, default=300.0, help="horizon length [s]")
_args, _ = _parser.parse_known_args()
N  = _args.N
T  = _args.T
dt = T / N


# ---------------------------------------------------------------------------
# Physical parameters
# ---------------------------------------------------------------------------
g_moon  = 1.62      # Moon surface gravity [m/s²]
g_earth = 9.81      # used in Isp → v_exhaust conversion
Isp     = 300.0     # specific impulse [s]
v_ex    = Isp * g_earth        # exhaust velocity [m/s]
alpha   = 1.0 / v_ex           # mass-flow per unit thrust [kg/(N·s)]

m_dry   = 2.0e5     # dry mass [kg]
m_init  = 1.0e6     # initial (wet) mass [kg]
T_max   = 1.0e7     # max thrust magnitude [N]


# ---------------------------------------------------------------------------
# Continuous dynamics → explicit Euler step
# ---------------------------------------------------------------------------
nx = 5
nu = 2


def _f_cont(X, U):
    vx = X[2]; vy = X[3]; m = X[4]
    T_mag = U[0]; theta = U[1]
    Tx = T_mag * ca.cos(theta)
    Ty = T_mag * ca.sin(theta)
    return ca.vertcat(
        vx,
        vy,
        Tx / m,
        Ty / m - g_moon,
        -alpha * T_mag,
    )


def dynamics_step(X_k, U_k, dt_):
    """Explicit Euler. Same first-order discretisation the rocket uses, so
    the scaling comparison is apples-to-apples with main.py."""
    return X_k + dt_ * _f_cont(X_k, U_k)


# ---------------------------------------------------------------------------
# Box bounds  (physical units)
# ---------------------------------------------------------------------------
# State:   [   x,      y,       vx,      vy,      m    ]
x_lo = np.array([-1.0e5,  0.0,   -1.5e3, -1.5e3,  m_dry  ])
x_up = np.array([ 1.0e5,  1.0e5,  1.5e3,  1.5e3,  m_init ])

# Input:   [ T_mag,    θ  ]
# θ is the thrust angle measured from +x in the inertial frame;
# θ ∈ [0, π] keeps the thrust vector in the upper half-plane (Ty ≥ 0).
u_lo = np.array([0.0,    0.0    ])
u_up = np.array([T_max,  np.pi  ])


# ---------------------------------------------------------------------------
# Boundary conditions
# ---------------------------------------------------------------------------
#   Start of powered descent: 30 km up, 30 km off-target, residual orbital
#   velocity. Pure freefall from this altitude takes ~220 s under Moon
#   gravity, so the default 300-s horizon leaves the controller real work
#   to do but stays away from the "too much hover time" failure mode that
#   shows up around T ≥ 600 s.
x0 = np.array([-3.0e4, 3.0e4, 500.0, -100.0, m_init])
#   land: directly over the target, on the surface, at rest
#   (mass is free — that's what the cost minimises)
x_goal_pos_vel = np.array([0.0, 0.0, 0.0, 0.0])     # first 4 components only
