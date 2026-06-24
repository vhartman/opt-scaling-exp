"""
Heavy-payload industrial manipulator — torque-controlled trajectory
optimisation. Parameters are *order-of-magnitude* approximations of the
ABB IRB 6700-150/3.20 (a 150 kg payload, 3.20 m reach, ~1310 kg robot),
not extracted from a URDF — but motor torque, velocity, and inertia
magnitudes match catalogue data within a small factor.

The model is the standard rigid-body equation
    M(q) q̈ + b q̇ + g(q) = τ
with the simplifications
  - M(q) is *diagonal* with configuration-dependent leading entries
    (joints 1-3); cross-coupling between joints is ignored.
  - C(q, q̇) q̇ (Coriolis / centrifugal) is dropped — small relative to
    gravity for the slow point-to-point motions the OCP plans.
  - Viscous friction b q̇ is included to keep the problem well-posed.
  - Gravity g(q) is computed only on joints 2 and 3 — the only two whose
    axes are horizontal in normal operation.

This is intentionally a "back of envelope" model: enough to reproduce the
realistic disparity between motor torque magnitudes (250 Nm at the wrist
to 6000 Nm at the shoulder) and configuration variables (positions ~rad,
velocities ~rad/s), which is what makes scaling matter for IPOPT.
"""

import argparse
import numpy as np
import casadi as ca


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--N",  type=int,   default=40,  help="number of OCP steps")
_parser.add_argument("--T",  type=float, default=2.0, help="horizon length [s]")
_args, _ = _parser.parse_known_args()
N  = _args.N
T  = _args.T
dt = T / N


# ---------------------------------------------------------------------------
# IRB 6700-150/3.20 catalogue values (Nm, rad/s, rad)
#   τ_max — from ABB datasheet, peak torque per joint
#   q̇_max — peak speed (datasheet says deg/s, converted)
#   q_lim — symmetrised joint-range limits (datasheet is asymmetric on q2/q3)
# ---------------------------------------------------------------------------
n_q = 6

tau_max = np.array([6000.0, 6000.0, 3000.0, 1000.0,  800.0,  250.0])
qd_max  = np.array([   1.74,   1.57,   1.57,   2.97,   2.09,   4.10])
q_lim   = np.array([   2.97,   1.48,   1.22,   5.24,   2.27,   6.28])

# ---------------------------------------------------------------------------
# Estimated inertias, masses, link geometry
# ---------------------------------------------------------------------------
# Constant-component inertia per joint (kg m²)
I_const = np.array([ 30.0, 50.0, 20.0, 3.0, 1.0, 0.2])

# Viscous friction (Nm / (rad/s))
b_visc  = np.array([100.0, 80.0, 50.0, 10.0, 5.0, 2.0])

# Lengths used for the reach-dependent inertia and gravity (m)
L_upper = 1.28        # upper arm: shoulder (joint 2) to elbow (joint 3)
L_lower = 1.14        # forearm:    elbow to wrist
L_2_g   = 0.7         # CoM lever of mass beyond joint 2 (m)
L_3_g   = 0.6         # CoM lever of mass beyond joint 3 (m)

# Mass beyond each load-bearing joint (kg) — used for gravity torques
m_beyond_2 = 150.0 + 50.0 + 30.0 + 15.0 + 150.0   # forearm + 3 wrist + payload
m_beyond_3 =          50.0 + 30.0 + 15.0 + 150.0
g_grav     = 9.81


# ---------------------------------------------------------------------------
# M(q) — diagonal mass matrix, configuration-dependent on joints 1-3
# ---------------------------------------------------------------------------
def M_diag(q):
    """Diagonal of M(q) as a (6, 1) CasADi column."""
    # Joint 1 (base yaw): inertia about vertical axis grows with horizontal
    # reach of the arm. reach = projection of arm onto the horizontal plane.
    reach = L_upper * ca.cos(q[1]) + L_lower * ca.cos(q[1] + q[2])
    I_1   = I_const[0] + 200.0 * reach ** 2          # 30 … ~1200 kg m²

    # Joint 2 (shoulder pitch): forearm folding adds inertia roughly
    # proportional to (1 + cos(elbow)).
    I_2   = I_const[1] + 70.0 * (1.0 + ca.cos(q[2])) # 50 … 190 kg m²

    # Joint 3 (elbow pitch): mostly constant (forearm + wrist + payload), with
    # a small wrist-config tweak.
    I_3   = I_const[2] + 3.0  * (1.0 + ca.cos(q[4])) # ~20 … 26 kg m²

    # Joints 4-6: nominal constant inertia.
    I_4, I_5, I_6 = I_const[3], I_const[4], I_const[5]

    return ca.vertcat(I_1, I_2, I_3, I_4, I_5, I_6)


# ---------------------------------------------------------------------------
# g(q) — gravity-induced joint torques. Only joints 2 and 3 see gravity in
# their dominant configurations (1, 4, 5, 6 are aligned with — or symmetric
# about — the gravity direction in the simplification we use).
# ---------------------------------------------------------------------------
def g_torque(q):
    tau_g_2 = -m_beyond_2 * g_grav * L_2_g * ca.cos(q[1])
    tau_g_3 = -m_beyond_3 * g_grav * L_3_g * ca.cos(q[1] + q[2])
    return ca.vertcat(0.0, tau_g_2, tau_g_3, 0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Continuous-time dynamics → explicit Euler step
#   state X = [q; q̇] ∈ R^12, input U = τ ∈ R^6
# ---------------------------------------------------------------------------
nx, nu = 2 * n_q, n_q
_b_visc_dm = ca.DM(b_visc)


def dynamics_step(X_k, U_k, dt_):
    q   = X_k[:n_q]
    qd  = X_k[n_q:]
    qdd = (U_k - g_torque(q) - _b_visc_dm * qd) / M_diag(q)
    return ca.vertcat(q + dt_ * qd,
                      qd + dt_ * qdd)


# ---------------------------------------------------------------------------
# Initial state, goal, bounds
# ---------------------------------------------------------------------------
# Home pose: shoulder & elbow both at zero → upper arm and forearm both
# horizontal → maximum gravity load on joints 2 and 3 from the start.
q_start  = np.array([0.0,   0.0,  0.0,  0.0, 0.0, 0.0])
qd_start = np.zeros(n_q)
x0       = np.concatenate([q_start, qd_start])

# Goal pose: rotated base, shoulder lifted up, elbow folded — a non-trivial
# six-DOF move where joints 4-6 also have to repose.
q_goal   = np.array([1.5,  -0.8,  0.6,  0.5, 0.5, 0.3])
qd_goal  = np.zeros(n_q)
x_goal   = np.concatenate([q_goal, qd_goal])

x_lo = np.concatenate([-q_lim, -qd_max])
x_up = np.concatenate([ q_lim,  qd_max])
u_lo = -tau_max
u_up =  tau_max
