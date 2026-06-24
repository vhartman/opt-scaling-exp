"""
Robot-arm energy-minimisation animation: a stylized 3-D arm (base yaw q0 + shoulder q1 +
elbow q2, FK'd from joint angles + link lengths) reaching from home to goal, next to a
dashboard of all 6 joint angles / torques / energy.  The 3-D view shows the big base-yaw
swing (q0: 0 → 1.5 rad) that the 2-D side view missed; the wrist (q4-6) is orientation only.

NB schematic: the model defines DYNAMICS (diagonal inertia, gravity on joints 2-3), not a
calibrated kinematic chain, so base height / wrist geometry are assumed.
"""
import os, sys
import numpy as np
import casadi as ca
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.environ.get("ASSETS_DIR", os.path.dirname(os.path.abspath(__file__)))  # default: in-place
os.makedirs(ASSETS, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, "manipulator"))
import manipulator_energy_problem as M                   # noqa: E402
from manipulator_problem import L_upper, L_lower          # noqa: E402

N, dt, n_q, nu, nx, OFF_E = M.N, M.dt, M.n_q, M.nu, M.nx, M.OFF_E
H_BASE = 0.9


def solve():
    Sx = np.concatenate([np.maximum(np.abs(M.x_lo_mech), np.abs(M.x_up_mech)), [M.E0]])
    Su = M.tau_max
    opti = ca.Opti(); Xs = opti.variable(nx, N+1); Us = opti.variable(nu, N)
    X = ca.DM(np.diag(Sx)) @ Xs; U = ca.DM(np.diag(Su)) @ Us
    opti.subject_to(X[:, 0] == M.x0); opti.subject_to(X[:2*n_q, N] == M.x_goal_mech)
    cost = 0
    for k in range(N):
        opti.subject_to(X[:, k+1] == M.dynamics_step(X[:, k], U[:, k], dt))
        cost += M.TORQUE_REG * ca.sumsqr(U[:, k] / M.tau_max)
    cost += -X[OFF_E, N] / M.E0
    opti.minimize(cost)
    for k in range(N+1):
        opti.subject_to(opti.bounded(M.x_lo, X[:, k], M.x_up))
    for k in range(N):
        opti.subject_to(opti.bounded(M.u_lo, U[:, k], M.u_up))
    q0, qg = M.x0[:n_q], M.x_goal_mech[:n_q]
    Xi = np.zeros((nx, N+1))
    for k in range(N+1):
        Xi[:n_q, k] = q0 + (qg - q0) * k / N
    Xi[OFF_E, :] = M.E0
    opti.set_initial(Xs, np.diag(1.0/Sx) @ Xi)
    opti.solver("ipopt", {"print_time": False},
                {"nlp_scaling_method": "none", "print_level": 0, "sb": "yes", "tol": 1e-6, "max_iter": 1500})
    sol = opti.solve()
    return np.array(sol.value(X)), np.array(sol.value(U))


def fk3d(q0, q1, q2):
    """base -> shoulder -> elbow -> wrist in 3-D. Yaw q0 about z; pitch via -sin (q1<0 lifts up)."""
    horiz = np.array([np.cos(q0), np.sin(q0), 0.0]); up = np.array([0, 0, 1.0])
    sh = np.array([0, 0, H_BASE])
    e = sh + L_upper * (np.cos(q1)*horiz - np.sin(q1)*up)
    w = e + L_lower * (np.cos(q1+q2)*horiz - np.sin(q1+q2)*up)
    return np.array([[0, 0, 0.0], sh, e, w])


def _Rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
def _Ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def tool_frame(qv):
    """End-effector orientation frame: arm orientation at the wrist composed with the
    3-DOF spherical wrist (roll-pitch-roll from joints q4,q5,q6). Columns = tool x/y/z axes."""
    q0, q1, q2, q3, q4, q5 = qv
    horiz = np.array([np.cos(q0), np.sin(q0), 0.0]); up = np.array([0, 0, 1.0])
    z = np.cos(q1+q2)*horiz - np.sin(q1+q2)*up; z /= np.linalg.norm(z)        # forearm = approach axis
    x = up - up.dot(z)*z
    if np.linalg.norm(x) < 1e-6:
        x = horiz - horiz.dot(z)*z
    x /= np.linalg.norm(x); y = np.cross(z, x)
    return np.column_stack([x, y, z]) @ (_Rz(q3) @ _Ry(q4) @ _Rz(q5))


X, U = solve()
t = np.arange(N+1) * dt
q = X[:n_q]; E = X[OFF_E]
print(f"solved: energy used = {X[OFF_E,0]-X[OFF_E,-1]:.3e} J of E0={M.E0:.0e}")
P_all = np.array([fk3d(q[0, i], q[1, i], q[2, i]) for i in range(N+1)])       # (N+1, 4, 3)
F_all = np.array([tool_frame(q[:, i]) for i in range(N+1)])                   # (N+1, 3, 3) tool frames

fig = plt.figure(figsize=(13, 6.4))
gs = fig.add_gridspec(3, 2, width_ratios=[1.45, 1.0], hspace=0.55, wspace=0.22)
axA = fig.add_subplot(gs[:, 0], projection="3d")
aq = fig.add_subplot(gs[0, 1]); aT = fig.add_subplot(gs[1, 1]); aE = fig.add_subplot(gs[2, 1])

# 3-D arm bounds: a centered cube covering all poses + the floor
pts = P_all.reshape(-1, 3)
lo = np.minimum(pts.min(0), [pts[:, 0].min(), pts[:, 1].min(), 0.0])
hi = pts.max(0); c = (lo+hi)/2; half = (hi-lo).max()/2 + 0.55
axA.set_xlim(c[0]-half, c[0]+half); axA.set_ylim(c[1]-half, c[1]+half); axA.set_zlim(min(c[2]-half, 0), c[2]+half)
axA.set_box_aspect((1, 1, 1)); axA.view_init(elev=22, azim=-58)
axA.set_xlabel("x [m]"); axA.set_ylabel("y [m]"); axA.set_zlabel("z [m]")
axA.set_title("6-DOF arm — energy-minimising reach (schematic 3-D)", fontsize=10)
fl = half*1.25
axA.add_collection3d(Poly3DCollection([[(c[0]-fl, c[1]-fl, 0), (c[0]+fl, c[1]-fl, 0),
                                        (c[0]+fl, c[1]+fl, 0), (c[0]-fl, c[1]+fl, 0)]],
                                      color="0.9", alpha=0.35))
for pose, col, lab in [(P_all[0], "0.6", "home"), (P_all[-1], "C2", "goal")]:
    axA.plot(pose[:, 0], pose[:, 1], pose[:, 2], "-", color=col, lw=3, alpha=0.4, label=lab)
arm, = axA.plot([], [], [], "-o", color="C3", lw=5, ms=7, zorder=5)
ee, = axA.plot([], [], [], marker="s", ms=7, color="0.3", zorder=6)
TRI = 0.45
tri = [axA.plot([], [], [], color=c, lw=2.5, zorder=7)[0] for c in ("tab:red", "tab:green", "tab:blue")]
axA.plot([], [], [], color="0.3", lw=2.5, label="wrist tool frame (q4-6)")          # legend proxy
axA.legend(loc="upper left", fontsize=8)

cols = plt.cm.viridis(np.linspace(0, 1, n_q))
for j in range(n_q):
    aq.plot(t, q[j], color=cols[j], lw=1); aT.plot(t[:-1], U[j], color=cols[j], lw=1)
aq.set_ylabel("joint angle [rad]", fontsize=9); aT.set_ylabel("torque [Nm]", fontsize=9)
aE.plot(t, E, "C4", lw=1.5); aE.set_ylabel("energy [J]", fontsize=9); aE.set_xlabel("time [s]")
for ax in (aq, aT, aE):
    ax.set_xlim(0, t[-1]); ax.grid(alpha=0.3)
qc, = aq.plot([], [], "k", lw=1, alpha=0.5); Tc, = aT.plot([], [], "k", lw=1, alpha=0.5); Ec, = aE.plot([], [], "k", lw=1, alpha=0.5)


def upd(i):
    p = P_all[i]; arm.set_data(p[:, 0], p[:, 1]); arm.set_3d_properties(p[:, 2])
    w = p[3]; ee.set_data([w[0]], [w[1]]); ee.set_3d_properties([w[2]])
    R = F_all[i]
    for k, ln in enumerate(tri):                                      # wrist orientation triad (q4-6)
        tip = w + TRI * R[:, k]
        ln.set_data([w[0], tip[0]], [w[1], tip[1]]); ln.set_3d_properties([w[2], tip[2]])
    for cur, ax in [(qc, aq), (Tc, aT), (Ec, aE)]:
        ylo, yhi = ax.get_ylim(); cur.set_data([t[i], t[i]], [ylo, yhi])
    return (arm, ee, *tri, qc, Tc, Ec)


frames = [0]*4 + list(range(N+1)) + [N]*18                # brief hold at home, longer pause at the goal (at rest)
FuncAnimation(fig, upd, frames=frames, interval=80).save(
    os.path.join(ASSETS, "robotarm_energy_anim.gif"), writer=PillowWriter(fps=14), dpi=92)
plt.close(fig); print("saved robotarm_energy_anim.gif (3D)")
