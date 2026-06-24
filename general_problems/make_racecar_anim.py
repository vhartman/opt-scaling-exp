"""
Racecar MPCC animation — closed-loop lap around the racetrack (loops as a GIF).

Reuses the FAST warm-started damped-SQP closed loop from
general_problems/mpc_loop_masspoint_racetrack.py (OSQP, ~5 iters/step) — far cheaper
than full IPOPT per step — by exec'ing its setup prefix, then running the receding-
horizon loop and storing the full racecar state for the animation.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib.patches import Polygon                   # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.environ.get("ASSETS_DIR", os.path.dirname(os.path.abspath(__file__)))  # default: in-place
os.makedirs(ASSETS, exist_ok=True)
SCRIPT = os.path.join(ROOT, "general_problems", "mpc_loop_masspoint_racetrack.py")

os.environ["MPC_SYSTEM"] = "racecar"
os.environ["MPC_TRACK"] = "racetrack"
os.environ["MPC_STEPS"] = "150"
for m in [k for k in sys.modules if "nmpcc" in k]:
    del sys.modules[m]

src = open(SCRIPT).read().splitlines()
cut = next(i for i, l in enumerate(src) if l.startswith("CASES ="))
ns = {"__name__": "_loop", "__file__": SCRIPT}
exec(compile("\n".join(src[:cut]), SCRIPT, "exec"), ns)

P, lib, sqp_step, shift = ns["P"], ns["lib"], ns["sqp_step"], ns["shift"]
S_SCALED, SQP_SOLVERS, dt, N_STEPS = ns["S_SCALED"], ns["SQP_SOLVERS"], ns["dt"], ns["N_STEPS"]
make_solver = SQP_SOLVERS["OSQP"]
theta_max = float(P._theta_range[1])

# --- drive a lap (fast warm-started SQP) ---
lib.x0_mp = P.x0_mp.copy(); lib.x0_p = P.x0_p.copy()
state = lib.make_initial_guess()
traj = [P.x0_mp.copy()]
print(f"racetrack lap (SQP/OSQP): theta_max={theta_max:.2f}, dt={dt}")
for t in range(N_STEPS):
    r = sqp_step(make_solver, S_SCALED, state, None, 1.0)
    if r is None:
        print(f"  step {t}: SQP step failed — ending lap"); break
    U, Up = r["state"][1], r["state"][3]
    x_mp = np.array(P.dynamics_step(lib.x0_mp, U[:, 0], dt)).flatten()
    x_p = np.array(P.progress_step(lib.x0_p, Up[:, 0], dt)).flatten()
    lib.x0_mp = x_mp; lib.x0_p = x_p
    traj.append(x_mp.copy()); state = shift(r["state"])
    if t % 20 == 0:
        print(f"  step {t}: theta={x_p[0]:.2f}  v={x_mp[3]:.2f}")
    if x_p[0] >= theta_max * 0.985:
        print(f"  lap complete at step {t}, theta={x_p[0]:.2f}"); break
traj = np.array(traj)
cx, cy, cphi, cv = traj[:, 0], traj[:, 1], traj[:, 2], traj[:, 3]
print(f"lap: {len(traj)} steps")

# --- track geometry (centerline ± width) ---
ths = np.linspace(P._theta_range[0], theta_max, 600)
center = np.array([np.array(P.ref_path_np(th)).flatten()[:2] for th in ths])
tang = np.gradient(center, axis=0); tang /= (np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9)
norm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
left, right = center + P.track_width * norm, center - P.track_width * norm

# --- animate ---
fig, ax = plt.subplots(figsize=(8.2, 7.4))
ax.add_patch(Polygon(np.vstack([left, right[::-1]]), closed=True, facecolor="0.88", edgecolor="none", zorder=0))
ax.plot(left[:, 0], left[:, 1], "k", lw=1.2); ax.plot(right[:, 0], right[:, 1], "k", lw=1.2)
ax.plot(center[:, 0], center[:, 1], "0.6", ls="--", lw=0.8, zorder=1)
ax.plot(center[0, 0], center[0, 1], marker="s", ms=9, color="C2", zorder=2, label="start/finish")
allx = np.r_[left[:, 0], right[:, 0]]; ally = np.r_[left[:, 1], right[:, 1]]
mx = 0.06*(allx.max()-allx.min()); my = 0.06*(ally.max()-ally.min())
ax.set_xlim(allx.min()-mx, allx.max()+mx); ax.set_ylim(ally.min()-my, ally.max()+my)
ax.set_aspect("equal", adjustable="box"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
ax.set_title("MPCC racecar — closed-loop lap"); ax.grid(alpha=0.3)
trail, = ax.plot([], [], "C0", lw=1.7, alpha=0.85, zorder=3)
car, = ax.plot([], [], marker="o", ms=10, color="C3", zorder=5)
L = 0.06*(allx.max()-allx.min())
head = ax.quiver([0], [0], [0], [0], angles="xy", scale_units="xy", scale=1, color="C3",
                 width=0.008, headwidth=4, headlength=5, zorder=5, label="heading / speed")
ax.legend(loc="upper right", fontsize=9)
vmax = max(cv.max(), 1e-6)


def upd(i):
    car.set_data([cx[i]], [cy[i]]); trail.set_data(cx[:i+1], cy[:i+1])
    head.set_offsets([[cx[i], cy[i]]])
    head.set_UVC(L*(cv[i]/vmax)*np.cos(cphi[i]), L*(cv[i]/vmax)*np.sin(cphi[i]))
    return car, trail, head


FuncAnimation(fig, upd, frames=range(len(traj)), interval=60).save(
    os.path.join(ASSETS, "racecar_lap_anim.gif"), writer=PillowWriter(fps=20), dpi=90)
plt.close(fig); print("saved racecar_lap_anim.gif")
