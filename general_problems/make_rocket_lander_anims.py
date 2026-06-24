"""
Trajectory animations (GIF) for the rocket-ascent and Moon-lander problems, for the
blog problem-statement blocks.  Solves each NLP with IPOPT (bound-scaled, so it converges
cleanly), then animates the solved trajectory.
"""
import os, sys
import numpy as np
import casadi as ca
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.environ.get("ASSETS_DIR", os.path.dirname(os.path.abspath(__file__)))  # default: in-place
IPO = ({"print_time": False}, {"nlp_scaling_method": "none", "print_level": 0, "sb": "yes", "tol": 1e-6})


# ---------------------------------------------------------------- rocket ----
def solve_rocket():
    sys.path.insert(0, os.path.join(ROOT, "rocket"))
    import rocket_problem as RP
    N, dt = RP.N, RP.dt
    yn, vn, mn, un = 1e5, 2e3, 3e5, 1e8
    xn = np.array([[yn], [vn], [mn]])
    opti = ca.Opti(); x = ca.repmat(ca.DM(xn), 1, N+1) * opti.variable(3, N+1); u = un * opti.variable(1, N)

    def f(X, uu):
        return ca.vertcat(X[1], uu/X[2] - RP.g_grav, -RP.alpha*uu)
    for k in range(N):
        opti.subject_to(x[:, k+1]/xn == (x[:, k] + f(x[:, k], u[0, k])*dt)/xn)
    opti.subject_to(x[:, 0]/xn == ca.vertcat(0, 0, RP.m0)/xn)
    opti.subject_to(x[0, N]/yn == RP.yT/yn)
    opti.subject_to(x[2, :]/mn >= RP.M_LO_ONLY/mn)
    opti.subject_to(u/un >= RP.U_LO_ONLY/un); opti.subject_to(u/un <= RP.u_max/un)
    opti.minimize((x[2, 0] - x[2, N])/mn)
    opti.set_initial(x[2, :], RP.m0)
    opti.solver("ipopt", *IPO); sol = opti.solve()
    return (np.arange(N+1)*dt, np.array(sol.value(x[0, :])).flatten(),
            np.array(sol.value(x[1, :])).flatten(), np.array(sol.value(x[2, :])).flatten(),
            np.array(sol.value(u)).flatten(), RP.yT, RP.u_max, RP.m0)


def anim_rocket():
    t, y, v, m, u, yT, umax, m0 = solve_rocket()
    uf = np.clip(np.append(u, 0)/umax, 0, 1)             # thrust fraction, padded
    fig = plt.figure(figsize=(10, 5.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[0.85, 1.5], hspace=0.5, wspace=0.3)
    axs = fig.add_subplot(gs[:, 0]); axy = fig.add_subplot(gs[0, 1]); axv = fig.add_subplot(gs[1, 1]); axm = fig.add_subplot(gs[2, 1])
    axs.set_xlim(-1, 1); axs.set_ylim(-6, yT/1e3*1.18); axs.set_xticks([]); axs.set_ylabel("altitude [km]")
    axs.axhline(0, color="0.4", lw=2); axs.axhline(yT/1e3, color="C2", ls="--", lw=1, label="target")
    axs.set_title("1-D rocket ascent", fontsize=11)
    flame, = axs.plot([], [], color="C1", lw=6, solid_capstyle="round", alpha=0.55)
    rocket, = axs.plot([], [], marker="^", ms=16, color="C3", ls="none")
    Lr = yT/1e3*0.11                                     # thrust-arrow length scale [km]
    thr = axs.quiver([0], [0], [0], [0], angles="xy", scale_units="xy", scale=1, color="C1",
                     width=0.03, headwidth=4, headlength=5, zorder=5, label="thrust")
    axs.legend(loc="lower right", fontsize=8)
    for ax, lbl in [(axy, "altitude [km]"), (axv, "velocity [m/s]"), (axm, "mass [kg]")]:
        ax.set_xlim(0, t[-1]); ax.grid(alpha=0.3); ax.set_ylabel(lbl, fontsize=9)
    axm.set_xlabel("time [s]")
    axy.set_ylim(0, yT/1e3*1.05); axv.set_ylim(v.min()*1.1, v.max()*1.1); axm.set_ylim(m.min()*0.97, m0*1.02)
    ly, = axy.plot([], [], "C3"); lv, = axv.plot([], [], "C0"); lm, = axm.plot([], [], "C4")

    def upd(i):
        yi = y[i]/1e3
        rocket.set_data([0], [yi]); flame.set_data([0, 0], [yi - 2 - 4*uf[i], yi - 0.5])
        thr.set_offsets([[0, yi]]); thr.set_UVC(0, uf[i]*Lr)     # thrust force: up, length ∝ |u|
        ly.set_data(t[:i+1], y[:i+1]/1e3); lv.set_data(t[:i+1], v[:i+1]); lm.set_data(t[:i+1], m[:i+1])
        return rocket, flame, thr, ly, lv, lm
    fr = list(range(0, len(t), 2)) + [len(t)-1]*18           # brief pause on the final frame
    FuncAnimation(fig, upd, frames=fr, interval=60).save(
        os.path.join(ASSETS, "rocket_ascent_anim.gif"), writer=PillowWriter(fps=18), dpi=90)
    plt.close(fig); print("saved rocket_ascent_anim.gif")


# ---------------------------------------------------------------- lander ----
def solve_lander():
    sys.path.insert(0, os.path.join(ROOT, "lander"))
    import lander_problem as LP
    N, dt, nx, nu = LP.N, LP.dt, LP.nx, LP.nu
    Sx = np.maximum(np.abs(LP.x_lo), np.abs(LP.x_up)); Su = np.maximum(np.abs(LP.u_lo), np.abs(LP.u_up))
    opti = ca.Opti(); Xs = opti.variable(nx, N+1); Us = opti.variable(nu, N)
    X = ca.DM(np.diag(Sx)) @ Xs; U = ca.DM(np.diag(Su)) @ Us
    opti.subject_to(X[:, 0] == LP.x0); opti.subject_to(X[:4, N] == LP.x_goal_pos_vel)
    for k in range(N):
        opti.subject_to(X[:, k+1] == LP.dynamics_step(X[:, k], U[:, k], dt))
    opti.minimize((X[4, 0] - X[4, N])/LP.m_init)
    for k in range(N+1):
        opti.subject_to(opti.bounded(LP.x_lo, X[:, k], LP.x_up))
    for k in range(N):
        opti.subject_to(opti.bounded(LP.u_lo, U[:, k], LP.u_up))
    Xi = np.zeros((nx, N+1)); Xi[4, :] = LP.m_init; Ui = np.zeros((nu, N)); Ui[1, :] = np.pi/2
    opti.set_initial(Xs, np.diag(1/Sx) @ Xi); opti.set_initial(Us, np.diag(1/Su) @ Ui)
    opti.solver("ipopt", *IPO); sol = opti.solve()
    return np.arange(N+1)*dt, np.array(sol.value(X)), np.array(sol.value(U)).reshape(nu, N), LP.T_max, LP.m_init


def anim_lander():
    t, X, U, Tmax, m0 = solve_lander()
    xk, yk, mk = X[0]/1e3, X[1]/1e3, X[4]
    Tm = np.append(U[0], 0)/Tmax; th = np.append(U[1], U[1, -1])
    spd = np.hypot(X[2], X[3])
    fig = plt.figure(figsize=(10.5, 5.4))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.5, 1.0], hspace=0.5, wspace=0.3)
    axt = fig.add_subplot(gs[:, 0]); ay = fig.add_subplot(gs[0, 1]); av = fig.add_subplot(gs[1, 1]); am = fig.add_subplot(gs[2, 1])
    xpad = 0.06*(xk.max()-xk.min()) + 1; ypad = 0.06*yk.max() + 1
    axt.set_xlim(xk.min()-xpad, xk.max()+xpad); axt.set_ylim(min(yk.min(), 0)-1, yk.max()+ypad)
    axt.set_aspect("equal", adjustable="box")
    axt.axhline(0, color="0.4", lw=2); axt.plot(0, 0, marker="*", ms=16, color="C2", label="target")
    axt.set_xlabel("x [km]"); axt.set_ylabel("y [km]"); axt.set_title("2-D Moon-lander descent", fontsize=11)
    axt.grid(alpha=0.3)
    path, = axt.plot([], [], "C0", lw=1.3, alpha=0.7); lander, = axt.plot([], [], marker="v", ms=13, color="C3", ls="none")
    thr = axt.quiver([0], [0], [0], [0], angles="xy", scale_units="xy", scale=1, color="C1",
                     width=0.011, headwidth=4, headlength=5, zorder=6, label="thrust")
    axt.legend(loc="upper right", fontsize=8)
    for ax, lbl, dat in [(ay, "altitude [km]", yk), (av, "speed [m/s]", spd), (am, "mass [kg]", mk)]:
        ax.set_xlim(0, t[-1]); ax.grid(alpha=0.3); ax.set_ylabel(lbl, fontsize=9); ax.set_ylim(min(dat.min()*0.97, 0), dat.max()*1.05)
    am.set_xlabel("time [s]")
    la, = ay.plot([], [], "C0"); ls, = av.plot([], [], "C3"); lm, = am.plot([], [], "C4")
    L = 0.10*(yk.max())                                  # thrust arrow scale (km)

    def upd(i):
        lander.set_data([xk[i]], [yk[i]]); path.set_data(xk[:i+1], yk[:i+1])
        thr.set_offsets([[xk[i], yk[i]]])                       # thrust force: +(cosθ, sinθ)
        thr.set_UVC(Tm[i]*L*np.cos(th[i]), Tm[i]*L*np.sin(th[i]))
        la.set_data(t[:i+1], yk[:i+1]); ls.set_data(t[:i+1], spd[:i+1]); lm.set_data(t[:i+1], mk[:i+1])
        return lander, path, thr, la, ls, lm
    fr = list(range(0, len(t), 2)) + [len(t)-1]*18           # brief pause on the final frame
    FuncAnimation(fig, upd, frames=fr, interval=60).save(
        os.path.join(ASSETS, "lander_descent_anim.gif"), writer=PillowWriter(fps=18), dpi=90)
    plt.close(fig); print("saved lander_descent_anim.gif")


os.makedirs(ASSETS, exist_ok=True)
anim_rocket()
anim_lander()
print("done →", ASSETS)
