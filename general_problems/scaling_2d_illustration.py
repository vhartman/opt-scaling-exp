"""
2-D geometric illustration of REDUCIBLE vs IRREDUCIBLE conditioning.

The iteration-count *experiment* doesn't show much in 2-D (any 2-var QP solves in
a handful of solver iterations). But the *geometry* is the whole point, and 2-D
draws it perfectly. A quadratic cost 0.5 xᵀH x has elliptical level sets; a
first-order method (steepest descent, the conceptual analogue of OSQP) zigzags
when the ellipse is eccentric and goes straight when it's a circle.

Diagonal (variable) scaling rescales the axes — it can turn an AXIS-ALIGNED
ellipse into a circle (REDUCIBLE: fixed), but it CANNOT un-rotate a TILTED
ellipse (IRREDUCIBLE: not fixed). That is exactly why scaling collapses the
disparity-driven iterations but leaves the irreducible conditioning untouched.

2x2 figure: rows = {reducible, irreducible}, cols = {unscaled, diagonally scaled}.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

KAPPA = 25.0                       # eccentricity (condition number of H)


def steepest_descent(H, x0, iters=500, tol=1e-7):
    """Exact-line-search GD on 0.5 xᵀH x (min at 0). Returns the iterate path."""
    xs = [x0.copy()]
    x = x0.copy()
    for _ in range(iters):
        g = H @ x
        if np.linalg.norm(g) < tol:
            break
        x = x - (g @ g) / (g @ H @ g) * g
        xs.append(x.copy())
    return np.array(xs)


def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


# Reducible: axis-aligned ellipse.   Irreducible: the SAME ellipse, rotated 40°.
H_reducible   = np.diag([1.0, KAPPA])
R = rot(np.deg2rad(40))
H_irreducible = R @ np.diag([1.0, KAPPA]) @ R.T

x0 = np.array([1.0, 1.0])

# Rotate the START STATE by the same 40° as the ellipse, so the start sits at the same
# place relative to the bowl in both rows (only the orientation differs, not the setup).
cases = [
    ("reducible (axis-aligned)",   H_reducible,   x0),
    ("irreducible (tilted 40°)",   H_irreducible, R @ x0),
]

def transforms(H):
    """Three changes of variables x = T y, as matrices T."""
    T_id  = np.eye(2)
    T_diag = np.diag(1.0 / np.sqrt(np.diag(H)))                 # diagonal (axis stretch)
    w, V = np.linalg.eigh(H)
    T_aff = V @ np.diag(1.0 / np.sqrt(w))                       # affine whitening: TᵀHT = I
    return [("unscaled", T_id),
            ("diagonal scaling", T_diag),
            ("affine (whitening)", T_aff)]


def newton_path(H, x0):
    """One Newton step on 0.5 xᵀH x: x ← x − H⁻¹∇ = 0, for ANY H (rotation included).
    The H⁻¹ pre-multiply IS the affine whitening — done implicitly, in original coords."""
    return np.array([x0, x0 - np.linalg.solve(H, H @ x0)])


# Columns: top line = method, bottom line = how the problem is scaled.
METHODS  = ["GD", "GD", "GD", "2nd order"]
SCALINGS = ["unscaled", "diagonal scaling", "affine whitening", "unscaled"]


def _draw(ax, Hs, path, color):
    lim = 1.4 * max(np.abs(path).max(), 1e-9)
    gx = np.linspace(-lim, lim, 300)
    X, Y = np.meshgrid(gx, gx)
    Z = 0.5 * (Hs[0, 0] * X**2 + 2 * Hs[0, 1] * X * Y + Hs[1, 1] * Y**2)
    ax.contour(X, Y, Z, levels=np.linspace(Z.min(), Z.max(), 22), colors="0.7", linewidths=0.8)
    ax.plot(path[:, 0], path[:, 1], "o-", color=color, markersize=3, lw=1.2)
    ax.plot(0, 0, "k*", markersize=12)
    n = len(path) - 1
    ax.text(0.05, 0.95, f"{n} step" + ("" if n == 1 else "s"), transform=ax.transAxes,
            va="top", ha="left", fontsize=15, color="0.25",
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1))
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])


def build(with_title, outname):
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    for i, (name, H, x0c) in enumerate(cases):
        Ts = transforms(H)                                 # 3 first-order (GD) transforms
        for j in range(4):
            ax = axes[i, j]
            if j < 3:                                      # GD in transformed coords
                T = Ts[j][1]; Hs = T.T @ H @ T
                _draw(ax, Hs, steepest_descent(Hs, np.linalg.solve(T, x0c)), "C3")
            else:                                          # 2nd-order step on the ORIGINAL problem
                _draw(ax, H, newton_path(H, x0c), "C0")
            if i == 0:                                     # method bold, scaling beneath in normal weight
                ax.set_title(METHODS[j], fontsize=13, fontweight="bold", pad=22)
                ax.text(0.5, 1.02, SCALINGS[j], transform=ax.transAxes,
                        ha="center", va="bottom", fontsize=11)
        axes[i, 0].set_ylabel(name, rotation=90, fontsize=12.5, labelpad=10)
    if with_title:
        fig.suptitle("Diagonal scaling stretches axes — it circularises the axis-aligned ellipse but "
                     "not the tilted one; full affine whitening (T=H^-1/2) circularises both.\nA "
                     "second-order (Newton / interior-point) step does that whitening for free: "
                     "x ← x − H⁻¹∇ lands on the optimum in ONE step for ANY rotation.", fontsize=12)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), outname)
    fig.savefig(out, dpi=130); print(f"Saved {out}")
    plt.close(fig)


build(True,  "scaling_2d_illustration.png")
build(False, "scaling_2d_illustration_notitle.png")
