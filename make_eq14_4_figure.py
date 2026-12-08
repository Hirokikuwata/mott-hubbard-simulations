#!/usr/bin/env python3
"""Visual diagram of Eq. (14.4):
  Left:  2-body scattering vertex (k4 up, k3 dn) -> (k1 up, k2 dn) with constant amplitude U/N_s
  Right: Normal (G = 0) vs. Umklapp (G != 0) scattering on the 2D half-filled Fermi surface.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle

OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "sec14_1_eq14_4_scattering.png")
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))

# -------------------------------------------------------------------------
# Left panel: 2-body scattering vertex for Eq. (14.4)
# -------------------------------------------------------------------------
ax = axes[0]

# Incoming legs (bottom -> center)
ax.annotate("", xy=(-0.06, -0.06), xytext=(-1.15, -1.15),
            arrowprops=dict(arrowstyle="-|>", color="#dc2626", lw=2.4, mutation_scale=16))
ax.annotate("", xy=(0.06, -0.06), xytext=(1.15, -1.15),
            arrowprops=dict(arrowstyle="-|>", color="#2563eb", lw=2.4, mutation_scale=16))

# Outgoing legs (center -> top)
ax.annotate("", xy=(-1.15, 1.15), xytext=(-0.06, 0.06),
            arrowprops=dict(arrowstyle="-|>", color="#dc2626", lw=2.4, mutation_scale=16))
ax.annotate("", xy=(1.15, 1.15), xytext=(0.06, 0.06),
            arrowprops=dict(arrowstyle="-|>", color="#2563eb", lw=2.4, mutation_scale=16))

# Contact interaction vertex dot
vertex = Circle((0, 0), 0.14, facecolor="#f59e0b", edgecolor="#92400e", lw=2.0, zorder=5)
ax.add_patch(vertex)
ax.text(0.24, 0.0, r"$\dfrac{U}{N_s}$ (const.)", fontsize=11.5, fontweight="bold",
        color="#92400e", va="center", ha="left")

# Momentum & operator labels
ax.text(-1.22, -1.25, r"$c_{\mathbf{k}_4\uparrow}$" + "\n" + r"($\mathbf{k}_4, \uparrow$ in)",
        color="#b91c1c", fontsize=10.5, ha="center", va="top")
ax.text(1.22, -1.25, r"$c_{\mathbf{k}_3\downarrow}$" + "\n" + r"($\mathbf{k}_3, \downarrow$ in)",
        color="#1d4ed8", fontsize=10.5, ha="center", va="top")
ax.text(-1.22, 1.25, r"$c^\dagger_{\mathbf{k}_1\uparrow}$" + "\n" + r"($\mathbf{k}_1, \uparrow$ out)",
        color="#b91c1c", fontsize=10.5, ha="center", va="bottom")
ax.text(1.22, 1.25, r"$c^\dagger_{\mathbf{k}_2\downarrow}$" + "\n" + r"($\mathbf{k}_2, \downarrow$ out)",
        color="#1d4ed8", fontsize=10.5, ha="center", va="bottom")

# Time arrow on left
ax.annotate("", xy=(-1.85, 0.9), xytext=(-1.85, -0.9),
            arrowprops=dict(arrowstyle="->", color="#6b7280", lw=1.6))
ax.text(-1.95, 0.0, "Time", rotation=90, va="center", ha="right", color="#4b5563", fontsize=9.5)

# Conservation box at bottom
ax.text(0.0, -1.85,
        r"$\mathbf{k}_1 + \mathbf{k}_2 = \mathbf{k}_3 + \mathbf{k}_4 + \mathbf{G}$" + "\n"
        + r"($\mathbf{G}=\mathbf{0}$: Normal,  $\mathbf{G}\neq\mathbf{0}$: Umklapp)",
        ha="center", va="center", fontsize=9.8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc", edgecolor="#cbd5e1"))

ax.set_xlim(-2.2, 2.0)
ax.set_ylim(-2.25, 1.95)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title(r"Eq. (14.4) Contact Scattering Vertex ($\uparrow$ & $\downarrow$)", fontsize=11, pad=6)

# -------------------------------------------------------------------------
# Right panel: Normal vs. Umklapp in 2D 1st BZ (half-filled Fermi surface)
# -------------------------------------------------------------------------
ax = axes[1]
pi = np.pi

# 1st BZ square
bz = Polygon([(-pi, -pi), (pi, -pi), (pi, pi), (-pi, pi)], closed=True,
             facecolor="#f9fafb", edgecolor="#374151", lw=1.5, ls="--", zorder=1)
ax.add_patch(bz)
# Half-filled Fermi surface diamond
fs = Polygon([(pi, 0), (0, pi), (-pi, 0), (0, -pi)], closed=True,
             facecolor="#dbeafe", edgecolor="#2563eb", lw=1.8, alpha=0.55, zorder=2)
ax.add_patch(fs)
ax.axhline(0, color="#9ca3af", lw=0.8, zorder=2)
ax.axvline(0, color="#9ca3af", lw=0.8, zorder=2)

# Normal process (green): k4=(-0.55, 0.45)pi, k3=(0.45, -0.55)pi -> k1=(-0.15, 0.85)pi, k2=(0.05, -0.95)pi?
# Simpler symmetric normal: k4=(-0.6, 0.4)pi, k3=(-0.2, -0.8)pi -> sum = (-0.8, -0.4)pi
#                          k1=(-0.8, 0.2)pi, k2=(0.0, -0.6)pi  -> wait keep on FS: |kx|+|ky|=1
# On FS: k4=(-0.6, 0.4), k3=(0.2, -0.8) -> sum = (-0.4, -0.4)
#        k1=(-0.8, 0.2), k2=(0.4, -0.6) -> sum = (-0.4, -0.4)! Exact G = 0!
k4_n = np.array([-0.6, 0.4]) * pi
k3_n = np.array([0.2, -0.8]) * pi
k1_n = np.array([-0.8, 0.2]) * pi
k2_n = np.array([0.4, -0.6]) * pi

ax.annotate("", xy=k1_n, xytext=k4_n,
            arrowprops=dict(arrowstyle="-|>", color="#059669", lw=2.0, mutation_scale=13), zorder=5)
ax.annotate("", xy=k2_n, xytext=k3_n,
            arrowprops=dict(arrowstyle="-|>", color="#059669", lw=2.0, mutation_scale=13), zorder=5)
ax.scatter([k4_n[0], k3_n[0]], [k4_n[1], k3_n[1]], color="#059669", s=45, zorder=6)
ax.text(-0.52 * pi, 0.50 * pi, r"Normal ($\mathbf{G}=\mathbf{0}$)", color="#047857",
        fontsize=9.2, fontweight="bold", ha="center")
ax.text(k4_n[0] + 0.08 * pi, k4_n[1] - 0.06 * pi, r"$\mathbf{k}_4$", color="#047857", fontsize=9)
ax.text(k1_n[0] - 0.18 * pi, k1_n[1] + 0.05 * pi, r"$\mathbf{k}_1$", color="#047857", fontsize=9)
ax.text(k3_n[0] - 0.16 * pi, k3_n[1] - 0.10 * pi, r"$\mathbf{k}_3$", color="#047857", fontsize=9)
ax.text(k2_n[0] + 0.06 * pi, k2_n[1] - 0.08 * pi, r"$\mathbf{k}_2$", color="#047857", fontsize=9)

# Umklapp process (red): both on upper-right edge -> both scatter to lower-left edge!
# k4=(0.6, 0.4)pi, k3=(0.4, 0.6)pi -> sum = (1.0, 1.0)pi
# k1=(-0.4, -0.6)pi, k2=(-0.6, -0.4)pi -> sum = (-1.0, -1.0)pi
# Difference: (k1+k2) - (k3+k4) = (-2pi, -2pi) = -G != 0! (Both shifted by -Q = (-pi,-pi)!)
k4_u = np.array([0.65, 0.35]) * pi
k3_u = np.array([0.35, 0.65]) * pi
k1_u = np.array([-0.35, -0.65]) * pi
k2_u = np.array([-0.65, -0.35]) * pi

ax.annotate("", xy=k1_u, xytext=k4_u,
            arrowprops=dict(arrowstyle="-|>", color="#dc2626", lw=2.0, ls="--", mutation_scale=13), zorder=5)
ax.annotate("", xy=k2_u, xytext=k3_u,
            arrowprops=dict(arrowstyle="-|>", color="#dc2626", lw=2.0, ls="--", mutation_scale=13), zorder=5)
ax.scatter([k4_u[0], k3_u[0]], [k4_u[1], k3_u[1]], color="#dc2626", s=45, zorder=6)
ax.text(0.55 * pi, 0.82 * pi, r"Umklapp ($\Delta\mathbf{K} = 2\mathbf{Q} = \mathbf{G}$)",
        color="#b91c1c", fontsize=9.0, fontweight="bold", ha="center")
ax.text(k4_u[0] + 0.08 * pi, k4_u[1] + 0.04 * pi, r"$\mathbf{k}_4$", color="#b91c1c", fontsize=9)
ax.text(k3_u[0] + 0.08 * pi, k3_u[1] + 0.04 * pi, r"$\mathbf{k}_3$", color="#b91c1c", fontsize=9)
ax.text(k1_u[0] - 0.14 * pi, k1_u[1] - 0.13 * pi, r"$\mathbf{k}_1$", color="#b91c1c", fontsize=9)
ax.text(k2_u[0] - 0.18 * pi, k2_u[1] - 0.10 * pi, r"$\mathbf{k}_2$", color="#b91c1c", fontsize=9)

ax.set_xticks([-pi, 0, pi])
ax.set_xticklabels([r"$-\pi/a$", r"$0$", r"$\pi/a$"], fontsize=10)
ax.set_yticks([-pi, 0, pi])
ax.set_yticklabels([r"$-\pi/a$", r"$0$", r"$\pi/a$"], fontsize=10)
ax.set_xlabel(r"$k_x$", fontsize=11)
ax.set_ylabel(r"$k_y$", fontsize=11)
ax.set_xlim(-1.18 * pi, 1.18 * pi)
ax.set_ylim(-1.18 * pi, 1.18 * pi)
ax.set_aspect("equal")
ax.set_title("Normal vs. Umklapp Scattering on the Fermi Surface", fontsize=11, pad=6)

fig.tight_layout()
fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {OUT_PATH}")
