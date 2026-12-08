#!/usr/bin/env python3
"""Generate a publication-quality Slater mechanism / Reduced Brillouin Zone (RBZ) figure
corresponding to Textbook Fig. 14.1 (p. 308):
  Left:  2D bipartite square lattice (A/B sublattices, original vs. doubled magnetic unit cell)
  Right: Original 1st BZ [-pi/a, pi/a]^2, folded RBZ |kx|+|ky| <= pi/a (= half-filled Fermi surface),
         and nesting vector Q = (pi/a, pi/a).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "sec14_2_rbz_slater.png")
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.7))

# -------------------------------------------------------------------------
# Left panel: Real space (2D bipartite square lattice, A/B sublattices)
# -------------------------------------------------------------------------
ax = axes[0]
xs = np.arange(-2, 3)
ys = np.arange(-2, 3)

# Grid lines
for x in xs:
    ax.plot([x, x], [-2.3, 2.3], color="#cccccc", lw=1.0, zorder=1)
for y in ys:
    ax.plot([-2.3, 2.3], [y, y], color="#cccccc", lw=1.0, zorder=1)

# Original unit cell (1x1)
orig_cell = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)], closed=True,
                    facecolor="#dbeafe", edgecolor="#2563eb", lw=1.6, ls="--", alpha=0.55, zorder=2,
                    label="Original unit cell ($a^2$)")
ax.add_patch(orig_cell)

# Doubled magnetic unit cell (rotated 45 deg, area = 2 a^2)
mag_cell = Polygon([(-1, 0), (0, -1), (1, 0), (0, 1)], closed=True,
                   facecolor="#fef3c7", edgecolor="#d97706", lw=2.0, alpha=0.45, zorder=2,
                   label="Magnetic unit cell ($2a^2$)")
ax.add_patch(mag_cell)

# Plot A and B sites with spin arrows
for x in xs:
    for y in ys:
        is_A = ((x + y) % 2 == 0)
        if is_A:
            ax.scatter(x, y, s=110, facecolor="#dc2626", edgecolor="k", lw=0.8, zorder=4)
            ax.annotate("", xy=(x, y + 0.36), xytext=(x, y - 0.12),
                        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.6), zorder=5)
        else:
            ax.scatter(x, y, s=110, facecolor="#2563eb", edgecolor="k", lw=0.8, zorder=4)
            ax.annotate("", xy=(x, y - 0.36), xytext=(x, y + 0.12),
                        arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.6), zorder=5)

# Labels for A, B, and lattice constant a
ax.text(-2.0, 2.50, r"A ($\uparrow$)", color="#b91c1c", fontsize=10, fontweight="bold", ha="center")
ax.text(-1.0, 2.50, r"B ($\downarrow$)", color="#1d4ed8", fontsize=10, fontweight="bold", ha="center")
ax.annotate("", xy=(2.0, -2.28), xytext=(1.0, -2.28),
            arrowprops=dict(arrowstyle="<->", color="k", lw=1.2))
ax.text(1.5, -2.42, r"$a$", ha="center", va="top", fontsize=10.5)

ax.set_xlim(-2.55, 2.55)
ax.set_ylim(-2.72, 2.82)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title(r"Real Space: Néel Order ($A/B$ Sublattices)", fontsize=11, pad=8)
ax.legend(loc="lower left", fontsize=8.5, framealpha=0.92)

# -------------------------------------------------------------------------
# Right panel: Reciprocal space (1st BZ, Folded RBZ, Nesting vector Q)
# -------------------------------------------------------------------------
ax = axes[1]
pi = np.pi

# Original 1st BZ square [-pi, pi]^2
bz_sq = Polygon([(-pi, -pi), (pi, -pi), (pi, pi), (-pi, pi)], closed=True,
                facecolor="#f3f4f6", edgecolor="#374151", lw=1.5, ls="--", zorder=1,
                label=r"Original 1st BZ ($[-\pi/a,\pi/a]^2$)")
ax.add_patch(bz_sq)

# Folded Reduced Brillouin Zone (RBZ): |kx| + |ky| <= pi/a
rbz = Polygon([(pi, 0), (0, pi), (-pi, 0), (0, -pi)], closed=True,
              facecolor="#93c5fd", edgecolor="#1d4ed8", lw=2.2, alpha=0.62, zorder=2,
              label=r"Folded RBZ / Fermi surface ($\varepsilon_{\mathbf{k}}=0$)")
ax.add_patch(rbz)

# Axes through origin
ax.axhline(0, color="k", lw=0.9, zorder=3)
ax.axvline(0, color="k", lw=0.9, zorder=3)

# Nesting vector Q = (pi/a, pi/a) from origin to (pi, pi)
ax.annotate("", xy=(pi, pi), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=2.2, shrinkA=0, shrinkB=0), zorder=5)
ax.text(0.56 * pi, 0.42 * pi, r"$\mathbf{Q} = (\pi/a,\,\pi/a)$", color="#b91c1c",
        fontsize=10.5, fontweight="bold")

# Second Q arrow showing nesting of Fermi surface: (-0.65pi, -0.35pi) -> (0.35pi, 0.65pi)
ax.annotate("", xy=(0.35 * pi, 0.65 * pi), xytext=(-0.65 * pi, -0.35 * pi),
            arrowprops=dict(arrowstyle="->", color="#059669", lw=1.8, ls="-.", shrinkA=2, shrinkB=2), zorder=5)
ax.scatter([-0.65 * pi, 0.35 * pi], [-0.35 * pi, 0.65 * pi], color="#059669", s=38, zorder=6)
ax.text(-0.70 * pi, -0.46 * pi, r"$\mathbf{k}$", color="#047857", fontsize=10, ha="right")
ax.text(0.32 * pi, 0.74 * pi, r"$\mathbf{k}+\mathbf{Q}$", color="#047857", fontsize=10, ha="center")

# Zone-folding illustration: outer triangle (-pi, pi) folded into RBZ by +Q = (+pi, -pi)
ax.annotate("", xy=(0.25 * pi, -0.25 * pi), xytext=(-0.75 * pi, 0.75 * pi),
            arrowprops=dict(arrowstyle="->", color="#6b7280", lw=1.2, ls=":"), zorder=4)
ax.text(-0.78 * pi, 0.80 * pi, "Folded\ninto RBZ", color="#4b5563", fontsize=8.2, ha="center")

# Ticks
ax.set_xticks([-pi, 0, pi])
ax.set_xticklabels([r"$-\pi/a$", r"$0$", r"$\pi/a$"], fontsize=10)
ax.set_yticks([-pi, 0, pi])
ax.set_yticklabels([r"$-\pi/a$", r"$0$", r"$\pi/a$"], fontsize=10)
ax.set_xlabel(r"$k_x$", fontsize=11)
ax.set_ylabel(r"$k_y$", fontsize=11)
ax.set_xlim(-1.22 * pi, 1.22 * pi)
ax.set_ylim(-1.22 * pi, 1.22 * pi)
ax.set_aspect("equal")
ax.set_title("Reciprocal Space: Folded Brillouin Zone (RBZ)", fontsize=11, pad=8)
ax.legend(loc="lower right", fontsize=8.0, framealpha=0.93)
ax.grid(False)

fig.tight_layout()
fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {OUT_PATH}")
