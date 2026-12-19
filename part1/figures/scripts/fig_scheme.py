#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Schematic figure of the article, fig_scheme.pdf:
  (a) three cells of the mesh, a discontinuous piecewise quadratic function, the two values u^- and u^+ at a
      node and the trace u*(delta) = (1 - delta) u^- + delta u^+ between them;
  (b) the cascade of the LDG scheme for the Airy equation, u -> D_gamma -> q -> D_beta -> p -> D_alpha -> -u_t,
      each DG derivative seeing the jump of its input.
"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import manuscript_style as ms  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

OUT = HERE.parent


def panel_mesh(ax):
    cells = [(-1.0, 0.0), (0.0, 1.0), (1.0, 2.0)]
    pieces = [lambda s: 0.55 + 0.35 * s - 0.25 * s**2,
              lambda s: 0.62 + 0.30 * s + 0.05 * s**2,
              lambda s: 0.66 - 0.45 * s + 0.20 * s**2]
    for (a, b), f in zip(cells, pieces):
        s = np.linspace(0, 1, 60)
        ax.plot(a + s, f(s), color=ms.NAVY, linewidth=1.4)
    for x in (0.0, 1.0):
        ax.axvline(x, color=ms.MIST, linewidth=0.8, zorder=0)
    um, up = pieces[1](1.0), pieces[2](0.0)
    delta = 0.35
    us = (1 - delta) * um + delta * up
    ax.plot([1.0], [um], linestyle="none", marker="o", markersize=5, markerfacecolor="white",
            markeredgecolor=ms.WINE, zorder=5)
    ax.plot([1.0], [up], linestyle="none", marker="s", markersize=5, markerfacecolor="white",
            markeredgecolor=ms.TEAL, zorder=5)
    ax.plot([1.0], [us], linestyle="none", marker="D", markersize=5, markerfacecolor=ms.NAVY,
            markeredgecolor=ms.NAVY, zorder=6)
    ax.annotate(r"$u^-$", xy=(1.0, um), xytext=(0.62, 1.12), color=ms.WINE,
                arrowprops=dict(arrowstyle="-", color=ms.SLATE, linewidth=0.6))
    ax.annotate(r"$u^+$", xy=(1.0, up), xytext=(1.42, 0.30), color=ms.TEAL,
                arrowprops=dict(arrowstyle="-", color=ms.SLATE, linewidth=0.6))
    ax.annotate(r"$u^*(\delta)$", xy=(1.0, us), xytext=(1.25, 1.1),
                color=ms.NAVY, arrowprops=dict(arrowstyle="-", color=ms.SLATE, linewidth=0.6))
    for (a, b), name in zip(cells, (r"$I_{j-1}$", r"$I_j$", r"$I_{j+1}$")):
        ax.text(0.5 * (a + b), 0.07, name, ha="center", va="bottom", color=ms.INK)
    ax.set_xticks([0.0, 1.0]); ax.set_xticklabels([r"$x_j$", r"$x_{j+1}$"])
    ax.set_yticks([])
    ax.set_xlim(-1.05, 2.05); ax.set_ylim(0.0, 1.3)
    ax.spines["left"].set_visible(False)
    ms.panel(ax, "(a) a function of $V_h^n$ and its trace at a node")


def panel_cascade(ax):
    ax.set_xlim(0, 10); ax.set_ylim(0, 3)
    ax.set_xticks([]); ax.set_yticks([])
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    boxes = [(2.05, r"$\mathcal{D}_\gamma$"), (4.95, r"$\mathcal{D}_\beta$"), (7.85, r"$\mathcal{D}_\alpha$")]
    labels = [(0.55, r"$u$"), (3.5, r"$q$"), (6.4, r"$p$"), (9.45, r"$-u_t$")]
    jumps = [r"$J(u)$", r"$J(q)$", r"$J(p)$"]
    for (x, lab), jl in zip(boxes, jumps):
        ax.add_patch(FancyBboxPatch((x - 0.62, 1.55), 1.24, 0.9, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    facecolor=ms.SAND, edgecolor=ms.INK, linewidth=0.7))
        ax.text(x, 2.0, lab, ha="center", va="center", color=ms.INK, fontsize=10)
        ax.text(x, 0.45, jl, ha="center", va="center", color=ms.WINE)
        ax.add_patch(FancyArrowPatch((x, 0.85), (x, 1.48), arrowstyle="-|>", mutation_scale=7,
                                     color=ms.WINE, linewidth=0.7))
    for (x, lab) in labels:
        ax.text(x, 2.0, lab, ha="center", va="center", color=ms.NAVY, fontsize=10)
    for x0, x1 in [(0.9, 1.38), (2.72, 3.15), (3.85, 4.28), (5.62, 6.05), (6.78, 7.18), (8.52, 8.92)]:
        ax.add_patch(FancyArrowPatch((x0, 2.0), (x1, 2.0), arrowstyle="-|>", mutation_scale=8,
                                     color=ms.INK, linewidth=0.8))
    ms.panel(ax, "(b) the cascade of the Airy scheme and the jumps it sees")


if __name__ == "__main__":
    ms.configure()
    fig, axes = ms.plt.subplots(1, 2, figsize=(ms.WIDTH, 2.05), gridspec_kw=dict(width_ratios=[1.0, 1.15]))
    panel_mesh(axes[0])
    panel_cascade(axes[1])
    ms.save(fig, OUT / "fig_scheme.pdf")
    print("fig_scheme written")
