#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Pedagogical figures of the article. Each figure makes one idea of the paper visible; the data that are
not elementary formulas are written by codes/julia/run_pedagogy.jl into results/ped_*.csv.

  fig_kernel.pdf     Theorem 3.1: the second zero z*(delta) = -(-1)^n (1 - delta)/delta of det A_delta(z)
                     moves along the real axis and meets the unit circle only at delta = 1/2; the kernel vector
                     (the top Legendre polynomial) continued by z* from cell to cell grows, stays bounded or
                     decays for delta = 1/4, 1/2, 3/4;
  fig_parity.pdf     Theorem 3.5: the frequencies of the central LDG scheme, n = 2 (three branches, a forced zero
                     at theta = pi) and n = 1 (two branches, a forced second zero at theta = 0);
  fig_constants.pdf  the parity function c_n(delta) and the transport constant c_T(eta) of Theorem B for odd n;
  fig_corners.pdf    Corollary 6.4 and Proposition 6.6: the eight corner traces and an anti-palindromic word;
  fig_folding.pdf    Section 8: the five branches of the scheme (1,1,0), n = 4, folded on the first Brillouin
                     zone and unfolded by following the projected wave;
  fig_jumps.pdf      Section 4.4: the physical eigenvector of (1,1,0), n = 1, its images along the cascade and
                     the jumps they carry;
  fig_ghost.pdf      Proposition 3.8: the ghost Airy wave of the central scheme, its branch on the cube-root scale
                     for n = 1, 2, 3, and a grid-scale packet, n = 2, whose envelope follows v_t - 125 v_xxx = 0
                     (data of codes/julia/run_e9_ghost.jl).
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import manuscript_style as ms  # noqa: E402
import matplotlib.colors as mcolors  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Arc, Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter, NullLocator  # noqa: E402

RESULTS = HERE.parent.parent / "results"
OUT = HERE.parent
plt = ms.plt


def read(name):
    with open(RESULTS / name) as f:
        return list(csv.DictReader(f))


def col(rows, key):
    return np.array([float(r[key]) for r in rows])


def cbrt(x):
    return np.sign(x) * np.abs(x) ** (1.0 / 3.0)


def blank(ax):
    """An axes used as a drawing board: no frame, no ticks."""
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axis("off")


def background_vline(ax, x, **kw):
    kw.setdefault("color", ms.MIST)
    kw.setdefault("linewidth", 0.5)
    ax.axvline(x, zorder=0, gid="background-guide", **kw)


def background_hline(ax, y, **kw):
    kw.setdefault("color", ms.MIST)
    kw.setdefault("linewidth", 0.5)
    ax.axhline(y, zorder=0, gid="background-guide", **kw)


# ======================================================================================================
# 1. The moving zero
# ======================================================================================================
def fig_kernel():
    """Colour means the trace parameter in every panel (wine 1/4, navy 1/2, teal 3/4); in panel (a) the parity
    of the degree is the line style of the half-axis that the zero travels along, labelled on the axis."""
    fig, axes = plt.subplots(1, 3, figsize=(ms.WIDTH, 2.45), gridspec_kw={"width_ratios": [1.25, 1.45, 0.95]})
    style = {0.25: (ms.WINE, ms.DASHES[1], "s"), 0.5: (ms.NAVY, ms.DASHES[0], "o"), 0.75: (ms.TEAL, ms.DASHES[2], "^")}
    # (a) the z-plane
    ax = axes[0]
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), color=ms.INK, linewidth=0.9)
    background_hline(ax, 0.0)
    background_vline(ax, 0.0)
    for sign, ls, text in ((-1, ms.DASHES[0], "even $n$"), (+1, ms.DASHES[1], "odd $n$")):
        ax.plot([0, sign * 4.3], [0, 0], color=ms.SLATE, linestyle=ls, linewidth=1.3, solid_capstyle="butt")
        # direction of increasing delta: from infinity towards the origin
        ax.annotate("", xy=(sign * 1.8, 0.0), xytext=(sign * 2.6, 0.0),
                    arrowprops=dict(arrowstyle="-|>", color=ms.SLATE, linewidth=1.0, mutation_scale=8))
        ax.text(sign * 2.65, 0.42, text, ha="center", va="bottom", color=ms.SLATE)
        for d, (colour, _, mk) in style.items():
            z = sign * (1 - d) / d
            ax.plot([z], [0], linestyle="none", marker=mk, markersize=5.0, markerfacecolor="white",
                    markeredgecolor=colour, markeredgewidth=1.1, zorder=5)
    ax.plot([1.0], [0.0], linestyle="none", marker="o", markersize=9.5, markerfacecolor="none",
            markeredgecolor=ms.OCHRE, markeredgewidth=1.0, zorder=6)
    ax.set_xlim(-4.3, 4.3)
    ax.set_ylim(-1.9, 1.9)
    ax.set_aspect("equal")
    ax.set_xticks([-3, -1, 0, 1, 3])
    ax.set_yticks([-1, 0, 1])
    ax.set_xlabel(r"$\mathrm{Re}\,z$")
    ax.set_ylabel(r"$\mathrm{Im}\,z$")
    ms.panel(ax, "(a) the zero $z_*(\\delta)$")
    # (b) the kernel vector continued by z* from cell to cell, n = 2
    rows = read("ped_kernel_modes.csv")
    x = col(rows, "x_over_h")
    cell = col(rows, "cell").astype(int)
    ax = axes[1]
    for key, d in (("u_delta_1_4", 0.25), ("u_delta_1_2", 0.5)):
        colour, ls, _ = style[d]
        v = col(rows, key)
        for c in np.unique(cell):
            s = cell == c
            ax.plot(x[s], v[s], color=colour, linestyle=ls, linewidth=1.2)
    for j in range(1, 6):
        background_vline(ax, j)
    background_hline(ax, 0.0)
    ax.set_yscale("symlog", linthresh=1.0, linscale=1.0)
    ax.set_xlim(0, 6)
    ax.set_ylim(-400, 400)
    ax.set_yticks([-100, -10, -1, 0, 1, 10, 100])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("$x/h$")
    ax.set_ylabel(r"$z_*^{\,j}\,\varphi_2(\xi)$")
    ms.panel(ax, "(b) $n=2$, continued by $z_*$")
    # (c) the amplitude on cell j
    ax = axes[2]
    j = np.arange(6)
    for d, (colour, ls, mk) in style.items():
        a = ((1 - d) / d) ** j
        ax.plot(j, a, color=colour, linestyle=ls, linewidth=1.1, marker=mk, markersize=4.2,
                markerfacecolor="white", markeredgecolor=colour)
    ax.set_yscale("log")
    ax.set_xlim(-0.3, 5.3)
    ax.set_ylim(2e-3, 6e2)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.yaxis.set_minor_locator(NullLocator())
    ms.grid(ax)
    ax.set_xlabel("cell $j$")
    ax.set_ylabel(r"$\max_{I_j}|u|$")
    ms.panel(ax, "(c) $|z_*|^{\\,j}$")
    handles, labels = [], []
    for d, (colour, ls, mk) in style.items():
        handles.append(Line2D([], [], color=colour, linestyle=ls, linewidth=1.3, marker=mk, markersize=5.0,
                              markerfacecolor="white", markeredgecolor=colour))
        zs = {0.25: "-3", 0.5: "-1", 0.75: r"-\frac13"}[d]
        labels.append(r"$\delta=%s$, $z_*=%s$ for $n=2$" % ({0.25: r"\frac14", 0.5: r"\frac12", 0.75: r"\frac34"}[d], zs))
    handles.append(Line2D([], [], color=ms.INK, linewidth=0.9))
    labels.append("$|z|=1$")
    handles.append(Line2D([], [], linestyle="none", marker="o", markersize=9.0, markerfacecolor="none",
                          markeredgecolor=ms.OCHRE))
    labels.append("$z=1$, the constants")
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    ms.save(fig, OUT / "fig_kernel.pdf")


# ======================================================================================================
# 2. The parity obstruction
# ======================================================================================================
def fig_parity():
    rows = read("ped_parity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(ms.WIDTH, 2.7), sharey=True)
    for k, (n, key) in enumerate(((2, "a"), (1, "b"))):
        ax = axes[k]
        sel = [r for r in rows if int(r["n"]) == n]
        th = col(sel, "theta")
        nb = n + 1
        for b in range(nb):
            w = col(sel, "omega_h3_%d" % (b + 1))
            st = ms.series(b)
            ax.plot(th / np.pi, cbrt(w), color=st["color"], linestyle=st["linestyle"], linewidth=1.3,
                    label="branch %d" % (b + 1) if k == 0 else None)
        ax.plot(th / np.pi, -th, color=ms.SLATE, linewidth=0.8, linestyle=ms.DASHES[3],
                label=r"exact $\omega h^3=-\theta^3$" if k == 0 else None)
        background_hline(ax, 0.0)
        if n == 2:
            zx = [-1.0, 1.0]
        else:
            zx = [0.0]
        ax.plot(zx, [0.0] * len(zx), linestyle="none", marker="D", markersize=6.0, markerfacecolor="white",
                markeredgecolor=ms.OCHRE, markeredgewidth=1.3, zorder=6,
                label="forced zero" if k == 0 else None)
        ax.set_xlim(-1.06, 1.06)
        ax.set_ylim(-9.5, 9.5)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.set_xlabel(r"$\theta/\pi$")
        ms.panel(ax, "(%s) $(\\frac12,\\frac12,\\frac12)$, $n=%d$, $N_b=%d$" % (key, n, nb))
    axes[0].set_ylabel(r"$(\omega h^3)^{1/3}$")
    h0, l0 = axes[0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="outside upper center", ncol=5, frameon=False)
    ms.save(fig, OUT / "fig_parity.pdf")


# ======================================================================================================
# 3. The parity function and the transport constant
# ======================================================================================================
def fig_constants():
    fig, axes = plt.subplots(1, 2, figsize=(ms.WIDTH, 2.7))
    ax = axes[0]
    d = np.linspace(-0.5, 1.5, 801)
    ax.plot(d, 1 - 2 * d, color=ms.NAVY, linewidth=1.4, label=r"even $n$: $1-2\delta$")
    for part in (d < 0.5 - 1e-3, d > 0.5 + 1e-3):
        dd = d[part]
        ax.plot(dd, 1 / (1 - 2 * dd), color=ms.WINE, linestyle=ms.DASHES[1], linewidth=1.4,
                label=r"odd $n$: $1/(1-2\delta)$" if dd[0] < 0.5 else None)
    background_vline(ax, 0.5, linestyle=ms.DASHES[2], color=ms.SLATE, linewidth=0.7)
    background_hline(ax, 0.0)
    ax.plot([0, 1], [1, -1], linestyle="none", marker="o", markersize=6.0, markerfacecolor="white",
            markeredgecolor=ms.INK, markeredgewidth=1.1, zorder=6, label=r"$c_n(0)=1$, $c_n(1)=-1$")
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-4.2, 4.2)
    ax.set_xticks([-0.5, 0, 0.5, 1, 1.5])
    ax.set_xlabel(r"trace parameter $\delta$")
    ax.set_ylabel(r"$c_n(\delta)$")
    ms.panel(ax, "(a) the parity function")
    ms.legend_outside(ax, where="above", ncol=1)
    ax = axes[1]
    e = np.linspace(-0.5, 2.0, 501)
    ax.axhspan(0, 2.6, facecolor=ms.SAND, edgecolor="none", zorder=0, gid="background-dissipative")
    ax.axhspan(-4.6, 0, facecolor="#F4E6E9", edgecolor="none", zorder=0, gid="background-amplifying")
    ax.plot(e, 1 - 2 * e, color=ms.NAVY, linewidth=1.4, label=r"$(1,1,0)$, $(0,1,1)$: $1-2\eta$")
    ax.plot(e, 2 * e - 3, color=ms.WINE, linestyle=ms.DASHES[1], linewidth=1.4, label=r"$(1,0,1)$: $2\eta-3$")
    background_vline(ax, 0.0, color=ms.SLATE, linewidth=0.7, linestyle=ms.DASHES[2])
    ax.plot([0, 0], [1, -3], linestyle="none", marker="o", markersize=6.0, markerfacecolor="white",
            markeredgecolor=ms.INK, markeredgewidth=1.1, zorder=6, label=r"upwind transport $\eta=0$")
    ax.text(1.95, 2.35, "dissipative", ha="right", va="top", color=ms.INK, fontsize=7.5)
    ax.text(-0.45, -4.4, "amplifying", ha="left", va="bottom", color=ms.WINE, fontsize=7.5)
    ax.set_xlim(-0.5, 2.0)
    ax.set_ylim(-4.6, 2.6)
    ax.set_xlabel(r"transport trace $\eta$")
    ax.set_ylabel(r"$c_T(\eta)$, odd $n$")
    ms.panel(ax, "(b) the transport constant")
    ms.legend_outside(ax, where="above", ncol=1)
    ms.save(fig, OUT / "fig_constants.pdf")


# ======================================================================================================
# 4. The eight corners and an anti-palindromic word
# ======================================================================================================
def fig_corners():
    fig, axes = plt.subplots(1, 2, figsize=(ms.WIDTH, 2.9), gridspec_kw={"width_ratios": [1.0, 1.15]})
    ax = axes[0]
    ang = np.deg2rad(32)
    depth = 0.55

    def P(a, b, g):
        return np.array([a + depth * b * np.cos(ang), g + depth * b * np.sin(ang)])

    corners = [(a, b, g) for a in (0, 1) for b in (0, 1) for g in (0, 1)]
    hidden = (0, 1, 0)
    for c1 in corners:
        for c2 in corners:
            if sum(abs(np.array(c1) - np.array(c2))) == 1 and c1 < c2:
                p1, p2 = P(*c1), P(*c2)
                is_hidden = hidden in (c1, c2)
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=ms.MIST if is_hidden else ms.SLATE,
                        linestyle=ms.DASHES[2] if is_hidden else ms.DASHES[0], linewidth=0.8, zorder=1)
    stable = [(1, 1, 0), (0, 1, 1), (1, 0, 1)]
    tri = [P(*c) for c in stable] + [P(*stable[0])]
    tri = np.array(tri)
    ax.plot(tri[1:, 0], tri[1:, 1], color=ms.NAVY, linestyle=ms.DASHES[2], linewidth=0.9, zorder=2)
    seg = np.array([P(1, 1, 0), P(0, 1, 1)])
    ax.plot(seg[:, 0], seg[:, 1], color=ms.NAVY, linewidth=2.2, zorder=3, solid_capstyle="round")
    # labels beside the corners on the silhouette; the two inner corners get a leader line
    offs = {(0, 0, 0): (-0.06, -0.06, "right", "top"), (1, 0, 0): (0.06, -0.06, "left", "top"),
            (1, 1, 0): (0.09, -0.02, "left", "center"), (0, 0, 1): (-0.09, 0.0, "right", "center"),
            (0, 1, 1): (-0.06, 0.08, "right", "bottom"), (1, 1, 1): (0.08, 0.06, "left", "bottom")}
    leaders = {(1, 0, 1): (1.62, 0.80, "left", "center"), (0, 1, 0): (0.70, -0.24, "left", "top")}
    for c in corners:
        p = P(*c)
        S1 = sum(1 - 2 * x for x in c)
        prod = np.prod([1 - 2 * x for x in c])
        if c in stable:
            kw = dict(marker="o", markersize=7.0, markerfacecolor=ms.NAVY, markeredgecolor=ms.NAVY)
        elif S1 > 0:
            kw = dict(marker="s", markersize=6.0, markerfacecolor="white", markeredgecolor=ms.WINE, markeredgewidth=1.2)
        else:
            assert prod < 0
            kw = dict(marker="^", markersize=7.0, markerfacecolor="white", markeredgecolor=ms.OCHRE, markeredgewidth=1.2)
        ax.plot([p[0]], [p[1]], linestyle="none", zorder=5, **kw)
        if c in offs:
            dx, dy, ha, va = offs[c]
            ax.text(p[0] + dx, p[1] + dy, "$(%d,%d,%d)$" % c, ha=ha, va=va, fontsize=7.0, color=ms.INK)
        else:
            tx, ty, ha, va = leaders[c]
            ax.annotate("$(%d,%d,%d)$" % c, xy=(p[0], p[1]), xytext=(tx, ty), ha=ha, va=va, fontsize=7.0,
                        color=ms.INK, arrowprops=dict(arrowstyle="-", color=ms.SLATE, lw=0.5, shrinkA=1.5, shrinkB=4.0))
    # axes of the cube
    o = P(0, 0, 0) + np.array([0.0, -0.52])
    ax.annotate("", xy=o + np.array([0.45, 0]), xytext=o, arrowprops=dict(arrowstyle="-|>", color=ms.SLATE, lw=0.7))
    ax.text(o[0] + 0.5, o[1], r"$\alpha$", ha="left", va="center", fontsize=8)
    o2 = P(0, 0, 0) + np.array([-0.72, 0.15])
    ax.annotate("", xy=o2 + np.array([0, 0.42]), xytext=o2, arrowprops=dict(arrowstyle="-|>", color=ms.SLATE, lw=0.7))
    ax.text(o2[0], o2[1] + 0.48, r"$\gamma$", ha="center", va="bottom", fontsize=8)
    o3 = P(1, 0, 0) + np.array([0.45, -0.45])
    v3 = depth * np.array([np.cos(ang), np.sin(ang)]) * 0.75
    ax.annotate("", xy=o3 + v3, xytext=o3, arrowprops=dict(arrowstyle="-|>", color=ms.SLATE, lw=0.7))
    ax.text(o3[0] + v3[0] + 0.04, o3[1] + v3[1], r"$\beta$", ha="left", va="center", fontsize=8)
    ax.set_xlim(-0.95, 2.2)
    ax.set_ylim(-0.7, 1.6)
    ax.set_aspect("equal")
    blank(ax)
    ms.panel(ax, r"(a) corners $(\alpha,\beta,\gamma)\in\{0,1\}^3$")
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=7.0, markerfacecolor=ms.NAVY, markeredgecolor=ms.NAVY),
               Line2D([], [], color=ms.NAVY, linewidth=2.2),
               Line2D([], [], linestyle="none", marker="s", markersize=6.0, markerfacecolor="white", markeredgecolor=ms.WINE),
               Line2D([], [], linestyle="none", marker="^", markersize=7.0, markerfacecolor="white", markeredgecolor=ms.OCHRE)]
    labels = ["stable: the cyclic class", r"energy family $\alpha+\gamma=1$, $\beta=1$", r"unstable: $S_1>0$",
              r"unstable: $\prod(1-2\delta)<0$"]
    ms.legend_outside(ax, where="below", ncol=1, handles=handles, labels=labels)
    # (b) the anti-palindromic word 0011011
    ax = axes[1]
    word = "0011011"
    N = len(word)
    w = 0.78
    for i, letter in enumerate(word, start=1):
        mid = i == (N + 1) // 2
        face = ms.SAND if letter == "0" else "#D5DEEA"
        ax.add_patch(Rectangle((i - w / 2, -w / 2), w, w, facecolor=face, edgecolor=ms.OCHRE if mid else ms.INK,
                               linewidth=1.6 if mid else 0.8, zorder=3))
        ax.text(i, 0.0, "$%s$" % letter, ha="center", va="center", fontsize=10, color=ms.INK, zorder=4)
        ax.text(i, -w / 2 - 0.12, "$%d$" % i, ha="center", va="top", fontsize=6.5, color=ms.SLATE)
    for i in range(1, (N + 1) // 2):
        jj = N + 1 - i
        r = (jj - i) / 2
        ax.add_patch(Arc(((i + jj) / 2, w / 2), 2 * r, 1.25 * r, theta1=0, theta2=180, color=ms.SLATE,
                         linewidth=0.9, zorder=2))
    # groups Y, C, Y^dagger
    yb = -w / 2 - 0.55
    for (a, b, lab) in ((1, 3, "$Y$"), (4, 4, "$C$"), (5, 7, r"$Y^{\dagger}$")):
        ax.plot([a - 0.35, b + 0.35], [yb, yb], color=ms.INK, linewidth=0.8)
        ax.plot([a - 0.35, a - 0.35], [yb, yb + 0.1], color=ms.INK, linewidth=0.8)
        ax.plot([b + 0.35, b + 0.35], [yb, yb + 0.1], color=ms.INK, linewidth=0.8)
        ax.text((a + b) / 2, yb - 0.1, lab, ha="center", va="top", fontsize=9, color=ms.INK)
    ax.text(4, yb - 0.62, r"$L=\pm\,Y\,C\,Y^{\dagger}$", ha="center", va="top", fontsize=9, color=ms.INK)
    ax.set_xlim(0.3, 7.7)
    ax.set_ylim(-2.25, 2.75)
    ax.set_aspect("equal")
    blank(ax)
    ms.panel(ax, "(b) the anti-palindromic word $0011011$")
    handles = [Rectangle((0, 0), 1, 1, facecolor=ms.SAND, edgecolor=ms.INK, linewidth=0.8),
               Rectangle((0, 0), 1, 1, facecolor="#D5DEEA", edgecolor=ms.INK, linewidth=0.8),
               Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=ms.OCHRE, linewidth=1.6),
               Line2D([], [], color=ms.SLATE, linewidth=0.9)]
    labels = [r"$0$: upwind $A_0$", r"$1$: downwind $A_1=-A_0^{\dagger}$", "middle letter: the majority",
              r"pairs $i$, $N+1-i$: letters differ"]
    ms.legend_outside(ax, where="below", ncol=1, handles=handles, labels=labels)
    ms.save(fig, OUT / "fig_corners.pdf")


# ======================================================================================================
# 5. Folded and unfolded branches
# ======================================================================================================
def fig_folding():
    fo = read("ped_folded.csv")
    un = read("ped_unfolded.csv")
    fig, axes = plt.subplots(1, 2, figsize=(ms.WIDTH, 2.85), gridspec_kw={"width_ratios": [1.0, 1.35]})
    zcol = [(ms.NAVY, ms.DASHES[0], "o"), (ms.WINE, ms.DASHES[1], "s"), (ms.TEAL, ms.DASHES[2], "D")]
    kh = col(un, "kh")
    zone = np.ceil((kh / np.pi - 1) / 2 - 1e-12).astype(int)
    zone[zone < 0] = 0
    rew = col(un, "re_omega_h3_physical")
    phys = cbrt(rew)
    thf = col(un, "theta_folded")
    # accurate: relative dissipation and phase errors both below one per cent, up to the first exceedance
    rel = (rew + 1j * col(un, "im_omega_h3_physical")) / (-kh ** 3) - 1
    err = np.maximum(np.abs(rel.real), np.abs(rel.imag))
    khacc = kh[np.argmax(err >= 0.01)]
    acc = kh < khacc
    # (a) folded
    ax = axes[0]
    th = col(fo, "theta")
    for b in range(5):
        ax.plot(th / np.pi, cbrt(col(fo, "re_omega_h3_%d" % (b + 1))), color=ms.SLATE, linewidth=0.7,
                linestyle=ms.DASHES[0], zorder=1)
    for zz in range(3):
        c, ls, mk = zcol[zz]
        for good in (True, False):
            s = (zone == zz) & (acc == good)
            if not s.any():
                continue
            order = np.argsort(thf[s])
            ax.plot(thf[s][order] / np.pi, phys[s][order], linestyle="none", marker=mk, markersize=2.4,
                    markerfacecolor=c if good else "white", markeredgecolor=c, markeredgewidth=0.6,
                    markevery=6, zorder=3)
    background_hline(ax, 0.0)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-33, 33)
    ax.set_xlabel(r"$\theta/\pi$")
    ax.set_ylabel(r"$(\mathrm{Re}\,\omega h^3)^{1/3}$")
    ms.panel(ax, "(a) folded on $(-\\pi,\\pi]$")
    # (b) unfolded
    ax = axes[1]
    allv = np.array([[float(r["re_omega_h3_sorted_%d" % (b + 1)]) for b in range(5)] for r in un])
    for b in range(5):
        ax.plot(kh / np.pi, cbrt(allv[:, b]), linestyle="none", marker=".", markersize=1.2, color=ms.MIST, zorder=1)
    ax.plot(kh / np.pi, -kh, color=ms.INK, linewidth=0.8, linestyle=ms.DASHES[3], zorder=2)
    for zz in range(3):
        c, ls, mk = zcol[zz]
        s = (zone == zz) & acc
        if s.any():
            ax.plot(kh[s] / np.pi, phys[s], color=c, linestyle=ls, linewidth=1.6, zorder=3)
        s = (zone == zz) & ~acc
        if s.any():
            ax.plot(kh[s] / np.pi, phys[s], color=c, linestyle="none", marker=mk, markersize=2.4,
                    markerfacecolor="white", markeredgecolor=c, markeredgewidth=0.6, markevery=8, zorder=3)
    for zb in (1, 3):
        background_vline(ax, zb, color=ms.SLATE, linewidth=0.6, linestyle=ms.DASHES[2])
    ax.axvline(khacc / np.pi, color=ms.OCHRE, linewidth=0.9, linestyle=ms.DASHES[1], zorder=2)
    ax.set_xlim(0, 5)
    ax.set_ylim(-33, 33)
    ax.set_xlabel(r"$kh/\pi$")
    ms.panel(ax, "(b) unfolded on $(0,5\\pi]$")
    handles = [Line2D([], [], color=ms.SLATE, linewidth=0.7),
               Line2D([], [], color=ms.NAVY, linestyle=ms.DASHES[0], linewidth=1.5, marker="o", markersize=3.0),
               Line2D([], [], color=ms.WINE, linestyle=ms.DASHES[1], linewidth=1.5, marker="s", markersize=3.0),
               Line2D([], [], color=ms.TEAL, linestyle=ms.DASHES[2], linewidth=1.5, marker="D", markersize=3.0),
               Line2D([], [], color=ms.INK, linewidth=0.8, linestyle=ms.DASHES[3])]
    handles += [Line2D([], [], color=ms.SLATE, linestyle="none", marker="o", markersize=3.0, markerfacecolor="white",
                       markeredgecolor=ms.SLATE),
                Line2D([], [], color=ms.OCHRE, linewidth=0.9, linestyle=ms.DASHES[1])]
    labels = ["five branches, sorted", r"physical, $kh<\pi$", r"physical, $\pi<kh<3\pi$",
              r"physical, $3\pi<kh\leqslant5\pi$", r"exact $\omega=-k^3$", r"hollow: error $>1\%$",
              r"$1\%%$ limit, $kh=%.2f\pi$" % (khacc / np.pi)]
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    ms.save(fig, OUT / "fig_folding.pdf")


# ======================================================================================================
# 6. The cascade of jumps
# ======================================================================================================
def fig_jumps():
    pr = read("ped_jumps_profile.csv")
    nd = read("ped_jumps_nodes.csv")
    jt = read("ped_jumps_theta.csv")
    fig = plt.figure(figsize=(ms.WIDTH, 3.9))
    left, right = fig.subfigures(1, 2, width_ratios=[1.35, 1.0])
    axl = left.subplots(3, 1, sharex=True)
    x = col(pr, "x_over_h")
    cell = col(pr, "cell").astype(int)
    xn = col(nd, "node_x_over_h")
    names = [("u", "$u$", "(a) $u$"), ("q", "$q$", r"(b) $q=A_\gamma u$"), ("p", "$p$", r"(c) $p=A_\beta q$")]
    for k, (v, sym, lab) in enumerate(names):
        ax = axl[k]
        re = col(pr, "re_" + v)
        for c in np.unique(cell):
            s = cell == c
            ax.plot(x[s], re[s], color=ms.NAVY, linewidth=1.3)
        lv = col(nd, "re_%s_left" % v)
        rv = col(nd, "re_%s_right" % v)
        for i in range(len(xn)):
            ax.plot([xn[i], xn[i]], [lv[i], rv[i]], color=ms.OCHRE, linewidth=2.6, solid_capstyle="butt", zorder=4)
            ax.plot([xn[i], xn[i]], [lv[i], rv[i]], linestyle="none", marker="_", markersize=6.0,
                    markeredgecolor=ms.OCHRE, markeredgewidth=1.2, zorder=5)
        for j in range(1, 4):
            background_vline(ax, j)
        lo, hi = re.min(), re.max()
        pad = 0.18 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlim(0, 4)
        ax.set_ylabel(r"$\mathrm{Re}\,%s$" % sym.strip("$"))
        ms.panel(ax, lab)
    axl[-1].set_xlabel("$x/h$")
    axl[-1].set_xticks([0, 1, 2, 3, 4])
    ax = right.subplots(1, 1)
    for k, (v, sym, lab) in enumerate(names):
        st = ms.series(k)
        for n, ls in ((1, ms.DASHES[0]), (2, ms.DASHES[1])):
            sel = [r for r in jt if int(r["n"]) == n]
            th = col(sel, "theta")
            ax.plot(th, col(sel, "jump_%s_rel" % v), color=st["color"], linestyle=ls, linewidth=1.2,
                    marker=st["marker"], markersize=3.2, markerfacecolor="white", markeredgecolor=st["color"],
                    markevery=(3 * k, 9))
    tg = np.array([0.012, 0.15])
    ax.plot(tg, 0.15 * tg ** 2, color=ms.SLATE, linewidth=0.8, linestyle=ms.DASHES[3])
    ax.plot(tg, 0.012 * tg ** 3, color=ms.SLATE, linewidth=0.8, linestyle=ms.DASHES[4])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-2, 1.5)
    ax.set_ylim(1e-9, 1)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ms.grid(ax)
    ax.set_xlabel(r"$\theta=kh$")
    ax.set_ylabel(r"$|J_\theta(x)|/\|x\|$")
    ms.panel(ax, "(d) relative jumps")
    handles = []
    labels = []
    for k, (v, sym, lab) in enumerate(names):
        st = ms.series(k)
        handles.append(Line2D([], [], color=st["color"], linestyle="none", marker=st["marker"], markersize=3.6,
                              markerfacecolor="white", markeredgecolor=st["color"]))
        labels.append(r"$x=%s$" % sym.strip("$"))
    handles += [Line2D([], [], color=ms.INK, linestyle=ms.DASHES[0], linewidth=1.2),
                Line2D([], [], color=ms.INK, linestyle=ms.DASHES[1], linewidth=1.2),
                Line2D([], [], color=ms.SLATE, linestyle=ms.DASHES[3], linewidth=0.8),
                Line2D([], [], color=ms.SLATE, linestyle=ms.DASHES[4], linewidth=0.8)]
    labels += ["$n=1$", "$n=2$", r"$\propto\theta^2$", r"$\propto\theta^3$"]
    ms.legend_outside(ax, where="below", ncol=2, handles=handles, labels=labels)
    handles = [Line2D([], [], color=ms.NAVY, linewidth=1.3), Line2D([], [], color=ms.OCHRE, linewidth=2.2)]
    fig.legend(handles, [r"real part, $n=1$, $\theta=0.9$", "jump at a node"], loc="outside upper center",
                ncol=2, frameon=False)
    ms.save(fig, OUT / "fig_jumps.pdf")


# ======================================================================================================
# 7. The ghost Airy wave
# ======================================================================================================
def fig_ghost():
    """(a) the branch through phi_n near theta_0 against (2n+1)^3 s^3; (b) the envelope of a grid-scale packet in
    space and time; (c) the envelope at t = 4 against the ghost and the Airy equations; (d) u_h itself."""
    fig, axes = plt.subplots(2, 2, figsize=(ms.WIDTH, 5.6))
    x0, k1, sigma, T = 120.0, 0.2, 20.0, 4.0
    # (a) the branch
    ax = axes[0, 0]
    rows = read("e9_ghost_branches.csv")
    for n in (1, 2, 3):
        sel = [r for r in rows if round(float(r["n"])) == n]
        s = col(sel, "s")
        st = ms.series(n - 1)
        ax.plot(s, cbrt(col(sel, "Omega_s")), color=st["color"], linestyle=st["linestyle"], linewidth=1.3,
                label="$n=%d$" % n)
        ax.plot(s, (2 * n + 1) * s, color=ms.SLATE, linewidth=0.7, linestyle=ms.DASHES[3],
                label=r"$(2n+1)\,s$" if n == 1 else None)
    s = np.linspace(-0.6, 0.6, 3)
    ax.plot(s, -s, color=ms.OCHRE, linewidth=1.1, linestyle=ms.DASHES[4], label=r"Airy, $-s$")
    background_hline(ax, 0.0)
    background_vline(ax, 0.0)
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(-4.6, 4.6)
    ax.set_xticks([-0.6, -0.3, 0.0, 0.3, 0.6])
    ax.set_xlabel(r"$s=\theta-\theta_0$")
    ax.set_ylabel(r"$\operatorname{sign}(\Omega_s)\,|\Omega_s|^{1/3}$")
    ms.panel(ax, r"(a) the branch through $\varphi_n$")
    ms.legend_outside(ax, where="below", ncol=2)
    # (b) space and time
    ax = axes[0, 1]
    rows = read("e9_ghost_spacetime.csv")
    t = col(rows, "t")
    x = col(rows, "x")
    e = col(rows, "envelope")
    ts = np.unique(t)
    xs = np.unique(x)
    E = e.reshape(len(ts), len(xs))
    im = ax.pcolormesh(xs, ts, E, shading="gouraud", cmap=ms.SIGNED_COLORMAP,
                       norm=mcolors.TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0), rasterized=True)
    tt = np.array([0.0, T])
    ax.plot(x0 + 3 * 125 * k1 ** 2 * tt, tt, color=ms.INK, linewidth=0.9, linestyle=ms.DASHES[1],
            label=r"$x=x_0+375\,k_1^2\,t$")
    ax.plot(x0 - 3 * k1 ** 2 * tt, tt, color=ms.OCHRE, linewidth=1.1, linestyle=ms.DASHES[2],
            label=r"$x=x_0-3\,k_1^2\,t$")
    ax.set_xlim(60, 300)
    ax.set_ylim(0, T)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$t$")
    ms.panel(ax, r"(b) the envelope $e_j(t)$, $n=2$")
    ms.colorbar(fig, im, ax, r"$e_j(t)$")
    ms.legend_outside(ax, where="below", ncol=1)
    # (c) the envelope at t = T
    ax = axes[1, 0]
    rows = read("e9_ghost_snapshot.csv")
    x = col(rows, "x")
    sel = (x > 55) & (x < 305)
    x = x[sel]
    cells = [r for r in read("e9_ghost_cells.csv") if float(r["t"]) > 0]
    cell = col(cells, "cell").astype(int)
    jc = cell.min() + 7
    cells = [r for r, c in zip(cells, cell) if jc - 4 <= c <= jc + 3]
    xw = col(cells, "x")
    ax.axvspan(xw.min(), xw.max(), color=ms.SAND, zorder=0, linewidth=0, gid="background-window")
    ax.plot(x, col(rows, "envelope_computed")[sel], color=ms.NAVY, linewidth=1.3, label="envelope $e_j(4)$")
    ax.plot(x, col(rows, "ghost_exact")[sel], color=ms.WINE, linewidth=1.1, linestyle=ms.DASHES[1],
            label=r"$v_t-125\,v_{xxx}=0$")
    ax.plot(x, col(rows, "airy_exact")[sel], color=ms.TEAL, linewidth=1.1, linestyle=ms.DASHES[2],
            label=r"$v_t+v_{xxx}=0$")
    background_hline(ax, 0.0)
    ax.set_xlim(60, 300)
    ax.set_ylim(-1.15, 1.15)
    ax.set_xlabel("$x$")
    ax.set_ylabel("envelope")
    ms.panel(ax, r"(c) at $t=4$, $h=\frac18$")
    ms.legend_outside(ax, where="below", ncol=1)
    # (d) u_h on eight cells
    ax = axes[1, 1]
    cell = col(cells, "cell").astype(int)
    xx = col(cells, "x")
    uh = col(cells, "u_h")
    vv = col(cells, "ghost_envelope")
    ends = []
    for c in np.unique(cell):
        m = cell == c
        ax.plot(xx[m], uh[m], color=ms.NAVY, linewidth=1.3, label="$u_h(x,4)$" if c == cell[0] else None,
                zorder=4)
        ends.append((xx[m][0], uh[m][0], xx[m][-1], uh[m][-1]))
    for (_, _, xr, ur), (xl, ul, _, _) in zip(ends[:-1], ends[1:]):
        ax.plot([xr, xl], [ur, ul], color=ms.OCHRE, linewidth=1.6, solid_capstyle="butt", zorder=3,
                label="jump at a node" if xr == ends[0][2] else None)
    ax.plot(xx, vv, color=ms.WINE, linewidth=0.9, linestyle=ms.DASHES[1], label=r"$\pm v(x,4)$", zorder=5)
    ax.plot(xx, -vv, color=ms.WINE, linewidth=0.9, linestyle=ms.DASHES[1], zorder=5)
    background_hline(ax, 0.0)
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(-1.0, 1.0)
    ax.set_xticks(np.round(np.arange(np.ceil(xx.min() * 4) / 4, xx.max() + 1e-9, 0.25), 2))
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u_h$")
    ms.panel(ax, r"(d) $u_h$ on eight cells, $t=4$")
    ms.legend_outside(ax, where="below", ncol=1)
    ms.save(fig, OUT / "fig_ghost.pdf")


if __name__ == "__main__":
    ms.configure()
    names = sys.argv[1:] or ["kernel", "parity", "constants", "corners", "folding", "jumps", "ghost"]
    for name in names:
        globals()["fig_" + name]()
    print("figures written")
