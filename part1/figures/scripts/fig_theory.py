#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Theoretical figures of the article, drawn from the CSV files written by codes/julia/fig_data_theory.jl:

  fig_stability.pdf  the stable traces of the Airy LDG scheme in slices of the cube (alpha, gamma) at fixed
                     beta, for n = 1 and n = 2, with the energy family, the balanced curve S1 = 0 and the
                     lines where the product (1 - 2 alpha)(1 - 2 beta)(1 - 2 gamma) changes sign;
  fig_unfolded.pdf   the relative dissipation and phase errors of the physical mode of the scheme (1,1,0),
                     followed over the unfolded zone kh in (0, (n+1) pi], n = 1..6;
  fig_calculus.pdf   the relative error of the physical eigenvalue against the two terms of Theorem A.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import manuscript_style as ms  # noqa: E402

RESULTS = HERE.parent.parent / "results"
OUT = HERE.parent


def read(name):
    with open(RESULTS / name) as f:
        rows = list(csv.DictReader(f))
    return rows


def fig_stability():
    rows = read("fig_stability_map.csv")
    fig, axes = ms.plt.subplots(2, 3, figsize=(ms.WIDTH, 4.35), sharex=True, sharey=True)
    for i, n in enumerate((1, 2)):
        for j, beta in enumerate((0.6, 0.8, 1.0)):
            ax = axes[i, j]
            sel = [r for r in rows if int(r["n"]) == n and abs(float(r["beta"]) - beta) < 1e-9]
            a = np.array([float(r["alpha"]) for r in sel])
            g = np.array([float(r["gamma"]) for r in sel])
            gr = np.array([float(r["growth"]) for r in sel])
            S1 = np.array([float(r["S1"]) for r in sel])
            P = np.array([float(r["P"]) for r in sel])
            k = int(round(np.sqrt(len(a))))
            A = a.reshape(k, k); G = g.reshape(k, k)
            # a point is shaded when no eigenvalue was found with negative real part beyond rounding and both
            # necessary conditions of the stability theorem hold: S1 <= 0 (physical branch) and P >= 0 (real
            # eigenvalue); the conditions remove the points whose growth lies below the rounding threshold
            stable = ((gr < 1e-9) & (S1 <= 0) & (P >= 0)).reshape(k, k).astype(float)
            if n % 2 == 1:
                # central traces are degenerate for odd n (spurious stationary modes): mask their lines
                central = (np.abs(A - 0.5) < 1e-9) | (np.abs(G - 0.5) < 1e-9)
                stable = np.where(central, np.nan, stable)
                stable = np.ma.masked_invalid(stable)
            ax.contourf(A, G, stable, levels=[0.5, 1.5], colors=[ms.SAND])
            ax.contour(A, G, stable, levels=[0.5], colors=[ms.INK], linewidths=0.6)
            S = np.ma.masked_invalid(S1.reshape(k, k))
            ax.contour(A, G, S, levels=[0.0], colors=[ms.WINE], linewidths=1.0, linestyles=[ms.DASHES[1]])
            ax.contour(A, G, P.reshape(k, k), levels=[0.0], colors=[ms.SLATE], linewidths=0.8,
                       linestyles=[ms.DASHES[2]])
            xs = np.linspace(0, 1, 50)
            ax.plot(xs, 1 - xs, color=ms.NAVY, linewidth=1.3)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_aspect("equal")
            ms.panel(ax, "(%s) $n=%d$, $\\beta=%.1f$" % ("abcdef"[3 * i + j], n, beta))
            if i == 1:
                ax.set_xlabel(r"$\alpha$")
            if j == 0:
                ax.set_ylabel(r"$\gamma$")
    handles = [ms.plt.Rectangle((0, 0), 1, 1, facecolor=ms.SAND, edgecolor=ms.INK, linewidth=0.6),
               ms.plt.Line2D([], [], color=ms.NAVY, linewidth=1.3),
               ms.plt.Line2D([], [], color=ms.WINE, linewidth=1.0, linestyle=ms.DASHES[1]),
               ms.plt.Line2D([], [], color=ms.SLATE, linewidth=0.8, linestyle=ms.DASHES[2])]
    labels = ["stable", r"energy family $\alpha+\gamma=1$", r"balanced traces $S_1=0$",
              r"$(1-2\alpha)(1-2\beta)(1-2\gamma)=0$"]
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    ms.save(fig, OUT / "fig_stability.pdf")


def fig_unfolded():
    rows = read("fig_unfolded.csv")
    fig, axes = ms.plt.subplots(1, 2, figsize=(ms.WIDTH, 2.6), sharex=True)
    for idx, n in enumerate(range(1, 7)):
        sel = [r for r in rows if int(r["n"]) == n]
        kh = np.array([float(r["kh"]) for r in sel]) / np.pi
        re = np.abs(np.array([float(r["re_rel_err"]) for r in sel]))
        im = np.abs(np.array([float(r["im_rel_err"]) for r in sel]))
        st = ms.series(idx)
        # values below 1e-10 are dominated by rounding in double precision: not drawn
        im = np.where(im < 1e-10, np.nan, im); re = np.where(re < 1e-10, np.nan, re)
        axes[0].semilogy(kh, im, color=st["color"], linestyle=st["linestyle"], label="$n=%d$" % n)
        axes[1].semilogy(kh, re, color=st["color"], linestyle=st["linestyle"])
    for ax in axes:
        ax.axhline(1e-2, color=ms.SLATE, linewidth=0.6)
        ax.set_xlim(0, 7); ax.set_ylim(1e-10, 1e1)
        ax.set_xlabel(r"$kh/\pi$")
        ms.grid(ax)
    axes[0].set_ylabel(r"$|\mathrm{Im}\,(\omega_h/\omega-1)|$")
    axes[1].set_ylabel(r"$|\mathrm{Re}\,(\omega_h/\omega-1)|$")
    ms.panel(axes[0], "(a) dissipation"); ms.panel(axes[1], "(b) phase")
    ms.legend_outside(fig, where="upper", ncol=6, handles=axes[0].get_lines()[:6],
                      labels=["$n=%d$" % n for n in range(1, 7)])
    ms.save(fig, OUT / "fig_unfolded.pdf")


def fig_calculus():
    rows = read("fig_calculus.csv")
    words = ["upwind", "heat_10", "airy_110", "airy_q", "five_00011"]
    labels = {"upwind": r"$N=1$, $(0)$", "heat_10": r"$N=2$, $(1,0)$",
              "airy_110": r"$N=3$, $(1,1,0)$", "airy_q": r"$N=3$, $(\frac34,\frac14,1)$",
              "five_00011": r"$N=5$, $(0,0,0,1,1)$"}
    fig, axes = ms.plt.subplots(2, 2, figsize=(ms.WIDTH, 5.0), sharex=True)
    for i, n in enumerate((2, 3)):
        for w_i, w in enumerate(words):
            sel = [r for r in rows if int(r["n"]) == n and r["word"] == w]
            th = np.array([float(r["theta"]) for r in sel])
            ie = np.abs(np.array([float(r["im_err"]) for r in sel]))
            ip = np.abs(np.array([float(r["im_pred"]) for r in sel]))
            re = np.abs(np.array([float(r["re_err"]) for r in sel]))
            rp = np.abs(np.array([float(r["re_pred"]) for r in sel]))
            st = ms.series(w_i)
            if ip.max() > 0:
                axes[i, 0].loglog(th, ie, color=st["color"], linestyle=st["linestyle"], label=labels[w])
                axes[i, 0].loglog(th[::5], ip[::5], linestyle="none", marker=st["marker"], markersize=3.5,
                                  markerfacecolor="white", markeredgecolor=st["color"])
            axes[i, 1].loglog(th, re, color=st["color"], linestyle=st["linestyle"], label=labels[w])
            axes[i, 1].loglog(th[::5], rp[::5], linestyle="none", marker=st["marker"], markersize=3.5,
                              markerfacecolor="white", markeredgecolor=st["color"])
        axes[i, 0].set_ylabel(r"$|\mathrm{Im}\,\varepsilon|$")
        axes[i, 1].set_ylabel(r"$|\mathrm{Re}\,\varepsilon|$")
        ms.panel(axes[i, 0], "(%s) dissipation, $n=%d$" % ("ac"[i], n))
        ms.panel(axes[i, 1], "(%s) dispersion, $n=%d$" % ("bd"[i], n))
    from matplotlib.ticker import LogLocator, NullLocator
    for ax in axes.flat:
        ax.set_xlim(1e-2, 1)
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=4))
        ax.yaxis.set_minor_locator(NullLocator())
        ms.grid(ax)
    for ax in axes[1]:
        ax.set_xlabel(r"$\theta=kh$")
    handles, labs = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labs, loc="outside upper center", ncol=3, frameon=False)
    ms.save(fig, OUT / "fig_calculus.pdf")


if __name__ == "__main__":
    ms.configure()
    fig_stability()
    fig_unfolded()
    fig_calculus()
    print("figures written")
