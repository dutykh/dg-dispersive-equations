#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Numerical figures of the article, drawn from the CSV files written by the drivers of codes/julia:

  fig_packet.pdf      E2: a Gaussian wave packet under the LDG Airy scheme (1,1,0), n = 2 and 3, at a resolved
                      (k0 h = pi/4) and an under-resolved (k0 h = pi) mesh: space-time maps of the envelope
                      with the exact and the predicted centroid paths, the centroid offset from the exact
                      path and the L2 norm in time;
  fig_stationary.pdf  E3: the spurious stationary mode: its coefficient in time for the central-trace schemes
                      and for (1,1,0), (3/4,3/4,1/4), n = 2 and 3, and the frozen grid-scale pattern;
  fig_growth.pdf      E4, E5: L2 norm histories from the worst initial data, n = 2, and the worst-case growth
                      max_t ||exp(-tL(theta))|| of (1,0,1) against the Bloch phase;
  fig_kdv.pdf         E6: KdV: two-soliton collision (space-time), soliton phase error against t and against
                      h, and the Zabusky-Kruskal problem to its near-recurrence (space-time);
  fig_transport.pdf   E8: transport plus dispersion: spectral abscissa against h, norm histories for
                      n = 1, 2, 3, and KdV on a constant background with the two nonlinear fluxes.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import manuscript_style as ms  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter, NullLocator  # noqa: E402

RESULTS = HERE.parent.parent / "results"
OUT = HERE.parent
plt = ms.plt


def read(name):
    with open(RESULTS / name) as f:
        return list(csv.DictReader(f))


def col(rows, key):
    return np.array([float(r[key]) for r in rows])


def frac(s):
    """Rational written as 'p/q' by the Julia drivers."""
    p, q = s.split("/")
    return float(p) / float(q)


def grid2(rows, tkey, xkey, fkey):
    t = col(rows, tkey)
    x = col(rows, xkey)
    f = col(rows, fkey)
    ts = np.unique(t)
    xs = np.unique(x)
    return xs, ts, f.reshape(len(ts), len(xs))


def read_wide(name, keys):
    """Wide space-time file: leading key columns, then one column per abscissa named 'x=...'."""
    with open(RESULTS / name) as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader]
    xs = np.array([float(hd.split("=")[1]) for hd in header[len(keys):]])
    lead = [dict(zip(keys, r[:len(keys)])) for r in rows]
    data = np.array([[float(v) for v in r[len(keys):]] for r in rows])
    return xs, lead, data


def hfrac(h):
    return {0.5: r"\frac12", 0.25: r"\frac14", 0.125: r"\frac18", 1.0: "1"}.get(h, "%g" % h)


def log_ticks(axis, which="y", numticks=5):
    target = axis.yaxis if which == "y" else axis.xaxis
    target.set_major_locator(LogLocator(base=10, numticks=numticks))
    target.set_minor_locator(NullLocator())


def line(axis, x, y, index, label=None, marker=False, markevery=None, linewidth=None, **extra):
    st = ms.series(index)
    keys = dict(color=st["color"], linestyle=st["linestyle"], label=label)
    if marker:
        keys.update(marker=st["marker"], markerfacecolor="white", markeredgecolor=st["color"],
                    markersize=3.6, markevery=markevery)
    if linewidth is not None:
        keys["linewidth"] = linewidth
    keys.update(extra)
    return axis.plot(x, y, **keys)


# ======================================================================================================
# E2: wave packet
# ======================================================================================================
def fig_packet():
    st = read("e2_spacetime.csv")
    wp = read("e2_wave_packet.csv")
    cases = [("n2_well", 2, r"\pi/4"), ("n2_under", 2, r"\pi"), ("n3_under", 3, r"\pi")]
    fig = plt.figure(figsize=(ms.WIDTH, 4.8))
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.2, 1.0])
    axd = dict(zip("abc", top.subplots(1, 3, sharey=True)))
    axd.update(zip("de", bottom.subplots(1, 2, width_ratios=[1.9, 1.0])))
    t = col(wp, "t")
    norm = mcolors.Normalize(0.0, 1.0)
    image = None
    for key, (case, n, kh) in zip("abc", cases):
        ax = axd[key]
        xs, ts, env = grid2(st, "t", "x", "envelope_" + case)
        image = ax.pcolormesh(xs, ts, env, shading="gouraud", cmap=ms.DENSITY_COLORMAP, norm=norm,
                              rasterized=True)
        ax.plot(col(wp, "centroid_exact"), t, color=ms.OCHRE, linewidth=1.2, label="exact centroid")
        ax.plot(col(wp, "centroid_ray_prediction_" + case), t, color=ms.WINE, linestyle=ms.DASHES[1],
                linewidth=1.2, label="discrete ray prediction")
        ax.plot(col(wp, "centroid_" + case)[::6], t[::6], linestyle="none", marker="o", markersize=3.2,
                markerfacecolor="white", markeredgecolor=ms.SLATE, markeredgewidth=0.8,
                label="centroid of $u_h^2$")
        ax.set_xlim(60, 340)
        ax.set_ylim(0, 60)
        ax.set_xticks([100, 200, 300])
        ax.set_xlabel("$x$")
        ms.panel(ax, "(%s) $n=%d$, $k_0h=%s$" % (key, n, kh))
    axd["a"].set_ylabel("$t$")
    for key in "bc":
        axd[key].tick_params(labelleft=False)
    ms.colorbar(top, image, [axd["a"], axd["b"], axd["c"]], r"envelope $A(x,t)$")

    runs = [("n2_well", r"$n=2$, $k_0h=\pi/4$"), ("n2_under", r"$n=2$, $k_0h=\pi$"),
            ("n3_well", r"$n=3$, $k_0h=\pi/4$"), ("n3_under", r"$n=3$, $k_0h=\pi$")]
    xe = col(wp, "centroid_exact")
    ax = axd["d"]
    for i, (case, lab) in enumerate(runs):
        line(ax, t, col(wp, "centroid_ray_prediction_" + case) - xe, i, label=lab)
        st_ = ms.series(i)
        ax.plot(t[::5], (col(wp, "centroid_" + case) - xe)[::5], linestyle="none", marker=st_["marker"],
                markersize=3.4, markerfacecolor="white", markeredgecolor=st_["color"])
    ax.set_xlim(0, 60)
    ax.set_xlabel("$t$")
    ax.set_ylabel(r"$X_h(t)-X(t)$")
    ms.panel(ax, "(d) centroid offset")
    ax = axd["e"]
    l2e = col(wp, "l2_exact")
    ax.plot(t, l2e / l2e[0], color=ms.INK, linewidth=0.9, label="exact")
    for i, (case, lab) in enumerate(runs):
        v = col(wp, "l2_" + case)
        line(ax, t, v / v[0], i)
    ax.set_xlim(0, 60)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("$t$")
    ax.set_ylabel(r"$\|u_h(t)\|/\|u_h(0)\|$")
    ms.panel(ax, "(e) $L^2$ norm")
    from matplotlib.lines import Line2D
    handles = [axd["a"].get_lines()[k] for k in range(3)]
    for i in range(len(runs)):
        st_ = ms.series(i)
        handles.append(Line2D([], [], color=st_["color"], linestyle=st_["linestyle"], marker=st_["marker"],
                              markersize=3.4, markerfacecolor="white", markeredgecolor=st_["color"]))
    handles.append(axd["e"].get_lines()[0])
    labels = ["exact centroid", "discrete ray prediction", r"centroid of $u_h^2$"] + [lab for _, lab in runs] + ["exact"]
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    ms.save(fig, OUT / "fig_packet.pdf")


# ======================================================================================================
# E3: spurious stationary mode
# ======================================================================================================
def fig_stationary():
    rows = read("e3_stationary_modes.csv")
    snaps = read("e3_snapshots.csv")
    schemes = [("central", r"$(\frac12,\frac12,\frac12)$", "own"), ("one_central", r"$(1,\frac12,0)$", "own"),
               ("upwind_110", "$(1,1,0)$", "central"), ("noncentral_3414", r"$(\frac34,\frac34,\frac14)$", "central")]
    fig, axes = plt.subplots(1, 3, figsize=(ms.WIDTH, 2.45), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for k, n in enumerate((2, 3)):
        ax = axes[k]
        for i, (name, lab, which) in enumerate(schemes):
            sel = [r for r in rows if int(r["n"]) == n and r["scheme"] == name and r["datum"] == "grid"
                   and float(r["t"]) > 0]
            tau = col(sel, "t_over_h3")
            if which == "own":
                v = col(sel, "own_kernel_projection_rel")
                v = v / v[0]
            else:
                v = col(sel, "central_kernel_coeff_rel")
            v = np.where(v < 1e-17, np.nan, v)
            line(ax, tau, v, i, label=lab, marker=True, markevery=(2 * i, 8))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-4, 1e4)
        ax.set_ylim(1e-16, 5.0)
        log_ticks(ax, "y", 5)
        log_ticks(ax, "x", 5)
        ms.grid(ax)
        ax.set_xlabel("$t/h^3$")
        ms.panel(ax, "(%s) $n=%d$, $\\theta^*=%s$" % ("ab"[k], n, r"\pi" if n == 2 else "0"))
    axes[0].set_ylabel("$|a(t)|/|a(0)|$")
    axes[1].tick_params(labelleft=False)
    ax = axes[2]
    x = col(snaps, "x")
    cell = col(snaps, "cell").astype(int)
    for i, (name, lab) in enumerate([("central", r"$(\frac12,\frac12,\frac12)$"), ("upwind_110", "$(1,1,0)$")]):
        v = col(snaps, "err_n2_%s_t1" % name)
        st_ = ms.series(0 if i == 0 else 2)
        for c in np.unique(cell):
            s = cell == c
            ax.plot(x[s], v[s], color=st_["color"], linestyle=st_["linestyle"], linewidth=1.1)
    h = 2 * np.pi / 64
    for j in range(1, 16):
        ax.axvline(j * h, color=ms.MIST, linewidth=0.4, zorder=0, gid="background-cell")
    ax.axhline(0.0, color=ms.MIST, linewidth=0.5, zorder=0, gid="background-axis")
    ax.set_xlim(0, 16 * h)
    ax.set_xticks([0, 4 * h, 8 * h, 12 * h, 16 * h])
    ax.set_xticklabels(["$0$", "$4h$", "$8h$", "$12h$", "$16h$"])
    ax.set_ylim(-0.12, 0.12)
    ax.set_xlabel("$x$")
    ax.set_ylabel(r"$u_h-\Pi u$ at $t=1$")
    ms.panel(ax, "(c) $n=2$, grid-scale part")
    handles = [axes[0].get_lines()[k] for k in range(4)]
    labels = [lab for _, lab, _ in schemes]
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    ms.save(fig, OUT / "fig_stationary.pdf")


# ======================================================================================================
# E4, E5: norm histories and transient growth
# ======================================================================================================
def fig_growth():
    rows = read("e4_energy.csv")
    tg = read("e5_transient_growth.csv")
    triples = [("110", "$(1,1,0)$"), ("011", "$(0,1,1)$"), ("101", "$(1,0,1)$"),
               ("1_12_0", r"$(1,\frac12,0)$"), ("0_34_34", r"$(0,\frac34,\frac34)$")]
    fig, axes = plt.subplots(1, 2, figsize=(ms.WIDTH, 2.55))
    ax = axes[0]
    for i, (name, lab) in enumerate(triples):
        sel = [r for r in rows if r["triple"] == name and r["datum"] == "optimal" and float(r["t"]) > 0]
        tau = col(sel, "t_over_h3")
        v = col(sel, "l2_rel")
        line(ax, tau, v, i, label=lab, marker=True, markevery=(5 * i, 25))
    ax.set_xscale("log")
    ax.set_xlim(1e-5, 1e3)
    log_ticks(ax, "x", 5)
    ax.set_ylim(0.0, 1.65)
    ax.set_xlabel("$t/h^3$")
    ax.set_ylabel(r"$\|u_h(t)\|/\|u_h(0)\|$")
    ms.panel(ax, "(a) worst initial datum, $n=2$")
    ms.legend_outside(ax, where="below", ncol=3)
    ax = axes[1]
    for k, n in enumerate((1, 2, 3)):
        sel = [r for r in tg if r["triple"] == "101" and int(r["n"]) == n]
        ax.plot(col(sel, "theta") / np.pi, col(sel, "G_theta"), color=ms.TEAL,
                linestyle=(ms.DASHES[1], ms.DASHES[2], ms.DASHES[3])[k], linewidth=1.3,
                label="$(1,0,1)$, $n=%d$" % n)
    sel = [r for r in tg if r["triple"] == "110" and int(r["n"]) == 2]
    ax.plot(col(sel, "theta") / np.pi, col(sel, "G_theta"), color=ms.NAVY, linestyle=ms.DASHES[0], linewidth=1.3,
            label="$(1,1,0)$, $(0,1,1)$, $n=1,2,3$")
    ax.set_xlim(0, 1)
    ax.set_ylim(0.95, 1.65)
    ax.set_xlabel(r"$\theta/\pi$")
    ax.set_ylabel(r"$\max_t\|e^{-tL(\theta)}\|$")
    ms.panel(ax, "(b) worst-case growth")
    ms.legend_outside(ax, where="below", ncol=2)
    ms.save(fig, OUT / "fig_growth.pdf")


# ======================================================================================================
# E6: KdV
# ======================================================================================================
def fig_kdv():
    sol = read("e6_soliton.csv")
    summ = read("e6_soliton_summary.csv")
    zkr = read("e6_zk_recurrence.csv")
    fig, axes = plt.subplots(2, 2, figsize=(ms.WIDTH, 5.2))
    colour = {1: ms.TEAL, 2: ms.NAVY, 3: ms.WINE}
    marker = {1: "D", 2: "o", 3: "s"}
    # (a) collision
    ax = axes[0, 0]
    xs, lead, data = read_wide("e6_collision_spacetime.csv", ["field", "t"])
    sel = [i for i, r in enumerate(lead) if r["field"] == "n3"]
    ts = np.array([float(lead[i]["t"]) for i in sel])
    im = ax.pcolormesh(xs, ts, data[sel], shading="gouraud", cmap=ms.DENSITY_COLORMAP,
                       norm=mcolors.Normalize(0.0, 2.0), rasterized=True)
    ax.set_xlim(10, 100)
    ax.set_ylim(0, 15)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$t$")
    ms.panel(ax, "(a) two-soliton collision, $n=3$")
    ms.colorbar(fig, im, ax, "$u_h$")
    # (b) Zabusky-Kruskal to the near-recurrence
    ax = axes[0, 1]
    xs, lead, u = read_wide("e6_zk_recurrence_spacetime.csv", ["t", "t_over_tB"])
    ts = np.array([float(r["t_over_tB"]) for r in lead])
    im = ax.pcolormesh(xs, ts, u, shading="gouraud", cmap=ms.SIGNED_COLORMAP,
                       norm=mcolors.TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=2.8), rasterized=True)
    tt = col(zkr, "t_over_tB")
    share = col(zkr, "first_mode_energy_share_m512")
    tr = tt[np.argmax(np.where(tt > 20, share, -1.0))]
    ax.axhline(tr, color=ms.OCHRE, linewidth=0.9, linestyle=ms.DASHES[1])
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 32)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$t/t_B$")
    ms.panel(ax, r"(b) Zabusky--Kruskal, $n=3$")
    ms.colorbar(fig, im, ax, "$u_h$")
    # (c) phase error in time
    ax = axes[1, 0]
    dashes = {160: ms.DASHES[0], 320: ms.DASHES[1], 640: ms.DASHES[2]}
    frac_h = {160: r"\frac12", 320: r"\frac14", 640: r"\frac18"}
    for n, meshes in ((2, (160, 320, 640)), (3, (160, 320))):
        for m in meshes:
            sel = [r for r in sol if int(r["n"]) == n and int(r["m"]) == m and float(r["c"]) == 1.0 and float(r["t"]) > 0]
            ax.plot(col(sel, "t"), np.abs(col(sel, "phase_error")), color=colour[n], linestyle=dashes[m],
                    linewidth=1.2, label="$n=%d$, $h=%s$" % (n, frac_h[m]))
    tg = np.array([2.0, 80.0])
    ax.plot(tg, 2e-8 * tg ** 2, color=ms.SLATE, linewidth=0.8, linestyle=ms.DASHES[3], label=r"$\propto t^2$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 80)
    ax.set_ylim(1e-11, 1e-1)
    log_ticks(ax, "y", 6)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ms.grid(ax)
    ax.set_xlabel("$t$")
    ax.set_ylabel("$|X_h(t)-X(t)|$")
    ms.panel(ax, "(c) soliton phase error, speed $1$")
    # (d) phase error at T against h
    ax = axes[1, 1]
    for n in (1, 2, 3):
        sel = [r for r in summ if int(r["n"]) == n and float(r["c"]) == 1.0]
        h = col(sel, "h")
        pe = col(sel, "abs_phase_error_T")
        ax.plot(h, pe, color=colour[n], linewidth=1.0, marker=marker[n], markersize=3.8, markerfacecolor="white",
                markeredgecolor=colour[n], label="$n=%d$, $T=80$" % n)
        ref = pe[-1] * (h / h[-1]) ** (2 * n + 1)
        ax.plot(h[-3:], ref[-3:] * 0.3, color=ms.SLATE, linewidth=0.8, linestyle=ms.DASHES[2],
                label=r"$\propto h^{2n+1}$" if n == 1 else None)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 2.5)
    ax.set_ylim(1e-11, 1e2)
    log_ticks(ax, "y", 6)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ms.grid(ax)
    ax.set_xlabel("$h$")
    ax.set_ylabel("$|X_h(T)-X(T)|$")
    ms.panel(ax, "(d) phase error against $h$")
    hc, lc = axes[1, 0].get_legend_handles_labels()
    hd, ld = axes[1, 1].get_legend_handles_labels()
    fig.legend(hc + hd, lc + ld, loc="outside lower center", ncol=5, frameon=False)
    ms.save(fig, OUT / "fig_kdv.pdf")


# ======================================================================================================
# E8: transport plus dispersion
# ======================================================================================================
def fig_transport():
    spec = read("e8_spectral.csv")
    gr = read("e8_growth.csv")
    gs = read("e8_growth_summary.csv")
    kb = read("e8_kdv_background.csv")
    fig, axes = plt.subplots(2, 2, figsize=(ms.WIDTH, 5.3))
    from matplotlib.lines import Line2D
    # (a) spectral abscissa against h, word (1,0,1)
    ax = axes[0, 0]
    styles = {("0/1", 1): (ms.TEAL, "o", ms.DASHES[0]), ("0/1", 3): (ms.TEAL, "^", ms.DASHES[1]),
              ("1/2", 1): (ms.PLUM, "o", ms.DASHES[2]), ("1/2", 3): (ms.PLUM, "^", ms.DASHES[3])}
    handles, labels = [], []
    for eta, elab in (("0/1", "0"), ("1/2", r"\frac12")):
        for n in (1, 3):
            c, mk, ls = styles[(eta, n)]
            sel = [r for r in spec if int(r["n"]) == n and r["word"] == "101" and r["eta"] == eta]
            h = col(sel, "h")
            ax.plot(h, col(sel, "predicted_sup_physical"), color=c, linestyle=ls, linewidth=0.9)
            ax.plot(h, col(sel, "sup_im_omega_physical"), linestyle="none", marker=mk, markersize=3.8,
                    markerfacecolor="white", markeredgecolor=c)
            handles.append(Line2D([], [], color=c, linestyle=ls, marker=mk, markersize=3.8, markerfacecolor="white",
                                  markeredgecolor=c))
            labels.append(r"$n=%d$, $\eta=%s$" % (n, elab))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.025, 1.25)
    ax.set_ylim(1e-17, 1e-1)
    log_ticks(ax, "y", 6)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ms.grid(ax)
    ax.set_xlabel("$h$")
    ax.set_ylabel(r"$\sup_\theta\,\mathrm{Im}\,\omega_h$")
    ms.panel(ax, "(a) word $(1,0,1)$")
    ms.legend_outside(ax, where="above", ncol=2, handles=handles, labels=labels)
    # (b), (c) norm histories, eta = 0
    words = (("110", "$(1,1,0)$", ms.NAVY, ms.DASHES[0], "o"), ("011", "$(0,1,1)$", ms.WINE, ms.DASHES[1], "s"),
             ("101", "$(1,0,1)$", ms.TEAL, ms.DASHES[2], "D"))
    for key, n, ax in (("b", 1, axes[0, 1]), ("c", 3, axes[1, 0])):
        handles, labels = [], []
        scale = 1e6 if n == 3 else 1.0
        for j, (w, lab, c, ls, mk) in enumerate(words):
            sel = [r for r in gr if int(r["n"]) == n and r["word"] == w]
            ax.plot(col(sel, "t") / scale, col(sel, "l2_rel"), color=c, linestyle=ls, linewidth=1.2, marker=mk,
                    markersize=3.4, markerfacecolor="white", markeredgecolor=c, markevery=(10 * j, 30))
            handles.append(ax.get_lines()[-1])
            labels.append(lab)
        if n == 1:
            sel = [r for r in gr if int(r["n"]) == 2 and r["word"] == "101"]
            ax.plot(col(sel, "t"), col(sel, "l2_rel"), color=ms.OCHRE, linestyle=ms.DASHES[3], linewidth=1.2,
                    marker="^", markersize=3.4, markerfacecolor="white", markeredgecolor=ms.OCHRE, markevery=(5, 30))
            handles.append(ax.get_lines()[-1])
            labels.append("$(1,0,1)$, $n=2$")
        g = [r for r in gs if int(r["n"]) == n and r["word"] == "101"][0]
        sel = [r for r in gr if int(r["n"]) == n and r["word"] == "101"]
        tt = col(sel, "t")
        v = col(sel, "l2_rel")
        sig = float(g["mesh_spectral_abscissa"])
        i0 = len(tt) // 3
        ax.plot(tt[i0:] / scale, v[-1] * np.exp(sig * (tt[i0:] - tt[-1])) * 4.0, color=ms.SLATE, linewidth=0.8,
                linestyle=ms.DASHES[5])
        handles.append(ax.get_lines()[-1])
        labels.append(r"$\mathrm{e}^{\sigma t}$")
        ax.set_yscale("log")
        ax.set_xlim(0, tt[-1] / scale)
        ax.set_ylim(0.3, 3e5)
        log_ticks(ax, "y", 5)
        ms.grid(ax)
        ax.set_xlabel("$t$" if n == 1 else "$t/10^6$")
        ax.set_ylabel(r"$\|u_h(t)\|/\|u_h(0)\|$")
        ms.panel(ax, "(%s) $\\eta=0$, $n=%d$, $h=%s$" % (key, n, hfrac(float(g["h"]))))
        ms.legend_outside(ax, where="above", ncol=3, handles=handles, labels=labels)
    # (d) KdV on a constant background
    ax = axes[1, 1]
    t = col(kb, "t")
    curves = [("kdv_101_llf", "linear_101_eta0", "$(1,0,1)$, LLF", ms.TEAL, ms.DASHES[0], "o"),
              ("kdv_101_ec", "linear_101_eta12", "$(1,0,1)$, EC", ms.PLUM, ms.DASHES[1], "s"),
              ("kdv_110_llf", "linear_110_eta0", "$(1,1,0)$, LLF", ms.NAVY, ms.DASHES[2], "D"),
              ("kdv_110_ec", "linear_110_eta12", "$(1,1,0)$, EC", ms.WINE, ms.DASHES[3], "^")]
    handles, labels = [], []
    for nl, lin, lab, c, ls, mk in curves:
        ax.plot(t, col(kb, lin), color=c, linestyle=ls, linewidth=1.0)
        ax.plot(t[::16], col(kb, nl)[::16], linestyle="none", marker=mk, markersize=3.6, markerfacecolor="white",
                markeredgecolor=c)
        handles.append(Line2D([], [], color=c, linestyle=ls, marker=mk, markersize=3.6, markerfacecolor="white",
                              markeredgecolor=c))
        labels.append(lab)
    ax.set_yscale("log")
    ax.set_xlim(0, 120)
    ax.set_ylim(0.3, 1e7)
    log_ticks(ax, "y", 5)
    ms.grid(ax)
    ax.set_xlabel("$t$")
    ax.set_ylabel(r"$\|u_h-\bar u\|/\|u_h(0)-\bar u\|$")
    ms.panel(ax, r"(d) KdV on $u=1$, $n=1$, $h=\frac14$")
    ms.legend_outside(ax, where="above", ncol=2, handles=handles, labels=labels)
    ms.save(fig, OUT / "fig_transport.pdf")


if __name__ == "__main__":
    ms.configure()
    fig_packet()
    fig_stationary()
    fig_growth()
    fig_kdv()
    fig_transport()
    print("figures written")
