#!/usr/bin/env python3
"""Fig. 6 (fig:alignment-merger): alignment time vs GW merger time.

``T_align/T_merger`` for a ``|211>`` cloud with ``X = 0.01`` in the
``(alpha, a/M)`` plane (log-log, ``alpha in [0.01, 0.3]``,
``a/M in [1e2, 1e8]``):

* left, small backreaction, ``q = 1``: eqn:ratio-locked-merger above the dashed
  crossover line ``T_lt/T_tidal = (1 + S_c/S)^{3/2}/(sqrt(2/m_a) C_1)`` and
  eqn:ratio-unlocked-merger below it; hatched band: one decade in
  ``T_lt/T_tidal`` on either side of the line;
* right, large backreaction: eqn:ratio-strong-merger; dashed: ``a = a_Omega``;
  dash-dotted: ``S_c = L_*`` for ``q = 1e-3, 1e-4, 1e-5`` (read off the
  published figure);
* both: dotted hyperfine resonance ``Omega = E_211 - E_210`` (eqn:a-hyperfine,
  ``q = 1`` left, ``q << 1`` right) with everything above it faded; green /
  red backgrounds for ratio below / above one; contours ``1e-2, 1e-1, 1, 1e2,
  1e4, 1e6, 1e8``; gray: companion inside the cloud, ``a < n^2 M/alpha^2``.

Physics from :mod:`gravatom.alignment_merger` (ratios "as printed" or
"assembled" from the timescale definitions) and :mod:`gravatom.timescales`.

Two choices are needed to reproduce the published figure; both are options of
:mod:`gravatom.alignment_merger` and are checked against the figure (gates
below):

``--c3 alpha`` (default)  ``a_Omega`` with ``C_3 = (sqrt(2 m_a) C_1 alpha^7 T_lt/M)^{2/7}``
                          evaluated at the actual alpha (eqn:T_lt on the
                          threshold, i.e. ``[27 (1+4 alpha^2)]^{2/7}``), as
                          defined in Sec. 3.6 (``c3="alpha"``).  ``--c3 constant``
                          uses the quoted small-alpha value ``C_3 ~ 2.6``
                          (2.564, ``c3="constant"``, the default of
                          ``gravatom.alignment_merger``); it moves the
                          right-panel contours by up to ~9 px (600 dpi) away
                          from the published ones.
``S_c = L_*`` lines       ``a/M = (X/alpha)^2 (1+q)/q^2``, i.e. at leading order in
                          ``X`` like the printed ratio formulas
                          (``a_Sc_equals_L(..., mode="printed")``); the
                          definitions give an extra ``(1+X)^{-3}``, 3 px lower
                          (``mode="assembled"``, used with ``--mode assembled``).

Options: ``--mode printed|assembled`` (default printed, what the caption says
the figure shows), ``--spectrum detweiler|leaver`` (used by the crossover line,
``S_c/S`` and, in assembled mode, by ``T_lt`` and ``T_abs``), ``--fast``,
``--out``.  Non-default choices draw a figure that is not the published one:
the gates then compare the published figure with the published choices, and
the offsets of the drawn lines are recorded as a ``[NOTE]``.

Outputs: ``fig6_alignment_merger.{pdf,png}`` and ``fig6_alignment_merger.npz``
(grids, both ratio maps in both modes, all boundary lines).

Gates (``checklib.verify.Checker``, exit code 0 iff all pass): ~100 points
read off the published figure on every line (contours, dashed, dotted,
dash-dotted, gray boundary) reproduced within 1.5 px at 600 dpi; the dashed
line is where the printed locked and unlocked ratios match; the hatched band
spans one decade of ``T_lt/T_tidal`` (eqn:T_lt, eqn:T_tidal); the dotted line
is the Keplerian frequency equal to the Detweiler hyperfine splitting
(prefactor 3.8e3 of eqn:a-hyperfine); the gray region is ``a < 4M/alpha^2``;
where the ratio-one contours sit relative to ``alpha = 0.2``; printed vs
assembled ratios agree at leading order and the contour shifts between them
are quantified.

Run:  python figures/fig6_alignment_merger.py [--fast] [--mode printed|assembled] [--c3 alpha|constant]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import style  # noqa: E402

style.repo_paths()
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from checklib.verify import Checker  # noqa: E402
from gravatom import alignment_merger as am  # noqa: E402
from gravatom import timescales as ts  # noqa: E402
from gravatom.spectrum import Detweiler  # noqa: E402

NAME = "fig6_alignment_merger"
#: numbers printed in the paper that are compared against below
PRINTED = {"a_hyperfine prefactor": "3.8e3"}   # eqn:a-hyperfine
X_CLOUD = 0.01                       # caption: X = 0.01
Q_LEFT = 1.0                         # caption: q = 1 (left)
Q_LARGE = 1e-5                       # q used by the right panel where a value is needed (q << 1)
Q_LINES = [1e-3, 1e-4, 1e-5]         # dash-dotted S_c = L_* lines (labels of the published figure)
N_CLOUD = 2                          # n of |211>: gray region a < n^2 M/alpha^2
LEVELS = [-2, -1, 0, 2, 4, 6, 8]     # log10 of the contour levels
ALPHA_RANGE, A_RANGE = (0.01, 0.3), (1e2, 1e8)


def make_spectrum(name):
    if name == "detweiler":
        return None                       # gravatom default: Detweiler(E_in_Gamma="mu")
    from gravatom.leaver import LeaverTable
    return LeaverTable.load()


# ---------------------------------------------------------------------------
# Ratios and lines (gravatom.alignment_merger)
# ---------------------------------------------------------------------------
def a_Omega(alpha, X, c3, mode, spectrum):
    """Dashed line of the right panel: a_Omega as printed (C_3 per ``c3``) or exact."""
    if mode == "assembled":
        return am.a_Omega_line(alpha, X, Q_LARGE, "exact", spectrum)
    return am.a_Omega_line(alpha, X, mode="printed", spectrum=spectrum, c3=c3)


def ratio_strong(alpha, a, X, c3, mode, spectrum):
    """eqn:ratio-strong-merger (printed, C_3 per ``c3``) or assembled from the definitions."""
    return am.ratio_strong_merger(alpha, a, X, Q_LARGE if mode == "assembled" else None, mode, spectrum, c3)


def ratio_small(alpha, a, X, mode, spectrum):
    return am.alignment_merger_map(alpha, a, X, Q_LEFT, "small", mode, spectrum)


def a_hyperfine(alpha, q, X, mode, spectrum):
    """eqn:a-hyperfine (printed) or its definition (Kepler + spectrum)."""
    return am.a_hyperfine_line(alpha, q, X, "printed" if mode == "printed" else "def", spectrum)


# ---------------------------------------------------------------------------
# Layout (positions read off the published figure, data coordinates)
# ---------------------------------------------------------------------------
LEFT = dict(
    labels={-2: [(0.0277, 9.2e5)], -1: [(0.0374, 1.31e6), (0.022, 9.5e4)], 0: [(0.0583, 4.6e5), (0.0444, 1.52e4)],
            2: [(0.106, 930), (0.1003, 3.5e5)], 4: [(0.1235, 8.4e5)], 6: [(0.149, 3.1e6)], 8: [(0.184, 8.2e6)]},
    cloud_text=(0.0212, 1970), box=r"small backreaction, $q\:=\:1$")
RIGHT = dict(
    labels={-2: [(0.0218, 1.9e5)], -1: [(0.0212, 3.97e4), (0.0532, 1.66e4)], 0: [(0.0393, 1.24e5), (0.0296, 8.3e3)],
            2: [(0.0596, 1.9e5)], 4: [(0.072, 5.9e5)], 6: [(0.1424, 2.3e5)], 8: [(0.1225, 4.06e6)]},
    cloud_text=(0.0181, 2230), box="large backreaction",
    q_text={1e-5: (0.2231, 1.48e7), 1e-4: (0.163, 4.92e5), 1e-3: (0.1993, 4.22e3)})
FMT = {-2: r"$10^{-2}$", -1: r"$10^{-1}$", 0: r"$1$", 2: r"$10^{2}$", 4: r"$10^{4}$", 6: r"$10^{6}$", 8: r"$10^{8}$"}
LW_ONE, LW_CONT = 1.0, 0.75
FONT_TXT = 8.5                            # boxes, legends, region labels (smaller than in Figs. 2-3)
DASHED = (0, (3.4, 2.9))                  # ~3.1 pt dash, 2.6 pt gap at lw 0.9
DASHDOT = (0, (5.2, 2.0, 1.2, 2.0))       # at lw 0.6
DOTTED = (0, (0.9, 0.85))                 # at lw 0.9
CONT_COLOR = {-2: style.GREEN, -1: style.GREEN, 0: "k", 2: style.RED, 4: style.RED, 6: style.RED, 8: style.RED}


def draw_panel(ax, al, aa, R, layout, a_hf_fun, extra):
    """Backgrounds, contours, labels, hyperfine line and fade, gray cloud region."""
    L = np.log10(R)
    ax.contourf(al, aa, L, levels=[-1e3, 0, 1e3], colors=[style.TINT["fast"], style.TINT["slow"]], zorder=0)
    cs = {}
    for lv in LEVELS:
        cs[lv] = ax.contour(al, aa, L, levels=[lv], colors=[CONT_COLOR[lv]],
                            linewidths=LW_ONE if lv == 0 else LW_CONT, linestyles="solid", zorder=2)
    verts = {lv: style.contour_vertices(cs[lv]) for lv in LEVELS}           # before label gaps
    for lv, pos in layout["labels"].items():
        style.label_contours(ax, cs[lv], pos, fmt={float(lv): FMT[lv]}, fontsize=8.0, inline_spacing=2.5)
    extra(ax)                                                                # panel-specific lines
    x = np.logspace(math.log10(ALPHA_RANGE[0]), math.log10(ALPHA_RANGE[1]), 600)
    ahf = a_hf_fun(x)
    ax.fill_between(x, ahf, A_RANGE[1] * 10, color="white", alpha=style.FADE_OPACITY, lw=0, zorder=4)
    ax.plot(x, ahf, color=style.GRAY_DOTTED, lw=0.9, ls=DOTTED, zorder=5)
    acl = N_CLOUD**2 / x**2
    ax.fill_between(x, A_RANGE[0] / 10, acl, color=style.TINT["cloud"], lw=0, zorder=6)
    ax.text(*layout["cloud_text"], "inside the cloud", color=style.GRAY_TEXT, fontsize=FONT_TXT + 0.5,
            ha="center", va="center", zorder=7)
    style.inset_box(ax, layout["box"], x=0.965, y=0.955, ha="right", va="top", fontsize=FONT_TXT + 0.5)
    return cs, verts


# ---------------------------------------------------------------------------
# Landmarks read off the published figure (600-dpi render; frame centres ->
# data).  Each entry: (line id, [(alpha, a/M), ...]).  Read-off accuracy:
# +-1.5 px perpendicular to the line (1 decade of a/M = 263.75 px, of alpha = 1215.6 px).
# ---------------------------------------------------------------------------
TOL_PX = 1.5
PX_DEC_A = 1582.5 / 6.0
PX_DEC_AL = 1795.5 / math.log10(30.0)
LANDMARKS = {
    ("L", "level", 0): [(0.01199, 1.847e5), (0.02501, 4.241e4), (0.06001, 7367), (0.12, 1838), (0.1701, 918.4),
                        (0.02, 3.091e7), (0.04001, 2.302e6), (0.08004, 9.104e4), (0.14, 4558), (0.1801, 1128)],
    ("L", "level", -2): [(0.01199, 5.846e5), (0.03, 9.346e4), (0.05004, 3.351e4), (0.06498, 1.984e4)],
    ("L", "level", -1): [(0.01199, 5.218e7), (0.045, 4.421e5), (0.06997, 5.657e4), (0.1001, 8927)],
    ("L", "level", 2): [(0.01199, 5.833e4), (0.03, 9325), (0.06001, 2327), (0.2499, 134),
                        (0.2401, 2277), (0.2701, 1204), (0.2902, 812.7)],
    ("L", "crossover", None): [(0.01099, 2.184e6), (0.03012, 1.83e5), (0.05681, 3.207e4), (0.09896, 6027),
                               (0.1601, 1325)],
    ("L", "hyperfine", None): [(0.02429, 9.045e7), (0.03613, 1.415e7), (0.0549, 2.019e6), (0.08345, 2.882e5),
                               (0.1246, 4.548e4), (0.19, 6663), (0.2919, 997.8)],
    ("L", "cloud", None): [(0.0125, 2.556e4), (0.02, 9956), (0.04001, 2485)],
    ("R", "level", 0): [(0.01199, 7.481e4), (0.02001, 2.128e4), (0.04996, 2297), (0.09996, 433.5),
                        (0.015, 2.447e6), (0.03001, 2.933e5), (0.06004, 2.624e4), (0.1199, 1692), (0.1699, 378.6),
                        (0.2, 174.8), (0.2097, 134.0), (0.2117, 124.9)],
    ("R", "level", 2): [(0.01199, 2.959e7), (0.03001, 1.859e6), (0.1199, 1.082e4), (0.2, 1280), (0.2802, 312.5),
                        (0.205, 1157), (0.2199, 860.2), (0.2501, 500.6)],
    ("R", "level", -1): [(0.01199, 1.258e5), (0.03001, 1.363e4), (0.06004, 2653), (0.08493, 1297)],
    ("R", "a_Omega", None): [(0.01099, 4.087e5), (0.01967, 8.947e4), (0.04134, 1.191e4), (0.06727, 2946),
                             (0.09771, 972), (0.1236, 477.2), (0.1584, 224.2), (0.1712, 177.2)],
    ("R", "hyperfine", None): [(0.02308, 9.045e7), (0.03439, 1.415e7), (0.0522, 2.019e6), (0.07933, 2.882e5),
                               (0.1208, 4.15e4), (0.1845, 6053), (0.2951, 756.8)],
    ("R", "Sc=L", 1e-3): [(0.01099, 8.289e5), (0.0303, 1.094e5), (0.06119, 2.67e4), (0.09977, 1.009e4),
                          (0.1499, 4421), (0.2, 2506)],
    ("R", "Sc=L", 1e-4): [(0.0105, 9.084e7), (0.02259, 1.963e7), (0.04003, 6.255e6)],
    ("R", "Sc=L", 1e-5): [(0.1131, 7.831e7), (0.2249, 1.989e7), (0.2899, 1.188e7)],
    ("R", "cloud", None): [(0.01251, 2.556e4), (0.02001, 9956), (0.04003, 2485), (0.07993, 625.5), (0.1401, 202.8)],
}


def perp_px(alpha, a, curve_roots):
    """Perpendicular distance (px at 600 dpi) of the point (alpha, a) from the
    nearest branch of a curve given as ``curve_roots(alpha) -> array of a``."""
    r = np.atleast_1d(curve_roots(alpha))
    r = r[np.isfinite(r) & (r > 0)]
    if len(r) == 0:
        return np.inf
    j = np.argmin(np.abs(np.log10(r) - math.log10(a)))
    dv = (math.log10(a) - math.log10(r[j])) * PX_DEC_A
    h = 1e-3
    r1 = np.atleast_1d(curve_roots(alpha * (1 + h)))
    r0 = np.atleast_1d(curve_roots(alpha * (1 - h)))
    try:
        s = ((math.log10(r1[np.argmin(np.abs(np.log10(r1) - math.log10(r[j])))]) -
              math.log10(r0[np.argmin(np.abs(np.log10(r0) - math.log10(r[j])))])) /
             (math.log10(1 + h) - math.log10(1 - h)))
    except ValueError:
        s = 0.0
    return dv / math.sqrt(1 + (s * PX_DEC_A / PX_DEC_AL) ** 2)


def level_roots(ratio_fun, level):
    """``alpha -> all a/M in [10, 1e9] with ratio(alpha, a) = level`` (root-polished)."""
    grid = np.logspace(1, 9, 3001)

    def roots(alpha):
        g = np.log10(ratio_fun(alpha, grid)) - level
        idx = np.where(np.isfinite(g[:-1]) & np.isfinite(g[1:]) & (np.sign(g[:-1]) != np.sign(g[1:])))[0]
        out = []
        for i in idx:
            f = lambda la: math.log10(float(ratio_fun(alpha, 10**la))) - level
            try:
                out.append(10 ** brentq(f, math.log10(grid[i]), math.log10(grid[i + 1]), xtol=1e-12))
            except ValueError:
                pass
        return np.array(out)
    return roots


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=style.default_outdir(), help="output directory (default figures/output/)")
    ap.add_argument("--fast", action="store_true", help="coarse grid (smoke run)")
    ap.add_argument("--mode", choices=["printed", "assembled"], default="printed",
                    help="ratio formulas as printed (default) or assembled from the timescale definitions")
    ap.add_argument("--c3", choices=["alpha", "constant"], default="alpha",
                    help="C_3 in the printed a_Omega: at the actual alpha (default, as published) or 2.564")
    ap.add_argument("--spectrum", choices=["detweiler", "leaver"], default="detweiler")
    ap.add_argument("--n", type=int, default=None, help="grid points per axis (default 700, --fast 150)")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args(argv)
    t0 = time.time()
    style.setup()
    spectrum = make_spectrum(args.spectrum)
    n = args.n or (150 if args.fast else 700)
    X = X_CLOUD
    al = np.logspace(math.log10(ALPHA_RANGE[0]), math.log10(ALPHA_RANGE[1]), n)
    aa = np.logspace(math.log10(A_RANGE[0]), math.log10(A_RANGE[1]), n)
    A, AA = np.meshgrid(al, aa)
    print(f"[{NAME}] mode = {args.mode}, C_3 = {args.c3}, spectrum = {args.spectrum}, grid {n} x {n}")
    maps = {}
    for mode in ("printed", "assembled"):
        maps[("L", mode)] = ratio_small(A, AA, X, mode, spectrum)
        maps[("R", mode)] = ratio_strong(A, AA, X, args.c3, mode, spectrum)
    RL, RR = maps[("L", args.mode)], maps[("R", args.mode)]

    fig, (axL, axR) = style.merger_figure()
    a_cross = lambda x: am.a_crossover(x, Q_LEFT, X, spectrum)
    a_hf_L = lambda x: a_hyperfine(x, Q_LEFT, X, args.mode, spectrum)
    a_hf_R = lambda x: a_hyperfine(x, 0.0, X, args.mode, spectrum)          # q << 1
    a_Om = lambda x: a_Omega(x, X, args.c3, args.mode, spectrum)

    def extra_left(ax):
        x = np.logspace(math.log10(ALPHA_RANGE[0]), math.log10(ALPHA_RANGE[1]), 400)
        ac = a_cross(x)
        style.hatch_region(ax, x, ac * 10 ** (-1 / 3), ac * 10 ** (1 / 3), zorder=1.5)
        ax.plot(x, ac, color="k", lw=0.9, ls=DASHED, zorder=3)
        lab = dict(fontsize=style.FONT_INSET, color="k", zorder=3.5)
        style.text_along(ax, 0.0144, 2.0e6, "locked", a_cross, **lab)
        style.text_along(ax, 0.0144, 7.1e5, "unlocked", a_cross, **lab)
        ax.legend([Line2D([], [], color="k", lw=0.9, ls=DASHED)],
                  [r"$T_{\rm LT}/T_{\rm tidal}=(1+S_{\rm c}/S)^{3/2}/(\sqrt{2/m_a}\,\mathcal{C}_1)$"],
                  loc="lower left", bbox_to_anchor=(0.012, 0.025), borderaxespad=0.0, handlelength=1.3,
                  fontsize=FONT_TXT, framealpha=1.0).set_zorder(10)

    def extra_right(ax):
        x = np.logspace(math.log10(ALPHA_RANGE[0]), math.log10(ALPHA_RANGE[1]), 400)
        ax.plot(x, a_Om(x), color="k", lw=0.9, ls=DASHED, zorder=3)
        for q in Q_LINES:
            f = lambda xx, q=q: am.a_Sc_equals_L(xx, q, X, args.mode)
            ax.plot(x, f(x), color=style.GRAY_DASHDOT, lw=0.6, ls=DASHDOT, zorder=3)
            style.text_along(ax, *RIGHT["q_text"][q], rf"$q\:=\:10^{{{int(round(math.log10(q)))}}}$", f,
                             fontsize=7.0, color=style.GRAY_DASHDOT, zorder=3.5)
        ax.legend([Line2D([], [], color="k", lw=0.9, ls=DASHED),
                   Line2D([], [], color=style.GRAY_DASHDOT, lw=0.6, ls=DASHDOT)],
                  [r"$a=a_\Omega$", r"$S_{\rm c}=L_*$"], loc="lower left", bbox_to_anchor=(0.012, 0.025),
                  borderaxespad=0.0, handlelength=1.3, fontsize=FONT_TXT, framealpha=1.0).set_zorder(10)

    csL, vL = draw_panel(axL, al, aa, RL, LEFT, a_hf_L, extra_left)
    csR, vR = draw_panel(axR, al, aa, RR, RIGHT, a_hf_R, extra_right)
    paths = style.save(fig, args.out, NAME, dpi=args.dpi)
    t_fig = time.time() - t0

    # ------------------------------------------------------------------ data
    x = al
    sub = slice(None, None, 2)                       # maps stored on every second grid point
    arrays = dict(alpha=al[sub], a_over_M=aa[sub],
                  ratio_left_printed=maps[("L", "printed")][sub, sub],
                  ratio_left_assembled=maps[("L", "assembled")][sub, sub],
                  ratio_right_printed=maps[("R", "printed")][sub, sub],
                  ratio_right_assembled=maps[("R", "assembled")][sub, sub], alpha_lines=x,
                  a_crossover=a_cross(x), a_hyperfine_q1=a_hf_L(x), a_hyperfine_q0=a_hf_R(x),
                  a_Omega=a_Om(x), a_cloud=N_CLOUD**2 / x**2,
                  a_Sc_eq_L=np.array([am.a_Sc_equals_L(x, q, X, args.mode) for q in Q_LINES]),
                  q_lines=np.array(Q_LINES))
    doc = dict(alpha="grid of alpha (columns of the maps)", a_over_M="grid of a/M (rows of the maps)",
               alpha_lines="alpha grid of the boundary lines below",
               ratio_left_printed="T_align/T_merger, left panel (q=1): eqn:ratio-locked-merger above the "
                                  "crossover, eqn:ratio-unlocked-merger below (as printed)",
               ratio_left_assembled="same, assembled from the timescale definitions (gravatom 'assembled')",
               ratio_right_printed=f"T_align/T_merger, right panel: eqn:ratio-strong-merger (C_3: {args.c3})",
               ratio_right_assembled=f"same, assembled from the definitions (q = {Q_LARGE:g}, exact a_Omega)",
               a_crossover="dashed line, left: T_lt/T_tidal = (1+S_c/S)^{3/2}/(sqrt(2) C_1) (vs alpha)",
               a_hyperfine_q1=f"dotted line, left: eqn:a-hyperfine, q = 1 ({args.mode})",
               a_hyperfine_q0=f"dotted line, right: eqn:a-hyperfine, q -> 0 ({args.mode})",
               a_Omega=f"dashed line, right: a_Omega ({args.mode}, C_3: {args.c3})",
               a_cloud="gray region boundary a = 4 M/alpha^2",
               a_Sc_eq_L="dash-dotted lines S_c = L_* (rows: q_lines)", q_lines="q of the S_c = L_* lines")
    doc["README_maps"] = "maps have shape (len(a_over_M), len(alpha))"
    arrays["README_maps"] = np.array(doc["README_maps"])
    npz = style.save_npz(args.out, NAME, doc, **arrays)

    # ------------------------------------------------------------------ gates
    ck = Checker("Fig. 6 (fig:alignment-merger) -- T_align/T_merger")
    # Landmarks read off the published figure are compared with the choices that the published
    # figure uses (printed ratios, C_3 at the actual alpha, Detweiler); other choices draw a
    # different figure, whose offsets from the published lines are recorded as notes.
    published = args.mode == "printed" and args.c3 == "alpha" and args.spectrum == "detweiler"

    def landmark_offsets(mode, c3, spec):
        """Max perpendicular offset [px] of each published line from the computed one."""
        curves = {"L": lambda lv: level_roots(lambda x_, a_: ratio_small(x_, a_, X, mode, spec), lv),
                  "R": lambda lv: level_roots(lambda x_, a_: ratio_strong(x_, a_, X, c3, mode, spec), lv)}
        explicit = {("L", "crossover"): lambda x_: am.a_crossover(x_, Q_LEFT, X, spec),
                    ("L", "hyperfine"): lambda x_: a_hyperfine(x_, Q_LEFT, X, mode, spec),
                    ("R", "hyperfine"): lambda x_: a_hyperfine(x_, 0.0, X, mode, spec),
                    ("R", "a_Omega"): lambda x_: a_Omega(x_, X, c3, mode, spec),
                    ("L", "cloud"): lambda x_: N_CLOUD**2 / x_**2, ("R", "cloud"): lambda x_: N_CLOUD**2 / x_**2}
        out = {}
        for (side, kind, par), pts in LANDMARKS.items():
            if kind == "level":
                roots = curves[side](par)
                name = f"ratio = 1e{par:+d}" if par else "ratio = 1"
            elif kind == "Sc=L":
                roots = (lambda q: (lambda x_: np.atleast_1d(am.a_Sc_equals_L(x_, q, X, mode))))(par)
                name = f"S_c = L_* (q = {par:g})"
            else:
                f = explicit[(side, kind)]
                roots = (lambda f: (lambda x_: np.atleast_1d(f(x_))))(f)
                name = kind
            d = np.array([perp_px(a0, a1, roots) for a0, a1 in pts])
            out[(side, name, len(pts))] = float(np.max(np.abs(d)))
        return out

    pub = landmark_offsets("printed", "alpha", None)
    for (side, name, npt), d in pub.items():
        ck.num(f"{'left' if side == 'L' else 'right'} panel: {name}: max offset from {npt} read-off points "
               f"[px at 600 dpi]", d, 0.0, atol=TOL_PX)
    if not published:
        mine = landmark_offsets(args.mode, args.c3, spectrum)
        moved = {k: v for k, v in mine.items() if v > TOL_PX}
        ck.note(f"the drawn figure (mode = {args.mode}, C_3 = {args.c3}, spectrum = {args.spectrum}) is not the "
                "published one",
                f"{len(moved)} of {len(mine)} published lines are more than {TOL_PX} px away"
                + (": " + ", ".join(f"{'left' if k[0] == 'L' else 'right'} {k[1]} "
                                     + (f"{v:.1f} px" if np.isfinite(v) else "(some read-off points not reached)")
                                     for k, v in sorted(moved.items(), key=lambda kv: -kv[1])) if moved else ""))
    # which C_3 / S_c = L_* convention does the published figure use?
    d_c3 = {}
    for c3 in ("alpha", "constant"):
        roots = level_roots(lambda x_, a_: ratio_strong(x_, a_, X, c3, "printed", None), 2)
        d_c3[c3] = max(abs(perp_px(a0, a1, roots)) for a0, a1 in LANDMARKS[("R", "level", 2)])
    ck.true(f"right panel: the published 1e2 contour is drawn with C_3 at the actual alpha (offset <= {TOL_PX} px), "
            f"not with the constant 2.564 (offset > {TOL_PX} px)", d_c3["alpha"] <= TOL_PX < d_c3["constant"],
            kind="NUM ", note=f"max offsets {d_c3['alpha']:.1f} px (alpha) and {d_c3['constant']:.1f} px (constant)")
    roots_aO = lambda c3: (lambda x_: np.atleast_1d(a_Omega(x_, X, c3, "printed", None)))
    dO = {c3: max(abs(perp_px(a0, a1, roots_aO(c3))) for a0, a1 in LANDMARKS[("R", "a_Omega", None)])
          for c3 in ("alpha", "constant")}
    ck.note("C_3 of a_Omega (Sec. 3.6, used by eqn:ratio-strong-merger)",
            f"the paper quotes C_3 ~ 2.6, its alpha -> 0 value {float(am.C3_value(0.0)):.3f}; the definition "
            f"C_3 = (sqrt(2 m_a) C_1 alpha^7 T_lt/M)^(2/7) = [27 (1+4 alpha^2)]^(2/7) is {float(am.C3_value(0.1, 'alpha')):.3f} "
            f"at alpha = 0.1 and {float(am.C3_value(0.2, 'alpha')):.3f} at alpha = 0.2, and the published figure uses it: "
            f"with the constant the dashed a = a_Omega line moves by up to {dO['constant']:.1f} px "
            f"({dO['alpha']:.1f} px with C_3(alpha)) and the 1e2 contour by {d_c3['constant']:.1f} px")
    d_def = max(abs(perp_px(a0, a1, lambda x_: np.atleast_1d(am.a_Sc_equals_L(x_, 1e-3, X, "assembled"))))
                for a0, a1 in LANDMARKS[("R", "Sc=L", 1e-3)])
    d_pr = max(abs(perp_px(a0, a1, lambda x_: np.atleast_1d(am.a_Sc_equals_L(x_, 1e-3, X, "printed"))))
               for a0, a1 in LANDMARKS[("R", "Sc=L", 1e-3)])
    ck.note("S_c = L_* lines (dash-dotted)",
            f"the published lines are a/M = (X/alpha)^2 (1+q)/q^2, leading order in X like the printed ratios "
            f"({d_pr:.1f} px from the published q = 1e-3 line); the definitions (eqn:orbital-definitions, "
            f"M + M_c = (1+X) M, S_c = X M^2/alpha) give an extra (1+X)^-3 = {(1 + X) ** -3:.3f}, "
            f"{d_def:.1f} px away")

    # the dashed line is where the two printed small-backreaction ratios match
    xs = np.logspace(-2, math.log10(0.3), 60)
    ac = am.a_crossover(xs, Q_LEFT, X)
    rr = am.ratio_locked_merger(xs, ac, Q_LEFT, X) / am.ratio_unlocked_merger(xs, ac, Q_LEFT, X)
    ck.num("left: on the dashed line eqn:ratio-locked-merger / eqn:ratio-unlocked-merger = (1+X)^2 "
           "(they match up to the (1+X) factors the printed ratios drop)", float(np.max(np.abs(rr / (1 + X) ** 2 - 1))),
           0.0, atol=1e-9)
    # hatched band: one decade of T_lt/T_tidal (definitions eqn:T_lt, eqn:T_tidal) on either side
    for s in (+1, -1):
        edge = ac * 10 ** (s / 3)
        ratio = ts.timescales_ratio(xs, Q_LEFT, edge, X, 0.0, 2, 1, 1.0, None) / am.crossover_ratio(xs, X)
        ck.num(f"left: hatched band edge {'upper' if s > 0 else 'lower'}: T_lt/T_tidal = 10^{-s:+d} x crossover",
               float(np.max(np.abs(np.log10(ratio) + s))), 0.0, atol=1e-12)
    ck.num("left: crossover T_lt/T_tidal (definitions) at alpha = 0.01, 0.3 matches eqn:timescales-ratio (printed)",
           float(np.max(np.abs(ts.timescales_ratio(np.array([0.01, 0.3]), 1.0, np.array([3e6, 200]), X)
                               / ts.timescales_ratio_printed(np.array([0.01, 0.3]), 1.0, np.array([3e6, 200]), X)
                               - 1))), 0.0, atol=2e-3, note="printed prefactor 0.0293 has 3 digits")
    # dotted line: Kepler frequency = hyperfine splitting E_211 - E_210 (Detweiler, on the threshold)
    det = Detweiler(E_in_Gamma="mu")
    at02 = 4 * 0.2 / (1 + 4 * 0.2**2)
    dE = det.dE(2, 1, 1, 0, 0.2, at02)
    a_kep = ((1 + 0.0) * (1 + 0.0) / dE**2) ** (1 / 3)        # Omega^2 = (1+q)(M+M_c)/a^3, q = X = 0
    ck.val("eqn:a-hyperfine prefactor [M]: Kepler + E_211-E_210 (eqn:E_nlm) at alpha = 0.2, q = X = 0",
           a_kep / (1 + 4 * 0.2**2) ** (2 / 3), PRINTED["a_hyperfine prefactor"])
    xs2 = np.logspace(-2, math.log10(0.3), 30)
    ck.num("dotted line: eqn:a-hyperfine (printed) vs its definition, max rel. difference over the panel",
           float(np.max(np.abs(am.a_hyperfine_line(xs2, 1.0, X) / am.a_hyperfine_line(xs2, 1.0, X, "def") - 1))),
           0.0, atol=1e-3, note="rounding of the printed 3.8e3")
    # where the ratio-one contours of the published figure sit relative to alpha = 0.2
    # (printed ratios, C_3 at the actual alpha, Detweiler: the published choices)
    f_apex = lambda x_: math.log10(float(ratio_small(x_, am.a_crossover(x_, Q_LEFT, X) * 1.000001,
                                                     X, "printed", None)))
    apex = brentq(f_apex, 0.1, 0.29)
    a_cr = brentq(lambda x_: math.log10(float(am.ratio_crossover_merger(x_, Q_LEFT, X))), 0.1, 0.29)
    ck.num("left: the two ratio-one branches meet on the dashed line at alpha (read off: 0.1983)",
           apex, 0.1983, atol=0.002, rtol=0, note="read-off accuracy 1.5 px")
    ck.num("left: ... same as eqn:ratio-crossover-merger = 1 (its small-alpha expansion)", a_cr, apex, rtol=0.01,
           note="expansion error")
    ck.true("left: T_align < T_merger somewhere for alpha below the apex (text: 'for any alpha <~ 0.2')",
            apex < 0.2 + 0.005, kind="NUM ", note=f"apex at alpha = {apex:.4f}")
    g = np.logspace(1, 6, 4001)

    def min_ratio(x_):
        return float(np.min(ratio_strong(x_, g, X, "alpha", "printed", None)))
    tip = brentq(lambda x_: math.log10(min_ratio(x_)), 0.12, 0.29)
    a_sm = brentq(lambda x_: math.log10(float(am.ratio_strong_min(x_, X))), 0.12, 0.29)
    a_tip = float(g[np.argmin(ratio_strong(tip, g, X, "alpha", "printed", None))])
    ck.true("right: the tip of the ratio-one contour lies at the bottom edge (a/M ~ 1e2), where the published "
            "curve ends", 90 < a_tip < 125, kind="NUM ", note=f"tip at alpha = {tip:.4f}, a/M = {a_tip:.0f}")
    ck.num("right: ... vs eqn:ratio-strong-min = 1", a_sm, tip, rtol=0.03,
           note="eqn:ratio-strong-min drops (1+4alpha^2) and uses the constant C_3")
    r02_map = float(np.min(ratio_small(0.2, g, X, "printed", None)))
    r02_cross = float(am.ratio_crossover_merger(0.2, Q_LEFT, X))
    r02_right = min_ratio(0.2)
    ck.note("'T_align << T_merger at some point in the inspiral for any alpha <~ 0.2' (Sec. 6, q ~ 1; and for large "
            "backreaction)",
            f"in the published figure (X = 0.01) the ratio-one boundary is at alpha = {apex:.3f} (left, q = 1) and "
            f"{tip:.3f} (right); at alpha = 0.2 the smallest ratio is {r02_map:.2f} on the left "
            f"(eqn:ratio-crossover-merger as printed: {r02_cross:.2f}) and {r02_right:.2f} on the right: "
            f"'<<' holds only well below alpha = 0.2")
    # caption: the right panel is independent of q as long as S_c >> L_*, well below the dash-dotted
    # line of that q.  Compare the full T_align (eqn:T_align with Omega_z T_lt and B, gravatom.locked)
    # / T_merger with eqn:ratio-strong-merger one hundred times below / above each line (S_c/L_* = 10 / 0.1)
    dev_below, dev_above = [], []
    for q in Q_LINES:
        for al_ in (0.02, 0.03, 0.05, 0.08, 0.12, 0.16):
            for fac, store in ((1e-2, dev_below), (1e2, dev_above)):
                a_ = float(am.a_Sc_equals_L(al_, q, X)) * fac
                if not (N_CLOUD**2 / al_**2 < a_ < A_RANGE[1]):
                    continue
                full = float(am.ratio_strong_merger(al_, a_, X, q, "full"))
                store.append(abs(full / float(ratio_strong(al_, a_, X, "alpha", "printed", None)) - 1))
    ck.true("right: the published ratio agrees with the full T_align/T_merger (any q) where S_c/L_* = 10, "
            "and fails where S_c/L_* = 0.1 (caption: 'independent of q ... well below the dash-dotted line')",
            max(dev_below) < 0.1 < min(dev_above), kind="NUM ",
            note=f"max deviation {max(dev_below):.3f} at S_c/L_*=10 ({len(dev_below)} points), "
                 f"min {min(dev_above):.2f} at S_c/L_*=0.1 ({len(dev_above)} points)")
    # printed vs assembled: leading-order agreement, and contour shifts over the panels
    for nm, f in (("eqn:ratio-locked-merger", lambda m, Xs: am.ratio_locked_merger(0.01, 1e5, 1.0, Xs, m)),
                  ("eqn:ratio-unlocked-merger", lambda m, Xs: am.ratio_unlocked_merger(0.01, 1e5, 1.0, Xs, m)),
                  ("eqn:ratio-strong-merger", lambda m, Xs: am.ratio_strong_merger(0.01, 3e5, Xs, 1e-8, m))):
        ck.num(f"{nm}: printed / assembled from the definitions -> 1 at small alpha and X "
               f"(alpha = 0.01, X = 1e-4)", float(f("printed", 1e-4) / f("assembled", 1e-4)), 1.0, rtol=1e-3)
    for side in ("L", "R"):
        Lp, La = np.log10(maps[(side, "printed")]), np.log10(maps[(side, "assembled")])
        shifts = []
        for lv in (-2, -1, 0, 2):
            # vertical shift of the level set at fixed alpha, in decades of a (both branches)
            for j in range(0, n, max(1, n // 60)):
                cp, ca = Lp[:, j] - lv, La[:, j] - lv
                zp = np.where(np.sign(cp[:-1]) != np.sign(cp[1:]))[0]
                za = np.where(np.sign(ca[:-1]) != np.sign(ca[1:]))[0]
                if len(zp) and len(zp) == len(za):
                    yp = np.log10(aa[zp]) - cp[zp] * (np.log10(aa[zp + 1]) - np.log10(aa[zp])) / (cp[zp + 1] - cp[zp])
                    ya = np.log10(aa[za]) - ca[za] * (np.log10(aa[za + 1]) - np.log10(aa[za])) / (ca[za + 1] - ca[za])
                    shifts += list(np.abs(yp - ya))
        sh = max(shifts) if shifts else 0.0
        ck.note(f"{'left' if side == 'L' else 'right'} panel: printed -> assembled moves the contours 1e-2..1e2",
                f"by at most {sh:.4f} decades in a/M ({100 * (10**sh - 1):.1f}%, {sh * PX_DEC_A:.1f} px at 600 dpi)")
    print(f"[{NAME}] wrote {paths[0]}, {paths[1]}, {npz}  (figure {t_fig:.1f} s, total {time.time() - t0:.1f} s)")
    return ck.summary()


if __name__ == "__main__":
    raise SystemExit(main())
