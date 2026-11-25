#!/usr/bin/env python3
"""Fig. 2 (fig:final-state): final state of locked co-precession.

Final state of the gravatational atom in the locked co-precession regime
(Sec. 3.5) as a function of the initial cloud fraction ``X_0`` and obliquity
``cos(beta_0)``, for ``m_a = 1`` and the four panels of the paper

    (alpha_0, B_0) = (0.1, 0), (0.1, 5)      [top row]
                     (0.1, 1), (0.2, 1)      [bottom row]

with ``B_0 = (S_0 + S_c0)/L_*`` (eqn:backreaction-parameter).  Blue / green /
orange backgrounds: spin alignment / anti-alignment / cloud exhaustion; thick
black curves: eqn:spin-alignment and eqn:spin-anti-alignment; blue and green
contours: ``X_f`` (eqn:Xf-locked); orange contours: ``cos(beta_f)``
(eqn:betaf-locked).

Physics from :func:`gravatom.locked.locked_final_state_map` (conservation
laws; the BH starts on the threshold).  The threshold is eqn:threshold (the
analytic Detweiler threshold used throughout Sec. 3.5) by default; the figure
of the paper is reproduced with it to better than one pixel, while the Leaver
threshold moves the alpha_0 = 0.2 boundary by about two pixels (checked
below).  ``--spectrum leaver`` draws the figure with the Leaver threshold
instead; that is not the published figure, so the landmarks read off the
published figure are then compared with the analytic-threshold computation,
and the shifts of the drawn (Leaver) lines are recorded as a ``[NOTE]``.

Outputs (``--out``, default ``figures/output/``):
``fig2_final_state_locked.{pdf,png}`` and ``fig2_final_state_locked.npz``
(grids, outcome maps, ``X_f``, ``cos beta_f``, ``J - L_*``, ``S|_{X=0}``,
boundary curves; see the ``README`` entry of the file).

Gates (``checklib.verify.Checker``, exit code 0 iff all pass):
  * the outcome map equals the printed inequalities eqn:spin-alignment /
    eqn:spin-anti-alignment with eqn:critical-condition;
  * along the drawn black curves the printed closed forms give ``X_f = 0``
    (eqn:Xf-locked) and ``cos(beta_f) = +-1`` (eqn:betaf-locked);
  * the drawn ``X_f`` contours satisfy ``S_f + S_cf = |J - L_*|`` solved by
    bisection on the threshold (not the closed form), the ``cos(beta_f)``
    contours satisfy the printed eqn:betaf-locked;
  * the caption's ``X_0 <= 0.078 (alpha_0 = 0.1)`` and ``0.107 (0.2)`` follow
    from mass and angular-momentum conservation during growth from an extremal
    BH (and agree with eq:X_0_max);
  * qualitative statements of Sec. 3.5 about the panels;
  * 62 landmarks read off the published figure (600-dpi render) are
    reproduced within the read-off accuracy, and they discriminate the
    analytic from the Leaver threshold.

Run:  python figures/fig2_final_state_locked.py [--fast] [--out DIR] [--spectrum detweiler|leaver]
"""
from __future__ import annotations

import argparse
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

from checklib.verify import Checker  # noqa: E402
from gravatom.locked import (ALIGN, ANTI, EXHAUST, ThresholdCurve, Sigma_threshold,  # noqa: E402
                             J_minus_L, Xf_closed_form, Xf_root, alignment_bounds_printed,
                             cosbetaf_locked_printed, locked_final_state, locked_final_state_map,
                             S_exhausted_printed)
from gravatom.timescales import X0_max  # noqa: E402

NAME = "fig2_final_state_locked"
M_A = 1                                         # all panels: m_a = 1 (|211>)
#: numbers printed in the paper that are compared against below (caption of fig:final-state)
PRINTED = {"X0max alpha0=0.1": "0.078", "X0max alpha0=0.2": "0.107"}

# ---------------------------------------------------------------------------
# Panels: parameters from the insets of the published figure; contour levels
# and label texts/positions (data coordinates, read off the paper's figure)
# ---------------------------------------------------------------------------
XF_LEVELS = [0.02, 0.04, 0.06, 0.08]
CBF_LEVELS = [-0.8, -0.4, 0.0, 0.4, 0.8]


def _xf_fmt(long_levels):
    return {lv: (rf"$X_f\:=\:{lv:g}$" if lv in long_levels else rf"${lv:g}$") for lv in XF_LEVELS}


def _cbf_fmt(long_levels):
    return {lv: (rf"$\cos\beta_f\:=\:{{{lv:g}}}$" if lv in long_levels else rf"${{{lv:g}}}$") for lv in CBF_LEVELS}


PANELS = [
    dict(pos=(0, 0), alpha0=0.1, B0=0.0,
         align_fmt=_xf_fmt([0.02, 0.04]), anti_fmt=_xf_fmt([0.02, 0.04]), cbf_fmt=_cbf_fmt(CBF_LEVELS),
         align_lab=[(0.0473, 0.684), (0.064, 0.808), (0.0768, 0.90), (0.0935, 0.94)],
         anti_lab=[(0.0473, -0.680), (0.064, -0.803), (0.0768, -0.90), (0.0935, -0.94)],
         cbf_lab=[(0.0545, 0.392), (0.0545, 0.207), (0.0545, 0.0), (0.0545, -0.188), (0.0545, -0.354)]),
    dict(pos=(0, 1), alpha0=0.1, B0=5.0,
         align_fmt=_xf_fmt(XF_LEVELS), anti_fmt=_xf_fmt([]), cbf_fmt=_cbf_fmt([0.8, 0.4]),
         align_lab=[(0.0342, 0.069), (0.0537, 0.238), (0.0738, 0.42), (0.0899, 0.64)],
         anti_lab=[],
         cbf_lab=[(0.0158, -0.609), (0.0119, -0.716), (0.0080, -0.76), (0.0025, -0.79), (0.0008, -0.91)]),
    dict(pos=(1, 0), alpha0=0.1, B0=1.0,
         align_fmt=_xf_fmt([0.02, 0.04, 0.06]), anti_fmt=_xf_fmt([]), cbf_fmt=_cbf_fmt(CBF_LEVELS),
         align_lab=[(0.0478, 0.472), (0.0634, 0.656), (0.0801, 0.764), (0.0918, 0.848)],
         anti_lab=[(0.0907, -0.877)],
         cbf_lab=[(0.0545, -0.005), (0.0545, -0.205), (0.0545, -0.375), (0.0545, -0.575), (0.0545, -0.775)]),
    dict(pos=(1, 1), alpha0=0.2, B0=1.0,
         align_fmt=_xf_fmt([]), anti_fmt=_xf_fmt([]), cbf_fmt=_cbf_fmt(CBF_LEVELS),
         align_lab=[(0.0481, 0.841), (0.0637, 0.872), (0.0799, 0.897), (0.0921, 0.94)],
         anti_lab=[],
         cbf_lab=[(0.0548, 0.487), (0.0548, 0.179), (0.0548, -0.159), (0.0548, -0.498), (0.0548, -0.821)]),
]

# ---------------------------------------------------------------------------
# Landmarks read off the published figure (600-dpi render of the PDF; frame
# centres -> data coordinates).  Read-off accuracy: +-1.5 px, i.e.
# +-2.3e-3 in cos(beta_0) and +-8.4e-5 in X_0.
#   (kind, panel, along, at, level, value)
#   kind  : "bound+" / "bound-"  black curve of alignment / anti-alignment,
#           "Xf+" / "Xf-" X_f contour in the alignment / anti-alignment region,
#           "cbf" cos(beta_f) contour in the exhaustion region
#   along : "col" -> value is cos(beta_0) at X_0 = at;  "row" -> value is X_0 at cos(beta_0) = at
# ---------------------------------------------------------------------------
TOL_COS = 1.5 * 2.0 / 1299.0
TOL_X0 = 1.5 * 0.1 / 1795.5
LANDMARKS = [
    # top-left (alpha_0, B_0) = (0.1, 0)
    ("bound+", 0, "col", 0.04, None, 0.5497), ("bound-", 0, "col", 0.04, None, -0.5497),
    ("bound+", 0, "col", 0.06, None, 0.4634), ("bound-", 0, "col", 0.06, None, -0.4627),
    ("bound+", 0, "col", 0.08, None, 0.4065), ("bound-", 0, "col", 0.08, None, -0.4065),
    ("bound+", 0, "col", 0.099, None, 0.3687), ("bound-", 0, "col", 0.099, None, -0.3687),
    ("Xf+", 0, "col", 0.098, 0.02, 0.5073), ("Xf+", 0, "col", 0.098, 0.04, 0.6397),
    ("Xf+", 0, "col", 0.098, 0.06, 0.7683), ("Xf+", 0, "col", 0.098, 0.08, 0.8915),
    ("Xf-", 0, "col", 0.098, 0.02, -0.5073), ("Xf-", 0, "col", 0.098, 0.08, -0.8915),
    ("cbf", 0, "col", 0.098, 0.8, 0.2956), ("cbf", 0, "col", 0.098, 0.4, 0.1478),
    ("cbf", 0, "col", 0.098, -0.8, -0.2956),
    ("cbf", 0, "col", 0.0015, 0.8, 0.7737), ("cbf", 0, "col", 0.0015, 0.4, 0.3872),
    ("cbf", 0, "col", 0.0015, -0.4, -0.3865), ("cbf", 0, "col", 0.0015, -0.8, -0.7737),
    ("Xf+", 0, "row", 0.995, 0.02, 0.02033), ("Xf+", 0, "row", 0.995, 0.04, 0.04049),
    ("Xf+", 0, "row", 0.995, 0.06, 0.0606), ("Xf+", 0, "row", 0.995, 0.08, 0.08073),
    ("Xf-", 0, "row", -0.995, 0.02, 0.02038), ("Xf-", 0, "row", -0.995, 0.08, 0.08076),
    # top-right (0.1, 5)
    ("Xf+", 1, "col", 0.098, 0.04, -0.8368), ("Xf+", 1, "col", 0.098, 0.06, -0.2579),
    ("Xf+", 1, "col", 0.098, 0.08, 0.3811),
    ("Xf+", 1, "row", 0.995, 0.02, 0.02006), ("Xf+", 1, "row", 0.995, 0.04, 0.04008),
    ("Xf+", 1, "row", 0.995, 0.06, 0.06011), ("Xf+", 1, "row", 0.995, 0.08, 0.08011),
    ("cbf", 1, "row", -0.995, 0.8, 0.02738), ("cbf", 1, "row", -0.995, 0.4, 0.01972),
    ("cbf", 1, "row", -0.995, 0.0, 0.01304),
    ("bound+", 1, "col", 0.02, None, -0.5881),
    # bottom-left (0.1, 1)
    ("bound+", 2, "col", 0.02, None, 0.4396), ("bound+", 2, "col", 0.04, None, 0.2002),
    ("bound+", 2, "col", 0.06, None, 0.0708), ("bound+", 2, "col", 0.08, None, -0.0108),
    ("bound+", 2, "col", 0.099, None, -0.0631),
    ("bound-", 2, "col", 0.04, None, -0.8984), ("bound-", 2, "col", 0.06, None, -0.8560),
    ("bound-", 2, "col", 0.08, None, -0.8237), ("bound-", 2, "col", 0.099, None, -0.8006),
    ("Xf+", 2, "col", 0.098, 0.02, 0.1355), ("Xf+", 2, "col", 0.098, 0.08, 0.7898),
    ("Xf-", 2, "col", 0.098, 0.02, -0.8784), ("Xf-", 2, "col", 0.098, 0.04, -0.9346),
    ("cbf", 2, "col", 0.098, 0.8, -0.1355), ("cbf", 2, "col", 0.098, -0.8, -0.7275),
    # bottom-right (0.2, 1)
    ("bound+", 3, "col", 0.04, None, 0.7344), ("bound+", 3, "col", 0.06, None, 0.6497),
    ("bound+", 3, "col", 0.08, None, 0.5835), ("bound+", 3, "col", 0.099, None, 0.5335),
    ("bound-", 3, "col", 0.099, None, -0.9692),
    ("Xf+", 3, "col", 0.098, 0.02, 0.6297), ("Xf+", 3, "col", 0.098, 0.08, 0.9138),
    ("cbf", 3, "col", 0.098, 0.8, 0.3849), ("cbf", 3, "col", 0.098, -0.8, -0.8191),
]


# ---------------------------------------------------------------------------
# Computation
# ---------------------------------------------------------------------------
def make_spectrum(name):
    if name == "detweiler":
        return None                      # gravatom default: Detweiler(E_in_Gamma="mu") -> eqn:threshold
    from gravatom.leaver import LeaverTable
    return LeaverTable.load()


def compute_panel(p, X0, C0, spectrum):
    """Final-state map of one panel on ``meshgrid(X0, C0)`` (shape ``(len(C0), len(X0))``)."""
    res = locked_final_state_map(p["alpha0"], p["B0"], X0, C0, n=2, l=M_A, spectrum=spectrum)
    D, Z = res.J_minus_L, res.Z
    out = dict(outcome=res.outcome.astype(np.int8), X_f=res.X_f, cosbeta_f=res.cosbeta_f,
               J_minus_L=D, Z=Z, Sigma0=res.Sigma0,
               g_align=D - Z, g_anti=-D - Z)            # > 0: alignment / anti-alignment
    return out


def profile(p, along, at, spectrum, npts=20001):
    """Fields along a column (``X_0 = at``) or a row (``cos beta_0 = at``)."""
    t = np.linspace(-1.0, 1.0, npts) if along == "col" else np.linspace(1e-7, 0.1, npts)
    X0, C0 = (at + 0 * t, t) if along == "col" else (t, at + 0 * t)
    r = locked_final_state(p["alpha0"], X0, C0, B0=p["B0"], n=2, l=M_A, spectrum=spectrum)
    return t, r


def zeros(t, g):
    """Linear-interpolated sign changes of ``g`` on the grid ``t`` (NaN-safe)."""
    ok = np.isfinite(g[:-1]) & np.isfinite(g[1:]) & (np.sign(g[:-1]) != np.sign(g[1:]))
    i = np.where(ok)[0]
    return t[i] - g[i] * (t[i + 1] - t[i]) / (g[i + 1] - g[i])


def landmark_value(lm, spectrum):
    kind, ip, along, at, level, _ = lm
    p = PANELS[ip]
    t, r = profile(p, along, at, spectrum)
    if kind == "bound+":
        g = r.J_minus_L - r.Z
    elif kind == "bound-":
        g = -r.J_minus_L - r.Z
    elif kind == "Xf+":
        g = np.where(r.outcome == ALIGN, r.X_f, np.nan) - level
    elif kind == "Xf-":
        g = np.where(r.outcome == ANTI, r.X_f, np.nan) - level
    else:
        g = np.where(r.outcome == EXHAUST, r.cosbeta_f, np.nan) - level
    z = zeros(t, g)
    return z


def contour_vertices(cs):
    """All vertices of a ContourSet as a list of ``(level, (N, 2) array)``."""
    return style.contour_vertices(cs)


#: pixels per data unit in the published figure rendered at 600 dpi
PX_X0, PX_COS = 1795.5 / 0.1, 1299.0 / 2.0


def pixel_error(fun, verts, h=(2e-6, 2e-5)):
    """Largest distance (in pixels of the 600-dpi published figure) between the
    drawn contour vertices and the true level set ``fun(X_0, cos b_0) = level``
    (first order: ``|f - level| / |grad f|`` in pixel units)."""
    err, nv = 0.0, 0
    for lev, s in verts:
        x, c = s[:, 0], s[:, 1]
        keep = (x > 2 * h[0]) & (x < 0.1 - 2 * h[0]) & (np.abs(c) < 1 - 2 * h[1])
        x, c = x[keep], c[keep]
        if len(x) == 0:
            continue
        f = fun(x, c)
        fx = (fun(x + h[0], c) - fun(x - h[0], c)) / (2 * h[0]) / PX_X0
        fc = (fun(x, c + h[1]) - fun(x, c - h[1])) / (2 * h[1]) / PX_COS
        d = np.abs(f - lev) / np.hypot(fx, fc)
        err = max(err, float(np.nanmax(d)))
        nv += len(x)
    return err, nv


def cos_grid(n):
    """Rows: union of ``n`` points uniform in cos(beta_0) and ``n`` uniform in
    beta_0 (the latter resolve the thin slivers near cos(beta_0) = +-1);
    symmetric, without a node at cos(beta_0) = 0."""
    u = np.linspace(-1.0, 1.0, 2 * (n // 2))
    th = np.linspace(0.0, 0.5 * np.pi, n // 2, endpoint=False)
    c = np.cos(th)
    return np.unique(np.concatenate([u, c, -c]))


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
LW_BOUND = 1.2
LW_CONT = 0.85


def draw_panel(ax, p, X0, C0, F):
    big = 1e3
    ax.add_patch(plt.Rectangle((0, -1), 0.1, 2, facecolor=style.TINT["exhaust"], edgecolor="none", zorder=0))
    ax.contourf(X0, C0, F["g_align"], levels=[0, big], colors=[style.TINT["align"]], zorder=1)
    ax.contourf(X0, C0, F["g_anti"], levels=[0, big], colors=[style.TINT["anti"]], zorder=1)
    xa = np.ma.masked_where(F["outcome"] != ALIGN, F["X_f"])
    xn = np.ma.masked_where(F["outcome"] != ANTI, F["X_f"])
    cb = np.ma.masked_where(F["outcome"] != EXHAUST, F["cosbeta_f"])
    cs = {}
    kw = dict(linewidths=LW_CONT, linestyles="solid", zorder=3)
    cs["align"] = ax.contour(X0, C0, xa, levels=XF_LEVELS, colors=[style.BLUE], **kw)
    cs["anti"] = ax.contour(X0, C0, xn, levels=XF_LEVELS, colors=[style.GREEN], **kw)
    cs["cbf"] = ax.contour(X0, C0, cb, levels=CBF_LEVELS, colors=[style.ORANGE], **kw)
    cs["bound_align"] = ax.contour(X0, C0, F["g_align"], levels=[0.0], colors="k", linewidths=LW_BOUND, zorder=5)
    cs["bound_anti"] = ax.contour(X0, C0, F["g_anti"], levels=[0.0], colors="k", linewidths=LW_BOUND, zorder=5)
    cs["verts"] = {key: contour_vertices(cs[key]) for key in ("align", "anti", "cbf")}   # before label gaps
    style.label_contours(ax, cs["align"], p["align_lab"], fmt=p["align_fmt"])
    style.label_contours(ax, cs["anti"], p["anti_lab"], fmt=p["anti_fmt"])
    style.label_contours(ax, cs["cbf"], p["cbf_lab"], fmt=p["cbf_fmt"])
    style.inset_box(ax, rf"$\alpha_0\:=\:{p['alpha0']:g}$" + "\n" + rf"$\mathcal{{B}}_0\:=\:{p['B0']:g}$")
    return cs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=style.default_outdir(), help="output directory (default figures/output/)")
    ap.add_argument("--fast", action="store_true", help="coarse grid (smoke run)")
    ap.add_argument("--spectrum", choices=["detweiler", "leaver"], default="detweiler",
                    help="threshold used for the map (default: eqn:threshold, as in the paper)")
    ap.add_argument("--n", type=int, default=None, help="grid points per axis (default 600, --fast 120)")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args(argv)
    t0 = time.time()
    style.setup()
    spectrum = make_spectrum(args.spectrum)
    n = args.n or (120 if args.fast else 600)
    X0 = np.linspace(0.0, 0.1, n + 1)
    C0 = cos_grid(n)
    print(f"[{NAME}] spectrum = {args.spectrum}, grid {len(X0)} x {len(C0)}")

    fig, axes = style.final_state_figure()
    data, contours = {}, {}
    for k, p in enumerate(PANELS):
        F = compute_panel(p, X0, C0, spectrum)
        ax = axes[p["pos"][0]][p["pos"][1]]
        contours[k] = draw_panel(ax, p, X0, C0, F)
        data[k] = F
    paths = style.save(fig, args.out, NAME, dpi=args.dpi)
    t_fig = time.time() - t0

    # ------------------------------------------------------------------ data
    # maps on a uniform 201 x 201 grid (the plotting grid is finer and non-uniform in cos beta_0)
    Xd, Cd = np.linspace(0.0, 0.1, 201), np.linspace(-1.0, 1.0, 201)
    arrays, doc = {}, {}
    arrays["X0"] = Xd
    doc["X0"] = "uniform grid of X_0 = M_c0/M_0 (columns of the maps)"
    arrays["cosbeta0"] = Cd
    doc["cosbeta0"] = "uniform grid of cos(beta_0) (rows of the maps)"
    arrays["alpha0"] = np.array([p["alpha0"] for p in PANELS])
    doc["alpha0"] = "alpha_0 of panels 0..3 (top-left, top-right, bottom-left, bottom-right)"
    arrays["B0"] = np.array([p["B0"] for p in PANELS])
    doc["B0"] = "B_0 = (S_0+S_c0)/L_* of panels 0..3 (eqn:backreaction-parameter)"
    for k in range(4):
        F = compute_panel(PANELS[k], Xd, Cd, spectrum)
        arrays[f"outcome_{k}"] = F["outcome"]
        doc[f"outcome_{k}"] = f"panel {k}: outcome code, 0 = alignment, 1 = anti-alignment, 2 = exhaustion"
        arrays[f"X_f_{k}"] = F["X_f"]
        doc[f"X_f_{k}"] = f"panel {k}: final cloud fraction X_f (eqn:Xf-locked; 0 for exhaustion)"
        arrays[f"cosbeta_f_{k}"] = F["cosbeta_f"]
        doc[f"cosbeta_f_{k}"] = f"panel {k}: final cos(beta_f) (eqn:betaf-locked; +-1 for (anti-)alignment)"
        arrays[f"J_minus_L_{k}"] = F["J_minus_L"]
        doc[f"J_minus_L_{k}"] = f"panel {k}: J - L_* (eqn:J-locked-initial), units M_0^2"
        arrays[f"S_X0_{k}"] = F["Z"]
        doc[f"S_X0_{k}"] = f"panel {k}: S|_(X=0) (eqn:critical-condition), units M_0^2"
        for key, name in (("bound_align", "boundary_align"), ("bound_anti", "boundary_anti")):
            v = contour_vertices(contours[k][key])
            arr = np.concatenate([s for _, s in v]) if v else np.zeros((0, 2))
            arrays[f"{name}_{k}"] = arr
            doc[f"{name}_{k}"] = (f"panel {k}: vertices (X_0, cos beta_0) of the black curve "
                                  f"{'eqn:spin-alignment' if key == 'bound_align' else 'eqn:spin-anti-alignment'}")
    npz = style.save_npz(args.out, NAME, doc, **arrays)

    # ------------------------------------------------------------------ gates
    ck = Checker("Fig. 2 (fig:final-state) -- locked final state")
    # tolerance for drawn-vs-true line positions: 0.25 px of the published figure at 600 dpi,
    # or 1/20 of a grid cell on coarse grids (--fast)
    tol_px = max(0.25, 0.05 * max(PX_X0 * (X0[1] - X0[0]), PX_COS * np.max(np.diff(C0))))
    for k, p in enumerate(PANELS):
        tag = f"panel ({p['alpha0']:g}, B0={p['B0']:g})"
        Xg, Cg = np.meshgrid(X0, C0)
        F = data[k]
        # (1) outcome map vs printed inequalities with the printed S|_{X=0}
        Sig0 = F["Sigma0"]
        Zp = S_exhausted_printed(p["alpha0"], Xg, M_A)
        invL = p["B0"] / Sig0
        c_al, c_an = alignment_bounds_printed(Sig0, Zp, invL)          # eqn:spin-(anti-)alignment
        printed = np.where(Cg > c_al, ALIGN, np.where(Cg < c_an, ANTI, EXHAUST))
        margin = np.minimum(np.abs(Cg - c_al), np.abs(Cg - c_an)) > 1e-9
        if args.spectrum == "detweiler":
            nbad = int(np.sum((printed != F["outcome"]) & margin))
            ck.true(f"{tag}: outcome map = eqn:spin-alignment / eqn:spin-anti-alignment (printed) at all "
                    f"{Xg.size} grid points", nbad == 0, kind="NUM ", note=f"{nbad} mismatches")
        # (2) black curves = zero sets of X_f (eqn:Xf-locked) and of cos(beta_f) -+ 1
        #     (eqn:betaf-locked), both as printed (they assume eqn:threshold: Detweiler only);
        #     offsets in pixels of the published figure (600 dpi)
        if args.spectrum == "detweiler":
            def xf_printed(xs, cs_, p=p):
                Sig = Sigma_threshold(xs, p["alpha0"], xs, M_A)
                Lam = np.abs(J_minus_L(Sig, np.clip(cs_, -1, 1), p["B0"] / Sig)[0])
                return Xf_closed_form(Lam, p["alpha0"], xs, M_A)          # eqn:Xf-locked as printed

            def cbf_pr(xs, cs_, p=p):
                Sig = Sigma_threshold(xs, p["alpha0"], xs, M_A)
                L = Sig / p["B0"] if p["B0"] > 0 else np.inf
                return cosbetaf_locked_printed(p["alpha0"], xs, cs_, L, M_A)  # eqn:betaf-locked as printed

            for key, sgn in (("bound_align", +1), ("bound_anti", -1)):
                v = [(0.0, s_[s_[:, 0] > 1e-3]) for _, s_ in contour_vertices(contours[k][key])]
                v = [(lv, s_) for lv, s_ in v if len(s_)]
                if not v:
                    continue
                e1, nv = pixel_error(xf_printed, v)
                e2, _ = pixel_error(cbf_pr, [(float(sgn), s_) for _, s_ in v])
                side = "alignment" if sgn > 0 else "anti-alignment"
                ck.num(f"{tag}: black curve ({side}) = zero set of X_f (eqn:Xf-locked, printed); max offset "
                       f"over {nv} vertices [px]", e1, 0.0, atol=tol_px)
                ck.num(f"{tag}: same curve = cos(beta_f) {sgn:+d} of eqn:betaf-locked (printed) [px]",
                       e2, 0.0, atol=tol_px)
        # (3) contour consistency, as a position error in pixels of the published
        #     figure (600 dpi): X_f by bisection on the threshold (not the closed
        #     form), cos(beta_f) from eqn:betaf-locked as printed
        thr = None if spectrum is None else ThresholdCurve(spectrum, 2, 1, 1, alpha_range=(0.098, 0.25))

        def xf_bisect(xs, cs_, p=p, thr=thr):
            Sig = Sigma_threshold(xs, p["alpha0"], xs, M_A, thr)
            Lam = np.abs(J_minus_L(Sig, np.clip(cs_, -1, 1), p["B0"] / Sig)[0])
            return Xf_root(Lam, p["alpha0"], xs, M_A, thr)

        def cbf_printed(xs, cs_, p=p):
            Sig = Sigma_threshold(xs, p["alpha0"], xs, M_A)
            L = Sig / p["B0"] if p["B0"] > 0 else np.inf
            return cosbetaf_locked_printed(p["alpha0"], xs, cs_, L, M_A)

        for key, fun in (("align", xf_bisect), ("anti", xf_bisect), ("cbf", cbf_printed)):
            if key == "cbf" and args.spectrum != "detweiler":
                continue
            v = contours[k]["verts"][key]
            if not v:
                continue
            err, nv = pixel_error(fun, v)
            what = "X_f contours: S_f+S_cf=|J-L_*| by bisection" if key != "cbf" else \
                "cos(beta_f) contours: eqn:betaf-locked (printed)"
            ck.num(f"{tag}: {key} {what}; max offset over {nv} vertices [px at 600 dpi]", err, 0.0, atol=tol_px)

    # (4) caption: maximal X_0 from growth around an isolated, initially extremal BH.
    # Conservation of mass and spin during growth (BH ends on eqn:threshold):
    #   M_i = M_0 (1+X_0),  M_i^2 = atilde_thr M_0^2 + m X_0 M_0^2/alpha_0
    #   => X_0^2 + (2 - m/alpha_0) X_0 + 1 - atilde_thr = 0   (smaller root)
    for a0, quoted in ((0.1, PRINTED["X0max alpha0=0.1"]), (0.2, PRINTED["X0max alpha0=0.2"])):
        at = 4 * M_A * a0 / (M_A**2 + 4 * a0**2)
        bq = 2 - M_A / a0
        Xg = 0.5 * (-bq - np.sqrt(bq * bq - 4 * (1 - at)))
        ck.val(f"caption: max X_0 at alpha_0 = {a0:g} (mass + spin conservation from an extremal BH)", Xg, quoted)
        ck.num(f"eq:X_0_max (printed) = conservation-law root at alpha_0 = {a0:g}", X0_max(a0, M_A), Xg, rtol=1e-12)

    # (5) statements of Sec. 3.5 about the panels (fractions of the panel area,
    #     i.e. uniform in X_0 and cos(beta_0))
    Xs = np.linspace(1e-4, 0.1, 400)[None, :]
    Cs = np.linspace(-1, 1, 2000)[:, None]                     # symmetric, no node at 0
    fr = {}
    for B0 in (0.0, 1.0, 5.0, 1e3):
        o = locked_final_state(0.1, Xs, Cs, B0=B0).outcome
        fr[B0] = {kk: float(np.mean(o == kk)) for kk in (ALIGN, ANTI, EXHAUST)}
        if B0 == 0.0:
            sym = np.array_equal(o, np.where(o == EXHAUST, EXHAUST, 1 - o)[::-1])
    ck.true("B_0 = 0: outcomes symmetric under cos(beta_0) -> -cos(beta_0)", sym, kind="NUM ")
    ck.true("alpha_0 = 0.1: increasing B_0 (0 -> 1 -> 5) enlarges the alignment region",
            fr[0.0][ALIGN] < fr[1.0][ALIGN] < fr[5.0][ALIGN], kind="NUM ",
            note="area fractions %.3f, %.3f, %.3f" % (fr[0.0][ALIGN], fr[1.0][ALIGN], fr[5.0][ALIGN]))
    ck.true("alpha_0 = 0.1: ... and reduces anti-alignment and exhaustion together",
            fr[0.0][ANTI] > fr[1.0][ANTI] > fr[5.0][ANTI] and
            fr[0.0][ANTI] + fr[0.0][EXHAUST] > fr[1.0][ANTI] + fr[1.0][EXHAUST] > fr[5.0][ANTI] + fr[5.0][EXHAUST],
            kind="NUM ", note="anti-alignment %.3f, %.3f, %.3f" % (fr[0.0][ANTI], fr[1.0][ANTI], fr[5.0][ANTI]))
    # Exhaustion alone: at fixed X_0 the exhaustion interval of cos(beta_0) is
    # [c_anti, c_align] of eqn:spin-(anti-)alignment, of width 2 S|_{X=0}/(S_0+S_c0)
    # independent of B_0 as long as c_anti > -1, i.e. B_0 < 2 Sigma_0/(Sigma_0 + S|_{X=0}).
    Sg = Sigma_threshold(Xs, 0.1, Xs, M_A)
    Zs = Sigma_threshold(0 * Xs, 0.1, Xs, M_A)
    Bcrit = 2 * Sg / (Sg + Zs)
    ck.note("Sec. 3.5: 'increasing B_0 ... reducing the portions ... corresponding to spin anti-alignment "
            "and cloud exhaustion' (alpha_0 = 0.1)",
            "the exhaustion region alone does not shrink until anti-alignment disappears: area fraction %.4f (B_0=0) "
            "= %.4f (B_0=1) > %.4f (B_0=5); its cos(beta_0)-width 2 S|_(X=0)/(S_0+S_c0) is independent of B_0 for "
            "B_0 < 2(S_0+S_c0)/(S_0+S_c0+S|_(X=0)) = %.2f..%.2f (and it grows in beta_0)"
            % (fr[0.0][EXHAUST], fr[1.0][EXHAUST], fr[5.0][EXHAUST], Bcrit.min(), Bcrit.max()))
    ck.true("large B_0 (= 1e3, alpha_0 = 0.1): spin alignment is the only final state (X_0 >= 1e-4)",
            fr[1e3][ALIGN] == 1.0, kind="NUM ")
    frac = {k: {o: float(np.mean(data[k]["outcome"] == o)) for o in (ALIGN, ANTI, EXHAUST)} for k in range(4)}
    ck.true("B_0 = 1: smaller alpha_0 gives a larger (anti-)alignment region (bottom panels)",
            frac[2][ALIGN] + frac[2][ANTI] > frac[3][ALIGN] + frac[3][ANTI], kind="NUM ",
            note="%.3f (alpha_0=0.1) vs %.3f (0.2)" % (frac[2][ALIGN] + frac[2][ANTI], frac[3][ALIGN] + frac[3][ANTI]))

    # (6) landmarks read off the published figure (compared with eqn:threshold, which the published
    #     figure uses; with --spectrum leaver the offsets of the drawn lines are recorded as a note)
    worst = {}
    for lm in LANDMARKS:
        kind, ip, along, at, level, val = lm
        z = landmark_value(lm, None)
        tol = TOL_COS if along == "col" else TOL_X0
        lab = (f"landmark {['TL', 'TR', 'BL', 'BR'][ip]} {kind}{'' if level is None else '=%g' % level} "
               f"{'X0' if along == 'col' else 'cosb0'}={at:g}")
        if len(z) == 0:
            ck.fail(lab, f"no crossing found (paper: {val})")
            continue
        zz = z[np.argmin(np.abs(z - val))]
        ck.num(lab, zz, val, atol=tol, rtol=0.0)
    if spectrum is not None:
        for lm in LANDMARKS:
            z = landmark_value(lm, spectrum)
            tol = TOL_COS if lm[2] == "col" else TOL_X0
            worst[lm[1]] = max(worst.get(lm[1], 0.0), np.min(np.abs(z - lm[5])) / tol if len(z) else np.inf)
        ck.note(f"the drawn figure (spectrum = {args.spectrum}) is not the published one",
                "largest landmark offset / read-off accuracy per panel: "
                + ", ".join(f"{['TL', 'TR', 'BL', 'BR'][k]} {v:.1f}" for k, v in sorted(worst.items()))
                + " (the published figure uses eqn:threshold)")
    # which threshold does the published figure use?  (bottom-right panel, alpha_0 = 0.2)
    try:
        from gravatom.leaver import LeaverTable
        lv = LeaverTable.load()
        res = {}
        for nm, sp in (("eqn:threshold", None), ("Leaver", lv)):
            r = []
            for lm in LANDMARKS:
                if lm[1] == 3 and lm[0].startswith("bound+"):
                    z = landmark_value(lm, sp)
                    r.append(abs(z[np.argmin(np.abs(z - lm[5]))] - lm[5]) if len(z) else np.inf)
            res[nm] = max(r)
        ck.true("published Fig. 2 (alpha_0 = 0.2 boundary) uses eqn:threshold, not the Leaver threshold",
                res["eqn:threshold"] < TOL_COS < res["Leaver"], kind="NUM ",
                note="max residual %.1e (eqn:threshold) vs %.1e (Leaver); read-off accuracy %.1e"
                     % (res["eqn:threshold"], res["Leaver"], TOL_COS))
    except Exception as exc:  # pragma: no cover
        ck.note("threshold discrimination skipped", f"Leaver table unavailable: {exc}")

    print(f"[{NAME}] wrote {paths[0]}, {paths[1]}, {npz}  (figure {t_fig:.1f} s, total {time.time() - t0:.1f} s)")
    return ck.summary()


if __name__ == "__main__":
    raise SystemExit(main())
