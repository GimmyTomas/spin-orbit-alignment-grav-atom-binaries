#!/usr/bin/env python3
"""Fig. 3 (fig:final-state-unlocked): final state of unlocked alignment.

Same axes as Fig. 2, for the unlocked regime (Sec. 4.3): the cloud starts in
the orbit-aligned state ``|21m'>`` with ``m' = +1`` for ``cos(beta_0) > 0`` and
``m' = -1`` for ``cos(beta_0) < 0``, the BH on the threshold
``atilde_0 = 4 alpha_0/(1 + 4 alpha_0^2)``; panels (from the insets)

    (alpha_0, S_0/L_*) = (0.1, 0),  (0.1, 0.5)     [top row]
                         (0.1, 2),  (0.2, 2)       [bottom row]

Orange: both the alignment (``J - L_*``) and anti-alignment (``L_* - J``)
branches of eqn:branches give ``X_f <= 0`` (thick black curves: ``X_f = 0``);
blue/green: exhaustion excluded because every admissible exhausted endpoint
(``|cos beta_f| <= 1`` in eqn:unlocked-exhausted-endpoint, area theorem) has an
orbit-aligned state with ``Gamma' > 0`` (eqn:unlocked-widths); gray: neither
argument applies (thin dashed boundaries; the horizontal dashed line is the
switch of ``m'_0`` at ``cos(beta_0) = 0``).  Contours: ``X_f`` of the branch
with ``X_f > 0`` (eqn:Xf-locked with ``m_a -> |m'|``, eqn:J-unlocked).

Physics from :func:`gravatom.unlocked.unlocked_final_state` (evaluated on the
two half planes with ``m'_0 = +1`` and ``-1`` separately so that every
boundary is the zero set of a continuous function).

Colouring of the excluded-exhaustion regions (``--color-by``):
  ``branch`` (default) by the branch of eqn:branches that has ``X_f > 0``:
             blue for ``J - L_*`` (spin alignment), green for ``L_* - J``
             (anti-alignment), as stated by eqn:branches and the caption;
  ``mprime0`` by the sign of ``cos(beta_0)``, i.e. of ``m'_0``.
The two differ only in the lower-right corner of the bottom-left panel
(``X_0 >~ 0.084``, ``cos(beta_0) <~ -0.645``): there the only branch with
``X_f > 0`` is ``J - L_*`` (alignment after an orbit flip) and the labelled
``X_f = 0.04`` contour is that of the alignment branch.  The published figure
colours this corner green, i.e. as ``mprime0`` does; with the default
colouring it is blue, and everything else is as in the published figure.  The
script records the difference as a ``[NOTE]``.

Spectrum (``--spectrum``): ``detweiler`` (default: eqn:threshold and
eqn:Gamma_nlm; it reproduces every line of the published figure to about one
pixel) or ``leaver`` (``gravatom.leaver.LeaverTable``).  ``--growing initial``
requires the initial state ``m'_0`` itself to grow (instead of any ``m'``).
Non-default ``--spectrum``/``--growing`` draw a figure that is not the
published one: the comparisons with the published figure are then made with
the published choices, and the shifts of the drawn lines are recorded as
``[NOTE]``s.

Outputs (``--out``, default ``figures/output/``):
``fig3_final_state_unlocked.{pdf,png}`` and ``fig3_final_state_unlocked.npz``.

Gates (``checklib.verify.Checker``, exit code 0 iff all pass):
  * the black curves are ``X_f = 0`` of eqn:Xf-locked (printed, ``m_a -> 1``)
    with ``J`` transcribed from eqn:J-unlocked;
  * the drawn ``X_f`` contours solve ``S_f + S_cf = |J - L_*|`` by bisection;
  * the dashed curves separate points where an independent transcription of
    the exclusion argument (explicit (2,1) widths below eqn:unlocked-widths,
    eqn:unlocked-exhausted-endpoint, area theorem, dense scan in ``S_f``)
    gives opposite answers, one pixel on either side;
  * landmarks read off the published figure (600-dpi render) within the
    read-off accuracy, and the colours at a few probe points (published
    colours, except the alignment colour in the corner discussed above when
    colouring by branch).

Run:  python figures/fig3_final_state_unlocked.py [--fast] [--out DIR] [--color-by branch|mprime0]
                                                  [--spectrum detweiler|leaver] [--growing any|initial]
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
from gravatom.spectrum import Detweiler  # noqa: E402
from gravatom.locked import Sigma_threshold, Xf_closed_form, Xf_root  # noqa: E402
from gravatom.unlocked import ALIGN, ANTI, EXHAUST, UNDETERMINED, unlocked_final_state  # noqa: E402

NAME = "fig3_final_state_unlocked"
N_, L_ = 2, 1                                     # (n, l) = (2, 1), |m'| = 1


def _xf_fmt(levels, long_levels):
    return {lv: (rf"$X_f\:=\:{lv:g}$" if lv in long_levels else rf"${lv:g}$") for lv in levels}


XF = [0.02, 0.04, 0.06, 0.08]
PANELS = [
    dict(pos=(0, 0), alpha0=0.1, SoL=0.0, up_levels=XF, dn_levels=XF,
         up_fmt=_xf_fmt(XF, [0.02]), dn_fmt=_xf_fmt(XF, [0.02]),
         up_lab=[(0.0417, 0.515), (0.0623, 0.53), (0.0796, 0.638), (0.0896, 0.854)],
         dn_lab=[(0.0417, -0.486), (0.0623, -0.533), (0.0796, -0.64), (0.088, -0.83)],
         text=(0.0200, -0.162)),
    dict(pos=(0, 1), alpha0=0.1, SoL=0.5, up_levels=XF, dn_levels=[0.01, 0.02],
         up_fmt=_xf_fmt(XF, [0.02]), dn_fmt=_xf_fmt([0.01, 0.02], [0.01]),
         up_lab=[(0.0387, 0.50), (0.0593, 0.47), (0.0793, 0.546), (0.0899, 0.762)],
         dn_lab=[(0.0359, -0.778), (0.0364, -0.917)],
         text=(0.0450, -0.301)),
    dict(pos=(1, 0), alpha0=0.1, SoL=2.0, up_levels=XF, dn_levels=XF,
         up_fmt=_xf_fmt(XF, [0.04]), dn_fmt=_xf_fmt(XF, []),
         up_lab=[(0.032, 0.595), (0.0567, 0.472), (0.0784, 0.472), (0.0889, 0.734)],
         dn_lab=[(0.0893, -0.96)],
         text=(0.0250, -0.461)),
    dict(pos=(1, 1), alpha0=0.2, SoL=2.0, up_levels=XF, dn_levels=XF,
         up_fmt=_xf_fmt(XF, [0.04]), dn_fmt=_xf_fmt(XF, []),
         up_lab=[(0.0526, 0.909), (0.0799, 0.857), (0.0916, 0.928)],
         dn_lab=[],
         text=(0.0500, -0.461)),
]

# ---------------------------------------------------------------------------
# Landmarks read off the published figure (600-dpi render of the PDF, frame
# centres -> data).  Read-off accuracy +-1.5 px: +-2.3e-3 in cos(beta_0),
# +-8.4e-5 in X_0.  (kind, panel, along, at, level, value):
#   "black"  : X_f = 0 boundary (|J - L_*| = S|_{X=0});  "dashed": gray/colour boundary;
#   "Xf"     : X_f contour of the branch with X_f > 0.
# ---------------------------------------------------------------------------
TOL_COS = 1.5 * 2.0 / 1299.0
TOL_X0 = 1.5 * 0.1 / 1795.5
LANDMARKS = [
    ("black", 0, "col", 0.03, None, 0.3102), ("black", 0, "col", 0.03, None, -0.3102),
    ("dashed", 0, "col", 0.03, None, 0.3557),
    ("black", 0, "row", 0.25, None, 0.03264), ("dashed", 0, "row", 0.25, None, 0.03492),
    ("black", 0, "row", -0.75, None, 0.01086), ("dashed", 0, "row", -0.75, None, 0.01167),
    ("Xf", 0, "col", 0.03, 0.02, 0.7744), ("Xf", 0, "col", 0.03, 0.02, -0.7744),
    ("Xf", 0, "col", 0.098, 0.06, 0.1755), ("Xf", 0, "col", 0.098, 0.08, 0.6159),
    ("Xf", 0, "row", 0.995, 0.04, 0.04024), ("Xf", 0, "row", -0.995, 0.08, 0.08031),
    ("black", 1, "col", 0.03, None, 0.1486), ("black", 1, "row", 0.25, None, 0.02579),
    ("dashed", 1, "row", 0.25, None, 0.0407), ("dashed", 1, "row", 0.01, None, 0.05557),
    ("black", 1, "row", -0.75, None, 0.02279), ("black", 1, "row", -0.75, None, 0.06524),
    ("black", 1, "col", 0.05, None, -0.552),
    ("Xf", 1, "row", -0.995, 0.01, 0.01047), ("Xf", 1, "row", -0.995, 0.02, 0.0207),
    ("Xf", 1, "row", -0.995, 0.02, 0.05228), ("Xf", 1, "row", -0.995, 0.01, 0.06042),
    ("Xf", 1, "col", 0.098, 0.06, 0.0708), ("Xf", 1, "col", 0.098, 0.08, 0.5481),
    ("black", 2, "col", 0.05, None, -0.6828), ("black", 2, "col", 0.07, None, -0.0793),
    ("dashed", 2, "col", 0.05, None, 0.2487), ("dashed", 2, "col", 0.098, None, -0.6836),
    ("black", 2, "row", 0.25, None, 0.01788), ("dashed", 2, "row", 0.25, None, 0.0499),
    ("dashed", 2, "row", 0.01, None, 0.06814), ("black", 2, "row", -0.995, None, 0.04366),
    ("dashed", 2, "row", -0.85, None, 0.08995), ("dashed", 2, "row", -0.8, None, 0.09234),
    ("Xf", 2, "row", -0.995, 0.04, 0.08546),
    ("Xf", 2, "col", 0.098, 0.06, 0.0169), ("Xf", 2, "col", 0.098, 0.08, 0.5142),
    ("black", 3, "col", 0.05, None, 0.5512), ("black", 3, "col", 0.098, None, 0.3018),
    ("dashed", 3, "col", 0.07, None, 0.7721), ("dashed", 3, "col", 0.098, None, 0.6798),
    ("Xf", 3, "col", 0.098, 0.06, 0.7198), ("Xf", 3, "col", 0.098, 0.08, 0.8661),
]
#: colours at probe points (panel, X_0, cos b_0, outcome): those of the published
#: figure, except in the corner of the bottom-left panel (X_0 >~ 0.084,
#: cos b_0 <~ -0.645), where the J - L_* (alignment) branch is realised and the
#: colouring by branch is blue; the published figure is green there
#: (PUBLISHED_CORNER, reproduced by --color-by mprime0).
PROBES = [
    (0, 0.07, 0.5, ALIGN), (0, 0.07, -0.5, ANTI), (0, 0.01, 0.0 + 0.1, EXHAUST), (0, 0.0445, 0.01, UNDETERMINED),
    (1, 0.03, 0.2, UNDETERMINED), (1, 0.04, -0.9, ANTI), (1, 0.08, -0.5, EXHAUST),
    (2, 0.035, 0.3, UNDETERMINED), (2, 0.08, -0.4, UNDETERMINED), (2, 0.096, -0.95, ALIGN), (2, 0.09, 0.4, ALIGN),
    (3, 0.08, 0.6, UNDETERMINED), (3, 0.09, 0.9, ALIGN), (3, 0.05, -0.5, EXHAUST),
]
#: what the published figure shows at the corner probe(s) (green: anti-alignment)
PUBLISHED_CORNER = {(2, 0.096, -0.95): ANTI}


def make_spectrum(name):
    if name == "detweiler":
        return None                       # gravatom default: Detweiler(E_in_Gamma="mu"), eqn:threshold
    from gravatom.leaver import LeaverTable
    return LeaverTable.load()


# ---------------------------------------------------------------------------
# Computation (gravatom)
# ---------------------------------------------------------------------------
def half(p, X0, C, sgn, spectrum, color_by, growing):
    """unlocked_final_state on meshgrid(X0, C) with m'_0 = sgn (one half plane)."""
    Xg, Cg = np.meshgrid(X0, C)
    r = unlocked_final_state(p["alpha0"], Xg, Cg, S0_over_L=p["SoL"], n=N_, l=L_, spectrum=spectrum,
                             mprime0=sgn, color_by=color_by, growing=growing)
    D, Z = r.J_minus_L, r.Z
    g = np.asarray(r.min_growth, float)
    fin = np.isfinite(g)
    scale = np.max(np.abs(g[fin])) if np.any(fin) else 1.0
    gm = np.where(fin, g / scale, 1.0)                          # empty S_f range: excluded
    out = dict(res=r, X0=Xg, C=Cg, g_exh=np.abs(D) - Z, gm=gm,
               g_align=D - Z, g_anti=-D - Z)
    return out


def compute_panel(p, X0, n_half, spectrum, color_by, growing):
    up = np.linspace(0.0, 1.0, n_half)
    dn = np.linspace(-1.0, 0.0, n_half)
    return {+1: half(p, X0, up, +1, spectrum, color_by, growing),
            -1: half(p, X0, dn, -1, spectrum, color_by, growing)}


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
LW_BOUND = 1.2
LW_CONT = 0.85
LW_DASH = 0.55
DASHES = (0, (6.2, 3.3))                   # ~3.4 pt dash, 1.8 pt gap (as published)


def draw_panel(ax, p, X0, H, color_by):
    big = 1e9
    ax.add_patch(plt.Rectangle((0, -1), 0.1, 2, facecolor=style.TINT["exhaust"], edgecolor="none", zorder=0))
    cs = {"black": [], "dashed": [], "Xf": [], "Xf_verts": []}
    for sgn, h in H.items():
        x, c = X0, h["C"][:, 0]
        ax.contourf(x, c, h["g_exh"], levels=[0, big], colors=[style.TINT["undetermined"]], zorder=1)
        if color_by == "mprime0":
            fills = [(np.minimum(h["gm"], h["g_exh"]), "align" if sgn > 0 else "anti")]
        else:
            fills = [(np.minimum(h["gm"], h["g_align"]), "align"), (np.minimum(h["gm"], h["g_anti"]), "anti")]
        for f, key in fills:
            ax.contourf(x, c, f, levels=[0, big], colors=[style.TINT[key]], zorder=2)
        r = h["res"]
        ok = (r.outcome == ALIGN) | (r.outcome == ANTI)
        # contour levels, label positions and label texts are those of this half of the published panel;
        # only the colour of the lines depends on the colouring
        levels = p["up_levels"] if sgn > 0 else p["dn_levels"]
        labels = p["up_lab"] if sgn > 0 else p["dn_lab"]
        fmt = p["up_fmt"] if sgn > 0 else p["dn_fmt"]
        if color_by == "mprime0":
            masks = [(ok, style.BLUE if sgn > 0 else style.GREEN)]
        else:
            masks = [(ok & (r.outcome == ALIGN), style.BLUE), (ok & (r.outcome == ANTI), style.GREEN)]
        sets = []
        for m, col in masks:
            if not np.any(m):
                continue
            c1 = ax.contour(x, c, np.ma.masked_where(~m, r.X_f), levels=levels, colors=[col],
                            linewidths=LW_CONT, linestyles="solid", zorder=3)
            sets.append((c1, style.contour_vertices(c1)))     # vertices before the label gaps are cut
        # each label goes to the set with the closest line (in pixels of the published figure)
        lab_of = {k: [] for k in range(len(sets))}
        for pos in labels:
            dist = [min((np.min(np.hypot((v[:, 0] - pos[0]) * PX_X0, (v[:, 1] - pos[1]) * PX_COS)) for _, v in vs),
                        default=np.inf) for _, vs in sets]
            if dist and np.isfinite(min(dist)):
                lab_of[int(np.argmin(dist))].append(pos)
        for k, (c1, vs) in enumerate(sets):
            cs["Xf"].append(c1)
            cs["Xf_verts"] += vs
            if len(vs):
                style.label_contours(ax, c1, lab_of[k], fmt=fmt)
        cs["black"].append(ax.contour(x, c, h["g_exh"], levels=[0.0], colors="k", linewidths=LW_BOUND, zorder=5))
        gmask = np.ma.masked_where(h["g_exh"] <= 0, h["gm"])
        cs["dashed"].append(ax.contour(x, c, gmask, levels=[0.0], colors=[style.GRAY_DASHED],
                                       linewidths=LW_DASH, linestyles=[DASHES], zorder=4))
    ax.axhline(0.0, color=style.GRAY_DASHED, lw=LW_DASH, ls=DASHES, zorder=4)
    ax.text(*p["text"], "cloud\nexhaustion", color=style.ORANGE, ha="center", va="center",
            fontsize=9.2, linespacing=1.38, zorder=6)
    style.inset_box(ax, rf"$\alpha_0\:=\:{p['alpha0']:g}$" + "\n" + rf"$S_0/L_*\:=\:{p['SoL']:g}$")
    return cs


# ---------------------------------------------------------------------------
# Independent transcriptions used by the gates
# ---------------------------------------------------------------------------
DET = Detweiler(E_in_Gamma="mu")


def S0_thr(alpha0):
    """eqn:threshold (m = 1), M_0 = 1."""
    return 4 * alpha0 / (1 + 4 * alpha0**2)


def D_and_invL(alpha0, SoL, X0, cb0):
    """``J - L_*`` with J from eqn:J-unlocked (sgn(m') = sgn(cos b_0), +1 at 0) in a
    form regular for 1/L_* -> 0:  (J^2 - L^2)/L = P,  J - L = P / (1 + J/L)."""
    S0 = S0_thr(alpha0)
    Sc0 = X0 / alpha0                         # |m'| X_0 M_0^2 / alpha_0
    s = np.where(cb0 >= 0, 1.0, -1.0) * Sc0
    invL = SoL / S0
    P = (S0**2 + s**2) * invL + 2 * s + 2 * S0 * (1 + s * invL) * cb0
    return P / (1 + np.sqrt(1 + invL * P)), invL


def xf_branches(alpha0, SoL, X0, cb0, thr="closed"):
    """X_f of the J - L_* and L_* - J branches (eqn:branches), from eqn:Xf-locked
    as printed (m_a -> 1) or by bisection on the threshold."""
    D, _ = D_and_invL(alpha0, SoL, X0, cb0)
    if thr == "closed":
        return Xf_closed_form(D, alpha0, X0, 1), Xf_closed_form(-D, alpha0, X0, 1)
    return Xf_root(D, alpha0, X0, 1), Xf_root(-D, alpha0, X0, 1)


def widths21_printed(G1, G0, Gm1, c):
    """The explicit (2,1) widths printed below eqn:unlocked-widths: (G'_{+1}, G'_0, G'_{-1})."""
    s2 = 1 - c * c
    Gp = ((1 + c) / 2) ** 2 * G1 + s2 / 2 * G0 + ((1 - c) / 2) ** 2 * Gm1
    Gm = ((1 - c) / 2) ** 2 * G1 + s2 / 2 * G0 + ((1 + c) / 2) ** 2 * Gm1
    G0p = c * c * G0 + s2 / 2 * (G1 + Gm1)
    return Gp, G0p, Gm


def exclusion_independent(alpha0, SoL, X0, cb0, n_S=1500):
    """min over admissible exhausted endpoints S_f of max_{m'} Gamma'_{21m'}
    (units 1/M_f); > 0 means exhaustion is excluded.  Admissible S_f: |cos b_f| <= 1
    in eqn:unlocked-exhausted-endpoint, S_f <= M_f^2 and the area theorem
    M_f^2 + sqrt(M_f^4 - S_f^2) >= M_0^2 + sqrt(M_0^4 - S_0^2), M_f = 1 + X_0."""
    X0, cb0 = np.broadcast_arrays(np.asarray(X0, float), np.asarray(cb0, float))
    D, invL = D_and_invL(alpha0, SoL, X0, cb0)
    S0 = S0_thr(alpha0)
    Mf = 1 + X0
    lo = np.abs(D)
    hi = Mf**2
    if invL > 0:
        hi = np.minimum(hi, 2 / invL + D)                         # J + L_*
    rhs = 1 + np.sqrt(1 - S0**2) - Mf**2
    hi = np.where(rhs > 0, np.minimum(hi, np.sqrt(np.maximum(Mf**4 - rhs**2, 0))), hi)
    u = np.linspace(0, 1, n_S)
    Sf = lo[..., None] + (np.maximum(hi, lo) - lo)[..., None] * u
    Dx = D[..., None]
    cbf = np.clip((Dx * (2 + Dx * invL) - Sf**2 * invL) / (2 * Sf), -1, 1)   # eqn:unlocked-exhausted-endpoint
    af = alpha0 * Mf[..., None]
    at = np.clip(Sf / Mf[..., None] ** 2, 0, 1)
    G = [DET.Gamma(N_, L_, m, af, at) for m in (1, 0, -1)]
    W = np.max(np.stack(widths21_printed(*G, cbf)), axis=0)
    out = W.min(-1)
    return np.where(lo <= hi, out, np.inf)


# ---------------------------------------------------------------------------
# Landmark helpers
# ---------------------------------------------------------------------------
def zeros(t, g):
    ok = np.isfinite(g[:-1]) & np.isfinite(g[1:]) & (np.sign(g[:-1]) != np.sign(g[1:]))
    i = np.where(ok)[0]
    return t[i] - g[i] * (t[i + 1] - t[i]) / (g[i + 1] - g[i])


def landmark_value(lm, spectrum, npts=2001, growing="any"):
    kind, ip, along, at, level, val = lm
    p = PANELS[ip]
    if along == "col":
        t = np.linspace(0.0, 1.0, npts) if val >= 0 else np.linspace(-1.0, -1e-12, npts)
        X0, C = at + 0 * t, t
    else:
        t = np.linspace(1e-7, 0.1, npts)
        X0, C = t, at + 0 * t
    sgn = 1 if np.all(C >= 0) else -1
    r = unlocked_final_state(p["alpha0"], X0, C, S0_over_L=p["SoL"], n=N_, l=L_, spectrum=spectrum,
                             mprime0=sgn, color_by="branch", growing=growing)
    if kind == "black":
        g = np.abs(r.J_minus_L) - r.Z
    elif kind == "dashed":
        g = np.where(r.exhaustion_only, np.nan, np.where(np.isfinite(r.min_growth), r.min_growth, 1.0))
        g = np.sign(g)
    else:
        ok = (r.outcome == ALIGN) | (r.outcome == ANTI)
        g = np.where(ok, r.X_f, np.nan) - level
    return zeros(t, g)


PX_X0, PX_COS = 1795.5 / 0.1, 1299.0 / 2.0


def pixel_error(fun, verts, h=(2e-6, 2e-5), avoid_zero=True):
    err, nv = 0.0, 0
    for lev, s in verts:
        x, c = s[:, 0], s[:, 1]
        keep = (x > 2 * h[0]) & (x < 0.1 - 2 * h[0]) & (np.abs(c) < 1 - 2 * h[1])
        if avoid_zero:
            keep &= np.abs(c) > 2 * h[1]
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=style.default_outdir(), help="output directory (default figures/output/)")
    ap.add_argument("--fast", action="store_true", help="coarse grid (smoke run)")
    ap.add_argument("--color-by", choices=["branch", "mprime0"], default="branch",
                    help="colour of the excluded-exhaustion regions: by the realised branch of eqn:branches "
                         "(default) or by the sign of cos(beta_0) (as the published figure)")
    ap.add_argument("--spectrum", choices=["detweiler", "leaver"], default="detweiler")
    ap.add_argument("--growing", choices=["any", "initial"], default="any",
                    help="exclusion requires a growing state among all m' (default) or the initial m'_0 only")
    ap.add_argument("--n", type=int, default=None, help="grid points per axis per half (default 200, --fast 60)")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args(argv)
    t0 = time.time()
    style.setup()
    nh = args.n or (60 if args.fast else 200)
    X0 = np.linspace(0.0, 0.1, int(1.25 * nh) + 1)
    print(f"[{NAME}] spectrum = {args.spectrum}, color_by = {args.color_by}, growing = {args.growing}, "
          f"grid {len(X0)} x 2*{nh}")
    fig, axes = style.final_state_figure()
    data, contours, spectra = {}, {}, {}
    for k, p in enumerate(PANELS):
        spectra[k] = make_spectrum(args.spectrum)
        H = compute_panel(p, X0, nh, spectra[k], args.color_by, args.growing)
        contours[k] = draw_panel(axes[p["pos"][0]][p["pos"][1]], p, X0, H, args.color_by)
        data[k] = H
        print(f"  panel {k}: alpha_0 = {p['alpha0']:g}, S_0/L_* = {p['SoL']:g} done ({time.time() - t0:.1f} s)")
    paths = style.save(fig, args.out, NAME, dpi=args.dpi)
    t_fig = time.time() - t0

    # ------------------------------------------------------------------ data
    sub = slice(None, None, 2)                       # maps stored on every second grid point
    arrays, doc = {"X0": X0[sub]}, {"X0": "grid of X_0 = M_c0/M_0 (columns of the maps)"}
    arrays["alpha0"] = np.array([p["alpha0"] for p in PANELS])
    doc["alpha0"] = "alpha_0 of panels 0..3 (top-left, top-right, bottom-left, bottom-right)"
    arrays["S0_over_L"] = np.array([p["SoL"] for p in PANELS])
    doc["S0_over_L"] = "S_0/L_* of panels 0..3"
    arrays["color_by"] = np.array(args.color_by)
    doc["color_by"] = ("colouring of the outcome codes: 'branch' (alignment for the J - L_* branch, anti-alignment "
                       "for L_* - J) or 'mprime0' (by the sign of cos b_0, as in the published figure)")
    for k in range(4):
        for sgn, tag in ((+1, "up"), (-1, "dn")):
            h = data[k][sgn]
            r = h["res"]
            pre = f"{tag}_{k}"
            half_txt = ("upper half, cos b_0 in [0,1], m'_0 = +1" if sgn > 0
                        else "lower half, cos b_0 in [-1,0], m'_0 = -1")
            arrays[f"cosbeta0_{pre}"] = h["C"][sub, 0]
            doc[f"cosbeta0_{pre}"] = f"panel {k}, {half_txt}: grid of cos(beta_0) (rows)"
            for key, d in (("outcome", "outcome code (0 align, 1 anti-align, 2 exhaustion, 3 undetermined)"),
                           ("X_f", "X_f of the branch with X_f > 0 (NaN where exhaustion only)"),
                           ("X_f_align", "X_f of the J - L_* branch (-inf: S_f+S_cf below S|_(X=0))"),
                           ("X_f_anti", "X_f of the L_* - J branch"),
                           ("X_f_JpL", "X_f of the (unstable, never realised) J + L_* branch"),
                           ("J_minus_L", "J - L_* (eqn:J-unlocked), units M_0^2"),
                           ("Z", "S|_(X=0) (eqn:critical-condition, m_a -> 1)"),
                           ("min_growth", "min over admissible exhausted S_f of max_m' M_f Gamma'_{21m'}"),
                           ("exhaustion_only", "both first branches of eqn:branches give X_f <= 0"),
                           ("exhaustion_excluded", "exhaustion excluded by the growth argument")):
                v = np.asarray(getattr(r, key))[sub, sub]
                arrays[f"{key}_{pre}"] = v.astype(np.int8) if v.dtype == bool or key == "outcome" else v
                doc[f"{key}_{pre}"] = f"panel {k}, {half_txt}: {d}"
        for kind in ("black", "dashed"):
            pieces = [s for cset in contours[k][kind] for _, s in style.contour_vertices(cset)]
            arrays[f"{kind}_{k}"] = np.concatenate(pieces) if pieces else np.zeros((0, 2))
            doc[f"{kind}_{k}"] = (f"panel {k}: vertices (X_0, cos b_0) of the "
                                  + ("thick black curves (X_f = 0 of both branches)" if kind == "black"
                                     else "thin dashed gray/colour boundaries (min_growth = 0)"))
    npz = style.save_npz(args.out, NAME, doc, **arrays)

    # ------------------------------------------------------------------ gates
    ck = Checker("Fig. 3 (fig:final-state-unlocked) -- unlocked final state")
    det = args.spectrum == "detweiler"
    for k, p in enumerate(PANELS):
        tag = f"panel ({p['alpha0']:g}, S0/L={p['SoL']:g})"
        a0, sol = p["alpha0"], p["SoL"]
        # (1) black curves: X_f = 0 of eqn:Xf-locked (printed) with eqn:J-unlocked
        if det:
            def f_black(x, c, a0=a0, sol=sol):
                xa, xn = xf_branches(a0, sol, x, c)
                return np.fmax(xa, xn)
            verts = [v for cset in contours[k]["black"] for v in style.contour_vertices(cset)]
            err, nv = pixel_error(f_black, verts)
            ck.num(f"{tag}: black curves = X_f 0 of eqn:Xf-locked (printed) + eqn:J-unlocked; "
                   f"max offset over {nv} vertices [px]", err, 0.0, atol=0.25)
        # (2) X_f contours by bisection on the threshold
        if det:
            def f_xf(x, c, a0=a0, sol=sol):
                xa, xn = xf_branches(a0, sol, x, c, thr="root")
                return np.fmax(xa, xn)
            err, nv = pixel_error(f_xf, contours[k]["Xf_verts"])
            ck.num(f"{tag}: X_f contours solve S_f+S_cf=|J-L_*| (bisection); max offset over {nv} vertices [px]",
                   err, 0.0, atol=0.25)
        # (3) dashed curves: independent exclusion argument changes sign across them
        #     (offset 1 px of the published figure, or a quarter grid cell on coarse grids)
        off_px = max(1.0, 0.25 * max(PX_COS / (nh - 1), PX_X0 * (X0[1] - X0[0])))
        if det and args.growing == "any":
            verts = [s for cset in contours[k]["dashed"] for _, s in style.contour_vertices(cset)]
            bad, tot = 0, 0
            for s in verts:
                if len(s) < 3:
                    continue
                q = np.c_[s[:, 0] * PX_X0, s[:, 1] * PX_COS]
                t = np.gradient(q, axis=0)
                nrm = np.c_[-t[:, 1], t[:, 0]] / np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-12)[:, None]
                off = off_px
                pa = q + off * nrm
                pb = q - off * nrm
                keep = ((np.abs(q[:, 1]) > 6) & (q[:, 0] > 6) & (q[:, 0] < 0.1 * PX_X0 - 6)
                        & (np.abs(q[:, 1]) < PX_COS - 6))           # 6 px away from frame and axis
                pa, pb = pa[keep], pb[keep]
                if len(pa) == 0:
                    continue
                ga = exclusion_independent(a0, sol, pa[:, 0] / PX_X0, pa[:, 1] / PX_COS)
                gb = exclusion_independent(a0, sol, pb[:, 0] / PX_X0, pb[:, 1] / PX_COS)
                # only vertices away from the black curves (where the exhaustion-only test takes over)
                xa_a, xn_a = xf_branches(a0, sol, pa[:, 0] / PX_X0, pa[:, 1] / PX_COS)
                xa_b, xn_b = xf_branches(a0, sol, pb[:, 0] / PX_X0, pb[:, 1] / PX_COS)
                live = (np.fmax(xa_a, xn_a) > 0) & (np.fmax(xa_b, xn_b) > 0)
                bad += int(np.sum(live & ((ga > 0) == (gb > 0))))
                tot += int(np.sum(live))
            if tot:
                ck.true(f"{tag}: dashed curves: independent exclusion test differs {off_px:.2g} px on either side "
                        f"({tot} vertices)", bad == 0, kind="NUM ", note=f"{bad} vertices without a sign change")
    # (4) landmarks read off the published figure.  They are compared with the
    #     choices of the published figure (Detweiler widths, any growing m');
    #     other choices draw a different figure, whose shifts are recorded as notes.
    published = det and args.growing == "any"
    pub_spec = {k: (spectra[k] if det else None) for k in range(4)}
    for lm in LANDMARKS:
        kind, ip, along, at, level, val = lm
        z = landmark_value(lm, pub_spec[ip], growing="any")
        tol = TOL_COS if along == "col" else TOL_X0
        lab = (f"landmark {['TL', 'TR', 'BL', 'BR'][ip]} {kind}{'' if level is None else '=%g' % level} "
               f"{'X0' if along == 'col' else 'cosb0'}={at:g}")
        if len(z) == 0:
            ck.fail(lab, f"no crossing found (paper: {val})")
            continue
        zz = z[np.argmin(np.abs(z - val))]
        ck.num(lab, zz, val, atol=tol, rtol=0.0)
    if not published:
        worst, lost = {}, {}
        for lm in LANDMARKS:
            z = landmark_value(lm, spectra[lm[1]], growing=args.growing)
            tol = TOL_COS if lm[2] == "col" else TOL_X0
            if len(z):
                worst[lm[0]] = max(worst.get(lm[0], 0.0), np.min(np.abs(z - lm[5])) / tol)
            else:
                lost[lm[0]] = lost.get(lm[0], 0) + 1
        ck.note(f"the drawn figure (spectrum = {args.spectrum}, growing = {args.growing}) is not the published one",
                "largest landmark offset / read-off accuracy: "
                + ", ".join(f"{kk} {v:.1f}" for kk, v in sorted(worst.items()))
                + ("; published lines absent from the drawn figure at: "
                   + ", ".join(f"{n} {kk} landmark(s)" for kk, n in sorted(lost.items())) if lost else "")
                + " (the published figure uses Detweiler widths and any growing m')")
    # which spectrum do the published boundaries correspond to?  (dashed = growth-rate argument)
    try:
        lvspec = make_spectrum("leaver")
        for kind in ("dashed", "black"):
            worst = {"Detweiler": 0.0, "Leaver": 0.0}
            for lm in LANDMARKS:
                if lm[0] != kind:
                    continue
                tol = TOL_COS if lm[2] == "col" else TOL_X0
                for nm, sp in (("Detweiler", None), ("Leaver", lvspec)):
                    z = landmark_value(lm, sp)
                    d = np.min(np.abs(z - lm[5])) / tol if len(z) else np.inf
                    worst[nm] = max(worst[nm], d)
            ck.true(f"published {kind} curves correspond to the Detweiler spectrum, not to Leaver",
                    worst["Detweiler"] <= 1.0 < worst["Leaver"], kind="NUM ",
                    note="largest landmark residual / read-off accuracy: %.2f (Detweiler), %.1f (Leaver)"
                         % (worst["Detweiler"], worst["Leaver"]))
    except Exception as exc:  # pragma: no cover
        ck.note("spectrum discrimination skipped", f"Leaver table unavailable: {exc}")
    # (5) colours at probe points: published colours (Detweiler, any growing m'), except in the
    #     bottom-left corner when colouring by branch (see PROBES)
    names = {ALIGN: "blue", ANTI: "green", EXHAUST: "orange", UNDETERMINED: "gray"}
    for ip, x, c, want in PROBES:
        p = PANELS[ip]
        pub = PUBLISHED_CORNER.get((ip, x, c), want)
        if args.color_by == "mprime0":
            want = pub
        r = unlocked_final_state(p["alpha0"], np.array([x]), np.array([c]), S0_over_L=p["SoL"], n=N_, l=L_,
                                 spectrum=pub_spec[ip], color_by=args.color_by, growing="any")
        got = int(r.outcome[0])
        what = f"published colour {names[want]}" if want == pub else \
            f"colour {names[want]} (alignment branch; the published figure is {names[pub]} here)"
        ck.true(f"probe {['TL', 'TR', 'BL', 'BR'][ip]} (X0={x:g}, cosb0={c:g}): {what}",
                got == want, kind="NUM ", note=f"ours: {names[got]}")
    # (6) the bottom-left corner: the colouring by branch and the published colouring
    p = PANELS[2]
    Xc, Cc = np.array([0.096, 0.09, 0.099]), np.array([-0.95, -0.99, -0.85])
    rb = unlocked_final_state(p["alpha0"], Xc, Cc, S0_over_L=p["SoL"], n=N_, l=L_, color_by="branch")
    rm = unlocked_final_state(p["alpha0"], Xc, Cc, S0_over_L=p["SoL"], n=N_, l=L_, color_by="mprime0")
    xa, xn = xf_branches(p["alpha0"], p["SoL"], Xc, Cc)
    ck.true("BL corner: exhaustion excluded (independent test) at the probe points",
            bool(np.all(exclusion_independent(p["alpha0"], p["SoL"], Xc, Cc) > 0)), kind="NUM ")
    ck.true("BL corner: only the J - L_* (alignment) branch has X_f > 0 (eqn:Xf-locked printed)",
            bool(np.all(xa > 0) and np.all(~(xn > 0))), kind="NUM ",
            note="X_f(J-L) = %s, X_f(L-J) = %s, X_f(J+L, unstable) = %s"
                 % (np.round(xa, 4), np.round(xn, 4), np.round(rb.X_f_JpL, 4)))
    z_al = zeros(np.linspace(0.06, 0.1, 4001), xf_branches(p["alpha0"], p["SoL"], np.linspace(0.06, 0.1, 4001),
                                                          -0.995 + 0 * np.linspace(0, 1, 4001))[0] - 0.04)
    ck.num("BL corner: the labelled contour '0.04' is X_f = 0.04 of the J - L_* branch "
           "(read-off X0 at cosb0=-0.995)", z_al[0] if len(z_al) else np.nan, 0.08546, atol=TOL_X0, rtol=0)
    ck.true("BL corner: color_by='branch' gives alignment (blue), color_by='mprime0' anti-alignment (green)",
            bool(np.all(rb.outcome == ALIGN) and np.all(rm.outcome == ANTI)), kind="NUM ")
    diff = {}
    Xc_, Cc_ = np.meshgrid(np.linspace(0.0, 0.1, 81), np.r_[np.linspace(-1, -0.0125, 40), np.linspace(0.0125, 1, 40)])
    for k, pk in enumerate(PANELS):
        o = {cb: unlocked_final_state(pk["alpha0"], Xc_, Cc_, S0_over_L=pk["SoL"], n=N_, l=L_, spectrum=pub_spec[k],
                                      color_by=cb).outcome for cb in ("mprime0", "branch")}
        diff[k] = int(np.sum(o["mprime0"] != o["branch"]))
    ck.true("the two colourings differ only in the bottom-left panel", diff[0] == diff[1] == diff[3] == 0 < diff[2],
            kind="NUM ", note="differing points of an 81 x 80 grid, per panel: %s" % diff)
    # extent of the corner on a fine grid of the lower half of the bottom-left panel
    Xf_, Cf_ = np.meshgrid(np.linspace(0.0, 0.1, 401), np.linspace(-1.0, -0.0025, 400))
    rbf = unlocked_final_state(p["alpha0"], Xf_, Cf_, S0_over_L=p["SoL"], n=N_, l=L_, color_by="branch")
    corner = rbf.outcome == ALIGN
    ck.true("BL corner: on the lower half (cos b_0 < 0) the alignment branch is realised only in one corner "
            "region, X_0 >~ 0.084 and cos b_0 <~ -0.645",
            bool(np.any(corner)) and Xf_[corner].min() > 0.083 and Cf_[corner].max() < -0.64, kind="NUM ",
            note="X_0 in [%.4f, 0.1], cos b_0 in [-1, %.4f], %.1f%% of the half panel"
                 % (Xf_[corner].min(), Cf_[corner].max(), 100 * corner.mean()))
    xfc = rbf.X_f[corner]
    ck.note("published Fig. 3, bottom-left panel (alpha_0 = 0.1, S_0/L_* = 2): the corner "
            f"X_0 >= {Xf_[corner].min():.3f}, cos b_0 <= {Cf_[corner].max():.3f} is drawn green (anti-alignment)",
            f"there exhaustion is excluded and the only branch of eqn:branches with X_f > 0 is J - L_* "
            f"(X_f = {np.nanmin(xfc):.3f}-{np.nanmax(xfc):.3f}; the labelled contour 0.04 is X_f of this branch), "
            "i.e. the system aligns after an orbit flip: the colouring by branch (default) draws it blue; "
            "--color-by mprime0 colours by the sign of cos(beta_0) and reproduces the published figure")
    print(f"[{NAME}] wrote {paths[0]}, {paths[1]}, {npz}  (figure {t_fig:.1f} s, total {time.time() - t0:.1f} s)")
    return ck.summary()


if __name__ == "__main__":
    raise SystemExit(main())
