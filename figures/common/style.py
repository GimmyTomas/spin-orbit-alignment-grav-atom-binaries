"""Shared matplotlib style for the figure scripts.

Everything a figure script needs to look like the published figures:

* :func:`setup`           rcParams: Computer-Modern-like serif text through
                          matplotlib's own ``cmr10``/mathtext fonts (no LaTeX
                          installation needed), thin frames, inward ticks.
* colours                 ``MATHEMATICA1..4`` as defined in the tex preamble of
                          the paper (``\\definecolor{MathematicaN}{rgb}{...}``),
                          aliases ``BLUE, ORANGE, GREEN, RED``, and the light
                          region tints ``TINT[...]`` (opacities measured on the
                          published PNGs).
* geometry                figure sizes and axes boxes of the published PDFs
                          (:func:`final_state_figure` for Figs. 2--3,
                          :func:`merger_figure` for Fig. 6), so that our output
                          can be laid next to the paper's figure.
* :func:`label_contours`  contour labels placed *along* the contour, rotated
                          with it, in a gap cut out of the line (as in the
                          paper; never boxes).
* :func:`inset_box`       the parameter box in a panel corner.
* :func:`save`            writes ``<name>.pdf`` and ``<name>.png``.
* :func:`save_npz`        writes the underlying data with a documentation string.

The scripts import this module as ``from common import style`` after putting
``figures/`` on ``sys.path`` (see :func:`repo_paths`).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib as mpl

__all__ = [
    "REPO", "FIGURES", "repo_paths", "setup",
    "MATHEMATICA1", "MATHEMATICA2", "MATHEMATICA3", "MATHEMATICA4",
    "BLUE", "ORANGE", "GREEN", "RED", "tint", "TINT", "OUTCOME_COLORS",
    "GRAY_DASHED", "GRAY_HATCH", "GRAY_DOTTED", "GRAY_DASHDOT", "GRAY_TEXT", "FADE_OPACITY",
    "FINAL_STATE_SIZE", "FINAL_STATE_AXES", "MERGER_SIZE", "MERGER_AXES",
    "final_state_figure", "merger_figure", "inset_box", "label_contours", "contour_vertices",
    "hatch_region", "text_along",
    "default_outdir", "save", "save_npz",
]

FIGURES = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(FIGURES)


def repo_paths():
    """Put the repository root (for ``gravatom``), ``symbolic/`` (for
    ``checklib``) and ``figures/`` (for ``common``) on ``sys.path``."""
    for p in (os.path.join(REPO, "symbolic"), FIGURES, REPO):
        if p not in sys.path:
            sys.path.insert(0, p)


# ---------------------------------------------------------------------------
# Colours (tex preamble of the paper)
# ---------------------------------------------------------------------------
MATHEMATICA1 = (0.368417, 0.506779, 0.709798)   # blue
MATHEMATICA2 = (0.880722, 0.611041, 0.142051)   # orange
MATHEMATICA3 = (0.560181, 0.691569, 0.194885)   # green
MATHEMATICA4 = (0.922526, 0.385626, 0.209179)   # red
BLUE, ORANGE, GREEN, RED = MATHEMATICA1, MATHEMATICA2, MATHEMATICA3, MATHEMATICA4


def tint(color, opacity, background=(1.0, 1.0, 1.0)):
    """``color`` painted with ``opacity`` over ``background`` (RGB tuple)."""
    return tuple(b + opacity * (c - b) for c, b in zip(color, background))


#: Light background tints of the outcome regions (opacities measured on the
#: published PNGs: blue/green 7%, orange 6% in Figs. 2-3; green/red 8% in Fig. 6).
TINT = {
    "align": tint(BLUE, 0.07),          # spin alignment            (Figs. 2, 3)
    "anti": tint(GREEN, 0.07),          # spin anti-alignment       (Figs. 2, 3)
    "exhaust": tint(ORANGE, 0.06),      # cloud exhaustion          (Figs. 2, 3)
    "undetermined": (0.871,) * 3,       # not fixed by endpoint arguments (Fig. 3)
    "fast": tint(GREEN, 0.08),          # T_align/T_merger < 1      (Fig. 6)
    "slow": tint(RED, 0.08),            # T_align/T_merger > 1      (Fig. 6)
    "cloud": (0.84,) * 3,               # companion inside the cloud (Fig. 6)
}
#: Line colours of the outcome codes of :mod:`gravatom.locked` (ALIGN, ANTI, EXHAUST).
OUTCOME_COLORS = {0: BLUE, 1: GREEN, 2: ORANGE}
GRAY_DASHED = (0.50,) * 3     # thin dashed boundaries (Fig. 3)
GRAY_HATCH = (0.75,) * 3      # hatching (Fig. 6)
GRAY_DOTTED = (0.30,) * 3     # hyperfine-resonance line (Fig. 6)
GRAY_DASHDOT = (0.40,) * 3    # S_c = L_* lines (Fig. 6)
GRAY_TEXT = (0.35,) * 3       # "inside the cloud"
#: Opacity of the white veil that fades everything above the hyperfine line in
#: Fig. 6 (measured: faded lines are drawn at ~25% of their colour).
FADE_OPACITY = 0.75


# ---------------------------------------------------------------------------
# rcParams
# ---------------------------------------------------------------------------
FONT_TICK = 9.0
FONT_LABEL = 9.5
FONT_INSET = 9.0
FONT_CLABEL = 7.8


def setup():
    """Apply the shared rcParams (call once, before creating figures)."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": True,
        "font.size": FONT_TICK,
        "axes.labelsize": FONT_LABEL,
        "xtick.labelsize": FONT_TICK,
        "ytick.labelsize": FONT_TICK,
        "axes.linewidth": 0.45,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "xtick.top": False,
        "ytick.right": False,
        "legend.frameon": True,
        "legend.fancybox": False,
        "legend.edgecolor": "black",
        "legend.framealpha": 1.0,
        "legend.fontsize": FONT_TICK,
        "patch.linewidth": 0.6,
        "hatch.linewidth": 0.6,
        "savefig.dpi": 200,
    })


# ---------------------------------------------------------------------------
# Geometry of the published figures (axes boxes = frame-line centres measured
# on 600-dpi renders of the PDFs, as fractions of the page)
# ---------------------------------------------------------------------------
FINAL_STATE_SIZE = (498.24 / 72.0, 362.032 / 72.0)       # inches (Figs. 2 and 3)
_L23 = (0.08707, 0.43244)
_R23 = (0.54335, 0.43232)
FINAL_STATE_AXES = {
    (0, 0): [_L23[0], 0.54458, _L23[1], 0.43056],
    (0, 1): [_R23[0], 0.54458, _R23[1], 0.43056],
    (1, 0): [_L23[0], 0.08651, _L23[1], 0.43056],
    (1, 1): [_R23[0], 0.08651, _R23[1], 0.43056],
}
MERGER_SIZE = (493.666 / 72.0, 226.061 / 72.0)           # inches (Fig. 6)
MERGER_AXES = [
    [0.07851, 0.11598, 0.43644, 0.83996],
    [0.53914, 0.11598, 0.43631, 0.83996],
]


def final_state_figure(xlabel=r"$X_0\equiv M_{\mathrm{c}{,}0}/M_0$", ylabel=r"$\cos\beta_0$"):
    """2x2 grid of Figs. 2--3: ``X_0 in [0, 0.1]``, ``cos(beta_0) in [-1, 1]``.

    Returns ``(fig, axes)`` with ``axes[row][col]``; only the outer panels
    carry tick labels and axis labels, as in the paper.
    """
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=FINAL_STATE_SIZE)
    axes = [[None, None], [None, None]]
    for (r, c), box in FINAL_STATE_AXES.items():
        ax = fig.add_axes(box)
        ax.set_xlim(0.0, 0.1)
        ax.set_ylim(-1.0, 1.0)
        ax.set_xticks([0, 0.02, 0.04, 0.06, 0.08, 0.1])
        ax.set_yticks([-1, -0.5, 0, 0.5, 1])
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(_plain))
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(_plain))
        if r == 0:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel(xlabel, labelpad=4)
        if c == 1:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel(ylabel, labelpad=3)
        _axis_on_top(ax)
        axes[r][c] = ax
    return fig, axes


def _plain(v, pos=None):
    """Tick labels as in the paper: 0, 0.02, ..., 0.1 and -1, -0.5, 0, 0.5, 1."""
    if abs(v) < 1e-12:
        return r"$0$"
    s = f"{v:.6g}"
    return "$" + s + "$"


def merger_figure():
    """The two log-log panels of Fig. 6: ``alpha in [0.01, 0.3]``,
    ``a/M in [1e2, 1e8]``.  Returns ``(fig, (ax_left, ax_right))``."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=MERGER_SIZE)
    axs = []
    for i, box in enumerate(MERGER_AXES):
        ax = fig.add_axes(box)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.01, 0.3)
        ax.set_ylim(1e2, 1e8)
        ticks = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3] if i == 0 else [0.02, 0.05, 0.1, 0.2, 0.3]
        ax.xaxis.set_major_locator(mpl.ticker.FixedLocator(ticks))
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(_plain))
        ax.yaxis.set_major_locator(mpl.ticker.LogLocator(base=10, numticks=10))
        ax.yaxis.set_minor_locator(mpl.ticker.LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
        ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.set_xlabel(r"$\alpha$", labelpad=3.5)
        if i == 0:
            ax.set_ylabel(r"$a/M$", labelpad=2)
        else:
            ax.tick_params(labelleft=False)
        _axis_on_top(ax)
        axs.append(ax)
    return fig, tuple(axs)


def _axis_on_top(ax, z=30):
    """Frame and ticks above every plotted layer (as in the paper: ticks over the gray regions)."""
    for sp in ax.spines.values():
        sp.set_zorder(z)
    ax.xaxis.set_zorder(z)
    ax.yaxis.set_zorder(z)


# ---------------------------------------------------------------------------
# Annotations
# ---------------------------------------------------------------------------
def inset_box(ax, text, x=0.038, y=0.948, ha="left", va="top", fontsize=None, pad=0.38, zorder=20):
    """Parameter box (white, thin black frame, square corners) in axes coordinates."""
    return ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va,
                   fontsize=FONT_INSET if fontsize is None else fontsize, zorder=zorder,
                   linespacing=1.25,
                   bbox=dict(boxstyle=f"square,pad={pad}", facecolor="white", edgecolor="black", linewidth=0.5))


def _cs_style(cs):
    """(colors per level, linewidth per level, zorder) of a ContourSet (mpl < 3.8 and >= 3.8)."""
    n = len(cs.levels)
    # NB: test get_paths first -- merely accessing ``cs.collections`` on matplotlib 3.8
    # creates (deprecated) duplicate line artists
    if not hasattr(cs, "get_paths"):                                         # matplotlib < 3.8
        cols = [c.get_edgecolor()[0] if len(c.get_edgecolor()) else (0, 0, 0, 1) for c in cs.collections]
        lws = [c.get_linewidth()[0] if np.size(c.get_linewidth()) else 1.0 for c in cs.collections]
        return cols, lws, cs.collections[0].get_zorder() if cs.collections else 2

    def per_level(v):
        v = np.atleast_2d(v) if np.ndim(v) else np.atleast_1d(v)
        return [v[min(i, len(v) - 1)] for i in range(n)]
    return per_level(cs.get_edgecolor()), per_level(np.atleast_1d(cs.get_linewidth())), cs.get_zorder()


def _hide_cs(cs):
    if not hasattr(cs, "get_paths"):                                         # matplotlib < 3.8
        for c in cs.collections:
            c.set_visible(False)
    else:
        cs.set_visible(False)


def label_contours(ax, cs, positions, fmt=None, fontsize=None, inline_spacing=3.0, color=None, zorder=None):
    """Label ``cs`` (a ``ContourSet``) *along* its lines, as in the paper.

    ``positions`` are data coordinates near which a label is wanted: each label
    is centred on the closest point of the contour set (any level), rotated with
    the line (kept upright) and the line is cut around it, ``inline_spacing``
    points beyond the text on each side, so that the label sits in a gap of
    the line (never in a box).  ``fmt`` is a format string (``%``-style), a
    callable or a ``{level: text}`` dict.  The cut lines replace the original
    ``ContourSet`` lines (which are hidden but keep their data, so that
    :func:`contour_vertices` still returns the uncut lines).  Implemented
    directly (not with ``clabel``) to behave identically for every matplotlib
    version.  Returns the list of ``Text`` objects.
    """
    from matplotlib.collections import LineCollection
    if positions is None or len(positions) == 0 or len(cs.levels) == 0:
        return []
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    fs = FONT_CLABEL if fontsize is None else fontsize
    state = getattr(cs, "_gm_label_state", None)
    if state is None:
        cols, lws, zo = _cs_style(cs)
        lev_index = {float(l): i for i, l in enumerate(cs.levels)}
        pieces = [(lev, v.copy()) for lev, v in contour_vertices(cs)]
        state = dict(cols=cols, lws=lws, zorder=zo, lev_index=lev_index, pieces=pieces, artist=None)
        cs._gm_label_state = state
        _hide_cs(cs)
    pieces = state["pieces"]
    T = ax.transData
    texts = []
    for (px, py) in positions:
        if not pieces:
            break
        target = T.transform((px, py))
        best = None
        for k, (lev, v) in enumerate(pieces):
            d = np.hypot(*(T.transform(v) - target).T)
            j = int(np.argmin(d))
            if best is None or d[j] < best[0]:
                best = (d[j], k, j)
        _, k, j = best
        lev, v = pieces[k]
        if isinstance(fmt, dict):
            txt = fmt.get(lev, fmt.get(float(lev), f"{lev:g}"))
        elif callable(fmt):
            txt = fmt(lev)
        elif isinstance(fmt, str):
            txt = fmt % lev
        else:
            txt = f"{lev:g}"
        i = state["lev_index"].get(float(lev), 0)
        col = state["cols"][i] if color is None else color
        t = ax.text(0, 0, txt, fontsize=fs, color=col)
        w = t.get_window_extent(renderer).width
        t.remove()
        q = T.transform(v)
        sarc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        half = 0.5 * w + inline_spacing * fig.dpi / 72.0
        s0 = sarc[j]
        s0 = min(max(s0, min(half, sarc[-1] / 2)), max(sarc[-1] - half, sarc[-1] / 2))
        sa, sb = s0 - half, s0 + half
        P = lambda s: np.array([np.interp(s, sarc, q[:, 0]), np.interp(s, sarc, q[:, 1])])
        c = P(s0)
        e0, e1 = P(max(sa, 0.0)), P(min(sb, sarc[-1]))
        ang = np.degrees(np.arctan2(e1[1] - e0[1], e1[0] - e0[0]))
        if ang > 90:
            ang -= 180
        elif ang < -90:
            ang += 180
        cd = T.inverted().transform(c)
        texts.append(ax.text(cd[0], cd[1], txt, fontsize=fs, color=col, rotation=ang, rotation_mode="anchor",
                             ha="center", va="center",
                             zorder=state["zorder"] if zorder is None else zorder))
        # cut the gap [sa, sb] out of the piece
        Ti = T.inverted()
        new = []
        before = q[sarc < sa]
        if sa > 0 and len(before):
            new.append(Ti.transform(np.vstack([before, P(sa)])))
        after = q[sarc > sb]
        if sb < sarc[-1] and len(after):
            new.append(Ti.transform(np.vstack([P(sb), after])))
        pieces[k:k + 1] = [(lev, nv) for nv in new if len(nv) >= 2]
    # (re)draw the cut lines
    if state["artist"] is not None:
        for a in state["artist"]:
            a.remove()
    arts = []
    for lev in sorted({lev for lev, _ in pieces}):
        i = state["lev_index"].get(float(lev), 0)
        segs = [v for l2, v in pieces if l2 == lev]
        lc = LineCollection(segs, colors=[state["cols"][i]], linewidths=state["lws"][i], zorder=state["zorder"])
        ax.add_collection(lc, autolim=False)
        arts.append(lc)
    state["artist"] = arts
    return texts


def hatch_region(ax, x, y_lo, y_hi, angle=45.0, spacing=2.08, color=None, lw=0.55, zorder=1.5):
    """Hatch the region between the curves ``y_lo(x)`` and ``y_hi(x)`` (data
    coordinates, any axis scales) with straight lines at ``angle`` degrees
    (display frame) spaced by ``spacing`` points, independent of the dpi.
    Returns the clip patch."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path
    from matplotlib.collections import LineCollection
    x = np.asarray(x, float)
    verts = np.r_[np.c_[x, y_lo], np.c_[x[::-1], np.asarray(y_hi, float)[::-1]]]
    patch = PathPatch(Path(verts, closed=True), facecolor="none", edgecolor="none", transform=ax.transData)
    ax.add_patch(patch)
    fig = ax.figure
    box = ax.get_position()
    w_pt = fig.get_figwidth() * 72.0 * box.width
    h_pt = fig.get_figheight() * 72.0 * box.height
    th = np.deg2rad(angle)
    d = np.array([np.cos(th), np.sin(th)])               # direction (points)
    nrm = np.array([-d[1], d[0]])
    corners = np.array([[0, 0], [w_pt, 0], [0, h_pt], [w_pt, h_pt]])
    proj = corners @ nrm
    L = np.hypot(w_pt, h_pt)
    segs = []
    for c in np.arange(proj.min() - spacing, proj.max() + spacing, spacing):
        p0 = c * nrm - L * d + (corners.mean(0) @ d) * d
        p1 = p0 + 2 * L * d
        segs.append([(p0[0] / w_pt, p0[1] / h_pt), (p1[0] / w_pt, p1[1] / h_pt)])
    lc = LineCollection(segs, colors=[GRAY_HATCH if color is None else color], linewidths=lw,
                        transform=ax.transAxes, zorder=zorder)
    lc.set_clip_path(patch)
    ax.add_collection(lc)
    return patch


def text_along(ax, x, y, text, fun, dx=1e-3, **kw):
    """Text centred at data point ``(x, y)`` rotated along the curve ``y = fun(x)``
    (rotation measured on the display, so it works on log axes)."""
    p0 = ax.transData.transform((x * (1 - dx), fun(x * (1 - dx))))
    p1 = ax.transData.transform((x * (1 + dx), fun(x * (1 + dx))))
    ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    return ax.text(x, y, text, rotation=ang, rotation_mode="anchor", **kw)


def contour_vertices(cs):
    """Vertices of the lines of a ``ContourSet``: list of ``(level, (N, 2) array)``,
    one entry per connected piece (data coordinates).  Works with matplotlib
    < 3.8 (``allsegs``) and >= 3.8 (one compound path per level)."""
    from matplotlib.path import Path
    out = []
    if hasattr(cs, "get_paths") and len(cs.get_paths()) == len(cs.levels):
        for lev, path in zip(cs.levels, cs.get_paths()):
            v = np.asarray(path.vertices, dtype=float)
            if len(v) == 0:
                continue
            codes = path.codes
            starts = [0] if codes is None else list(np.where(codes == Path.MOVETO)[0])
            if not starts or starts[0] != 0:
                starts = [0] + starts
            for i0, i1 in zip(starts, starts[1:] + [len(v)]):
                piece = v[i0:i1]
                if codes is not None:          # drop CLOSEPOLY placeholders
                    piece = piece[codes[i0:i1] != Path.CLOSEPOLY]
                if len(piece):
                    out.append((float(lev), piece))
        return out
    for lev, segs in zip(cs.levels, cs.allsegs):          # matplotlib < 3.8
        for seg in segs:
            if len(seg):
                out.append((float(lev), np.asarray(seg, dtype=float)))
    return out


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def default_outdir():
    """``figures/output/`` of the repository."""
    return os.path.join(FIGURES, "output")


def save(fig, outdir, name, dpi=200):
    """Write ``outdir/name.pdf`` and ``outdir/name.png``; returns both paths."""
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = os.path.join(outdir, f"{name}.{ext}")
        fig.savefig(p, dpi=dpi)
        paths.append(p)
    return paths


def save_npz(outdir, name, doc, **arrays):
    """Write ``outdir/name.npz`` (compressed) with the arrays and a ``README``
    string documenting them (``doc``: dict ``array name -> description`` or a
    plain string).  Returns the path."""
    os.makedirs(outdir, exist_ok=True)
    if isinstance(doc, dict):
        missing = sorted(set(arrays) - set(doc))
        if missing:
            raise ValueError(f"undocumented arrays: {missing}")
        doc = "\n".join(f"{k}: {doc[k]}" for k in arrays)
    p = os.path.join(outdir, f"{name}.npz")
    np.savez_compressed(p, README=np.array(doc), **arrays)
    return p
