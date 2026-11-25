#!/usr/bin/env python3
r"""Fig. 5 (fig:numerics-unlocked): direct integration of the master equations, unlocked regime.

The four unlocked runs of Table 1 (tab:runs): ``alpha_0 = 0.08``, one orbit
with ``q ~ 0.0017`` and ``a ~ 3 r_c`` (``T_tidal,0/T_lt,0 ~ 0.2``), started from
the orbit-aligned eigenstate ``|2 1 m'_0>``, ``m'_0 = sgn(cos beta_0)``.  Same
four panels as Fig. 4, against ``t/T_abs,0`` (``T_abs,0 = 1/|Gamma_210|`` on
the |211> threshold at ``alpha_0``, Leaver spectrum):

  solid colour   master equations (``gravatom.master``, gauge-free inertial
                 formulation, which passes through ``beta = 0, pi``); the line
                 is the nutation average of ``cos(beta)`` between output
                 samples (exact: the quadrature of ``cos(beta)`` is integrated
                 with the equations);
  bands          (orbit flip runs, right panels) range of the rapid nutation
                 of ``cos(beta)``: its minimum and maximum over *all accepted
                 steps of the integrator* since the previous output sample
                 (``Solution.cos_beta_min/max``).  The integrator takes a few
                 steps per nutation period, so the band is the envelope of
                 the oscillation whatever the spacing of the output samples;
  dashed black   single-state reduction of Sec. 4.2 (``gravatom.unlocked.Unlocked``:
                 eqn:dotX-unlocked, eqn:dotS-unlocked, eqn:unlocked-beta-X);
  stars          predicted endpoints: alignment run -- eqn:Xf-locked with
                 eqn:J-unlocked on the ``J - L_*`` branch; exhaustion run --
                 endpoint of the reduced equations (eqn:unlocked-exhausted-endpoint
                 needs the integrated ``S_f``); orbit flip #1 -- ``J - L_*``
                 branch, *conditional on the system reaching alignment* (the
                 run starts in the gray zone); orbit flip #2 -- exhausted and
                 aligned, ``S_f = J - L_*``;
  background     (bottom right) outcome regions of Sec. 4.3 computed exactly
                 as a panel of Fig. 3 for ``alpha_0 = 0.08`` and
                 ``S_0/L_* = 8.3`` (the value quoted in Sec. 5.1; analytic
                 threshold and widths): orange = both the ``J - L_*`` and
                 ``L_* - J`` branches of eqn:branches give ``X_f <= 0`` (black
                 curves: ``X_f = 0``); blue = exhaustion excluded (alignment);
                 gray = undetermined.  This reproduces the published
                 boundaries to 1e-3; the runs themselves have
                 ``S_0/L_* = 8.2 ... 8.4`` (``L_*`` grows as ``(1+X_0)^{3/2}``).

Curves of runs that stop at alignment (``sin(beta) < 1e-6``, stationary state)
are continued at their final values up to the right edge of the time axis.

The orbit of the unlocked runs (``--convention``, see ``common.runs``)
----------------------------------------------------------------------
By default the four runs share one orbit, fixed by ``S_c,0 = 2 L_*`` and
``T_tidal,0 = 0.2 T_lt,0`` for the run with ``X_0 = 0.006`` (orbit flip #2):
``(q, a/M_0) = (0.001735, 459.7)`` with the Leaver spectrum.  The other runs
then have ``S_c,0/L_* = 4.22, 0.604, 3.31`` and ``T_lt,0/T_tidal,0 = 5.03,
4.98, 5.02``, as in Table 1.  The recipe fixes ``L_*`` whatever the spectrum,
and the published stars, which depend on the orbit through ``L_*`` only,
confirm it: each of three stars gives the ``L_*`` of the recipe to 1e-4.
``--convention printed`` integrates instead the rounded ``(q, a/M_0) =
(0.0017, 460)`` of Table 1, whose ``L_*`` is 2.0% smaller: the flips then occur
3-4% later, orbit flip #1 ends at ``X_f = 0.0030`` instead of 0.0029 and the
exhaustion run at ``cos(beta_f) = -0.26`` instead of -0.28; these are not the
published runs, and the comparison with the published landmarks that depend
on the orbit is reported in a ``[NOTE]`` instead of being gated.

The orbit flip (instability of the ``J + L_*`` branch, Sec. 4.3)
----------------------------------------------------------------
Both flip runs have ``S_c > L_*``: they first follow the reduced equations to
anti-alignment, then the cloud--orbit tilt grows exponentially until the orbit
flips.  The gates measure the e-folding time of the tilt and compare it with
eqn:T_flip (agreement at the per-cent level).  ``--robustness`` establishes
what seeds the instability: the flip time is converged in the tolerance
(integration noise would move it by ``T_flip ln 10`` per decade of ``rtol``),
independent of the orientation of the fixed axes, and the orbit-frame
formulation eqn:master-cprime gives the same tilt up to the point where it
stops at the node singularity.  The seed is therefore *physical*: a
cloud--orbit tilt of order 1e-4 to 1e-3 rad forced by the hyperfine
interaction on the orbit-aligned initial state (the transient mentioned in
Sec. 5.3).  The flip time depends on it only logarithmically,
``t_flip -> t_flip - T_flip ln(seed'/seed)``, which an explicit extra tilt
confirms.  Published-quality settings: inertial formulation, rtol = 1e-10.
With these the orbit flips at 15.458 and 3.499 ``T_abs,0``, against 15.445 and
3.497 in the published figure: 0.08% and 0.05% later, less than one output
step.  The difference is the tolerance of the integration, which slightly
damps the growth of the nutation: sampled at the output times of the
published runs, the first sample with ``cos(beta) > 0`` comes 7 samples (0.6%)
later at ``rtol = 1e-9``, one sample later at ``1e-10`` and, at ``1e-11``, in
the same sample (flip #2) or one sample later with the flip already inside
the published one (flip #1).

The exhaustion run
------------------
For this orbit ``gamma_dS S_0 T_lt,0 = 0.92``: the geodetic precession of the
orbit about the BH spin (eqn:dotL) is nearly as fast as the Lense-Thirring
precession of the cloud.  The run that ends with cloud exhaustion departs
from the single-state reduction (star at ``cos(beta_f) = -0.228``) by an
amount that depends on sub-per-cent details of the orbit and of the hyperfine
splitting: it ends at ``cos(beta_f) = -0.280``, here (verified in two
formulations of the master equations and at two tolerances) as in the
published figure and in Table 1.  With ``gamma_dS = 0`` the same run ends at
``-0.231``, next to the star.

Landmarks of the published figure are collected in :data:`PRINTED`.

Outputs (``--out``, default ``figures/output/``): ``fig5_numerics_unlocked.pdf``,
``.png`` and ``.npz`` (plotted master and reduced curves; see its ``README``).

Run:  python figures/fig5_numerics_unlocked.py [--fast] [--recompute] [--out DIR] [--jobs N]
                                               [--convention paper|printed] [--robustness]
The unlocked runs take 1.5e7-6e7 steps each (about 8 CPU minutes in total
with numba; ``--force`` to try without).  Exit code 0 iff all gates pass.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import runs  # noqa: E402

try:
    from common import style
except Exception:  # pragma: no cover
    style = None

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from checklib.verify import Checker  # noqa: E402

NAME = "fig5_numerics_unlocked"
PAGE = (489.177, 345.619)
BOXES = {"TL": (40.64, 239.25, 6.29, 139.82), "TR": (249.16, 447.77, 6.29, 139.82),
         "BL": (40.64, 239.26, 182.27, 315.79), "BR": (249.16, 447.77, 182.27, 315.79)}
FLIPS = ("unlocked-flip-1", "unlocked-flip-2")
AL, EX, F1, F2 = runs.UNLOCKED

# ---------------------------------------------------------------------------
# Everything the gates compare against: landmarks of the published Fig. 5
# (from the plotted data; times in units of T_abs,0) and the two numbers of
# the text of Sec. 5.1 that the figure uses.  Update here when the paper is
# revised.
#   runs:          per run, the end of the solid curve (``master_end``), the star,
#                  the times ``t_X``, ``t_c`` at which X and <cos beta> cross
#                  ``X_level``, ``c_level``, the flip time (sign change of <cos beta>),
#                  the end of the dashed curve and the minimum of atilde;
#   boundary:      black curves of the bottom-right panel (X_f = 0 of the J - L_* branch);
#   blue_edge:     lower edge of the blue region (filled polygon, accuracy ~0.005);
#   atilde0:       initial state / threshold at M = M_0 (bottom-left panel);
#   S0_over_L, q:  "giving S_0/L_* ~ 8.3", "q ~ 0.0017";
#   table_cos_beta_f_exhaustion: the final state that Table 1 quotes for the exhaustion run.
# ---------------------------------------------------------------------------
PRINTED = {
    "runs": {
        AL: dict(master_end=dict(X=0.010076554, cos_beta=1.0),
                 star=dict(X=0.010076514, cos_beta=1.0, M=1.0026963, atilde=0.31257098),
                 X_level=0.0115, t_X=0.28445803, c_level=0.9, t_c=0.34339323),
        EX: dict(master_end=dict(X=0.0, cos_beta=-0.28022255, atilde=0.30574431),
                 star=dict(X=0.0, cos_beta=-0.22836908, M=1.0018, atilde=0.30375735),
                 X_level=0.001, t_X=0.92049239, c_level=-0.5, t_c=0.91294386),
        F1: dict(master_end=dict(X=0.0028670982, cos_beta=1.0, atilde=0.31387613),
                 star=dict(X=0.0028668739, cos_beta=1.0, M=1.0071127, atilde=0.31387614),
                 t_flip=15.445206, reduced_end_X=0.0094004642, atilde_min=0.28951468),
        F2: dict(master_end=dict(X=0.0, cos_beta=1.0, atilde=0.29457211),
                 star=dict(X=0.0, cos_beta=1.0, M=1.0060, atilde=0.29457174),
                 t_flip=3.497328, reduced_end_X=0.0048149694, atilde_min=0.28091637),
    },
    "boundary": dict(upper_X_at_cos0=0.011394, lower_X_at_cos_m1=0.0065007, lower_cos_at_X0145=-0.15513),
    "blue_edge": dict(X=(0.006, 0.010, 0.0145), cos=(0.8475, 0.765, 0.6763)),
    "atilde0": 0.31177371,
    "S0_over_L": "8.3",
    "q": "0.0017",
    "table_cos_beta_f_exhaustion": "-0.28",      # Table 1 (tab:runs)
}
PAPER = PRINTED["runs"]
#: Tolerances of the comparison with the landmarks of the published figure, set from the measured agreement
#: (in brackets).  Absolute, except ``time`` (relative).
TOL = dict(
    time=1e-3,          # times at which X and cos(beta) cross a level, regular runs [<= 3e-4: interpolation]
    star=2e-7,          # stars [<= 1e-8] and ends of the dashed curves [<= 1e-9]
    end=2e-6,           # final cos(beta), atilde, X of the runs [<= 9e-8; <= 2e-7 once relaxed onto the threshold]
    t_flip=0.02,        # flip times, in T_abs,0: one output step of these runs [+0.013 and +0.002: module docstring]
    atilde_min=2e-4,    # minimum of atilde, reached in the nutation after the flip [4e-5 (flip #1), 5e-7 (flip #2)]
)
S0_OVER_L_BACKGROUND = float(PRINTED["S0_over_L"])      # Sec. 5.1: "giving S_0/L_* ~ 8.3"


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def tilt_angle(sol):
    """Angle between the cloud spin and the orbital axis ``sgn(m') L_hat_*`` (rad)."""
    Sco = sol.Sc_orb
    return np.arctan2(np.hypot(Sco[:, 0], Sco[:, 1]), np.abs(Sco[:, 2]))


def predicted_endpoint(n, convention, red):
    """Star of a run: ``dict(X, cos_beta, M, atilde, how)`` (``common.runs.predicted_final_state``)."""
    p = runs.predicted_final_state(n, convention, reduced=red)
    return dict(X=p["X_f"], cos_beta=p["cos_beta_f"], M=p["M_f"], atilde=p["atilde_f"], how=p["how"])


def extend(red, t_end):
    """Reduced curves held at their final values up to ``t_end`` (the flow has stopped there)."""
    out = {k: np.asarray(getattr(red, k), float) for k in ("t", "X", "cosbeta", "M", "atilde")}
    if out["t"][-1] < t_end:
        for k in out:
            out[k] = np.append(out[k], t_end if k == "t" else out[k][-1])
    return out


def collect(args):
    from gravatom.locked import ThresholdCurve
    S = runs.get(runs.UNLOCKED, convention=args.convention, fast=args.fast, recompute=args.recompute,
                 jobs=args.jobs, cache=args.cache, force=args.force)
    # the exhaustion run again: orbit-frame formulation and tighter tolerance (verification of its endpoint),
    # and without geodetic precession (origin of its distance from the single-state reduction)
    V = runs.get((), convention=args.convention, fast=args.fast, recompute=args.recompute, jobs=args.jobs,
                 cache=args.cache, force=args.force,
                 variants=[dict(name=EX, tag="orbit-frame", frame="orbit", align_stop=None),
                           dict(name=EX, tag="rtol1e-11", rtol=1e-11),
                           dict(name=EX, tag="no-geodetic", geodetic=False)])
    sp = runs.spectrum()
    thr = ThresholdCurve(sp, 2, 1, 1, alpha_range=(0.08 * 0.995, 0.08 * 1.02))
    D = {}
    for n in runs.UNLOCKED:
        sol = S[n]
        T = runs.T_ref(n, args.convention)
        red = runs.reduced_unlocked(n, args.convention)
        un = red.model
        exhausted = sol.info["status"] == 2                   # stopped at X < X_floor
        t_plot = sol.t[-1] if exhausted else max(sol.t[-1], 130.0 * T)
        redx = extend(red, t_plot)
        if exhausted:                                         # the reduced curve is drawn as far as the master one
            keep = redx["t"] <= t_plot
            redx = {k: v[keep] for k, v in redx.items()}
        # master curves for plotting: a run stopped at alignment is stationary; continue it at its final values
        mast = dict(t=sol.t, X=sol.X, mean=sol.cos_beta_mean, lo=sol.cos_beta_min, hi=sol.cos_beta_max)
        if sol.info["status"] == 3 and sol.t[-1] < 130.0 * T:
            mast = {k: np.append(v, 130.0 * T if k == "t" else v[-1]) for k, v in mast.items()}
        D[n] = dict(sol=sol, T=T, red=red, redx=redx, mast=mast, model=un,
                    star=predicted_endpoint(n, args.convention, red), tilt=tilt_angle(sol),
                    gap=thr(sol.alpha) - sol.atilde)
    D[EX]["variants"] = {tag: V[(EX, tag)] for tag in ("orbit-frame", "rtol1e-11", "no-geodetic")}
    return D, thr


def region_fields(n=141, S0_over_L=S0_OVER_L_BACKGROUND):
    """Sec. 4.3 classification on the ``(X_0, cos beta_0)`` plane, exactly as a panel of
    Fig. 3 with ``alpha_0 = 0.08`` and fixed ``S_0/L_*`` (analytic threshold and widths).

    Returns the grid ``X`` and, for the half planes ``cos(beta_0) > 0`` (``m'_0 = +1``)
    and ``< 0`` (``m'_0 = -1``), the continuous fields ``e = |J - L_*| - S|_{X=0}``
    (``<= 0``: only exhaustion is possible) and ``g`` = smallest growth rate of the
    fastest orbit-aligned state over the admissible exhausted endpoints (``> 0``:
    exhaustion excluded), with the outcome codes of ``gravatom.unlocked``.
    """
    from gravatom.unlocked import unlocked_final_state
    X = np.linspace(1e-7, 0.0145, n)
    out = {"X": X}
    for key, c in (("up", np.linspace(1e-6, 1.0, n)), ("lo", np.linspace(-1.0, -1e-6, n))):
        Xg, Cg = np.meshgrid(X, c)
        r = unlocked_final_state(0.08, Xg, Cg, S0_over_L=S0_over_L)
        g = np.where(np.isfinite(r.min_growth), r.min_growth, np.nanmax(r.min_growth[np.isfinite(r.min_growth)]))
        out[key] = dict(c=c, e=np.abs(r.J_minus_L) - r.Z, g=g, outcome=r.outcome)
    return out


def boundary_curve(sign, S0_over_L=S0_OVER_L_BACKGROUND, n=400):
    """Black curves of the bottom-right panel: ``X_f = 0`` on the ``J - L_*`` branch,
    i.e. ``J - L_* = S|_{X=0}`` (eqn:critical-condition) with eqn:J-unlocked for
    ``m' = sign``, solved for ``cos(beta_0)``.  Returns ``(X_0, cos beta_0)``."""
    from gravatom.locked import Sigma_threshold
    al = 0.08
    X = np.linspace(1e-7, 0.0145, n)
    S0 = 4 * al / (1 + 4 * al**2)                             # eqn:threshold, M_0 = 1
    L = S0 / S0_over_L
    Z = Sigma_threshold(0.0, al, X, 1, None)                  # S|_{X=0}
    Lam = L + sign * X / al                                   # L_* + sgn(m') S_c0
    cosb = ((L + Z) ** 2 - S0**2 - Lam**2) / (2 * S0 * Lam)   # eqn:J-unlocked at J = L_* + S|_{X=0}
    ok = (cosb * sign > 0) & (np.abs(cosb) <= 1)
    return X[ok], cosb[ok]


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------
def make_figure(D, thr, args, regions):
    if style is not None:
        style.setup()
    tints = (style.TINT if style is not None else
             {"align": (0.956, 0.965, 0.980), "anti": (0.969, 0.978, 0.944), "exhaust": (0.993, 0.977, 0.949),
              "undetermined": (0.9, 0.9, 0.9)})
    gray = (0.9, 0.9, 0.9)
    fig, ax = runs.four_panel_figure(PAGE, BOXES)
    col = {n: runs.COLORS[runs.RUNS[n]["color"]] for n in runs.UNLOCKED}
    dash = (0, (6.5, 6.5))

    # --- top panels -----------------------------------------------------------
    for n in runs.UNLOCKED:
        d = D[n]
        m, r, T = d["mast"], d["redx"], d["T"]
        t = m["t"][1:] / T
        ax["TL"].plot(t, m["X"][1:], color=col[n], lw=runs.LW_MASTER)
        if n in FLIPS:
            ax["TR"].fill_between(t, m["lo"][1:], m["hi"][1:], color=col[n], alpha=0.25, lw=0, zorder=2)
        ax["TR"].plot(t, m["mean"][1:], color=col[n], lw=runs.LW_MASTER, label=runs.RUNS[n]["label"], zorder=3)
        ax["TL"].plot(r["t"][1:] / T, r["X"][1:], color="black", lw=runs.LW_REDUCED, ls=dash, zorder=5)
        ax["TR"].plot(r["t"][1:] / T, r["cosbeta"][1:], color="black", lw=runs.LW_REDUCED, ls=dash, zorder=5)
    runs.log_time_axis(ax["TL"], 1e-2, 1e2, hide=(1e2,))
    runs.log_time_axis(ax["TR"], 1e-2, 1e2, hide=(1e-2,))
    ax["TL"].set_ylim(0.0, 0.0145)
    runs.plain_ticks(ax["TL"].yaxis, [0, 0.004, 0.008, 0.012], "{:.3f}")
    ax["TR"].set_ylim(-1.0, 1.0)
    runs.plain_ticks(ax["TR"].yaxis, [-1, -0.5, 0, 0.5, 1])
    for k in ("TL", "TR"):
        ax[k].set_xlabel(r"$t/T_{\mathrm{abs},0}$", labelpad=5.5)
    ax["TL"].set_ylabel(r"$X$", labelpad=4)
    ax["TR"].set_ylabel(r"$\cos\beta$", labelpad=7.5)
    ax["TL"].legend([Line2D([], [], color="black", lw=1.2, ls=(0, (2.2, 2.2)))], ["single-state reduction"],
                    loc="upper right", bbox_to_anchor=(0.974, 0.961), handlelength=1.0, handletextpad=0.5,
                    borderpad=0.45, borderaxespad=0.0)
    ax["TR"].legend(loc="center left", bbox_to_anchor=(0.026, 0.60), handlelength=1.0, handletextpad=0.5,
                    borderpad=0.45, labelspacing=0.42, borderaxespad=0.0)

    # --- bottom left: (M/M_0, atilde) ------------------------------------------
    Mg = np.linspace(0.9965, 1.0095, 50)
    ax["BL"].plot(Mg, thr(0.08 * Mg), color=(0.5, 0.5, 0.5), lw=runs.LW_THRESHOLD, ls=(0, (1.0, 1.25)), zorder=2)
    for n in (F2, F1, EX, AL):
        sol = D[n]["sol"]
        ax["BL"].plot(sol.M, sol.atilde, color=col[n], lw=runs.LW_MASTER, zorder=3)
    for n in runs.UNLOCKED:
        r = D[n]["redx"]
        ax["BL"].plot(r["M"], r["atilde"], color="black", lw=runs.LW_REDUCED, ls=dash, zorder=5)
    for n in runs.UNLOCKED:
        st = D[n]["star"]
        runs.draw_star(ax["BL"], st["M"], st["atilde"], col[n])
    runs.draw_initial(ax["BL"], 1.0, float(D[AL]["sol"].atilde[0]))
    ax["BL"].set_xlim(0.998, 1.008)
    ax["BL"].set_ylim(0.275, 0.32)
    runs.plain_ticks(ax["BL"].xaxis, [1, 1.002, 1.004, 1.006])
    ax["BL"].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, pos=None: r"$1$" if abs(v - 1) < 1e-9 else f"${v:.3f}$"))
    runs.plain_ticks(ax["BL"].yaxis, [0.28, 0.29, 0.30, 0.31], "{:.2f}")
    ax["BL"].set_xlabel(r"$M/M_0$", labelpad=5.5)
    ax["BL"].set_ylabel(r"$\tilde{a}$", labelpad=4)
    handles = [Line2D([], [], color=(0.5, 0.5, 0.5), lw=1.2, ls=(0, (0.7, 0.85))),
               Line2D([], [], marker="o", ms=4.2, mfc="white", mec="black", mew=0.6, ls="none"),
               Line2D([], [], marker="*", ms=8.2, mfc=(0.65, 0.65, 0.65), mec="black", mew=0.35, ls="none")]
    ax["BL"].legend(handles, ["threshold", "initial state", "predicted endpoint"], loc="lower left",
                    bbox_to_anchor=(0.026, 0.04), handlelength=1.0, handletextpad=0.5, borderpad=0.45,
                    labelspacing=0.42, borderaxespad=0.0)

    # --- bottom right: (X, cos beta) over the outcome regions of Sec. 4.3 -------
    ax["BR"].set_facecolor(gray)
    X = regions["X"]
    for key in ("up", "lo"):
        f = regions[key]
        ax["BR"].contourf(X, f["c"], f["e"], levels=[-1e9, 0.0], colors=[tints["exhaust"]], zorder=0)
        if key == "up":
            ok = np.minimum(f["e"] / np.abs(f["e"]).max(), f["g"] / np.abs(f["g"]).max())
            ax["BR"].contourf(X, f["c"], ok, levels=[0.0, 1e9], colors=[tints["align"]], zorder=0)
    for sign in (+1, -1):
        xb, cb = regions["boundary"][sign]
        ax["BR"].plot(xb, cb, color="black", lw=runs.LW_BOUNDARY, zorder=2)
    for n in (F2, F1, EX, AL):
        d = D[n]
        sol, r = d["sol"], d["redx"]
        if n in FLIPS:
            ax["BR"].fill_between(sol.X, sol.cos_beta_min, sol.cos_beta_max, color=col[n], alpha=0.25, lw=0, zorder=2.5)
        ax["BR"].plot(sol.X, sol.cos_beta_mean, color=col[n], lw=runs.LW_MASTER, zorder=3)
        ax["BR"].plot(r["X"], r["cosbeta"], color="black", lw=runs.LW_REDUCED, ls=dash, zorder=5)
    for n in runs.UNLOCKED:
        d = D[n]
        runs.draw_initial(ax["BR"], d["sol"].X[0], d["sol"].cos_beta[0], col[n])
        runs.draw_star(ax["BR"], d["star"]["X"], d["star"]["cos_beta"], col[n])
    ax["BR"].set_xlim(0.0, 0.0145)
    ax["BR"].set_ylim(-1.0, 1.0)
    runs.plain_ticks(ax["BR"].xaxis, [0, 0.004, 0.008, 0.012], "{:.3f}")
    runs.plain_ticks(ax["BR"].yaxis, [-1, -0.5, 0, 0.5, 1])
    ax["BR"].set_xlabel(r"$X$", labelpad=5.5)
    ax["BR"].set_ylabel(r"$\cos\beta$", labelpad=7.5)
    if args.fast:
        fig.text(0.5, 0.995, "FAST smoke-test run (not the published-quality integration)", ha="center", va="top",
                 fontsize=7, color="red")
    return fig


def output_name(args):
    """``fig5_numerics_unlocked`` for the default options; a suffix marks any other choice."""
    return NAME + ("" if args.convention == "paper" else "__" + args.convention) + ("__fast" if args.fast else "")


def save_data(D, thr, args, regions, outdir):
    doc, arr = {}, {}
    for n in runs.UNLOCKED:
        d = D[n]
        key = n.replace("-", "_")
        sol, r = d["sol"], d["redx"]
        for name, val, text in (
                ("t", sol.t, "time [M_0]"), ("X", sol.X, "cloud mass fraction M_c/M"),
                ("cos_beta", sol.cos_beta_mean, "cos(beta), nutation average since the previous sample (the plotted line)"),
                ("cos_beta_min", sol.cos_beta_min, "lower edge of the nutation band since the previous sample"),
                ("cos_beta_max", sol.cos_beta_max, "upper edge of the nutation band since the previous sample"),
                ("cos_beta_sample", sol.cos_beta, "cos(beta) at the sample time"),
                ("M", sol.M, "BH mass [M_0]"), ("atilde", sol.atilde, "dimensionless BH spin"),
                ("tilt", d["tilt"], "angle between the cloud spin and sgn(m') L_hat_* [rad]")):
            arr[f"{key}__master_{name}"] = val
            doc[f"{key}__master_{name}"] = f"master equations, run '{n}': {text}"
        for name, kk, text in (("t", "t", "time [M_0]"), ("X", "X", "cloud mass fraction"),
                               ("cos_beta", "cosbeta", "cos(beta) from eqn:unlocked-beta-X"),
                               ("M", "M", "BH mass [M_0]"), ("atilde", "atilde", "BH spin")):
            arr[f"{key}__reduced_{name}"] = r[kk]
            doc[f"{key}__reduced_{name}"] = f"single-state reduction of Sec. 4.2, run '{n}': {text}"
        st = d["star"]
        arr[f"{key}__predicted_endpoint"] = np.array([st["X"], st["cos_beta"], st["M"], st["atilde"]])
        doc[f"{key}__predicted_endpoint"] = f"star: (X_f, cos beta_f, M_f/M_0, atilde_f); {st['how']}"
        arr[f"{key}__T_abs0"] = np.array(d["T"])
        doc[f"{key}__T_abs0"] = "T_abs,0 [M_0] (eqn:T_abs, Leaver): unit of the time axis"
        q, a = runs.orbit(n, args.convention)
        arr[f"{key}__q_a"] = np.array([q, a])
        doc[f"{key}__q_a"] = "(q, a/M_0) integrated"
    arr["region_X"] = regions["X"]
    doc["region_X"] = "X_0 grid of the outcome regions (bottom-right panel)"
    for key in ("up", "lo"):
        f = regions[key]
        arr[f"region_{key}_cos_beta"] = f["c"]
        arr[f"region_{key}_outcome"] = f["outcome"].astype(np.int8)
        doc[f"region_{key}_cos_beta"] = f"cos(beta_0) grid of the half plane '{key}'"
        doc[f"region_{key}_outcome"] = "outcome code of gravatom.unlocked: 0 alignment, 1 anti-alignment, 2 exhaustion, 3 undetermined"
    for sign, nm in ((+1, "upper"), (-1, "lower")):
        xb, cb = regions["boundary"][sign]
        arr[f"boundary_{nm}"] = np.column_stack([xb, cb])
        doc[f"boundary_{nm}"] = f"black curve (X_0, cos beta_0): X_f = 0 on the J - L_* branch for m' = {sign:+d}"
    if style is not None:
        return style.save_npz(outdir, output_name(args), doc, **arr)
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, output_name(args) + ".npz")
    np.savez_compressed(p, README=np.array("\n".join(f"{k}: {v}" for k, v in doc.items())), **arr)
    return p


# ---------------------------------------------------------------------------
# measurements
# ---------------------------------------------------------------------------
def flip_time(sol, T):
    """Time (units of T_abs,0) at which the nutation-averaged cos(beta) changes sign after the approach to -1.

    ``cos_beta_mean[k]`` is the average over ``(t[k-1], t[k])``: it is attributed here to the midpoint of
    that interval (attributing it to ``t[k]`` would delay the crossing by half an output step, 0.01 T_abs,0)."""
    m = sol.cos_beta_mean
    i0 = max(int(np.argmin(m)), 1)
    tm = 0.5 * (sol.t[i0 - 1:-1] + sol.t[i0:])
    return runs.crossing(tm / T, m[i0:], 0.0)


def relaxed_endpoint(sol, thr, mu):
    """``(X, atilde)`` once an aligned run has relaxed onto the |211> threshold.

    The runs stop when ``sin(beta) < 1e-6``, which can be before the BH has reached the threshold: the cloud,
    then in |211> along the common axis, keeps being absorbed until ``Gamma_211 = 0``, at fixed ``M + M_c``
    and ``S + M_c/mu`` (eqn:master-Mdot, eqn:master-Sdot with ``m_a = 1``).  ``thr(alpha)``: threshold spin."""
    from scipy.optimize import brentq
    M, S = float(sol.M[-1]), float(sol.S[-1])
    Mc = float(sol.X[-1]) * M
    Mt, Jz = M + Mc, S + Mc / mu
    if float(thr(mu * M)) * M * M <= S:                    # already on (or above) the threshold
        return Mc / M, S / (M * M)
    Mf = brentq(lambda m: float(thr(mu * m)) * m * m + (Mt - m) / mu - Jz, M, Mt, xtol=1e-15, rtol=1e-15)
    return (Mt - Mf) / Mf, float(thr(mu * Mf))


def tilt_growth(d, lo=0.004, hi=0.15):
    """Least-squares e-folding time of the cloud-orbit tilt while it grows from ``lo`` to ``hi`` rad
    (after the closest approach to anti-alignment), in units of T_abs,0, with eqn:T_flip
    evaluated at the middle of the fit window (instantaneous S_c, L_* and T_abs)."""
    sol, T, tilt = d["sol"], d["T"], d["tilt"]
    i0 = int(np.argmin(sol.cos_beta_mean))
    tf = flip_time(sol, T)
    sel = (np.arange(len(tilt)) >= i0) & (tilt > lo) & (tilt < hi) & (sol.t / T < tf)
    if sel.sum() < 3:                                    # no growth phase (e.g. the seed was damped numerically)
        nan = float("nan")
        return dict(T_measured=nan, T_flip=nan, window=(nan, nan), n=int(sel.sum()), resid=nan, seed=nan, Sc_over_L=nan)
    t, y = sol.t[sel] / T, np.log(tilt[sel])
    slope, icpt = np.polyfit(t, y, 1)
    resid = float(np.sqrt(np.mean((y - (slope * t + icpt)) ** 2)))
    im = np.where(sel)[0][sel.sum() // 2]
    un = d["model"]
    Sc = float(sol.Sc_norm[im])
    T_abs = float(un.T_abs(sol.X[im], sol.S[im]))
    from gravatom.unlocked import T_flip
    Tf = float(T_flip(Sc, float(sol.L_star[im]), T_abs)) / T
    return dict(T_measured=1.0 / slope, T_flip=Tf, window=(float(t[0]), float(t[-1])), n=int(sel.sum()), resid=resid,
                seed=float(np.exp(icpt)), Sc_over_L=Sc / float(sol.L_star[im]))


def deviation(d, t_max=None):
    """Max |X - X_red|/X_0 and max |<cos b> - cos b_red| at equal times (optionally only for t < t_max)."""
    sol, r = d["sol"], d["redx"]
    sel = np.ones(len(sol.t), bool) if t_max is None else (sol.t <= t_max)
    sel[0] = True
    t = sol.t[sel]
    Xr = np.interp(t, r["t"], r["X"])
    cr = np.interp(t, r["t"], r["cosbeta"])
    return (float(np.max(np.abs(sol.X[sel] - Xr)) / sol.X[0]), float(np.max(np.abs(sol.cos_beta_mean[sel] - cr))))


def implied_q(a):
    """The mass ratio that reproduces each of three stars of the published figure at the
    semi-major axis ``a`` (a check of the orbit; not used for the runs).  These stars
    depend on the orbit through ``L_*`` only, which at fixed ``a`` is a function of ``q``:
    ``cos(beta_f)`` of the exhaustion star (endpoint of the reduced equations), ``X_f``
    of the star of orbit flip #1 (``J - L_*`` branch) and ``atilde_f`` of the star of
    orbit flip #2 (``S_f = J - L_*``)."""
    from scipy.optimize import brentq
    out = {}

    def star(n, q):
        red = runs.reduced_unlocked(n, q=q, a=a) if n == EX else None
        un = red.model if red is not None else runs.unlocked_model(n, q=q, a=a)
        if n == EX:
            return float(red.cosbeta[-1])
        if n == F1:
            return float(un.final_state().X_f_align)
        L = un.L_phys
        return float((un.J_over_L * L - L) / (1.0 + un.X0) ** 2)
    for n, key in ((EX, "cos_beta"), (F1, "X"), (F2, "atilde")):
        target = PAPER[n]["star"][key]
        out[n] = brentq(lambda q: star(n, q) - target, 0.00160, 0.00185, xtol=1e-9)
    return out


# ---------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------
def gates(D, thr, args, regions, robust=None):
    ck = Checker("Fig. 5 (fig:numerics-unlocked) -- unlocked regime: master equations vs Sec. 4"
                 + ("   [FAST smoke test]" if args.fast else ""))
    loose = 300.0 if args.fast else 1.0

    # ---- A. quality ---------------------------------------------------------------------
    for n in runs.UNLOCKED:
        sol = D[n]["sol"]
        c = runs.conservation(sol)
        tol = 1e-5 if n in FLIPS else 1e-8
        ck.true(f"{n}: conservation of M+M_c, |J|, K (max over all steps)", max(c.values()) < tol * loose, kind="NUM ",
                note=f"dM = {c['M_tot']:.1e}, dJ = {c['J']:.1e}, dK = {c['K']:.1e}; {sol.info['n_steps']} steps, "
                     f"rtol = {sol.info['rtol']:.0e}, frame = {sol.info['frame']}, "
                     f"{sol.info.get('cpu_seconds', float('nan')):.0f} s CPU")
        empty = [sol.index(1, 0, 0), sol.index(2, 0, 0)]
        ck.true(f"{n}: Sec. 5.1, |100> and |200> stay empty (parity)", float(np.max(sol.pop_bh[:, empty])) == 0.0,
                kind="NUM ")
    ck.num("initial spin = |211> threshold at alpha = 0.08 (published bottom-left panel)", D[AL]["sol"].atilde[0],
           PRINTED["atilde0"], atol=1.5e-5, rtol=0)

    # ---- B0. where the runs start in the map of Sec. 4.3 --------------------------------------
    expect = {AL: "alignment", EX: "exhaustion", F1: "undetermined", F2: "exhaustion"}
    got = {n: runs.predicted_final_state(n, args.convention, reduced=D[n]["red"])["outcome"] for n in runs.UNLOCKED}
    ck.true("Sec. 4.3 classification of the four initial states (caption: flip #1 'starts in the gray zone')",
            got == expect, kind="NUM ", note=", ".join(f"{runs.RUNS[n]['label']}: {got[n]}" for n in runs.UNLOCKED)
                                             + " (with the L_* and Leaver spectrum of each run)")

    # ---- B. the two regular runs -----------------------------------------------------------
    for n in (AL, EX):
        d = D[n]
        sol, T = d["sol"], d["T"]
        dX, dc = deviation(d)
        ck.true(f"{n}: Sec. 5.3, 'the numerical solutions closely follow the predictions of Sec. 4.2'",
                dX < 0.05 and dc < 0.08, kind="NUM ",
                note=f"max |X - X_red|/X_0 = {dX:.4f}, max |<cos b> - cos b_red| = {dc:.4f} over the whole run")
        Xf = sol.X[-1]
        frac = (sol.X - Xf) / (sol.X[0] - Xf)
        t_e, t_99 = runs.crossing(sol.t, frac, math.exp(-1.0)) / T, runs.crossing(sol.t, frac, 0.01) / T
        ck.true(f"{n}: Sec. 5.3, final state reached 'on a timescale of order O(T_abs,0)'",
                0.1 < t_e < 3.0 and 0.5 < t_99 < 10.0, kind="NUM ",
                note=f"X - X_f falls to 1/e at t = {t_e:.2f} T_abs,0 and to 1% at {t_99:.2f} T_abs,0 "
                     f"(T_abs,0 = {T:.4g} M_0)")
        w = (sol.cos_beta_max - sol.cos_beta_min)
        ck.true(f"{n}: Sec. 5.3, the initial transient is 'not visible' (nutation of cos beta)",
                w.max() < (0.05 if args.fast else 0.02),
                kind="NUM ", note=f"largest nutation range of cos(beta) = {w.max():.4f}; cloud-orbit tilt <= "
                                   f"{d['tilt'].max():.1e} rad")
    d = D[AL]
    f = runs.final_state(d["sol"])
    ck.num(f"{AL}: X_f = eqn:Xf-locked with eqn:J-unlocked (J - L_* branch)", f["X_f"], d["star"]["X"], atol=2e-6 * loose,
           rtol=0)
    ck.true(f"{AL}: ends aligned, on the threshold", f["cos_beta_f"] > 1 - 1e-6 and abs(d["gap"][-1]) < 2e-5 * loose,
            kind="NUM ", note=f"cos(beta_f) = {f['cos_beta_f']:.8f}, threshold gap = {d['gap'][-1]:.1e}")
    d = D[EX]
    sol, un = d["sol"], d["model"]
    f = runs.final_state(sol)
    L, J = un.L_phys, un.J_over_L * un.L_phys
    Sf = sol.S[-1]
    ck.num(f"{EX}: cos(beta_f) = eqn:unlocked-exhausted-endpoint with the S_f of the run", f["cos_beta_f"],
           (J * J - Sf * Sf - L * L) / (2 * Sf * L), atol=2e-6 * loose, rtol=0)
    ck.true(f"{EX}: predicted final obliquity (endpoint of the reduced equations) vs master",
            abs(f["cos_beta_f"] - d["star"]["cos_beta"]) < 0.1, kind="NUM ",
            note=f"master {f['cos_beta_f']:.4f}, reduced {d['star']['cos_beta']:.4f}; ill-conditioned: "
                 f"d cos(beta_f)/d ln S_f = {-(J * J - L * L + Sf * Sf) / (2 * Sf * L):.1f}, "
                 f"S_f differs by {sol.atilde[-1] / d['star']['atilde'] - 1:+.2e}")
    # the endpoint through independent routes: orbit-frame formulation, tighter tolerance
    Vx = d["variants"]
    fo, ft, fg = (runs.final_state(Vx[t])["cos_beta_f"] for t in ("orbit-frame", "rtol1e-11", "no-geodetic"))
    ck.num(f"{EX}: cos(beta_f), inertial formulation = orbit-frame formulation (eqn:master-cprime)", f["cos_beta_f"], fo,
           atol=2e-6 * loose, rtol=0)
    ck.num(f"{EX}: cos(beta_f), rtol = {sol.info['rtol']:.0e} = rtol = 1e-11", f["cos_beta_f"], ft, atol=2e-6 * loose,
           rtol=0)
    so = Vx["orbit-frame"]
    tc_i = runs.crossing(sol.t / d["T"], sol.cos_beta_mean, PAPER[EX]["c_level"])
    tc_o = runs.crossing(so.t / d["T"], so.cos_beta_mean, PAPER[EX]["c_level"])
    ck.num(f"{EX}: time at which <cos beta> = {PAPER[EX]['c_level']}, inertial = orbit-frame formulation [T_abs,0]",
           tc_i, tc_o, rtol=1e-5 * loose)
    q_run, a_run = runs.orbit(EX, args.convention)
    geo = runs.initial_columns(EX, q_run, a_run)["geodetic_ratio"]
    ck.true(f"{EX}: with gamma_dS = 0 the run ends on the endpoint of the reduced equations of Sec. 4.2",
            abs(fg - d["star"]["cos_beta"]) < 0.2 * abs(f["cos_beta_f"] - d["star"]["cos_beta"]), kind="NUM ",
            note=f"master with gamma_dS = 0: {fg:.4f}; reduced: {d['star']['cos_beta']:.4f}; master: {f['cos_beta_f']:.4f}; "
                 f"gamma_dS S_0 T_lt,0 = {geo:.3f}")
    Sc0 = un.Sc0
    Ta = float(un.T_align()) / d["T"]
    ck.true(f"{EX}: Sec. 5.3, S_c,0 < L_* < S_0 + S_c,0, hence T_align < 0 (eqn:Talign-unlocked)",
            Sc0 < L < un.S0 + Sc0 and Ta < 0, kind="NUM ",
            note=f"S_c,0/L_* = {Sc0 / L:.3f}, (S_0 + S_c,0)/L_* = {(un.S0 + Sc0) / L:.2f}, T_align = {Ta:.2f} T_abs,0")
    ck.true(f"{EX}: ... 'the system must move away from anti-alignment'",
            bool(np.all(np.diff(sol.cos_beta_mean[sol.t > 0.05 * d['T']]) > -1e-6)) and f["cos_beta_f"] > -0.5,
            kind="NUM ", note=f"<cos beta> grows monotonically from {sol.cos_beta[0]:.2f} to {f['cos_beta_f']:.4f}")

    # ---- C. the orbit flips -----------------------------------------------------------------
    tflip = {}
    for n in FLIPS:
        d = D[n]
        sol, un, T = d["sol"], d["model"], d["T"]
        f = runs.final_state(sol)
        Sc0, L = un.Sc0, un.L_phys
        Ta = float(un.T_align()) / T
        ck.true(f"{n}: Sec. 5.3, S_c,0 > L_*, hence T_align > 0 and the system first moves towards anti-alignment",
                Sc0 > L and Ta > 0, kind="NUM ", note=f"S_c,0/L_* = {Sc0 / L:.3f}, T_align = {Ta:.2f} T_abs,0")
        i0 = int(np.argmin(sol.cos_beta_mean))
        g = tilt_growth(d)
        i_dev = np.where((np.arange(len(sol.t)) > i0) & (d["tilt"] > 0.03))[0][0]
        dX, dc = deviation(d, t_max=sol.t[i_dev])
        ck.true(f"{n}: Sec. 5.3, 'initially approach anti-alignment while accurately tracking' Sec. 4.2",
                sol.cos_beta_mean[i0] < -0.999 and dX < 0.01 and dc < 0.02, kind="NUM ",
                note=f"min <cos beta> = {sol.cos_beta_mean[i0]:.6f} at t = {sol.t[i0] / T:.2f} T_abs,0; up to "
                     f"t = {sol.t[i_dev] / T:.2f} T_abs,0 (cloud-orbit tilt < 0.03 rad): max |X - X_red|/X_0 = {dX:.4f}, "
                     f"max |<cos b> - cos b_red| = {dc:.4f}")
        ck.num(f"{n}: the single-state reduction ends on the J + L_* branch of eqn:branches (X_f of eqn:Xf-locked)",
               d["redx"]["X"][-1], float(un.final_state().X_f_JpL), rtol=2e-4)
        tf = flip_time(sol, T)
        tflip[n] = tf
        after = (sol.t / T > tf) & (sol.t / T < tf + 1.0)
        ck.true(f"{n}: Sec. 5.3, 'instability which induces cos(beta) to change sign and begin rapid and violent "
                "oscillations'", np.isfinite(tf) and (sol.cos_beta_max - sol.cos_beta_min)[after].max() > 0.3,
                kind="NUM ", note=f"<cos beta> changes sign at t = {tf:.2f} T_abs,0; nutation range of cos(beta) up to "
                                   f"{(sol.cos_beta_max - sol.cos_beta_min)[after].max():.2f}")
        ck.true(f"{n}: the cloud-orbit tilt grows exponentially before the flip", g["resid"] < 0.1 and g["n"] > 20,
                kind="NUM ", note=f"fit of ln(tilt) for {g['window'][0]:.1f} < t/T_abs,0 < {g['window'][1]:.1f} "
                                   f"({g['n']} samples, rms residual {g['resid']:.3f}); extrapolated seed at t = 0: "
                                   f"{g['seed']:.1e} rad")
        ck.num(f"{n}: measured e-folding time of the tilt vs eqn:T_flip = (S_c - L_*)/L_* T_abs "
               f"[units of T_abs,0; S_c/L_* = {g['Sc_over_L']:.3f}]", g["T_measured"], g["T_flip"], rtol=0.03)
        ck.true(f"{n}: Sec. 5.3, 'The system then quickly reaches spin alignment (cos beta = 1)'",
                f["cos_beta_f"] > 1 - 2e-5 and runs.crossing(sol.t / T, sol.cos_beta_mean, 0.99, which=0) - tf < 6.0,
                kind="NUM ", note=f"cos(beta_f) = {f['cos_beta_f']:.7f}; <cos beta> > 0.99 from "
                                   f"{runs.crossing(sol.t / T, sol.cos_beta_mean, 0.99) - tf:.1f} T_abs,0 after the flip")
    d = D[F1]
    f = runs.final_state(d["sol"])
    ck.true(f"{F1}: Sec. 5.3, the cloud decays 'partially (X_f > 0)'", f["X_f"] > 0.1 * d["sol"].X[0], kind="NUM ",
            note=f"X_f = {f['X_f']:.6f}")
    ck.num(f"{F1}: X_f = eqn:Xf-locked on the J - L_* branch (the star, conditional on alignment)", f["X_f"],
           d["star"]["X"], atol=2e-5 * loose, rtol=0,
           note=f"run stopped at sin(beta) < 1e-6 with threshold gap {d['gap'][-1]:.1e}")
    d = D[F2]
    f = runs.final_state(d["sol"])
    ck.true(f"{F2}: Sec. 5.3, the cloud decays 'completely (X_f = 0)'", f["X_f"] < 1e-5 * d["sol"].X[0] * loose,
            kind="NUM ", note=f"X = {f['X_f']:.1e} at t = {f['t_end'] / d['T']:.0f} T_abs,0")
    ck.num(f"{F2}: final spin = (J - L_*)/M_f^2 (exhausted and aligned; the star)", f["atilde_f"], d["star"]["atilde"],
           atol=2e-5 * loose, rtol=0)

    # ---- D. published figure -----------------------------------------------------------------
    paper = args.convention == "paper"          # the runs of the paper; "printed": the rounded (q, a) of Table 1
    ttol = 0.05 if args.fast else TOL["time"]   # the coarse output grid of --fast limits the time interpolation
    other = []                                  # found [published], for the landmarks that depend on the orbit

    def landmark(label, value, target, atol=0.0, rtol=0.0, note="", fmt="{:.6g}"):
        """A landmark of the published figure that depends on the orbit: a regular check for the runs of the
        paper; listed in a [NOTE] for the rounded (q, a) of Table 1, which are not the published runs."""
        if paper:
            return ck.num(label, value, target, atol=atol, rtol=rtol, note=note)
        other.append(f"{label}: {fmt.format(value)} [{fmt.format(target)}]")

    # (i) the alignment run, and the background (which does not depend on the orbit of the runs)
    for n in (AL,):
        d, P = D[n], PAPER[n]
        sol, T = d["sol"], d["T"]
        tX = runs.crossing(sol.t / T, sol.X, P["X_level"])
        tc = runs.crossing(sol.t / T, sol.cos_beta, P["c_level"])      # instantaneous, as the published line
        if paper:
            ck.true(f"{n}: published times at which X = {P['X_level']} and cos(beta) = {P['c_level']} "
                    "[time unit T_abs,0 = 1/|Gamma_210|, Leaver]",
                    abs(tX / P["t_X"] - 1) < ttol and abs(tc / P["t_c"] - 1) < ttol, kind="NUM ",
                    note=f"ours/published - 1 = {tX / P['t_X'] - 1:+.1e}, {tc / P['t_c'] - 1:+.1e}")
        else:
            other += [f"{n}, t(X = {P['X_level']}): {tX:.4f} [{P['t_X']:.4f}]",
                      f"{n}, t(cos beta = {P['c_level']}): {tc:.4f} [{P['t_c']:.4f}]"]
    f = runs.final_state(D[AL]["sol"])
    Xr, ar = relaxed_endpoint(D[AL]["sol"], thr, D[AL]["model"].alpha0)
    landmark(f"{AL}: published endpoint X_f = X of the run once relaxed onto the threshold (the run stops at alignment, "
             f"atilde {D[AL]['gap'][-1]:.1e} below it, with X = {f['X_f']:.7f})", Xr, PAPER[AL]["master_end"]["X"],
             atol=TOL["end"] * loose)
    Bd = PRINTED["boundary"]
    for sign, key in ((+1, "upper_X_at_cos0"), (-1, "lower_X_at_cos_m1")):
        xb, cb = regions["boundary"][sign]
        val = float(np.interp(0.0, cb[::-1], xb[::-1])) if sign > 0 else float(np.interp(-1.0, cb, xb))
        ck.num(f"published black curve ({'upper' if sign > 0 else 'lower'} half), X at cos(beta) = "
               f"{'0' if sign > 0 else '-1'}: eqn:Xf-locked = 0 with eqn:J-unlocked, alpha_0 = 0.08, S_0/L_* = "
               f"{PRINTED['S0_over_L']}", val, Bd[key], atol=2e-5, rtol=0)
    xb, cb = regions["boundary"][-1]
    ck.num("published black curve (lower half), cos(beta) at X = 0.0145", float(cb[-1]), Bd["lower_cos_at_X0145"],
           atol=1e-3, rtol=0)
    up = regions["up"]
    edge = []
    for x in PRINTED["blue_edge"]["X"]:
        j = int(np.argmin(np.abs(regions["X"] - x)))
        ok = up["outcome"][:, j] == 0
        edge.append(up["c"][ok].min() if ok.any() else np.nan)
    ck.num("published lower edge of the blue (alignment) region at X = 0.006, 0.010, 0.0145 (worst case)",
           1.0 + float(np.max(np.abs(np.array(edge) - PRINTED["blue_edge"]["cos"]))), 1.0,
           atol=0.03 if args.fast else 0.012, rtol=0,
           note="ours " + ", ".join(f"{e:.3f}" for e in edge) + "; published "
                + ", ".join(f"{e:.3f}" for e in PRINTED["blue_edge"]["cos"]) + " (read off the filled polygon)")
    S0L = [D[n]["model"].S0 / D[n]["model"].L_phys for n in runs.UNLOCKED]
    ck.note(f"the background is drawn for S_0/L_* = {PRINTED['S0_over_L']} (Sec. 5.1); the integrated runs have",
            "S_0/L_* = " + ", ".join(f"{x:.2f}" for x in S0L) + " (L_* ~ (1+X_0)^(3/2))")

    # (ii) quantities fixed by L_* alone: they identify the orbit of the published runs
    q_run, a_run = runs.orbit(F2, args.convention)
    q_rec, a_rec = runs.orbit(F2, "paper")
    mine = {EX: D[EX]["star"]["cos_beta"], F1: D[F1]["star"]["X"], F2: D[F2]["star"]["atilde"]}
    theirs = {EX: PAPER[EX]["star"]["cos_beta"], F1: PAPER[F1]["star"]["X"], F2: PAPER[F2]["star"]["atilde"]}
    tols = {EX: TOL["star"], F1: TOL["star"], F2: TOL["star"]}
    names = {EX: "cos(beta_f) of the exhaustion star", F1: "X_f of the flip #1 star", F2: "atilde_f of the flip #2 star"}
    if paper:
        ck.true(f"published stars (functions of L_* only) reproduced with the orbit of the recipe (q = {q_run:.6f}, "
                f"a/M_0 = {a_run:.2f})", all(abs(mine[n] - theirs[n]) < tols[n] for n in mine), kind="NUM ",
                note=", ".join(f"{names[n]} {mine[n]:.8g} [{theirs[n]:.8g}]" for n in mine) + " [published]")
    else:
        other += [f"{names[n]}: {mine[n]:.6g} [{theirs[n]:.6g}]" for n in mine]
    endX = {n: (D[n]["redx"]["X"][-1], PAPER[n]["reduced_end_X"]) for n in FLIPS}
    if paper:
        ck.true("published end of the dashed curves of the flip runs (J + L_* branch) reproduced with the orbit of the "
                "recipe", all(abs(a - b) < TOL["star"] for a, b in endX.values()), kind="NUM ",
                note=", ".join(f"X = {a:.9f} [{b:.9f}]" for a, b in endX.values()))
    else:
        other += [f"end of the dashed curve of {runs.RUNS[n]['label']}, X: {a:.6f} [{b:.6f}]" for n, (a, b) in endX.items()]
    if not args.fast:
        iq = implied_q(a_rec)
        vals = np.array(list(iq.values()))
        ck.true(f"each of the three stars fixes L_* (through q at a/M_0 = {a_rec:.2f}), and the three values coincide",
                vals.max() / vals.min() - 1 < 1e-3, kind="NUM ",
                note="q = " + ", ".join(f"{v:.7f}" for v in vals) + " (exhaustion, flip #1, flip #2)")
        ck.val("... that mass ratio rounds to the q of Table 1 / Sec. 5.1 ('q ~ 0.0017')", vals.mean(), PRINTED["q"])
        ck.num("... and it is the mass ratio of the recipe, S_c,0 = 2 L_* at X_0 = 0.006: the stars of the published "
               "figure give the L_* of the recipe", vals.mean(), q_rec, rtol=1e-3,
               note=f"L_* = S_c,0/2 = {0.006 / 0.08 / 2:.4f} M_0^2 for the run with X_0 = 0.006"
                    + ("" if paper else f"; the rounded (q, a) = ({q_run}, {a_run:.0f}) integrated here have an L_* "
                                        f"smaller by {1 - q_run / vals.mean() * (a_run / a_rec) ** 0.5:.1%}"))

    # (iii) the master runs themselves
    f1, f2, fe = (runs.final_state(D[n]["sol"]) for n in (F1, F2, EX))
    d, P = D[EX], PAPER[EX]
    tX = runs.crossing(d["sol"].t / d["T"], d["sol"].X, P["X_level"])
    tc = runs.crossing(d["sol"].t / d["T"], d["sol"].cos_beta, P["c_level"])      # instantaneous, as the published line
    if paper:
        ck.true(f"{EX}: published times at which X = {P['X_level']} and cos(beta) = {P['c_level']}",
                abs(tX / P["t_X"] - 1) < ttol and abs(tc / P["t_c"] - 1) < ttol, kind="NUM ",
                note=f"ours/published - 1 = {tX / P['t_X'] - 1:+.1e}, {tc / P['t_c'] - 1:+.1e}")
        ck.val(f"{EX}: cos(beta_f) of the run, as quoted in Table 1", fe["cos_beta_f"],
               PRINTED["table_cos_beta_f_exhaustion"])
        # this endpoint is gated in section B through independent routes (two formulations, two tolerances,
        # conservation of J); the note records why it is far from the star, and how sensitive it is
        Vx = D[EX]["variants"]
        fg = runs.final_state(Vx["no-geodetic"])["cos_beta_f"]
        geo = runs.initial_columns(EX, q_run, a_run)["geodetic_ratio"]
        ck.note("Fig. 5, exhaustion run (orange): distance of the master curve from the single-state reduction",
                f"the run ends at cos(beta_f) = {fe['cos_beta_f']:.4f} [published {P['master_end']['cos_beta']:.4f}], the "
                f"single-state reduction (star) at {D[EX]['star']['cos_beta']:.4f}. This endpoint is fragile: gamma_dS S_0 "
                f"T_lt,0 = {geo:.3f}, i.e. the geodetic precession of the orbit about the BH spin is nearly as fast as the "
                f"Lense-Thirring precession of the cloud (with gamma_dS = 0 the run ends at {fg:.4f}, next to the star), "
                "and the distance from the reduction depends on sub-per-cent details of the orbit and of the hyperfine "
                "splitting (figures/table1_runs.py --scan: d cos(beta_f)/d ln a ~ 2.5)")
    else:
        other += [f"{EX}, t(X = {P['X_level']}): {tX:.4f} [{P['t_X']:.4f}]",
                  f"{EX}, t(cos beta = {P['c_level']}): {tc:.4f} [{P['t_c']:.4f}]"]
    landmark(f"{EX}: published master endpoint cos(beta_f)", fe["cos_beta_f"], PAPER[EX]["master_end"]["cos_beta"],
             atol=TOL["end"] * loose)
    landmark(f"{EX}: published final spin atilde_f", fe["atilde_f"], PAPER[EX]["master_end"]["atilde"],
             atol=TOL["end"] * loose)
    Xr, ar = relaxed_endpoint(D[F1]["sol"], thr, D[F1]["model"].alpha0)
    stop = (f"the run stops at alignment, atilde {D[F1]['gap'][-1]:.1e} below the threshold, with X = {f1['X_f']:.7f}, "
            f"atilde = {f1['atilde_f']:.6f}; the published run continues to 100 T_abs,0")
    landmark(f"{F1}: published master endpoint X_f = X of the run once relaxed onto the threshold", Xr,
             PAPER[F1]["master_end"]["X"], atol=TOL["end"] * loose, note=stop)
    landmark(f"{F1}: published final spin atilde_f = threshold spin of the relaxed run", ar,
             PAPER[F1]["master_end"]["atilde"], atol=TOL["end"] * loose)
    landmark(f"{F2}: published final spin atilde_f", f2["atilde_f"], PAPER[F2]["master_end"]["atilde"],
             atol=TOL["end"] * loose)
    for n in FLIPS:
        landmark(f"{n}: published flip time (sign change of the plotted cos beta) [T_abs,0]", tflip[n],
                 PAPER[n]["t_flip"], atol=0.3 if args.fast else TOL["t_flip"],
                 note=f"difference {tflip[n] - PAPER[n]['t_flip']:+.4f} T_abs,0 = {tflip[n] / PAPER[n]['t_flip'] - 1:+.2%}; "
                      "output step of this run 0.02, of the published one "
                      f"{PAPER[n]['t_flip'] * 8.06e-4:.4f} T_abs,0")
        landmark(f"{n}: published minimum of atilde along the trajectory (reached in the nutation after the flip)",
                 float(D[n]["sol"].atilde.min()), PAPER[n]["atilde_min"], atol=TOL["atilde_min"] * (10 if args.fast else 1))
    if not paper:
        ck.note("landmarks of the published figure that depend on the orbit, with the rounded (q, a/M_0) = "
                f"({q_run}, {a_run:.0f}) of Table 1 [published in brackets]",
                "; ".join(other) + ". These are not the published runs: the recipe gives q = "
                f"{q_rec:.6f}, a/M_0 = {a_rec:.2f}, i.e. an L_* larger by "
                f"{q_rec / q_run * (a_rec / a_run) ** 0.5 - 1:.1%}; the comparison is gated with --convention paper")

    # ---- E. robustness of the flips -------------------------------------------------------------
    if robust is not None:
        for n in FLIPS:
            R = robust[n]
            base = R["rtol1e-10"]
            conv = [R[k]["t_flip"] / base["t_flip"] - 1 for k in ("rtol1e-09", "rtol1e-11")]
            ck.true(f"{n}: flip time converged in the tolerance (a noise seed would move it by T_flip ln 10 = "
                    f"{base['T_measured'] * math.log(10):.1f} T_abs,0 per decade of rtol)",
                    abs(conv[0]) < 0.01 and abs(conv[1]) < 0.002, kind="NUM ",
                    note="t_flip/T_abs,0 = " + ", ".join(f"{R[k]['t_flip']:.3f} (rtol = {k[4:]})"
                                                          for k in ("rtol1e-09", "rtol1e-10", "rtol1e-11")))
            ck.true(f"{n}: flip time independent of the orientation of the fixed axes of the inertial formulation",
                    abs(R["rotated"]["t_flip"] / base["t_flip"] - 1) < 0.005, kind="NUM ",
                    note=f"t_flip = {R['rotated']['t_flip']:.3f} T_abs,0 with axes rotated by the Euler angles (0.7, 1.1, 2.3)")
            keys = ("rtol1e-09", "rtol1e-10", "rtol1e-11", "rotated")
            ck.true(f"{n}: the seed is the same physical cloud-orbit tilt in all these runs",
                    max(R[k]["seed"] for k in keys) / min(R[k]["seed"] for k in keys) < 1.1
                    and max(abs(R[k]["T_measured"] / base["T_measured"] - 1) for k in keys) < 0.005, kind="NUM ",
                    note="tilt extrapolated to t = 0: " + ", ".join(f"{R[k]['seed']:.2e}" for k in keys)
                         + " rad; e-folding time " + ", ".join(f"{R[k]['T_measured']:.3f}" for k in keys) + " T_abs,0")
            Xp = D[n]["star"]["X"]
            good = ("rtol1e-09", "rtol1e-10", "rtol1e-11", "rotated", "seeded")
            ck.true(f"{n}: final state independent of tolerance (<= 1e-9), axes and seed",
                    max(abs(R[k]["X_f"] - Xp) for k in good) < 2.5e-5 and min(R[k]["cos_beta_f"] for k in good) > 1 - 1e-4,
                    kind="NUM ", note="X_f = " + ", ".join(f"{R[k]['X_f']:.6f}" for k in good)
                                       + f" (asymptotic value from conservation laws {Xp:.6f}; the runs stop at sin(beta) < 1e-6)")
            lo = R["rtol1e-07"]
            if n == F1:
                ck.true(f"{n}: at rtol = 1e-7 the explicit integrator damps the seed numerically and the orbit never flips "
                        "(why the runs need rtol <= 1e-9)", not np.isfinite(lo["t_flip"]) and lo["cos_beta_f"] < -0.999,
                        kind="NUM ", note=f"cloud-orbit tilt at t = 5 T_abs,0: {lo['tilt5']:.1e} rad (physical: "
                                           f"{base['tilt5']:.1e}); the run sits on the J + L_* branch at t = {lo['t_end']:.0f} "
                                           f"T_abs,0 with X = {lo['X_f']:.6f}, cos(beta) = {lo['cos_beta_f']:.6f}")
            else:
                ck.true(f"{n}: at rtol = 1e-7 the flip is delayed and angular momentum drifts",
                        lo["t_flip"] > 1.02 * base["t_flip"], kind="NUM ",
                        note=f"t_flip = {lo['t_flip']:.3f} T_abs,0 (converged {base['t_flip']:.3f}); max |dJ|/J = {lo['dJ']:.0e}")
            sd = R["seeded"]
            pred = base["t_flip"] - base["T_measured"] * math.log(sd["seed"] / base["seed"])
            ck.num(f"{n}: with an explicit extra tilt of {sd['delta']:.0e} rad the flip moves to "
                   "t_flip - T_flip ln(seed'/seed) [T_abs,0]", sd["t_flip"], pred, rtol=0.02,
                   note=f"effective seed {base['seed']:.1e} -> {sd['seed']:.1e} rad; flip time {base['t_flip']:.2f} -> "
                        f"{sd['t_flip']:.2f}")
            if "orbit-frame" in R:
                o = R["orbit-frame"]
                ck.true(f"{n}: orbit-frame formulation (eqn:master-cprime) agrees until it stops at the node singularity",
                        o["dev_cos"] < 1e-4 and o["dev_tilt"] < 0.02, kind="NUM ",
                        note=f"stopped at t = {o['t_end']:.2f} T_abs,0 ({o['message']}); up to there max |<cos b> - "
                             f"<cos b>_inertial| = {o['dev_cos']:.1e}, tilt envelope within {o['dev_tilt']:.1%}")
    return ck


def robustness(args, D):
    """Flip time and final state against tolerance, orientation of the fixed axes, an explicit seed,
    and (as far as it can go) the orbit-frame formulation eqn:master-cprime."""
    variants = []
    for n in FLIPS:
        for rtol in (1e-9, 1e-11):
            variants.append(dict(name=n, tag=f"rtol{rtol:.0e}", rtol=rtol))
        variants.append(dict(name=n, tag="rotated", rotation=[0.7, 1.1, 2.3]))
        variants.append(dict(name=n, tag="seeded", seed_tilt=3e-3))
        variants.append(dict(name=n, tag="orbit-frame", frame="orbit", align_stop=None))
        variants.append(dict(name=n, tag="rtol1e-07", rtol=1e-7))
    S = runs.get((), convention=args.convention, fast=args.fast, recompute=args.recompute, jobs=args.jobs,
                 cache=args.cache, force=args.force, variants=variants)
    out = {}
    print("\nRobustness of the orbit flips (convention '%s'):" % args.convention)
    print(f"   {'run':16s} {'variant':12s} {'steps':>10s} {'CPU s':>7s} {'t_flip':>8s} {'X_f':>10s} {'cos b_f':>10s} "
          f"{'T_grow':>7s} {'seed':>8s} {'dJ':>8s}")
    for n in FLIPS:
        out[n] = {}
        T = D[n]["T"]
        sols = {"rtol1e-10": D[n]["sol"]}
        sols.update({tag: S[(n, tag)] for (nn, tag) in S if nn == n})
        for tag in ("rtol1e-07", "rtol1e-09", "rtol1e-10", "rtol1e-11", "rotated", "seeded"):
            sol = sols[tag]
            d = dict(D[n], sol=sol, tilt=tilt_angle(sol))
            g = tilt_growth(d)
            f = runs.final_state(sol)
            out[n][tag] = dict(t_flip=flip_time(sol, T) if sol.cos_beta_mean.max() > 0 else float("nan"),
                               X_f=f["X_f"], cos_beta_f=f["cos_beta_f"],
                               T_measured=g["T_measured"], seed=g["seed"], delta=3e-3, t_end=sol.t[-1] / T,
                               tilt5=float(np.interp(5.0, sol.t / T, d["tilt"])), dJ=sol.info["conservation"]["J"])
            print(f"   {n:16s} {tag:12s} {sol.info['n_steps']:>10d} {sol.info.get('cpu_seconds', float('nan')):7.0f} "
                  f"{out[n][tag]['t_flip']:8.3f} {f['X_f']:10.6f} {f['cos_beta_f']:10.7f} {g['T_measured']:7.3f} "
                  f"{g['seed']:8.1e} {sol.info['conservation']['J']:8.1e}")
        # orbit frame: compare with the inertial run on the common time interval
        so, sb = sols["orbit-frame"], D[n]["sol"]
        k = (so.t > 0) & (so.t <= min(so.t[-1], sb.t[-1]))
        dev_cos = float(np.max(np.abs(so.cos_beta_mean[k] - np.interp(so.t[k], sb.t, sb.cos_beta_mean))))
        to, tb = tilt_angle(so), D[n]["tilt"]
        sel = k & (so.t / T > 0.5 * so.t[-1] / T) & (to > 1e-3)
        dev_tilt = float(np.max(np.abs(np.log(to[sel]) - np.interp(so.t[sel], sb.t, np.log(tb))))) if sel.any() else 0.0
        out[n]["orbit-frame"] = dict(t_end=so.t[-1] / T, message=so.info["message"], dev_cos=dev_cos, dev_tilt=dev_tilt,
                                     X_f=runs.final_state(sb)["X_f"], cos_beta_f=1.0)
        print(f"   {n:16s} {'orbit-frame':12s} {so.info['n_steps']:>10d} {so.info.get('cpu_seconds', float('nan')):7.0f} "
              f"   stopped at t = {so.t[-1] / T:.3f} T_abs,0: {so.info['message']}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    runs.add_arguments(ap)
    ap.add_argument("--robustness", action="store_true",
                    help="also run the flip runs at rtol = 1e-9 and 1e-11, with rotated axes and with an explicit seed "
                         "(12 more integrations, about 30 CPU minutes)")
    ap.add_argument("--region-grid", type=int, default=None, help="grid points per axis of the outcome regions")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args(argv)
    t0 = time.time()
    D, thr = collect(args)
    print(f"convention '{args.convention}' for (q, a):")
    for n in runs.UNLOCKED:
        q, a = runs.orbit(n, args.convention)
        c = runs.initial_columns(n, q, a)
        print(f"   {n:22s} q = {q:.8f}  a/M_0 = {a:.3f}  T_abs,0 = {D[n]['T']:.6g} M_0  S_c,0/L_* = {c['Sc0_over_L']:.4f}  "
              f"T_lt,0/T_tidal,0 = {c['ratio']:.4f}  S_0/L_* = {c['S0_over_L']:.3f}  gamma_dS S_0 T_lt,0 = {c['geodetic_ratio']:.4f}")
        print("   " + runs.summary_line(n, D[n]["sol"]))
    regions = region_fields(n=args.region_grid or (61 if args.fast else 201))
    regions["boundary"] = {s: boundary_curve(s) for s in (+1, -1)}
    fig = make_figure(D, thr, args, regions)
    os.makedirs(args.out, exist_ok=True)
    name = output_name(args)
    paths = []
    for ext in ("pdf", "png"):
        p = os.path.join(args.out, f"{name}.{ext}")
        fig.savefig(p, dpi=args.dpi)
        paths.append(p)
    plt.close(fig)
    paths.append(save_data(D, thr, args, regions, args.out))
    for p in paths:
        print("wrote", p)
    robust = robustness(args, D) if args.robustness else None
    ck = gates(D, thr, args, regions, robust)
    print(f"total time {time.time() - t0:.1f} s")
    return ck.summary()


if __name__ == "__main__":
    raise SystemExit(main())
