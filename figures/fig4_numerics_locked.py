#!/usr/bin/env python3
r"""Fig. 4 (fig:numerics-locked): direct integration of the master equations, locked co-precession.

The three locked runs of Table 1 (tab:runs): ``alpha_0 = 0.2``, ``B_0 = 0.04``,
``T_lt,0/T_tidal,0 = 0.02``, ending in spin alignment, cloud exhaustion and
spin anti-alignment.  Four panels, as in the paper:

  top left      ``X = M_c/M`` against ``t/T_align,0`` (log axis);
  top right     ``cos(beta)`` against ``t/T_align,0``;
  bottom left   trajectory in the ``(M/M_0, atilde)`` plane, with the |211>
                superradiant threshold (dotted), the initial state (circle) and
                the predicted endpoints (stars);
  bottom right  trajectory in the ``(X, cos beta)`` plane over the predicted
                outcome regions of Sec. 3.5 (blue: alignment, orange:
                exhaustion, green: anti-alignment; eqn:spin-alignment and
                eqn:spin-anti-alignment for ``alpha_0 = 0.2``, ``B_0 = 0.04``
                with the analytic threshold, exactly as in Fig. 2).

Solid colour: master equations eqn:master-ca ... eqn:master-varphi
(``gravatom.master``, five states with ``n <= 2``, Leaver spectrum, initial
state eqn:adiabatic-elimination).  Dashed black: the reduced system of
Sec. 3.4 (``gravatom.locked.Locked``) evaluated as stated in Sec. 5.1 (Leaver
decay rates and threshold, analytic eqn:kappa).

Conventions of the figure (each is an option; the gates quantify the alternatives)
----------------------------------------------------------------------------------
* **The runs** (``--convention``, see ``common.runs``): by default ``(q, a)``
  follow from ``B_0 = 0.04`` and ``T_lt,0/T_tidal,0 = 0.02`` with the Leaver
  spectrum, ``B_0`` being built with ``|S_c,0|`` of the initial state;
  ``--convention printed`` takes the rounded ``(q, a)`` of Table 1: these
  are not the published runs, and the landmarks of the published figure that
  depend on the orbit are then reported in a ``[NOTE]`` instead of being gated.
* **Initial state**: ``|211>`` dressed with eqn:adiabatic-elimination in its
  explicit form (``MasterSystem.locked_initial_state(mode="explicit")``).
* **Time unit.**  ``T_align,0`` is eqn:T_align at the initial state,
  ``T_align = (1 + S/S_c)/(1 +- B) T_depl``,
  ``T_depl = m_a/(2 C_1^2) (1 + S_c/S - Omega_z T_lt)^2 T_abs (T_tidal/T_lt)^2``,
  with ``T_abs,0 = 1/|Gamma_210|`` and ``T_lt,0 = 1/(E_211 - E_210)`` from the
  *Leaver* spectrum on the threshold (the analytic eqn:T_lt and
  eqn:T-abs-explicit would change it by a factor 2.2), ``S_c = X_0
  M_0^2/alpha_0``, ``B = (S_0 + S_c)/L_*``, and ``Omega_z`` of
  eqn:Omega-z-locked at ``cos(beta) = +1`` with the upper sign for the runs
  that start at ``cos(beta_0) > 0``, at ``cos(beta) = -1`` with the lower sign
  (``B -> -B``) for the run that starts near anti-alignment
  (``common.runs.T_align0``; the ingredients are printed by this script).
* **Total angular momentum (stars and dashed curves)**, ``--J``.  The runs
  start from eqn:adiabatic-elimination, whose cloud carries an equatorial spin
  ``S_c,x ~ -T_lt tau_y`` (Sec. 3.4).  The conserved ``J = |L_* + S_0 + S_c,0|``
  of the run is therefore not the explicit square root of eqn:J-locked-initial
  (which assumes ``S_c,0`` parallel to ``S_0``); the difference, of relative
  order ``T_lt/T_tidal``, moves the predicted endpoints by up to 13%.  The
  stars, and the dashed curves (which start at ``cos(beta) = 0.840, 0.634,
  -0.914`` rather than ``0.85, 0.65, -0.92``), use the ``J`` of the initial
  state of the run inserted in eqn:cosbeta-reduced as printed (default,
  ``--J seeded``: ``Locked(initial_K="seeded")``).  ``--J printed`` uses
  eqn:J-locked-initial as printed.
* **Energy denominator of |b_2>**, ``--splitting``.  eqn:locked-populations
  assumes ``E_a - E_b2 = 2/T_lt`` (hyperfine splitting linear in ``m``); with
  Leaver's energies ``(E_211 - E_21-1) T_lt/2 = 1.07``.  The dashed curves use
  the Leaver value of ``E_a - E_b2`` in eqn:adiabatic-elimination (default,
  ``--splitting spectrum``); eqn:dotX-reduced as printed (``--splitting
  linear``) runs about 10% faster.

Relation to the published figure
--------------------------------
Landmarks read off the published figure are collected in :data:`PRINTED`.
Endpoints, stars, the left ends of the dashed curves, the threshold and the
region boundaries are reproduced to the accuracy of the read-off.  The
published curves are 1-2% earlier in ``t/T_align,0``: they correspond, like
the printed ``(q, a)`` of Table 1 (``figures/table1_runs.py``), to a hyperfine
splitting ``E_211 - E_210`` about 1.3% larger than the Leaver value used here.

Outputs (``--out``, default ``figures/output/``): ``fig4_numerics_locked.pdf``,
``.png`` and ``.npz`` (the plotted master and reduced curves, documented in
its ``README`` entry).

Run:  python figures/fig4_numerics_locked.py [--fast] [--recompute] [--out DIR] [--jobs N]
                                             [--convention paper|printed] [--J seeded|printed]
                                             [--splitting spectrum|linear]
Exit code 0 iff all gates pass.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import runs  # noqa: E402  (also sets up sys.path for gravatom and checklib)

try:
    from common import style
except Exception:  # pragma: no cover - style.py is optional
    style = None

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from checklib.verify import Checker  # noqa: E402

NAME = "fig4_numerics_locked"

# Geometry of the published figure (PDF points, origin top-left).
PAGE = (484.444, 345.626)
BOXES = {"TL": (35.94, 234.65, 6.21, 139.80), "TR": (244.56, 443.28, 6.21, 139.80),
         "BL": (35.94, 234.66, 182.27, 315.87), "BR": (244.56, 443.29, 182.27, 315.87)}

# ---------------------------------------------------------------------------
# Everything the gates compare against: landmarks read off the published
# Fig. 4 (vector PDF; accuracy ~1e-5 in the plotted quantities).  Update here
# when the figure is revised.
#   runs:      per run, ``tau_*`` are the values of t/T_align,0 at which X(t)
#              crosses ``X_levels`` (master and dashed curves); ``reduced_start``
#              is cos(beta) at the left end of the dashed curve; ``star`` the
#              predicted endpoint; ``master_end`` the end of the solid curve;
#   boundary:  the two boundaries of the outcome regions (bottom-right panel),
#              cos(beta) at the listed X;
#   atilde0:   initial state / threshold at M = M_0 (bottom-left panel);
#   threshold_108: threshold at M = 1.08 M_0 (the orange star).
# ---------------------------------------------------------------------------
PRINTED = {
    "runs": {
        "locked-alignment": dict(
            X_levels=(0.07, 0.05, 0.03), tau_master=(0.06832, 0.28670, 1.11400),
            tau_reduced=(0.06285, 0.29882, 1.22439),
            master_end=dict(X=0.023668, cos_beta=1.0, M=1.05503, atilde=0.71351), star=dict(X=0.023671, cos_beta=1.0),
            atilde_min=0.68495, reduced_start=0.83966, t_last=10 ** 1.2445),
        "locked-exhaustion": dict(
            X_levels=(0.07, 0.04, 0.01), tau_master=(0.02737, 0.12425, 0.45267),
            tau_reduced=(0.02010, 0.12389, 0.49107),
            master_end=dict(X=0.0, cos_beta=0.82920, M=1.08000, atilde=0.72156), star=dict(X=0.0, cos_beta=0.82504),
            atilde_min=0.67972, reduced_start=0.63394, t_last=10 ** 0.6775),
        "locked-anti-alignment": dict(
            X_levels=(0.095, 0.08, 0.07), tau_master=(0.05448, 0.29957, 0.71117),
            tau_reduced=(0.04977, 0.30367, 0.73711),
            master_end=dict(X=0.063190, cos_beta=-1.0, M=1.03462, atilde=0.70386), star=dict(X=0.063190, cos_beta=-1.0),
            atilde_min=0.68629, reduced_start=-0.91359, t_last=10 ** 1.0481),
    },
    "boundary": dict(X=(0.02, 0.06, 0.10), up=(0.91861, 0.80931, 0.74103), lo=(-0.92472, -0.82277, -0.75864)),
    "atilde0": 0.68705,
    "threshold_108": 0.72505,
}
PAPER = PRINTED["runs"]


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def collect(args):
    """Master runs, reduced curves and predicted endpoints of the three runs."""
    from gravatom.locked import ThresholdCurve
    S = runs.get(runs.LOCKED, convention=args.convention, fast=args.fast, recompute=args.recompute,
                 jobs=args.jobs, cache=args.cache, force=args.force)
    sp = runs.spectrum()
    thr = ThresholdCurve(sp, 2, 1, 1, alpha_range=(0.2 * 0.99, 0.2 * 1.10))
    D = {}
    for n in runs.LOCKED:
        sol = S[n]
        T = runs.T_align0(n, args.convention)
        red = runs.reduced_locked(n, args.convention, J=args.J, splitting=args.splitting)
        alt = {
            "linear-splitting": runs.reduced_locked(n, args.convention, J="seeded", splitting="linear"),
            "spectrum-splitting": runs.reduced_locked(n, args.convention, J="seeded", splitting="spectrum"),
            "printed-J": runs.reduced_locked(n, args.convention, J="printed", splitting="spectrum"),
        }
        c_eff, seed = runs.seeded_cos_beta0(n, args.convention)
        lk = runs.locked_model(n, args.convention)
        gap = thr(sol.alpha) - sol.atilde
        D[n] = dict(sol=sol, T=T, red=red, alt=alt, c_eff=c_eff, seed=seed, model=lk, gap=gap,
                    final_seeded=alt["spectrum-splitting"].final, final_printed=alt["printed-J"].final)
    return D, thr


def endpoint_in_mass_spin_plane(d, thr):
    """Predicted endpoint ``(M_f/M_0, atilde_f)``: on the threshold at ``M_f = (1+X_0)/(1+X_f)``."""
    lk, fs = d["model"], d["red"].final
    Mf = (1.0 + lk.X0) / (1.0 + fs.X_f)
    return Mf, float(thr(lk.alpha0 * Mf))


def background(n_x=421):
    """Outcome regions of Sec. 3.5 on the (X_0, cos beta_0) plane for alpha_0 = 0.2, B_0 = 0.04
    (analytic threshold, as in Fig. 2): the two boundary curves eqn:spin-alignment and
    eqn:spin-anti-alignment."""
    from gravatom.locked import locked_final_state, alignment_bounds_printed
    X = np.linspace(0.0, 0.105, n_x)
    res = locked_final_state(0.2, X, 0.0, B0=0.04)                  # Sigma0, Z = S|_{X=0}, 1/L_*  (Detweiler)
    up, lo = alignment_bounds_printed(res.Sigma0, res.Z, res.invL)
    return X, np.clip(up, -1, 1), np.clip(lo, -1, 1)


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------
def make_figure(D, thr, args):
    if style is not None:
        style.setup()
    tints = (style.TINT if style is not None else
             {"align": (0.956, 0.965, 0.980), "anti": (0.969, 0.978, 0.944), "exhaust": (0.993, 0.977, 0.949)})
    fig, ax = runs.four_panel_figure(PAGE, BOXES)
    col = {n: runs.COLORS[runs.RUNS[n]["color"]] for n in runs.LOCKED}

    # --- top panels: time evolution -----------------------------------------
    for n in runs.LOCKED:
        d = D[n]
        sol, red, T = d["sol"], d["red"], d["T"]
        ax["TL"].plot(sol.t[1:] / T, sol.X[1:], color=col[n], lw=runs.LW_MASTER, label=runs.RUNS[n]["label"])
        ax["TR"].plot(sol.t[1:] / T, sol.cos_beta[1:], color=col[n], lw=runs.LW_MASTER)
        k = (red.t > 0) & (red.t <= sol.t[-1])              # the reduced curve is drawn as far as the master one
        ax["TL"].plot(red.t[k] / T, red.X[k], color="black", lw=runs.LW_REDUCED, ls=(0, (6.5, 6.5)), zorder=5)
        ax["TR"].plot(red.t[k] / T, red.cosbeta[k], color="black", lw=runs.LW_REDUCED, ls=(0, (6.5, 6.5)), zorder=5)
    runs.log_time_axis(ax["TL"], 1e-3, 10.0, hide=(10.0,))
    runs.log_time_axis(ax["TR"], 1e-3, 10.0, hide=(1e-3,))
    ax["TL"].set_ylim(0.0, 0.105)
    runs.plain_ticks(ax["TL"].yaxis, [0, 0.02, 0.04, 0.06, 0.08, 0.10], "{:.2f}")
    ax["TR"].set_ylim(-1.0, 1.0)
    runs.plain_ticks(ax["TR"].yaxis, [-1, -0.5, 0, 0.5, 1])
    for k in ("TL", "TR"):
        ax[k].set_xlabel(r"$t/T_{\mathrm{align},0}$", labelpad=5.5)
    ax["TL"].set_ylabel(r"$X$", labelpad=4)
    ax["TR"].set_ylabel(r"$\cos\beta$", labelpad=7.5)
    ax["TL"].legend(loc="lower left", bbox_to_anchor=(0.012, 0.025), handlelength=1.0, handletextpad=0.5,
                    borderpad=0.45, labelspacing=0.42, borderaxespad=0.0)
    ax["TR"].legend([Line2D([], [], color="black", lw=1.2, ls=(0, (2.2, 2.2)))], ["reduced equations"],
                    loc="center left", bbox_to_anchor=(0.012, 0.50), handlelength=1.0, handletextpad=0.5,
                    borderpad=0.45, borderaxespad=0.0)

    # --- bottom left: (M/M_0, atilde) ----------------------------------------
    Mg = np.linspace(0.994, 1.092, 200)
    ax["BL"].plot(Mg, thr(0.2 * Mg), color=(0.5, 0.5, 0.5), lw=runs.LW_THRESHOLD, ls=(0, (1.0, 1.25)), zorder=2)
    for n in runs.LOCKED:
        sol = D[n]["sol"]
        ax["BL"].plot(sol.M, sol.atilde, color=col[n], lw=runs.LW_MASTER, zorder=3)
    for n in runs.LOCKED:
        Mf, af = endpoint_in_mass_spin_plane(D[n], thr)
        runs.draw_star(ax["BL"], Mf, af, col[n])
    runs.draw_initial(ax["BL"], 1.0, float(D["locked-alignment"]["sol"].atilde[0]))
    ax["BL"].set_xlim(0.995, 1.085)
    ax["BL"].set_ylim(0.675, 0.73)
    runs.plain_ticks(ax["BL"].xaxis, [1, 1.02, 1.04, 1.06, 1.08], "{:.2f}")
    ax["BL"].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, pos=None: r"$1$" if abs(v - 1) < 1e-9 else f"${v:.2f}$"))
    runs.plain_ticks(ax["BL"].yaxis, [0.68, 0.69, 0.70, 0.71, 0.72, 0.73], "{:.2f}")
    ax["BL"].set_xlabel(r"$M/M_0$", labelpad=5.5)
    ax["BL"].set_ylabel(r"$\tilde{a}$", labelpad=4)
    handles = [Line2D([], [], color=(0.5, 0.5, 0.5), lw=1.2, ls=(0, (0.7, 0.85))),
               Line2D([], [], marker="o", ms=4.2, mfc="white", mec="black", mew=0.6, ls="none"),
               Line2D([], [], marker="*", ms=8.2, mfc=(0.65, 0.65, 0.65), mec="black", mew=0.35, ls="none")]
    ax["BL"].legend(handles, ["threshold", "initial state", "predicted endpoint"], loc="lower right",
                    bbox_to_anchor=(0.975, 0.04), handlelength=1.0, handletextpad=0.5, borderpad=0.45,
                    labelspacing=0.42, borderaxespad=0.0)

    # --- bottom right: (X, cos beta) with the predicted regions --------------
    Xb, up, lo = background()
    ax["BR"].fill_between(Xb, up, 1.0, color=tints["align"], lw=0, zorder=0)
    ax["BR"].fill_between(Xb, lo, up, color=tints["exhaust"], lw=0, zorder=0)
    ax["BR"].fill_between(Xb, -1.0, lo, color=tints["anti"], lw=0, zorder=0)
    ax["BR"].plot(Xb, up, color="black", lw=runs.LW_BOUNDARY, zorder=2)
    ax["BR"].plot(Xb, lo, color="black", lw=runs.LW_BOUNDARY, zorder=2)
    for n in runs.LOCKED:
        d = D[n]
        sol, red = d["sol"], d["red"]
        ax["BR"].plot(sol.X, sol.cos_beta, color=col[n], lw=runs.LW_MASTER, zorder=3)
        ax["BR"].plot(red.X, red.cosbeta, color="black", lw=runs.LW_REDUCED, ls=(0, (6.5, 6.5)), zorder=5)
    for n in runs.LOCKED:
        d = D[n]
        fs = d["red"].final
        runs.draw_initial(ax["BR"], d["sol"].X[0], d["sol"].cos_beta[0], col[n])
        runs.draw_star(ax["BR"], fs.X_f, fs.cosbeta_f, col[n])
    ax["BR"].set_xlim(0.0, 0.105)
    ax["BR"].set_ylim(-1.0, 1.0)
    runs.plain_ticks(ax["BR"].xaxis, [0, 0.02, 0.04, 0.06, 0.08, 0.10], "{:.2f}")
    runs.plain_ticks(ax["BR"].yaxis, [-1, -0.5, 0, 0.5, 1])
    ax["BR"].set_xlabel(r"$X$", labelpad=5.5)
    ax["BR"].set_ylabel(r"$\cos\beta$", labelpad=7.5)
    if args.fast:
        fig.text(0.5, 0.995, "FAST smoke-test run (not the published-quality integration)", ha="center", va="top",
                 fontsize=7, color="red")
    return fig


def output_name(args):
    """``fig4_numerics_locked`` for the default options; a suffix marks any other choice."""
    name = NAME
    if args.convention != "paper":
        name += "__" + args.convention
    if args.J != "seeded" or args.splitting != "spectrum":
        name += f"__J-{args.J}_splitting-{args.splitting}"
    return name + ("__fast" if args.fast else "")


def save_data(D, thr, args, outdir):
    doc, arr = {}, {}
    for n in runs.LOCKED:
        d = D[n]
        key = n.replace("-", "_")
        sol, red = d["sol"], d["red"]
        for name, val, text in (
                ("t", sol.t, "time [M_0]"), ("X", sol.X, "cloud mass fraction M_c/M"),
                ("cos_beta", sol.cos_beta, "cos of the BH-orbit obliquity"), ("M", sol.M, "BH mass [M_0]"),
                ("atilde", sol.atilde, "dimensionless BH spin"),
                ("gap", d["gap"], "atilde_threshold(alpha) - atilde (Leaver |211> threshold)")):
            arr[f"{key}__master_{name}"] = val
            doc[f"{key}__master_{name}"] = f"master equations, run '{n}': {text}"
        for name, val, text in (
                ("t", red.t, "time [M_0]"), ("X", red.X, "cloud mass fraction"),
                ("cos_beta", red.cosbeta, "cos(beta) from eqn:cosbeta-reduced"), ("M", red.M, "BH mass [M_0]"),
                ("atilde", red.atilde, "BH spin (on the threshold)")):
            arr[f"{key}__reduced_{name}"] = val
            doc[f"{key}__reduced_{name}"] = (f"reduced equations of Sec. 3.4 (J={args.J}, E_a-E_b2: {args.splitting}), "
                                             f"run '{n}': {text}")
        fs = d["red"].final
        Mf, af = endpoint_in_mass_spin_plane(d, thr)
        arr[f"{key}__T_align0"] = np.array(d["T"])
        doc[f"{key}__T_align0"] = "T_align,0 [M_0]: eqn:T_align at the initial state (unit of the time axis)"
        arr[f"{key}__predicted_endpoint"] = np.array([fs.X_f, fs.cosbeta_f, Mf, af])
        doc[f"{key}__predicted_endpoint"] = "star: (X_f, cos beta_f, M_f/M_0, atilde_f) from Sec. 3.5 with the J of the reduced curve"
        q, a = runs.orbit(n, args.convention)
        arr[f"{key}__q_a"] = np.array([q, a])
        doc[f"{key}__q_a"] = "(q, a/M_0) integrated"
    Xb, up, lo = background()
    arr.update(boundary_X=Xb, boundary_alignment=up, boundary_anti_alignment=lo)
    doc.update(boundary_X="X grid of the region boundaries (bottom-right panel)",
               boundary_alignment="eqn:spin-alignment: alignment above this cos(beta) (alpha_0=0.2, B_0=0.04, analytic threshold)",
               boundary_anti_alignment="eqn:spin-anti-alignment: anti-alignment below this cos(beta)")
    Mg = np.linspace(0.994, 1.092, 200)
    arr.update(threshold_M=Mg, threshold_atilde=thr(0.2 * Mg))
    doc.update(threshold_M="BH mass [M_0]", threshold_atilde="Leaver |211> superradiant threshold at alpha = 0.2 M/M_0")
    if style is not None:
        return style.save_npz(outdir, output_name(args), doc, **arr)
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, output_name(args) + ".npz")
    np.savez_compressed(p, README=np.array("\n".join(f"{k}: {v}" for k, v in doc.items())), **arr)
    return p


# ---------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------
def deviation(sol, red):
    """Max |X_master - X_reduced| / X_0 and max |cos beta_master - cos beta_reduced| at equal times."""
    t = sol.t
    Xr = np.interp(t, red.t, red.X, right=red.X[-1])
    cr = np.interp(t, red.t, red.cosbeta, right=red.cosbeta[-1])
    return float(np.max(np.abs(sol.X - Xr)) / sol.X[0]), float(np.max(np.abs(sol.cos_beta - cr)))


def time_unit_ingredients(n, convention):
    """``T_align,0`` of a run assembled from the definitions (independent of ``gravatom.locked``),
    with its ingredients: see ``common.runs.T_align0`` for the prescription."""
    import math
    q, a = runs.orbit(n, convention)
    c = runs.initial_columns(n, q, a)
    branch = 1.0 if float(runs.RUNS[n]["cos_beta0"]) > 0 else -1.0
    C1 = 9.0 / math.sqrt(2.0)                                         # eqn:tidal-coefficients, |211>
    S, Sc, L = c["S0"], c["Sc0"], c["L"]
    # eqn:Omega-z-locked at cos(beta) = branch, times T_lt
    OT = (-math.sqrt(2.0) * C1 * (Sc / L) * branch / c["T_tidal"] + c["gamma_dS"] * (S + Sc)) * c["T_lt"]
    B = (S + Sc) / L
    T_depl = (1.0 + Sc / S - OT) ** 2 * c["T_abs"] * (c["T_tidal"] / c["T_lt"]) ** 2 / (2.0 * C1**2)     # eqn:T_align
    T_align = (1.0 + S / Sc) / (1.0 + branch * B) * T_depl
    return dict(T_align=T_align, T_depl=T_depl, T_abs=c["T_abs"], T_lt=c["T_lt"], T_tidal=c["T_tidal"], Sc_over_S=Sc / S,
                Omega_z_T_lt=OT, B=B, branch=int(branch))


def gates(D, thr, args):
    ck = Checker("Fig. 4 (fig:numerics-locked) -- locked co-precession: master equations vs Sec. 3"
                 + ("   [FAST smoke test]" if args.fast else ""))
    loose = 30.0 if args.fast else 1.0
    sp = runs.spectrum()
    paper = args.convention == "paper"          # the runs of the paper; "printed": the rounded (q, a) of Table 1
    other = []                                  # found [published], for the landmarks that depend on the orbit

    def landmark(label, value, target, atol=0.0, rtol=0.0, note=""):
        """A landmark of the published figure that depends on the orbit: a regular check for the runs of the
        paper; listed in a [NOTE] for the rounded (q, a) of Table 1, which are not the published runs."""
        if paper:
            return ck.num(label, value, target, atol=atol, rtol=rtol, note=note)
        other.append(f"{label}: {value:.6g} [{target:.6g}]")

    # ---- A. quality of the integrations --------------------------------------------------
    for n in runs.LOCKED:
        sol = D[n]["sol"]
        c = runs.conservation(sol)
        ck.true(f"{n}: conservation of M+M_c, |J|, K (max over all steps)",
                max(c.values()) < 1e-10 * loose * 100, kind="NUM ",
                note=f"dM = {c['M_tot']:.1e}, dJ = {c['J']:.1e}, dK = {c['K']:.1e}; {sol.info['n_steps']} steps, "
                     f"rtol = {sol.info['rtol']:.0e}, frame = {sol.info['frame']}")
        empty = [sol.index(1, 0, 0), sol.index(2, 0, 0)]
        ck.true(f"{n}: Sec. 5.1, |100> and |200> stay empty (parity)", float(np.max(sol.pop_bh[:, empty])) == 0.0,
                kind="NUM ", note=f"max population {np.max(sol.pop_bh[:, empty]):.1e}")
        G211 = float(sp.Gamma(2, 1, 1, sol.alpha[0], sol.atilde[0]))
        G210 = float(sp.Gamma(2, 1, 0, sol.alpha[0], sol.atilde[0]))
        ck.true(f"{n}: Sec. 5.1, initial BH spin on the |211> threshold", abs(G211) < 1e-8 * abs(G210), kind="NUM ",
                note=f"Gamma_211/|Gamma_210| = {G211 / abs(G210):.1e} at atilde_0 = {sol.atilde[0]:.6f}")
    ck.num("initial spin = threshold at alpha = 0.2 (published bottom-left panel)", D["locked-alignment"]["sol"].atilde[0],
           PRINTED["atilde0"], atol=1.5e-5, rtol=0)
    ck.num("Leaver threshold at M = 1.08 M_0 (orange star of the published figure)", float(thr(0.2 * 1.08)),
           PRINTED["threshold_108"], atol=1.5e-5, rtol=0)

    # ---- B. master vs reduced -------------------------------------------------------------
    dev = {}
    for n in runs.LOCKED:
        d = D[n]
        dX, dc = deviation(d["sol"], d["alt"]["spectrum-splitting"])
        dXp, dcp = deviation(d["sol"], d["alt"]["linear-splitting"])
        dXj, dcj = deviation(d["sol"], d["alt"]["printed-J"])
        dev[n] = (dX, dc, dXp, dcp, dXj, dcj)
        ck.true(f"{n}: Sec. 5.2, 'the solution tracks reliably the prediction from the reduced system'",
                dX < 0.06 and dc < 0.03, kind="NUM ",
                note=f"max |X - X_red|/X_0 = {dX:.4f}, max |cos b - cos b_red| = {dc:.4f} (J of the initial state, Leaver "
                     f"E_a-E_b2); with eqn:locked-populations as printed: {dXp:.4f}, {dcp:.4f}; "
                     f"with eqn:J-locked-initial as printed: {dXj:.4f}, {dcj:.4f}")

    # ---- C. final states vs Sec. 3.5 -------------------------------------------------------
    literal = []
    for n in runs.LOCKED:
        d = D[n]
        f = runs.final_state(d["sol"])
        fs, fp = d["final_seeded"], d["final_printed"]
        kind = runs.RUNS[n]["final"]
        seed = d["seed"]
        if kind == "X_f":
            val, pred, pred_p, star = f["X_f"], fs.X_f, fp.X_f, PAPER[n]["star"]["X"]
            what = "X_f"
        else:
            val, pred, pred_p, star = f["cos_beta_f"], fs.cosbeta_f, fp.cosbeta_f, PAPER[n]["star"]["cos_beta"]
            what = "cos(beta_f)"
        ck.true(f"{n}: J of the run is that of its initial state, not the explicit eqn:J-locked-initial",
                abs(d["sol"].J[0] - seed["J_seeded"]) < 1e-9 * seed["J_seeded"]
                and abs(seed["J_seeded"] - seed["J_printed"]) > 1e-5 * seed["J_printed"], kind="NUM ",
                note=f"J_run = {d['sol'].J[0]:.6f}, |L_*+S_0+S_c0| = {seed['J_seeded']:.6f}, explicit square root = "
                     f"{seed['J_printed']:.6f}; S_c,x(0) = {seed['Sc'][0]:+.5f} (-T_lt tau_y of eqn:tau_y_simple: "
                     f"{seed['Sx_formula']:+.5f}); effective cos(beta_0) = {d['c_eff']:.5f}")
        ck.num(f"{n}: K (eqn:Scons) of the initial state, eqn:cloud-observables on the amplitudes of the run = "
               "three-state formula of Locked(initial_K='seeded')", seed["K_model"], seed["K_seeded"], rtol=1e-9)
        if kind == "X_f":
            ck.num(f"{n}: master {what} = Sec. 3.5 with J = |L_* + S_0 + S_c0| of the initial state "
                   "(Sec. 5.2: 'reach the endpoints predicted in Sec. 3.5 with good accuracy')", val, pred,
                   atol=2e-5 * loose, rtol=0)
        else:
            Sf = d["sol"].S[-1]
            exact = (seed["K_seeded"] - 0.5 * Sf**2 / seed["L_star"]) / Sf        # eqn:cosbeta-reduced at X = 0
            ck.num(f"{n}: master {what} = eqn:cosbeta-reduced at X = 0 with the J of the initial state and the final spin "
                   "of the run", val, exact, atol=2e-6 * loose, rtol=0)
            ck.true(f"{n}: master {what} vs eqn:betaf-locked (S_f on the threshold) with the J of the initial state "
                    "(Sec. 5.2: 'good accuracy')", abs(val - pred) < 0.01, kind="NUM ",
                    note=f"master {val:.5f}, predicted {pred:.5f}: difference {val - pred:+.5f} = the threshold gap frozen "
                         f"at exhaustion (atilde_f is {d['gap'][-1]:.4f} below the threshold; Sec. 5.2)")
        # convention of the figure: the star is Sec. 3.5 with the J of the initial state of the run
        landmark(f"{n}: predicted endpoint {what} (J of the initial state) = star of the published figure", pred, star,
                 atol=3e-4)
        literal.append(f"{runs.RUNS[n]['label']}: star {star:.5f}, J of the initial state {pred:.5f}, "
                       f"eqn:J-locked-initial {pred_p:.5f}, master run {val:.5f}")
        ck.true(f"{n}: the star of the published figure is not Sec. 3.5 with eqn:J-locked-initial as printed "
                "(S_c0 || S_0)", abs(pred_p - star) > 10 * abs(pred - star) and abs(pred_p - star) > 2e-3, kind="NUM ",
                note=f"as printed: {pred_p:.5f}; star: {star:.5f}")
        ck.true(f"{n}: outcome class of Sec. 3.5 (both J) = outcome of the run",
                fs.outcome == fp.outcome == {"alignment": 0, "anti-alignment": 1, "exhaustion": 2}[runs.RUNS[n]["label"]],
                kind="NUM ")
    ck.note("Fig. 4 and Table 1, predicted endpoints of the locked runs (Sec. 3.5; X_f, cos(beta_f), X_f)",
            "; ".join(literal) + ". The published stars are Sec. 3.5 with the J of the initial state of the runs, which "
            "carries the equatorial cloud spin S_c,x ~ -T_lt tau_y of eqn:adiabatic-elimination; eqn:J-locked-initial as "
            "printed assumes S_c,0 parallel to S_0 and differs at relative order T_lt/T_tidal (--J printed draws it)")

    # ---- D. statements of Sec. 5.2 ---------------------------------------------------------
    for n in runs.LOCKED:
        d = D[n]
        sol, T = d["sol"], d["T"]
        Xf = sol.X[-1]
        frac = (sol.X - Xf) / (sol.X[0] - Xf)
        t_e = runs.crossing(sol.t, frac, np.exp(-1.0)) / T
        t_99 = runs.crossing(sol.t, frac, 0.01) / T
        ck.true(f"{n}: Sec. 5.2, endpoint reached 'on a timescale of order O(T_align,0)'",
                0.05 < t_e < 2.0 and 0.5 < t_99 < 10.0, kind="NUM ",
                note=f"X - X_f falls to 1/e of its initial value at t = {t_e:.3f} T_align,0 and to 1% at "
                     f"{t_99:.2f} T_align,0 (T_align,0 = {T:.4g} M_0)")
    g = {n: D[n]["gap"] for n in runs.LOCKED}
    ex, al, an = "locked-exhaustion", "locked-alignment", "locked-anti-alignment"
    ck.true("Sec. 5.2: threshold gap 'of order atilde ~ O(0.01)' for the exhaustion run",
            0.005 < g[ex].max() < 0.02, kind="NUM ", note=f"max gap = {g[ex].max():.4f}")
    ck.true("Sec. 5.2: ... 'it persists until the final state is reached' (exhaustion run)", g[ex][-1] > 0.002,
            kind="NUM ", note=f"final gap = {g[ex][-1]:.4f}")
    ck.true("Sec. 5.2: the gap 'is smaller for the other two cases'", max(g[al].max(), g[an].max()) < 0.5 * g[ex].max(),
            kind="NUM ", note=f"max gap = {g[al].max():.4f} (alignment), {g[an].max():.4f} (anti-alignment)")
    ck.true("Sec. 5.2: ... 'in both of which the final state sits on the threshold'",
            max(abs(g[al][-1]), abs(g[an][-1])) < 1e-4, kind="NUM ",
            note=f"final gaps = {g[al][-1]:.1e}, {g[an][-1]:.1e}")
    for n in runs.LOCKED:
        sol = D[n]["sol"]
        late = sol.t > 0.02 * D[n]["T"]
        on_thr = np.abs(g[n]) < 1e-5
        ck.true(f"{n}: Sec. 5.2, the gap 'develops at the beginning and persists throughout' (BH below threshold)",
                bool(np.all((g[n][late] > 0) | on_thr[late])) and g[n][np.argmax(sol.t > 0.01 * D[n]["T"])] > 1e-4,
                kind="NUM ", note="gap at t = 0.01, 0.1, 1 T_align,0: "
                + ", ".join(f"{np.interp(x * D[n]['T'], sol.t, g[n]):.4f}" for x in (0.01, 0.1, 1.0)))

    # ---- E. landmarks of the published figure ----------------------------------------------
    worst_t, worst_r_spectrum, worst_r_linear = 0.0, 0.0, 0.0
    offsets = []
    for n in runs.LOCKED:
        d, P = D[n], PAPER[n]
        sol, T = d["sol"], d["T"]
        f = runs.final_state(sol)
        landmark(f"{n}: published master endpoint, X_f", f["X_f"], P["master_end"]["X"], atol=2e-4)
        landmark(f"{n}: published master endpoint, cos(beta_f)", f["cos_beta_f"], P["master_end"]["cos_beta"], atol=5e-4)
        landmark(f"{n}: published master endpoint, atilde_f", f["atilde_f"], P["master_end"]["atilde"], atol=3e-4)
        landmark(f"{n}: published minimum of atilde along the trajectory", float(sol.atilde.min()), P["atilde_min"],
                 atol=3e-4)
        landmark(f"{n}: left end of the published dashed curve = eqn:cosbeta-reduced at X_0 with the J of the initial "
                 "state", d["c_eff"], P["reduced_start"], atol=5e-4, note=f"nominal cos(beta_0) = {runs.RUNS[n]['cos_beta0']}")
        ck.num(f"{n}: ... the same from Locked(initial_K='seeded')", d["seed"]["cos_beta_start_model"], d["c_eff"],
               atol=1e-9, rtol=0)
        tm = np.array([runs.crossing(sol.t, sol.X, lv) for lv in P["X_levels"]]) / T
        rel = tm / np.array(P["tau_master"]) - 1.0
        worst_t = max(worst_t, float(np.max(np.abs(rel))))
        offsets.append(f"{runs.RUNS[n]['label']}: " + ", ".join(f"{x:+.4f}" for x in rel))
        ck.true(f"{n}: times at which X(t) crosses {P['X_levels']}, in units of T_align,0 (eqn:T_align, Leaver)",
                bool(np.all(np.abs(rel) < 0.03)), kind="NUM ",
                note="ours/published - 1 = " + ", ".join(f"{x:+.4f}" for x in rel))
        for key in ("spectrum-splitting", "linear-splitting"):
            r = d["alt"][key]
            tr = np.array([runs.crossing(r.t, r.X, lv) for lv in P["X_levels"]]) / T
            ratio = (tr / tm) / (np.array(P["tau_reduced"]) / np.array(P["tau_master"])) - 1.0
            if key == "spectrum-splitting":
                worst_r_spectrum = max(worst_r_spectrum, float(np.max(np.abs(ratio))))
            else:
                worst_r_linear = max(worst_r_linear, float(np.max(np.abs(ratio))))
    # the time unit: eqn:T_align at the initial state, assembled here from the definitions
    for n in runs.LOCKED:
        u = time_unit_ingredients(n, args.convention)
        ck.num(f"{n}: T_align,0 (unit of the time axis) = eqn:T_align assembled from the definitions at the initial state",
               D[n]["T"], u["T_align"], rtol=1e-9,
               note=f"T_abs,0 = {u['T_abs']:.6g}, T_lt,0 = {u['T_lt']:.6g}, T_tidal,0 = {u['T_tidal']:.6g} M_0; S_c/S = "
                    f"{u['Sc_over_S']:.4f}, Omega_z T_lt = {u['Omega_z_T_lt']:+.5f} at cos(beta) = {u['branch']:+d}, B = "
                    f"{u['B']:.5f} with the sign {'+' if u['branch'] > 0 else '-'}; T_depl,0 = {u['T_depl']:.6g} M_0")
    # which definition of T_align,0?  (the alternatives are ruled out by the same landmarks)
    lk = D["locked-alignment"]["model"]
    lka = D["locked-anti-alignment"]["model"]
    from gravatom.spectrum import Detweiler
    from gravatom.locked import Locked
    q, a = runs.orbit("locked-alignment", args.convention)
    det = Locked(0.2, 0.08, 0.85, q, a, spectrum=Detweiler())
    alts = {
        "eqn:T_align-small (no B, no Omega_z)": lk.T_align_small() / D["locked-alignment"]["T"] - 1,
        "analytic T_abs, T_lt (eqn:T_lt, eqn:T-abs-explicit)": float(det.T_align(det.X0, +1)) / D["locked-alignment"]["T"] - 1,
        "anti-alignment run with the + branch (1+B)": float(lka.T_align(lka.X0, +1)) / D["locked-anti-alignment"]["T"] - 1,
    }
    ck.true("time axis: T_align,0 = eqn:T_align at the initial state with Leaver T_abs, T_lt and the branch sign",
            worst_t < 0.03 and all(abs(v) > 0.03 for v in alts.values()), kind="NUM ",
            note=f"worst landmark offset {worst_t:.4f}; alternatives would shift the curves by "
                 + "; ".join(f"{k}: {v:+.3f}" for k, v in alts.items()))
    f2 = float(sp.dE(2, 1, 1, -1, 0.2, sp.threshold(2, 1, 1, 0.2)) / (2 * sp.dE(2, 1, 1, 0, 0.2, sp.threshold(2, 1, 1, 0.2))))
    b2 = []
    for n in runs.LOCKED:               # share of the |b_2> channel in the initial depletion rate (eqn:dotX-reduced)
        m = D[n]["alt"]["spectrum-splitting"].model
        cb = m.cosbeta_start
        D1, D2 = m._denoms(m.X0, cb)
        t1 = m.C1**2 * float(m.Gamma_b(m.X0, 1)) * (1 - cb * cb) * cb * cb / float(D1) ** 2
        t2 = m.C2**2 * float(m.Gamma_b(m.X0, 2)) * (1 - cb * cb) ** 2 / (2.0 * float(D2) ** 2)
        b2.append(t2 / (t1 + t2))
    ck.note("Fig. 4, time axis: the published master curves are slightly earlier in t/T_align,0",
            "ours/published - 1 at the X levels of the landmarks: " + "; ".join(offsets) + ". The published curves "
            "correspond, like the printed (q, a) of Table 1, to a hyperfine splitting E_211 - E_210 about 1.3% larger than "
            f"the Leaver value used here: at fixed T_lt,0/T_tidal,0 this lowers f_2 = (E_a - E_b2) T_lt/2 (here {f2:.4f}) by "
            "the same amount and raises the absorption rate of |b_2>, which is "
            + ", ".join(f"{x:.0%}" for x in b2) + " of the initial depletion rate in the three runs (and less later on), by "
            "twice as much")
    ck.num("published dashed X(t) = Sec. 3.4 with the Leaver E_a - E_b2 in eqn:adiabatic-elimination "
           "(t_red/t_master at the landmarks, worst case)", 1.0 + worst_r_spectrum, 1.0, rtol=0.015)
    ck.true("... and not eqn:dotX-reduced as printed (E_a - E_b2 = 2/T_lt)", worst_r_linear > 3 * 0.015, kind="NUM ",
            note=f"t_red/t_master differs from the published one by up to {worst_r_linear:.3f}")
    ck.note("Fig. 4, dashed curves: eqn:locked-populations / eqn:dotX-reduced as printed assume E_a - E_b2 = 2/T_lt",
            f"with Leaver's energies (E_211 - E_21-1) T_lt/2 = {f2:.4f} on the threshold at alpha = 0.2; with the printed "
            f"equations (--splitting linear) the ratio t_red/t_master at the landmarks differs from the published one by up "
            f"to {worst_r_linear:.1%}, against {worst_r_spectrum:.1%} with the Leaver E_a - E_b2; master-reduced deviation "
            "max |X - X_red|/X_0 = " + ", ".join(f"{dev[n][2]:.3f}" for n in runs.LOCKED) + " (as printed) against "
            + ", ".join(f"{dev[n][0]:.3f}" for n in runs.LOCKED) + " (Leaver E_a - E_b2)")
    Xb, up, lo = background()
    Bd = PRINTED["boundary"]
    ck.num("published region boundaries = eqn:spin-alignment for alpha_0 = 0.2, B_0 = 0.04 (analytic threshold)",
           float(np.max(np.abs(np.interp(Bd["X"], Xb, up) - Bd["up"]))), 0.0, atol=3e-4, rtol=0)
    ck.num("published region boundaries = eqn:spin-anti-alignment (same parameters)",
           float(np.max(np.abs(np.interp(Bd["X"], Xb, lo) - Bd["lo"]))), 0.0, atol=3e-4, rtol=0)
    from gravatom.locked import alignment_bounds_printed, Sigma_threshold
    Xp = np.array(Bd["X"])
    upL, _ = alignment_bounds_printed(Sigma_threshold(Xp, 0.2, Xp, 1, thr), Sigma_threshold(0.0, 0.2, Xp, 1, thr),
                                      0.04 / Sigma_threshold(Xp, 0.2, Xp, 1, thr))
    ck.note("region boundaries with the Leaver threshold instead (not what is drawn in the paper)",
            f"they would move by up to {np.max(np.abs(upL - np.array(Bd['up']))):.4f} in cos(beta)")
    if not paper:
        qa = sorted({runs.orbit(n, args.convention) for n in runs.LOCKED})
        ck.note("landmarks of the published figure that depend on the orbit, with the rounded (q, a/M_0) = "
                + ", ".join(f"({q:g}, {a:g})" for q, a in qa) + " of Table 1 [published in brackets]",
                "; ".join(other) + ". These are not the published runs (the recipe gives (q, a/M_0) = "
                + ", ".join("({:.4f}, {:.1f})".format(*runs.orbit(n, "paper")) for n in runs.LOCKED)
                + "); the comparison is gated with --convention paper")
    return ck


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    runs.add_arguments(ap)
    ap.add_argument("--J", choices=["seeded", "printed"], default="seeded",
                    help="total angular momentum of the reduced curves and stars: of the initial state of the run "
                         "(default) or eqn:J-locked-initial as printed")
    ap.add_argument("--splitting", choices=["spectrum", "linear"], default="spectrum",
                    help="E_a - E_b2 in the reduced equations: Leaver value (default) or 2/T_lt as printed")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args(argv)
    t0 = time.time()
    D, thr = collect(args)
    print(f"convention '{args.convention}' for (q, a):")
    for n in runs.LOCKED:
        q, a = runs.orbit(n, args.convention)
        print(f"   {n:22s} q = {q:.6f}  a/M_0 = {a:.3f}  T_align,0 = {D[n]['T']:.6g} M_0")
        print("   " + runs.summary_line(n, D[n]["sol"]))
    fig = make_figure(D, thr, args)
    os.makedirs(args.out, exist_ok=True)
    name = output_name(args)
    paths = []
    for ext in ("pdf", "png"):
        p = os.path.join(args.out, f"{name}.{ext}")
        fig.savefig(p, dpi=args.dpi)
        paths.append(p)
    plt.close(fig)
    paths.append(save_data(D, thr, args, args.out))
    for p in paths:
        print("wrote", p)
    ck = gates(D, thr, args)
    print(f"total time {time.time() - t0:.1f} s")
    return ck.summary()


if __name__ == "__main__":
    raise SystemExit(main())
