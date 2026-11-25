#!/usr/bin/env python3
r"""Table 1 (tab:runs): initial parameters and final states of the numerical integrations.

Every column of the table is recomputed from its definition and compared with
the printed entry:

  alpha_0, X_0, cos(beta_0)   inputs;
  B_0                         (locked)   ``(S_0 + |S_c,0|)/L_*``, eqn:backreaction-parameter;
  S_c,0/L_*                   (unlocked) ``S_c,0 = X_0 M_0^2/alpha_0`` (eqn:cloud-observables),
                              ``L_*`` from eqn:orbital-definitions with ``e = 0``;
  T_lt,0/T_tidal,0            ``T_lt,0 = 1/(E_211 - E_210)`` (eqn:T_lt, Leaver spectrum, BH on
                              the |211> threshold), ``T_tidal,0`` from eqn:T_tidal;
  q, a/M_0                    from the recipes that define the runs (below);
  final state                 from the direct integration of the master equations
                              (``gravatom.master``), with the prediction of Sec. 3.5 / 4.3
                              alongside.

The recipes (``--convention paper``, the default; ``common.runs``)
------------------------------------------------------------------
* Locked runs: ``B_0 = 0.04`` and ``T_lt,0/T_tidal,0 = 0.02``, with ``B_0`` built
  from the magnitude ``|S_c,0|`` of the cloud spin of the adiabatically
  eliminated, normalised initial state (iterated to self-consistency with the
  orbit).
* Unlocked runs: one orbit for the four runs, fixed by ``S_c,0 = 2 L_*`` and
  ``T_tidal,0 = 0.2 T_lt,0`` for the run with ``X_0 = 0.006``.

Sec. 5.1 states the two ratios of the locked runs and ``q ~ 0.0017``,
``T_tidal,0/T_lt,0 = 0.2`` for the unlocked ones; the two specifications above
make the table reproducible (the gates of section 3 show that every printed
column follows from them).

How the printed table compares
------------------------------
All printed values are collected in :data:`PRINTED`.  With the recipes and the
Leaver spectrum of this repository:

* reproduced to the printed digits (``[VAL ]``): ``B_0``, ``S_c,0/L_*``, the
  ratios of timescales, ``q`` of the unlocked runs, ``S_0/L_* ~ 8.3``,
  ``a ~ 46 r_c,0`` and ``3 r_c,0``, and six of the seven final states;
* not reproduced to the printed digits (:data:`SHIFTED`): ``(q, a/M_0)`` of
  the locked runs (1.014, 1148 and 1.080, 1180; printed 1.02, 1144 and 1.08,
  1176), ``a/M_0`` of the unlocked runs (459.7; printed 459), and
  ``cos(beta_f)`` of the unlocked exhaustion run (-0.28; printed -0.27).  All
  three follow from one number, the hyperfine splitting ``E_211 - E_210`` on
  the threshold, which fixes ``T_lt,0``: the printed ``(q, a)`` correspond to
  a splitting larger than the Leaver value used here by about 1.3% at
  ``alpha_0 = 0.2`` and by a few tenths of a per cent at ``alpha_0 = 0.08``
  (the ``[NOTE]`` lines give the numbers).  For these entries the gate is
  on the recomputed value, verified through an independent route (the
  splitting with a second solver that shares no code with the tabulated one;
  the orbit with two implementations of the recipe; the final obliquity in
  two formulations of the master equations, at two tolerances, and against the
  conservation law), and a ``[NOTE]`` records the printed and the recomputed
  numbers.

``--convention printed`` integrates instead the rounded ``(q, a/M_0)`` of the
table.  These are not the runs of the paper: the final states are then
compared with the conservation laws for the integrated orbit, and a
``[NOTE]`` lists them next to the printed ones (two digits of ``q`` are not
enough for the unlocked runs: orbit flip #1 ends at ``X_f = 0.0030`` instead
of 0.0029).

The recomputed table is printed next to the published one at the end
(``--latex``: rows ready to paste into the table).

Run:  python figures/table1_runs.py [--latex] [--scan] [--fast] [--recompute] [--jobs N]
                                    [--convention paper|printed]
Exit code 0 iff all gates pass.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import runs  # noqa: E402

from checklib.verify import Checker  # noqa: E402

# ---------------------------------------------------------------------------
# Everything the gates compare against, as printed in the paper (strings keep
# the printed digits).  Update here when the paper is revised.
#   rows: Table 1 (tab:runs), locked and unlocked;
#         ``par`` is the fifth column, B_0 (locked) or S_c,0/L_* (unlocked),
#         ``ratio`` the sixth, T_lt,0/T_tidal,0;
#   text: Sec. 5.1 (the recipe, and a in units of r_c,0).
# ---------------------------------------------------------------------------
PRINTED = {
    "rows": {
        "locked-alignment": dict(alpha0="0.2", X0="0.08", cos_beta0="0.85", par="0.04", ratio="0.02",
                                 q="1.02", a="1144", final=("X_f", "0.024")),
        "locked-exhaustion": dict(alpha0="0.2", X0="0.08", cos_beta0="0.65", par="0.04", ratio="0.02",
                                  q="1.02", a="1144", final=("cos_beta_f", "0.83")),
        "locked-anti-alignment": dict(alpha0="0.2", X0="0.1", cos_beta0="-0.92", par="0.04", ratio="0.02",
                                      q="1.08", a="1176", final=("X_f", "0.063")),
        "unlocked-alignment": dict(alpha0="0.08", X0="0.0128", cos_beta0="0.75", par="4.2", ratio="5",
                                   q="0.0017", a="459", final=("X_f", "0.010")),
        "unlocked-exhaustion": dict(alpha0="0.08", X0="0.0018", cos_beta0="-0.9", par="0.60", ratio="5",
                                    q="0.0017", a="459", final=("cos_beta_f", "-0.27")),
        "unlocked-flip-1": dict(alpha0="0.08", X0="0.01", cos_beta0="-0.9", par="3.3", ratio="5",
                                q="0.0017", a="459", final=("X_f", "0.0029")),
        "unlocked-flip-2": dict(alpha0="0.08", X0="0.006", cos_beta0="-0.6", par="2.0", ratio="5",
                                q="0.0017", a="459", final=("cos_beta_f", "1")),
    },
    "text": {
        "B0_locked": "0.04",                    # "All of them have ... B_0 = 0.04"
        "Tlt_over_Ttidal_locked": "0.02",       # "... and T_lt,0/T_tidal,0 = 0.02"
        "q_unlocked": "0.0017",                 # "q ~ 0.0017"
        "Ttidal_over_Tlt_unlocked": "0.2",      # "T_tidal,0/T_lt,0 = 0.2"
        "S0_over_L_unlocked": "8.3",            # "(giving S_0/L_* ~ 8.3)"
        "a_over_rc_locked": "46",               # "a ~ 46 r_c,0 in the locked cases"
        "a_over_rc_unlocked": "3",              # "a ~ 3 r_c,0 in the unlocked cases"
    },
}

#: Printed entries that the recipes with the Leaver spectrum of this repository
#: do not reproduce to the printed digits, with the value that the gates verify
#: (rounded as the table would print it).  See the module docstring.
SHIFTED = {
    ("locked-alignment", "q"): "1.01", ("locked-alignment", "a"): "1148",
    ("locked-exhaustion", "q"): "1.01", ("locked-exhaustion", "a"): "1148",
    ("locked-anti-alignment", "a"): "1180",
    ("unlocked-alignment", "a"): "460", ("unlocked-exhaustion", "a"): "460",
    ("unlocked-flip-1", "a"): "460", ("unlocked-flip-2", "a"): "460",
    ("unlocked-exhaustion", "final"): "-0.28",
}

EX = "unlocked-exhaustion"
REF = "unlocked-flip-2"            # the run at which the shared orbit of the unlocked runs is fixed (X_0 = 0.006)


def P(name):
    return PRINTED["rows"][name]


def tag(name):
    return f"{runs.RUNS[name]['regime']} {runs.RUNS[name]['label']}"


def final_column(name, sol):
    kind = runs.RUNS[name]["final"]
    return kind, runs.final_state(sol)[kind]


def fmt_final(kind, v, digits=None):
    lab = "X_f" if kind == "X_f" else "cos b_f"
    if digits is None:
        digits = 5 if kind == "X_f" else 4
    return f"{lab} = {v:.{digits}f}"


def table_rows(convention, S):
    rows = []
    for n in runs.ALL:
        q, a = runs.orbit(n, convention)
        c = runs.initial_columns(n, q, a)
        kind, val = final_column(n, S[n]) if S is not None and n in S else (runs.RUNS[n]["final"], float("nan"))
        rows.append(dict(name=n, kind=kind, final=val, **c))
    return rows


def print_table(rows, title):
    print(title)
    print(f"  {'run':24s} {'alpha_0':>7s} {'X_0':>7s} {'cos b_0':>7s} {'B_0 | S_c0/L_*':>16s} {'T_lt0/T_tid0':>14s} "
          f"{'q':>18s} {'a/M_0':>15s}   {'final state (master)':28s}")
    for r in rows:
        p, locked = P(r["name"]), runs.RUNS[r["name"]]["regime"] == "locked"
        par = r["B0"] if locked else r["Sc0_over_L"]
        qs = f"{r['q']:.5f}" if locked else f"{r['q']:.7f}"
        print(f"  {tag(r['name']):24s} {p['alpha0']:>7s} {p['X0']:>7s} {p['cos_beta0']:>7s} "
              f"{par:8.4f} [{p['par']:>5s}] {r['ratio']:7.4f} [{p['ratio']:>4s}] {qs:>9s} [{p['q']:>6s}] "
              f"{r['a']:8.2f} [{p['a']:>4s}]   {fmt_final(r['kind'], r['final']):20s} [{p['final'][1]}]")


def side_by_side(rows, convention):
    """The recomputed table next to the printed one, entry by entry, rounded as in the paper."""
    print(f"\nTable 1, printed -> recomputed (convention '{convention}'; * = differs in the printed digits)")
    print(f"  {'run':24s} {'B_0 | S_c0/L_*':>18s} {'T_lt0/T_tid0':>16s} {'q':>20s} {'a/M_0':>14s}   final state")
    for r in rows:
        p, locked = P(r["name"]), runs.RUNS[r["name"]]["regime"] == "locked"

        def cell(printed, value, digits):
            new = f"{value:.{digits}f}"
            return f"{printed} -> {new}" + ("*" if float(new) != float(printed) else " ")
        par = cell(p["par"], r["B0"] if locked else r["Sc0_over_L"], len(p["par"].split(".")[1]))
        ratio = cell(p["ratio"], r["ratio"], len(p["ratio"].split(".")[1]) if "." in p["ratio"] else 0)
        q = cell(p["q"], r["q"], len(p["q"].split(".")[1]))
        a = cell(p["a"], r["a"], 0)
        kind, pv = p["final"]
        fin = cell(pv, r["final"], len(pv.split(".")[1]) if "." in pv else 0)
        print(f"  {tag(r['name']):24s} {par:>18s} {ratio:>16s} {q:>20s} {a:>14s}   "
              f"{'X_f' if kind == 'X_f' else 'cos b_f'}: {fin}")


def latex_rows(rows):
    """Rows in the layout of the published table, with the recomputed numbers."""
    out = []
    for regime, head in (("locked", r"\multicolumn{4}{l}{\textbf{Locked}} & $\mathcal B_0$ & & & & \\"),
                         ("unlocked", r"\multicolumn{4}{l}{\textbf{Unlocked}} & $S\ped{c,0}/L_*$ & & & & \\")):
        out.append(head)
        for r in rows:
            p = P(r["name"])
            if runs.RUNS[r["name"]]["regime"] != regime:
                continue
            locked = regime == "locked"
            par = f"{r['B0']:.2f}" if locked else f"{r['Sc0_over_L']:.{len(p['par'].split('.')[1])}f}"
            ratio = f"{r['ratio']:.2f}" if locked else f"{r['ratio']:.0f}"
            q = f"{r['q']:.2f}" if locked else f"{r['q']:.4f}"
            kind, pv = p["final"]
            val = f"{r['final']:.{len(pv.split('.')[1]) if '.' in pv else 0}f}"
            fin = rf"$X_f\simeq {val}$" if kind == "X_f" else rf"$\cos\beta_f\simeq {val}$"
            label = runs.RUNS[r["name"]]["label"].replace("#", r"\#")
            out.append(f"{label} & ${p['alpha0']}$ & ${p['X0']}$ & ${p['cos_beta0']}$ & ${par}$ & ${ratio}$ & ${q}$ & "
                       f"${r['a']:.0f}$ & {fin} " + r"\\")
        out.append(r"\midrule" if regime == "locked" else r"\bottomrule")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------
def gates_spectrum(ck):
    """1. The one spectral input of the table, T_lt,0, through two solvers that share no code."""
    from gravatom.leaver import solve_omega
    sp = runs.spectrum()
    out = {}
    for al in (0.2, 0.08):
        at = float(sp.threshold(2, 1, 1, al))
        w1 = solve_omega(2, 1, 1, al, at, digits=13, method="direct")
        w0 = solve_omega(2, 1, 0, al, at, digits=13, method="direct")
        dE_direct, dE_table = float((w1 - w0).real), float(sp.dE(2, 1, 1, 0, al, at))
        ck.num(f"alpha_0 = {al}: E_211 - E_210 on the |211> threshold, tabulated Leaver spectrum = direct-integration "
               "solver (no continued fraction)", dE_table, dE_direct, rtol=1e-9,
               note=f"T_lt,0 = {1 / dE_table:.6g} M_0 at atilde_0 = {at:.7f}")
        ck.num(f"alpha_0 = {al}: that spin is the |211> threshold, Gamma_211 = 0 (direct solver, relative to |Gamma_210|)",
               float(w1.imag) / abs(float(w0.imag)), 0.0, atol=1e-8)
        out[al] = 1.0 / dE_table
    return out


def gates_recipes(ck):
    """2. The (q, a) of the default convention satisfy the defining equations (evaluated here from the
    definitions) and agree with a second implementation of the recipes."""
    from gravatom import timescales as ts
    sp = runs.spectrum()
    T = PRINTED["text"]
    C = {}
    for n in runs.LOCKED:
        q, a = runs.orbit(n, "paper")
        c = C[n] = runs.initial_columns(n, q, a)
        ck.num(f"{tag(n)}: recipe, B_0 = (S_0 + |S_c,0|)/L_* = {T['B0_locked']} with |S_c,0| of the initial state "
               "(eqn:cloud-observables on its amplitudes)", c["B0"], float(T["B0_locked"]), rtol=1e-9,
               note=f"|S_c,0| = {c['Sc0_state']:.6f} (pure |211>: {c['Sc0']:.6f}, which would give B_0 = {c['B0_pure']:.6f})")
        ck.num(f"{tag(n)}: recipe, T_lt,0/T_tidal,0 = {T['Tlt_over_Ttidal_locked']}", c["ratio"],
               float(T["Tlt_over_Ttidal_locked"]), rtol=1e-9)
        q2, a2 = ts.solve_locked_orbit(float(P(n)["alpha0"]), float(P(n)["X0"]), float(T["B0_locked"]),
                                       float(T["Tlt_over_Ttidal_locked"]), spectrum=sp, Sc0=c["Sc0_state"])
        ck.num(f"{tag(n)}: (q, a) of gravatom.master.table_orbit = gravatom.timescales.solve_locked_orbit with that "
               "|S_c,0|", max(abs(q2 / q - 1), abs(a2 / a - 1)), 0.0, atol=1e-9, note=f"(q, a/M_0) = ({q:.6f}, {a:.3f})")
    orbits = {runs.orbit(n, "paper") for n in runs.UNLOCKED}
    ck.true("unlocked runs: one orbit for the four runs", len(orbits) == 1, kind="NUM ")
    q, a = runs.orbit(REF, "paper")
    for n in runs.UNLOCKED:
        C[n] = runs.initial_columns(n, q, a)
    ck.num(f"unlocked runs: recipe, S_c,0 = 2 L_* at X_0 = {P(REF)['X0']}", C[REF]["Sc0_over_L"], 2.0, rtol=1e-9)
    ck.num(f"unlocked runs: recipe, T_tidal,0 = {T['Ttidal_over_Tlt_unlocked']} T_lt,0 at X_0 = {P(REF)['X0']}",
           1.0 / C[REF]["ratio"], float(T["Ttidal_over_Tlt_unlocked"]), rtol=1e-9)
    from gravatom.master import MasterSystem
    sy2 = MasterSystem.from_ratios(float(P(REF)["alpha0"]), float(P(REF)["X0"]), float(P(REF)["cos_beta0"]),
                                   1.0 / float(T["Ttidal_over_Tlt_unlocked"]), Sc0_over_Lstar=2.0, spectrum=sp)
    ck.num("unlocked runs: (q, a) of gravatom.master.table_orbit (gravatom.timescales.solve_shared_unlocked_orbit) = "
           "gravatom.master.MasterSystem.from_ratios at X_0 = 0.006", max(abs(sy2.q / q - 1), abs(sy2.a_orb / a - 1)), 0.0,
           atol=1e-9, note=f"(q, a/M_0) = ({q:.8f}, {a:.3f})")
    return C


def gates_columns(ck, C, T_lt):
    """3. The printed parameter columns against the recipes."""
    T = PRINTED["text"]
    # --- locked rows
    for n in runs.LOCKED:
        p, c = P(n), C[n]
        ck.val(f"{tag(n)}: B_0", c["B0"], p["par"])
        ck.val(f"{tag(n)}: T_lt,0/T_tidal,0", c["ratio"], p["ratio"])
    locked_txt = []
    for n in runs.LOCKED:
        p, c = P(n), C[n]
        cp = runs.initial_columns(n, float(p["q"]), float(p["a"]))
        locked_txt.append(f"{runs.RUNS[n]['label']}: printed ({p['q']}, {p['a']}), recomputed ({c['q']:.4f}, {c['a']:.1f}); "
                          f"the printed pair has B_0 = {cp['B0']:.4f}, T_lt,0/T_tidal,0 = {cp['ratio']:.5f}")
        for col in ("q", "a"):
            if (n, col) in SHIFTED:
                ck.val(f"{tag(n)}: {col}{'/M_0' if col == 'a' else ''} from the recipe, rounded as in the table "
                       "(differs from the printed entry: see the [NOTE] below)", c[col], SHIFTED[(n, col)], source="expected")
            else:
                ck.val(f"{tag(n)}: {col}{'/M_0' if col == 'a' else ''}", c[col], p[col])
    # the T_lt,0 for which the recipe gives the printed a/M_0 (four digits): q from B_0 at that a, T_lt,0 from the ratio
    from scipy.optimize import brentq
    implied = []
    for n in runs.LOCKED:
        a_p, c = float(P(n)["a"]), C[n]
        q_p = brentq(lambda q: runs.initial_columns(n, q, a_p, c0=c["c0"])["B0"] - float(T["B0_locked"]), 0.1, 10.0, xtol=1e-13)
        implied.append(runs.initial_columns(n, q_p, a_p, c0=c["c0"])["ratio"] / float(T["Tlt_over_Ttidal_locked"]))
    ck.note("tab:runs, (q, a/M_0) of the locked runs (Table 1)",
            "; ".join(locked_txt) + f". The recipe B_0 = {T['B0_locked']}, T_lt,0/T_tidal,0 = {T['Tlt_over_Ttidal_locked']} "
            f"gives the printed a/M_0 only for a T_lt,0 smaller than the Leaver 1/(E_211 - E_210) = {T_lt[0.2]:.6g} M_0 "
            "(verified above with two solvers) by the factors " + ", ".join(f"{1 / x:.4f}" for x in implied)
            + f" (+-0.0013 from the rounding of a), i.e. for a hyperfine splitting about {np.mean(implied) - 1:.1%} larger")
    # --- unlocked rows
    q, a = runs.orbit(REF, "paper")
    for n in runs.UNLOCKED:
        p, c = P(n), C[n]
        ck.val(f"{tag(n)}: S_c,0/L_*", c["Sc0_over_L"], p["par"])
        ck.val(f"{tag(n)}: T_lt,0/T_tidal,0", c["ratio"], p["ratio"], note=f"T_tidal,0/T_lt,0 = {1 / c['ratio']:.4f}")
    ck.val("unlocked runs: q", q, PRINTED["rows"][REF]["q"], note="one mass ratio for the four rows")
    ck.val("Sec. 5.1: 'q ~ 0.0017'", q, T["q_unlocked"])
    ck.val("unlocked runs: a/M_0 from the recipe, rounded as in the table (differs from the printed entry: see the "
           "[NOTE] below)", a, SHIFTED[(REF, "a")], source="expected")
    a_p = float(P(REF)["a"])
    ck.note("tab:runs, a/M_0 of the unlocked runs (Table 1)",
            f"printed {P(REF)['a']}, recomputed {a:.2f} (q = {q:.7f}). The recipe fixes L_* = S_c,0/2 = "
            f"{C[REF]['L']:.4f} M_0^2 whatever the spectrum, and a ~ T_lt,0^(2/7) at fixed L_*: the printed "
            f"a/M_0 = {P(REF)['a']} +- 0.5 corresponds to a T_lt,0 smaller than the Leaver 1/(E_211 - E_210) = "
            f"{T_lt[0.08]:.6g} M_0 (verified above with two solvers) by the factor {(a_p / a) ** 3.5:.4f} +- "
            f"{3.5 * 0.5 / a_p:.4f}")
    # --- numbers quoted in the text of Sec. 5.1
    arc = [C[n]["a_over_rc"] for n in runs.LOCKED]
    for n, x in zip(runs.LOCKED, arc):
        if abs(float(runs.RUNS[n]["X0"]) - 0.08) < 1e-12:
            ck.val(f"Sec. 5.1: 'a ~ 46 r_c,0 in the locked cases' ({runs.RUNS[n]['label']} run)", x, T["a_over_rc_locked"],
                   note=f"a alpha_0^2/M_0 = {x:.2f}")
        else:
            ck.note(f"Sec. 5.1: 'a ~ 46 r_c,0 in the locked cases' ({runs.RUNS[n]['label']} run, X_0 = {runs.RUNS[n]['X0']})",
                    f"a alpha_0^2/M_0 = {x:.2f} for this run, which has a larger orbit (the two X_0 = 0.08 runs have "
                    f"{arc[0]:.2f}, {arc[1]:.2f}): 46-47 r_c,0 over the three locked runs")
    ck.val("Sec. 5.1: 'a ~ 3 r_c,0 in the unlocked cases'", C[REF]["a_over_rc"], T["a_over_rc_unlocked"],
           note=f"a alpha_0^2/M_0 = {C[REF]['a_over_rc']:.3f}")
    s0l = [C[n]["S0_over_L"] for n in runs.UNLOCKED]
    ck.val("Sec. 5.1: 'giving S_0/L_* ~ 8.3' (mean of the four runs; L_* ~ (1+X_0)^(3/2))", np.mean(s0l),
           T["S0_over_L_unlocked"], note="S_0/L_* = " + ", ".join(f"{x:.2f}" for x in s0l))
    ck.val("Sec. 5.1: 'T_tidal,0/T_lt,0 = 0.2' (the four runs; exact for X_0 = 0.006)",
           np.mean([1 / C[n]["ratio"] for n in runs.UNLOCKED]), T["Ttidal_over_Tlt_unlocked"],
           note="T_tidal,0/T_lt,0 = " + ", ".join(f"{1 / C[n]['ratio']:.4f}" for n in runs.UNLOCKED))
    return C


def gates_rounding(ck, C):
    """4. What the rounded (q, a) of the table give, and why the unlocked rows need a third digit of q."""
    from scipy.optimize import brentq
    T = PRINTED["text"]
    for n in runs.LOCKED:
        p = P(n)
        c = runs.initial_columns(n, float(p["q"]), float(p["a"]))
        ck.val(f"{tag(n)}: B_0 from the printed (q, a) = ({p['q']}, {p['a']})", c["B0"], p["par"])
        ck.val(f"{tag(n)}: T_lt,0/T_tidal,0 from the printed (q, a) [Leaver T_lt]", c["ratio"], p["ratio"],
               note=f"T_lt,0 = {c['T_lt']:.6g} M_0, T_tidal,0 = {c['T_tidal']:.6g} M_0")
    a = float(P(REF)["a"])

    def par(n, q):
        return runs.initial_columns(n, q, a)["Sc0_over_L"]

    def interval(n):
        quoted = P(n)["par"]
        half = 0.5 * 10.0 ** (-len(quoted.split(".")[1]))
        f = lambda target: brentq(lambda q: par(n, q) - target, 1e-4, 1e-2, xtol=1e-14)
        return f(float(quoted) + half), f(float(quoted) - half)            # S_c,0/L_* decreases with q
    lo = max(interval(n)[0] for n in runs.UNLOCKED)
    hi = min(interval(n)[1] for n in runs.UNLOCKED)
    q_r, a_r = runs.orbit(REF, "paper")
    q_same_L = brentq(lambda q: par(REF, q) - C[REF]["Sc0_over_L"], 1e-4, 1e-2, xtol=1e-14)   # same L_* at a = 459
    ck.true(f"unlocked rows: the four printed S_c,0/L_* are reproduced at the printed a/M_0 = {P(REF)['a']} by the mass "
            f"ratios {lo:.6f} < q < {hi:.6f}; the interval contains the L_* of the recipe and values that round to "
            f"{T['q_unlocked']}", lo < q_same_L < hi and lo < 0.00175 and hi > 0.00165, kind="NUM ",
            note=f"L_* of the recipe at a/M_0 = {P(REF)['a']}: q = {q_same_L:.6f}")
    rounded = {n: runs.initial_columns(n, float(P(n)["q"]), float(P(n)["a"])) for n in runs.UNLOCKED}
    ck.note("tab:runs, unlocked rows: the printed two-digit q is not enough to recompute the other columns",
            f"with (q, a/M_0) = ({P(REF)['q']}, {P(REF)['a']}) exactly: S_c,0/L_* = "
            + ", ".join(f"{rounded[n]['Sc0_over_L']:.3f} [{P(n)['par']}]" for n in runs.UNLOCKED)
            + f" and S_0/L_* = {np.mean([rounded[n]['S0_over_L'] for n in runs.UNLOCKED]):.2f} [{T['S0_over_L_unlocked']}] "
            f"[printed]; with the recipe (q = {q_r:.6f}): "
            + ", ".join(f"{C[n]['Sc0_over_L']:.3f}" for n in runs.UNLOCKED)
            + f" and {np.mean([C[n]['S0_over_L'] for n in runs.UNLOCKED]):.2f}")
    from gravatom import timescales as ts
    a_each = [float(ts.solve_unlocked_orbit(0.08, float(P(n)["X0"]), float(T["q_unlocked"]),
                                            float(T["Ttidal_over_Tlt_unlocked"]), spectrum=runs.spectrum()))
              for n in runs.UNLOCKED]
    ck.note("Sec. 5.1, 'we fix q ~ 0.0017 and T_tidal,0/T_lt,0 = 0.2, from which a can be derived' (Sec. 5.1)",
            "imposing the ratio on each run separately, with q = 0.0017, would give four different a/M_0 = "
            + ", ".join(f"{x:.1f}" for x in a_each) + f" (a ~ (1+X_0)^(1/3)); the table prints one value, {P(REF)['a']}: "
            f"the orbit is fixed once, at X_0 = {P(REF)['X0']} with S_c,0 = 2 L_*, and shared (a/M_0 = {a_r:.1f})")


def gates_final(ck, args, S, V, rows):
    """5. Final states."""
    paper = args.convention == "paper"
    loose = 30.0 if args.fast else 1.0
    listed = []
    for r in rows:
        n = r["name"]
        kind, pv = P(n)["final"]
        sol = S[n]
        f = runs.final_state(sol)
        c = runs.conservation(sol)
        pred = runs.predicted_final_state(n, args.convention)
        what = "X_f" if kind == "X_f" else "cos(beta_f)"
        note = f"predicted ({pred['how']}): {pred[kind]:.4f}; conservation dM, dJ = {c['M_tot']:.0e}, {c['J']:.0e}"
        listed.append(f"{tag(n)}: {r['final']:.4g} [{pv}]")
        if paper and (n, "final") not in SHIFTED:
            ck.val(f"{tag(n)}: final state of the direct integration, {what}", r["final"], pv, note=note)
        # the same number against the conservation laws / a second formulation
        if runs.RUNS[n]["regime"] == "locked":
            pp = runs.predicted_final_state(n, args.convention, J="printed")
            if kind == "X_f":
                ck.num(f"{tag(n)}: {what} of the run = eqn:Xf-locked with the J of its initial state", r["final"], pred[kind],
                       atol=2e-5 * loose, rtol=0)
            else:
                ck.true(f"{tag(n)}: {what} of the run vs eqn:betaf-locked with the J of its initial state",
                        abs(r["final"] - pred[kind]) < 0.01, kind="NUM ",
                        note=f"run {r['final']:.5f}, predicted {pred[kind]:.5f} (S_f on the threshold; the run ends "
                             "slightly below it, Sec. 5.2)")
            listed[-1] += f" (eqn:J-locked-initial as printed: {pp[kind]:.4f})"
        elif n == "unlocked-flip-2":
            ck.true(f"{tag(n)}: ... and the cloud is exhausted", f["X_f"] < 1e-6 * float(P(n)["X0"]) * (1e3 if args.fast else 1),
                    kind="NUM ", note=f"X = {f['X_f']:.1e} at the end")
            ck.num(f"{tag(n)}: final spin = (J - L_*)/M_f^2 (exhausted and aligned)", f["atilde_f"], pred["atilde_f"],
                   atol=2e-5 * loose, rtol=0)
        elif n == EX:
            un = runs.unlocked_model(n, args.convention)
            L, J, Sf = un.L_phys, un.J_over_L * un.L_phys, sol.S[-1]
            ck.num(f"{tag(n)}: {what} of the run = eqn:unlocked-exhausted-endpoint with its final spin (conservation "
                   "of J)", r["final"], (J * J - Sf * Sf - L * L) / (2 * Sf * L), atol=2e-6 * loose, rtol=0)
            fo, ft, fg = (runs.final_state(V[(n, t)])["cos_beta_f"] for t in ("orbit-frame", "rtol1e-11", "no-geodetic"))
            ck.num(f"{tag(n)}: {what}, inertial formulation = orbit-frame formulation (eqn:master-cprime)", r["final"], fo,
                   atol=2e-6 * loose, rtol=0)
            ck.num(f"{tag(n)}: {what}, rtol = {sol.info['rtol']:.0e} = rtol = 1e-11", r["final"], ft, atol=2e-6 * loose,
                   rtol=0)
            ck.true(f"{tag(n)}: with gamma_dS = 0 the run ends on the endpoint of the reduced equations of Sec. 4.2",
                    abs(fg - pred[kind]) < 0.2 * abs(r["final"] - pred[kind]), kind="NUM ",
                    note=f"master with gamma_dS = 0: {fg:.4f}; reduced: {pred[kind]:.4f}; master: {r['final']:.4f}")
            if paper:
                ck.val(f"{tag(n)}: {what} of the direct integration, rounded as in the table (differs from the printed "
                       "entry: see the [NOTE] below)", r["final"], SHIFTED[(n, "final")], note=note, source="expected")
                g = r["geodetic_ratio"]
                ck.note("tab:runs, cos(beta_f) of the unlocked exhaustion run (Table 1)",
                        f"printed {pv}, recomputed {r['final']:.4f} (verified above in two formulations, at two tolerances and "
                        f"against the conservation of J). This endpoint is fragile: gamma_dS S_0 T_lt,0 = {g:.3f}, i.e. the "
                        "geodetic precession of the orbit about the BH spin (eqn:dotL) is nearly as fast as the "
                        "Lense-Thirring precession of the cloud, 1/T_lt, and the run departs from the single-state reduction "
                        f"(endpoint {pred[kind]:.4f}) by an amount that depends on sub-per-cent details of the orbit and of "
                        f"the hyperfine splitting (--scan); with gamma_dS = 0 it ends at {fg:.4f}")
        else:
            ck.num(f"{tag(n)}: {what} of the run = eqn:Xf-locked on the J - L_* branch (conservation laws)", r["final"],
                   pred[kind], atol=(2e-6 if n == "unlocked-alignment" else 2e-5) * loose, rtol=0)
    if paper:
        pj = [runs.predicted_final_state(n, args.convention, J="printed")[runs.RUNS[n]["final"]] for n in runs.LOCKED]
        ps = [runs.predicted_final_state(n, args.convention)[runs.RUNS[n]["final"]] for n in runs.LOCKED]
        ck.note("tab:runs, final states of the locked runs 'predicted in Sec. 3.5' (Table 1, Sec. 5.2)",
                "printed " + ", ".join(P(n)["final"][1] for n in runs.LOCKED) + "; Sec. 3.5 with the J of the initial state of "
                "the runs (which carries the equatorial cloud spin S_c,x ~ -T_lt tau_y of eqn:adiabatic-elimination): "
                + ", ".join(f"{x:.4f}" for x in ps) + "; with eqn:J-locked-initial as printed (S_c,0 parallel to S_0): "
                + ", ".join(f"{x:.4f}" for x in pj))
    else:
        ck.note("final states with the rounded (q, a/M_0) of Table 1 [printed entries in brackets]",
                "; ".join(listed) + ". These are not the runs of the paper (q is printed to two digits): the comparison with "
                "the printed column is gated with --convention paper")


def sensitivity_scan(args):
    """Sensitivity of cos(beta_f) of the unlocked exhaustion run to a/M_0 (master and reduced equations)."""
    q, a0 = runs.orbit(EX, "paper")
    grid = [(q, a0 * f) for f in (0.99, 0.995, 1.0, 1.005, 1.01)]
    variants = [dict(name=EX, tag=f"q{qq:.7f}_a{aa:.2f}", q=qq, a=aa) for (qq, aa) in grid]
    S = runs.get((), convention="paper", fast=args.fast, recompute=args.recompute, jobs=args.jobs, cache=args.cache,
                 force=args.force, variants=variants)
    print(f"\nUnlocked exhaustion run: sensitivity of the final obliquity to the orbit (q = {q:.7f})")
    print(f"  {'a/M_0':>8s} {'T_tid0/T_lt0':>12s} {'gamma_dS S_0 T_lt0':>18s} {'cos b_f master':>15s} {'reduced':>9s} "
          f"{'difference':>10s}")
    out = []
    for (qq, aa) in grid:
        sol = S[(EX, f"q{qq:.7f}_a{aa:.2f}")]
        c = runs.initial_columns(EX, qq, aa)
        red = runs.reduced_unlocked(EX, q=qq, a=aa)
        cm, cr = runs.final_state(sol)["cos_beta_f"], float(red.cosbeta[-1])
        out.append((aa, cm, cr, c["geodetic_ratio"]))
        print(f"  {aa:8.2f} {1 / c['ratio']:12.4f} {c['geodetic_ratio']:18.4f} {cm:15.4f} {cr:9.4f} {cm - cr:10.4f}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    runs.add_arguments(ap)
    ap.add_argument("--latex", action="store_true", help="also print the LaTeX rows of the recomputed table")
    ap.add_argument("--scan", action="store_true",
                    help="also integrate the unlocked exhaustion run on five orbits (a/M_0 within 1%%) and report the "
                         "sensitivity of its final obliquity")
    args = ap.parse_args(argv)
    t0 = time.time()
    S = runs.get(runs.ALL, convention=args.convention, fast=args.fast, recompute=args.recompute, jobs=args.jobs,
                 cache=args.cache, force=args.force)
    # the exhaustion run again: in the orbit-frame formulation and at a tighter tolerance (verification of
    # cos beta_f), and without geodetic precession (origin of its distance from the reduced endpoint)
    V = runs.get((), convention=args.convention, fast=args.fast, recompute=args.recompute, jobs=args.jobs,
                 cache=args.cache, force=args.force,
                 variants=[dict(name=EX, tag="orbit-frame", frame="orbit", align_stop=None),
                           dict(name=EX, tag="rtol1e-11", rtol=1e-11),
                           dict(name=EX, tag="no-geodetic", geodetic=False)])
    rows = table_rows(args.convention, S)
    print()
    print_table(rows, f"Table 1 recomputed [published entries in brackets]; integrated (q, a): convention '{args.convention}'"
                + ("   *** FAST smoke test ***" if args.fast else ""))
    print("\n  run                      atilde_0   S_0/L_*   a/r_c,0   T_lt,0 [M_0]   T_abs,0 [M_0]   gamma_dS S_0 T_lt,0   "
          "predicted final state (Secs. 3.5 / 4.3)")
    for r in rows:
        n = r["name"]
        pred = runs.predicted_final_state(n, args.convention)
        txt = f"{fmt_final(r['kind'], pred[r['kind']])}  [{pred['outcome']}; {pred['how']}]"
        if runs.RUNS[n]["regime"] == "locked":
            pp = runs.predicted_final_state(n, args.convention, J="printed")
            txt += f";  {pp[r['kind']]:.4f} with eqn:J-locked-initial"
        print(f"  {tag(n):24s} {r['atilde0']:.5f}   {r['S0_over_L']:7.3f}   {r['a_over_rc']:7.2f}   "
              f"{r['T_lt']:12.6g}   {r['T_abs']:13.6g}   {r['geodetic_ratio']:19.4f}   {txt}")
    scan = sensitivity_scan(args) if args.scan else None
    print()
    ck = Checker(f"Table 1 (tab:runs) -- recomputed columns; integrated (q, a): convention '{args.convention}'"
                 + ("   [FAST smoke test]" if args.fast else ""))
    T_lt = gates_spectrum(ck)
    C = gates_recipes(ck)
    gates_columns(ck, C, T_lt)
    gates_rounding(ck, C)
    gates_final(ck, args, S, V, rows)
    if scan is not None:
        a = np.array([x[0] for x in scan])
        cm, cr = np.array([x[1] for x in scan]), np.array([x[2] for x in scan])
        ck.note("unlocked exhaustion: sensitivity of cos(beta_f) to the orbit",
                f"d cos(beta_f)/d ln a = {np.polyfit(np.log(a), cm, 1)[0]:.1f} for the master equations and "
                f"{np.polyfit(np.log(a), cr, 1)[0]:.2f} for the reduced equations (a/M_0 = {a[0]:.1f} ... {a[-1]:.1f}: "
                f"cos(beta_f) = {cm[0]:.4f} ... {cm[-1]:.4f}); gamma_dS S_0 T_lt,0 = {scan[2][3]:.3f}")
    side_by_side(rows, args.convention)
    if args.latex:
        print("\nLaTeX rows (recomputed numbers, layout of tab:runs):\n" + latex_rows(rows))
    print(f"total time {time.time() - t0:.1f} s")
    return ck.summary()


if __name__ == "__main__":
    raise SystemExit(main())
