#!/usr/bin/env python3
"""Wall-clock benchmark of the direct integrator on the runs of Table 1.

    python validation/benchmark_master.py [--spectrum detweiler|leaver] [--runs all|name,name]
                                          [--rtol 1e-10] [--frame bh|orbit|inertial] [--save DIR]

(about 10 minutes on one core for the seven runs with numba; the two orbit-flip
runs take most of it.)

Each run of tab:runs is integrated with :mod:`gravatom.master` for the
duration shown in Figs. 4 and 5 (``10 T_align,0`` for the locked runs,
``100 T_abs,0`` for the unlocked ones, or until the run stops because the
cloud is exhausted or alignment is reached).  The script prints the wall
time, the number of steps, the conservation diagnostics (maxima over all
accepted steps) and the final state next to the value quoted in the table.

By default the runs are built from the recipes that define them
(``gravatom.master.table_system``: ``B_0`` and ``T_lt,0/T_tidal,0`` for the
locked runs, the shared orbit for the unlocked ones), evaluated with the
chosen spectrum; ``--printed`` takes the rounded ``(q, a)`` of the table.

This is a performance and accuracy summary, not a pass/fail test: the final
states of the table were obtained with the Leaver spectrum (``--spectrum
leaver``), and they are verified by ``figures/table1_runs.py`` and by the
validation scripts.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from gravatom.master import HAVE_NUMBA, TABLE_RUNS, table_system
from gravatom.spectrum import Detweiler


def T_align0(sy):
    """eqn:T_align at the initial state, |a> = |211> (C_1 = 9/sqrt2, m_a = 1).

    ``Omega_z`` from eqn:Omega-z-locked at ``cos beta = +-1`` (the sign of the
    endpoint the run starts closest to; for anti-alignment ``B -> -B``).
    """
    ts = sy.timescales()
    C1, ma = 9.0 / math.sqrt(2.0), 1
    S, Sc, L = ts["S0"], ts["Sc0"], ts["L_star"]
    sg = 1.0 if math.cos(sy.beta0) > 0 else -1.0
    Oz = -math.sqrt(2.0 / ma) * C1 / ts["T_tidal"] * Sc / L * sg + sy.gamma_dS * (S + Sc)
    T_depl = ma / (2.0 * C1**2) * (1.0 + Sc / S - Oz * ts["T_lt"]) ** 2 * ts["T_abs"] * (ts["T_tidal"] / ts["T_lt"]) ** 2
    return (1.0 + S / Sc) / (1.0 + sg * (S + Sc) / L) * T_depl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spectrum", choices=["detweiler", "leaver"], default="detweiler")
    ap.add_argument("--runs", default="all")
    ap.add_argument("--rtol", type=float, default=1e-10)
    ap.add_argument("--frame", default=None, help="default: bh (locked runs), inertial (unlocked runs)")
    ap.add_argument("--method", default="auto")
    ap.add_argument("--tmax", type=float, default=None, help="duration in units of T_align,0 / T_abs,0")
    ap.add_argument("--save", default=None, help="directory for the .npz solutions")
    ap.add_argument("--printed", action="store_true",
                    help="use the rounded (q, a) printed in Table 1 instead of the recipes that define the runs")
    args = ap.parse_args()
    if args.spectrum == "leaver":
        from gravatom.leaver import LeaverTable
        spectrum = LeaverTable.load()
    else:
        spectrum = Detweiler()
    names = list(TABLE_RUNS) if args.runs == "all" else args.runs.split(",")
    print(f"spectrum: {spectrum.name};  numba: {HAVE_NUMBA}")
    total = 0.0
    for name in names:
        sy, c0 = table_system(name, spectrum=spectrum, printed=args.printed)
        ts = sy.timescales()
        locked = TABLE_RUNS[name]["regime"] == "locked"
        unit, uname = (T_align0(sy), "T_align,0") if locked else (ts["T_abs"], "T_abs,0")
        T = (args.tmax if args.tmax else (10.0 if locked else 100.0)) * unit
        # The node-locked frames lose efficiency (and eventually stop) when sin(beta) becomes
        # comparable with the nutation amplitude, which every unlocked run does on its way to
        # (anti-)alignment: the unlocked runs are therefore integrated in the inertial formulation.
        frame = args.frame or ("bh" if locked else "inertial")
        rtol = args.rtol
        kw = {"align_stop": 1e-6} if frame == "inertial" else {}
        B0 = (ts["S0"] + sy.cloud_spin(c0)) / ts["L_star"]      # with |S_c,0| of the initial state
        print(f"\n== {name}: q = {sy.q:.6g}, a = {sy.a_orb:.6g} M_0 = {ts['a_over_rc']:.3g} r_c0, "
              f"B_0 = {B0:.4g}, S_c0/L_* = {ts['Sc0'] / ts['L_star']:.4g}, S_0/L_* = {ts['S0'] / ts['L_star']:.4g}, "
              f"T_lt,0/T_tidal,0 = {ts['T_lt'] / ts['T_tidal']:.4g}")
        print(f"   t_max = {T / unit:.3g} {uname} = {T / ts['T_lt']:.3g} T_lt,0;  frame = {frame}, rtol = {rtol:g}", flush=True)
        t0 = time.time()
        s = sy.integrate(c0, T, frame, rtol=rtol, n_out=600, method=args.method, **kw)
        wall = time.time() - t0
        cpu = s.info["cpu_time"]
        total += cpu
        c = s.conservation
        key, val = TABLE_RUNS[name]["final"]
        got = s.X[-1] if key == "X_f" else s.cos_beta_mean[-1]
        print(f"   {s.info['message']} at t = {s.t[-1] / unit:.4g} {uname};  {s.info['n_steps']} steps "
              f"({s.info['n_rejected']} rejected), CPU {cpu:.1f} s (wall {wall:.1f} s)")
        print(f"   final: X = {s.X[-1]:.5g}, cos beta = {s.cos_beta[-1]:.6f}, atilde = {s.atilde[-1]:.5f}, "
              f"M/M_0 = {s.M[-1]:.5f}   [Table 1: {key} ~ {val}; this run: {got:.4g}]")
        print("   max deviations over all steps: M+M_c {:.1e}, |J| {:.1e}, J vector {}, L_* {:.1e}, K {:.1e};  "
              "spectrum surrogate error {:.1e}".format(
                  c["M_tot"], c["J"], "-" if c["J_vec"] is None else f"{c['J_vec']:.1e}", c["L_star"], c["K"],
                  s.info["spectrum_surrogate_error"]), flush=True)
        if args.save:
            os.makedirs(args.save, exist_ok=True)
            s.save(os.path.join(args.save, f"{name}-{frame}-{args.spectrum}-{rtol:g}.npz"))
    print(f"\ntotal CPU time: {total:.0f} s")


if __name__ == "__main__":
    main()
