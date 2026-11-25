#!/usr/bin/env python3
r"""Build, or check, the shipped tables of the Leaver spectrum (``gravatom/data``).

Build (from scratch)::

    python validation/build_leaver_tables.py                 # (n, l) = (2, 1):  8 min on 10 cores
    python validation/build_leaver_tables.py --nl 3 2        # (3, 2) quintuplet: 24 min on 8 cores

Check a shipped table against fresh solutions at random off-grid points::

    python validation/build_leaver_tables.py --check 40
    python validation/build_leaver_tables.py --nl 3 2 --check 40

(Leaver's continued fraction is used wherever it needs fewer than
``--check-cf-depth`` terms, the direct solver elsewhere.  A build ends with the
same test at ``--selftest`` points and records the measured accuracy in the
table, together with the build time.)

What the build does
-------------------
For every ``m`` of the multiplet the frequency ``omega_{nlm}`` is solved on a
tensor grid of Chebyshev nodes in ``(alpha, arcsin atilde)`` with
:func:`gravatom.leaver.solve_omega`, each column (fixed spin) being followed
from the smallest ``alpha`` upwards with a predictor from the previous nodes
(branch tracking).  The nodes are solved with the direct-integration solver,
whose cost is independent of ``alpha``; every node at which Leaver's continued
fraction needs at most ``--cf-depth`` terms is *also* checked against the
continued fraction (one Newton step from the direct solution: the distance
between the two roots is stored in the table and summarised at the end).
``--method cf`` builds the whole table with the continued fraction instead
(days of CPU time at alpha ~ 0.01).

The table stores the raw frequencies (decimal strings, all significant
digits) and the normalised fields that :class:`gravatom.leaver.LeaverTable`
interpolates; see its docstring.
"""
import argparse
import json
import math
import multiprocessing
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402

from gravatom import leaver as L  # noqa: E402

DEFAULT_GRID = {(2, 1): (48, 40), (3, 2): (48, 40)}


def solve_column(task):
    """All alpha nodes of one (m, spin) column, followed from small alpha."""
    n, l, m, j, theta, alphas, digits, method, cf_cap = task
    atilde = math.sin(theta)
    out = []
    hist = []
    t0 = time.time()
    for alpha in alphas:
        alpha = float(alpha)
        x = math.log(alpha)
        D = L.required_digits(n, l, alpha, digits, atilde_min=max(atilde, 1e-3))
        with mp.workdps(D + 12):
            al = mp.mpf(alpha)
            if hist:
                eps = L._extrapolate(hist, mp.mpf(x))
                guess = L._denormalised(n, eps, al)
                err = al**5 * max(abs(eps - hist[-1][1]), mp.mpf("1e-6")) / 10
            elif alpha <= L.ALPHA_HYDROGENIC:
                guess, err = L.hydrogenic_omega(n, l, m, al, atilde), al**6
            else:
                guess, err = None, None
            try:
                w, info = L.solve_omega(n, l, m, alpha, atilde, digits=digits, method=method,
                                        guess=guess, guess_error=err, full_output=True)
            except (L.BranchError, RuntimeError, ZeroDivisionError):
                w, info = L.solve_omega(n, l, m, alpha, atilde, digits=digits, method=method,
                                        full_output=True)
            hist.append((mp.mpf(x), L._normalised(n, w, al)))
            shift = float("nan")
            q = mp.sqrt(al * al - mp.re(w) ** 2)
            depth = L.cf_depth(q, mp.sqrt(1 - mp.mpf(atilde) ** 2), D)
            if info["method"] == "direct" and depth <= cf_cap:
                dw = L.cf_newton_shift(w, n, l, m, alpha, atilde, digits=D)
                shift = float(abs(dw) / abs(mp.im(w)))
            out.append((mp.nstr(mp.re(w), D + 6), mp.nstr(mp.im(w), D + 6), D, info["method"], shift))
    return (m, j, out, time.time() - t0)


def node_fields(n, l, ms, a_nodes, th_nodes, wre, wim):
    """Normalised fields (see LeaverTable) from the raw frequencies."""
    names = ["eps0"] + [f"h{m:+d}" for m in ms if m] + [f"lnG{m:+d}" for m in ms]
    F = np.zeros((len(names), len(a_nodes), len(th_nodes)))
    kappa = mp.mpf(2) / (n**3 * l * (l + mp.mpf(1) / 2) * (l + 1))
    margin = float("inf")
    with mp.workdps(80):
        for ix, alpha in enumerate(a_nodes):
            alpha = float(alpha)
            al = mp.mpf(alpha)
            for iy, th in enumerate(th_nodes):
                atilde = math.sin(th)
                at = mp.mpf(atilde)
                Om = at / (2 * (1 + mp.sqrt(1 - at * at)))
                E = {m: mp.mpf(wre[k][ix][iy]) for k, m in enumerate(ms)}
                G = {m: mp.mpf(wim[k][ix][iy]) for k, m in enumerate(ms)}
                F[0, ix, iy] = float((E[0] / al - 1 + al * al / (2 * n * n)) / al**4)
                for m in ms:
                    if m:
                        F[names.index(f"h{m:+d}"), ix, iy] = float((E[m] - E[0]) / (kappa * m * at * al**6))
                    ratio = G[m] / (m * Om - E[m])
                    margin = min(margin, float(abs(m * Om - E[m]) / al))
                    F[names.index(f"lnG{m:+d}"), ix, iy] = math.log(
                        float(ratio) / L.detweiler_scale(n, l, m, alpha, atilde, float(E[m])))
    return names, F, margin


def build(args):
    n, l = args.nl
    ms = list(range(l, -l - 1, -1))
    nx, ny = args.grid or DEFAULT_GRID.get((n, l), (40, 28))
    a_nodes = L.chebyshev_nodes(args.alpha[0], args.alpha[1], nx)
    th_nodes = L.chebyshev_nodes(0.0, math.asin(args.atilde_max), ny)
    tasks = [(n, l, m, j, th_nodes[j], list(a_nodes), args.digits, args.method, args.cf_depth)
             for j in range(ny) for m in ms]
    # the most expensive columns (near-extremal spin) first
    tasks.sort(key=lambda t: -t[4])
    print(f"Leaver table (n, l) = ({n}, {l}): {nx} x {ny} Chebyshev nodes in (alpha, arcsin atilde), "
          f"alpha in {args.alpha}, atilde in [0, {args.atilde_max}]; {len(tasks)} columns, "
          f"{len(tasks) * nx} solutions, {args.jobs} processes", flush=True)
    wre = [[[None] * ny for _ in range(nx)] for _ in ms]
    wim = [[[None] * ny for _ in range(nx)] for _ in ms]
    digs = np.zeros((len(ms), nx, ny), int)
    shifts = np.full((len(ms), nx, ny), np.nan)
    is_cf = np.zeros((len(ms), nx, ny), bool)
    t0 = time.time()
    cpu = 0.0
    with multiprocessing.Pool(args.jobs) as pool:
        for done, (m, j, out, dt) in enumerate(pool.imap_unordered(solve_column, tasks), 1):
            k = ms.index(m)
            cpu += dt
            for ix, (re_, im_, D, meth, shift) in enumerate(out):
                wre[k][ix][j], wim[k][ix][j] = re_, im_
                digs[k, ix, j], shifts[k, ix, j], is_cf[k, ix, j] = D, shift, meth == "cf"
            print(f"  [{done:3d}/{len(tasks)}] m={m:+d} atilde={math.sin(th_nodes[j]):.6f} "
                  f"column {dt:6.1f} s   elapsed {time.time() - t0:6.0f} s", flush=True)
    wall = time.time() - t0
    names, F, margin = node_fields(n, l, ms, a_nodes, th_nodes, wre, wim)
    checked = np.isfinite(shifts)
    meta = dict(
        n=n, l=l, ms=ms, alpha_range=list(args.alpha), atilde_max=args.atilde_max,
        grid=[nx, ny], digits_gamma=args.digits, method=args.method,
        build_wall_seconds=round(wall, 1), build_cpu_seconds=round(cpu, 1), processes=args.jobs,
        cf_crosscheck_depth=args.cf_depth, cf_crosscheck_nodes=int(checked.sum()),
        cf_crosscheck_max_shift_over_gamma=(float(np.nanmax(shifts)) if checked.any() else None),
        min_threshold_distance=margin,
        mpmath=mp.__version__, numpy=np.__version__, date=time.strftime("%Y-%m-%d"),
        description="Quasi-bound-state frequencies M*omega_{nlm} of a massive scalar on Kerr; "
                    "fields[field, i_alpha, i_theta] on Chebyshev-Gauss nodes in alpha and "
                    "theta = arcsin(atilde); see gravatom.leaver.LeaverTable.",
    )
    out = args.out or L.LeaverTable.path(n, l)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(
        out, meta=json.dumps(meta), alpha_nodes=a_nodes, theta_nodes=th_nodes, fields=F,
        field_names=np.array(names), omega_re=np.array(wre), omega_im=np.array(wim),
        omega_digits=digs, cf_shift_over_gamma=shifts)
    print(f"build time: {wall:.0f} s wall ({cpu:.0f} s CPU on {args.jobs} processes)")
    if checked.any():
        print(f"continued-fraction cross-check at {int(checked.sum())} of {checked.size} solutions "
              f"(depth <= {args.cf_depth}): max |omega_CF - omega_direct|/|Gamma| = {np.nanmax(shifts):.2e}")
    print(f"closest approach of a node to a superradiant threshold: |m Omega_+ - E|/alpha = {margin:.2e}")
    print(f"written {out} ({os.path.getsize(out) / 1e3:.0f} kB)")
    cheb_report(out)
    if args.selftest:
        # record the accuracy measured at random off-grid points in the table itself
        record_accuracy(out, run_check(out, args, args.selftest))
    return 0


def cheb_report(path):
    """Decay of the Chebyshev coefficients: an estimate of the interpolation error."""
    tab = L.LeaverTable.load(path)
    (t,) = tab._mult.values()
    print("Chebyshev tails (max |coefficient| in the last two rows/columns, relative to the largest):")
    for f, name in enumerate(t.names):
        c = np.abs(t.cheb[f])
        scale = max(c.max(), 1e-300)
        print(f"   {name:7s} tail in alpha: {c[-2:, :].max() / scale:.1e}   "
              f"tail in arcsin(atilde): {c[:, -2:].max() / scale:.1e}")


def check_point(task):
    """Fresh solutions at one point; with the continued fraction when its depth allows."""
    n, l, alpha, atilde, digits, cf_cap = task
    D = L.required_digits(n, l, alpha, digits, atilde_min=max(atilde, 1e-3))
    depth = L.cf_depth(alpha**2 / n, math.sqrt(1.0 - atilde**2), D)
    method = "cf" if depth <= cf_cap else "direct"
    out = {}
    for m in range(l, -l - 1, -1):
        w = L.solve_omega(n, l, m, alpha, atilde, digits=digits, method=method)
        out[m] = (mp.nstr(mp.re(w), 60), mp.nstr(mp.im(w), 60))
    return alpha, atilde, out, method


def table_errors(tab, n, l, alpha, atilde, exact):
    """Relative errors of the table at one point: widths, splittings, binding energies."""
    ms = list(range(l, -l - 1, -1))
    Es, Gs = tab.multiplet(n, l, alpha, atilde)
    eG = eS = eE = 0.0
    with mp.workdps(60):
        E = {m: mp.mpf(exact[m][0]) for m in ms}
        G = {m: mp.mpf(exact[m][1]) for m in ms}
        for k, m in enumerate(ms):
            eG = max(eG, float(abs(Gs[k] / G[m] - 1)))
            eE = max(eE, float(abs(Es[k] - E[m]) / (mp.mpf(alpha) - E[m])))
            if m and atilde > 0:
                eS = max(eS, float(abs(tab.dE(n, l, m, 0, alpha, atilde) / (E[m] - E[0]) - 1)))
    return eG, eS, eE


def run_check(path, args, npoints):
    """Compare the table at ``path`` with fresh solutions at random points; returns a summary dict."""
    tab = L.LeaverTable.load(path)
    (n, l), = tab.multiplets()
    info = tab.info(n, l)
    rng = np.random.default_rng(args.seed)
    lo, hi = info["alpha_range"]
    pts = [(n, l, float(math.exp(rng.uniform(math.log(lo), math.log(hi)))),
            float(rng.uniform(0.0, info["atilde_max"])), args.digits, args.check_cf_depth)
           for _ in range(npoints)]
    print(f"checking {path} at {len(pts)} random points (seed {args.seed}; log-uniform in alpha, uniform in "
          f"atilde) against fresh solutions: Leaver's continued fraction where its depth is below "
          f"{args.check_cf_depth}, direct integration otherwise ...", flush=True)
    worst = [0.0, 0.0, 0.0]
    count = {"cf": 0, "direct": 0}
    t0 = time.time()
    with multiprocessing.Pool(args.jobs) as pool:
        for alpha, atilde, exact, method in pool.imap_unordered(check_point, pts):
            e = table_errors(tab, n, l, alpha, atilde, exact)
            worst = [max(a, b) for a, b in zip(worst, e)]
            count[method] += 1
            print(f"   alpha={alpha:.5f} atilde={atilde:.5f} [{method:6s}]  dGamma/Gamma={e[0]:.1e}  "
                  f"d(splitting)={e[1]:.1e}  d(mu-E)/(mu-E)={e[2]:.1e}", flush=True)
    print(f"max relative error: widths {worst[0]:.2e}, hyperfine splittings {worst[1]:.2e}, "
          f"binding energies {worst[2]:.2e}   ({count['cf']} points with the continued fraction, "
          f"{count['direct']} with direct integration; {time.time() - t0:.0f} s)")
    return dict(points=len(pts), points_continued_fraction=count["cf"], points_direct=count["direct"],
                seed=args.seed, max_rel_error_widths=worst[0], max_rel_error_splittings=worst[1],
                max_rel_error_binding_energies=worst[2])


def record_accuracy(path, res):
    """Store the summary of :func:`run_check` in the metadata of the table."""
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != "meta"}
        meta = json.loads(str(z["meta"]))
    meta["tested_accuracy"] = res
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)
    print(f"tested accuracy recorded in {path}")


def check(args):
    n, l = args.nl
    path = args.out or L.LeaverTable.path(n, l)
    res = run_check(path, args, args.check)
    ok = max(res["max_rel_error_widths"], res["max_rel_error_splittings"],
             res["max_rel_error_binding_energies"]) < args.tol
    if args.record and ok:
        record_accuracy(path, res)
    print("RESULT:", "ALL PASS" if ok else f"FAILED (tolerance {args.tol:g})")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nl", type=int, nargs=2, default=(2, 1), metavar=("N", "L"))
    ap.add_argument("--alpha", type=float, nargs=2, default=(0.01, 0.45), metavar=("MIN", "MAX"))
    ap.add_argument("--atilde-max", type=float, default=0.998)
    ap.add_argument("--grid", type=int, nargs=2, default=None, metavar=("NX", "NY"),
                    help="Chebyshev nodes in alpha and arcsin(atilde)")
    ap.add_argument("--digits", type=int, default=12, help="significant digits requested for Gamma")
    ap.add_argument("--method", choices=("direct", "cf", "auto"), default="direct")
    ap.add_argument("--cf-depth", type=int, default=30000,
                    help="cross-check with the continued fraction where its depth is below this")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--out", default=None, help="output/input .npz (default: the shipped table)")
    ap.add_argument("--check", type=int, default=0, metavar="K",
                    help="do not build: compare the table with K fresh solutions at random points")
    ap.add_argument("--check-cf-depth", type=int, default=1000000,
                    help="--check: use the continued fraction where its depth is below this")
    ap.add_argument("--record", action="store_true",
                    help="--check: store the measured accuracy in the metadata of the table")
    ap.add_argument("--selftest", type=int, default=40, metavar="K",
                    help="after a build, test the table at K random points and record the accuracy in it")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tol", type=float, default=1e-6)
    args = ap.parse_args()
    args.nl = tuple(args.nl)
    return check(args) if args.check else build(args)


if __name__ == "__main__":
    raise SystemExit(main())
