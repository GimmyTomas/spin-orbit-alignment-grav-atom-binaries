#!/usr/bin/env python3
"""Run every symbolic verification script and summarise the results.

    python symbolic/run_all.py            # everything
    python symbolic/run_all.py -j 4       # four scripts at a time
    python symbolic/run_all.py locked     # only scripts whose name contains "locked"

Exit code 0 iff every script exits with code 0 (i.e. no check printed [FAIL]).
The full output of each script is written to ``symbolic/output/<script>.log``.

After the summary table the script lists every ``[NOTE]`` line, grouped by
script: they record, with numbers, where a statement printed in the paper
differs from what its own definitions give, or where an approximation of the
paper stops being accurate (each next to a regular check of the correct
statement).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TAGS = ("SYM ", "NUM ", "VAL ", "VAL~", "NOTE", "FAIL")

# Paper order (scripts not listed here are appended alphabetically).
ORDER = [
    "check_setup", "check_tidal_perturbation", "check_timescales",
    "check_noninertial_schrodinger", "check_backreaction",
    "check_frame_kinematics", "check_master_equations",
    "check_locked_elimination", "check_locked_reduced",
    "check_locked_final_state", "check_locked_timescales",
    "check_unlocked_spectrum", "check_unlocked_evolution",
    "check_unlocked_final_state", "check_unlocked_timescales",
    "check_orbit_flip", "check_merger_competition", "check_leaver_recurrence",
]


def discover(patterns):
    scripts = sorted(glob.glob(os.path.join(HERE, "check_*.py")))
    names = [os.path.splitext(os.path.basename(s))[0] for s in scripts]
    key = lambda n: (ORDER.index(n) if n in ORDER else len(ORDER), n)
    names.sort(key=key)
    if patterns:
        # a pattern matches whole underscore-separated words: "locked" does not select "unlocked"
        def hit(n, p):
            return re.search(r"(?:^|_)" + re.escape(p) + r"(?:_|$)", n) is not None or p == n
        names = [n for n in names if any(hit(n, p) for p in patterns)]
    return names


def run_one(name):
    t0 = time.time()
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    proc = subprocess.run([sys.executable, os.path.join(HERE, name + ".py")],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, env=env)
    out = proc.stdout
    os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
    with open(os.path.join(HERE, "output", name + ".log"), "w") as fh:
        fh.write(out)
    counts = {t: len(re.findall(r"^\[" + re.escape(t) + r"\]", out, flags=re.M)) for t in TAGS}
    fails = re.findall(r"^\[FAIL\].*$", out, flags=re.M)
    notes = re.findall(r"^\[NOTE\].*$", out, flags=re.M)
    return name, proc.returncode, counts, fails, notes, time.time() - t0, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patterns", nargs="*", help="run only scripts whose name contains one of these")
    ap.add_argument("-j", "--jobs", type=int, default=1, help="scripts to run in parallel")
    ap.add_argument("-v", "--verbose", action="store_true", help="echo the full output of each script")
    args = ap.parse_args()

    names = discover(args.patterns)
    if not names:
        print("no scripts selected")
        return 1
    t0 = time.time()
    results = {}
    with cf.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = {pool.submit(run_one, n): n for n in names}
        for fut in cf.as_completed(futs):
            name, rc, counts, fails, notes, dt, out = fut.result()
            results[name] = (rc, counts, fails, notes, dt)
            status = "ok  " if rc == 0 else "FAIL"
            nchk = sum(v for k, v in counts.items() if k != "NOTE")
            print(f"  {status} {name:34s} {nchk:4d} checks  {dt:7.1f} s", flush=True)
            if args.verbose:
                print(out)

    print()
    print("=" * 92)
    print(f"{'script':34s} {'SYM':>5s} {'NUM':>5s} {'VAL':>5s} {'VAL~':>5s} {'NOTE':>5s} {'FAIL':>5s} {'time':>9s}  status")
    print("-" * 92)
    tot = {t: 0 for t in TAGS}
    bad = []
    for n in names:
        rc, c, fails, notes, dt = results[n]
        for t in TAGS:
            tot[t] += c[t]
        ok = rc == 0 and c["FAIL"] == 0
        if not ok:
            bad.append(n)
        print(f"{n:34s} {c['SYM ']:5d} {c['NUM ']:5d} {c['VAL ']:5d} {c['VAL~']:5d} {c['NOTE']:5d} {c['FAIL']:5d} {dt:8.1f}s  {'PASS' if ok else 'FAIL'}")
    print("-" * 92)
    print(f"{'total':34s} {tot['SYM ']:5d} {tot['NUM ']:5d} {tot['VAL ']:5d} {tot['VAL~']:5d} {tot['NOTE']:5d} {tot['FAIL']:5d} {time.time() - t0:8.1f}s")
    print("=" * 92)
    if tot["NOTE"]:
        print(f"\n[NOTE] lines ({tot['NOTE']}): statements of the paper that differ from what its definitions give, "
              "or approximations quantified")
        for n in names:
            notes = results[n][3]
            if notes:
                print(f"\n  {n}:")
                for line in notes:
                    print("    " + line)
    for n in bad:
        rc, c, fails, notes, dt = results[n]
        print(f"\n{n}: exit code {rc}")
        for line in fails:
            print("   ", line)
        if rc != 0 and not fails:
            print(f"    (crashed or exited abnormally -- see symbolic/output/{n}.log)")
    print("\nRESULT:", "ALL PASS" if not bad else f"{len(bad)} script(s) FAILED")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
