"""Tagged verification checks shared by every script in ``symbolic/``.

Each check prints one line and is recorded with one of the tags

* ``[SYM ]``  exact symbolic identity (SymPy reduced ``lhs - rhs`` to zero);
* ``[NUM ]``  identity verified numerically at high precision (default 40
  digits, several random points).  Used when a SymPy reduction is impractical,
  and as the automatic fallback of :meth:`Checker.sym`, so that a weakness of
  ``simplify`` can never masquerade as (or hide) a physics error;
* ``[VAL ]``  a rounded number quoted in the paper is reproduced to all its
  quoted significant figures;
* ``[VAL~]``  ... reproduced only to within one unit of the last quoted digit
  (counted as a pass, but listed in the summary);
* ``[NOTE]``  not a check: a quantitative record of where a statement printed
  in the paper differs from what its own definitions give, or where one of
  its approximations stops being accurate (next to a regular check of the
  correct statement; listed in the summary);
* ``[FAIL]``  mismatch (never expected).

Usage::

    from checklib.verify import Checker
    ck = Checker("Sec. 2.3 -- timescales")
    ck.sym("eqn:T_lt (211, threshold)", lhs, rhs)
    ck.val("eqn:T_lt 211 prefactor [yr]", value, "3.66e-7")
    raise SystemExit(ck.summary())
"""
from __future__ import annotations

import random
import sys
import time

import mpmath as mp
import sympy as sp

__all__ = ["Checker", "is_zero", "numeric_zero"]


def is_zero(expr) -> bool:
    """Try hard to reduce ``expr`` (scalar or Matrix) to zero symbolically."""
    if isinstance(expr, sp.MatrixBase):
        return all(is_zero(e) for e in expr)
    expr = sp.sympify(expr)
    if expr == 0:
        return True
    for f in (
        sp.expand,
        sp.simplify,
        lambda e: sp.simplify(sp.expand_trig(e)),
        lambda e: sp.simplify(sp.expand(e.rewrite(sp.exp))),
        lambda e: sp.radsimp(sp.together(e)),
        lambda e: sp.simplify(sp.factor(sp.together(e))),
    ):
        try:
            if f(expr) == 0:
                return True
        except Exception:  # a failed strategy is not a verdict
            pass
    return False


def numeric_zero(expr, ranges=None, digits=40, npoints=6, tol=None, seed=1234):
    """Evaluate ``expr`` at random points with ``digits`` working precision.

    ``ranges`` maps symbols to ``(lo, hi)`` intervals (default ``(0.1, 0.9)``).
    Returns ``(ok, worst)``, where ``worst`` is the largest |expr| relative to
    the natural scale of its terms.
    """
    if isinstance(expr, sp.MatrixBase):
        worst = mp.mpf(0)
        for e in expr:
            ok, w = numeric_zero(e, ranges, digits, npoints, tol, seed)
            worst = max(worst, w)
            if not ok:
                return False, worst
        return True, worst
    expr = sp.sympify(expr)
    ranges = dict(ranges or {})
    syms = sorted(expr.free_symbols, key=lambda s: s.name)
    rng = random.Random(seed)
    tol = mp.mpf(10) ** (-(digits - 12)) if tol is None else mp.mpf(tol)
    worst = mp.mpf(0)
    with mp.workdps(digits + 10):
        for _ in range(npoints):
            subs = {}
            for s in syms:
                lo, hi = ranges.get(s, (0.1, 0.9))
                subs[s] = sp.Rational(rng.randint(10**6, 10**7 - 1), 10**7) * (
                    sp.nsimplify(hi) - sp.nsimplify(lo)
                ) + sp.nsimplify(lo)
            val = sp.N(expr.subs(subs), digits + 10)
            # natural scale: sum of |terms| of the top-level sum
            terms = sp.Add.make_args(expr)
            scale = sum(abs(sp.N(t.subs(subs), 20)) for t in terms) or 1
            rel = mp.mpf(abs(sp.N(val / scale, digits + 10)))
            worst = max(worst, rel)
            if rel > tol:
                return False, worst
    return True, worst


def _sigfigs(quoted: str) -> int:
    mant = quoted.lower().split("e")[0].replace("-", "").replace("+", "")
    digits = mant.replace(".", "").lstrip("0")
    return max(len(digits), 1)


class Checker:
    def __init__(self, title: str):
        self.title = title
        self.records = []  # (tag, label, note)
        self.t0 = time.time()
        print("=" * 78)
        print(title)
        print("=" * 78)

    # ------------------------------------------------------------------ core
    def _rec(self, tag, label, note=""):
        self.records.append((tag, label, note))
        line = f"[{tag}] {label}"
        if note:
            line += f"   ({note})"
        print(line)
        sys.stdout.flush()
        return tag != "FAIL"

    def sym(self, label, lhs, rhs=0, note="", ranges=None, digits=40, exact_only=False):
        """Exact identity ``lhs == rhs`` (scalars or Matrices)."""
        diff = sp.sympify(lhs) - sp.sympify(rhs) if not isinstance(lhs, sp.MatrixBase) else lhs - rhs
        if is_zero(diff):
            return self._rec("SYM ", label, note)
        if exact_only:
            return self._rec("FAIL", label, (note + "; " if note else "") + "not reduced to zero symbolically")
        ok, worst = numeric_zero(diff, ranges=ranges, digits=digits)
        extra = f"symbolic reduction not achieved; {digits}-digit numeric residual {mp.nstr(worst, 3)}"
        return self._rec("NUM " if ok else "FAIL", label, (note + "; " if note else "") + extra)

    def num(self, label, value, target, rtol=1e-12, atol=0.0, note=""):
        """Numeric identity ``value == target`` to relative tolerance ``rtol``."""
        value, target = mp.mpmathify(value), mp.mpmathify(target)
        err = abs(value - target)
        ok = err <= atol + rtol * abs(target)
        rel = err / abs(target) if target != 0 else err
        return self._rec("NUM " if ok else "FAIL", label,
                         (note + "; " if note else "") + f"value {mp.nstr(value, 10)}, target {mp.nstr(target, 10)}, rel.err {mp.nstr(rel, 3)}")

    def val(self, label, value, quoted: str, note="", source="paper quotes"):
        """A rounded number quoted in the paper, e.g. ``quoted="3.66e-7"``.

        Passes ``[VAL ]`` if ``value`` rounds to the quoted figure, ``[VAL~]``
        if it is within one unit of the last quoted digit.  ``source`` words the
        message when the rounded target is not a number printed in the paper
        (e.g. ``source="expected"`` for a recomputed table entry).
        """
        value = float(value)
        q = float(quoted)
        sig = _sigfigs(quoted)
        rounded = float(f"{value:.{sig - 1}e}")
        import math
        unit = 10 ** (math.floor(math.log10(abs(q))) - (sig - 1)) if q != 0 else 0.0
        msg = (note + "; " if note else "") + f"computed {value:.6g}, {source} {quoted}"
        if math.isclose(rounded, q, rel_tol=1e-12):
            return self._rec("VAL ", label, msg)
        if abs(value - q) <= 1.0000001 * unit:
            return self._rec("VAL~", label, msg + " (within one unit of the last quoted digit)")
        return self._rec("FAIL", label, msg)

    def true(self, label, condition, kind="SYM ", note=""):
        """A logical statement that has been established (``kind`` = how)."""
        return self._rec(kind if bool(condition) else "FAIL", label, note)

    def fail(self, label, note=""):
        """Record an explicit discrepancy with the paper."""
        return self._rec("FAIL", label, note)

    def note(self, label, note=""):
        """Record a quantified caveat on a statement of the paper.

        ``[NOTE]`` lines are neither passes nor failures: they document, with
        numbers, where a printed statement differs from what the paper's own
        definitions give, or where an approximation of the paper stops being
        accurate (the correct statement being verified by a regular check next
        to it).  They are repeated in the summary.
        """
        return self._rec("NOTE", label, note)

    # --------------------------------------------------------------- summary
    def summary(self) -> int:
        n = sum(1 for tag, _, _ in self.records if tag != "NOTE")
        counts = {}
        for tag, _, _ in self.records:
            counts[tag] = counts.get(tag, 0) + 1
        nfail = counts.get("FAIL", 0)
        print("-" * 78)
        parts = ", ".join(f"{v} [{k}]" for k, v in sorted(counts.items()))
        print(f"{self.title}: {n} checks: {parts}   ({time.time() - self.t0:.1f} s)")
        for tag, label, note in self.records:
            if tag in ("FAIL", "VAL~", "NOTE"):
                print(f"   -> [{tag}] {label}: {note}")
        print("RESULT:", "ALL PASS" if nfail == 0 else f"{nfail} FAILED")
        return 0 if nfail == 0 else 1
