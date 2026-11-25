"""Timescale competition: alignment vs GW inspiral (Sec. 6, fig:alignment-merger).

All quantities refer to the current state of a ``|211>`` cloud (``m_a = 1``)
with the BH on its threshold; units of the *current* BH mass ``M = 1``
(``a`` is ``a/M``), ``X = M_c/M``, ``e = 0``.

Every ratio is available in three modes:

``"printed"``    the closed form as printed in the paper;
``"assembled"``  the same approximation level (eqn:T_align-small,
                 eqn:Talign-unlocked at small backreaction, eqn:T_align-strong)
                 but assembled from the timescale *definitions*
                 (eqn:T_tidal, eqn:T_lt, eqn:T_abs through the spectrum,
                 eqn:T_merger with ``M + M_c = (1+X) M``, exact ``a_Omega``);
``"full"``       the full alignment timescales eqn:T_align (with
                 ``Omega_z T_lt``, geodetic term and ``B``) and
                 eqn:Talign-unlocked (with ``L_*``).

Boundary lines of Fig. 6: :func:`a_crossover` (dashed, left),
:func:`a_Omega_line` (dashed, right), :func:`a_Sc_equals_L` (dash-dotted),
:func:`a_hyperfine_line` (dotted), :func:`a_inside_cloud` (gray).

Two evaluation choices concern the large-backreaction (right) panel:

``c3="constant"`` (default) or ``"alpha"``
    the constant ``C_3 = (sqrt(2 m_a) C_1 alpha^7 T_lt/M)^{2/7}`` of the
    printed ``a_Omega`` (below eqn:T_align-small).  With eqn:T_lt on the
    threshold it equals ``[27 (1 + 4 alpha^2)]^{2/7}`` for ``|211>``: the
    paper quotes its ``alpha -> 0`` value, ``C_3 ~ 2.6`` (2.564), which is
    ``"constant"``; ``"alpha"`` evaluates the definition at the actual
    ``alpha`` (2.675 at ``alpha = 0.2``), which is what the published Fig. 6
    draws.  Used by the ``"printed"`` mode only (``"assembled"`` solves the
    definition of ``a_Omega`` exactly).
:func:`a_Sc_equals_L` ``mode="assembled"`` (default) or ``"printed"``
    the ``S_c = L_*`` line from the definitions,
    ``a/M = (X/alpha)^2 (1+q)/(q^2 (1+X)^3)``, or at leading order in ``X``
    like the printed ratio formulas, ``(X/alpha)^2 (1+q)/q^2`` (what the
    published figure draws; 3% higher in ``a`` at ``X = 0.01``).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar

from . import timescales as ts
from .locked import Locked
from .unlocked import T_align_unlocked

__all__ = [
    "Sc_over_S", "ratio_locked_merger", "ratio_unlocked_merger", "crossover_ratio", "a_from_ratio", "a_crossover",
    "ratio_crossover_merger", "ratio_strong_merger", "ratio_strong_min", "a_min_strong",
    "a_Omega_line", "a_Sc_equals_L", "a_hyperfine_line", "a_inside_cloud",
    "alignment_merger_map", "T_align_strong_min_years", "C3_value",
]

N, L_, M_ = 2, 1, 1                      # |211>
C1 = ts.tidal_C1(N, L_)


def Sc_over_S(alpha, X, spectrum=None):
    """``S_c/S`` for the BH on the |211> threshold: ``X (1+4 alpha^2)/(4 alpha^2)`` for eqn:threshold."""
    return ts.Sc_over_S_threshold(alpha, X, N, L_, spectrum)


def _vec(f):
    return np.vectorize(f, otypes=[float])


# ---------------------------------------------------------------------------
# Small backreaction (left panel)
# ---------------------------------------------------------------------------
def ratio_locked_merger(alpha, a, q, X, mode="printed", spectrum=None):
    """``T_align/T_merger`` in the locked regime, eqn:ratio-locked-merger."""
    alpha, a, q, X = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (alpha, a, q, X)))
    r = Sc_over_S(alpha, X, spectrum)
    if mode == "printed":   # eqn:ratio-locked-merger
        return 1024 / 1215 * (1 + q) / q * (1 + r) ** 2 * (1 + 1 / r) * a**2 * alpha**10 / (1 + 4 * alpha**2)
    Tm = ts.T_merger(a, q, 1 + X)
    if mode == "assembled":  # eqn:T_align-small from the definitions
        Ttid = ts.T_tidal(alpha, q, a, X)
        Tlt = ts.T_lt_threshold(alpha, N, L_, None, 1.0, spectrum)
        Tab = ts.T_abs(alpha, N, L_, None, 1.0, spectrum)
        Tdepl = M_ / (2 * C1**2) * (1 + r) ** 2 * Tab * (Ttid / Tlt) ** 2
        return (1 + 1 / r) * Tdepl / Tm
    if mode == "full":       # eqn:T_align with Omega_z T_lt and B
        f = _vec(lambda al, aa, qq, XX: Locked(al, XX, 1.0, qq, aa, spectrum=spectrum).T_align())
        return f(alpha, a, q, X) / Tm
    raise ValueError(mode)


def ratio_unlocked_merger(alpha, a, q, X, mode="printed", spectrum=None):
    """``T_align/T_merger`` in the unlocked regime, eqn:ratio-unlocked-merger."""
    alpha, a, q, X = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (alpha, a, q, X)))
    r = Sc_over_S(alpha, X, spectrum)
    if mode == "printed":   # eqn:ratio-unlocked-merger
        return 3072 / 5 * q * (1 + q) / r * a**-4 * (1 + 4 * alpha**2) / alpha**10
    Tm = ts.T_merger(a, q, 1 + X)
    Tab = ts.T_abs(alpha, N, L_, None, 1.0, spectrum)
    if mode == "assembled":  # small backreaction: T_align = (S/S_c) T_abs
        return Tab / r / Tm
    if mode == "full":       # eqn:Talign-unlocked with L_* (m' = +1)
        S = ts.spec_threshold(spectrum, N, L_, M_, alpha)
        Sc = X / alpha
        return T_align_unlocked(S, Sc, ts.L_star(q, a, 1 + X), +1, Tab) / Tm
    raise ValueError(mode)


def crossover_ratio(alpha, X, spectrum=None):
    """``T_lt/T_tidal = (1 + S_c/S)^{3/2} / (sqrt(2/m_a) C_1)`` where the locked and
    unlocked small-backreaction ``T_align`` coincide (Sec. 6; dashed line, Fig. 6 left)."""
    return (1 + Sc_over_S(alpha, X, spectrum)) ** 1.5 / (math.sqrt(2.0 / M_) * C1)


def a_from_ratio(alpha, q, X, ratio_lt_tidal, spectrum=None):
    """Semi-major axis at which ``T_lt/T_tidal = ratio_lt_tidal`` (eqn:T_tidal, eqn:T_lt; e = 0)."""
    Tlt = ts.T_lt_threshold(alpha, N, L_, None, 1.0, spectrum)
    return (Tlt * q * (1 + np.asarray(X, float)) / (np.asarray(alpha, float) ** 3 * ratio_lt_tidal)) ** (1 / 3)


def a_crossover(alpha, q, X, spectrum=None):
    """Semi-major axis of the crossover line (dashed, Fig. 6 left).  The hatched band
    (a decade in ``T_lt/T_tidal`` on either side) is ``a_crossover * 10^(+-1/3)``."""
    return a_from_ratio(alpha, q, X, crossover_ratio(alpha, X, spectrum), spectrum)


def ratio_crossover_merger(alpha, q, X, mode="printed", spectrum=None):
    """eqn:ratio-crossover-merger: ``T_align/T_merger`` at the crossover.

    ``"assembled"`` evaluates the assembled unlocked (= locked) ratio at
    :func:`a_crossover` (no small-alpha expansion, ``(1+X)`` factors kept)."""
    alpha, q, X = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (alpha, q, X)))
    r = Sc_over_S(alpha, X, spectrum)
    if mode == "printed":
        return 0.035 * (1 + q) / q ** (1 / 3) * (1 + r) * (1 + 1 / r) * (alpha / 0.2) ** (10 / 3)
    if mode == "assembled":
        return ratio_unlocked_merger(alpha, a_crossover(alpha, q, X, spectrum), q, X, "assembled", spectrum)
    raise ValueError(mode)


# ---------------------------------------------------------------------------
# Large backreaction (right panel)
# ---------------------------------------------------------------------------
def C3_value(alpha=0.0, c3="constant"):
    """``C_3 = (sqrt(2 m_a) C_1 alpha^7 T_lt/M)^{2/7}`` of the printed ``a_Omega``
    (``|211>``, eqn:T_lt on the threshold, i.e. ``[27 (1 + 4 alpha^2)]^{2/7}``):
    ``c3="constant"`` its ``alpha -> 0`` value 2.564 (quoted as 2.6), ``"alpha"``
    at the given ``alpha``."""
    if c3 == "constant":
        return ts.C3(N, L_)
    if c3 == "alpha":
        return ts.C3(N, L_, alpha)
    raise ValueError("c3 must be 'constant' or 'alpha'")


def a_Omega_line(alpha, X, q=None, mode="printed", spectrum=None, c3="constant"):
    """``a_Omega`` (dashed line, Fig. 6 right): printed form (with ``C_3`` per
    ``c3``, see the module docstring) or, with ``q``, the exact definition (Sec. 3.6)."""
    r = Sc_over_S(alpha, X, spectrum)
    if mode == "printed":
        return ts.a_Omega_printed(alpha, X, r, C3_value=C3_value(alpha, c3))
    return ts.a_Omega(alpha, X, r, q, 0.0, N, L_, 1.0, spectrum)


def ratio_strong_merger(alpha, a, X, q=None, mode="printed", spectrum=None, c3="constant"):
    """eqn:ratio-strong-merger: ``256X/(5 alpha) (T_abs/M) (M/a)^{9/2} [1+(a/a_Omega)^{7/2}]^2``.

    ``"printed"``: as printed, ``T_abs`` from eqn:T-abs-explicit and the printed
    ``a_Omega`` with ``C_3`` per ``c3``;
    ``"assembled"`` (needs ``q``): eqn:T_align-strong / eqn:T_merger from the
    definitions (keeps ``(1+q)^{3/2} (1+X)^{3/2}``, exact ``a_Omega``);
    ``"full"`` (needs ``q``): full eqn:T_align (incl. geodetic) / eqn:T_merger."""
    alpha, a, X = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (alpha, a, X)))
    if mode == "printed":
        aO = a_Omega_line(alpha, X, mode="printed", spectrum=spectrum, c3=c3)
        return 256 * X / (5 * alpha) * ts.T_abs_explicit(alpha, "211") * a**-4.5 * (1 + (a / aO) ** 3.5) ** 2
    if q is None:
        raise ValueError("mode %r needs q" % mode)
    Tm = ts.T_merger(a, q, 1 + X)
    if mode == "assembled":
        aO = a_Omega_line(alpha, X, q, "exact", spectrum)
        ScL = ts.Sc_over_L(alpha, X, q, a)
        Tdepl = ScL**2 * (1 + (a / aO) ** 3.5) ** 2 * ts.T_abs(alpha, N, L_, None, 1.0, spectrum)
        return Tdepl / ScL / Tm
    if mode == "full":
        f = _vec(lambda al, aa, XX: Locked(al, XX, 1.0, q, aa, spectrum=spectrum).T_align())
        return f(alpha, a, X) / Tm
    raise ValueError(mode)


def a_min_strong(alpha, X, c3="constant"):
    """Minimiser of the printed eqn:ratio-strong-merger: ``a = a_Omega (9/5)^{2/7}``."""
    return a_Omega_line(alpha, X, c3=c3) * (9 / 5) ** (2 / 7)


def ratio_strong_min(alpha, X, mode="printed", spectrum=None, c3="constant"):
    """eqn:ratio-strong-min (``"printed"``) or the numerical minimum over ``a``
    of the printed eqn:ratio-strong-merger (``"minimized"``, with ``C_3`` per ``c3``)."""
    alpha, X = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (alpha, X)))
    r = Sc_over_S(alpha, X, spectrum)
    if mode == "printed":
        return 0.40 * (1 + r) ** (9 / 7) * (X / 0.1) ** (-2 / 7) * (alpha / 0.2) ** (22 / 7)
    if mode == "minimized":
        def one(al, XX):
            aO = float(a_Omega_line(al, XX, spectrum=spectrum, c3=c3))
            res = minimize_scalar(lambda la: math.log(float(ratio_strong_merger(al, math.exp(la), XX,
                                                                                spectrum=spectrum, c3=c3))),
                                  bracket=(math.log(0.5 * aO), math.log(aO), math.log(3 * aO)),
                                  tol=1e-12)
            return math.exp(res.fun)
        return _vec(one)(alpha, X)
    raise ValueError(mode)


def T_align_strong_min_years(alpha, X, q, M_in_Msun, mode="printed", c3="constant"):
    """``(T_align, T_merger)`` in years at the minimum of eqn:ratio-strong-merger
    (``a = a_Omega (9/5)^{2/7}``), using eqn:T_align-strong and eqn:T_merger
    (the example at the end of Sec. 6)."""
    a = float(a_min_strong(alpha, X, c3))
    ScL = float(ts.Sc_over_L(alpha, X, q, a))
    aO = float(a_Omega_line(alpha, X, c3=c3))
    Tab = float(ts.T_abs_explicit(alpha, "211")) if mode == "printed" else float(ts.T_abs(alpha))
    T_align = ScL * (1 + (a / aO) ** 3.5) ** 2 * Tab
    Tm = float(ts.T_merger(a, q, 1 + X))
    return float(ts.to_years(T_align, M_in_Msun)), float(ts.to_years(Tm, M_in_Msun)), a


# ---------------------------------------------------------------------------
# Other boundary lines of Fig. 6
# ---------------------------------------------------------------------------
def a_Sc_equals_L(alpha, q, X, mode="assembled"):
    """``S_c = L_*`` (dash-dotted, Fig. 6 right).

    ``mode="assembled"`` (default): from the definitions (eqn:orbital-definitions
    with ``M + M_c = (1+X) M`` and ``S_c = X M^2/alpha``),
    ``a/M = (X/alpha)^2 (1+q)/(q^2 (1+X)^3)``;
    ``mode="printed"``: at leading order in ``X``, like the printed ratio
    formulas of Sec. 6, ``a/M = (X/alpha)^2 (1+q)/q^2`` (the line drawn in the
    published figure)."""
    alpha, q, X = (np.asarray(v, dtype=float) for v in (alpha, q, X))
    if mode == "printed":
        return (X / alpha) ** 2 * (1 + q) / (q * q)
    if mode == "assembled":
        return (X / alpha) ** 2 * (1 + q) / (q * q * (1 + X) ** 3)
    raise ValueError(mode)


def a_hyperfine_line(alpha, q, X, mode="printed", spectrum=None):
    """Hyperfine resonance ``Omega = E_211 - E_210`` (dotted), eqn:a-hyperfine."""
    if mode == "printed":
        return ts.a_hyperfine_printed(alpha, q, X)
    return ts.a_hyperfine(alpha, q, X, 1.0, spectrum)


def a_inside_cloud(alpha, n=2):
    """Companion inside the cloud: ``a < n^2 M/alpha^2`` (gray region)."""
    return ts.a_cloud(alpha, n)


def alignment_merger_map(alpha, a, X=0.01, q=1.0, panel="small", mode="printed", spectrum=None, c3="constant"):
    """``T_align/T_merger`` on a grid (``alpha``, ``a`` broadcastable) as in Fig. 6.

    ``panel="small"``: eqn:ratio-locked-merger above the crossover line
    (``a > a_crossover``), eqn:ratio-unlocked-merger below it.
    ``panel="large"``: eqn:ratio-strong-merger (``q`` used only by non-printed
    modes; ``c3`` only by the printed one)."""
    alpha, a = np.broadcast_arrays(np.asarray(alpha, float), np.asarray(a, float))
    if panel == "small":
        locked = a > a_crossover(alpha, q, X, spectrum)
        return np.where(locked, ratio_locked_merger(alpha, a, q, X, mode, spectrum),
                        ratio_unlocked_merger(alpha, a, q, X, mode, spectrum))
    if panel == "large":
        return ratio_strong_merger(alpha, a, X, q, mode, spectrum, c3)
    raise ValueError(panel)
