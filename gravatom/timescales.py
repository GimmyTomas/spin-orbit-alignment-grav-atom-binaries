"""Basic quantities and timescales of the paper (Secs. 2.1, 2.3, 3.6, 6).

Units: ``G = c = hbar = 1`` and, in the numerical code, ``M_0 = 1`` (initial BH
mass).  Every timescale is returned in units of ``M_0``; the argument ``M``
is the *current* BH mass in units of ``M_0`` (default 1), and ``alpha = mu M``
is the current fine-structure constant.  :func:`to_years` converts to years.

Spectrum objects (see :mod:`gravatom.spectrum`) return ``M*E`` and
``M*Gamma``; every function that needs energies or widths takes an optional
``spectrum`` argument (default: :class:`~gravatom.spectrum.Detweiler` with
``E_in_Gamma="mu"``, the approximation under which the explicit formulas of
the paper are derived).  A numerically exact spectrum with the same interface
(e.g. ``gravatom.leaver.LeaverTable``) can be passed instead.

Naming: ``*_explicit`` / ``*_printed`` functions transcribe a closed form as
printed in the paper; the plain names implement the *definition*.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from .constants import M_to_years
from .spectrum import Detweiler, threshold_analytic

__all__ = [
    "DEFAULT_SPECTRUM", "default_spectrum", "spec_E", "spec_dE", "spec_Gamma", "spec_threshold",
    "to_years",
    "L_star", "gamma_dS", "Omega_orb",
    "tidal_C", "tidal_C1", "tidal_C2", "TIDAL_COEFFICIENTS",
    "T_tidal", "T_tidal_printed_years",
    "T_lt", "T_lt_detweiler", "T_lt_threshold", "T_lt_explicit", "T_LT_PREFACTOR_YR",
    "T_abs", "T_abs_explicit", "T_ABS_PREFACTOR_YR",
    "timescales_ratio", "timescales_ratio_printed",
    "a_hyperfine", "a_hyperfine_printed", "a_cloud",
    "T_merger",
    "Sc_over_L", "Sc_over_L_printed", "Sc_over_S_threshold",
    "C3", "a_Omega", "a_Omega_printed",
    "backreaction_parameter", "X0_max",
    "solve_locked_orbit", "solve_unlocked_orbit", "solve_shared_unlocked_orbit",
]

#: Default spectrum: Detweiler with E = mu in the widths (exactly eqn:threshold).
DEFAULT_SPECTRUM = Detweiler(E_in_Gamma="mu")


def default_spectrum(spectrum=None):
    return DEFAULT_SPECTRUM if spectrum is None else spectrum


# ---------------------------------------------------------------------------
# Vectorised access to (possibly scalar-only) spectrum objects
# ---------------------------------------------------------------------------
def _vcall(fn, *args):
    """Call ``fn(*args)`` with broadcasting; fall back to an element-wise loop
    for spectrum implementations that only accept scalars."""
    arrs = [np.asarray(a, dtype=float) for a in args]
    if all(a.ndim == 0 for a in arrs):
        return float(fn(*[float(a) for a in arrs]))
    try:
        out = np.asarray(fn(*arrs), dtype=float)
        shape = np.broadcast(*arrs).shape
        if out.shape == shape:
            return out
        return np.broadcast_to(out, shape).copy()
    except Exception:  # scalar-only implementation
        b = np.broadcast_arrays(*arrs)
        out = np.empty(b[0].shape)
        for idx in np.ndindex(out.shape):
            out[idx] = float(fn(*[float(x[idx]) for x in b]))
        return out


def spec_E(spectrum, n, l, m, alpha, atilde):
    """``M*E_{nlm}`` (vectorised over ``alpha``, ``atilde``)."""
    spectrum = default_spectrum(spectrum)
    return _vcall(lambda al, at: spectrum.E(n, l, m, al, at), alpha, atilde)


def spec_dE(spectrum, n, l, m1, m2, alpha, atilde):
    """``M*(E_{n l m1} - E_{n l m2})`` (vectorised)."""
    spectrum = default_spectrum(spectrum)
    return _vcall(lambda al, at: spectrum.dE(n, l, m1, m2, al, at), alpha, atilde)


def spec_Gamma(spectrum, n, l, m, alpha, atilde):
    """``M*Gamma_{nlm}`` (vectorised)."""
    spectrum = default_spectrum(spectrum)
    return _vcall(lambda al, at: spectrum.Gamma(n, l, m, al, at), alpha, atilde)


def spec_threshold(spectrum, n, l, m, alpha):
    """Threshold spin ``atilde`` with ``Gamma_{nlm} = 0`` (vectorised).

    For the default Detweiler(``E_in_Gamma="mu"``) spectrum this is exactly
    eqn:threshold.
    """
    spectrum = default_spectrum(spectrum)
    if isinstance(spectrum, Detweiler) and spectrum.E_in_Gamma == "mu":
        return threshold_analytic(m, np.asarray(alpha, dtype=float)) * 1.0
    return _vcall(lambda al: spectrum.threshold(n, l, m, al), alpha)


def to_years(t_over_M0, M_in_Msun=10.0):
    """Convert a time in units of ``M_0`` into years for ``M_0 = M_in_Msun``."""
    return M_to_years(np.asarray(t_over_M0, dtype=float), M_in_Msun)


# ---------------------------------------------------------------------------
# Orbit (Sec. 2.1, 2.4)
# ---------------------------------------------------------------------------
def L_star(q, a, M_tot=1.0, e=0.0):
    """eqn:orbital-definitions: ``L_* = sqrt(q^2 (M+M_c)^3 a (1-e^2) / (1+q))``.

    ``M_tot = M + M_c`` (constant; ``= 1 + X_0`` in units of ``M_0``).
    """
    q, a, M_tot, e = (np.asarray(x, dtype=float) for x in (q, a, M_tot, e))
    return np.sqrt(q * q * M_tot**3 * a * (1.0 - e * e) / (1.0 + q)) * 1.0


def gamma_dS(q, a, e=0.0):
    """eqn:geodetic: ``gamma_dS = (2 + 3q/2) / (a^3 (1-e^2)^{3/2})``, so that
    ``Omega_dS = gamma_dS * L_*``."""
    q, a, e = (np.asarray(x, dtype=float) for x in (q, a, e))
    return (2.0 + 1.5 * q) / (a**3 * (1.0 - e * e) ** 1.5) * 1.0


def Omega_orb(a, q, M_tot=1.0):
    """Mean orbital angular frequency ``2 pi / T = sqrt((1+q)(M+M_c)/a^3)`` (Sec. 2.2)."""
    return np.sqrt((1.0 + q) * M_tot / np.asarray(a, dtype=float) ** 3)


# ---------------------------------------------------------------------------
# Tidal coefficients (eqn:Vbar-L*, eqn:Vb1a-Vb2a, eqn:tidal-coefficients)
# ---------------------------------------------------------------------------
def tidal_C(n, l):
    """Coefficient ``C`` of eqn:Vbar-L* for the multiplet ``(n, l)``.

    Derived (not printed in the paper for general ``(n, l)``): projecting the
    quadrupole eqn:Vbar-quad on the multiplet with the hydrogenic
    ``<r^2> = n^2 (5n^2 + 1 - 3l(l+1)) r_c^2 / 2`` and
    ``<l m|3cos^2 - 1|l m> = -2 (3m^2 - l(l+1)) / ((2l-1)(2l+3))`` gives

        C = 3 n^2 (5 n^2 + 1 - 3 l (l+1)) / (4 (2l-1)(2l+3)),

    i.e. ``C = 9`` for both (2,1) and (3,2), as in eqn:tidal-coefficients.
    """
    if l < 1:
        raise ValueError("the quadrupole has no L_{z'}^2 structure for l = 0")
    return 3.0 * n * n * (5.0 * n * n + 1.0 - 3.0 * l * (l + 1.0)) / (4.0 * (2 * l - 1) * (2 * l + 3))


def tidal_C1(n, l):
    """Below eqn:Vb1a-Vb2a: ``C_1 = C (2 l_a - 1) sqrt(l_a/2)`` (for ``l_a = m_a``)."""
    return tidal_C(n, l) * (2 * l - 1) * math.sqrt(l / 2.0)


def tidal_C2(n, l):
    """Below eqn:Vb1a-Vb2a: ``C_2 = C sqrt((2 l_a - 1) l_a) / 2`` (for ``l_a = m_a``)."""
    return tidal_C(n, l) * math.sqrt((2 * l - 1) * l) / 2.0


#: eqn:tidal-coefficients as printed: state -> (C_1, C_2, C).
TIDAL_COEFFICIENTS = {
    "211": (9.0 / math.sqrt(2.0), 9.0 / 2.0, 9.0),
    "322": (27.0, 27.0 / math.sqrt(6.0), 9.0),
}


# ---------------------------------------------------------------------------
# T_tidal (eqn:T_tidal)
# ---------------------------------------------------------------------------
def T_tidal(alpha, q, a, X=0.0, e=0.0, M=1.0):
    """eqn:T_tidal: ``T_tidal = alpha^3 a^3 (1-e^2)^{3/2} / (q (1+X) M^2)``.

    ``M`` is the current BH mass (``M_* = q (1+X) M``).
    """
    alpha, q, a, X, e, M = (np.asarray(x, dtype=float) for x in (alpha, q, a, X, e, M))
    return alpha**3 * a**3 * (1.0 - e * e) ** 1.5 / (q * (1.0 + X) * M * M) * 1.0


def T_tidal_printed_years(alpha, q, a_over_M, X=0.0, e=0.0, M_in_Msun=10.0):
    """eqn:T_tidal, last line as printed (prefactor ``1.25e-5 yr``)."""
    return (1.25e-5 * (1 - e * e) ** 1.5 / (q * (1 + X)) * (M_in_Msun / 10.0)
            * (a_over_M / 1e3) ** 3 * (alpha / 0.2) ** 3)


# ---------------------------------------------------------------------------
# T_lt (eqn:T_lt)
# ---------------------------------------------------------------------------
def T_lt(alpha, atilde, n=2, l=1, m=None, M=1.0, spectrum=None):
    """eqn:T_lt (definition): ``T_lt = 1 / (E_{nlm} - E_{nl,m-1})``.

    ``m`` defaults to ``l``.  Uses ``spectrum.dE`` (free of cancellations).
    """
    m = l if m is None else m
    dE = spec_dE(spectrum, n, l, m, m - 1, alpha, atilde)
    return np.asarray(M, dtype=float) / dE * 1.0


def T_lt_detweiler(alpha, atilde, n=2, l=1, M=1.0):
    """eqn:T_lt, second expression: ``M n^3 l (l+1/2)(l+1) / (2 atilde alpha^6)``."""
    alpha, atilde, M = (np.asarray(x, dtype=float) for x in (alpha, atilde, M))
    return M * n**3 * l * (l + 0.5) * (l + 1.0) / (2.0 * atilde * alpha**6) * 1.0


def T_lt_threshold(alpha, n=2, l=1, m=None, M=1.0, spectrum=None):
    """eqn:T_lt evaluated on the superradiant threshold of ``|n l m>`` (``m = l``)."""
    m = l if m is None else m
    at = spec_threshold(spectrum, n, l, m, alpha)
    return T_lt(alpha, at, n, l, m, M, spectrum)


#: Printed prefactors of eqn:T_lt in years (M = 10 Msun, alpha = 0.2).
T_LT_PREFACTOR_YR = {"211": 3.66e-7, "322": 1.23e-5}


def T_lt_explicit(alpha, state="211", M=1.0):
    """eqn:T_lt, explicit threshold forms as printed:
    ``3 M (1+4 alpha^2)/alpha^7`` (|211>), ``405 M (1+alpha^2)/(4 alpha^7)`` (|322>)."""
    alpha = np.asarray(alpha, dtype=float)
    if state == "211":
        return 3.0 * M * (1.0 + 4.0 * alpha**2) / alpha**7
    if state == "322":
        return 405.0 * M * (1.0 + alpha**2) / (4.0 * alpha**7)
    raise ValueError(state)


# ---------------------------------------------------------------------------
# T_abs (eqn:T_abs, eqn:T-abs-explicit)
# ---------------------------------------------------------------------------
def T_abs(alpha, n=2, l=1, m=None, M=1.0, spectrum=None):
    """eqn:T_abs (definition): ``1/|Gamma_{b_1}|`` with the BH on the threshold
    ``Gamma_a = 0`` of ``|a> = |n l m>`` (``m = l``), ``|b_1> = |n l, m-1>``."""
    m = l if m is None else m
    at = spec_threshold(spectrum, n, l, m, alpha)
    G = spec_Gamma(spectrum, n, l, m - 1, alpha, at)
    return np.asarray(M, dtype=float) / np.abs(G) * 1.0


#: Printed prefactors of eqn:T-abs-explicit in years (M = 10 Msun, alpha = 0.2).
T_ABS_PREFACTOR_YR = {"211": 1.83e-4, "322": 2.64e2}


def T_abs_explicit(alpha, state="211", M=1.0):
    """eqn:T-abs-explicit as printed:
    ``12 M (1+4a^2)/a^10`` (|211>), ``5 3^11 M (1+a^2)^3 / (2^5 a^14 (1-a^2+a^4))`` (|322>)."""
    alpha = np.asarray(alpha, dtype=float)
    if state == "211":
        return 12.0 * M * (1.0 + 4.0 * alpha**2) / alpha**10
    if state == "322":
        return (5.0 * 3.0**11 * M / (2.0**5 * alpha**14)
                * (1.0 + alpha**2) ** 3 / (1.0 - alpha**2 + alpha**4))
    raise ValueError(state)


# ---------------------------------------------------------------------------
# eqn:timescales-ratio
# ---------------------------------------------------------------------------
def timescales_ratio(alpha, q, a, X=0.0, e=0.0, n=2, l=1, M=1.0, spectrum=None):
    """``T_lt / T_tidal`` from the definitions (T_lt on the threshold)."""
    return T_lt_threshold(alpha, n, l, None, M, spectrum) / T_tidal(alpha, q, a, X, e, M)


def timescales_ratio_printed(alpha, q, a_over_M, X=0.0, e=0.0, state="211"):
    """eqn:timescales-ratio as printed (``0.0293 (1+4a^2)`` / ``0.989 (1+a^2)``)."""
    alpha = np.asarray(alpha, dtype=float)
    base = q * (1 + X) / (1 - e * e) ** 1.5 * (0.2 / alpha) ** 10 * (1e3 / a_over_M) ** 3
    if state == "211":
        return base * 0.0293 * (1 + 4 * alpha**2)
    if state == "322":
        return base * 0.989 * (1 + alpha**2)
    raise ValueError(state)


# ---------------------------------------------------------------------------
# Hyperfine resonance, cloud size, merger time
# ---------------------------------------------------------------------------
def a_hyperfine(alpha, q, X=0.0, M=1.0, spectrum=None):
    """eqn:a-hyperfine (definition): the orbit whose frequency equals the
    hyperfine splitting, ``a = ((1+q)(1+X) M / (E_211 - E_210)^2)^{1/3}``,
    with the splitting evaluated on the |211> threshold."""
    at = spec_threshold(spectrum, 2, 1, 1, alpha)
    dE = spec_dE(spectrum, 2, 1, 1, 0, alpha, at) / M
    return ((1.0 + q) * (1.0 + X) * M / dE**2) ** (1.0 / 3.0)


def a_hyperfine_printed(alpha, q, X=0.0, M=1.0):
    """eqn:a-hyperfine as printed:
    ``3.8e3 M [(1+q)(1+X)]^{1/3} (1+4 alpha^2)^{2/3} (0.2/alpha)^{14/3}``."""
    alpha = np.asarray(alpha, dtype=float)
    return 3.8e3 * M * ((1 + q) * (1 + X)) ** (1 / 3) * (1 + 4 * alpha**2) ** (2 / 3) * (0.2 / alpha) ** (14 / 3)


def a_cloud(alpha, n=2, M=1.0):
    """Cloud size ``<a|r^{-1}|a>^{-1} = n^2 r_c = n^2 M/alpha^2`` (Sec. 2.2; Fig. 6 gray region)."""
    return n * n * M / np.asarray(alpha, dtype=float) ** 2


def T_merger(a, q, M_tot=1.0):
    """eqn:T_merger (Peters, e = 0): ``5 a^4 / (256 q (1+q) (M+M_c)^3)``."""
    a, q, M_tot = (np.asarray(x, dtype=float) for x in (a, q, M_tot))
    return 5.0 * a**4 / (256.0 * q * (1.0 + q) * M_tot**3)


# ---------------------------------------------------------------------------
# Backreaction strength, a_Omega (Sec. 3.6)
# ---------------------------------------------------------------------------
def Sc_over_L(alpha, X, q, a, e=0.0, m=1, M=1.0):
    """``S_c / L_*`` from the definitions: ``S_c = m X M^2/alpha`` and
    eqn:orbital-definitions with ``M + M_c = (1+X) M``."""
    Sc = m * X * M * M / np.asarray(alpha, dtype=float)
    return Sc / L_star(q, a, (1.0 + np.asarray(X)) * M, e)


def Sc_over_L_printed(alpha, X, q, a, e=0.0, m=1, M=1.0):
    """Display below eqn:T_align as printed:
    ``m X sqrt(1+q) / (alpha q (1+X)^{3/2}) sqrt(M / (a (1-e^2)))``."""
    alpha, X, q, a = (np.asarray(x, dtype=float) for x in (alpha, X, q, a))
    return m * X * np.sqrt(1 + q) / (alpha * q * (1 + X) ** 1.5) * np.sqrt(M / (a * (1 - e * e)))


def Sc_over_S_threshold(alpha, X, n=2, l=1, spectrum=None):
    """``S_c/S = (m X/alpha) / atilde_thr(alpha)`` with the BH on the threshold of ``|n l l>``."""
    at = spec_threshold(spectrum, n, l, l, alpha)
    return l * np.asarray(X, dtype=float) / (np.asarray(alpha, dtype=float) * at)


def C3(n=2, l=1, alpha=0.0):
    """Below eqn:T_align-small: ``C_3 = (sqrt(2 m_a) C_1 alpha^7 T_lt / M)^{2/7}``,
    with T_lt the explicit threshold form (eqn:T_lt, Detweiler).  The paper
    quotes its small-alpha value (``alpha = 0``): 2.6 (|211>), 12 (|322>)."""
    # alpha^7 T_lt / M on the analytic threshold atilde = 4 l alpha/(l^2 + 4 alpha^2):
    #   n^3 l (l+1/2)(l+1) (l^2 + 4 alpha^2) / (8 l)      [eqn:T_lt, eqn:threshold]
    alpha = np.asarray(alpha, dtype=float)
    a7Tlt = n**3 * l * (l + 0.5) * (l + 1.0) * (l * l + 4.0 * alpha**2) / (8.0 * l)
    return (math.sqrt(2.0 * l) * tidal_C1(n, l) * a7Tlt) ** (2.0 / 7.0)


def a_Omega(alpha, X, Sc_over_S, q, e=0.0, n=2, l=1, M=1.0, spectrum=None, geodetic=False):
    """``a_Omega`` from its definition (Sec. 3.6): the separation at which the
    first (tidal) term of eqn:Omegaz-Tlt-expanded equals ``1 + S_c/S`` in
    magnitude at ``cos(beta) = 1``,

        sqrt(2/m) C_1 (T_lt/T_tidal) (S_c/L_*) = 1 + S_c/S .

    Solved exactly in ``a`` (``T_lt/T_tidal ~ a^-3``, ``S_c/L_* ~ a^-1/2``),
    keeping the factors ``sqrt((1+q)/(1+X))`` that the printed form drops.
    ``T_lt`` is evaluated on the threshold with ``spectrum``.
    """
    alpha, X, Sc_over_S, q = (np.asarray(x, dtype=float) for x in (alpha, X, Sc_over_S, q))
    Tl = T_lt_threshold(alpha, n, l, None, M, spectrum)
    # value of the tidal term at a = 1 (scales as a^{-7/2})
    lhs_at_1 = (math.sqrt(2.0 / l) * tidal_C1(n, l) * Tl / T_tidal(alpha, q, 1.0, X, e, M)
                * Sc_over_L(alpha, X, q, 1.0, e, l, M))
    return (lhs_at_1 / (1.0 + Sc_over_S)) ** (2.0 / 7.0)


def a_Omega_printed(alpha, X, Sc_over_S, e=0.0, n=2, l=1, M=1.0, C3_value=None):
    """Display below eqn:T_align-small as printed:
    ``a_Omega/M = C_3 (X/(1+S_c/S))^{2/7} alpha^{-22/7} (1-e^2)^{-4/7}``.

    ``C3_value`` defaults to the small-alpha ``C3(n, l)`` (2.56 for |211>)."""
    alpha, X, Sc_over_S = (np.asarray(x, dtype=float) for x in (alpha, X, Sc_over_S))
    c3 = C3(n, l) if C3_value is None else C3_value
    return M * c3 * (X / (1 + Sc_over_S)) ** (2 / 7) * alpha ** (-22 / 7) * (1 - e * e) ** (-4 / 7)


def backreaction_parameter(S, Sc, L):
    """eqn:backreaction-parameter: ``B = (S + S_c) / L_*``."""
    return (np.asarray(S, dtype=float) + Sc) / L


def X0_max(alpha0, m=1):
    """eq:X_0_max: ``(m/(2 alpha_0) - 1)(1 - 1/sqrt(1 + (2 alpha_0/m)^2))``."""
    alpha0 = np.asarray(alpha0, dtype=float)
    return (m / (2 * alpha0) - 1.0) * (1.0 - 1.0 / np.sqrt(1.0 + (2 * alpha0 / m) ** 2))


# ---------------------------------------------------------------------------
# Inverse problems for Table 1 (tab:runs), e = 0 by default
# ---------------------------------------------------------------------------
def _a_from_T_tidal(T_tidal0, q, alpha0, X0, e=0.0):
    """eqn:T_tidal solved for ``a`` at the initial state (``M_0 = 1``)."""
    return (T_tidal0 * q * (1.0 + X0) / (alpha0**3 * (1.0 - e * e) ** 1.5)) ** (1.0 / 3.0)


def _orbit_from_T_tidal_and_L(T_tidal0, L_target, alpha0, X0, e=0.0):
    """``(q, a)`` with the given ``T_tidal,0`` (eqn:T_tidal) and ``L_*``
    (eqn:orbital-definitions, ``M + M_c = 1 + X_0``)."""
    a_of_q = lambda q: _a_from_T_tidal(T_tidal0, q, alpha0, X0, e)
    f = lambda lq: math.log(float(L_star(math.exp(lq), a_of_q(math.exp(lq)), 1.0 + X0, e)) / L_target)
    q = math.exp(brentq(f, math.log(1e-12), math.log(1e12), xtol=1e-14, rtol=1e-14))
    return q, a_of_q(q)


def solve_locked_orbit(alpha0, X0, B0, ratio_lt_tidal, n=2, l=1, e=0.0, spectrum=None, Sc0=None):
    """Locked rows of tab:runs: find ``(q, a)`` such that, at the initial state
    (BH on the threshold of ``|n l l>``, ``M_0 = 1``),

        B_0 = (S_0 + S_c0)/L_*(q, a)            [eqn:backreaction-parameter]
        T_lt,0 / T_tidal,0 = ratio_lt_tidal       [eqn:T_lt, eqn:T_tidal]

    with ``L_*`` from eqn:orbital-definitions (``M + M_c = 1 + X_0``).
    Returns ``(q, a)``.

    ``Sc0`` is the magnitude of the initial cloud spin that enters ``B_0``.
    The default, ``None``, is the pure state ``|n l l>``: ``S_c0 = l X_0 M_0^2/alpha_0``.
    The locked runs of the paper build ``B_0`` with ``|S_c,0|`` of the
    adiabatically eliminated, normalised initial state of Sec. 5.1, which is
    slightly smaller (0.3999 instead of 0.4 for ``X_0 = 0.08``) and depends
    weakly on the orbit itself: pass that value here and iterate, or use
    ``gravatom.master.MasterSystem.from_ratios(..., B0=..., seed="explicit")``,
    which does the iteration.
    """
    at0 = float(spec_threshold(spectrum, n, l, l, alpha0))
    Sc0 = l * X0 / alpha0 if Sc0 is None else float(Sc0)
    Tl0 = float(T_lt(alpha0, at0, n, l, l, 1.0, spectrum))
    return _orbit_from_T_tidal_and_L(Tl0 / ratio_lt_tidal, (at0 + Sc0) / B0, alpha0, X0, e)


def solve_unlocked_orbit(alpha0, X0, q, ratio_tidal_lt, n=2, l=1, e=0.0, spectrum=None):
    """Semi-major axis ``a`` such that ``T_tidal,0 / T_lt,0 = ratio_tidal_lt``
    for the given ``q`` (BH on the threshold, ``M_0 = 1``).  Closed form from
    eqn:T_tidal.  (The unlocked rows of tab:runs are fixed differently: see
    :func:`solve_shared_unlocked_orbit`.)"""
    Tl0 = float(T_lt_threshold(alpha0, n, l, None, 1.0, spectrum))
    return _a_from_T_tidal(ratio_tidal_lt * Tl0, q, alpha0, X0, e)


def solve_shared_unlocked_orbit(alpha0, X0_ref=0.006, Sc0_over_L=2.0, ratio_tidal_lt=0.2, n=2, l=1, e=0.0,
                                spectrum=None):
    """Unlocked rows of tab:runs: the orbit ``(q, a)`` shared by the four runs.

    The orbit is fixed at one reference run, with cloud fraction ``X0_ref``
    (BH on the threshold of ``|n l l>``, ``M_0 = 1``), by

        S_c,0 / L_*(q, a) = Sc0_over_L           [S_c,0 = l X0_ref M_0^2/alpha_0, eqn:orbital-definitions]
        T_tidal,0 / T_lt,0 = ratio_tidal_lt       [eqn:T_tidal, eqn:T_lt]

    both evaluated with ``M + M_c = 1 + X0_ref``.  The paper's choice is
    ``X0_ref = 0.006`` (the run "orbit flip #2"), ``S_c,0 = 2 L_*`` and
    ``T_tidal,0 = 0.2 T_lt,0``; the same ``(q, a)`` is then used for the
    other three runs, for which ``S_c,0/L_*`` and ``T_tidal,0/T_lt,0``
    follow (the latter differs from 0.2 by the factor ``(1+X0_ref)/(1+X_0)``).
    Returns ``(q, a)``.
    """
    Tl0 = float(T_lt_threshold(alpha0, n, l, None, 1.0, spectrum))
    return _orbit_from_T_tidal_and_L(ratio_tidal_lt * Tl0, l * X0_ref / alpha0 / Sc0_over_L, alpha0, X0_ref, e)
