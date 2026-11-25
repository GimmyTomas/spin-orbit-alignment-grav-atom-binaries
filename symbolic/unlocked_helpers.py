"""Building blocks shared by the four ``check_unlocked_*.py`` scripts (Sec. 4).

Nothing in this module is a check.  It only collects

* the rational parametrisation ``t = tan(beta/2)`` that turns every identity
  between Wigner d-matrices into an identity between rational functions, so
  that SymPy can decide it exactly (:func:`rat`, :func:`is0`);
* the amplitudes of a pure orbit-aligned state ``|n l m'>`` in the BH-aligned
  basis, eqn:rotated-nlm (:func:`primed_state`);
* verbatim transcriptions of the Sec. 2 formulae that Sec. 4 builds on:
  eqn:E_nlm, eqn:Gamma_nlm, eqn:threshold, eqn:T_lt (general spin);
* the Kerr horizon area computed from the Boyer--Lindquist metric;
* a plain-NumPy integrator of the reduced unlocked flow of Sec. 4.2
  (eqn:dotX-unlocked, eqn:dotS-unlocked, eqn:unlocked-beta-X), used for the
  numerical experiments of ``check_unlocked_timescales.py``.

Dimensionless conventions for the spectrum: ``M = 1``, so ``mu = alpha`` and
all frequencies are in units of ``1/M``.
"""
from __future__ import annotations

import math
import os
import sys
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import sympy as sp

from checklib import qm

__all__ = [
    "beta", "t", "rat", "is0", "d", "d2", "idx", "primed_state", "gamma_symbols",
    "E_nlm", "Omega_plus", "r_plus", "Gamma_nlm", "A_nlm", "threshold", "threshold_sigma", "T_lt",
    "kerr_horizon_area", "gamma_num", "d2_num", "unlocked_flow",
]

beta = sp.Symbol("beta", real=True)
#: t = tan(beta/2); 0 < beta < pi  <=>  0 < t < oo
t = sp.Symbol("t", positive=True)


# --------------------------------------------------------------------------
# exact trigonometry
# --------------------------------------------------------------------------
def rat(expr):
    """Rewrite a trigonometric expression in ``beta`` as a rational function
    of ``t = tan(beta/2)`` in lowest terms (scalars or matrices)."""
    if isinstance(expr, sp.MatrixBase):
        return expr.applyfunc(rat)
    e = sp.sympify(expr).subs(beta, 2 * sp.atan(t))
    e = sp.expand_trig(e)
    return sp.cancel(sp.together(e))


def is0(expr) -> bool:
    """True iff ``expr`` (scalar or matrix) vanishes identically in beta."""
    r = rat(expr)
    if isinstance(r, sp.MatrixBase):
        return all(sp.simplify(e) == 0 for e in r)
    return sp.simplify(r) == 0


# --------------------------------------------------------------------------
# Wigner d and orbit-aligned states
# --------------------------------------------------------------------------
def idx(l, m):
    """Row/column index of ``m`` in the basis ordering ``m = l, ..., -l``."""
    return l - m


@lru_cache(maxsize=None)
def _d_cached(l):
    return qm.wigner_d(l, beta).as_immutable()


def d(l):
    """``d^{(l)}_{m m'}(beta)`` (rows ``m``, columns ``m'``), eqn:rotated-nlm."""
    return sp.Matrix(_d_cached(l))


def d2(l):
    """Matrix of the squares ``[d^{(l)}_{m m'}(beta)]^2``."""
    return d(l).applyfunc(lambda e: e ** 2)


def primed_state(l, mp):
    """BH-frame amplitudes ``c_m = d_{m m'}`` of the pure state ``|n l m'>``
    (eqn:rotated-nlm with ``c_{n l m''} = delta_{m'' m'}``)."""
    return d(l)[:, idx(l, mp)]


def gamma_symbols(l, name="Gamma"):
    """Independent real symbols for the widths ``Gamma_{n l m}``, m = l..-l."""
    out = []
    for m in qm.ms(l):
        tag = f"m{-m}" if m < 0 else f"{m}"
        out.append(sp.Symbol(f"{name}_{tag}", real=True))
    return out


# --------------------------------------------------------------------------
# Sec. 2 formulae, transcribed verbatim (M = 1)
# --------------------------------------------------------------------------
def r_plus(atilde, sigma=None):
    """Horizon radius ``r_+ = M (1 + sqrt(1 - atilde^2))`` (text below eqn:Gamma_nlm).

    ``sigma`` may be passed as an explicit, already simplified expression for
    ``sqrt(1 - atilde^2)`` (e.g. ``(m^2-4 alpha^2)/(m^2+4 alpha^2)`` on the
    threshold eqn:threshold, valid for ``alpha < m/2``); callers verify
    ``sigma^2 = 1 - atilde^2`` themselves.
    """
    return 1 + (sp.sqrt(1 - atilde ** 2) if sigma is None else sigma)


def Omega_plus(atilde, sigma=None):
    """Horizon angular velocity ``Omega_+ = atilde / (2 r_+)``."""
    return atilde / (2 * r_plus(atilde, sigma))


def E_nlm(n, l, m, alpha, atilde):
    """eqn:E_nlm (times M)."""
    n, l, m = sp.sympify(n), sp.sympify(l), sp.sympify(m)
    return alpha * (1 - alpha ** 2 / (2 * n ** 2) - alpha ** 4 / (8 * n ** 4)
                    - (3 * n - 2 * l - 1) * alpha ** 4 / (n ** 4 * (l + sp.Rational(1, 2)))
                    + 2 * atilde * m * alpha ** 5 / (n ** 3 * l * (l + sp.Rational(1, 2)) * (l + 1)))


def A_nlm(n, l, m, alpha, atilde, E=None, sigma=None):
    """``A_{nlm}`` of Sec. 4.2: eqn:Gamma_nlm without the factor
    ``(m Omega_+ - E_{nlm})``.  ``E`` is the energy used inside ``g_{lm}``
    (default: ``E = mu``, the approximation behind eqn:threshold)."""
    E = alpha if E is None else E
    f = sp.factorial
    pref = (sp.Integer(2) ** (4 * l + 2) * f(n + l) / (sp.Integer(n) ** (2 * l + 4) * f(n - l - 1))
            * (f(l) / (f(2 * l) * f(2 * l + 1))) ** 2)
    g = sp.Integer(1)
    for k in range(1, l + 1):
        g *= k ** 2 * (1 - atilde ** 2) + (atilde * m - 2 * r_plus(atilde, sigma) * E) ** 2
    return pref * r_plus(atilde, sigma) * alpha ** (4 * l + 5) * g


def Gamma_nlm(n, l, m, alpha, atilde, E=None, sigma=None):
    """eqn:Gamma_nlm (times M); ``E`` as in :func:`A_nlm`."""
    Eloc = alpha if E is None else E
    return A_nlm(n, l, m, alpha, atilde, E, sigma) * (m * Omega_plus(atilde, sigma) - Eloc)


def threshold(m, alpha):
    """eqn:threshold: ``atilde = 4 m alpha / (m^2 + 4 alpha^2)``."""
    return 4 * m * alpha / (m ** 2 + 4 * alpha ** 2)


def threshold_sigma(m, alpha):
    """``sqrt(1 - atilde^2)`` on eqn:threshold for ``alpha < m/2``:
    ``(m^2 - 4 alpha^2)/(m^2 + 4 alpha^2)``."""
    return (m ** 2 - 4 * alpha ** 2) / (m ** 2 + 4 * alpha ** 2)


def T_lt(n, l, alpha, atilde):
    """eqn:T_lt, first line (times 1/M): ``n^3 l (l+1/2)(l+1) / (2 atilde alpha^6)``."""
    return sp.Integer(n) ** 3 * l * (l + sp.Rational(1, 2)) * (l + 1) / (2 * atilde * alpha ** 6)


# --------------------------------------------------------------------------
# Kerr horizon area from the metric
# --------------------------------------------------------------------------
def kerr_horizon_area(M, S):
    """Area of the Kerr event horizon as a function of the mass ``M`` and of
    the spin ``S = a M``, computed from the Boyer--Lindquist metric: the
    induced metric on ``r = r_+`` (``Delta = 0``) has
    ``sqrt(g_thth g_phph) = (r_+^2 + a^2) sin(theta) = 2 M r_+ sin(theta)``.

    Returns ``(area, residual)``; ``residual`` (which must vanish) is
    ``g_thth g_phph |_(r_+) - (2 M r_+ sin(theta))^2`` from the metric functions.
    """
    r, th, a = sp.symbols("r theta a", positive=True)
    Sigma = r ** 2 + a ** 2 * sp.cos(th) ** 2
    Delta = r ** 2 - 2 * M * r + a ** 2
    g_thth = Sigma
    g_phph = ((r ** 2 + a ** 2) ** 2 - Delta * a ** 2 * sp.sin(th) ** 2) * sp.sin(th) ** 2 / Sigma
    rp = M + sp.sqrt(M ** 2 - a ** 2)                       # outer root of Delta = 0
    det = (g_thth * g_phph).subs(r, rp)
    resid = sp.simplify(sp.expand(sp.simplify(det) - (2 * M * rp * sp.sin(th)) ** 2))
    area = 2 * sp.pi * sp.integrate(2 * M * rp * sp.sin(th), (th, 0, sp.pi))
    return sp.simplify(area.subs(a, S / M)), resid


# --------------------------------------------------------------------------
# numerics: reduced unlocked flow of Sec. 4.2
# --------------------------------------------------------------------------
def gamma_num(n, l, m, alpha, atilde):
    """Float version of :func:`Gamma_nlm` (E = mu), times M."""
    sig = math.sqrt(1.0 - atilde * atilde)
    rp = 1.0 + sig
    pref = (2.0 ** (4 * l + 2) * math.factorial(n + l) / (n ** (2 * l + 4) * math.factorial(n - l - 1))
            * (math.factorial(l) / (math.factorial(2 * l) * math.factorial(2 * l + 1))) ** 2)
    g = 1.0
    for k in range(1, l + 1):
        g *= k * k * (1.0 - atilde * atilde) + (atilde * m - 2.0 * rp * alpha) ** 2
    return pref * rp * (m * atilde / (2.0 * rp) - alpha) * alpha ** (4 * l + 5) * g


def d2_num(l, mp, be):
    """Float ``[d^{(l)}_{m m'}(beta)]^2`` for ``m' = +-l`` (m = l..-l).

    For ``m' = l`` this is the binomial distribution in ``k = l + m`` with
    ``p = cos^2(beta/2)`` (checked symbolically in check_unlocked_spectrum.py);
    ``m' = -l`` follows from ``d^2_{m,-l} = d^2_{-m,l}``."""
    if abs(mp) != l:
        raise ValueError("only |m'| = l is implemented")
    p = math.cos(be / 2.0) ** 2
    w = [math.comb(2 * l, l + m) * p ** (l + m) * (1.0 - p) ** (l - m) for m in range(l, -l - 1, -1)]
    return w if mp > 0 else w[::-1]


def unlocked_flow(n, l, mp, alpha0, X0, at0, beta0, Lstar, t_end, n_out=400, rtol=1e-12):
    """Integrate the reduced unlocked flow of Sec. 4.2 for a pure ``|n l m'>``
    cloud, ``m' = +-l``, with the widths of eqn:Gamma_nlm (E = mu), in units
    ``M_0 = 1``:

        Xdot = 2 X (1+X) sum_m Gamma_m d2_m            (eqn:dotX-unlocked)
        Sdot = -(2 X M^2/alpha) sum_m m Gamma_m d2_m   (eqn:dotS-unlocked)
        alpha = alpha0 (1+X0)/(1+X)                    (eqn:dotalpha-reduced)
        cos(beta) from J = const                       (eqn:unlocked-beta-X)

    Returns a dict of arrays sampled at ``n_out`` times in ``[0, t_end]``.
    """
    import numpy as np
    from scipy.integrate import solve_ivp

    ms = list(range(l, -l - 1, -1))
    sg = 1 if mp > 0 else -1
    S0 = at0
    Lam0 = Lstar + mp * X0 / alpha0
    J2 = S0 ** 2 + Lam0 ** 2 + 2.0 * S0 * Lam0 * math.cos(beta0)

    def state(X, S):
        M = (1.0 + X0) / (1.0 + X)
        al = alpha0 * M
        Lam = Lstar + mp * X * M * M / al
        cb = (J2 - S * S - Lam * Lam) / (2.0 * S * Lam)       # eqn:unlocked-beta-X
        cb = min(1.0, max(-1.0, cb))
        return M, al, S / (M * M), Lam, math.acos(cb)

    def rhs(_, y):
        X, S = y
        M, al, at, _, be = state(X, S)
        w = d2_num(l, mp, be)
        G = [gamma_num(n, l, m, al, at) / M for m in ms]
        g0 = sum(wi * gi for wi, gi in zip(w, G))
        g1 = sum(m * wi * gi for m, wi, gi in zip(ms, w, G))
        return [2.0 * X * (1.0 + X) * g0, -(2.0 * X * M * M / al) * g1]

    ts = np.linspace(0.0, t_end, n_out)
    sol = solve_ivp(rhs, [0.0, t_end], [X0, S0], method="LSODA", t_eval=ts, rtol=rtol, atol=1e-30)
    out = {k: [] for k in ("t", "X", "S", "M", "alpha", "atilde", "Lam", "beta", "Xdot", "Sdot")}
    for ti, X, S in zip(sol.t, sol.y[0], sol.y[1]):
        M, al, at, Lam, be = state(X, S)
        dX, dS = rhs(ti, [X, S])
        for k, v in zip(out, (ti, X, S, M, al, at, Lam, be, dX, dS)):
            out[k].append(v)
    out = {k: np.array(v) for k, v in out.items()}
    out["sgn"] = sg
    return out
