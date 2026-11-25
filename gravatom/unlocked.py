"""Unlocked alignment (Sec. 4): orbit-frame spectrum, single-state reduction,
final states and the classification logic of Fig. 3, timescales.

Conventions as in :mod:`gravatom.locked` (``M_0 = 1``, ``mu = alpha_0``,
``M + M_c = 1 + X_0``, ``1/L_* = invL`` with ``invL = 0`` the reservoir
limit).  The cloud is in a single orbit-aligned state ``|n l m'>``; its
signed spin is ``s = m' X M^2/alpha`` along ``L_hat_*``.

Main objects
------------
:func:`wigner_d`, :func:`wigner_d2`      Wigner small-d (and its square) for any ``l``.
:func:`orbit_widths`                     eqn:unlocked-widths for all ``m'``.
:func:`unlocked_frequencies`             eqn:unlocked-frequencies.
:func:`dominant_mprime`                  the state with the largest ``Gamma'``.
:class:`Unlocked`                        eqn:dotX-unlocked, eqn:dotS-unlocked,
                                         eqn:unlocked-beta-X, eqn:dotbeta-unlocked,
                                         eqn:dotvarphi-unlocked; integration; timescales.
:func:`unlocked_final_state`             eqn:J-unlocked, eqn:branches and the Fig. 3
                                         classification (vectorised).
:func:`unlocked_final_state_map`         the same on a grid, parametrised by
                                         ``(alpha_0, S_0/L_*)`` as in Fig. 3.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
from scipy.integrate import solve_ivp

from . import timescales as ts
from .locked import (ALIGN, ANTI, EXHAUST, UNDETERMINED, OUTCOME_NAMES, ThresholdCurve,
                     Sigma_threshold, Xf_threshold, _is_analytic)

__all__ = [
    "ALIGN", "ANTI", "EXHAUST", "UNDETERMINED", "OUTCOME_NAMES",
    "wigner_d", "wigner_d2", "orbit_widths", "orbit_widths_printed", "orbit_spin_rates",
    "unlocked_frequencies", "dominant_mprime", "effective_m", "Sdot_on_Mdot_zero",
    "J_unlocked", "J_minus_L_unlocked", "Unlocked",
    "unlocked_final_state", "unlocked_final_state_map",
    "T_depl_unlocked", "T_align_unlocked", "T_prec_unlocked", "T_flip",
    "JpL_geometry_printed",
]


# ---------------------------------------------------------------------------
# Wigner d-matrices (basis ordering m = l, l-1, ..., -l; d = exp(-i beta L_y))
# ---------------------------------------------------------------------------
def _ms(l):
    return list(range(l, -l - 1, -1))


def wigner_d(l, beta=None, cosb=None):
    """Real Wigner small-d matrix ``d^{(l)}_{m m'}(beta)`` (Wigner's formula,
    Condon--Shortley phases), shape ``beta.shape + (2l+1, 2l+1)``, rows ``m``
    and columns ``m'`` in the order ``l, ..., -l``.  Give ``beta`` in
    ``[0, pi]`` or ``cosb`` (half angles from ``(1 +- cos beta)/2``)."""
    if cosb is None:
        b = np.asarray(beta, dtype=float)
        ch, sh = np.cos(b / 2), np.sin(b / 2)
    else:
        c = np.clip(np.asarray(cosb, dtype=float), -1.0, 1.0)
        ch, sh = np.sqrt((1 + c) / 2), np.sqrt((1 - c) / 2)
    f = math.factorial
    dim = 2 * l + 1
    out = np.zeros(ch.shape + (dim, dim))
    for i, m in enumerate(_ms(l)):
        for j, mp in enumerate(_ms(l)):
            tot = 0.0
            for k in range(0, 2 * l + 1):
                a1, a2, a3, a4 = l + mp - k, k, m - mp + k, l - m - k
                if min(a1, a2, a3, a4) < 0:
                    continue
                coef = ((-1) ** (m - mp + k) * math.sqrt(f(l + m) * f(l - m) * f(l + mp) * f(l - mp))
                        / (f(a1) * f(a2) * f(a3) * f(a4)))
                tot = tot + coef * ch ** (2 * l - 2 * k + mp - m) * sh ** (2 * k + m - mp)
            out[..., i, j] = tot
    return out


def wigner_d2(l, beta=None, cosb=None):
    """``[d^{(l)}_{m m'}(beta)]^2`` (a polynomial in ``cos beta``)."""
    return wigner_d(l, beta, cosb) ** 2


# ---------------------------------------------------------------------------
# Orbit-frame widths and frequencies (Sec. 4.1)
# ---------------------------------------------------------------------------
def _gammas(n, l, alpha, atilde, spectrum):
    """``M*Gamma_{nlm}`` for ``m = l..-l``, stacked on the last axis.

    Spectra that evaluate a whole multiplet at once (``multiplet(n, l, alpha,
    atilde)``, e.g. :class:`gravatom.leaver.LeaverTable`) are called once."""
    sp = ts.default_spectrum(spectrum)
    if hasattr(sp, "multiplet"):
        alpha, atilde = np.broadcast_arrays(np.asarray(alpha, dtype=float), np.asarray(atilde, dtype=float))
        G = np.asarray(sp.multiplet(n, l, alpha if alpha.ndim else float(alpha),
                                    atilde if atilde.ndim else float(atilde))[1], dtype=float)
        return np.moveaxis(G.reshape((2 * l + 1,) + alpha.shape), 0, -1)
    return np.stack([ts.spec_Gamma(spectrum, n, l, m, alpha, atilde) for m in _ms(l)], axis=-1)


def orbit_widths(n, l, alpha, atilde, cosb, spectrum=None, gammas=None):
    """eqn:unlocked-widths: ``Gamma'_{n l m'} = sum_m [d_{m m'}(beta)]^2 Gamma_{n l m}``.

    Returns ``M*Gamma'`` with ``m' = l..-l`` on the last axis (broadcast over
    ``alpha, atilde, cosb``)."""
    alpha, atilde, cosb = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (alpha, atilde, cosb)))
    G = _gammas(n, l, alpha, atilde, spectrum) if gammas is None else gammas
    d2 = wigner_d2(l, cosb=cosb)                                   # (..., m, m')
    return np.einsum("...m,...mk->...k", G, d2)


def orbit_spin_rates(n, l, alpha, atilde, cosb, spectrum=None, gammas=None):
    """``sum_m m [d_{m m'}]^2 Gamma_{nlm}`` (``M*`` units) for ``m' = l..-l``:
    enters eqn:dotS-unlocked."""
    alpha, atilde, cosb = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (alpha, atilde, cosb)))
    G = _gammas(n, l, alpha, atilde, spectrum) if gammas is None else gammas
    d2 = wigner_d2(l, cosb=cosb)
    return np.einsum("...m,m,...mk->...k", G, np.array(_ms(l), float), d2)


def orbit_widths_printed(state, cosb, G):
    """The explicit widths printed below eqn:unlocked-widths.

    ``state = "21"``: ``G = (G_211, G_210, G_21-1)`` -> ``(G'_{+1}, G'_0, G'_{-1})``;
    ``state = "32"``: ``G = (G_322, ..., G_32-2)`` -> ``(G'_{+2}, ..., G'_{-2})``."""
    c = np.asarray(cosb, dtype=float)
    s2 = 1 - c * c
    if state == "21":
        G1, G0, Gm1 = G
        Gp = lambda pm: ((1 + pm * c) / 2) ** 2 * G1 + s2 / 2 * G0 + ((1 - pm * c) / 2) ** 2 * Gm1
        return Gp(+1), c * c * G0 + s2 / 2 * (G1 + Gm1), Gp(-1)
    if state == "32":
        G2, G1, G0, Gm1, Gm2 = G
        sin2b2 = 4 * c * c * s2                                    # sin^2(2 beta)

        def P2(pm):
            return (((1 + pm * c) / 2) ** 4 * G2 + ((1 + pm * c) / 2) ** 2 * s2 * G1 + 3 / 8 * s2**2 * G0
                    + ((1 - pm * c) / 2) ** 2 * s2 * Gm1 + ((1 - pm * c) / 2) ** 4 * Gm2)

        def P1(pm):
            return (((1 + pm * c) / 2) ** 2 * s2 * G2 + ((1 + pm * c) / 2) ** 2 * (2 * c - pm) ** 2 * G1
                    + 3 / 8 * sin2b2 * G0 + ((1 - pm * c) / 2) ** 2 * (2 * c + pm) ** 2 * Gm1
                    + ((1 - pm * c) / 2) ** 2 * s2 * Gm2)
        P0 = 3 / 8 * s2**2 * (G2 + Gm2) + 3 / 8 * sin2b2 * (G1 + Gm1) + ((3 * c * c - 1) / 2) ** 2 * G0
        return P2(+1), P1(+1), P0, P1(-1), P2(-1)
    raise ValueError(state)


def unlocked_frequencies(n, l, alpha, atilde, cosb, T_tidal, T_lt, M=1.0, spectrum=None):
    """eqn:unlocked-frequencies minus the irrelevant constant ``E_{nl0} + A``:
    ``omega' = -C m'^2/T_tidal + m' cos(beta)/T_lt + i Gamma'`` (units ``1/M_0``),
    ``m' = l..-l`` on the last axis."""
    mp = np.array(_ms(l), float)
    C = ts.tidal_C(n, l)
    cosb = np.asarray(cosb, dtype=float)
    Tt = np.asarray(T_tidal, dtype=float)[..., None]
    Tl = np.asarray(T_lt, dtype=float)[..., None]
    re = -C * mp**2 / Tt + mp * cosb[..., None] / Tl
    return re + 1j * orbit_widths(n, l, alpha, atilde, cosb, spectrum) / M


def dominant_mprime(n, l, alpha, atilde, cosb, spectrum=None, rule="argmax"):
    """The orbit-aligned state that survives after ``t >> T_abs`` (Sec. 4.1).

    ``rule="argmax"``: the ``m'`` with the largest ``Gamma'``;
    ``rule="sign"``: the paper's simplifying rule ``m' = l sgn(cos beta)``
    (``+l`` at ``cos beta = 0``)."""
    if rule == "sign":
        return np.where(np.asarray(cosb) >= 0, l, -l)
    W = orbit_widths(n, l, alpha, atilde, cosb, spectrum)
    return np.array(_ms(l))[np.argmax(W, axis=-1)]


def effective_m(n, l, mprime, alpha, atilde, cosb, spectrum=None):
    """``(A_bar, m_bar)`` of the display above eqn:dotS-on-dotM=0, with
    ``A_{nlm} = Gamma_{nlm}/(m Omega_+ - E)`` (common ``E = mu``, units M*)."""
    alpha, atilde, cosb = (np.asarray(x, dtype=float) for x in (alpha, atilde, cosb))
    rp = 1 + np.sqrt(1 - atilde**2)
    Om = atilde / (2 * rp)
    j = _ms(l).index(mprime)
    d2 = wigner_d2(l, cosb=cosb)[..., :, j]
    A = np.stack([ts.spec_Gamma(spectrum, n, l, m, alpha, atilde) / (m * Om - alpha) for m in _ms(l)], -1)
    w = d2 * A
    mb = np.einsum("...m,m->...", w, np.array(_ms(l), float)) / w.sum(-1)
    return w.sum(-1), mb


def Sdot_on_Mdot_zero(n, l, mprime, alpha, atilde, cosb, X=1.0, M=1.0, spectrum=None):
    """eqn:dotS-on-dotM=0 as printed: ``-(2 M_c Omega_+/mu) sum_m A_m d^2 (m - m_bar)^2``
    (``A_m`` from :func:`effective_m`; ``M_c = X M``, ``mu = alpha/M``)."""
    alpha, atilde, cosb = (np.asarray(x, dtype=float) for x in (alpha, atilde, cosb))
    rp = 1 + np.sqrt(1 - atilde**2)
    Om = atilde / (2 * rp) / M
    j = _ms(l).index(mprime)
    d2 = wigner_d2(l, cosb=cosb)[..., :, j]
    A = np.stack([ts.spec_Gamma(spectrum, n, l, m, alpha, atilde) / (m * atilde / (2 * rp) - alpha)
                  for m in _ms(l)], -1)
    _, mb = effective_m(n, l, mprime, alpha, atilde, cosb, spectrum)
    ms = np.array(_ms(l), float)
    return -2 * X * M * Om / (alpha / M) * np.sum(A * d2 * (ms - mb[..., None]) ** 2, -1)


# ---------------------------------------------------------------------------
# Total angular momentum (eqn:J-unlocked), stable for invL -> 0
# ---------------------------------------------------------------------------
def J_unlocked(S0, Sc0, cosb0, L, sgn=1):
    """eqn:J-unlocked: ``sqrt(S_0^2 + (L + sgn S_c0)^2 + 2 S_0 (L + sgn S_c0) cos b_0)``."""
    Ls = L + sgn * Sc0
    return np.sqrt(S0**2 + Ls**2 + 2 * S0 * Ls * cosb0)


def J_minus_L_unlocked(S0, s0, cosb0, invL):
    """``(J - L_*, J/L_*)`` for eqn:J-unlocked with signed cloud spin ``s0``,
    stable for ``invL = 1/L_* -> 0``."""
    S0, s0, cosb0, invL = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (S0, s0, cosb0, invL)))
    P = (S0**2 + s0**2) * invL + 2 * s0 + 2 * S0 * (1 + s0 * invL) * cosb0   # (J^2 - L^2)/L
    JoL = np.sqrt(np.maximum(1 + invL * P, 0.0))
    return P / (1 + JoL), JoL


def _cos_from_J(D, S, s, invL):
    """eqn:unlocked-beta-X, ``cos b = (J^2 - S^2 - Lam^2)/(2 S Lam)`` with
    ``Lam = L + s``, written with ``D = J - L`` so that ``invL = 0`` is regular."""
    return ((D - s) * (2 + (D + s) * invL) - S * S * invL) / (2 * S * (1 + s * invL))


# ---------------------------------------------------------------------------
# Timescales (Sec. 4.4)
# ---------------------------------------------------------------------------
def T_depl_unlocked(T_abs, mprime):
    """eqn:Tdepl-unlocked: ``T_abs/|m'|``."""
    return T_abs / abs(mprime)


def T_align_unlocked(S, Sc, L, sgn, T_abs):
    """eqn:Talign-unlocked: ``(S_c/S + sgn S_c/(L + sgn S_c))^{-1} T_abs`` (``L = inf`` allowed)."""
    S, Sc, L = (np.asarray(x, dtype=float) for x in (S, Sc, L))
    with np.errstate(divide="ignore", invalid="ignore"):
        second = np.where(np.isinf(L), 0.0, sgn * Sc / (L + sgn * Sc))
    return T_abs / (Sc / S + second)


def T_prec_unlocked(T_align, T_abs, T_lt):
    """eqn:Tprec-unlocked: ``(T_align/T_abs) T_lt``."""
    return T_align / T_abs * T_lt


def T_flip(Sc, L, T_abs):
    """eqn:T_flip: ``(S_c - L_*)/L_* T_abs`` (as printed; not derived in the paper)."""
    return (Sc - L) / L * T_abs


def JpL_geometry_printed(S, Sc, L, eps):
    """eqn:JpL-geometry: ``S + S_c - (J + L) ~ S (S_c - L) eps^2 / (2 (S + S_c - L))``, ``eps = pi - beta``."""
    return S * (Sc - L) / (2 * (S + Sc - L)) * eps**2


# ---------------------------------------------------------------------------
# Single-state reduction (Sec. 4.2)
# ---------------------------------------------------------------------------
class Unlocked:
    """Single orbit-aligned state ``|n l m'>`` (Sec. 4.2).

    Parameters
    ----------
    alpha0, X0, cosbeta0 : initial data (``M_0 = 1``).
    q, a, e : orbit (needed for ``T_tidal``, ``gamma_dS``, ``L_*``); or give
        ``L_star`` / ``S0_over_L`` for the final state only.
    atilde0 : initial BH spin (default: threshold of ``|n l l>``).
    mprime : the populated state (default ``l sgn(cos beta_0)``).
    geodetic : keep ``gamma_dS`` in eqn:dotvarphi-unlocked.
    backreaction : ``False`` sets ``1/L_* = 0`` (reservoir limit).
    """

    def __init__(self, alpha0, X0, cosbeta0, q=None, a=None, e=0.0, *, L_star=None, S0_over_L=None,
                 atilde0=None, mprime=None, n=2, l=1, spectrum=None, geodetic=True, backreaction=True):
        self.alpha0, self.X0, self.cosbeta0 = float(alpha0), float(X0), float(cosbeta0)
        self.n, self.l = n, l
        self.spectrum = ts.default_spectrum(spectrum)
        self.mprime = int(mprime if mprime is not None else (l if cosbeta0 >= 0 else -l))
        self.sgn = 1 if self.mprime > 0 else -1
        self.M_tot = 1.0 + self.X0
        self.q, self.a, self.e = q, a, float(e)
        self.atilde0 = float(ts.spec_threshold(self.spectrum, n, l, l, self.alpha0)) if atilde0 is None else float(atilde0)
        self.S0 = self.atilde0
        self.Sc0 = abs(self.mprime) * self.X0 / self.alpha0
        L = None
        if q is not None and a is not None:
            L = float(ts.L_star(q, a, self.M_tot, e))
        if L_star is not None:
            L = float(L_star)
        if S0_over_L is not None:
            L = self.S0 / S0_over_L if S0_over_L > 0 else np.inf
        if L is None:
            raise ValueError("give (q, a), L_star or S0_over_L")
        self.L_phys = L
        self.gamma = float(ts.gamma_dS(q, a, e)) if (geodetic and q is not None and a is not None) else 0.0
        self.invL = (1.0 / L if np.isfinite(L) else 0.0) if backreaction else 0.0
        D, JoL = J_minus_L_unlocked(self.S0, self.sgn * self.Sc0, self.cosbeta0, self.invL)
        self.J_minus_L, self.J_over_L = float(D), float(JoL)

    # -- state maps --------------------------------------------------------
    def M(self, X):
        return self.M_tot / (1.0 + np.asarray(X, dtype=float))

    def alpha(self, X):
        """eqn:dotalpha-reduced."""
        return self.alpha0 * self.M_tot / (1.0 + np.asarray(X, dtype=float))

    def s(self, X):
        """Signed cloud spin along ``L_hat_*``: ``m' X M^2/alpha``."""
        return self.mprime * np.asarray(X, dtype=float) * self.M(X) ** 2 / self.alpha(X)

    def cosbeta(self, X, S, clip=True):
        """eqn:unlocked-beta-X."""
        c = _cos_from_J(self.J_minus_L, np.asarray(S, dtype=float), self.s(X), self.invL)
        return np.clip(c, -1.0, 1.0) if clip else c

    def atilde(self, X, S):
        return np.asarray(S, dtype=float) / self.M(X) ** 2

    # -- rates ---------------------------------------------------------------
    def _rates(self, X, S, cosb=None):
        al, at = self.alpha(X), self.atilde(X, S)
        cb = self.cosbeta(X, S) if cosb is None else np.asarray(cosb, dtype=float)
        j = _ms(self.l).index(self.mprime)
        G = _gammas(self.n, self.l, al, at, self.spectrum)
        Gp = orbit_widths(self.n, self.l, al, at, cb, gammas=G)[..., j] / self.M(X)
        Sm = orbit_spin_rates(self.n, self.l, al, at, cb, gammas=G)[..., j] / self.M(X)
        return Gp, Sm

    def Gamma_prime(self, X, S, cosb=None):
        """``Gamma'_{n l m'}`` of the populated state (units ``1/M_0``)."""
        return self._rates(X, S, cosb)[0]

    def Xdot(self, X, S, cosb=None):
        """eqn:dotX-unlocked: ``2 X (1+X) Gamma'_{nlm'}`` (``cosb`` overrides eqn:unlocked-beta-X)."""
        X = np.asarray(X, dtype=float)
        return 2 * X * (1 + X) * self.Gamma_prime(X, S, cosb)

    def Sdot(self, X, S, cosb=None):
        """eqn:dotS-unlocked: ``-(2 X M^2/alpha) sum_m m Gamma_{nlm} d^2``."""
        X = np.asarray(X, dtype=float)
        return -2 * X * self.M(X) ** 2 / self.alpha(X) * self._rates(X, S, cosb)[1]

    def betadot(self, X, S, cosb=None):
        """eqn:dotbeta-unlocked (with the orbital backreaction)."""
        X, S = np.asarray(X, dtype=float), np.asarray(S, dtype=float)
        cb = self.cosbeta(X, S) if cosb is None else np.asarray(cosb, dtype=float)
        sb = np.sqrt(1 - cb * cb)
        if self.invL == 0:
            return self.betadot_reservoir(X, S, cb)
        Lam = 1 / self.invL + self.s(X)
        mM2a = self.mprime * self.M(X) ** 2 / self.alpha(X)
        return (self.Sdot(X, S, cb) * (S + Lam * cb)
                + mM2a * self.Xdot(X, S, cb) / (1 + X) * (Lam + S * cb)) / (S * Lam * sb)

    def betadot_reservoir(self, X, S, cosb=None):
        """eqn:dotbeta-unlocked-reservoir (large ``L_*``)."""
        X, S = np.asarray(X, dtype=float), np.asarray(S, dtype=float)
        al, at = self.alpha(X), self.atilde(X, S)
        cb = self.cosbeta(X, S) if cosb is None else np.asarray(cosb, dtype=float)
        sb = np.sqrt(1 - cb * cb)
        j = _ms(self.l).index(self.mprime)
        G = _gammas(self.n, self.l, al, at, self.spectrum) / self.M(X)[..., None]
        d2 = wigner_d2(self.l, cosb=cb)[..., :, j]
        ms = np.array(_ms(self.l), float)
        return 2 * X * self.M(X) ** 2 / (al * S * sb) * np.sum((self.mprime - ms * cb[..., None]) * G * d2, -1)

    def T_lt(self, X, S):
        """``T_lt = 1/(E_{n l l} - E_{n l, l-1})`` at the current (off-threshold) spin."""
        return ts.T_lt(self.alpha(X), self.atilde(X, S), self.n, self.l, self.l, self.M(X), self.spectrum)

    def phidot(self, X, S):
        """eqn:dotvarphi-unlocked: ``J/(L + m'XM^2/alpha) (gamma_dS L + m'XM^2/(alpha S T_lt))``."""
        s = self.s(X)
        geo = self.gamma * self.L_phys if (self.gamma and np.isfinite(self.L_phys)) else 0.0
        return self.J_over_L / (1 + s * self.invL) * (geo + s / (np.asarray(S, float) * self.T_lt(X, S)))

    # -- timescales (Sec. 4.4), at state (X, S) (default: initial) ----------
    def _state(self, X, S):
        return (self.X0 if X is None else X), (self.S0 if S is None else S)

    def T_abs(self, X=None, S=None):
        X, S = self._state(X, S)
        return ts.T_abs(self.alpha(X), self.n, self.l, None, self.M(X), self.spectrum)

    def T_tidal(self, X=None):
        X = self.X0 if X is None else X
        return ts.T_tidal(self.alpha(X), self.q, self.a, X, self.e, self.M(X))

    def T_depl(self, X=None, S=None):
        """eqn:Tdepl-unlocked."""
        return T_depl_unlocked(self.T_abs(X, S), self.mprime)

    def T_align(self, X=None, S=None):
        """eqn:Talign-unlocked."""
        X, S = self._state(X, S)
        L = np.inf if self.invL == 0 else 1 / self.invL
        return T_align_unlocked(S, abs(self.s(X)), L, self.sgn, self.T_abs(X, S))

    def T_prec(self, X=None, S=None):
        """eqn:Tprec-unlocked."""
        X, S = self._state(X, S)
        return T_prec_unlocked(self.T_align(X, S), self.T_abs(X, S), self.T_lt(X, S))

    def T_flip(self, X=None):
        """eqn:T_flip."""
        X = self.X0 if X is None else X
        return T_flip(abs(self.s(X)), 1 / self.invL if self.invL else np.inf, self.T_abs(X))

    # -- final state ---------------------------------------------------------
    def final_state(self, **kw):
        """Branches and Fig. 3 classification for this initial condition
        (see :func:`unlocked_final_state`)."""
        L = np.inf if self.invL == 0 else 1 / self.invL
        res = unlocked_final_state(self.alpha0, self.X0, self.cosbeta0, L=L, atilde0=self.atilde0,
                                   n=self.n, l=self.l, spectrum=self.spectrum, mprime0=self.mprime, **kw)
        for k, v in vars(res).items():
            if isinstance(v, np.ndarray) and v.ndim == 0:
                setattr(res, k, v.item())
        return res

    # -- integration ---------------------------------------------------------
    def integrate(self, t_max=None, t_eval=None, n_out=400, rtol=1e-10, atol=1e-12, sin_stop=1e-6,
                  rate_stop=1e-9, X_stop=1e-10, method="DOP853", max_T=1e3):
        """Integrate eqn:dotX-unlocked, eqn:dotS-unlocked, eqn:dotvarphi-unlocked.

        Variables ``(ln X, S, phi)``; ``cos(beta)`` from eqn:unlocked-beta-X
        (clipped to ``[-1, 1]``: at ``beta = 0, pi`` the flow preserves
        collinearity).  Stops at ``t_max`` (default ``max_T`` initial
        ``T_abs``), when ``sin(beta) < sin_stop`` *and* ``|Gamma'| T_abs,0 <
        rate_stop`` (an (anti-)aligned cloud relaxed onto the threshold), or at
        ``X < X_stop X_0``.  Returns a SimpleNamespace with ``t, X, S, atilde,
        M, alpha, cosbeta, beta, phi, mprime_dominant`` and ``status``.
        """
        if t_max is None:
            t_max = max_T * float(self.T_abs())

        def rhs(t, y):
            X, S = math.exp(y[0]), y[1]
            Gp, Sm = self._rates(X, S)
            M = float(self.M(X))
            return [2 * (1 + X) * float(Gp), -2 * X * M * M / float(self.alpha(X)) * float(Sm),
                    float(self.phidot(X, S))]

        Tabs0 = float(self.T_abs())

        def ev_sin(t, y):  # (anti-)aligned AND relaxed onto the threshold (Gamma' ~ 0)
            X, S = math.exp(y[0]), y[1]
            c = float(self.cosbeta(X, S, clip=False))
            g = abs(float(self.Gamma_prime(X, S))) * Tabs0
            return max(math.sqrt(max(1 - c * c, 0.0)) / sin_stop, g / rate_stop) - 1.0
        ev_sin.terminal, ev_sin.direction = True, -1

        def ev_X(t, y):
            return y[0] - math.log(X_stop * self.X0)
        ev_X.terminal, ev_X.direction = True, -1

        sol = solve_ivp(rhs, (0.0, t_max), [math.log(self.X0), self.S0, 0.0], method=method, rtol=rtol,
                        atol=atol, dense_output=True, events=[ev_sin, ev_X])
        t_end = sol.t[-1]
        if t_eval is None:
            t_eval = np.concatenate([[0.0], np.geomspace(1e-4 * float(self.T_abs()), t_end, n_out - 1)])
        t_eval = np.asarray(t_eval, float)
        t_eval = t_eval[t_eval <= t_end]
        y = sol.sol(t_eval)
        X, S = np.exp(y[0]), y[1]
        cb = self.cosbeta(X, S)
        status = "t_max"
        if sol.t_events[0].size:
            status = "aligned" if cb[-1] > 0 else "anti-aligned"
        elif sol.t_events[1].size:
            status = "exhausted"
        return SimpleNamespace(
            t=t_eval, X=X, S=S, M=self.M(X), alpha=self.alpha(X), atilde=self.atilde(X, S), cosbeta=cb,
            beta=np.arccos(cb), phi=y[2], status=status, t_end=t_end, solver=sol,
            mprime_dominant=dominant_mprime(self.n, self.l, self.alpha(X), self.atilde(X, S), cb, self.spectrum))


# ---------------------------------------------------------------------------
# Final states (Sec. 4.3) and the Fig. 3 classification
# ---------------------------------------------------------------------------
def _golden_min(f, a, b, iters=40):
    """Vectorised golden-section minimisation of ``f`` on ``[a, b]``; returns min value."""
    g = (math.sqrt(5) - 1) / 2
    a, b = np.asarray(a, float), np.asarray(b, float)
    fa, fb = f(a), f(b)
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(iters):
        left = fc < fd                     # minimum in [a, d]
        b_new = np.where(left, d, b)
        a_new = np.where(left, a, c)
        c_new = np.where(left, b_new - g * (b_new - a_new), d)
        d_new = np.where(left, c, a_new + g * (b_new - a_new))
        fnew = f(np.where(left, c_new, d_new))
        fc, fd = np.where(left, fnew, fd), np.where(left, fc, fnew)
        a, b, c, d = a_new, b_new, c_new, d_new
    return np.minimum(np.minimum(fc, fd), np.minimum(fa, fb))


def unlocked_final_state(alpha0, X0, cosb0, L=None, S0_over_L=None, atilde0=None, n=2, l=1,
                         spectrum=None, mprime0=None, color_by="branch", growing="any",
                         area_theorem=True, n_S=192, refine=True, method="auto"):
    """Final state in the unlocked regime from conservation laws (Sec. 4.3, Fig. 3).

    Vectorised over ``alpha0, X0, cosb0``.  ``M_0 = 1``; the BH starts with
    spin ``atilde0`` (default: on the threshold of ``|n l l>``, as in Fig. 3);
    the cloud starts in ``|n l m'_0>`` with ``m'_0 = l sgn(cos b_0)`` unless
    ``mprime0`` is given.  Give ``L`` (``inf`` allowed) or ``S0_over_L``.

    Logic (literal reading of the paragraph around eqn:branches and of the
    caption of fig:final-state-unlocked):

    1. ``J`` from eqn:J-unlocked.  Branch final spins ``S_f + S_cf``:
       ``J - L`` (alignment), ``L - J`` (anti-alignment, ``L > S_f + S_cf``),
       ``J + L`` (anti-alignment, ``L < S_f + S_cf``; unstable, never realised).
       ``X_f`` of each from eqn:Xf-locked with ``m_a -> |m'| = l`` (or
       root-finding on a general threshold).
    2. If the first two branches both give ``X_f <= 0``: EXHAUST.
    3. Otherwise, exhaustion is *excluded* if every admissible final BH spin
       ``S_f`` (``|cos b_f| <= 1`` with eqn:unlocked-exhausted-endpoint, the
       area theorem with ``M_f = (1+X_0)``, ``S_f <= M_f^2``) leaves at least one
       orbit-aligned state with ``Gamma' > 0`` (``growing="any"``; or only the
       initial state ``m'_0``: ``growing="initial"``).  Then the outcome is
       ALIGN/ANTI -- chosen by the branch with ``X_f > 0`` (``color_by="branch"``,
       default: alignment for ``J - L_*``, anti-alignment for ``L_* - J``, as
       stated by eqn:branches and the caption of fig:final-state-unlocked) or
       by the sign of ``cos(beta_0)``, i.e. of ``m'_0`` (``color_by="mprime0"``).
       The two differ only where a retrograde start (``m'_0 < 0``) ends on the
       ``J - L_*`` branch, i.e. aligns after the orbit flips: for the panels of
       Fig. 3 this happens only for ``alpha_0 = 0.1``, ``S_0/L_* = 2``,
       ``X_0 >~ 0.084``, ``cos(beta_0) <~ -0.645``, which the published figure
       colours as anti-alignment (``"mprime0"``).
    4. Otherwise UNDETERMINED (gray).

    Returns a SimpleNamespace with ``outcome``, ``X_f`` (of the realised or
    conditional branch; NaN for EXHAUST), ``X_f_align``, ``X_f_anti``,
    ``X_f_JpL``, ``J_minus_L``, ``Z = S|_{X=0}``, ``S_f_range`` (lo, hi),
    ``min_growth`` (min over admissible ``S_f`` of the largest ``M_f Gamma'``),
    ``exhaustion_excluded``, ``exhaustion_only``.
    """
    spectrum = ts.default_spectrum(spectrum)
    alpha0, X0, cosb0 = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (alpha0, X0, cosb0)))
    shape = alpha0.shape
    if _is_analytic(spectrum):
        thr = ThresholdCurve(spectrum, n, l, l)
    else:
        thr = ThresholdCurve(spectrum, n, l, l, alpha_range=(0.98 * alpha0.min(), 1.02 * (alpha0 * (1 + X0)).max()))
    S0 = thr(alpha0) if atilde0 is None else np.broadcast_to(np.asarray(atilde0, float), shape)
    if mprime0 is None:
        mp0 = np.where(cosb0 >= 0, l, -l)
    else:
        mp0 = np.broadcast_to(np.asarray(mprime0), shape)
    sgn = np.sign(mp0)
    Sc0 = l * X0 / alpha0                                         # |m'| X_0 M_0^2/alpha_0
    if S0_over_L is not None:
        invL = np.asarray(S0_over_L, float) / S0
    elif L is not None:
        L = np.asarray(L, float)
        with np.errstate(divide="ignore"):
            invL = np.where(np.isinf(L), 0.0, 1.0 / L)
    else:
        raise ValueError("give L or S0_over_L")
    invL = np.broadcast_to(invL, shape) * 1.0
    D, JoL = J_minus_L_unlocked(S0, sgn * Sc0, cosb0, invL)       # eqn:J-unlocked
    Z = Sigma_threshold(0.0, alpha0, X0, l, thr)                  # S|_{X=0} (m_a -> |m'|)
    with np.errstate(divide="ignore"):
        JpL = np.where(invL > 0, 2.0 / np.where(invL > 0, invL, 1.0) + D, np.inf)
    # --- branches (eqn:branches with eqn:Xf-locked, m_a -> |m'|)
    Xf1 = np.where(D > Z, Xf_threshold(D, alpha0, X0, l, thr, method), -np.inf)
    Xf2 = np.where(-D > Z, Xf_threshold(-D, alpha0, X0, l, thr, method), -np.inf)
    with np.errstate(invalid="ignore"):
        Xf3 = np.where(np.isfinite(JpL) & (JpL > Z),
                       Xf_threshold(np.where(np.isfinite(JpL), JpL, 0.0), alpha0, X0, l, thr, method), -np.inf)
    exhaustion_only = (Xf1 <= 0) & (Xf2 <= 0)
    # --- admissible exhausted final spins
    Mf = 1.0 + X0
    alf = alpha0 * Mf
    S_lo = np.abs(D)
    S_hi = np.minimum(JpL, Mf**2)
    if area_theorem:
        A0 = 1.0 + np.sqrt(np.maximum(1.0 - S0**2, 0.0))            # M_0^2 + sqrt(M_0^4 - S_0^2)
        rhs = A0 - Mf**2
        S_area = np.where(rhs > 0, np.sqrt(np.maximum(Mf**4 - rhs**2, 0.0)), Mf**2)
        S_hi = np.minimum(S_hi, S_area)

    def growth(Sf):
        """Largest (or initial-state) M_f Gamma' at the exhausted endpoint with BH spin Sf."""
        E = (lambda x: x[..., None]) if Sf.ndim > D.ndim else (lambda x: x)
        Dx, iL, Mx = E(D), E(invL), E(Mf)
        # eqn:unlocked-exhausted-endpoint; at S_f = 0 (J = L_*) the obliquity is undefined, and
        # irrelevant: on a non-rotating BH all Gamma_{nlm} are equal, so Gamma' does not depend on it
        num = (Dx * (2 + Dx * iL)) - Sf**2 * iL
        cbf = np.clip(np.divide(num, 2 * Sf, out=np.ones(np.broadcast(num, Sf).shape), where=Sf > 0), -1, 1)
        W = orbit_widths(n, l, E(alf), np.clip(Sf / Mx**2, 0, 1), cbf, spectrum)
        if growing == "any":
            return W.max(-1)
        if growing != "initial":
            raise ValueError(growing)
        j = np.broadcast_to(E((l - mp0).astype(int)), W.shape[:-1])
        return np.take_along_axis(W, j[..., None], -1)[..., 0]

    nonempty = S_lo <= S_hi
    u = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n_S))           # endpoint-clustered samples
    Sgrid = S_lo[..., None] + (np.maximum(S_hi, S_lo) - S_lo)[..., None] * u
    Gs = growth(Sgrid)
    imin = np.argmin(Gs, -1)
    gmin = np.take_along_axis(Gs, imin[..., None], -1)[..., 0]
    if refine:
        ia, ib = np.maximum(imin - 1, 0), np.minimum(imin + 1, n_S - 1)
        a_ = np.take_along_axis(Sgrid, ia[..., None], -1)[..., 0]
        b_ = np.take_along_axis(Sgrid, ib[..., None], -1)[..., 0]
        gmin = np.minimum(gmin, _golden_min(growth, a_, b_))
    gmin = np.where(nonempty, gmin, np.inf)
    excluded = (~exhaustion_only) & (gmin > 0)
    # --- classification
    if color_by == "branch":
        good = np.where(Xf1 > 0, ALIGN, ANTI)
    elif color_by == "mprime0":
        good = np.where(mp0 > 0, ALIGN, ANTI)
    else:
        raise ValueError(color_by)
    outcome = np.where(exhaustion_only, EXHAUST, np.where(excluded, good, UNDETERMINED))
    Xf = np.where(Xf1 > 0, Xf1, np.where(Xf2 > 0, Xf2, np.nan))
    Xf = np.where(exhaustion_only, np.nan, Xf)
    return SimpleNamespace(outcome=outcome, X_f=Xf, X_f_align=Xf1, X_f_anti=Xf2, X_f_JpL=Xf3,
                           J_minus_L=D, J_over_L=JoL, Z=Z, S0=S0, Sc0=Sc0, invL=invL, mprime0=mp0,
                           S_f_range=(S_lo, S_hi), min_growth=gmin, exhaustion_excluded=excluded,
                           exhaustion_only=exhaustion_only)


def unlocked_final_state_map(alpha0, S0_over_L, X0_grid, cosb0_grid, **kw):
    """Fig. 3 (fig:final-state-unlocked) on ``meshgrid(X0_grid, cosb0_grid)``
    (arrays of shape ``(len(cosb0_grid), len(X0_grid))``) at fixed ``alpha_0``
    and ``S_0/L_*``.  Keyword arguments go to :func:`unlocked_final_state`."""
    Xg, Cg = np.meshgrid(np.asarray(X0_grid, float), np.asarray(cosb0_grid, float))
    res = unlocked_final_state(alpha0, Xg, Cg, S0_over_L=S0_over_L, **kw)
    res.X0, res.cosbeta0 = Xg, Cg
    return res
