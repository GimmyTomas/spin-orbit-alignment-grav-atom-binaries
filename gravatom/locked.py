"""Locked co-precession (Sec. 3): reduced flow, closed-form final states, timescales.

Conventions: ``M_0 = 1`` (initial BH mass), so ``mu = alpha_0`` and the total
mass is ``M + M_c = 1 + X_0``.  The cloud is in ``|a> = |n l m>`` with
``m = l`` (``|b_i> = |n l, m-i>``) and the BH sits on the superradiant
threshold of ``|a>`` throughout (threshold drift, Sec. 3.3).  Orbital
backreaction enters only through ``1/L_*`` (``invL``), so the no-backreaction
limit ``L_* -> infinity`` is ``invL = 0`` exactly.

Main objects
------------
:class:`ThresholdCurve`    ``atilde_thr(alpha)`` of a spectrum and its derivative.
:class:`Locked`            state maps along the threshold, the reduced flow
                           eqn:dotX-reduced / eqn:dotbeta-reduced / eqn:dotphi-locked,
                           its time integration, final state and timescales.
:func:`locked_final_state` closed-form (or root-found) endpoints of Sec. 3.5,
                           vectorised over ``(X_0, cos beta_0)``.
:func:`locked_final_state_map`  the same on a grid, parametrised by
                           ``(alpha_0, B_0)`` as in Fig. 2 (fig:final-state).

Outcome codes (shared with :mod:`gravatom.unlocked`): ``ALIGN = 0``,
``ANTI = 1``, ``EXHAUST = 2``, ``UNDETERMINED = 3``.
"""
from __future__ import annotations

import math
import warnings
from types import SimpleNamespace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from .spectrum import Detweiler, threshold_analytic
from . import timescales as ts

__all__ = [
    "ALIGN", "ANTI", "EXHAUST", "UNDETERMINED", "OUTCOME_NAMES",
    "ThresholdCurve", "Locked",
    "kappa_analytic", "Sigma_threshold", "J_minus_L", "J_from_initial",
    "S_exhausted", "S_exhausted_printed", "Xf_closed_form", "Xf_root", "Xf_threshold",
    "cosbetaf_exhausted", "cosbetaf_locked_printed",
    "alignment_bounds_printed", "locked_final_state", "locked_final_state_map",
    "T_depl_formula", "T_align_formula", "T_align_explicit",
]

ALIGN, ANTI, EXHAUST, UNDETERMINED = 0, 1, 2, 3
OUTCOME_NAMES = {ALIGN: "alignment", ANTI: "anti-alignment", EXHAUST: "exhaustion",
                 UNDETERMINED: "undetermined"}


# ---------------------------------------------------------------------------
# Threshold curve
# ---------------------------------------------------------------------------
def _is_analytic(spectrum):
    return isinstance(spectrum, Detweiler) and spectrum.E_in_Gamma == "mu"


class ThresholdCurve:
    """Superradiant threshold ``atilde_thr(alpha)`` of ``|n l m>`` for a spectrum.

    For Detweiler(``E_in_Gamma="mu"``) this is exactly eqn:threshold
    (``4 m alpha/(m^2 + 4 alpha^2)``).  For any other spectrum the threshold is
    tabulated with ``spectrum.threshold`` on ``npts`` Chebyshev nodes of
    ``alpha_range`` and interpolated with a cubic spline (``tabulate=False``
    calls ``spectrum.threshold`` at every evaluation instead).
    """

    def __init__(self, spectrum=None, n=2, l=1, m=None, alpha_range=None, npts=129, tabulate=True):
        self.spectrum = ts.default_spectrum(spectrum)
        self.n, self.l = n, l
        self.m = l if m is None else m
        self.analytic = _is_analytic(self.spectrum)
        self._spline = None
        if not self.analytic and tabulate:
            if alpha_range is None:
                raise ValueError("alpha_range is required to tabulate a numerical threshold")
            lo, hi = float(alpha_range[0]), float(alpha_range[1])
            pad = 0.02 * (hi - lo) + 1e-4 * hi
            lo, hi = max(lo - pad, 1e-4), hi + pad
            k = np.arange(npts)
            x = np.sort(0.5 * (lo + hi) - 0.5 * (hi - lo) * np.cos(np.pi * k / (npts - 1)))
            y = np.array([self.spectrum.threshold(n, l, self.m, float(al)) for al in x])
            self._spline = CubicSpline(x, y)
            self.alpha_range = (lo, hi)

    def __call__(self, alpha):
        if self.analytic:
            return threshold_analytic(self.m, np.asarray(alpha, dtype=float)) * 1.0
        if self._spline is not None:
            return self._spline(np.asarray(alpha, dtype=float)) * 1.0
        return ts.spec_threshold(self.spectrum, self.n, self.l, self.m, alpha)

    def derivative(self, alpha, h=1e-6):
        """``d atilde_thr / d alpha``."""
        alpha = np.asarray(alpha, dtype=float)
        m = self.m
        if self.analytic:  # d/dalpha of eqn:threshold
            return 4.0 * m * (m * m - 4.0 * alpha**2) / (m * m + 4.0 * alpha**2) ** 2
        if self._spline is not None:
            return self._spline(alpha, 1) * 1.0
        return (self(alpha + h) - self(alpha - h)) / (2 * h)


def kappa_analytic(alpha, m=1):
    """eqn:kappa: ``(1 - (mu/m) dS/dM|_thr)^{-1} ~ (m^2+4a^2)^2 / (m^2 (m^2-4a^2))``."""
    alpha = np.asarray(alpha, dtype=float)
    return (m * m + 4 * alpha**2) ** 2 / (m * m * (m * m - 4 * alpha**2))


# ---------------------------------------------------------------------------
# Conservation-law geometry (Sec. 3.5); everything in units M_0 = 1
# ---------------------------------------------------------------------------
def Sigma_threshold(X, alpha0, X0, m=1, thr=None):
    """``S + S_c`` along the threshold as a function of the cloud fraction ``X``.

    ``M = (1+X_0)/(1+X)``, ``alpha = alpha_0 (1+X_0)/(1+X)``
    (eqn:dotalpha-reduced), ``S = atilde_thr(alpha) M^2``, ``S_c = m X M^2/alpha``.
    ``thr`` is a :class:`ThresholdCurve` (default: eqn:threshold).
    """
    X = np.asarray(X, dtype=float)
    M = (1.0 + X0) / (1.0 + X)
    al = alpha0 * M
    at = threshold_analytic(m, al) if thr is None else thr(al)
    return at * M * M + m * X * M * M / al


def J_minus_L(Sigma0, cosb0, invL):
    """``(J - L_*, J/L_*)`` for ``J = |Sigma_0 S_hat + L_* L_hat|``, computed
    stably for any ``1/L_* >= 0`` (``invL = 0``: ``J - L_* -> Sigma_0 cos beta_0``).

    ``J^2 = L^2 + Sigma_0^2 + 2 L Sigma_0 cos(beta_0)`` (eqn:J-locked-initial).
    """
    Sigma0, cosb0, invL = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (Sigma0, cosb0, invL)))
    JoL = np.sqrt(np.maximum(1.0 + Sigma0**2 * invL**2 + 2.0 * Sigma0 * invL * cosb0, 0.0))
    D = (Sigma0**2 * invL + 2.0 * Sigma0 * cosb0) / (1.0 + JoL)
    return D, JoL


def J_from_initial(Sigma0, cosb0, L):
    """eqn:J-locked-initial: ``J = sqrt(L^2 + Sigma_0^2 + 2 L Sigma_0 cos beta_0)``."""
    return np.sqrt(L * L + Sigma0**2 + 2.0 * L * Sigma0 * cosb0)


def S_exhausted(alpha0, X0, m=1, thr=None):
    """``S|_{X=0}``: BH spin on the threshold at ``M = 1 + X_0`` (eqn:critical-condition)."""
    return Sigma_threshold(0.0, alpha0, X0, m, thr)


def S_exhausted_printed(alpha0, X0, m=1, M0=1.0):
    """eqn:critical-condition as printed: ``4 m a_0 M_0^2 (1+X_0)^3 / (m^2 + 4 a_0^2 (1+X_0)^2)``."""
    alpha0, X0 = np.asarray(alpha0, dtype=float), np.asarray(X0, dtype=float)
    return 4 * m * alpha0 * M0**2 * (1 + X0) ** 3 / (m * m + 4 * alpha0**2 * (1 + X0) ** 2)


def Xf_closed_form(Lam, alpha0, X0, m=1, M0=1.0):
    """eqn:Xf-locked as printed, with ``|J - L_*|`` replaced by ``Lam``.

    Returns NaN where the square root is imaginary (no solution on the
    analytic threshold).  ``X_f <= 0`` means the cloud is exhausted first.
    """
    Lam, alpha0, X0 = (np.asarray(x, dtype=float) for x in (Lam, alpha0, X0))
    k = 1.0 + X0 - alpha0 * Lam / (m * M0**2)
    with np.errstate(invalid="ignore", divide="ignore"):
        rad = 1.0 - 16.0 * alpha0**2 / m**2 * k**2
        return (1.0 + X0) / (2.0 * k) * (1.0 + np.sqrt(rad)) - 1.0


def Xf_root(Lam, alpha0, X0, m=1, thr=None, X_hi=None, iters=80):
    """Solve ``Sigma(X_f) = Lam`` on the (general) threshold by vectorised bisection.

    ``Sigma(X)`` is increasing in ``X`` while ``alpha < m/2``.  Returns the
    root in ``[0, X_hi]`` (``X_hi`` default ``max(X_0, 1)``), ``-inf`` if
    ``Lam <= Sigma(0)`` (exhaustion first) and NaN if ``Lam > Sigma(X_hi)``.
    """
    Lam, alpha0, X0 = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (Lam, alpha0, X0)))
    X_hi = np.maximum(X0, 1.0) if X_hi is None else np.broadcast_to(np.asarray(X_hi, float), Lam.shape)
    lo = np.zeros(Lam.shape)
    hi = np.array(X_hi, dtype=float)
    f0 = Sigma_threshold(lo, alpha0, X0, m, thr) - Lam
    fh = Sigma_threshold(hi, alpha0, X0, m, thr) - Lam
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fm = Sigma_threshold(mid, alpha0, X0, m, thr) - Lam
        left = fm > 0
        hi = np.where(left, mid, hi)
        lo = np.where(left, lo, mid)
    out = 0.5 * (lo + hi)
    out = np.where(f0 >= 0, -np.inf, out)
    out = np.where(fh < 0, np.nan, out)
    return out if out.ndim else float(out)


def Xf_threshold(Lam, alpha0, X0, m=1, thr=None, method="auto"):
    """``X_f`` from ``S_f + S_cf = Lam``: closed form (eqn:Xf-locked) for the
    analytic threshold, bisection otherwise (``method`` = "closed"/"root"/"auto")."""
    analytic = thr is None or thr.analytic
    if method == "closed" or (method == "auto" and analytic):
        return Xf_closed_form(Lam, alpha0, X0, m)
    return Xf_root(Lam, alpha0, X0, m, thr)


def cosbetaf_exhausted(Sigma0, cosb0, Z, invL):
    """eqn:cosbeta-reduced at ``X = 0``: ``[Sigma_0 cos b_0 + (Sigma_0^2 - Z^2)/(2L)] / Z``
    with ``Z = S|_{X=0}``."""
    return (Sigma0 * cosb0 + 0.5 * (Sigma0**2 - Z**2) * invL) / Z


def cosbetaf_locked_printed(alpha0, X0, cosb0, L, m=1, M0=1.0):
    """eqn:betaf-locked as printed (analytic threshold, initial BH on threshold)."""
    alpha0, X0, cosb0, L = (np.asarray(x, dtype=float) for x in (alpha0, X0, cosb0, L))
    T = 1.0 + X0
    P = X0 + 4 * alpha0**2 / (m * m + 4 * alpha0**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        invL = np.where(np.isinf(L), 0.0, 1.0 / L)
    return ((m * m + 4 * alpha0**2 * T**2) / (4 * alpha0**2 * T**3) * P
            * (cosb0 + m * M0**2 / (2 * alpha0) * invL * P)
            - 2 * m * alpha0 * M0**2 * T**3 * invL / (m * m + 4 * alpha0**2 * T**2))


def alignment_bounds_printed(Sigma0, Z, invL):
    """Right-hand sides of eqn:spin-alignment and eqn:spin-anti-alignment:
    returns ``(c_align, c_anti)``; alignment iff ``cos b_0 > c_align``,
    anti-alignment iff ``cos b_0 < c_anti``."""
    corr = (Sigma0**2 - Z**2) * invL / (2.0 * Sigma0)
    return Z / Sigma0 - corr, -Z / Sigma0 - corr


def locked_final_state(alpha0, X0, cosb0, B0=None, L=None, n=2, l=1, spectrum=None,
                       method="auto", thr=None):
    """Final state of locked co-precession from conservation laws (Sec. 3.5).

    Vectorised over ``alpha0, X0, cosb0`` and the backreaction specification:
    either ``B0 = (S_0+S_c0)/L_*`` (eqn:backreaction-parameter; ``B0 = 0`` is
    the no-backreaction limit) or ``L`` (``np.inf`` allowed).  The BH starts on
    the threshold of ``|n l l>``.

    Returns a SimpleNamespace with ``outcome`` (ALIGN/ANTI/EXHAUST),
    ``X_f`` (0 for exhaustion), ``cosbeta_f`` (+-1 for (anti-)alignment),
    ``Sigma0``, ``Z = S|_{X=0}``, ``J_minus_L``, ``invL``.
    """
    m = l
    spectrum = ts.default_spectrum(spectrum)
    alpha0, X0, cosb0 = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (alpha0, X0, cosb0)))
    if thr is None:
        if _is_analytic(spectrum):
            thr = ThresholdCurve(spectrum, n, l, m)
        else:
            thr = ThresholdCurve(spectrum, n, l, m,
                                 alpha_range=(0.98 * np.min(alpha0), np.max(alpha0 * (1 + X0)) * 1.02))
    Sigma0 = Sigma_threshold(X0, alpha0, X0, m, thr)        # S_0 + S_c0 (BH on threshold)
    if B0 is not None:
        invL = np.asarray(B0, dtype=float) / Sigma0
    elif L is not None:
        L = np.asarray(L, dtype=float)
        with np.errstate(divide="ignore"):
            invL = np.where(np.isinf(L), 0.0, 1.0 / L)
    else:
        raise ValueError("give B0 or L")
    invL = np.broadcast_to(invL, Sigma0.shape)
    Z = Sigma_threshold(0.0, alpha0, X0, m, thr)             # eqn:critical-condition
    D, _ = J_minus_L(Sigma0, cosb0, invL)                    # J - L_*
    outcome = np.where(np.abs(D) > Z, np.where(D > 0, ALIGN, ANTI), EXHAUST)
    Xf = Xf_threshold(np.abs(D), alpha0, X0, m, thr, method)  # eqn:Xf-locked
    Xf = np.where(outcome == EXHAUST, 0.0, Xf)
    cbf = cosbetaf_exhausted(Sigma0, cosb0, Z, invL)         # eqn:betaf-locked
    cbf = np.where(outcome == ALIGN, 1.0, np.where(outcome == ANTI, -1.0, cbf))
    return SimpleNamespace(outcome=outcome, X_f=Xf, cosbeta_f=cbf, Sigma0=Sigma0, Z=Z,
                           J_minus_L=D, invL=invL)


def locked_final_state_map(alpha0, B0, X0_grid, cosb0_grid, n=2, l=1, spectrum=None, method="auto"):
    """Fig. 2 (fig:final-state): final state on the grid ``X0_grid x cosb0_grid``
    (``meshgrid(..., indexing="xy")``, i.e. arrays of shape
    ``(len(cosb0_grid), len(X0_grid))``) at fixed ``alpha_0`` and ``B_0``."""
    Xg, Cg = np.meshgrid(np.asarray(X0_grid, float), np.asarray(cosb0_grid, float))
    res = locked_final_state(alpha0, Xg, Cg, B0=B0, n=n, l=l, spectrum=spectrum, method=method)
    res.X0, res.cosbeta0 = Xg, Cg
    return res


# ---------------------------------------------------------------------------
# Timescale formulas (Sec. 3.6)
# ---------------------------------------------------------------------------
def T_depl_formula(Sc_over_S, OmegazTlt, T_abs, T_tidal, T_lt, C1, m=1):
    """eqn:T_align (first): ``m/(2C_1^2) (1 + S_c/S - Omega_z T_lt)^2 T_abs (T_tidal/T_lt)^2``."""
    return m / (2.0 * C1**2) * (1.0 + Sc_over_S - OmegazTlt) ** 2 * T_abs * (T_tidal / T_lt) ** 2


def T_align_formula(Sc_over_S, B, T_depl):
    """eqn:T_align (second): ``(1 + S/S_c)/(1 + B) T_depl`` (pass ``-B`` near anti-alignment)."""
    return (1.0 + 1.0 / Sc_over_S) / (1.0 + B) * T_depl


def T_align_explicit(alpha, a_over_M, q, X, Sc_over_S, e=0.0, state="211", M_in_Msun=10.0):
    """eqn:T-align-explicit as printed, in **years**."""
    alpha = np.asarray(alpha, dtype=float)
    pre = ((1 - e * e) ** 3 * (1 + X) ** -2 / q**2 * (1 + Sc_over_S) ** 2 * (1 + 1 / Sc_over_S)
           * (M_in_Msun / 10.0) * (a_over_M / 1e3) ** 6)
    if state == "211":
        return pre * 2.6e-3 * (alpha / 0.2) ** 10 / (1 + 4 * alpha**2)
    if state == "322":
        return pre * 0.37 * (alpha / 0.2) ** 6 * (1 + alpha**2) / (1 - alpha**2 + alpha**4)
    raise ValueError(state)


# ---------------------------------------------------------------------------
# The reduced locked system
# ---------------------------------------------------------------------------
class Locked:
    """Reduced locked co-precession of Sec. 3 for one initial condition.

    Parameters
    ----------
    alpha0, X0, cosbeta0 : initial fine-structure constant, cloud fraction
        ``M_c0/M_0``, cosine of the obliquity.  The BH starts on the threshold.
    q, a, e : companion mass ratio, semi-major axis (units of ``M_0``) and
        eccentricity.  Needed for the dynamics; the final state only needs
        ``L_*``, which can alternatively be given through ``L_star`` or ``B0``.
    n, l : the multiplet; ``|a> = |n l l>``.
    spectrum : spectrum object (default Detweiler, ``E = mu`` in the widths).
    kappa : ``"analytic"`` (eqn:kappa, the choice of Sec. 5.1) or
        ``"numeric"`` (exact ``dS/dM`` along the spectrum's own threshold).
    omega_z : keep the ``Omega_z T_lt`` terms in eqn:locked-populations,
        eqn:dotX-reduced, eqn:dotbeta-reduced (default True).
    geodetic : include ``gamma_dS`` (eqn:geodetic) in ``Omega_z`` and
        eqn:dotphi-locked (default True).
    backreaction : if False, ``1/L_* -> 0`` in every backreaction term
        (orbit fixed, the reservoir limit); ``gamma_dS L_*`` still uses the
        physical ``L_*``.
    threshold : a prebuilt :class:`ThresholdCurve` covering ``[alpha_0, alpha_0 (1+X_0)]``
        (default: built from ``spectrum`` with ``threshold_npts`` nodes).
    splitting : energy differences in the denominators of eqn:locked-populations
        (hence of eqn:dotX-reduced and eqn:dotbeta-reduced).
        ``"linear"`` (default): the equations as printed, which assume a
        hyperfine splitting linear in ``m`` (``H_lt = L_z/T_lt``), i.e.
        ``E_a - E_b2 = 2 (E_a - E_b1) = 2/T_lt``.
        ``"spectrum"``: the spectrum's own ``E_a - E_b1`` and ``E_a - E_b2``.
        Going back one step, to eqn:adiabatic-elimination with
        eqn:locked-feedback, ``c_b2 = Vbar_b2a c_a/(E_a - E_b2 - 2 Omega_z)``, so

            c_b2 = -(T_lt/(2 T_tidal)) C_2 sin^2(beta) / (f_2 - Omega_z T_lt) c_a ,
            f_2 = (E_a - E_b2) T_lt / 2 ,

        which is eqn:locked-populations for ``f_2 = 1`` (``c_b1`` is
        unaffected: ``T_lt`` *is* ``1/(E_a - E_b1)``).  For the analytic
        spectrum eqn:E_nlm the two options coincide; with Leaver's energies
        ``f_2 = 1.072`` on the threshold at ``alpha = 0.2``.  The reduced
        curves of Fig. 4 of the paper use ``"spectrum"``.
    initial_K : the constant ``K`` of eqn:Scons, ``(J^2 - L_*^2)/(2 L_*)``,
        that is inserted in eqn:cosbeta-reduced and in the endpoints of Sec. 3.5.
        ``None`` (default): eqn:J-locked-initial as printed, i.e. the initial
        cloud spin is ``S_c,0 = m_a M_c,0/mu`` along the BH spin.
        ``"seeded"``: the ``K`` of the adiabatically eliminated initial state
        from which the master-equation runs of Sec. 5 start
        (:meth:`seed_state`).  That state carries the equatorial cloud spin
        ``S_c,x ~ -T_lt tau_y`` (Sec. 3.4), so its total angular momentum
        differs from eqn:J-locked-initial at relative order
        ``T_lt/T_tidal``; the reduced flow then starts at
        ``cos(beta) = cosbeta_start != cos(beta_0)`` and ends on the endpoint
        of the master run.  This is how the dashed curves and the stars of
        Fig. 4 and the locked final states of Table 1 are obtained.
        A number: a value of ``K`` computed elsewhere (e.g. with
        ``gravatom.master.MasterSystem.bh_quantities`` for any initial state).
        Unlike ``transverse_spin``, eqn:cosbeta-reduced itself is used as
        printed; only the constant changes.
    transverse_spin : if True, keep the equatorial cloud spin
        ``S_c,x = -T_lt tau_y`` (Sec. 3.4, below eqn:dotphi-locked; ``S_c^perp``
        at the end of Sec. 3.6) carried by the adiabatically eliminated state.
        It enters the conserved ``K`` of eqn:Scons through the *initial* state
        (as in the master-equation runs of Sec. 5, which start from
        eqn:adiabatic-elimination) and the map ``cos beta(X)``, which then
        solves ``(S+S_c) cos b + S_c,x sin b + ((S+S_c)^2 + S_c,x^2)/(2L) = K``.
        ``S_c,x`` vanishes at every endpoint, but shifts ``K`` by
        ``O(T_lt/T_tidal)``.  Default False: eqn:cosbeta-reduced and
        eqn:J-locked-initial as printed.
    """

    def __init__(self, alpha0, X0, cosbeta0, q=None, a=None, e=0.0, *, L_star=None, B0=None,
                 n=2, l=1, spectrum=None, kappa="analytic", omega_z=True, geodetic=True,
                 backreaction=True, transverse_spin=False, threshold=None, threshold_npts=129,
                 threshold_tabulate=True, splitting="linear", initial_K=None):
        self.alpha0, self.X0, self.cosbeta0 = float(alpha0), float(X0), float(cosbeta0)
        self.n, self.l, self.m = n, l, l
        self.spectrum = ts.default_spectrum(spectrum)
        if kappa not in ("analytic", "numeric"):
            raise ValueError("kappa must be 'analytic' or 'numeric'")
        if splitting not in ("linear", "spectrum"):
            raise ValueError("splitting must be 'linear' or 'spectrum'")
        if initial_K is not None and transverse_spin:
            raise ValueError("initial_K and transverse_spin are alternative treatments of the initial cloud spin")
        self.kappa_mode, self.omega_z, self.geodetic = kappa, bool(omega_z), bool(geodetic)
        self.splitting = splitting
        self.q, self.a, self.e = q, a, float(e)
        self.M_tot = 1.0 + self.X0
        self.mu = self.alpha0
        self.C1, self.C2 = ts.tidal_C1(n, l), ts.tidal_C2(n, l)
        self.thr = threshold if threshold is not None else ThresholdCurve(
            self.spectrum, n, l, l, alpha_range=(self.alpha0, self.alpha0 * self.M_tot),
            npts=threshold_npts, tabulate=threshold_tabulate)
        self.S0 = float(self.thr(self.alpha0))                    # BH on threshold, M_0 = 1
        self.Sc0 = self.m * self.X0 / self.alpha0
        self.Sigma0 = self.S0 + self.Sc0
        # orbit
        if q is not None and a is not None:
            self.L_phys = float(ts.L_star(q, a, self.M_tot, e))
            self.gamma = float(ts.gamma_dS(q, a, e)) if geodetic else 0.0
        else:
            self.L_phys = None
            self.gamma = 0.0
        if L_star is not None:
            self.L_phys = float(L_star)
        if B0 is not None:
            self.L_phys = self.Sigma0 / B0 if B0 > 0 else np.inf
        if self.L_phys is None:
            raise ValueError("give (q, a), L_star or B0")
        self.backreaction = bool(backreaction)
        self.invL = (1.0 / self.L_phys if np.isfinite(self.L_phys) else 0.0) if backreaction else 0.0
        self.B0 = self.Sigma0 * self.invL
        self.transverse_spin = bool(transverse_spin)
        self.Sx0 = 0.0
        if self.transverse_spin:
            self._need_orbit()
            sb0 = math.sqrt(max(1.0 - self.cosbeta0**2, 0.0))
            self.Sx0 = float(self.S_perp(self.X0, self.cosbeta0, sb0))
        sb0 = math.sqrt(max(1.0 - self.cosbeta0**2, 0.0))
        # K of eqn:Scons: (J^2 - L^2)/(2L) = Sigma.L_hat + |Sigma|^2/(2L)
        self.K = (self.Sigma0 * self.cosbeta0 + self.Sx0 * sb0
                  + 0.5 * (self.Sigma0**2 + self.Sx0**2) * self.invL)
        self.seed = None
        if isinstance(initial_K, str):
            if initial_K != "seeded":
                raise ValueError("initial_K must be None, 'seeded' or a number")
            self.seed = self.seed_state()
            self.K = self.seed.K
        elif initial_K is not None:
            self.K = float(initial_K)
        # left end of the reduced curve: eqn:cosbeta-reduced at X = X_0 (= cos beta_0 unless initial_K is given)
        self.cosbeta_start = (self.K - 0.5 * self.Sigma0**2 * self.invL - self.Sx0 * sb0
                              - 0.5 * self.Sx0**2 * self.invL) / self.Sigma0
        JoL = math.sqrt(max(1.0 + 2.0 * self.K * self.invL, 0.0))
        self.J_minus_L, self.J_over_L = 2.0 * self.K / (1.0 + JoL), JoL     # eqn:J-locked-initial
        self.J = self.J_over_L * self.L_phys if np.isfinite(self.L_phys) else np.inf
        self._final = None

    def S_perp(self, X, cosb, sinb=None):
        """Equatorial cloud spin of the adiabatic state, ``S_c,x = -T_lt tau_y``
        (eqn:tau_y_simple; Sec. 3.4)."""
        cosb = np.asarray(cosb, dtype=float)
        sinb = np.sqrt(np.maximum(1.0 - cosb * cosb, 0.0)) if sinb is None else sinb
        D1, _ = self._denoms(X, cosb)
        return -(self.T_lt(X) * self.C1 * math.sqrt(2.0 / self.m) * self.S_c(X) / self.T_tidal(X)
                 * sinb * cosb / D1)

    def seed_state(self):
        """The adiabatically eliminated initial state of the runs of Sec. 5 and
        its angular momentum.

        eqn:adiabatic-elimination made explicit with eqn:locked-feedback, on
        the three states ``|a>, |b_1>, |b_2>``, at ``(X_0, cos beta_0)``:

            c_b1/c_a = Vbar_b1a / [(E_a - E_b1)(1 + S_c/S) - Omega_z - i Gamma_b1],
            c_b2/c_a = Vbar_b2a / [E_a - E_b2 - 2 Omega_z - i Gamma_b2],

        with eqn:Vb1a-Vb2a, ``Omega_z`` of eqn:Omega-z-locked, ``S_c = m_a
        X_0 M_0^2/alpha_0``, the energy differences and widths of the spectrum
        (whatever ``splitting``: this is the state of the master equations),
        and ``sum |c|^2 = 1``.  It is the three-state form of
        ``MasterSystem.locked_initial_state(mode="explicit")``.

        Returns a SimpleNamespace with the amplitudes ``c = (c_a, c_b1, c_b2)``,
        the cloud spin ``Sc`` (BH-frame components, eqn:cloud-observables),
        its magnitude ``Sc_norm``, the total angular momentum ``J`` and the
        invariant ``K = (J^2 - L_*^2)/(2 L_*)`` of eqn:Scons.
        """
        self._need_orbit()
        X0, cb = self.X0, self.cosbeta0
        sb = math.sqrt(max(1.0 - cb * cb, 0.0))
        l, m = self.l, self.m
        dE1 = 1.0 / float(self.T_lt(X0))                                   # M(X_0) = M_0 = 1
        dE2 = float(ts.spec_dE(self.spectrum, self.n, l, m, m - 2, self.alpha0, self.S0))
        G1, G2 = float(self.Gamma_b(X0, 1)), float(self.Gamma_b(X0, 2))
        Tt = float(self.T_tidal(X0))
        Oz = float(self.Omega_z(X0, cb))                                   # eqn:Omega-z-locked
        c1 = -self.C1 * sb * cb / Tt / (dE1 * (1.0 + self.Sc0 / self.S0) - Oz - 1j * G1)
        c2 = -self.C2 * sb * sb / Tt / (dE2 - 2.0 * Oz - 1j * G2)
        c = np.array([1.0, c1, c2], dtype=complex)
        c = c / np.linalg.norm(c)
        f = self.X0 / self.alpha0                                          # M_c0/mu
        lam1, lam2 = math.sqrt(l / 2.0), math.sqrt(l - 0.5)                # (L_x)_{a b1}, (L_x)_{b1 b2}
        w = lam1 * np.conj(c[0]) * c[1] + lam2 * np.conj(c[1]) * c[2]
        Sc = f * np.array([2.0 * w.real, 2.0 * w.imag,
                           l * abs(c[0]) ** 2 + (l - 1) * abs(c[1]) ** 2 + (l - 2) * abs(c[2]) ** 2])
        Sz = self.S0 + Sc[2]
        K = Sc[0] * sb + Sz * cb + 0.5 * (Sc[0] ** 2 + Sc[1] ** 2 + Sz**2) * self.invL
        JoL = math.sqrt(max(1.0 + 2.0 * K * self.invL, 0.0))
        return SimpleNamespace(c=c, Sc=Sc, Sc_norm=float(np.linalg.norm(Sc)), K=float(K),
                               J=JoL * self.L_phys if np.isfinite(self.L_phys) else np.inf)

    # -- state maps along the threshold (vectorised in X) -------------------
    def M(self, X):
        """BH mass from ``M + M_c = const`` (units ``M_0``)."""
        return self.M_tot / (1.0 + np.asarray(X, dtype=float))

    def alpha(self, X):
        """eqn:dotalpha-reduced: ``alpha = alpha_0 (1+X_0)/(1+X)``."""
        return self.alpha0 * self.M_tot / (1.0 + np.asarray(X, dtype=float))

    def atilde(self, X):
        """BH spin on the threshold of ``|a>`` (eqn:threshold for Detweiler)."""
        return self.thr(self.alpha(X))

    def S(self, X):
        return self.atilde(X) * self.M(X) ** 2

    def S_c(self, X):
        """``S_c = m_a X M^2/alpha``."""
        return self.m * np.asarray(X, dtype=float) * self.M(X) ** 2 / self.alpha(X)

    def Sigma(self, X):
        return self.S(X) + self.S_c(X)

    def cosbeta(self, X, clip=True):
        """eqn:cosbeta-reduced: ``cos b = [K - (S+S_c)^2/(2L)] / (S+S_c)`` with
        ``K = (S_0+S_c0) cos b_0 + (S_0+S_c0)^2/(2L)`` (or the ``K`` selected
        with ``initial_K``; or the implicit ``transverse_spin`` version, solved
        by fixed-point iteration)."""
        Sig = self.Sigma(X)
        c = (self.K - 0.5 * Sig**2 * self.invL) / Sig
        if self.transverse_spin:
            for _ in range(30):
                cc = np.clip(c, -1.0, 1.0)
                Sx = self.S_perp(X, cc)
                c_new = (self.K - Sx * np.sqrt(1.0 - cc * cc) - 0.5 * (Sig**2 + Sx**2) * self.invL) / Sig
                if np.all(np.abs(c_new - c) < 1e-15):
                    c = c_new
                    break
                c = c_new
        return np.clip(c, -1.0, 1.0) if clip else c

    def B(self, X):
        """Instantaneous backreaction parameter ``(S+S_c)/L_*``."""
        return self.Sigma(X) * self.invL

    # -- timescales and rates at the state X --------------------------------
    def _need_orbit(self):
        if self.q is None or self.a is None:
            raise ValueError("the dynamics needs q and a")

    def T_tidal(self, X):
        self._need_orbit()
        return ts.T_tidal(self.alpha(X), self.q, self.a, X, self.e, self.M(X))

    def T_lt(self, X):
        """eqn:T_lt (definition) on the threshold."""
        return ts.T_lt(self.alpha(X), self.atilde(X), self.n, self.l, self.m, self.M(X), self.spectrum)

    def Gamma_b(self, X, i):
        """``Gamma_{b_i}`` on the threshold, units ``1/M_0``."""
        return ts.spec_Gamma(self.spectrum, self.n, self.l, self.m - i, self.alpha(X), self.atilde(X)) / self.M(X)

    def T_abs(self, X):
        """eqn:T_abs at the current ``alpha``."""
        return -1.0 / self.Gamma_b(X, 1)

    def kappa(self, X):
        """Threshold-drift prefactor: eqn:kappa (analytic) or the exact
        ``(1 - (mu/m) dS/dM)^{-1} = 1/(1 - (alpha/m)(2 atilde + alpha atilde'))``."""
        al = self.alpha(X)
        if self.kappa_mode == "analytic":
            return kappa_analytic(al, self.m)
        return 1.0 / (1.0 - (al / self.m) * (2.0 * self.thr(al) + al * self.thr.derivative(al)))

    def Omega_z(self, X, cosb=None):
        """eqn:Omega-z-locked: ``-sqrt(2/m) C_1 S_c cos(b)/(T_tidal L_*) + gamma_dS (S+S_c)``."""
        cb = self.cosbeta(X) if cosb is None else cosb
        out = -math.sqrt(2.0 / self.m) * self.C1 / self.T_tidal(X) * self.S_c(X) * self.invL * cb
        return out + self.gamma * self.Sigma(X)

    def f2(self, X):
        """``(E_a - E_b2) T_lt/2``: 1 for ``splitting="linear"`` (eqn:locked-populations
        as printed), the value of the spectrum on the threshold for ``"spectrum"``."""
        if self.splitting == "linear":
            return 1.0 + 0.0 * np.asarray(X, float)
        al, at = self.alpha(X), self.atilde(X)
        return (ts.spec_dE(self.spectrum, self.n, self.l, self.m, self.m - 2, al, at)
                / (2.0 * ts.spec_dE(self.spectrum, self.n, self.l, self.m, self.m - 1, al, at)))

    def _denoms(self, X, cosb=None):
        """Denominators of eqn:locked-populations: ``1 + S_c/S - Omega_z T_lt`` and
        ``f_2 - Omega_z T_lt`` (``f_2 = 1`` as printed; see ``splitting``)."""
        OT = self.Omega_z(X, cosb) * self.T_lt(X) if self.omega_z else 0.0 * np.asarray(X, float)
        D1 = 1.0 + self.S_c(X) / self.S(X) - OT
        D2 = self.f2(X) - OT
        return D1, D2

    def populations(self, X):
        """eqn:locked-populations: ``(c_b1/c_a, c_b2/c_a)`` (with ``f_2`` of ``splitting``)."""
        cb = self.cosbeta(X)
        sb2 = 1.0 - cb * cb
        sb = np.sqrt(sb2)
        r = self.T_lt(X) / self.T_tidal(X)
        D1, D2 = self._denoms(X)
        return -r * self.C1 * sb * cb / D1, -r / 2.0 * self.C2 * sb2 / D2

    def tau_y(self, X):
        """eqn:tau_y_simple."""
        cb = self.cosbeta(X)
        D1, _ = self._denoms(X)
        return (self.C1 * math.sqrt(2.0 / self.m) * self.S_c(X) / self.T_tidal(X)
                * np.sqrt(1 - cb * cb) * cb / D1)

    def bracket(self, X, cosb=None):
        """Square bracket of eqn:dotX-reduced / eqn:dotbeta-reduced (units ``1/M_0``).
        ``cosb`` overrides eqn:cosbeta-reduced (used to integrate beta independently)."""
        cb = self.cosbeta(X) if cosb is None else np.asarray(cosb, dtype=float)
        sb2 = 1.0 - cb * cb
        D1, D2 = self._denoms(X, cb)
        return (self.C1**2 * self.Gamma_b(X, 1) * sb2 * cb * cb / D1**2
                + self.C2**2 * self.Gamma_b(X, 2) * sb2 * sb2 / (2.0 * D2**2))

    def Xdot(self, X, cosb=None):
        """eqn:dotX-reduced (with the selected kappa)."""
        X = np.asarray(X, dtype=float)
        r = self.T_lt(X) / self.T_tidal(X)
        return 2.0 * X * (1.0 + X) * self.kappa(X) / self.m * r * r * self.bracket(X, cosb)

    def betadot(self, X, form="printed", cosb=None):
        """eqn:dotbeta-reduced.

        ``form="printed"``: second line (kappa-free);
        ``"first"``: first line, ``(1/kappa) Xdot/(X(1+X)) (...)`` with the
        analytic kappa of eqn:kappa as printed;
        ``"exact"``: ``d beta/dt`` of eqn:cosbeta-reduced along the flow,
        using the exact ``dSigma/dX`` of the spectrum's threshold.
        """
        X = np.asarray(X, dtype=float)
        cb = self.cosbeta(X) if cosb is None else np.asarray(cosb, dtype=float)
        sb = np.sqrt(1.0 - cb * cb)
        Sc, S = self.S_c(X), self.S(X)
        geo = cb / sb / (1.0 + S / Sc) + Sc * self.invL / sb
        if form == "printed":
            r = self.T_lt(X) / self.T_tidal(X)
            return 2.0 / self.m * r * r * geo * self.bracket(X, cb)
        if form == "first":
            return self.Xdot(X, cb) / (kappa_analytic(self.alpha(X), self.m) * X * (1 + X)) * geo
        if form == "exact":
            h = 1e-6 * np.maximum(X, 1e-12)
            dSig = (self.Sigma(X + h) - self.Sigma(X - h)) / (2 * h)
            Sig = S + Sc
            return dSig * self.Xdot(X) / Sig * (cb / sb + Sig * self.invL / sb)
        raise ValueError(form)

    def phidot(self, X):
        """eqn:dotphi-locked (third line):
        ``J [gamma_dS - sqrt(2/m) C_1 cos(b) / (T_tidal (1 + S/S_c) L_*)]``."""
        cb = self.cosbeta(X)
        geo = self.gamma * self.L_phys if (self.gamma and np.isfinite(self.L_phys)) else 0.0
        return self.J_over_L * (geo - math.sqrt(2.0 / self.m) * self.C1 * cb
                                / (self.T_tidal(X) * (1.0 + self.S(X) / self.S_c(X))))

    def phidot_first_line(self, X):
        """eqn:dotphi-locked, first line, with ``tau_y`` from eqn:tau_y_simple."""
        cb = self.cosbeta(X)
        sb = np.sqrt(1 - cb * cb)
        ty = self.tau_y(X)
        L = self.L_phys
        geoL = self.gamma * L if (self.gamma and np.isfinite(L)) else 0.0
        if self.invL == 0:
            return self.J_over_L * (geoL * sb - ty / self.S(X)) / sb
        return self.J_over_L * L * (geoL * sb - ty / self.S(X)) / (L * sb - self.T_lt(X) * ty)

    # -- final state (Sec. 3.5) ---------------------------------------------
    def final_state(self, method="auto"):
        """Endpoint from conservation laws; SimpleNamespace(outcome, X_f, cosbeta_f, ...)."""
        if self._final is None:
            Z = float(Sigma_threshold(0.0, self.alpha0, self.X0, self.m, self.thr))    # eqn:critical-condition
            D = self.J_minus_L
            outcome = (ALIGN if D > 0 else ANTI) if abs(D) > Z else EXHAUST
            X_f = float(Xf_threshold(abs(D), self.alpha0, self.X0, self.m, self.thr, method)) \
                if outcome != EXHAUST else 0.0                                        # eqn:Xf-locked
            cbf = {ALIGN: 1.0, ANTI: -1.0}.get(outcome, (self.K - 0.5 * Z * Z * self.invL) / Z)  # eqn:betaf-locked
            self._final = SimpleNamespace(outcome=outcome, X_f=X_f, cosbeta_f=cbf, Sigma0=self.Sigma0, Z=Z,
                                          J_minus_L=D, invL=self.invL, K=self.K)
        return self._final

    # -- timescales (Sec. 3.6) ----------------------------------------------
    def T_depl(self, X=None, branch=+1, omega_z=None):
        """eqn:T_align: ``T_depl`` with ``Omega_z`` at ``cos(beta) = branch`` (+1: alignment,
        -1: anti-alignment).  ``omega_z=False`` drops ``Omega_z T_lt`` (eqn:T_align-small)."""
        X = self.X0 if X is None else X
        keep = self.omega_z if omega_z is None else omega_z
        OT = self.Omega_z(X, float(branch)) * self.T_lt(X) if keep else 0.0
        return T_depl_formula(self.S_c(X) / self.S(X), OT, self.T_abs(X), self.T_tidal(X),
                              self.T_lt(X), self.C1, self.m)

    def T_align(self, X=None, branch=+1, omega_z=None):
        """eqn:T_align: ``(1+S/S_c)/(1 +- B) T_depl`` (``branch=-1`` near anti-alignment:
        beta -> pi - beta and B -> -B)."""
        X = self.X0 if X is None else X
        return T_align_formula(self.S_c(X) / self.S(X), branch * self.B(X), self.T_depl(X, branch, omega_z))

    def T_align_small(self, X=None):
        """eqn:T_align-small: ``(1 + S/S_c) T_depl`` with ``Omega_z T_lt`` dropped."""
        X = self.X0 if X is None else X
        return (1.0 + self.S(X) / self.S_c(X)) * self.T_depl(X, +1, omega_z=False)

    def a_Omega(self, X=None):
        """``a_Omega`` from its definition (tidal part of Omega_z T_lt = 1 + S_c/S at cos b = 1)."""
        X = self.X0 if X is None else X
        return ts.a_Omega(self.alpha(X), X, self.S_c(X) / self.S(X), self.q, self.e, self.n, self.l,
                          self.M(X), self.spectrum)

    def T_align_strong(self, X=None, a_Omega=None):
        """eqn:T_align-strong: ``T_depl = (S_c/L)^2 [1 + (a/a_Omega)^{7/2}]^2 T_abs``,
        ``T_align = (L/S_c) T_depl`` (``a_Omega`` from its exact definition by default).
        Returns ``(T_depl, T_align)``."""
        X = self.X0 if X is None else X
        aO = self.a_Omega(X) if a_Omega is None else a_Omega
        ScL = self.S_c(X) * self.invL
        Td = ScL**2 * (1.0 + (self.a / aO) ** 3.5) ** 2 * self.T_abs(X)
        return Td, Td / ScL

    def T_prec(self, X=None):
        """``T_prec = (1+S/S_c)/(1+B) T_tidal / (sqrt(2/m_a) C_1)`` (Sec. 3.6)."""
        X = self.X0 if X is None else X
        return ((1.0 + self.S(X) / self.S_c(X)) / (1.0 + self.B(X)) * self.T_tidal(X)
                / (math.sqrt(2.0 / self.m) * self.C1))

    # -- time integration ---------------------------------------------------
    def integrate(self, t_max=None, t_eval=None, n_out=400, rtol=1e-10, atol=1e-12,
                  sin_stop=1e-6, X_stop=1e-10, method="DOP853", max_T=1e4):
        """Integrate eqn:dotX-reduced and eqn:dotphi-locked in time.

        The integration variable is ``ln X`` (the exhaustion approach is then
        linear); ``beta``, ``alpha``, ``atilde``, ``M`` follow algebraically from
        ``X`` (eqn:cosbeta-reduced, eqn:dotalpha-reduced, threshold).  The run
        stops at ``t_max`` or when the endpoint is reached: ``sin(beta) <
        sin_stop`` ((anti-)alignment, approached exponentially) or ``X <
        X_stop X_0`` (exhaustion).  Default ``t_max``: ``max_T`` times the
        initial e-folding time ``X/|Xdot|``.

        Returns a SimpleNamespace with arrays ``t, X, cosbeta, beta, alpha,
        atilde, M, S, S_c, phi`` and ``status``, plus the closed-form
        ``final`` state for comparison.  ``status`` is ``"aligned"``,
        ``"exhausted"``, ``"t_max"`` (the run reached ``t_max``) or
        ``"aborted"``: the solver stopped at ``t_end < t_max`` without reaching
        an endpoint.  This happens at a pole of eqn:dotX-reduced, where a
        denominator of eqn:locked-populations vanishes (retrograde orbits with
        ``a < a_Omega``): as an equation in time the reduced flow is singular
        there (``message`` holds the solver's message).
        """
        self._need_orbit()
        X0 = self.X0
        rate0 = abs(float(self.Xdot(X0))) / X0
        tau0 = 1.0 / rate0 if rate0 > 0 else np.inf
        if t_max is None:
            t_max = max_T * tau0

        def rhs(t, y):
            X = math.exp(y[0])
            return [float(self.Xdot(X)) / X, float(self.phidot(X))]

        def ev_sin(t, y):
            c = float(self.cosbeta(math.exp(y[0]), clip=False))
            return math.sqrt(max(1.0 - c * c, 0.0)) - sin_stop
        ev_sin.terminal, ev_sin.direction = True, -1

        def ev_X(t, y):
            return y[0] - math.log(X_stop * X0)
        ev_X.terminal, ev_X.direction = True, -1

        sol = solve_ivp(rhs, (0.0, t_max), [math.log(X0), 0.0], method=method, rtol=rtol,
                        atol=atol, dense_output=True, events=[ev_sin, ev_X])
        t_end = sol.t[-1]
        if t_eval is None:
            t_lo = min(1e-4 * tau0, 1e-3 * t_end) if np.isfinite(tau0) else 1e-3 * t_end
            t_eval = np.concatenate([[0.0], np.geomspace(t_lo, t_end, n_out - 1)])
        t_eval = np.asarray(t_eval, dtype=float)
        t_eval = t_eval[t_eval <= t_end]
        y = sol.sol(t_eval)
        X = np.exp(y[0])
        if sol.t_events[0].size:
            status = "aligned"
        elif sol.t_events[1].size:
            status = "exhausted"
        elif sol.status == 0 and t_end >= t_max * (1.0 - 1e-12):
            status = "t_max"
        else:
            status = "aborted"
        cb = self.cosbeta(X)
        D1, D2 = self._denoms(X)
        if np.any(D1 <= 0) or np.any(D2 <= 0):
            warnings.warn("Locked.integrate: a denominator 1 + S_c/S - Omega_z T_lt or 1 - Omega_z T_lt of "
                          "eqn:locked-populations crossed zero (frame-rotation resonance): adiabatic elimination "
                          "is not valid along this trajectory", RuntimeWarning)
        return SimpleNamespace(
            t=t_eval, X=X, cosbeta=cb, beta=np.arccos(cb), alpha=self.alpha(X), atilde=self.atilde(X),
            M=self.M(X), S=self.S(X), S_c=self.S_c(X), phi=y[1], status=status, t_end=t_end,
            message=str(sol.message), final=self.final_state(), solver=sol, tau0=tau0)
