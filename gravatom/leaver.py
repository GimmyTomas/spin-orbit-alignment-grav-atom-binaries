r"""Numerically exact spectrum of the gravitational atom (Leaver's method).

The paper computes the complex frequencies ``omega_{nlm} = E_{nlm} + i Gamma_{nlm}``
of the scalar quasi-bound states of a Kerr black hole "numerically using
Leaver's method" (Sec. 2.1, below eqn:Gamma_nlm; Sec. 5.1).  This module
implements that method from first principles, together with an independent
second solver that does not use a continued fraction and with a fast
interpolation table for use inside ODE right-hand sides.  Everything is in the units of
:mod:`gravatom.spectrum`: ``G = c = hbar = 1`` and frequencies are returned as
the dimensionless ``M*omega`` as functions of ``alpha = mu*M`` and of the
dimensionless spin ``atilde = a/M`` (so ``M = 1`` below and ``mu = alpha``).

The eigenvalue problem
----------------------
A mode ``Phi = exp(-i omega t + i m phi) S(theta) R(r)`` of the Klein--Gordon
equation ``(Box - mu^2) Phi = 0`` on Kerr (Boyer--Lindquist coordinates)
separates into [checked symbolically in ``symbolic/check_leaver_recurrence.py``]

* angular:  ``d/du[(1-u^2) dS/du] + [c^2 u^2 - m^2/(1-u^2) + Lambda] S = 0``,
  ``u = cos(theta)``, ``c^2 = a^2 (omega^2 - mu^2)``;
* radial:   ``Delta d/dr(Delta dR/dr) + [omega^2 (r^2+a^2)^2 - 4 a m omega r
  + a^2 m^2 - Delta (mu^2 r^2 + a^2 omega^2 + Lambda)] R = 0``,
  ``Delta = r^2 - 2r + a^2 = (r - r_+)(r - r_-)``, ``r_pm = 1 pm sqrt(1-a^2)``.

Quasi-bound states are purely ingoing at the horizon and decay at infinity,

    ``R ~ (r - r_+)^(-i sigma)``  for ``r -> r_+``,
    ``sigma = 2 r_+ (omega - m Omega_+)/(r_+ - r_-)``,  ``Omega_+ = a/(2 r_+)``,
    ``R ~ r^(chi - 1) exp(q r)``  for ``r -> oo``,
    ``q = -sqrt(mu^2 - omega^2)`` (``Re q < 0``),  ``chi = (mu^2 - 2 omega^2)/q``.

Solver 1 -- Leaver's continued fraction (``method="cf"``)
---------------------------------------------------------
Following Leaver (1985) and, for the massive field, Dolan (2007,
arXiv:0705.2880), write

    ``R = (r-r_+)^(-i sigma) (r-r_-)^(i sigma + chi - 1) exp(q r)
    sum_n a_n x^n``,   ``x = (r - r_+)/(r - r_-)``.

The coefficients obey the three-term recurrence
``alpha_n a_{n+1} + beta_n a_n + gamma_n a_{n-1} = 0`` with the coefficients of
:func:`radial_recurrence`, and the series converges at ``x = 1`` (infinity)
only for the *minimal* solution of the recurrence, i.e. when the continued
fraction

    ``F(omega) = beta_0 - alpha_0 gamma_1/(beta_1 - alpha_1 gamma_2/(beta_2 - ...)) = 0``.

The angular eigenvalue ``Lambda(omega)`` is obtained from Leaver's angular
ansatz ``S = exp(c u) (1-u^2)^(|m|/2) sum_p a_p (1+u)^p``, whose own three-term
recurrence (:func:`angular_recurrence`) gives a second continued fraction,
inverted ``l-|m|`` times so that the root continuously connected to
``Lambda = l(l+1)`` is the most stable one.  ``F(omega)`` is evaluated bottom-up
at a finite depth ``N`` and its root is found with a complex secant iteration.

*Depth.*  For large ``n`` the two solutions of the recurrence behave as
``a_n ~ exp(-+ 2 s sqrt(n))`` with ``s^2 = 2 |q| (r_+ - r_-)``, so the
truncation error of the continued fraction decreases only as
``exp(-4 s sqrt(N))``: the required depth scales as ``N ~ digits^2/(alpha^2
sqrt(1-atilde^2))`` and reaches ``10^6 - 10^7`` at ``alpha ~ 0.01``
(:func:`cf_depth`).  The backward evaluation is carried out in exact integer
(fixed-point) arithmetic of arbitrary precision, about six times faster than
mpmath; a plain mpmath evaluation is kept as the reference
(``arithmetic="mpmath"``).

*Precision.*  ``Gamma/E ~ alpha^(4l+4)`` (``1e-12`` for the (2,1) multiplet
at ``alpha = 0.08``, ``1e-19`` at ``alpha = 0.01``), so ``omega`` must be found
to that many significant digits *plus* the digits wanted for ``Gamma``.  The
working precision is chosen automatically (:func:`required_digits`).

Solver 2 -- direct integration (``method="direct"``)
----------------------------------------------------
An independent solver that uses neither the continued fraction nor Leaver's
angular recurrence.  With ``R = exp(q r) y(r)`` the radial equation becomes
``P2 y'' + P1 y' + P0 y = 0`` with quartic polynomial coefficients
(:func:`radial_ode_polynomials`).  The ingoing solution is the Frobenius series
at ``r_+`` (exponent ``-i sigma``, which the solver obtains from the indicial
equation), the decaying solution is the asymptotic series
``y = r^(chi-1) sum_k b_k r^(-k)`` evaluated where its smallest term is below
the tolerance, and the latter is continued inwards to the matching radius
``r_+ + (r_+ - r_-)/2`` by exact Taylor expansions about a geometric sequence of
centres (analytic continuation: each step has convergence ratio 1/2).  The
eigenvalue is the root of the Wronskian of the two solutions.  The angular
eigenvalue is computed spectrally, from the tridiagonal matrix of
``L^2 - c^2 cos^2(theta)`` in the basis of spherical harmonics.  Its cost is
almost independent of ``alpha`` (about 0.1--0.2 s per evaluation), which makes
it the method of choice at small ``alpha``; the two solvers agree to all
digits wherever both are affordable (see ``validation/validate_leaver.py``).

Branch identification
---------------------
States are labelled ``(n, l, m)`` by continuity with the hydrogenic limit
eqn:E_nlm.  For ``alpha <= ALPHA_HYDROGENIC`` the root is searched from
eqn:E_nlm directly; above, the state is tracked in ``alpha`` at fixed spin by
predictor--corrector continuation (:func:`track_omega`), and every corrector
step is required to stay within a fraction of the distance to the neighbouring
overtone ``n +- 1`` (:class:`BranchError` otherwise).

Public interface
----------------
:class:`Leaver` -- on-demand spectrum for any ``(n, l, m)``, same interface as
:class:`gravatom.spectrum.Spectrum` (``E``, ``Gamma``, ``dE``, ``omega``,
``threshold``); a fraction of a second to a few seconds per new point.

:class:`LeaverTable` -- polynomial (Chebyshev) interpolant of pre-computed
solutions for use inside ODE right-hand sides, about 10 microseconds per
look-up of a whole multiplet, or one to a few microseconds per point on
arrays.  ``LeaverTable.load()`` returns the shipped table of the (2,1)
triplet on ``alpha in [0.01, 0.45]``, ``atilde in [0, 0.998]`` (continued to
``atilde = 1``, see the class); ``LeaverTable.load((2, 1), (3, 2))`` adds the
(3,2) quintuplet.

:func:`solve_omega` -- the underlying solver (full-precision ``mpmath.mpc``).

Exact properties used and tested
--------------------------------
``Gamma_{nlm} = 0`` exactly where ``E_{nlm} = m Omega_+`` (the superradiant
threshold); ``omega_{n l m}(-atilde) = omega_{n l,-m}(atilde)``.

Validation
----------
``symbolic/check_leaver_recurrence.py`` derives every recurrence used here
from the Klein--Gordon equation on Kerr.  ``validation/validate_leaver.py``
tests convergence in depth and in precision, the agreement of the two solvers
and of a third, brute-force SciPy integration, the small-alpha limits
eqn:E_nlm and eqn:Gamma_nlm, the exact threshold property, Table I of Dolan
(2007) and the accuracy of the shipped tables.
``validation/build_leaver_tables.py`` regenerates (and ``--check`` re-tests)
the tables.

References
----------
E. W. Leaver, Proc. R. Soc. Lond. A 402, 285 (1985);
S. R. Dolan, Phys. Rev. D 76, 084001 (2007) [arXiv:0705.2880];
D. Baumann, H. S. Chia, J. Stout, L. ter Haar, JCAP 12 (2019) 006 [arXiv:1908.10370];
S. Detweiler, Phys. Rev. D 22, 2323 (1980).
"""
from __future__ import annotations

import math
import os

import mpmath as mp
import numpy as np

from .spectrum import Detweiler, Spectrum, threshold_analytic

__all__ = [
    "angular_recurrence", "angular_cf", "spheroidal_eigenvalue",
    "spheroidal_matrix_elements", "spheroidal_eigenvalue_spectral",
    "radial_constants", "radial_recurrence", "radial_cf", "cf_depth",
    "radial_ode_polynomials", "direct_wronskian",
    "hydrogenic_omega", "detweiler_scale", "required_digits",
    "solve_omega", "track_omega", "BranchError", "cf_newton_shift", "direct_newton_shift",
    "chebyshev_nodes",
    "Leaver", "LeaverTable", "DATA_DIR", "ALPHA_HYDROGENIC",
]

#: Directory of the shipped tables.
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

#: Below this ``alpha`` the hydrogenic formula eqn:E_nlm is used directly as the
#: starting guess; above, states are tracked by continuation in ``alpha``.
ALPHA_HYDROGENIC = 0.10

#: ``method="auto"`` uses the continued fraction when its depth is below this.
CF_AUTO_DEPTH = 40000

_GUARD_DIGITS = 10


class BranchError(RuntimeError):
    """The root finder left the basin of the requested ``(n, l, m)`` state."""


# =============================================================================
#  Angular equation
# =============================================================================
def angular_recurrence(p, c, km, Lam):
    r"""Three-term recurrence of Leaver's angular series.

    With ``u = cos(theta)`` and ``km = |m|``, the ansatz

        ``S(u) = exp(c u) (1 - u^2)^(km/2) sum_p a_p (1 + u)^p``

    in ``d/du[(1-u^2) S'] + [c^2 u^2 - m^2/(1-u^2) + Lambda] S = 0`` gives
    ``alpha_p a_{p+1} + beta_p a_p + gamma_p a_{p-1} = 0``.  Returns
    ``(alpha_p, beta_p, gamma_p)``.  (This is Leaver's 1985 angular recurrence
    for spin weight 0, with ``a omega -> c``; derived in
    ``symbolic/check_leaver_recurrence.py``.)  Only ring operations are used,
    so the arguments may be Python/mpmath numbers or SymPy expressions.
    """
    alpha = -2 * (p + 1) * (p + km + 1)
    beta = (p * (p - 1) + 2 * p * (km + 1 - 2 * c) - 2 * c * (km + 1)
            + km * (km + 1) - c * c - Lam)
    gamma = 2 * c * (p + km)
    return alpha, beta, gamma


def angular_cf(Lam, c, l, m, depth=None):
    r"""Leaver's angular continued fraction, inverted ``N = l - |m|`` times.

    Returns

        ``beta_N - alpha_{N-1} gamma_N/(beta_{N-1} - ... - alpha_0 gamma_1/beta_0)
        - alpha_N gamma_{N+1}/(beta_{N+1} - alpha_{N+1} gamma_{N+2}/(...))``,

    which vanishes when ``Lambda`` is an eigenvalue.  At ``c = 0`` it reduces
    to ``l(l+1) - Lambda``.
    """
    km = abs(m)
    N = l - km
    if depth is None:
        depth = N + 30 + mp.mp.dps
    # infinite part, evaluated bottom-up: f_p = beta_p - alpha_p gamma_{p+1}/f_{p+1}
    f = angular_recurrence(depth, c, km, Lam)[1]
    for p in range(depth - 1, N, -1):
        a_p, b_p, _ = angular_recurrence(p, c, km, Lam)
        f = b_p - a_p * (2 * c * (p + 1 + km)) / f
    a_N, b_N, g_N = angular_recurrence(N, c, km, Lam)
    res = b_N - a_N * (2 * c * (N + 1 + km)) / f
    # finite part, evaluated top-down: h_p = beta_p - alpha_{p-1} gamma_p/h_{p-1}
    if N > 0:
        h = angular_recurrence(0, c, km, Lam)[1]
        for p in range(1, N):
            a_pm1 = angular_recurrence(p - 1, c, km, Lam)[0]
            _, b_p, g_p = angular_recurrence(p, c, km, Lam)
            h = b_p - a_pm1 * g_p / h
        res = res - angular_recurrence(N - 1, c, km, Lam)[0] * g_N / h
    return res


def _lambda_guess(c2, l, m):
    """First-order perturbation theory, ``l(l+1) - c^2 <l m|cos^2|l m>``."""
    return l * (l + 1) - c2 * mp.mpf(2 * l * (l + 1) - 2 * m * m - 1) / ((2 * l - 1) * (2 * l + 3))


def _secant_real_or_complex(f, x0, x1, tol, maxit=60, what="secant"):
    f0, f1 = f(x0), f(x1)
    for _ in range(maxit):
        if f1 == f0:
            return x1
        dx = -f1 * (x1 - x0) / (f1 - f0)
        x0, f0 = x1, f1
        x1 = x1 + dx
        if abs(dx) <= tol * (1 + abs(x1)):
            return x1
        f1 = f(x1)
    raise RuntimeError(f"{what} did not converge")


def spheroidal_eigenvalue(c, l, m, guess=None):
    r"""Angular separation constant ``Lambda_{lm}(c)`` from Leaver's continued fraction.

    ``Lambda`` is defined by the angular equation of the module docstring,
    ``c^2 = a^2 (omega^2 - mu^2)``, and is continuously connected to
    ``l(l+1)`` at ``c = 0`` (it depends on ``c^2`` only; either sign of ``c``
    may be used).  Evaluated at the current mpmath precision.
    """
    c = mp.mpmathify(c)
    if c == 0:
        return mp.mpf(l * (l + 1))
    c2 = c * c
    x0 = _lambda_guess(c2, l, m) if guess is None else guess
    x1 = x0 + abs(c2) ** 2 / 100 + mp.mpf(10) ** (-(mp.mp.dps // 2))
    tol = mp.mpf(10) ** (-(mp.mp.dps - 3))
    return _secant_real_or_complex(lambda L: angular_cf(L, c, l, m), x0, x1, tol,
                                   what="angular continued fraction")


def spheroidal_matrix_elements(lp, m):
    r"""``<lp m|cos^2(theta)|lp m>`` and ``<lp+2, m|cos^2(theta)|lp m>^2`` (exact fractions).

    From ``cos(theta) Y_{l m} = A_{l+1} Y_{l+1,m} + A_l Y_{l-1,m}`` with
    ``A_l^2 = (l^2 - m^2)/(4 l^2 - 1)``: the diagonal element is
    ``A_{l+1}^2 + A_l^2`` and the off-diagonal one ``A_{l+1} A_{l+2}``.
    Returns ``(diagonal, offdiagonal**2)`` as :class:`fractions.Fraction`
    (checked against the explicit integrals in
    ``symbolic/check_leaver_recurrence.py``).
    """
    from fractions import Fraction
    A2 = lambda ll: Fraction(ll * ll - m * m, 4 * ll * ll - 1)
    return A2(lp + 1) + A2(lp), A2(lp + 1) * A2(lp + 2)


def spheroidal_eigenvalue_spectral(c2, l, m, size=None, guess=None):
    r"""``Lambda_{lm}`` from the spherical-harmonic representation (no Leaver series).

    ``Lambda`` is the eigenvalue of ``L^2 - c^2 cos^2(theta)`` continuously
    connected to ``l(l+1)``.  In the basis ``|lp m>``, ``lp = l, l +- 2, ...``
    this operator is a symmetric tridiagonal matrix (diagonal ``d_i``,
    off-diagonal ``e_i``; :func:`spheroidal_matrix_elements`), and its
    characteristic equation is solved in continued-fraction form,
    ``d_i - Lambda - e_{i-1}^2/(d_{i-1} - Lambda - ...) - e_i^2/(d_{i+1} - Lambda - ...) = 0``,
    with ``i`` the position of ``l``.  Used by the direct solver so that it
    shares no angular code with the continued-fraction solver.
    """
    c2 = mp.mpmathify(c2)
    if c2 == 0:
        return mp.mpf(l * (l + 1))
    km = abs(m)
    i0 = (l - km) // 2
    lmin = km + (l - km) % 2
    if size is None:
        size = i0 + 8 + mp.mp.dps // 4
    d, e2 = [], []
    for i in range(size):
        lp = lmin + 2 * i
        dia, off2 = spheroidal_matrix_elements(lp, m)
        d.append(lp * (lp + 1) - c2 * dia.numerator / dia.denominator)
        e2.append(c2 * c2 * off2.numerator / off2.denominator)

    def char(L):
        f = d[size - 1] - L
        for i in range(size - 2, i0, -1):
            f = d[i] - L - e2[i] / f
        res = d[i0] - L - e2[i0] / f
        if i0 > 0:
            h = d[0] - L
            for i in range(1, i0):
                h = d[i] - L - e2[i - 1] / h
            res = res - e2[i0 - 1] / h
        return res

    x0 = _lambda_guess(c2, l, m) if guess is None else guess
    x1 = x0 + abs(c2) ** 2 / 100 + mp.mpf(10) ** (-(mp.mp.dps // 2))
    tol = mp.mpf(10) ** (-(mp.mp.dps - 3))
    return _secant_real_or_complex(char, x0, x1, tol, what="spectral angular eigenvalue")


# =============================================================================
#  Radial equation: Leaver's continued fraction
# =============================================================================
def radial_constants(omega, q, a, bh, m, Lam, I=1j):
    r"""Constants ``(c0, c1, c2, c3, c4)`` of the radial three-term recurrence.

    Units ``M = 1``.  Arguments: ``omega`` (complex frequency), ``q`` with
    ``q^2 = mu^2 - omega^2`` (the quasi-bound branch has ``Re q < 0``), spin
    ``a``, ``bh = sqrt(1 - a^2)`` (so ``r_pm = 1 pm bh``), azimuthal number
    ``m``, angular eigenvalue ``Lam``; ``I`` is the imaginary unit of the
    arithmetic in use (``1j``, ``mpmath.j`` or ``sympy.I``).

    These are the coefficients of Dolan (2007), Eqs. (39)-(43), in units
    ``M = 1``; ``symbolic/check_leaver_recurrence.py`` derives them from the
    radial equation.  Only field operations are used.
    """
    k = (omega - a * m / 2) / bh              # = sigma - omega
    wq = omega - I * q
    c0 = 1 - 2 * I * omega - 2 * I * k
    c1 = -4 + 4 * I * (omega - I * q * (1 + bh)) + 4 * I * k - 2 * (omega**2 + q**2) / q
    c2 = 3 - 2 * I * omega - 2 * (q**2 - omega**2) / q - 2 * I * k
    c3 = (2 * I * wq**3 / q + 2 * wq**2 * bh + q**2 * a**2 + 2 * I * q * a * m - Lam - 1
          - wq**2 / q + 2 * q * bh + 2 * I * (wq**2 / q + 1) * k)
    c4 = wq**4 / q**2 + 2 * I * omega * wq**2 / q - 2 * I * (wq**2 / q) * k
    return c0, c1, c2, c3, c4


def radial_recurrence(n, consts):
    r"""``(alpha_n, beta_n, gamma_n)`` of ``alpha_n a_{n+1} + beta_n a_n + gamma_n a_{n-1} = 0``.

    The ``a_n`` are the coefficients of Leaver's radial series (module
    docstring) and ``consts = (c0, ..., c4)`` comes from
    :func:`radial_constants`:

        ``alpha_n = n^2 + (c0 + 1) n + c0``,
        ``beta_n  = -2 n^2 + (c1 + 2) n + c3``,
        ``gamma_n = n^2 + (c2 - 3) n + c4``.
    """
    c0, c1, c2, c3, c4 = consts
    return (n * n + (c0 + 1) * n + c0,
            -2 * n * n + (c1 + 2) * n + c3,
            n * n + (c2 - 3) * n + c4)


def _radial_cf_mpmath(consts, depth):
    """Bottom-up evaluation ``f_n = beta_n - alpha_n gamma_{n+1}/f_{n+1}``, ``f_N = beta_N``."""
    f = radial_recurrence(depth, consts)[1]
    for n in range(depth - 1, -1, -1):
        al, be, _ = radial_recurrence(n, consts)
        ga = radial_recurrence(n + 1, consts)[2]
        f = be - al * ga / f
    return f


def _radial_cf_fixed(consts, depth, bits):
    """Same as :func:`_radial_cf_mpmath` in fixed-point integer arithmetic.

    Complex numbers are pairs of Python integers scaled by ``2**bits``.  The
    polynomial coefficients ``alpha_n, beta_n, gamma_n`` are then evaluated
    without rounding, and each step costs one rounded complex product and one
    rounded complex quotient.
    """
    def conv(z):
        z = mp.mpmathify(z)
        return (int(mp.nint(mp.ldexp(mp.re(z), bits))), int(mp.nint(mp.ldexp(mp.im(z), bits))))

    c0, c1, c2, c3, c4 = consts
    a1r, a1i = conv(c0 + 1)
    a0r, a0i = conv(c0)
    b1r, b1i = conv(c1 + 2)
    b0r, b0i = conv(c3)
    g1r, g1i = conv(c2 - 3)
    g0r, g0i = conv(c4)
    n = depth
    fr = ((-2 * n * n) << bits) + n * b1r + b0r
    fi = n * b1i + b0i
    for n in range(depth - 1, -1, -1):
        n2 = (n * n) << bits
        ar = n2 + n * a1r + a0r                    # alpha_n
        ai = n * a1i + a0i
        n1 = n + 1
        gr = ((n1 * n1) << bits) + n1 * g1r + g0r  # gamma_{n+1}
        gi = n1 * g1i + g0i
        pr = (ar * gr - ai * gi) >> bits           # alpha_n gamma_{n+1}
        pi = (ar * gi + ai * gr) >> bits
        d = fr * fr + fi * fi
        qr = ((pr * fr + pi * fi) << bits) // d    # (alpha_n gamma_{n+1}) / f_{n+1}
        qi = ((pi * fr - pr * fi) << bits) // d
        fr = (n * b1r + b0r - 2 * n2) - qr         # beta_n - ...
        fi = (n * b1i + b0i) - qi
    return mp.mpc(mp.ldexp(mp.mpf(fr), -bits), mp.ldexp(mp.mpf(fi), -bits))


def radial_cf(consts, depth, arithmetic="fixed"):
    r"""Leaver's radial continued fraction truncated at ``depth``.

    ``F = beta_0 - alpha_0 gamma_1/(beta_1 - alpha_1 gamma_2/(beta_2 - ...
    - alpha_{N-1} gamma_N/beta_N))``; quasi-bound frequencies are the roots of
    ``F`` in the limit ``N -> oo``.  ``arithmetic="fixed"`` (default) uses
    integer fixed-point arithmetic with ``mp.prec + 24`` fractional bits,
    ``"mpmath"`` the reference mpmath evaluation at the current precision.
    """
    if arithmetic == "mpmath":
        return _radial_cf_mpmath(consts, depth)
    if arithmetic == "fixed":
        return _radial_cf_fixed(consts, depth, int(mp.mp.prec) + 24)
    raise ValueError("arithmetic must be 'fixed' or 'mpmath'")


def cf_depth(q, bh, digits, safety=1.15):
    r"""Depth at which the radial continued fraction is converged to ``digits`` digits.

    The dominant and minimal solutions of the recurrence behave as
    ``exp(+- 2 s sqrt(n))`` with ``s^2 = -4 q bh = 2|q|(r_+ - r_-)``, so the
    truncation error is ``~ exp(-4 s sqrt(N))`` and
    ``N = (digits ln(10)/4)^2/s^2``.  (In practice the relative error of the
    root is some ten orders of magnitude smaller than this estimate, see
    ``validation/validate_leaver.py``; the margin is kept.)
    """
    s2 = abs(4 * q * bh)
    return int(safety * (digits * math.log(10.0) / 4.0) ** 2 / float(s2)) + 60


# =============================================================================
#  Radial equation: direct integration (no continued fraction)
# =============================================================================
def _pmul(p, q):
    r = [0] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
        for j, y in enumerate(q):
            r[i + j] += x * y
    return r


def _padd(p, q, sign=1):
    n = max(len(p), len(q))
    return [(p[i] if i < len(p) else 0) + sign * (q[i] if i < len(q) else 0) for i in range(n)]


def _pshift(p, x0):
    """Coefficients (ascending) of ``p(x0 + t)`` as a polynomial in ``t``."""
    p = list(p)
    n = len(p)
    for i in range(n - 1):
        for j in range(n - 2, i - 1, -1):
            p[j] += x0 * p[j + 1]
    return p


def radial_ode_polynomials(omega, mu, a, m, Lam, q):
    r"""Polynomials ``(P2, P1, P0)`` of the radial equation for ``y = exp(-q r) R``.

    With ``Delta = r^2 - 2 r + a^2`` and ``V = omega^2 (r^2+a^2)^2 - 4 a m omega r
    + a^2 m^2 - Delta (mu^2 r^2 + a^2 omega^2 + Lambda)`` the radial equation
    ``Delta (Delta R')' + V R = 0`` becomes ``P2 y'' + P1 y' + P0 y = 0`` with

        ``P2 = Delta^2``,  ``P1 = Delta Delta' + 2 q Delta^2``,
        ``P0 = V + q Delta Delta' + q^2 Delta^2``.

    Coefficient lists are in ascending powers of ``r`` (``M = 1``).  The
    ``r^4`` coefficient of ``P0`` is ``omega^2 - mu^2 + q^2``, which vanishes.
    """
    Delta = [a * a, -2, 1]
    dDelta = [-2, 2]
    r2a2 = [a * a, 0, 1]
    V = _padd(_padd([omega**2 * x for x in _pmul(r2a2, r2a2)], [a * a * m * m, -4 * a * m * omega]),
              _pmul(Delta, [a * a * omega**2 + Lam, 0, mu * mu]), -1)
    D2 = _pmul(Delta, Delta)
    DD = _pmul(Delta, dDelta)
    P2 = D2
    P1 = _padd(DD, [2 * q * x for x in D2])
    P0 = _padd(_padd(V, [q * x for x in DD]), [q * q * x for x in D2])
    return P2, P1, P0


def _horizon_series(P2, P1, P0, rp, rho, h, tol):
    r"""Frobenius solution ``(r-r_+)^rho sum_k h_k (r-r_+)^k`` and its derivative at ``r_+ + h``.

    ``h_0 = 1``.  Also returns the residual of the indicial equation
    ``A_2 rho (rho-1) + B_1 rho + C_0 = 0`` (``A, B, C`` = ``P2, P1, P0``
    re-expanded about ``r_+``), which must vanish for the chosen ``rho``.
    """
    A, B, C = _pshift(P2, rp), _pshift(P1, rp), _pshift(P0, rp)
    indicial = A[2] * rho * (rho - 1) + B[1] * rho + C[0]
    cs = [mp.mpc(1)]
    y, dy = mp.mpc(1), rho
    hk = mp.mpf(1)
    k, small = 1, 0
    while True:
        acc = 0
        for j in range(3, len(A)):
            i = k + 2 - j
            if i >= 0:
                acc += A[j] * ((i + rho) * (i + rho - 1)) * cs[i]
        for j in range(2, len(B)):
            i = k + 1 - j
            if i >= 0:
                acc += B[j] * (i + rho) * cs[i]
        for j in range(1, len(C)):
            i = k - j
            if i >= 0:
                acc += C[j] * cs[i]
        ck = -acc / (A[2] * ((k + rho) * (k + rho - 1)) + B[1] * (k + rho) + C[0])
        cs.append(ck)
        hk *= h
        term = ck * hk
        y += term
        dy += (k + rho) * term
        if abs(term) * (k + 1) < tol * (abs(y) + abs(dy)):
            small += 1
            if small >= 5:
                break
        else:
            small = 0
        k += 1
        if k > 20000:
            raise RuntimeError("horizon series did not converge")
    pref = mp.power(h, rho)
    return pref * y, pref * dy / h, indicial


def _infinity_series(P2, P1, P0, r, tol):
    r"""Asymptotic solution ``r^s sum_k b_k r^(-k)`` (``b_0 = 1``) and its derivative.

    The exponent ``s = -P0[3]/P1[4]`` follows from the leading balance
    (``s = chi - 1``).  The series is divergent, with smallest term at
    ``k ~ 2|q| r``; it is summed until six consecutive terms (the recurrence
    involves five) are below ``tol``.  Returns ``(None, None, s)`` if this has
    not happened by ``k = 2|q| r + 30``: ``r`` is then too small.  (Nearly
    hydrogenic states have nearly terminating series, so that the size of the
    individual terms is not monotonic and cannot be used as a criterion.)
    """
    s = -P0[3] / P1[4]
    K_max = int(abs(P1[4]) * r) + 30          # P1[4] = 2 q
    bs = [mp.mpc(1)]
    y, dy = mp.mpc(1), s
    rk = mp.mpf(1)
    small = 0
    for K in range(1, K_max + 1):
        acc = 0
        for j in range(len(P2)):
            k = K + j - 5
            if 0 <= k < K:
                acc += P2[j] * ((s - k) * (s - k - 1)) * bs[k]
        for j in range(len(P1) - 1):
            k = K + j - 4
            if 0 <= k < K:
                acc += P1[j] * (s - k) * bs[k]
        for j in range(3):
            k = K + j - 3
            if 0 <= k < K:
                acc += P0[j] * bs[k]
        bK = acc / (P1[4] * K)
        bs.append(bK)
        rk /= r
        term = bK * rk
        y += term
        dy += (s - K) * term
        if abs(term) * (1 + abs(s - K)) < tol * (abs(y) + abs(dy)):
            small += 1
            if small >= 6:
                pref = mp.power(r, s)
                return pref * y, pref * dy / r, s
        else:
            small = 0
    return None, None, s


def _taylor_step(P2, P1, P0, r0, h, y0, dy0, tol):
    """Continue ``(y, y')`` from ``r0`` to ``r0 + h`` with the Taylor series about ``r0``."""
    A, B, C = _pshift(P2, r0), _pshift(P1, r0), _pshift(P0, r0)
    hp = [h**j for j in range(len(C) + 2)]
    A = [A[j] * hp[j] for j in range(len(A))]
    B = [B[j] * hp[j + 1] for j in range(len(B))]
    C = [C[j] * hp[j + 2] for j in range(len(C))]
    nA, nB, nC = len(A), len(B), len(C)
    cs = [y0, h * dy0]                    # coefficients of (t/h)^s
    y, dy = y0 + cs[1], cs[1]
    s, small = 2, 0
    while True:
        acc = 0
        for j in range(1, min(nA, s - 1)):
            k = s - j
            acc += A[j] * (k * (k - 1)) * cs[k]
        for j in range(0, min(nB, s - 1)):
            k = s - j - 1
            acc += B[j] * k * cs[k]
        for j in range(0, min(nC, s - 1)):
            acc += C[j] * cs[s - j - 2]
        c = -acc / (A[0] * (s * (s - 1)))
        cs.append(c)
        y += c
        dy += s * c
        if abs(c) * s < tol * (abs(y) + abs(dy)):
            small += 1
            if small >= 5:
                break
        else:
            small = 0
        s += 1
        if s > 20000:
            raise RuntimeError("Taylor step did not converge")
    return y, dy / h


def direct_wronskian(omega, alpha, atilde, l, m, digits=None, full_output=False):
    r"""Wronskian of the ingoing and the decaying radial solutions (direct solver).

    ``W(omega) = y_hor y_inf' - y_hor' y_inf`` at ``r = r_+ + (r_+ - r_-)/2``,
    for ``y = exp(-q r) R`` with ``y_hor = (r-r_+)^(-i sigma)(1 + ...)`` and
    ``y_inf = r^(chi-1)(1 + ...)``.  It is analytic in ``omega`` and vanishes at
    the quasi-bound frequencies.  No continued fraction is involved (module
    docstring, "Solver 2").  ``digits`` is the accuracy of the two solutions
    (default: current precision minus the guard digits).

    With ``full_output`` also returns a dict with the natural scale of ``W``
    (``|y_hor y_inf'| + |y_hor' y_inf|``), the indicial residual at the horizon
    and the exponent at infinity.
    """
    if digits is None:
        digits = mp.mp.dps - _GUARD_DIGITS
    mu = mp.mpmathify(alpha)
    a = mp.mpmathify(atilde)
    omega = mp.mpmathify(omega)
    bh = mp.sqrt(1 - a * a)
    rp = 1 + bh
    q = -mp.sqrt(mu * mu - omega * omega)
    Lam = spheroidal_eigenvalue_spectral(a * a * (omega * omega - mu * mu), l, m)
    P2, P1, P0 = radial_ode_polynomials(omega, mu, a, m, Lam, q)
    P0[4] = mp.mpf(0)
    tol = mp.mpf(10) ** (-(digits + 5))
    # ingoing solution: indicial roots are +- i sigma, the ingoing one is -i sigma
    sigma = (2 * rp * omega - a * m) / (2 * bh)
    yh, dyh, indicial = _horizon_series(P2, P1, P0, rp, -mp.j * sigma, bh, tol)
    # decaying solution: asymptotic series, then analytic continuation inwards
    r = (digits + 8) * math.log(10.0) / (2 * abs(q)) * mp.mpf("1.15") + 20
    r_limit = 50 * r
    while True:
        yi, dyi, s = _infinity_series(P2, P1, P0, r, tol)
        if yi is not None:
            break
        r *= mp.mpf("1.3")
        if r > r_limit:
            raise RuntimeError("asymptotic series at infinity did not reach the requested accuracy")
    rmatch = rp + bh
    while r - rp > 2 * bh * (1 + mp.mpf(10) ** (-8)):
        h = -(r - rp) / 2
        yi, dyi = _taylor_step(P2, P1, P0, r, h, yi, dyi, tol)
        r = r + h
    if r != rmatch:
        yi, dyi = _taylor_step(P2, P1, P0, r, rmatch - r, yi, dyi, tol)
    W = yh * dyi - dyh * yi
    if full_output:
        return W, dict(scale=abs(yh * dyi) + abs(dyh * yi), indicial=indicial,
                       s=s, chi_minus_1=(mu * mu - 2 * omega * omega) / q - 1, Lambda=Lam)
    return W


# =============================================================================
#  Analytic small-alpha expressions (guesses and normalisations)
# =============================================================================
def hydrogenic_omega(n, l, m, alpha, atilde):
    """eqn:E_nlm (times ``M``), evaluated with mpmath: the starting guess."""
    alpha = mp.mpmathify(alpha)
    a2 = alpha * alpha
    E = alpha * (1 - a2 / (2 * n * n) - a2 * a2 / (8 * n**4)
                 - (3 * n - 2 * l - 1) * a2 * a2 / (n**4 * (l + mp.mpf(1) / 2)))
    if l > 0 and m != 0:
        E += 2 * mp.mpmathify(atilde) * m * alpha**6 / (n**3 * l * (l + mp.mpf(1) / 2) * (l + 1))
    return E


def _detweiler_prefactor(n, l):
    """Numerical prefactor of eqn:Gamma_nlm."""
    f = math.factorial
    return (2.0 ** (4 * l + 2) * f(n + l) / (n ** (2 * l + 4) * f(n - l - 1))
            * (f(l) / (f(2 * l) * f(2 * l + 1))) ** 2)


def detweiler_scale(n, l, m, alpha, atilde, E=None):
    r"""eqn:Gamma_nlm without its factor ``(m Omega_+ - E_{nlm})``.

    ``N_{nlm} = C_{nl} (1 + sqrt(1-atilde^2)) alpha^(4l+5) prod_{k=1}^{l}
    [k^2 (1-atilde^2) + (atilde m - 2 r_+ E)^2]`` (units ``M = 1``), with
    ``E = alpha`` by default.  This positive, smooth function is the
    normalisation of the tabulated widths: ``Gamma = (m Omega_+ - E) N G``
    with ``N`` evaluated at the exact energy and ``G -> 1`` for
    ``alpha -> 0``.  Works on floats and on NumPy arrays.
    """
    if E is None:
        E = alpha
    bh = np.sqrt(1.0 - atilde * atilde)
    rp = 1.0 + bh
    g = 1.0
    for k in range(1, l + 1):
        g = g * (k * k * (1.0 - atilde * atilde) + (atilde * m - 2.0 * rp * E) ** 2)
    return _detweiler_prefactor(n, l) * rp * alpha ** (4 * l + 5) * g


def _hyperfine_coefficient(n, l):
    """``2/(n^3 l (l+1/2)(l+1))``: eqn:E_nlm hyperfine term is ``coefficient * atilde m alpha^6``."""
    return 2.0 / (n**3 * l * (l + 0.5) * (l + 1.0))


def required_digits(n, l, alpha, digits=10, atilde_min=None):
    r"""Significant digits of ``omega`` needed for ``digits`` digits of ``Gamma``.

    ``|Gamma|/E ~ C_{nl} (l!)^2 alpha^(4l+4)`` (eqn:Gamma_nlm), so
    ``-log10`` of that is added to ``digits``; if ``atilde_min`` is given the
    hyperfine splitting ``~ atilde alpha^5`` (eqn:E_nlm) is resolved as well.
    """
    alpha = float(alpha)
    ratio = _detweiler_prefactor(n, l) * math.factorial(l) ** 2 * alpha ** (4 * l + 4)
    need = -math.log10(min(ratio, 1.0))
    if atilde_min is not None and l > 0:
        split = _hyperfine_coefficient(n, l) * max(float(atilde_min), 1e-30) * alpha**5
        need = max(need, -math.log10(min(split, 1.0)))
    return int(math.ceil(digits + need + 2))


def _level_spacing(n, alpha):
    """Hydrogenic distance of level ``n`` from ``n + 1`` (times ``M``)."""
    return float(alpha) ** 3 * (0.5 / n**2 - 0.5 / (n + 1) ** 2)


# =============================================================================
#  Root finding
# =============================================================================
class _Problem:
    """Characteristic function ``F(omega)`` of one ``(alpha, atilde, l, m)``."""

    def __init__(self, alpha, atilde, l, m, digits, method, arithmetic="fixed", depth=None):
        self.mu = mp.mpmathify(alpha)
        self.a = mp.mpmathify(atilde)
        if not (0 <= self.a < 1):
            raise ValueError("need 0 <= atilde < 1 (use the symmetry m -> -m for atilde < 0)")
        self.bh = mp.sqrt(1 - self.a * self.a)
        self.l, self.m = l, m
        self.digits = digits
        self.arithmetic = arithmetic
        self.depth = depth
        self.nev = 0
        self._lam = None
        if method not in ("cf", "direct"):
            raise ValueError("method must be 'cf', 'direct' or 'auto'")
        self.method = method

    def q(self, omega):
        return -mp.sqrt(self.mu * self.mu - omega * omega)

    def cf(self, omega, depth=None):
        q = self.q(omega)
        if self.a == 0:
            Lam = mp.mpf(self.l * (self.l + 1))
        else:
            Lam = spheroidal_eigenvalue(mp.j * self.a * q, self.l, self.m, guess=self._lam)
            self._lam = Lam
        consts = radial_constants(omega, q, self.a, self.bh, self.m, Lam, I=mp.j)
        if depth is None:
            depth = self.depth or cf_depth(q, self.bh, self.digits)
        self.last_depth = depth
        return radial_cf(consts, depth, self.arithmetic)

    def __call__(self, omega):
        self.nev += 1
        if self.method == "cf":
            return self.cf(omega)
        return direct_wronskian(omega, self.mu, self.a, self.l, self.m, self.digits)


def _auto_method(alpha, atilde, omega, digits):
    """``"cf"`` if the continued fraction needs at most ``CF_AUTO_DEPTH`` terms, else ``"direct"``."""
    mu, a = mp.mpmathify(alpha), mp.mpmathify(atilde)
    q = mp.sqrt(mu * mu - mp.re(omega) ** 2)
    return "cf" if cf_depth(q, mp.sqrt(1 - a * a), digits) <= CF_AUTO_DEPTH else "direct"


def cf_newton_shift(omega, n, l, m, alpha, atilde, digits=None, depth=None, arithmetic="fixed"):
    r"""Distance from ``omega`` to the nearby root of Leaver's continued fraction.

    One Newton step ``-F/F'`` (``F'`` by finite difference) of the continued
    fraction :func:`radial_cf` with the angular eigenvalue from
    :func:`spheroidal_eigenvalue`.  Used to cross-check frequencies obtained
    with the direct solver, and to test the convergence in ``depth``.
    ``digits`` (default: :func:`required_digits` with 12 digits for
    ``Gamma``) sets the depth and the working precision.
    """
    if digits is None:
        digits = required_digits(n, l, alpha, 12)
    with mp.workdps(digits + _GUARD_DIGITS):
        prob = _Problem(alpha, atilde, l, m, digits, "cf", arithmetic, depth)
        w = mp.mpmathify(omega)
        dw = abs(w) * mp.mpf(10) ** (-(digits // 2))
        f0, f1 = prob.cf(w), prob.cf(w + dw)
        return -f0 * dw / (f1 - f0)


def direct_newton_shift(omega, n, l, m, alpha, atilde, digits=None):
    r"""Distance from ``omega`` to the nearby root of the direct-integration Wronskian.

    One Newton step of :func:`direct_wronskian`: the independent residual
    test of a frequency (no continued fraction, no Leaver angular series).
    """
    if digits is None:
        digits = required_digits(n, l, alpha, 12)
    with mp.workdps(digits + _GUARD_DIGITS):
        w = mp.mpmathify(omega)
        dw = abs(w) * mp.mpf(10) ** (-(digits // 2))
        f0 = direct_wronskian(w, alpha, atilde, l, m, digits)
        f1 = direct_wronskian(w + dw, alpha, atilde, l, m, digits)
        return -f0 * dw / (f1 - f0)


def _secant_complex(F, w0, w1, tol, maxit=80):
    f0, f1 = F(w0), F(w1)
    for _ in range(maxit):
        if f1 == f0:
            raise RuntimeError("secant iteration stalled")
        dw = -f1 * (w1 - w0) / (f1 - f0)
        w0, f0 = w1, f1
        w1 = w1 + dw
        if abs(dw) <= tol * abs(w1):
            return w1, (w0, f0)
        f1 = F(w1)
    raise RuntimeError("secant iteration did not converge")


def _normalised(n, omega, alpha):
    """Complex ``(omega/alpha - 1 + alpha^2/(2 n^2))/alpha^4``: smooth and O(1) in alpha."""
    return (omega / alpha - 1 + alpha * alpha / (2 * n * n)) / alpha**4


def _denormalised(n, eps, alpha):
    return alpha * (1 - alpha * alpha / (2 * n * n) + alpha**4 * eps)


def track_omega(n, l, m, alpha, atilde, digits=14, step=0.12, method="auto"):
    r"""Follow the state ``(n, l, m)`` in ``alpha`` from the hydrogenic regime.

    Starting from eqn:E_nlm at ``alpha_s = min(alpha, ALPHA_HYDROGENIC)``, the
    root is continued to ``alpha`` at fixed ``atilde`` in steps of
    ``d ln(alpha) <= step``.  The predictor extrapolates the normalised
    frequency ``(omega/alpha - 1 + alpha^2/2n^2)/alpha^4`` (linearly, then
    quadratically, in ``ln alpha``); a corrector step that moves the root by
    more than a quarter of the hydrogenic level spacing is rejected and the
    step halved.  Returns ``omega`` with ``digits`` significant digits: a
    reliable starting guess for :func:`solve_omega`.
    """
    alpha = mp.mpmathify(alpha)
    with mp.workdps(digits + _GUARD_DIGITS):
        a_s = min(alpha, mp.mpf(ALPHA_HYDROGENIC))
        w = _solve_from_guess(n, l, m, a_s, atilde, digits, method,
                              hydrogenic_omega(n, l, m, a_s, atilde), a_s**6)
        hist = [(mp.log(a_s), _normalised(n, w, a_s))]
        x_end = mp.log(alpha)
        dx = mp.mpf(step)
        while hist[-1][0] < x_end:
            x_new = min(hist[-1][0] + dx, x_end)
            al = mp.exp(x_new) if x_new != x_end else alpha
            eps = _extrapolate(hist, x_new)
            guess = _denormalised(n, eps, al)
            err = al**5 * max(abs(eps - hist[-1][1]), mp.mpf("1e-6")) * mp.mpf("0.1")
            try:
                w = _solve_from_guess(n, l, m, al, atilde, digits, method, guess, err)
            except (BranchError, RuntimeError, ZeroDivisionError):
                dx = dx / 2
                if dx < mp.mpf(step) / 64:
                    raise BranchError(f"could not track state ({n},{l},{m}) at alpha={al}, atilde={atilde}")
                continue
            hist.append((x_new, _normalised(n, w, al)))
        return _denormalised(n, hist[-1][1], alpha)


def _extrapolate(hist, x):
    """Lagrange extrapolation through the last (up to three) points of ``hist``."""
    pts = hist[-3:]
    tot = 0
    for i, (xi, yi) in enumerate(pts):
        wgt = 1
        for j, (xj, _) in enumerate(pts):
            if j != i:
                wgt *= (x - xj) / (xi - xj)
        tot += wgt * yi
    return tot


def _solve_from_guess(n, l, m, alpha, atilde, digits, method, guess, guess_error, arithmetic="fixed",
                      info=None):
    """Secant iteration from ``guess`` at the current precision, with the branch guard."""
    w0 = mp.mpmathify(guess)
    w1 = w0 + mp.mpmathify(guess_error)
    if method == "auto":
        method = _auto_method(alpha, atilde, w0, digits)
    prob = _Problem(alpha, atilde, l, m, digits, method, arithmetic)
    tol = mp.mpf(10) ** (-digits)
    w, last = _secant_complex(prob, w0, w1, tol)
    spacing = _level_spacing(n, alpha)
    if abs(mp.re(w - w0)) > 0.25 * spacing or mp.re(w) <= 0 or mp.re(w) >= prob.mu:
        raise BranchError(
            f"state ({n},{l},{m}), alpha={mp.nstr(prob.mu, 6)}, atilde={mp.nstr(prob.a, 6)}: root "
            f"{mp.nstr(w, 12)} is {mp.nstr(abs(w - w0) / spacing, 3)} level spacings from the guess")
    if info is not None:
        info.update(method=prob.method, nev=prob.nev, last=last, problem=prob)
    return w


def solve_omega(n, l, m, alpha, atilde, digits=10, method="auto", guess=None, guess_error=None,
                arithmetic="fixed", verify=False, full_output=False):
    r"""Complex frequency ``M*omega_{nlm}`` of a quasi-bound state (mpmath ``mpc``).

    Parameters
    ----------
    n, l, m : int
        Hydrogenic labels, ``n > l >= |m|``.
    alpha, atilde : float, str or mpmath number
        ``mu*M`` and ``a/M`` (``-1 < atilde < 1``; negative spins are mapped to
        ``m -> -m``).  Pass strings or mpmath numbers for exact decimal input.
    digits : int
        Requested number of significant digits of ``Gamma`` and of the
        hyperfine splittings.  ``omega`` is solved to
        ``required_digits(n, l, alpha, digits)`` significant digits, with
        ``10`` further guard digits of working precision.
    method : {"auto", "cf", "direct"}
        Leaver's continued fraction, the direct-integration solver, or
        (default) the continued fraction when its depth is below
        ``CF_AUTO_DEPTH`` and the direct solver otherwise.
    guess, guess_error :
        Starting point and its estimated error.  By default eqn:E_nlm is used
        for ``alpha <= ALPHA_HYDROGENIC`` and :func:`track_omega` above.
    arithmetic : {"fixed", "mpmath"}
        Arithmetic of the continued fraction (:func:`radial_cf`).
    verify : bool
        (``method="cf"``) re-evaluate the continued fraction at the root with
        a 50% larger depth and require that the implied shift of the root is
        below the tolerance.
    full_output : bool
        Also return a dict with ``method``, ``digits`` (of ``omega``), ``nev``
        (function evaluations), ``depth`` and, with ``verify``,
        ``depth_shift`` (relative shift of the root).

    Raises
    ------
    BranchError
        if the iteration leaves the basin of the requested state (the real
        part of the root moves by more than a quarter of the hydrogenic
        spacing between ``n`` and ``n + 1`` from the guess).
    RuntimeError
        if the iteration fails, or if the result violates the exact relation
        ``sign(Gamma) = sign(m Omega_+ - E)``.
    """
    if not (n > l >= abs(m)):
        raise ValueError("need n > l >= |m|")
    atilde = mp.mpmathify(atilde)
    if atilde < 0:
        atilde, m = -atilde, -m
    alpha = mp.mpmathify(alpha)
    D = required_digits(n, l, alpha, digits, atilde_min=max(float(atilde), 1e-3))
    info = {}
    with mp.workdps(D + _GUARD_DIGITS):
        if guess is None:
            if alpha <= ALPHA_HYDROGENIC:
                guess, guess_error = hydrogenic_omega(n, l, m, alpha, atilde), alpha**6
            else:
                guess = track_omega(n, l, m, alpha, atilde)
                guess_error = abs(guess) * mp.mpf(10) ** (-12)
        elif guess_error is None:
            guess_error = abs(mp.mpmathify(guess)) * mp.mpf(10) ** (-8)
        w = _solve_from_guess(n, l, m, alpha, atilde, D, method, guess, guess_error, arithmetic, info)
        prob = info.pop("problem")
        w_prev, f_prev = info.pop("last")
        info.update(digits=D, depth=getattr(prob, "last_depth", None))
        if verify and prob.method == "cf":
            f_deep = prob.cf(w_prev, depth=int(1.5 * prob.last_depth))
            # secant slope from the last two iterates -> shift of the root
            slope = f_prev / (w_prev - w) if w_prev != w else mp.inf
            shift = abs((f_deep - f_prev) / slope) / abs(w)
            info["depth_shift"] = shift
            if shift > mp.mpf(10) ** (-D):
                raise RuntimeError(f"continued fraction not converged in depth (shift {mp.nstr(shift, 3)})")
        # sanity check on the result: the exact superradiance condition sign(Gamma) = sign(m Omega_+ - E)
        Omega = atilde / (2 * (1 + mp.sqrt(1 - atilde * atilde)))
        resolved = abs(mp.im(w)) > mp.mpf(10) ** (3 - D) * abs(w)
        if mp.im(w) == 0 or (resolved and (mp.im(w) > 0) != (m * Omega - mp.re(w) > 0)):
            raise RuntimeError(f"state ({n},{l},{m}) at alpha={mp.nstr(alpha, 8)}, atilde={mp.nstr(atilde, 8)}: "
                               f"the root {mp.nstr(w, 15)} violates sign(Gamma) = sign(m Omega_+ - E)")
        w = +w
    return (w, info) if full_output else w


# =============================================================================
#  On-demand spectrum
# =============================================================================
class Leaver(Spectrum):
    r"""Numerically exact spectrum, solved on demand for any ``(n, l, m)``.

    Same interface as :class:`gravatom.spectrum.Spectrum` (dimensionless
    ``M*E``, ``M*Gamma`` as functions of ``alpha``, ``atilde``).  Each new
    ``(n, l, m, alpha, atilde)`` costs between a fraction of a second and a few
    seconds and is cached; use :class:`LeaverTable` inside ODE right-hand sides.

    Parameters
    ----------
    digits : int
        Significant digits requested for ``Gamma`` and for the hyperfine
        splittings (default 10; the frequency itself is then known to
        ``required_digits(n, l, alpha, digits)`` digits).
    method : {"auto", "cf", "direct"}
        See :func:`solve_omega`.  ``"cf"`` is Leaver's continued fraction at
        any cost; ``"auto"`` switches to direct integration when the continued
        fraction would need more than ``CF_AUTO_DEPTH`` terms (small alpha).
    verify : bool
        Check the convergence in depth of every continued-fraction solution.

    Notes
    -----
    ``E``, ``Gamma`` and ``dE`` return floats; the difference in ``dE`` is
    taken in multiprecision arithmetic and is free of cancellation errors.
    :meth:`omega_mp` returns the full-precision ``mpmath.mpc``.
    """

    def __init__(self, digits=10, method="auto", verify=False):
        self.digits = int(digits)
        self.method = method
        self.verify = verify
        self.name = f"Leaver(digits={digits}, method={method!r})"
        self._cache = {}

    def omega_mp(self, n, l, m, alpha, atilde):
        """Full-precision ``M*omega_{nlm}`` (``mpmath.mpc``)."""
        key = (n, l, m, mp.mpmathify(alpha), mp.mpmathify(atilde))
        if key not in self._cache:
            self._cache[key] = solve_omega(n, l, m, alpha, atilde, digits=self.digits,
                                           method=self.method, verify=self.verify)
        return self._cache[key]

    def E(self, n, l, m, alpha, atilde):
        return float(mp.re(self.omega_mp(n, l, m, alpha, atilde)))

    def Gamma(self, n, l, m, alpha, atilde):
        return float(mp.im(self.omega_mp(n, l, m, alpha, atilde)))

    def omega(self, n, l, m, alpha, atilde):
        return complex(self.omega_mp(n, l, m, alpha, atilde))

    def dE(self, n, l, m1, m2, alpha, atilde):
        w1 = self.omega_mp(n, l, m1, alpha, atilde)
        w2 = self.omega_mp(n, l, m2, alpha, atilde)
        with mp.workdps(max(mp.mp.dps, required_digits(n, l, alpha, self.digits) + _GUARD_DIGITS)):
            return float(mp.re(w1) - mp.re(w2))

    def threshold(self, n, l, m, alpha, bracket=None, xtol=1e-13):
        r"""Spin at which ``Gamma_{nlm}(alpha, atilde) = 0`` (root of the computed width).

        Found by a secant iteration on ``atilde`` applied to the imaginary part
        of the frequency itself; that ``E = m Omega_+`` there is *not* assumed
        (it is verified in ``validation/validate_leaver.py``).
        """
        if m <= 0:
            raise ValueError("states with m <= 0 have no superradiant threshold")
        a0 = min(threshold_analytic(m, float(alpha)), 0.99)
        a1 = a0 * (1 - 1e-3)
        g = lambda at: mp.im(self.omega_mp(n, l, m, alpha, mp.mpf(at)))
        g0, g1 = g(a0), g(a1)
        for _ in range(40):
            a2 = float(a1 - g1 * (a1 - a0) / (g1 - g0))
            if not (0 < a2 < 1):
                raise RuntimeError("threshold search left 0 < atilde < 1")
            a0, g0 = a1, g1
            a1 = a2
            if abs(a1 - a0) < xtol:
                return a1
            g1 = g(a1)
        raise RuntimeError("threshold search did not converge")


# =============================================================================
#  Interpolation table
# =============================================================================
def chebyshev_nodes(lo, hi, N):
    """``N`` Chebyshev--Gauss nodes on ``[lo, hi]`` (ascending; end points excluded)."""
    z = -np.cos(np.pi * (np.arange(N) + 0.5) / N)
    return 0.5 * (lo + hi) + 0.5 * (hi - lo) * z


def _cheb_coefficients(F):
    """2D Chebyshev coefficients of values ``F[i, j]`` on a tensor grid of Gauss nodes."""
    from numpy.polynomial import chebyshev as C
    Nx, Ny = F.shape
    zx = -np.cos(np.pi * (np.arange(Nx) + 0.5) / Nx)
    zy = -np.cos(np.pi * (np.arange(Ny) + 0.5) / Ny)
    Tx = C.chebvander(zx, Nx - 1)            # [node, degree]
    Ty = C.chebvander(zy, Ny - 1)
    coef = (2.0 / Nx) * (2.0 / Ny) * Tx.T @ F @ Ty
    coef[0, :] *= 0.5
    coef[:, 0] *= 0.5
    return coef


class _Multiplet:
    """Chebyshev interpolant of one ``(n, l)`` multiplet (all ``m``); see :class:`LeaverTable`."""

    def __init__(self, n, l, alpha_range, atilde_max, fields, names, meta=None):
        from numpy.polynomial import chebyshev as C
        self.n, self.l = int(n), int(l)
        self.ms = list(range(self.l, -self.l - 1, -1))
        self.alpha_min, self.alpha_max = float(alpha_range[0]), float(alpha_range[1])
        self.atilde_max = float(atilde_max)
        self.theta_max = math.asin(self.atilde_max)
        self.names = [str(s) for s in names]
        self.meta = meta or {}
        self.node_fields = np.asarray(fields, float)             # [field, i_alpha, i_theta]
        nf, nx, ny = self.node_fields.shape
        self.alpha_nodes = chebyshev_nodes(self.alpha_min, self.alpha_max, nx)
        self.theta_nodes = chebyshev_nodes(0.0, self.theta_max, ny)
        self.cheb = np.array([_cheb_coefficients(F) for F in self.node_fields])
        # derivative series (padded to the same shape) w.r.t. the Chebyshev variables
        self._dx = np.zeros_like(self.cheb)
        self._dy = np.zeros_like(self.cheb)
        self._dx[:, :-1, :] = C.chebder(self.cheb, axis=1)
        self._dy[:, :, :-1] = C.chebder(self.cheb, axis=2)
        self._jx, self._jy = np.arange(nx, dtype=float), np.arange(ny, dtype=float)
        self._sx = 2.0 / (self.alpha_max - self.alpha_min)       # dz_x/d alpha
        self._sy = 2.0 / self.theta_max                          # dz_y/d theta
        self._kappa = _hyperfine_coefficient(self.n, self.l)
        self._pref = _detweiler_prefactor(self.n, self.l)
        self._ih = {m: self.names.index(f"h{m:+d}") for m in self.ms if m != 0}
        self._ig = {m: self.names.index(f"lnG{m:+d}") for m in self.ms}
        self._last = None

    # ------------------------------------------------------------- low level
    #: points per block of the vectorised evaluation (bounds the work arrays to a few MB)
    CHUNK = 8192
    #: smallest block contracted with BLAS (smaller ones use a plain loop, see _contract_alpha)
    BLAS_ROWS = 32768
    #: largest number of distinct alpha contracted once and reused (bounds that array to ~60 MB)
    GROUP_MAX = 32768

    def _zy(self, atilde):
        """Chebyshev variable of ``theta = arcsin(atilde)``; ``> 1`` beyond the table edge."""
        return math.asin(atilde) * self._sy - 1.0

    def _check(self, alpha, atilde):
        if not (self.alpha_min <= alpha <= self.alpha_max and 0.0 <= atilde <= 1.0):
            raise ValueError(
                f"(alpha, atilde) = ({alpha}, {atilde}) outside the table domain "
                f"[{self.alpha_min}, {self.alpha_max}] x [0, 1] (tabulated up to atilde = {self.atilde_max})")

    def _basis(self, alpha, atilde):
        self._check(alpha, atilde)
        zx = (alpha - self.alpha_min) * self._sx - 1.0
        zy = self._zy(atilde)
        Tx = np.cos(self._jx * math.acos(min(1.0, max(-1.0, zx))))    # T_j(z) = cos(j arccos z)
        # beyond the table edge (atilde > atilde_max, zy > 1) the same polynomial: T_j(z) = cosh(j arccosh z)
        Ty = np.cos(self._jy * math.acos(max(-1.0, zy))) if zy <= 1.0 else np.cosh(self._jy * math.acosh(zy))
        return Tx, Ty

    def fields(self, alpha, atilde):
        """All tabulated (normalised) fields at a scalar point: array ``[field]``."""
        Tx, Ty = self._basis(alpha, atilde)
        return self.cheb @ Ty @ Tx

    def fields_grad(self, alpha, atilde):
        """Fields and their partial derivatives w.r.t. ``alpha`` and ``atilde`` (``atilde < 1``)."""
        Tx, Ty = self._basis(alpha, atilde)
        return (self.cheb @ Ty @ Tx, (self._dx @ Ty @ Tx) * self._sx,
                (self._dy @ Ty @ Tx) * self._sy / math.sqrt(1.0 - atilde * atilde))

    def _contract_alpha(self, zx):
        """``sum_i c[f, i, j] T_i(zx_k)`` for an array ``zx``: shape ``[k, f * j]``."""
        if not hasattr(self, "_cheb_x"):
            nf, nx, ny = self.cheb.shape
            self._cheb_x = np.ascontiguousarray(self.cheb.transpose(1, 0, 2).reshape(nx, nf * ny))
        Tx = np.cos(np.arccos(np.clip(zx, -1.0, 1.0))[:, None] * self._jx)
        # BLAS pays off only for large blocks (a multithreaded BLAS has a fixed cost per call)
        return Tx @ self._cheb_x if zx.size >= self.BLAS_ROWS else np.einsum("ki,ij->kj", Tx, self._cheb_x)

    def fields_array(self, alpha, atilde):
        """Vectorised :meth:`fields`: returns ``[field, ...]`` for array arguments.

        The same tensor-product sum as the scalar path,
        ``F[f, k] = sum_ij c[f, i, j] T_i(zx_k) T_j(zy_k)``, evaluated block-wise:
        first the contraction over ``i`` (once per distinct ``alpha`` when
        ``alpha`` takes few distinct values, as on the grids of the final-state
        maps and along threshold curves), then over ``j``.  Agrees with
        :meth:`fields` to rounding (about 1e-15 of the field scale).
        """
        alpha, atilde = np.broadcast_arrays(np.asarray(alpha, float), np.asarray(atilde, float))
        shape = alpha.shape
        a, t = alpha.ravel(), atilde.ravel()
        nf, nx, ny = self.cheb.shape
        out = np.empty((nf, a.size))
        if a.size == 0:
            return out.reshape((nf,) + shape)
        if not (np.all((a >= self.alpha_min) & (a <= self.alpha_max)) and np.all((t >= 0.0) & (t <= 1.0))):
            raise ValueError(f"points outside the table domain [{self.alpha_min}, {self.alpha_max}] x [0, 1]")
        zx = (a - self.alpha_min) * self._sx - 1.0
        zy = np.arcsin(t) * self._sy - 1.0
        ux, inv = np.unique(zx, return_inverse=True)
        grouped = 4 * ux.size <= a.size and ux.size <= self.GROUP_MAX
        if grouped:
            Bu = self._contract_alpha(ux)                                # [distinct alpha, field * j]
        chunk = self.CHUNK if grouped else max(self.CHUNK, self.BLAS_ROWS)
        for s0 in range(0, a.size, chunk):
            sl = slice(s0, s0 + chunk)
            B = Bu[inv[sl]] if grouped else self._contract_alpha(zx[sl])
            z = zy[sl]
            Ty = np.cos(np.arccos(np.clip(z, -1.0, 1.0))[:, None] * self._jy)
            edge = z > 1.0                                               # beyond the table edge
            if np.any(edge):
                Ty[edge] = np.cosh(np.arccosh(z[edge])[:, None] * self._jy)
            out[:, sl] = np.matmul(B.reshape(-1, nf, ny), Ty[:, :, None])[:, :, 0].T
        return out.reshape((nf,) + shape)

    # -------------------------------------------------------------- physics
    def multiplet(self, alpha, atilde):
        """``(E, Gamma)``: two lists over ``m = l, ..., -l`` at a scalar point."""
        key = (alpha, atilde)
        if self._last is not None and self._last[0] == key:
            return self._last[1]
        f = self.fields(alpha, atilde).tolist()
        a2 = alpha * alpha
        bh2 = 1.0 - atilde * atilde
        rp = 1.0 + math.sqrt(bh2)
        Omega = atilde / (2.0 * rp)
        E0 = alpha * (1.0 - a2 / (2.0 * self.n**2) + a2 * a2 * f[0])
        hyp = self._kappa * atilde * a2**3
        c = self._pref * rp * alpha ** (4 * self.l + 5)
        Es, Gs = [], []
        for m in self.ms:
            E = E0 + hyp * m * f[self._ih[m]] if m else E0
            g = 1.0
            for k in range(1, self.l + 1):
                g *= k * k * bh2 + (atilde * m - 2.0 * rp * E) ** 2
            Es.append(E)
            Gs.append((m * Omega - E) * c * g * math.exp(f[self._ig[m]]))
        self._last = (key, (Es, Gs))
        return Es, Gs

    def splitting(self, m1, m2, alpha, atilde):
        f = self.fields(alpha, atilde)
        t1 = m1 * f[self._ih[m1]] if m1 else 0.0
        t2 = m2 * f[self._ih[m2]] if m2 else 0.0
        return self._kappa * atilde * alpha**6 * (t1 - t2)

    def E_partials(self, m, alpha, atilde):
        """``(E_m, dE_m/dalpha, dE_m/datilde)`` at a scalar point."""
        f, fx, fy = self.fields_grad(alpha, atilde)
        a2 = alpha * alpha
        n2 = self.n**2
        E = alpha * (1.0 - a2 / (2.0 * n2) + a2 * a2 * f[0])
        Ea = 1.0 - 3.0 * a2 / (2.0 * n2) + 5.0 * a2 * a2 * f[0] + alpha**5 * fx[0]
        Et = alpha**5 * fy[0]
        if m:
            k = self._kappa * m
            ih = self._ih[m]
            E += k * atilde * alpha**6 * f[ih]
            Ea += k * atilde * (6.0 * alpha**5 * f[ih] + alpha**6 * fx[ih])
            Et += k * alpha**6 * (f[ih] + atilde * fy[ih])
        return E, Ea, Et

    def arrays(self, alpha, atilde):
        """Vectorised ``(E, Gamma)`` with shape ``[2l+1, ...]`` for array arguments."""
        alpha, atilde = np.broadcast_arrays(np.asarray(alpha, float), np.asarray(atilde, float))
        f = self.fields_array(alpha, atilde)
        rp = 1.0 + np.sqrt(1.0 - atilde**2)
        Omega = atilde / (2.0 * rp)
        E0 = alpha * (1.0 - alpha**2 / (2.0 * self.n**2) + alpha**4 * f[0])
        Es, Gs = [], []
        for m in self.ms:
            E = E0 + (self._kappa * atilde * alpha**6 * m * f[self._ih[m]] if m else 0.0)
            Es.append(E)
            Gs.append((m * Omega - E) * detweiler_scale(self.n, self.l, m, alpha, atilde, E)
                      * np.exp(f[self._ig[m]]))
        return np.array(Es), np.array(Gs)


class LeaverTable(Spectrum):
    r"""Fast, smooth interpolant of the Leaver spectrum for ODE right-hand sides.

    ``LeaverTable.load()`` returns the shipped table of the ``(n, l) = (2, 1)``
    triplet on ``alpha in [0.01, 0.45]``, ``atilde in [0, 0.998]`` (continued
    to ``atilde = 1``: see "Near-extremal spins").  It has the
    interface of :class:`gravatom.spectrum.Spectrum` (scalar or array
    ``alpha``, ``atilde``) plus :meth:`multiplet` (all ``m`` in one look-up,
    about 10 microseconds), :meth:`threshold`, :meth:`dthreshold_dalpha`,
    :meth:`dS_dM_threshold` and :meth:`kappa_threshold`.

    What is tabulated
    -----------------
    For each multiplet the solutions ``omega_{nlm}`` are stored on a tensor
    grid of Chebyshev--Gauss nodes in ``(alpha, arcsin atilde)`` in terms of
    O(1), smooth, well-conditioned functions:

    * ``eps0 = (E_{nl0}/alpha - 1 + alpha^2/2n^2)/alpha^4``  (fine structure);
    * ``h_m = (E_{nlm} - E_{nl0}) / (kappa m atilde alpha^6)``,
      ``kappa = 2/(n^3 l (l+1/2)(l+1))``  (hyperfine splitting over its
      eqn:E_nlm value: ``h_m -> 1`` for ``alpha -> 0``);
    * ``lnG_m = ln{Gamma_{nlm} / [(m Omega_+ - E_{nlm}) N_{nlm}]}`` with ``N``
      given by :func:`detweiler_scale` at the exact energy (the width over
      eqn:Gamma_nlm: ``G_m -> 1`` for ``alpha -> 0``).  The factor
      ``m Omega_+ - E`` carries the exact zero of ``Gamma`` at the superradiant
      threshold, so ``G_m`` is positive and smooth across it.

    Each function is represented by its tensor-product Chebyshev interpolant,
    which is evaluated directly (it is a polynomial in ``alpha`` and
    ``arcsin atilde``: smooth to all orders, with exact derivatives).  ``E``,
    ``dE`` and ``Gamma`` are assembled as

        ``E_m = alpha (1 - alpha^2/2n^2 + alpha^4 eps0) + kappa m atilde alpha^6 h_m``,
        ``Gamma_m = (m Omega_+ - E_m) N_m exp(lnG_m)``,

    so that ``dE`` involves no cancellation, ``Gamma`` keeps its relative
    accuracy over all its decades and vanishes exactly at ``E_m = m Omega_+``.
    Accuracy (tested at random points against fresh solutions by
    ``validation/build_leaver_tables.py --check`` and
    ``validation/validate_leaver.py``): see ``self.info()``.

    Arrays
    ------
    Array arguments are evaluated block-wise with matrix products (the
    polynomial is first contracted over its ``alpha`` index, once per distinct
    value of ``alpha``), at one to a few microseconds per point for a whole
    multiplet (well below one microsecond when ``alpha`` takes few distinct
    values, as on the grids of the final-state maps); the result equals the
    scalar evaluation to rounding.  :meth:`threshold` also accepts arrays.

    Near-extremal spins
    -------------------
    The tables are built up to ``atilde_max = 0.998``.  For ``atilde_max <
    atilde <= 1`` the same polynomials are evaluated beyond the last node, at
    ``arcsin(atilde)`` up to ``pi/2`` (polynomial extrapolation of the smooth
    normalised fields; the exact factors ``m Omega_+ - E``, ``N_nlm`` and the
    hyperfine scaling are evaluated at the true spin).  Against fresh solutions
    of the (2,1) triplet (``validation/validate_leaver.py``, section F) the
    relative error of the widths is below 5e-6 at ``atilde = 0.999`` and below
    2e-3 at ``atilde = 0.9999`` for ``alpha <= 0.3`` (3e-4 and 7e-2 at
    ``alpha = 0.44``), that of the hyperfine splittings below 1e-6 (1e-5 at
    ``alpha = 0.44``); the (3,2) quintuplet behaves similarly.  Values at
    ``atilde > atilde_max`` are therefore approximate: they are meant for scans
    that reach extremal spins, not for precision work.

    States outside the tabulated multiplets
    ---------------------------------------
    ``l = 0`` states (``|100>``, ``|200>``: carried by the paper's
    integrations but never populated) fall back to the analytic
    :class:`gravatom.spectrum.Detweiler` (``E_in_Gamma="mu"``) spectrum.  Any
    other state raises ``KeyError``.

    Negative spins are mapped with ``omega_{nlm}(-atilde) = omega_{nl,-m}(atilde)``.
    """

    def __init__(self, multiplets, fallback=None):
        self._mult = {(t.n, t.l): t for t in multiplets}
        self._fallback = fallback if fallback is not None else Detweiler(E_in_Gamma="mu")
        self.name = "LeaverTable(" + ", ".join(f"n={n},l={l}" for n, l in sorted(self._mult)) + ")"

    # ---------------------------------------------------------------- I/O
    @staticmethod
    def path(n=2, l=1):
        """File of the shipped table of the ``(n, l)`` multiplet."""
        return os.path.join(DATA_DIR, f"leaver_n{n}l{l}.npz")

    @classmethod
    def load(cls, *multiplets):
        """Load shipped tables: ``load()`` is the (2,1) triplet, ``load((2, 1), (3, 2))``
        both multiplets; the path of an ``.npz`` file written by
        ``validation/build_leaver_tables.py`` is accepted in place of ``(n, l)``."""
        if not multiplets:
            multiplets = ((2, 1),)
        return cls([cls._read(item if isinstance(item, str) else cls.path(*item)) for item in multiplets])

    @staticmethod
    def _read(path):
        import json
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            return _Multiplet(meta["n"], meta["l"], meta["alpha_range"], meta["atilde_max"],
                              z["fields"], list(z["field_names"]), meta=meta)

    def multiplets(self):
        """Tabulated ``(n, l)`` pairs."""
        return sorted(self._mult)

    def info(self, n=2, l=1):
        """Metadata of a tabulated multiplet (grid, build time, tested accuracy)."""
        return dict(self._mult[(n, l)].meta)

    def domain(self, n=2, l=1):
        """``(alpha_min, alpha_max, atilde_max)`` of a tabulated multiplet."""
        t = self._table(n, l)
        return t.alpha_min, t.alpha_max, t.atilde_max

    # ----------------------------------------------------------- interface
    def _table(self, n, l):
        try:
            return self._mult[(n, l)]
        except KeyError:
            raise KeyError(f"multiplet (n, l) = ({n}, {l}) is not tabulated "
                           f"(available: {sorted(self._mult)})") from None

    @staticmethod
    def _is_scalar(alpha, atilde):
        return np.ndim(alpha) == 0 and np.ndim(atilde) == 0

    def multiplet(self, n, l, alpha, atilde):
        r"""``(E, Gamma)`` for ``m = l, l-1, ..., -l`` (the basis ordering of the paper).

        Scalars give two lists of floats (one table look-up for the whole
        multiplet); arrays give two arrays of shape ``[2l+1, ...]``.
        """
        t = self._table(n, l)
        if self._is_scalar(alpha, atilde):
            alpha, atilde = float(alpha), float(atilde)
            if atilde < 0:
                Es, Gs = t.multiplet(alpha, -atilde)
                return Es[::-1], Gs[::-1]
            return t.multiplet(alpha, atilde)
        alpha, atilde = np.broadcast_arrays(np.asarray(alpha, float), np.asarray(atilde, float))
        Es, Gs = t.arrays(alpha, np.abs(atilde))
        neg = atilde < 0
        if np.any(neg):
            Es, Gs = np.where(neg, Es[::-1], Es), np.where(neg, Gs[::-1], Gs)
        return Es, Gs

    def E(self, n, l, m, alpha, atilde):
        if l == 0:
            return self._fallback.E(n, l, m, alpha, atilde)
        return self.multiplet(n, l, alpha, atilde)[0][l - m]

    def Gamma(self, n, l, m, alpha, atilde):
        if l == 0:
            return self._fallback.Gamma(n, l, m, alpha, atilde)
        return self.multiplet(n, l, alpha, atilde)[1][l - m]

    def dE(self, n, l, m1, m2, alpha, atilde):
        if l == 0:
            return self._fallback.dE(n, l, m1, m2, alpha, atilde)
        t = self._table(n, l)
        if self._is_scalar(alpha, atilde):
            alpha, atilde = float(alpha), float(atilde)
            if atilde < 0:
                return t.splitting(-m1, -m2, alpha, -atilde)
            return t.splitting(m1, m2, alpha, atilde)
        alpha, atilde = np.broadcast_arrays(np.asarray(alpha, float), np.asarray(atilde, float))
        f = t.fields_array(alpha, np.abs(atilde))
        neg = atilde < 0

        def term(m):
            if m == 0:
                return 0.0
            return m * np.where(neg, f[t._ih[-m]], f[t._ih[m]])

        return t._kappa * atilde * alpha**6 * (term(m1) - term(m2))

    def E_partials(self, n, l, m, alpha, atilde):
        """``(E, dE/dalpha, dE/datilde)`` of the state ``(n, l, m)`` at a scalar point (``atilde >= 0``)."""
        return self._table(n, l).E_partials(m, float(alpha), float(atilde))

    # ----------------------------------------------------------- threshold
    def threshold(self, n, l, m, alpha, bracket=None):
        r"""Spin at which ``Gamma_{nlm} = 0``: the root of ``m Omega_+(atilde) = E_{nlm}``.

        (``Gamma = (m Omega_+ - E) N G`` with ``N G > 0``.)  Newton iteration
        from eqn:threshold, converged to machine precision; an array ``alpha``
        gives an array (one iteration per distinct value).
        """
        if l == 0:
            return self._fallback.threshold(n, l, m, alpha)
        if m <= 0:
            raise ValueError("states with m <= 0 have no superradiant threshold")
        if np.ndim(alpha) > 0:                     # arrays: one root per distinct alpha
            a = np.asarray(alpha, float)
            u, inv = np.unique(a, return_inverse=True)
            return np.array([self.threshold(n, l, m, float(v)) for v in u])[inv].reshape(a.shape)
        t = self._table(n, l)
        alpha = float(alpha)
        at = min(threshold_analytic(m, alpha), t.atilde_max * 0.999)
        for _ in range(50):
            E, _, Et = t.E_partials(m, alpha, at)
            bh = math.sqrt(1.0 - at * at)
            F = m * at / (2.0 * (1.0 + bh)) - E
            dF = m / (2.0 * bh * (1.0 + bh)) - Et
            step = F / dF
            at = at - step
            if not (0.0 <= at <= t.atilde_max):
                raise ValueError(f"threshold of ({n},{l},{m}) at alpha={alpha} is outside the table")
            if abs(step) < 4e-16:
                return at
        raise RuntimeError("threshold iteration did not converge")

    def dthreshold_dalpha(self, n, l, m, alpha):
        r"""Slope ``d atilde/d alpha`` of the threshold curve ``Gamma_{nlm} = 0``.

        Implicit differentiation of ``m Omega_+(atilde) - E_{nlm}(alpha, atilde) = 0``
        with ``d Omega_+/d atilde = 1/(2 bh (1 + bh))``, ``bh = sqrt(1 - atilde^2)``.
        """
        t = self._table(n, l)
        alpha = float(alpha)
        at = self.threshold(n, l, m, alpha)
        _, Ea, Et = t.E_partials(m, alpha, at)
        bh = math.sqrt(1.0 - at * at)
        return Ea / (m / (2.0 * bh * (1.0 + bh)) - Et)

    def dS_dM_threshold(self, n, l, m, alpha):
        r"""``dS/dM`` along the threshold at fixed ``mu``, in units of ``M``.

        ``S = atilde M^2`` and ``alpha = mu M`` give
        ``dS/dM = M (2 atilde + alpha d atilde/d alpha)``.
        """
        return 2.0 * self.threshold(n, l, m, alpha) + alpha * self.dthreshold_dalpha(n, l, m, alpha)

    def kappa_threshold(self, n, l, m, alpha):
        r"""Exact left-hand side of eqn:kappa, ``(1 - (mu/m) dS/dM|_{Gamma=0})^{-1}``."""
        return 1.0 / (1.0 - alpha / m * self.dS_dM_threshold(n, l, m, alpha))
