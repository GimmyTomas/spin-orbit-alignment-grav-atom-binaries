"""Exact angular algebra on the unit sphere, used by the Sec. 2 checks.

(Helper of ``check_setup.py``, ``check_tidal_perturbation.py`` and
``check_timescales.py``; it re-derives everything from scratch and does not
rely on the paper.)

A function on the sphere is represented as a Laurent polynomial in

    s = sin(theta),   x = cos(theta),   z = exp(i phi),

with arbitrary (e.g. beta-dependent) coefficients.  In this representation

* the azimuthal integral keeps the ``z**0`` part and multiplies it by 2 pi;
* the polar integral of ``s**q x**p`` (with the measure sin(theta) dtheta) is
  the Beta function ``int_0^pi sin^(q+1) cos^p dtheta``,

so every integral below is exact and fast (no call to ``sympy.integrate``).

Spherical harmonics are built from the textbook definition with the
Condon--Shortley phase,

    Y_lm = (-1)^m sqrt[(2l+1)/(4 pi) (l-m)!/(l+m)!] (sin th e^{i phi})^m P_l^{(m)}(cos th),
    Y_{l,-m} = (-1)^m conj(Y_lm),                                       (m >= 0)

where ``P_l^{(m)}`` is the m-th derivative of the Legendre polynomial; the
check scripts verify these against SymPy's ``Ynm`` and against the action of
the differential operators ``L_z``, ``L_+-``.  Because ``(sin th e^{i phi})`` is
just ``n_x + i n_y`` on the unit sphere, the same formula evaluated on the
coordinates of a point in a *rotated* frame gives the rotated harmonics.
"""
from __future__ import annotations

from functools import lru_cache

import sympy as sp

__all__ = [
    "S", "X", "Z", "TH", "PH", "ylm_cart", "ylm", "ylm_conj", "unit_vec",
    "conj_sxz", "to_sxz", "reduce_s", "sphere_integral", "matrix_element", "multiplet_matrix",
    "d_theta", "d_phi", "weier",
]

S, X = sp.symbols("s_th x_th", real=True)     # sin(theta), cos(theta)
Z = sp.Symbol("z_ph")                          # exp(i phi)  (|z| = 1)
TH, PH = sp.symbols("theta phi", real=True)


def unit_vec():
    """Cartesian components of r-hat in the (s, x, z) representation."""
    cphi = (Z + 1 / Z) / 2
    sphi = (Z - 1 / Z) / (2 * sp.I)
    return sp.Matrix([S * cphi, S * sphi, X])


def ylm_cart(l, m, nx, ny, nz):
    """Y_lm evaluated on the unit vector (nx, ny, nz) [Condon--Shortley]."""
    t = sp.Symbol("t_aux")
    am = abs(m)
    dP = sp.diff(sp.legendre(l, t), t, am).subs(t, nz)
    norm = sp.sqrt(sp.Rational(2 * l + 1, 1) / (4 * sp.pi)
                   * sp.factorial(l - am) / sp.factorial(l + am))
    if m >= 0:
        return (-1) ** am * norm * (nx + sp.I * ny) ** am * dP
    # Y_{l,-|m|} = (-1)^|m| conj(Y_{l|m|}) for real n
    return norm * (nx - sp.I * ny) ** am * dP


@lru_cache(maxsize=None)
def ylm(l, m):
    """Y_lm in the (s, x, z) representation (BH-frame angles)."""
    n = unit_vec()
    return sp.expand(ylm_cart(l, m, n[0], n[1], n[2]))


@lru_cache(maxsize=None)
def ylm_conj(l, m):
    """conj(Y_lm) in the (s, x, z) representation: z -> 1/z, i -> -i."""
    return conj_sxz(ylm(l, m))


def conj_sxz(e):
    """Complex conjugate of an (s, x, z) expression with real coefficients' symbols."""
    return sp.expand(sp.conjugate(sp.expand(e)).subs(sp.conjugate(Z), 1 / Z))


def to_sxz(expr):
    """Rewrite an expression in (theta, phi) into the (s, x, z) representation."""
    e = sp.sympify(expr)
    e = e.replace(lambda u: isinstance(u, sp.exp) and u.args[0].has(PH),
                  lambda u: Z ** sp.simplify(u.args[0] / (sp.I * PH)))
    e = e.subs({sp.cos(PH): (Z + 1 / Z) / 2, sp.sin(PH): (Z - 1 / Z) / (2 * sp.I)})
    e = e.subs({sp.sin(TH): S, sp.cos(TH): X})
    return sp.expand(e)


def reduce_s(expr):
    """Use s^2 = 1 - x^2 to leave at most one power of s in every term."""
    e = sp.expand(expr)
    out = 0
    for term in sp.Add.make_args(e):
        k = term.as_powers_dict().get(S, 0)
        if k >= 2:
            term = sp.expand(term / S ** (2 * (k // 2)) * (1 - X ** 2) ** (k // 2))
        out += term
    return sp.expand(out)


@lru_cache(maxsize=None)
def _polar(q, p):
    """int_0^pi sin(th)^(q+1) cos(th)^p dth (exact); q >= -1, p >= 0."""
    if p % 2 == 1:
        return sp.Integer(0)
    a = sp.Rational(q + 2, 2)
    b = sp.Rational(p + 1, 2)
    return sp.gamma(a) * sp.gamma(b) / sp.gamma(a + b)


def sphere_integral(expr):
    """Exact int dOmega of an (s, x, z) Laurent polynomial."""
    e = sp.expand(expr)
    tot = 0
    for term in sp.Add.make_args(e):
        pw = term.as_powers_dict()
        pz = pw.get(Z, 0)
        if pz != 0:
            continue
        ps, px = pw.get(S, 0), pw.get(X, 0)
        coeff = term / (S ** ps * X ** px)
        if coeff.has(S) or coeff.has(X) or coeff.has(Z):
            raise ValueError(f"non-monomial term {term}")
        if ps < -1 or px < 0:
            raise ValueError(f"divergent/non-integer monomial {term}")
        tot += coeff * 2 * sp.pi * _polar(int(ps), int(px))
    return sp.expand(tot)


def matrix_element(l1, m1, f, l2, m2):
    """<l1 m1| f |l2 m2> = int conj(Y_l1m1) f Y_l2m2 dOmega (f in (s,x,z) form)."""
    return sphere_integral(ylm_conj(l1, m1) * f * ylm(l2, m2))


def multiplet_matrix(l, f):
    """(2l+1)x(2l+1) matrix of f in the basis m = l, l-1, ..., -l."""
    ms = list(range(l, -l - 1, -1))
    return sp.Matrix(len(ms), len(ms), lambda i, j: matrix_element(l, ms[i], f, l, ms[j]))


def d_theta(F):
    """d/dtheta in the (s, x, z) representation."""
    return sp.expand(X * sp.diff(F, S) - S * sp.diff(F, X))


def d_phi(F):
    """d/dphi in the (s, x, z) representation."""
    return sp.expand(sp.I * Z * sp.diff(F, Z))



_CB, _SB = sp.symbols("c_half_beta s_half_beta", real=True)


def weier(expr, beta):
    """Exact reduction of a polynomial in cos/sin of beta/2, beta, 2 beta.

    Substitutes c = cos(beta/2), s = sin(beta/2) (cos beta = c^2 - s^2,
    sin beta = 2 s c, ...), expands, and reduces with s^2 = 1 - c^2.  The result
    p0(c) + s p1(c) vanishes identically on the circle iff p0 = p1 = 0, so an
    exact trigonometric identity holds iff the returned expression is 0.
    (Works for Matrices element-wise.)
    """
    c, s = _CB, _SB
    rep = {sp.cos(beta / 2): c, sp.sin(beta / 2): s,
           sp.cos(beta): c**2 - s**2, sp.sin(beta): 2 * s * c,
           sp.cos(2 * beta): (c**2 - s**2) ** 2 - (2 * s * c) ** 2,
           sp.sin(2 * beta): 4 * s * c * (c**2 - s**2)}
    if isinstance(expr, sp.MatrixBase):
        return expr.applyfunc(lambda u: weier(u, beta))
    e = sp.expand(sp.expand_trig(sp.sympify(expr)).subs(rep))
    if e.has(beta):
        raise ValueError(f"weier: leftover beta dependence in {e}")
    out = 0
    for term in sp.Add.make_args(e):
        k = term.as_powers_dict().get(s, 0)
        if k >= 2:
            term = term / s ** (2 * (k // 2)) * (1 - c**2) ** (k // 2)
        out += term
    return sp.expand(out)
