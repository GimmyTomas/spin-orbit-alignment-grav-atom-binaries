"""Exact (SymPy) quantum-mechanical building blocks used by the checks.

Conventions (identical to the paper, Sec. 2.1):

* multiplet basis ordered ``m = l, l-1, ..., -l`` (row/column index ``l - m``);
* Condon--Shortley phases, eqn:Lz-matrix-elements / eqn:Lxy-matrix-elements:
  ``(L_x +- i L_y)_{ab} = sqrt(l(l+1) - m_b(m_b +- 1)) delta_{m_a, m_b +- 1}``;
* Wigner small-d matrix ``d^{(l)}_{m m'}(beta) = <l m| exp(-i beta L_y) |l m'>``
  (real), eqn:rotated-nlm;
* hydrogenic radial functions with Bohr radius ``r_c = M/alpha^2``.
"""
from __future__ import annotations

from functools import lru_cache

import sympy as sp
from sympy.physics.hydrogen import R_nl as _R_nl

__all__ = [
    "ms", "L_matrices", "L_dot", "wigner_d", "wigner_d_expm",
    "R_nl", "radial_moment", "Ylm", "angular_element",
]


def ms(l):
    """List of m values in the basis ordering ``l, l-1, ..., -l``."""
    return list(range(l, -l - 1, -1))


@lru_cache(maxsize=None)
def _L_cached(l):
    dim = 2 * l + 1
    idx = {m: i for i, m in enumerate(ms(l))}
    Lz = sp.zeros(dim, dim)
    Lp = sp.zeros(dim, dim)  # L_+ = L_x + i L_y
    for m in ms(l):
        Lz[idx[m], idx[m]] = m
        if m + 1 <= l:
            Lp[idx[m + 1], idx[m]] = sp.sqrt(l * (l + 1) - m * (m + 1))
    Lm = Lp.T
    Lx = (Lp + Lm) / 2
    Ly = (Lp - Lm) / (2 * sp.I)
    return Lx.as_immutable(), Ly.as_immutable(), Lz.as_immutable()


def L_matrices(l):
    """``(Lx, Ly, Lz)`` as mutable SymPy matrices in the basis ``m = l..-l``."""
    return tuple(sp.Matrix(M) for M in _L_cached(l))


def L_dot(l, vec):
    """``vec . L`` for a 3-component ``vec``."""
    Lx, Ly, Lz = L_matrices(l)
    return vec[0] * Lx + vec[1] * Ly + vec[2] * Lz


def wigner_d(l, beta):
    """Real Wigner small-d matrix from Wigner's explicit formula."""
    dim = 2 * l + 1
    d = sp.zeros(dim, dim)
    c, s = sp.cos(beta / 2), sp.sin(beta / 2)
    f = sp.factorial
    for i, m in enumerate(ms(l)):          # row index: m
        for j, mp_ in enumerate(ms(l)):    # column index: m'
            tot = 0
            for k in range(0, 2 * l + 1):
                a1, a2, a3, a4 = l + mp_ - k, k, m - mp_ + k, l - m - k
                if min(a1, a2, a3, a4) < 0:
                    continue
                tot += ((-1) ** (m - mp_ + k)
                        * sp.sqrt(f(l + m) * f(l - m) * f(l + mp_) * f(l - mp_))
                        / (f(a1) * f(a2) * f(a3) * f(a4))
                        * c ** (2 * l - 2 * k + mp_ - m) * s ** (2 * k + m - mp_))
            d[i, j] = tot
    return d


def wigner_d_expm(l, beta):
    """``exp(-i beta L_y)`` by direct matrix exponentiation (cross-check)."""
    _, Ly, _ = L_matrices(l)
    return sp.simplify((-sp.I * beta * Ly).exp())


def R_nl(n, l, r, rc=1):
    """Normalized hydrogenic radial function, Bohr radius ``rc``."""
    return _R_nl(n, l, r, 1 / sp.sympify(rc))


def radial_moment(n1, l1, n2, l2, k, rc=1):
    """``int_0^oo R_{n1 l1} R_{n2 l2} r^(k+2) dr`` (exact)."""
    r = sp.Symbol("r", positive=True)
    return sp.simplify(sp.integrate(R_nl(n1, l1, r, rc) * R_nl(n2, l2, r, rc) * r ** (k + 2), (r, 0, sp.oo)))


def Ylm(l, m, theta, phi):
    """Spherical harmonic in closed form (Condon--Shortley)."""
    return sp.simplify(sp.Ynm(l, m, theta, phi).expand(func=True))


def angular_element(l1, m1, f, l2, m2, theta, phi):
    """``int Y*_{l1 m1} f(theta, phi) Y_{l2 m2} dOmega`` (exact)."""
    integrand = sp.conjugate(Ylm(l1, m1, theta, phi)) * f * Ylm(l2, m2, theta, phi) * sp.sin(theta)
    integrand = sp.expand(sp.simplify(integrand.rewrite(sp.exp)))
    res = sp.integrate(integrand, (phi, 0, 2 * sp.pi))
    res = sp.integrate(sp.expand(sp.simplify(res.rewrite(sp.cos))), (theta, 0, sp.pi))
    return sp.simplify(res)
