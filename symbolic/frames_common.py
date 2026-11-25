"""Primitive building blocks shared by the Sec. 2.4-2.9 checks.

(Helper of ``check_noninertial_schrodinger.py``, ``check_backreaction.py``,
``check_frame_kinematics.py`` and ``check_master_equations.py``.)

Nothing in this module is taken from the paper's *results*: it only contains
definitions (rotation matrices, spherical harmonics as polynomials, exact
integrals over the sphere, the angular matrix of the quadrupole of
eqn:Vbar-quad) and an exact zero test for trigonometric polynomials.  The
check scripts verify these building blocks themselves (harmonics against
SymPy's ``Ynm``, the monomial integrals against direct integration, the
matrices of ``L = -i r x grad`` against eqn:Lz-matrix-elements and
eqn:Lxy-matrix-elements) before using them.

Conventions
-----------
* A frame is described by the orthogonal matrix ``Q`` whose *columns* are its
  axes expressed in a reference (non-rotating) frame.  A vector with
  components ``A_rot`` along the rotating axes has reference components
  ``Q A_rot``.
* ``Ry(beta)`` is the active rotation by ``beta`` about ``y``:
  ``Ry z = sin(beta) x + cos(beta) z`` and ``Ry x = cos(beta) x - sin(beta) z``,
  i.e. exactly the orbit-aligned axes of eqn:axes.
* Multiplet basis ordered ``m = l, ..., -l`` (as in ``checklib.qm``).
"""
from __future__ import annotations

from functools import lru_cache

import sympy as sp

from checklib import qm

__all__ = [
    "X", "Y", "Z", "XYZ", "Rz", "Ry", "euler_Q", "vee", "hat", "cross", "dot",
    "Dz", "U_euler", "harmonics", "sphere_integral", "angular_matrix",
    "quad_poly", "quad_matrix", "quad_matrix_sc", "quad_matrix_parts", "L_op", "laurent", "is_zero_trig",
    "comm", "acomm", "dagger", "expval", "rand_rational", "rand_unit_phase",
]

X, Y, Z = sp.symbols("x y z", real=True)
XYZ = (X, Y, Z)


# --------------------------------------------------------------------------
# rotations of three-vectors
# --------------------------------------------------------------------------
def Rz(a):
    """Active rotation by ``a`` about the z axis."""
    return sp.Matrix([[sp.cos(a), -sp.sin(a), 0], [sp.sin(a), sp.cos(a), 0], [0, 0, 1]])


def Ry(a):
    """Active rotation by ``a`` about the y axis."""
    return sp.Matrix([[sp.cos(a), 0, sp.sin(a)], [0, 1, 0], [-sp.sin(a), 0, sp.cos(a)]])


def euler_Q(phi, theta, chi):
    """zyz Euler rotation ``Rz(phi) Ry(theta) Rz(chi)`` (columns = rotated axes)."""
    return Rz(phi) * Ry(theta) * Rz(chi)


def vee(A):
    """Vector ``w`` of the antisymmetric matrix ``A`` such that ``A v = w x v``."""
    return sp.Matrix([A[2, 1], A[0, 2], A[1, 0]])


def hat(w):
    """Antisymmetric matrix of ``w``:  ``hat(w) v = w x v``."""
    return sp.Matrix([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def cross(a, b):
    return sp.Matrix([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


# --------------------------------------------------------------------------
# rotation operators on a multiplet
# --------------------------------------------------------------------------
def Dz(l, a):
    """``exp(-i a L_z)`` on the multiplet ``l``."""
    return sp.diag(*[sp.exp(-sp.I * m * a) for m in qm.ms(l)])


def U_euler(l, phi, theta, chi):
    """``exp(-i phi L_z) exp(-i theta L_y) exp(-i chi L_z)`` on the multiplet ``l``.

    The middle factor is Wigner's explicit small-d matrix (``qm.wigner_d``);
    the scripts check that it equals ``exp(-i theta L_y)``.
    """
    return Dz(l, phi) * qm.wigner_d(l, theta) * Dz(l, chi)


# --------------------------------------------------------------------------
# spherical harmonics as homogeneous polynomials, exact sphere integrals
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _harmonics(l):
    """``r^l Y_lm`` as homogeneous polynomials of (x, y, z), m = l..-l."""
    xp, xm = X + sp.I * Y, X - sp.I * Y
    pi = sp.pi
    if l == 1:
        return (-sp.sqrt(3 / (8 * pi)) * xp,
                sp.sqrt(3 / (4 * pi)) * Z,
                sp.sqrt(3 / (8 * pi)) * xm)
    if l == 2:
        return (sp.sqrt(15 / (32 * pi)) * xp ** 2,
                -sp.sqrt(15 / (8 * pi)) * xp * Z,
                sp.sqrt(5 / (16 * pi)) * (2 * Z ** 2 - X ** 2 - Y ** 2),
                sp.sqrt(15 / (8 * pi)) * xm * Z,
                sp.sqrt(15 / (32 * pi)) * xm ** 2)
    raise NotImplementedError("only l = 1, 2 are needed")


def harmonics(l, coords=XYZ):
    """List of ``r^l Y_lm`` (m = l..-l) evaluated on the coordinates ``coords``."""
    sub = dict(zip(XYZ, coords))
    return [sp.expand(p.subs(sub, simultaneous=True)) for p in _harmonics(l)]


def _monomial_integral(a, b, c):
    """``int x^a y^b z^c dOmega`` over the unit sphere (exact)."""
    if a % 2 or b % 2 or c % 2:
        return sp.Integer(0)
    g = sp.gamma
    return 2 * g(sp.Rational(a + 1, 2)) * g(sp.Rational(b + 1, 2)) * g(sp.Rational(c + 1, 2)) / g(sp.Rational(a + b + c + 3, 2))


def sphere_integral(poly):
    """Exact integral over the unit sphere of a polynomial in (x, y, z).

    Coefficients may depend on any other symbols.
    """
    p = sp.Poly(sp.expand(poly), X, Y, Z)
    return sp.expand(sum(coeff * _monomial_integral(*mon) for mon, coeff in p.terms()))


def angular_matrix(l, f):
    """Matrix ``<l m| f |l m'>`` of a polynomial ``f(x, y, z)`` on the unit sphere."""
    Yl = harmonics(l)
    Yc = [sp.expand(sp.conjugate(p)) for p in Yl]
    dim = 2 * l + 1
    f = sp.expand(f)
    return sp.Matrix(dim, dim, lambda i, j: sp.simplify(sphere_integral(Yc[i] * f * Yl[j])))


def quad_poly(nhat):
    """``3 (r . n)^2 - r^2``: the angular factor of eqn:Vbar-quad times r^2."""
    return sp.expand(3 * (nhat[0] * X + nhat[1] * Y + nhat[2] * Z) ** 2 - (X ** 2 + Y ** 2 + Z ** 2))


@lru_cache(maxsize=None)
def _quad_matrix_parts(l):
    """Angular matrices of the quadrupole about ``n = (s, 0, c)``, as coefficients of (c^2, s c, s^2)."""
    s, c = sp.symbols("_s _c", real=True)
    M = angular_matrix(l, quad_poly((s, 0, c)))
    parts = {}
    for key, mon in (("cc", c ** 2), ("sc", s * c), ("ss", s ** 2)):
        parts[key] = M.applyfunc(lambda e: sp.Poly(e, s, c).coeff_monomial(mon)).as_immutable()
    # what is left is the (s, c)-independent part: minus the identity (the "-1" of 3 (rhat.n)^2 - 1)
    ident = (M - parts["cc"] * c ** 2 - parts["sc"] * s * c - parts["ss"] * s ** 2).applyfunc(sp.expand)
    assert not ident.free_symbols
    return parts, ident.as_immutable()


def quad_matrix_parts(l):
    """``(parts, ident)`` with ``quad_matrix_sc = parts['cc'] c^2 + parts['sc'] s c + parts['ss'] s^2 + ident``."""
    return _quad_matrix_parts(l)


def quad_matrix_sc(l, s, c):
    """Angular matrix of ``3 (rhat . n)^2 - 1`` for ``n = (s, 0, c)`` (``s^2 + c^2 = 1``), BH basis."""
    parts, ident = _quad_matrix_parts(l)
    return sp.Matrix(parts["cc"]) * c ** 2 + sp.Matrix(parts["sc"]) * s * c + sp.Matrix(parts["ss"]) * s ** 2 + sp.Matrix(ident)


def quad_matrix(l, beta):
    """Matrix of ``3 (rhat . Lhat_*)^2 - 1`` on the multiplet ``l`` in the BH frame.

    ``rhat . Lhat_* = cos(beta) cos(theta) + sin(beta) sin(theta) cos(phi)``
    (text below eqn:Vbar-quad), i.e. ``Lhat_* = (sin(beta), 0, cos(beta))``.
    The orbit-averaged quadrupole of eqn:Vbar-quad restricted to an ``(n, l)``
    multiplet is ``M_* mu <r^2> / (4 a^3 (1-e^2)^(3/2))`` times this matrix.
    """
    return quad_matrix_sc(l, sp.sin(beta), sp.cos(beta))


def L_op(f):
    """``L f = -i r x grad f`` for a function of (x, y, z); returns (Lx f, Ly f, Lz f)."""
    fx, fy, fz = sp.diff(f, X), sp.diff(f, Y), sp.diff(f, Z)
    return (-sp.I * (Y * fz - Z * fy), -sp.I * (Z * fx - X * fz), -sp.I * (X * fy - Y * fx))


# --------------------------------------------------------------------------
# exact zero test for trigonometric polynomials
# --------------------------------------------------------------------------
def laurent(expr, half_angles=(), angles=()):
    """Rewrite a trigonometric polynomial as a Laurent polynomial.

    Every ``a`` in ``half_angles`` may enter through ``a/2`` and is replaced
    by ``exp(i a/2) -> w_a``; every ``a`` in ``angles`` by ``exp(i a) -> u_a``.
    The result, after ``expand``, is a canonical form: it vanishes iff the
    trigonometric identity holds.
    """
    subs = {}
    for a in half_angles:
        subs[a] = -2 * sp.I * sp.log(sp.Symbol("w_" + a.name))
    for a in angles:
        subs[a] = -sp.I * sp.log(sp.Symbol("u_" + a.name))

    def one(e):
        e = sp.sympify(e).rewrite(sp.exp)
        if subs:
            e = e.subs(subs)
        return sp.expand(e)

    if isinstance(expr, sp.MatrixBase):
        return expr.applyfunc(one)
    return one(expr)


def is_zero_trig(expr, half_angles=(), angles=(), fallback=False):
    """True iff ``expr`` (scalar or Matrix) is identically zero (exact).

    The expanded Laurent form is canonical for trigonometric *polynomials*
    (possibly with radical and symbolic coefficients), so a non-vanishing
    result is a genuine mismatch.  Set ``fallback=True`` only for expressions
    with denominators, which are then put over a common denominator.
    """
    res = laurent(expr, half_angles, angles)
    entries = list(res) if isinstance(res, sp.MatrixBase) else [res]
    for e in entries:
        if e == 0:
            continue
        if not fallback or sp.simplify(sp.together(e)) != 0:
            return False
    return True


# --------------------------------------------------------------------------
# small operator helpers
# --------------------------------------------------------------------------
def comm(A, B):
    return A * B - B * A


def acomm(A, B):
    return A * B + B * A


def dagger(A):
    return A.conjugate().T


def expval(c, A):
    """``<c|A|c>`` for a column vector ``c``."""
    return (dagger(c) * A * c)[0, 0]


# --------------------------------------------------------------------------
# exact random numbers
# --------------------------------------------------------------------------
def rand_rational(rng, lo=-1, hi=1, den=97):
    """Random rational in ``[lo, hi]`` with denominator ``den`` (never zero)."""
    lo, hi = sp.Rational(lo), sp.Rational(hi)
    while True:
        r = lo + (hi - lo) * sp.Rational(rng.randint(0, den), den)
        if r != 0:
            return r


def rand_unit_phase(rng, den=13):
    """Random *exact* unit complex number ``(1 + i t)^2 / (1 + t^2)`` = ``exp(2 i atan t)``."""
    t = sp.Rational(rng.randint(1, den - 1), den)
    return sp.expand((1 + sp.I * t) ** 2) / (1 + t ** 2), t
