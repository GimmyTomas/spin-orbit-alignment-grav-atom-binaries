"""Numerical angular-momentum algebra and tidal matrix elements.

Everything the master equations need about the hydrogenic basis, computed
from first principles with numpy:

* the angular-momentum matrices ``L_x, L_y, L_z`` of eqn:Lz-matrix-elements
  and eqn:Lxy-matrix-elements;
* the Wigner small-d matrices of eqn:rotated-nlm and the full rotation
  operators ``U(R)`` for an arbitrary rotation;
* exact hydrogenic radial matrix elements ``<n' l'| r^k |n l>`` (Bohr radius
  ``r_c = M/alpha^2``);
* the matrix of the orbit-averaged quadrupole eqn:Vbar-quad between all basis
  states, for an arbitrary direction of ``L_hat_*``.

Conventions (the paper's, Sec. 2.1): a basis is a list of states ``(n, l, m)``
made of complete ``(n, l)`` multiplets, each ordered ``m = l, l-1, ..., -l``;
Condon--Shortley phases; ``d^{(l)}_{m m'}(beta) = <l m|exp(-i beta L_y)|l m'>``.

The tidal matrix is *not* obtained from the Wigner--Eckart shortcut
eqn:Vbar-L*: it is the product of an angular integral of three spherical
functions, done with a Gauss--Legendre x trapezoidal rule that is exact for
the band-limited integrand, and of a radial integral done in exact rational
arithmetic.  ``validation/validate_master.py`` then checks eqn:Vbar-L*,
eqn:Vb1a-Vb2a and eqn:tidal-coefficients against it.
"""
from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache

import numpy as np
from scipy.special import lpmv

__all__ = [
    "ms", "basis_states", "Basis",
    "L_matrices_l", "wigner_d_l", "Ylm",
    "radial_moment", "radial_moment_squared_exact",
    "angular_quadrupole", "euler_zyz", "rotation_matrix",
    "T_tidal", "tidal_prefactor", "tidal_coefficients",
]


# ----------------------------------------------------------------------------
# basis
# ----------------------------------------------------------------------------
def ms(l):
    """Azimuthal numbers of a multiplet in the basis ordering ``l, ..., -l``."""
    return list(range(l, -l - 1, -1))


def basis_states(nmax=2, nmin=1):
    """All hydrogenic states ``(n, l, m)`` with ``nmin <= n <= nmax``.

    ``basis_states(2)`` is the five-state basis of Sec. 5.1:
    ``|100>, |200>, |211>, |210>, |21-1>``.
    """
    return [(n, l, m) for n in range(nmin, nmax + 1) for l in range(n) for m in ms(l)]


# ----------------------------------------------------------------------------
# angular momentum, eqn:Lz-matrix-elements and eqn:Lxy-matrix-elements
# ----------------------------------------------------------------------------
def L_matrices_l(l):
    """``(L_x, L_y, L_z)`` of one multiplet, basis ``m = l..-l``.

    eqn:Lz-matrix-elements:  ``(L_z)_{ab} = m_a delta_ab``;
    eqn:Lxy-matrix-elements: ``(L_x +- i L_y)_{ab}
    = sqrt(l(l+1) - m_b(m_b +- 1)) delta_{m_a, m_b +- 1}``.
    """
    mm = ms(l)
    dim = 2 * l + 1
    Lz = np.diag(np.array(mm, dtype=float)).astype(complex)
    Lp = np.zeros((dim, dim), dtype=complex)      # L_+ = L_x + i L_y
    for b, mb in enumerate(mm):
        if mb + 1 <= l:
            a = mm.index(mb + 1)
            Lp[a, b] = math.sqrt(l * (l + 1) - mb * (mb + 1))
    Lm = Lp.conj().T                              # L_- = L_x - i L_y
    return (Lp + Lm) / 2.0, (Lp - Lm) / 2.0j, Lz


def wigner_d_l(l, beta):
    """Real Wigner small-d matrix ``d^{(l)}_{m m'}(beta)`` (Wigner's formula).

    ``d^{(l)}(beta) = exp(-i beta L_y)`` in the basis ``m = l..-l`` (rows
    ``m``, columns ``m'``), eqn:rotated-nlm.
    """
    f = math.factorial
    c, s = math.cos(beta / 2.0), math.sin(beta / 2.0)
    mm = ms(l)
    d = np.zeros((2 * l + 1, 2 * l + 1))
    for i, m in enumerate(mm):
        for j, mp in enumerate(mm):
            pref = math.sqrt(f(l + m) * f(l - m) * f(l + mp) * f(l - mp))
            tot = 0.0
            for k in range(0, 2 * l + 1):
                a1, a2, a3, a4 = l + mp - k, k, m - mp + k, l - m - k
                if min(a1, a2, a3, a4) < 0:
                    continue
                tot += ((-1) ** (m - mp + k) / (f(a1) * f(a2) * f(a3) * f(a4))
                        * c ** (2 * l - 2 * k + mp - m) * s ** (2 * k + m - mp))
            d[i, j] = pref * tot
    return d


def rotation_matrix(axis, angle):
    """3x3 matrix of the active rotation by ``angle`` about ``axis`` (x, y or z)."""
    c, s = math.cos(angle), math.sin(angle)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)
    raise ValueError("axis must be 'x', 'y' or 'z'")


def euler_zyz(R):
    """Euler angles ``(a, b, g)`` with ``R = R_z(a) R_y(b) R_z(g)``."""
    R = np.asarray(R, dtype=float)
    cb = min(1.0, max(-1.0, R[2, 2]))
    sb = math.hypot(R[0, 2], R[1, 2])
    b = math.atan2(sb, cb)
    if sb > 1e-12:
        a = math.atan2(R[1, 2], R[0, 2])
        g = math.atan2(R[2, 1], -R[2, 0])
    else:                       # b = 0 or pi: only a +- g is defined
        g = 0.0
        a = math.atan2(R[1, 0], R[0, 0]) if cb > 0 else math.atan2(-R[1, 0], -R[0, 0])
    return a, b, g


# ----------------------------------------------------------------------------
# spherical harmonics and the angular part of the quadrupole
# ----------------------------------------------------------------------------
def Ylm(l, m, theta, phi):
    """Spherical harmonic ``Y_l^m(theta, phi)`` with the Condon--Shortley phase."""
    am = abs(m)
    norm = math.sqrt((2 * l + 1) / (4.0 * math.pi) * math.factorial(l - am) / math.factorial(l + am))
    y = norm * lpmv(am, l, np.cos(theta)) * np.exp(1j * am * np.asarray(phi))   # lpmv has (-1)^m
    if m < 0:
        y = (-1) ** am * np.conj(y)
    return y


def _sphere_rule(lsum):
    """Quadrature on the sphere, exact for spherical polynomials of degree ``lsum``."""
    nth = lsum // 2 + 2                       # Gauss-Legendre: exact up to degree 2 nth - 1
    nph = lsum + 2                            # trapezoid: exact for |m| < nph
    x, w = np.polynomial.legendre.leggauss(nth)
    theta = np.arccos(x)
    phi = 2.0 * math.pi * np.arange(nph) / nph
    TH, PH = np.meshgrid(theta, phi, indexing="ij")
    W = np.outer(w, np.full(nph, 2.0 * math.pi / nph))
    return TH.ravel(), PH.ravel(), W.ravel()


def angular_quadrupole(lm_list):
    """``A[i, j, a, b] = <l_a m_a| 3 r_i r_j - delta_ij |l_b m_b>`` (unit vector r).

    ``lm_list`` is a list of ``(l, m)``; the integral over the sphere is done
    with a product rule that is exact for the integrand (a spherical
    polynomial of degree ``l_a + l_b + 2``).
    """
    lmax = max(l for l, _ in lm_list)
    th, ph, w = _sphere_rule(2 * lmax + 2)
    r = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    Y = np.array([Ylm(l, m, th, ph) for l, m in lm_list])            # (N, npts)
    T = 3.0 * r[:, None, :] * r[None, :, :] - np.eye(3)[:, :, None]  # (3, 3, npts)
    return np.einsum("ap,ijp,bp,p->ijab", Y.conj(), T, Y, w, optimize=True)


# ----------------------------------------------------------------------------
# hydrogenic radial integrals (exact)
# ----------------------------------------------------------------------------
def _laguerre_coeffs(k, a):
    """Coefficients of the associated Laguerre polynomial ``L_k^{(a)}(x)``."""
    return [Fraction((-1) ** i * math.comb(k + a, k - i), math.factorial(i)) for i in range(k + 1)]


def _radial_poly(n, l):
    """``R_nl(r) = N * exp(-r/n) * sum_p coef[p] r^p`` with r in units of r_c.

    Returns ``(N^2 as Fraction, {power: Fraction})`` for
    ``R_nl = sqrt((2/n)^3 (n-l-1)!/(2n (n+l)!)) e^{-r/n} (2r/n)^l L_{n-l-1}^{2l+1}(2r/n)``.
    """
    N2 = Fraction(2, n) ** 3 * Fraction(math.factorial(n - l - 1), 2 * n * math.factorial(n + l))
    lag = _laguerre_coeffs(n - l - 1, 2 * l + 1)
    coef = {}
    for i, ci in enumerate(lag):
        coef[l + i] = ci * Fraction(2, n) ** (l + i)
    return N2, coef


@lru_cache(maxsize=None)
def radial_moment_squared_exact(n1, l1, n2, l2, k):
    """``(sign, value^2)`` of ``<n1 l1| r^k |n2 l2> / r_c^k`` as exact rationals.

    ``<n1 l1| r^k |n2 l2> = int_0^oo R_{n1 l1} R_{n2 l2} r^{k+2} dr``.  The
    polynomial part is integrated term by term with
    ``int_0^oo r^p e^{-s r} dr = p!/s^{p+1}``, ``s = 1/n1 + 1/n2``.
    """
    N1, c1 = _radial_poly(n1, l1)
    N2, c2 = _radial_poly(n2, l2)
    s = Fraction(1, n1) + Fraction(1, n2)
    tot = Fraction(0)
    for p1, a1 in c1.items():
        for p2, a2 in c2.items():
            p = p1 + p2 + k + 2
            tot += a1 * a2 * Fraction(math.factorial(p)) / s ** (p + 1)
    sign = (tot > 0) - (tot < 0)
    return sign, N1 * N2 * tot * tot


def radial_moment(n1, l1, n2, l2, k=2):
    """``<n1 l1| r^k |n2 l2>`` in units of ``r_c^k`` (float, from the exact value)."""
    sign, v2 = radial_moment_squared_exact(n1, l1, n2, l2, k)
    return sign * math.sqrt(v2.numerator) / math.sqrt(v2.denominator)


# ----------------------------------------------------------------------------
# tidal timescale, eqn:T_tidal
# ----------------------------------------------------------------------------
def T_tidal(alpha, M, Mstar, a_orb, ecc=0.0):
    """eqn:T_tidal: ``T_tidal = alpha^3 a^3 (1-e^2)^{3/2} / (M_* M)``."""
    return alpha**3 * a_orb**3 * (1.0 - ecc * ecc) ** 1.5 / (Mstar * M)


def tidal_prefactor(alpha, M, Mstar, a_orb, ecc=0.0):
    """Prefactor of eqn:Vbar-quad times ``r_c^2``: ``M_* mu r_c^2 / (4 a^3 (1-e^2)^{3/2})``.

    With ``mu = alpha/M`` and ``r_c = M/alpha^2``.  Multiplying it by the
    dimensionless tensor ``Basis.Q`` contracted with ``L_hat_*`` gives the
    matrix of eqn:Vbar-quad.
    """
    mu = alpha / M
    r_c = M / alpha**2
    return Mstar * mu * r_c**2 / (4.0 * a_orb**3 * (1.0 - ecc * ecc) ** 1.5)


# ----------------------------------------------------------------------------
# the basis object
# ----------------------------------------------------------------------------
class Basis:
    """A set of complete hydrogenic multiplets with its operator matrices.

    Parameters
    ----------
    states : int or list of (n, l, m)
        ``nmax`` (all states with ``n <= nmax``; default 2, the basis of
        Sec. 5.1) or an explicit list made of complete ``(n, l)`` multiplets.

    Attributes
    ----------
    states : list of (n, l, m)
    N : number of states
    multiplets : list of ``(n, l, start_index)``
    mz : (N,) azimuthal numbers
    lp : (N,) ladder coefficients, ``lp[i] = <i| L_+ |i+1>`` (0 across multiplets)
    Lx, Ly, Lz : (N, N) complex matrices, eqn:Lz/Lxy-matrix-elements
    Q : (3, 3, N, N) complex, ``Q[i, j, a, b] = <a| (r/r_c)^2 (3 r_i r_j - delta_ij) |b>``
    """

    def __init__(self, states=2, clean=1e-10):
        if isinstance(states, (int, np.integer)):
            states = basis_states(int(states))
        states = [tuple(int(x) for x in s) for s in states]
        mults = []
        for (n, l, m) in states:
            if not (n > l >= abs(m) and l >= 0):
                raise ValueError(f"invalid state {(n, l, m)}")
            if (n, l) not in mults:
                mults.append((n, l))
        ordered = [(n, l, m) for (n, l) in mults for m in ms(l)]
        if sorted(ordered) != sorted(states) or len(set(states)) != len(states):
            raise ValueError("the basis must consist of complete (n, l) multiplets")
        self.states = ordered
        self.N = len(ordered)
        self.multiplets = []
        k = 0
        for (n, l) in mults:
            self.multiplets.append((n, l, k))
            k += 2 * l + 1
        self._index = {s: i for i, s in enumerate(self.states)}
        self.mz = np.array([m for (_, _, m) in self.states], dtype=float)
        # angular momentum matrices (block diagonal)
        N = self.N
        self.Lx = np.zeros((N, N), dtype=complex)
        self.Ly = np.zeros((N, N), dtype=complex)
        self.Lz = np.zeros((N, N), dtype=complex)
        for (n, l, k) in self.multiplets:
            sl = slice(k, k + 2 * l + 1)
            self.Lx[sl, sl], self.Ly[sl, sl], self.Lz[sl, sl] = L_matrices_l(l)
        self.L = np.array([self.Lx, self.Ly, self.Lz])
        self.lp = np.zeros(N)
        for i in range(N - 1):
            self.lp[i] = (self.Lx[i, i + 1] + 1j * self.Ly[i, i + 1]).real
        # quadrupole tensor: angular (quadrature) x radial (exact)
        A = angular_quadrupole([(l, m) for (_, l, m) in self.states])
        Rad = np.array([[radial_moment(na, la, nb, lb, 2) for (nb, lb, _) in self.states]
                        for (na, la, _) in self.states])
        Qraw = A * Rad[None, None, :, :]
        self.Q_raw = Qraw                       # before removing round-off zeros
        Q = Qraw.copy()
        if clean:
            # Elements forbidden by the selection rules come out of the quadrature as
            # round-off (~1e-13 in absolute terms, depending on the BLAS in use), twelve
            # orders of magnitude below the smallest allowed element.  They are set to
            # exactly zero with a threshold *relative* to the largest element, so that the
            # coupling graph (coupled_set) does not depend on the numerical stack.
            tol = clean * np.abs(Qraw).max()
            Q.real[np.abs(Q.real) < tol] = 0.0
            Q.imag[np.abs(Q.imag) < tol] = 0.0
        self.Q = Q

    # -- bookkeeping -----------------------------------------------------
    def index(self, n, l, m):
        return self._index[(int(n), int(l), int(m))]

    def multiplet_slice(self, n, l):
        for (nn, ll, k) in self.multiplets:
            if (nn, ll) == (n, l):
                return slice(k, k + 2 * l + 1)
        raise KeyError((n, l))

    def __len__(self):
        return self.N

    def __repr__(self):
        return "Basis(" + ", ".join(f"|{n}{l}{m}>" for n, l, m in self.states) + ")"

    # -- rotations -------------------------------------------------------
    def wigner_d(self, beta):
        """Block-diagonal real matrix ``d(beta)``: ``c = d c'`` (eqn:rotated-nlm)."""
        d = np.zeros((self.N, self.N))
        for (n, l, k) in self.multiplets:
            d[k:k + 2 * l + 1, k:k + 2 * l + 1] = wigner_d_l(l, beta)
        return d

    def rotation_operator(self, R=None, euler=None):
        """Unitary ``U(R) = exp(-i a L_z) exp(-i b L_y) exp(-i g L_z)``.

        ``R = R_z(a) R_y(b) R_z(g)`` is a proper 3x3 rotation matrix (or give
        ``euler=(a, b, g)``).  ``U(R)|n l m>`` is the state quantised along
        ``R z``, and ``U^+ L_i U = sum_j R_ij L_j``.
        """
        a, b, g = euler if euler is not None else euler_zyz(R)
        U = self.wigner_d(b).astype(complex)
        U = np.exp(-1j * a * self.mz)[:, None] * U * np.exp(-1j * g * self.mz)[None, :]
        return U

    def L_dot(self, vec):
        """``vec . L`` as an (N, N) matrix."""
        return vec[0] * self.Lx + vec[1] * self.Ly + vec[2] * self.Lz

    # -- tidal matrix ----------------------------------------------------
    def tidal_matrix(self, u):
        """``T_tidal * Vbar`` for the orbital axis ``u = L_hat_*`` (any direction).

        eqn:Vbar-quad: ``Vbar = M_* mu r^2 [3 (r_hat . L_hat_*)^2 - 1] / (4 a^3 (1-e^2)^{3/2})``
        and eqn:T_tidal give ``T_tidal * Vbar_ab = (1/4) sum_ij u_i u_j Q[i, j, a, b]``.
        """
        u = np.asarray(u, dtype=float)
        u = u / np.linalg.norm(u)
        return 0.25 * np.einsum("i,j,ijab->ab", u, u, self.Q)

    def tidal_matrix_bh(self, beta):
        """``T_tidal * Vbar`` in the BH frame, ``L_hat_* = (sin beta, 0, cos beta)``."""
        return self.tidal_matrix([math.sin(beta), 0.0, math.cos(beta)])

    def Vbar(self, u, alpha, M, Mstar, a_orb, ecc=0.0):
        """Matrix of eqn:Vbar-quad (units 1/M) for the orbital axis ``u``."""
        u = np.asarray(u, dtype=float)
        u = u / np.linalg.norm(u)
        return tidal_prefactor(alpha, M, Mstar, a_orb, ecc) * np.einsum("i,j,ijab->ab", u, u, self.Q)

    # -- coupling graph --------------------------------------------------
    def coupled_set(self, populated):
        """Indices of the states reachable from ``populated`` through ``L`` or ``Q``.

        States outside this set can never be populated by the master equations
        (e.g. ``|100>`` and ``|200>`` starting from the ``|21m>`` triplet: the
        parity selection rule of Sec. 5.1).
        """
        adj = (np.abs(self.Q).sum(axis=(0, 1)) > 0) | (np.abs(self.L).sum(axis=0) > 0)
        seen = set(int(i) for i in populated)
        stack = list(seen)
        while stack:
            i = stack.pop()
            for j in np.nonzero(adj[i])[0]:
                if int(j) not in seen:
                    seen.add(int(j))
                    stack.append(int(j))
        return sorted(seen)

    def subbasis(self, indices):
        """The Basis made of the complete multiplets containing ``indices``."""
        keep = []
        for (n, l, k) in self.multiplets:
            if any(k <= i < k + 2 * l + 1 for i in indices):
                keep += [(n, l, m) for m in ms(l)]
        return Basis(keep)


def tidal_coefficients(n, l):
    """``(C, C_1, C_2)`` of the ``(n, l)`` multiplet from the first-principles matrix.

    Defined by eqn:Vbar-L* and eqn:Vb1a-Vb2a with ``|a> = |n l l>``:
    ``C = T_tidal (Vbar_{m'=0} - Vbar_{m'=l}) / l^2`` in the orbit frame, and
    ``C_1 = -T_tidal Vbar_{b_1 a} / (sin beta cos beta)``,
    ``C_2 = -T_tidal Vbar_{b_2 a} / sin^2 beta`` in the BH frame (``C_2`` is
    ``nan`` for ``l < 1``).  Nothing is assumed about the operator structure.
    """
    b = Basis([(n, l, m) for m in ms(l)])
    V0 = b.tidal_matrix([0.0, 0.0, 1.0]).real
    C = (V0[l, l] - V0[0, 0]) / l**2 if l > 0 else float("nan")
    beta = 0.7
    V = b.tidal_matrix_bh(beta).real
    C1 = -V[1, 0] / (math.sin(beta) * math.cos(beta)) if l >= 1 else float("nan")
    C2 = -V[2, 0] / math.sin(beta) ** 2 if l >= 1 else float("nan")
    return C, C1, C2
