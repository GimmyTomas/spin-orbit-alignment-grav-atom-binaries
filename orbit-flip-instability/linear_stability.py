#!/usr/bin/env python3
r"""Linear stability of the (anti-)aligned states of a gravitational atom in a binary.

This module supplies the "simple linear analysis" behind eqn:T_flip of the
paper (Sec. 4.3),

    T_flip = (S_c - L_*)/L_* T_abs ,

in three independent forms:

1. **Symbolic linearisation** (:func:`operator_linearisation`).  The gauge-free
   form of the master equations -- the Schroedinger equation in fixed axes with
   the Hamiltonian ``H_0(S_hat) + Vbar(L_hat_*) + gamma_dS L_* . L`` and the
   vector equations eqn:dotS, eqn:dotL with the torques of
   eqn:cloud-spin-fluxes (eqn:torques, eqn:tidal-torques) -- is expanded with
   SymPy to first order about the state in which the BH spin, the cloud
   ``|n l l>`` and the orbital axis ``eta L_hat_*`` are collinear
   (``eta = -1``: anti-aligned, ``eta = +1``: aligned), for a multiplet with
   *arbitrary* complex frequencies ``E_m + i Gamma_m``.  Nothing is assumed
   about the result.

2. **Closed form** (:func:`tilt_matrix`, :func:`reduced_matrix`,
   :func:`modes`).  The tilt sector closes on three complex numbers, the
   transverse components of the unit vectors ``S_hat`` (``s``), ``S_c_hat``
   (``sigma``) and ``eta L_hat_*`` (``ell``).  With ``u = sigma - s`` (cloud
   relative to BH) and ``w = sigma - ell`` (cloud relative to orbit),

       d/dt (u, w)^T = [ i gamma_dS J_z + A ] (u, w)^T ,

       A = [[ (1+rho) atil + 2 rho Gamma_a ,  -i Omega_T          ],
            [  atil                        ,  -i Omega_T (1+eta r) ]] ,

       atil    = i (1/T_lt - gamma_dS S) - (Gamma_a - Gamma_b1) ,
       Omega_T = (2l-1) C / T_tidal = sqrt(2/l) C_1 / T_tidal ,
       rho = S_c/S ,  r = S_c/L_* ,  J_z = S + S_c + eta L_* .

   On the threshold (``Gamma_a = 0``, ``Gamma_b1 = -1/T_abs``) and for
   ``Omega_T >> |atil|`` the two eigenvalues are

       p_slow = i gamma_dS J_z + atil [rho + eta r/(1 + eta r)] + ...
              = -1/T_align + i dot(varphi)        (eqn:Talign-unlocked, eqn:dotvarphi-unlocked)
       p_fast = i gamma_dS J_z - i Omega_T (1 + eta r) + atil/(1 + eta r) + ...

   so that for ``eta = -1`` the cloud--orbit nutation mode grows at the rate
   ``Re p_fast = (1/T_abs) L_*/(S_c - L_*) = 1/T_flip``  (eqn:T_flip), with
   the relative correction ``2 [rho + r/(r-1)] (1/T_lt - gamma_dS S) /
   (Omega_T (r-1))`` (:func:`T_flip_correction`).

3. **Numerical Jacobian of the repository's integrator**
   (:func:`master_jacobian`, :func:`master_spectrum`).  The right-hand side
   ``gravatom.master.MasterSystem.rhs("inertial", y)`` (the function that is
   integrated to produce Fig. 5) is differentiated numerically at the
   equilibrium; the eigenvalues of the 13 x 13 Jacobian (for one ``l = 1``
   multiplet) contain the pair of tilt modes above, the decoupled internal
   modes ``Gamma_{b_k} - Gamma_a`` (``k >= 2``), the threshold-restoring mode
   and the zero modes of the conservation laws.

Run ``python linear_stability.py`` for a self-contained demonstration.

Notation
--------
``s, sigma, lam`` are complex numbers ``v_x + i v_y`` built from the
components, on fixed axes with ``z`` along the equilibrium spin, of the unit
vectors ``S_hat = z + s``, ``S_c_hat = z + sigma``, ``L_hat_* = eta z + lam``;
``ell = eta lam`` is the tilt of the orbital axis oriented like the cloud.
"""
from __future__ import annotations

import math
import os
import sys
from functools import lru_cache

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (os.path.join(REPO, "symbolic"), REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from checklib import qm  # noqa: E402  (exact L matrices, eqn:Lz/Lxy-matrix-elements)

__all__ = [
    "SYM", "operator_linearisation", "tilt_matrix", "reduced_matrix", "reduce_tilt_matrix", "char_poly",
    "char_poly_atil", "mode_series", "atilde_rate", "reduced_matrix_num",
    "T_flip_paper", "T_align_paper", "varphi_dot_paper", "T_flip_correction", "parameters", "modes",
    "growth_rate", "resonance_band", "equilibrium_state", "master_jacobian", "master_spectrum",
    "unlocked_widths", "flip_rate_general_beta",
]


# =============================================================================
# 1.  symbols
# =============================================================================
class _Symbols:
    """SymPy symbols of the closed-form linear system (all real)."""

    def __init__(self):
        pos = dict(positive=True)
        self.S, self.Sc, self.Ls = sp.symbols("S S_c L_*", **pos)          # |S|, |S_c|, |L_*|
        self.wlt = sp.Symbol("omega_lt", real=True)                         # 1/T_lt = E_a - E_b1
        self.Ga, self.Gb = sp.symbols("Gamma_a Gamma_b1", real=True)        # widths of |a>, |b_1>
        self.OmT = sp.Symbol("Omega_T", **pos)                              # (2l-1) C / T_tidal
        self.g = sp.Symbol("gamma_dS", real=True)                           # eqn:geodetic
        self.gam = sp.Symbol("gamma", **pos)                                # 1/T_abs = |Gamma_b1| at Gamma_a = 0
        self.eta = sp.Symbol("eta", real=True)                              # +1 aligned, -1 anti-aligned
        self.p = sp.Symbol("p")
        self.Tabs, self.Tlt, self.Ttid = sp.symbols("T_abs T_lt T_tidal", **pos)


SYM = _Symbols()


# =============================================================================
# 2.  symbolic linearisation of the gauge-free master equations
# =============================================================================
def _comm(A, B):
    return A * B - B * A


def _acomm(A, B):
    return A * B + B * A


@lru_cache(maxsize=None)
def operator_linearisation(l, eta=-1):
    r"""First-order expansion of the master equations about a collinear state.

    Equilibrium: ``S_hat = z``, cloud in ``|n l l>`` quantised along ``z``
    (``S_c = l M_c/mu z``), ``L_hat_* = eta z``.  Perturbation (bookkeeping
    parameter ``eps``):

        S_hat   = z + eps (s_x, s_y, 0)
        L_hat_* = eta z + eps (lam_x, lam_y, 0)
        |psi>   = |l> + eps sum_{k>=1} (x_k + i y_k) |l-k>

    Equations (all from Sec. 2 of the paper; ``N = M_c0/mu``):

    * Schroedinger equation in fixed axes,
      ``d|psi>/dt = -i [H_0(S_hat) + Vbar + gamma_dS L_* . L] |psi>``, with
      ``H_0(S_hat) = U diag(E_m + i Gamma_m) U^+``, ``U`` the rotation taking
      ``z`` to ``S_hat`` (to first order ``U = 1 - i eps (z x s) . L``), and
      eqn:Vbar-L*, ``Vbar = -(C/T_tidal) (L_hat_* . L)^2``;
    * eqn:cloud-observables, ``S_c = N <psi|L|psi>``;
    * eqn:cloud-spin-fluxes: ``tau = -N [ i<[Re H_0, L]> + <{Im H_0, L}> ]``
      (eqn:torques) and ``tau_* = N i<[Vbar, L]>`` (eqn:tidal-torques);
    * eqn:dotS, ``dS/dt = tau + gamma_dS L_* x S``;
    * eqn:dotL, ``dL_*/dt = -tau_* + gamma_dS (S + S_c) x L_*``.

    Returns a dict with

    ``M3``       3x3 matrix: ``d/dt (s, sigma, lam)^T = M3 (s, sigma, lam)^T``
    ``antiholo`` the coefficients of the complex conjugates (must vanish)
    ``sigma_over_eps1``  ``sigma / (x_1 + i y_1)`` (from eqn:cloud-observables)
    ``internal`` list of the rates ``d ln(eps_k)/dt`` of the decoupled internal
                 amplitudes, ``k = 2 .. 2l``, and ``internal_coupling`` the
                 residual couplings (must vanish)
    ``dotSc_residual``  eqn:dotSc minus the derivative of ``N <psi|L|psi>``
                 computed from the Schroedinger equation (must vanish)
    ``zeroth``   zeroth-order rates ``(dS/dt, dS_c/dt, dM_c/dt / mu)`` along z
    ``symbols``  the symbols used (``E``, ``Gamma`` lists ordered ``m = l..-l``)
    """
    dim = 2 * l + 1
    Lx, Ly, Lz = qm.L_matrices(l)
    Lvec = (Lx, Ly, Lz)
    eps = sp.Symbol("epsilon", real=True)
    E = [sp.Symbol(f"E_{m}".replace("-", "m"), real=True) for m in qm.ms(l)]          # E_m,     m = l..-l
    G = [sp.Symbol(f"Gamma_{m}".replace("-", "m"), real=True) for m in qm.ms(l)]      # Gamma_m, m = l..-l
    S, Ls, N = sp.symbols("S L_* N", positive=True)
    kT = sp.Symbol("k_T", positive=True)          # C / T_tidal
    g = sp.Symbol("gamma_dS", real=True)
    sx, sy, lx, ly = sp.symbols("s_x s_y lambda_x lambda_y", real=True)
    xs = sp.symbols(f"x_1:{dim}", real=True)
    ys = sp.symbols(f"y_1:{dim}", real=True)

    def first_order(expr):
        """Truncate a polynomial in eps at first order."""
        expr = sp.expand(expr)
        return expr.coeff(eps, 0) + eps * expr.coeff(eps, 1)

    def trunc(Mx):
        return Mx.applyfunc(first_order)

    # --- perturbed configuration ------------------------------------------------
    S_hat = sp.Matrix([eps * sx, eps * sy, 1])
    L_hat = sp.Matrix([eps * lx, eps * ly, eta])
    psi = sp.zeros(dim, 1)
    psi[0] = 1
    for k in range(1, dim):
        psi[k] = eps * (xs[k - 1] + sp.I * ys[k - 1])
    psi_dag = psi.applyfunc(sp.conjugate).T

    # --- Hamiltonians -------------------------------------------------------------
    DE, DG = sp.diag(*E), sp.diag(*G)
    Gen = -sy * Lx + sx * Ly                              # (z x s) . L
    HR = DE - sp.I * eps * _comm(Gen, DE)                 # Re H_0(S_hat), first order
    HI = DG - sp.I * eps * _comm(Gen, DG)                 # Im H_0(S_hat), first order
    LdotLhat = L_hat[0] * Lx + L_hat[1] * Ly + L_hat[2] * Lz
    V = trunc(-kT * LdotLhat * LdotLhat)                  # eqn:Vbar-L* (constant A dropped)
    HdS = g * Ls * LdotLhat                               # gamma_dS L_* . L

    def ev(Op):
        return first_order((psi_dag * Op * psi)[0, 0])

    # --- cloud observables, torques ----------------------------------------------
    Sc_vec = sp.Matrix([N * ev(Li) for Li in Lvec])                                   # eqn:cloud-observables
    tau = sp.Matrix([-N * (sp.I * ev(_comm(HR, Li)) + ev(_acomm(HI, Li))) for Li in Lvec])   # eqn:torques
    tau_star = sp.Matrix([N * sp.I * ev(_comm(V, Li)) for Li in Lvec])                # eqn:tidal-torques
    Sv = S * S_hat
    Lv = Ls * L_hat
    dS = (tau + g * Lv.cross(Sv)).applyfunc(first_order)                              # eqn:dotS
    dL = (-tau_star + g * (Sv + Sc_vec).cross(Lv)).applyfunc(first_order)             # eqn:dotL
    dSc_paper = (-tau + tau_star + g * Lv.cross(Sc_vec)).applyfunc(first_order)       # eqn:dotSc

    # --- Schroedinger equation ------------------------------------------------------
    dpsi = trunc(-sp.I * (HR + sp.I * HI + V + HdS) * psi)
    dpsi_dag = dpsi.applyfunc(sp.conjugate).T
    dSc_schr = sp.Matrix([N * first_order((dpsi_dag * Li * psi + psi_dag * Li * dpsi)[0, 0]) for Li in Lvec])
    dotSc_residual = (dSc_paper - dSc_schr).applyfunc(sp.simplify)

    # --- first-order rates of the tilts ---------------------------------------------
    # d/dt (S s) = dS_perp  ->  S ds/dt = dS_perp - (dS/dt)_0 s ; same for the cloud ; |L_*| is constant
    dS0 = dS[2].coeff(eps, 0)
    Sc0 = Sc_vec[2].coeff(eps, 0)
    dSc0 = dSc_schr[2].coeff(eps, 0)
    assert sp.simplify(dL[2].coeff(eps, 0)) == 0
    s_dot = ((dS[0] + sp.I * dS[1]).coeff(eps, 1) - dS0 * (sx + sp.I * sy)) / S
    sig_expr = (Sc_vec[0] + sp.I * Sc_vec[1]).coeff(eps, 1) / Sc0
    sig_dot = ((dSc_schr[0] + sp.I * dSc_schr[1]).coeff(eps, 1) - dSc0 * sig_expr) / Sc0
    lam_dot = (dL[0] + sp.I * dL[1]).coeff(eps, 1) / Ls

    # --- express through the complex tilts and their conjugates -----------------------
    s, sb, sg, sgb, lam, lamb = sp.symbols("s sbar sigma sigmabar lambda lambdabar")
    e1 = xs[0] + sp.I * ys[0]
    ratio = sp.simplify(sig_expr / e1)            # sigma = ratio * eps_1  (ratio is a real number)
    assert ratio.is_real and ratio != 0, "sigma must be proportional to eps_1"
    sub = {sx: (s + sb) / 2, sy: (s - sb) / (2 * sp.I), lx: (lam + lamb) / 2, ly: (lam - lamb) / (2 * sp.I),
           xs[0]: (sg + sgb) / (2 * ratio), ys[0]: (sg - sgb) / (2 * sp.I * ratio)}
    rows = [sp.expand(e.subs(sub)) for e in (s_dot, sig_dot, lam_dot)]
    M3 = sp.Matrix(3, 3, lambda i, j: sp.simplify(rows[i].coeff((s, sg, lam)[j], 1)))
    anti = sp.Matrix(3, 3, lambda i, j: sp.simplify(rows[i].coeff((sb, sgb, lamb)[j], 1)))
    rest = [sp.simplify(rows[i] - sum(M3[i, j] * (s, sg, lam)[j] + anti[i, j] * (sb, sgb, lamb)[j]
                                      for j in range(3))) for i in range(3)]
    assert all(x == 0 for x in rest), "tilt sector does not close on (s, sigma, lambda)"

    # --- internal amplitudes eps_k = psi_k/psi_0, k >= 2 --------------------------------
    internal, coupling = [], []
    for k in range(2, dim):
        ek = xs[k - 1] + sp.I * ys[k - 1]
        rate_expr = sp.expand(dpsi[k].coeff(eps, 1) - ek * dpsi[0].coeff(eps, 0))      # d eps_k / dt
        rate = sp.simplify(rate_expr.coeff(xs[k - 1], 1))
        internal.append(rate)
        coupling.append(sp.simplify(rate_expr - rate * ek))

    return {
        "M3": M3, "antiholo": anti, "sigma_over_eps1": ratio, "internal": internal,
        "internal_coupling": coupling, "dotSc_residual": dotSc_residual,
        "zeroth": (sp.simplify(dS0), sp.simplify(dSc0), sp.simplify(first_order(
            2 * N * (psi_dag * HI * psi)[0, 0]).coeff(eps, 0))),
        "symbols": {"E": E, "Gamma": G, "S": S, "Ls": Ls, "N": N, "kT": kT, "g": g, "l": l, "eta": eta},
    }


# =============================================================================
# 3.  closed form
# =============================================================================
def atilde_rate(sym=SYM):
    r"""``atil = i (1/T_lt - gamma_dS S) - (Gamma_a - Gamma_b1)``."""
    return sp.I * (sym.wlt - sym.g * sym.S) - (sym.Ga - sym.Gb)


def tilt_matrix(eta=-1, sym=SYM):
    r"""Closed form of ``M3``: ``d/dt (s, sigma, lam)^T = M3 (s, sigma, lam)^T``.

    With ``a = i/T_lt - (Gamma_a - Gamma_b1)`` and
    ``a_+ = i/T_lt + (Gamma_a + Gamma_b1)``, ``rho = S_c/S``, ``r = S_c/L_*``,
    and the orbital tilt ``ell = eta lam``:

        ds/dt     = -rho a_+ (sigma - s) + i eta gamma_dS L_* (s - ell)
        dsigma/dt =  a (sigma - s) - i (Omega_T - eta gamma_dS L_*) (sigma - ell)
        dell/dt   =  i eta r Omega_T (sigma - ell) - i gamma_dS [S (s - ell) + S_c (sigma - ell)]
    """
    S, Sc, Ls, wlt, Ga, Gb, OmT, g = sym.S, sym.Sc, sym.Ls, sym.wlt, sym.Ga, sym.Gb, sym.OmT, sym.g
    a = sp.I * wlt - (Ga - Gb)
    ap = sp.I * wlt + (Ga + Gb)
    rho, r = Sc / S, Sc / Ls
    # rows: coefficients of (s, sigma, ell)
    row_s = [rho * ap + sp.I * eta * g * Ls, -rho * ap, -sp.I * eta * g * Ls]
    row_sig = [-a, a - sp.I * (OmT - eta * g * Ls), sp.I * (OmT - eta * g * Ls)]
    row_ell = [-sp.I * g * S, sp.I * eta * r * OmT - sp.I * g * Sc, -sp.I * eta * r * OmT + sp.I * g * (S + Sc)]
    M_ell = sp.Matrix([row_s, row_sig, row_ell])
    # change of variable ell = eta lam (eta^2 = 1)
    T = sp.diag(1, 1, eta)
    return (T.inv() * M_ell * T).applyfunc(sp.expand)


def reduced_matrix(eta=-1, sym=SYM, strip_rotation=False):
    r"""2x2 matrix of the relative tilts ``u = sigma - s``, ``w = sigma - eta lam``.

    ``d/dt (u, w)^T = [i gamma_dS J_z + A] (u, w)^T`` with ``A`` as in the
    module docstring; ``strip_rotation=True`` returns ``A`` alone.
    """
    S, Sc, Ls, Ga, OmT, g = sym.S, sym.Sc, sym.Ls, sym.Ga, sym.OmT, sym.g
    at = atilde_rate(sym)
    rho, r = Sc / S, Sc / Ls
    A = sp.Matrix([[(1 + rho) * at + 2 * rho * Ga, -sp.I * OmT],
                   [at, -sp.I * OmT * (1 + eta * r)]])
    if strip_rotation:
        return A
    Jz = S + Sc + eta * Ls
    return A + sp.I * g * Jz * sp.eye(2)


def reduce_tilt_matrix(M3, eta=-1):
    """Change variables ``(s, sigma, lam) -> (s, u, w)`` in a 3x3 tilt matrix.

    Returns ``(M2, col_s, null)``: the 2x2 block acting on ``(u, w)``, the
    column of couplings of ``(u, w)`` to the absolute tilt ``s`` (it vanishes:
    a rigid tilt of the whole system is a symmetry) and ``M3 (1, 1, eta)^T``.
    """
    # (s, u, w) = P (s, sigma, lam),  u = sigma - s, w = sigma - eta lam
    P = sp.Matrix([[1, 0, 0], [-1, 1, 0], [0, 1, -eta]])
    Mn = (P * M3 * P.inv()).applyfunc(sp.simplify)
    null = (M3 * sp.Matrix([1, 1, eta])).applyfunc(sp.simplify)
    return Mn[1:, 1:], Mn[1:, 0], null


def char_poly(eta=-1, sym=SYM, on_threshold=True):
    r"""Characteristic polynomial ``P(p')`` of ``A`` (``p = i gamma_dS J_z + p'``).

    On the threshold (``Gamma_a = 0``, ``Gamma_b1 = -gamma``):

        P = p'^2 - [(1+rho) atil - i Omega_T (1+eta r)] p' - i Omega_T atil [eta r + rho (1 + eta r)]
    """
    A = reduced_matrix(eta, sym, strip_rotation=True)
    if on_threshold:
        A = A.subs({sym.Ga: 0, sym.Gb: -sym.gam})
    return sp.expand((sym.p * sp.eye(2) - A).det())


def char_poly_atil(eta=-1, sym=SYM):
    r"""``P(p')`` on the threshold with ``atil`` kept as a single symbol (``sp.Symbol('atil')``):

        P = p'^2 - [(1+rho) atil - i Omega_T (1 + eta r)] p' - i Omega_T atil K ,
        K = eta r + rho (1 + eta r) = eta S_c (S + S_c + eta L_*) / (S L_*) .
    """
    at = sp.Symbol("atil")
    rho, r = sym.Sc / sym.S, sym.Sc / sym.Ls
    K = eta * r + rho * (1 + eta * r)
    return sym.p**2 - ((1 + rho) * at - sp.I * sym.OmT * (1 + eta * r)) * sym.p - sp.I * sym.OmT * at * K


def mode_series(order=2, eta=-1, sym=SYM):
    r"""Expansion of the two eigenvalues of ``A`` (on the threshold) in powers of ``atil/Omega_T``.

    Returns ``(p_fast, p_slow)`` as polynomials of degree ``order`` in the
    symbol ``atil`` (``sp.Symbol('atil')``), with ``r = S_c/L_*`` and
    ``rho = S_c/S`` exact.  For ``eta = -1``:

        p_fast = i Omega_T (r-1) - atil/(r-1) + i atil^2 kappa_s/(Omega_T (r-1)^2) + ...
        p_slow = atil kappa_s - i atil^2 kappa_s/(Omega_T (r-1)^2) + ... ,
        kappa_s = rho + r/(r-1).

    The coefficients are obtained order by order from the characteristic
    polynomial :func:`char_poly_atil` (regular perturbation theory about the
    two roots ``-i Omega_T (1 + eta r)`` and ``0`` of the tide-only problem).
    """
    at = sp.Symbol("atil")
    r = sym.Sc / sym.Ls
    p = sym.p
    P = char_poly_atil(eta, sym)
    out = []
    for p0 in (-sp.I * sym.OmT * (1 + eta * r), sp.Integer(0)):
        coeffs = [p0]
        for n in range(1, order + 1):
            c = sp.Symbol("c_n")
            trial = sum(ck * at**k for k, ck in enumerate(coeffs)) + c * at**n
            eq = sp.expand(P.subs(p, trial)).coeff(at, n)
            coeffs.append(sp.simplify(sp.solve(eq, c)[0]))
        out.append(sum(sp.factor(ck) * at**k for k, ck in enumerate(coeffs)))
    return out[0], out[1]


# --- the paper's expressions, verbatim ---------------------------------------------
def T_flip_paper(S_c, L_star, T_abs):
    """eqn:T_flip:  ``T_flip = (S_c - L_*)/L_* T_abs``."""
    return (S_c - L_star) / L_star * T_abs


def T_align_paper(S, S_c, L_star, T_abs, sgn_mprime):
    """eqn:Talign-unlocked: ``T_align = [S_c/S + sgn(m') S_c/(L_* + sgn(m') S_c)]^-1 T_abs``."""
    return (S_c / S + sgn_mprime * S_c / (L_star + sgn_mprime * S_c)) ** -1 * T_abs


def varphi_dot_paper(S, S_c, L_star, J, T_lt, gamma_dS, sgn_mprime):
    """eqn:dotvarphi-unlocked with ``m' X M^2/alpha = sgn(m') S_c``:

    ``dvarphi/dt = J/(L_* + sgn(m') S_c) [gamma_dS L_* + sgn(m') S_c/(S T_lt)]``.
    """
    return J / (L_star + sgn_mprime * S_c) * (gamma_dS * L_star + sgn_mprime * S_c / (S * T_lt))


def T_flip_correction(S, S_c, L_star, T_lt, Omega_T, gamma_dS=0.0):
    r"""First relative correction to ``1/T_flip``:

    ``Re p_fast = (1/T_flip) [1 + delta + O(delta^2)]``,
    ``delta = 2 [rho + r/(r-1)] (1/T_lt - gamma_dS S) / (Omega_T (r-1))``.
    """
    rho, r = S_c / S, S_c / L_star
    return 2.0 * (rho + r / (r - 1.0)) * (1.0 / T_lt - gamma_dS * S) / (Omega_T * (r - 1.0))


# =============================================================================
# 4.  numbers
# =============================================================================
def parameters(system, M=1.0, S=None, X=None):
    """Parameters of the linear system at a state of a ``gravatom.master.MasterSystem``.

    ``M`` is the BH mass (units ``M_0 = 1``), ``S`` its spin (default: the
    threshold of the dominant state at ``alpha = mu M``) and ``X = M_c/M``
    (default ``X_0``).  Frequencies come from the system's spectrum object,
    ``C`` from the first-principles tidal matrix of ``gravatom.algebra``.
    """
    from gravatom.algebra import T_tidal, tidal_coefficients

    n, l, m = system.dominant
    if m != l:
        raise ValueError("the dominant state must have m = l")
    alpha = system.mu * M
    spec = system.spectrum
    if S is None:
        S = spec.threshold(n, l, l, alpha) * M * M
    at = S / (M * M)
    X = system.X0 if X is None else X
    C, C1, _ = tidal_coefficients(n, l)
    Ttid = T_tidal(alpha, M, system.M_star, system.a_orb, system.ecc)       # eqn:T_tidal
    wlt = float(spec.dE(n, l, l, l - 1, alpha, at)) / M                     # 1/T_lt (eqn:T_lt, definition)
    Ga = float(spec.Gamma(n, l, l, alpha, at)) / M
    Gb = float(spec.Gamma(n, l, l - 1, alpha, at)) / M
    Sc = l * X * M * M / alpha                                              # S_c = l M_c/mu
    return {"l": l, "alpha": alpha, "atilde": at, "M": M, "S": S, "Sc": Sc, "Ls": system.L_star,
            "wlt": wlt, "Ga": Ga, "Gb": Gb, "OmT": (2 * l - 1) * C / Ttid, "g": system.gamma_dS,
            "C": C, "C1": C1, "T_tidal": Ttid, "T_lt": 1.0 / wlt, "T_abs": 1.0 / abs(Gb),
            "rho": Sc / S, "r": Sc / system.L_star}


def reduced_matrix_num(par, eta=-1):
    """Numerical 2x2 matrix ``i gamma_dS J_z + A`` for a parameter dict of :func:`parameters`."""
    S, Sc, Ls, g = par["S"], par["Sc"], par["Ls"], par["g"]
    at = 1j * (par["wlt"] - g * S) - (par["Ga"] - par["Gb"])
    rho, r = Sc / S, Sc / Ls
    A = np.array([[(1 + rho) * at + 2 * rho * par["Ga"], -1j * par["OmT"]],
                  [at, -1j * par["OmT"] * (1 + eta * r)]])
    return A + 1j * g * (S + Sc + eta * Ls) * np.eye(2)


def modes(par, eta=-1):
    """Eigenmodes of the tilt sector.

    Returns a dict with the complex eigenvalues ``p_fast`` (cloud--orbit
    nutation; the one continuously connected to ``-i Omega_T (1 + eta r)``)
    and ``p_slow``, their right eigenvectors ``(u, w)`` normalised to
    ``w = 1`` (fast) and ``u = 1`` (slow), and the matrix.
    """
    A = reduced_matrix_num(par, eta)
    ev, V = np.linalg.eig(A)
    rot = par["g"] * (par["S"] + par["Sc"] + eta * par["Ls"])
    target = -par["OmT"] * (1 + eta * par["r"])
    i_f = int(np.argmin(np.abs(ev.imag - rot - target)))
    i_s = 1 - i_f
    return {"p_fast": ev[i_f], "p_slow": ev[i_s], "v_fast": V[:, i_f] / V[1, i_f], "v_slow": V[:, i_s] / V[0, i_s],
            "A": A, "rotation": rot}


def growth_rate(par, eta=-1):
    """Largest ``Re p`` of the tilt sector (exact eigenvalue of the 2x2 matrix)."""
    md = modes(par, eta)
    return max(md["p_fast"].real, md["p_slow"].real)


def resonance_band(par):
    r"""Interval of ``r = S_c/L_*`` in which the two tilt modes of the *conservative* problem collide.

    Without absorption the anti-aligned eigenfrequencies are real unless
    ``[(1+rho) wt - Omega_T (r-1)]^2 < 4 Omega_T wt`` with
    ``wt = 1/T_lt - gamma_dS S``: for ``wt > 0`` a band of dynamical
    (non-dissipative) instability of half-width ``2 sqrt(wt/Omega_T)`` around
    ``r = 1 + (1+rho) wt/Omega_T``, with growth rate up to ``sqrt(Omega_T wt)``.
    Returns ``(r_lo, r_hi, max_rate)`` or ``None`` if ``wt <= 0``.
    """
    wt = par["wlt"] - par["g"] * par["S"]
    if wt <= 0:
        return None
    c = 1 + (1 + par["rho"]) * wt / par["OmT"]
    h = 2 * math.sqrt(wt / par["OmT"])
    return c - h, c + h, math.sqrt(par["OmT"] * wt)


# --- widths of the orbit-aligned states (eqn:unlocked-widths) and the general-beta rate -----
def unlocked_widths(l, beta, Gammas):
    """eqn:unlocked-widths: ``Gamma'_{m'} = sum_m [d^l_{m m'}(beta)]^2 Gamma_m`` (arrays ordered ``m = l..-l``)."""
    from gravatom.algebra import wigner_d_l

    d = wigner_d_l(l, beta)
    return (d**2).T @ np.asarray(Gammas, dtype=float)


def flip_rate_general_beta(l, beta, Gammas, S_c, L_star):
    r"""Growth rate of the cloud--orbit nutation on the single-state solution at obliquity ``beta``.

    Leading order in ``T_tidal/T_lt``, for the cloud in ``|n l, m' = -l>``:

        1/T_flip(beta) = [Gamma'_{-l}(beta) - Gamma'_{-l+1}(beta)] L_*/(S_c - L_*) ,

    with the widths of eqn:unlocked-widths.  At ``beta = pi`` on the threshold
    it reduces to eqn:T_flip.
    """
    Gp = unlocked_widths(l, beta, Gammas)
    return (Gp[2 * l] - Gp[2 * l - 1]) * L_star / (S_c - L_star)


# =============================================================================
# 5.  numerical Jacobian of the repository's master equations
# =============================================================================
def equilibrium_state(system, eta=-1, rotation=None):
    """State vector (inertial formulation) of the collinear equilibrium of ``system``.

    The fixed axes are rotated by a generic rotation with respect to the
    equilibrium axis, so that no coordinate singularity of the Euler angles
    used inside ``rhs_inertial`` is met.
    """
    from gravatom.algebra import rotation_matrix

    if rotation is None:
        rotation = rotation_matrix("z", 0.3) @ rotation_matrix("y", 1.1) @ rotation_matrix("z", -0.7)
    c = np.zeros(system.N, dtype=complex)
    c[system.ia] = 1.0
    beta = math.pi if eta < 0 else 0.0
    return system.pack("inertial", c, 1.0, system.S0, beta, rotation=rotation)


def master_jacobian(system, eta=-1, h=2e-5):
    """Jacobian of ``system.rhs("inertial", y)`` at the collinear equilibrium.

    Central differences with one Richardson extrapolation (error ``O(h^4)``),
    literal numpy right-hand side with the exact spectrum.  The last entry of
    the state vector (the quadrature of ``cos beta``) is dropped.  Returns
    ``(J, residual)``, ``residual`` being the largest component of the
    right-hand side at the equilibrium relative to ``1/T_lt``.
    """
    y0 = equilibrium_state(system, eta)
    n = y0.size - 1
    N = system.N

    def f(y):
        return system.rhs("inertial", y, gauge=True, exact_spectrum=True)[:n]

    f0 = f(y0)
    Jm = np.zeros((n, n))
    for j in range(n):
        sc = 1.0 if j <= 2 * N else (system.S0 if j < 2 * N + 4 else system.L_star)
        def D(hh):
            yp, ym = y0.copy(), y0.copy()
            yp[j] += hh * sc
            ym[j] -= hh * sc
            return (f(yp) - f(ym)) / (2 * hh * sc)
        Jm[:, j] = (4 * D(h) - D(2 * h)) / 3
    par = parameters(system, 1.0, system.S0, system.X0)
    return Jm, float(np.max(np.abs(f0)) / abs(par["wlt"]))


def master_spectrum(system, eta=-1, h=2e-5):
    """Eigenvalues of :func:`master_jacobian`, classified.

    Returns a dict: ``tilt`` (the eigenvalues closest to ``p_fast`` and
    ``p_slow`` of :func:`modes`, with positive-frequency convention of the
    closed form), ``predicted`` (those two numbers), ``other`` (all remaining
    eigenvalues, sorted by decreasing modulus), ``residual``.
    """
    Jm, res = master_jacobian(system, eta, h)
    ev = list(np.linalg.eigvals(Jm))
    par = parameters(system, 1.0, system.S0, system.X0)
    md = modes(par, eta)
    found = []
    for target in (md["p_fast"], md["p_slow"]):
        # a real Jacobian contains each complex mode together with its conjugate
        i = int(np.argmin([abs(z - target) for z in ev]))
        found.append(ev.pop(i))
        j = int(np.argmin([abs(z - np.conj(target)) for z in ev]))
        ev.pop(j)
    ev.sort(key=lambda z: -abs(z))
    return {"tilt": found, "predicted": [md["p_fast"], md["p_slow"]], "other": ev, "residual": res, "par": par}


# =============================================================================
# demonstration
# =============================================================================
def _demo():
    np.set_printoptions(linewidth=140)
    print("=" * 78)
    print("Symbolic linearisation (l = 1, anti-aligned): d/dt (s, sigma, lambda)^T = M3 (s, sigma, lambda)^T")
    print("=" * 78)
    lin = operator_linearisation(1, -1)
    sp.pprint(lin["M3"])
    print("\ncoefficients of the complex conjugates (must vanish):", list(lin["antiholo"]))
    print("sigma / eps_1 =", lin["sigma_over_eps1"], "   internal rates:", lin["internal"])

    print("\nReduced 2x2 matrix A for (u, w) = (sigma - s, sigma + lambda), threshold, rotation stripped:")
    A = reduced_matrix(-1, strip_rotation=True).subs({SYM.Ga: 0, SYM.Gb: -SYM.gam})
    sp.pprint(A)
    pf, ps = mode_series(2, -1)
    print("\np_fast =", pf)
    print("p_slow =", ps)

    from gravatom.master import MasterSystem
    from gravatom.spectrum import Detweiler

    print("\n" + "=" * 78)
    print("Numerical Jacobian of gravatom.master (inertial formulation) vs the closed form")
    print("=" * 78)
    for (alpha0, X0, r, ratio, geo) in [(0.2, 0.05, 2.0, 5.0, True), (0.2, 0.05, 2.0, 5.0, False),
                                        (0.1, 0.02, 3.0, 20.0, True), (0.2, 0.05, 0.6, 5.0, False)]:
        sy = MasterSystem.from_ratios(alpha0, X0, -1.0, ratio, Sc0_over_Lstar=r, spectrum=Detweiler(),
                                      basis=[(2, 1, 1), (2, 1, 0), (2, 1, -1)], geodetic=geo)
        out = master_spectrum(sy)
        par = out["par"]
        print(f"\nalpha0={alpha0} X0={X0} S_c/L_*={par['r']:.3f} S_c/S={par['rho']:.3f} "
              f"T_lt/T_tidal={ratio} geodetic={geo}")
        for name, z, zp in zip(("fast", "slow"), out["tilt"], out["predicted"]):
            print(f"   {name}: Jacobian {z:.9e}   closed form {zp:.9e}   |diff|/|p| = {abs(z - zp) / abs(zp):.1e}")
        print(f"   eqn:T_flip rate 1/T_flip = {1.0 / T_flip_paper(par['Sc'], par['Ls'], par['T_abs']):.6e}"
              f"   first correction delta = {T_flip_correction(par['S'], par['Sc'], par['Ls'], par['T_lt'], par['OmT'], par['g']):+.4f}")
        print("   other eigenvalues:", ", ".join(f"{z:.3e}" for z in out["other"]))


if __name__ == "__main__":
    _demo()
