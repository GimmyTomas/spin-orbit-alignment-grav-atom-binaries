#!/usr/bin/env python3
"""Sec. 3.5 of the paper: final state of the locked regime from conservation laws.

Verified here, starting from mass conservation (eqn:dotalpha-reduced), the
threshold (eqn:threshold), S = atilde M^2, S_c = m_a X M^2/alpha, the conserved
J and L_* and eqn:cosbeta-reduced:

    eqn:J-locked-initial and the expression of S_0 + S_c,0
    the triangle-inequality argument and which bound can be reached
    eqn:critical-condition
    eqn:spin-alignment, eqn:spin-anti-alignment and their limits
    eqn:Xf-locked (quadratic, choice of the root)
    eqn:betaf-locked and "cos(beta_f) = +-1 recovers the alignment conditions"
    eq:X_0_max (derivation, small-alpha limit, the values 0.078 and 0.107,
                cross-check with Eq. (2.18) of Hui et al. 2022)
    eqn:backreaction-parameter and the statements made about Fig. 2

Run:  python symbolic/check_locked_final_state.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                    # checklib, locked_common
sys.path.insert(0, os.path.dirname(HERE))   # gravatom

import sympy as sp

from checklib.verify import Checker
import locked_common as lc


def red(e):
    """Reduce a rational expression: put it over a common denominator and expand the numerator
    (returns 0 iff the numerator vanishes identically; much faster than ``simplify``)."""
    if isinstance(e, sp.MatrixBase):
        return e.applyfunc(red)
    num, den = sp.fraction(sp.together(e))
    num = sp.expand(num)
    return sp.Integer(0) if num == 0 else num / den

ck = Checker("Sec. 3.5 -- final state of the locked regime (eqn:J-locked-initial ... eq:X_0_max)")

#: numbers printed in the paper that are compared against below (one place, for revisions of the text)
PRINTED = {
    "X0max_alpha0.1": "0.078",      # caption of fig:final-state, eq:X_0_max
    "X0max_alpha0.2": "0.107",      # caption of fig:final-state, eq:X_0_max
}

m, al0, M0, X0, X, L = sp.symbols("m_a alpha_0 M_0 X_0 X L_star", positive=True)
b0 = sp.Symbol("beta_0", real=True)
c0 = sp.Symbol("cosbeta_0", real=True)
mu = al0 / M0

# S + S_c along the reduced trajectory: mass conservation + threshold
u = (1 + X0) / (1 + X)                      # M/M_0 = alpha/alpha_0   (eqn:dotalpha-reduced)
M_X, al_X = M0 * u, al0 * u
S_X = lc.threshold_atilde(m, al_X) * M_X**2             # S = atilde M^2 on eqn:threshold
Sc_X = m * X * M_X**2 / al_X                            # S_c = m_a X M^2/alpha
G_X = S_X + Sc_X

# ---------------------------------------------------------------------------
# A. eqn:J-locked-initial and S_0 + S_c,0
# ---------------------------------------------------------------------------
print("\n-- A. eqn:J-locked-initial")
G0 = sp.Symbol("G_0", positive=True)        # S_0 + S_c,0
Shat = sp.Matrix([0, 0, 1])
Lhat = sp.Matrix([sp.sin(b0), 0, sp.cos(b0)])           # eqn:axes
Jvec = L * Lhat + G0 * Shat
# eqn:J-locked-initial: sqrt(L_*^2 + (S_0+S_c0)^2 + 2 L_* (S_0+S_c0) cos(beta_0))
ck.sym("eqn:J-locked-initial: |L_* + S_0 + S_c,0|^2 with locked S_0 + S_c,0 along S_hat",
       sp.simplify(Jvec.dot(Jvec) - (L**2 + G0**2 + 2 * L * G0 * sp.cos(b0))), 0)
ck.sym("S_c,0 = m_a M_c,0/mu = m_a X_0 M_0^2/alpha_0", red(m * (X0 * M0) / mu - Sc_X.subs(X, X0)), 0)
# paper: S_0 + S_c,0 = (m_a M_0^2/alpha_0) (X_0 + 4 alpha_0^2/(m_a^2 + 4 alpha_0^2))
paper_G0 = (m * M0**2 / al0) * (X0 + 4 * al0**2 / (m**2 + 4 * al0**2))
ck.sym("S_0 + S_c,0 (unnumbered equation below eqn:J-locked-initial), BH on the threshold",
       red(G_X.subs(X, X0) - paper_G0), 0)

# ---------------------------------------------------------------------------
# B. triangle inequality, and which bound S + S_c can reach
# ---------------------------------------------------------------------------
print("\n-- B. triangle inequality")
J2 = L**2 + G0**2 + 2 * L * G0 * c0
ck.sym("J^2 - (S_0+S_c0 - L_*)^2 = 2 L_* (S_0+S_c0)(1 + cos beta_0) >= 0   [=> S_0+S_c0 < J + L_* and S_0+S_c0 > L_* - J]",
       sp.expand(J2 - (G0 - L) ** 2 - 2 * L * G0 * (1 + c0)), 0)
ck.sym("(S_0+S_c0 + L_*)^2 - J^2 = 2 L_* (S_0+S_c0)(1 - cos beta_0) >= 0   [=> S_0+S_c0 > J - L_*]; strict unless sin(beta_0) = 0",
       sp.expand((G0 + L) ** 2 - J2 - 2 * L * G0 * (1 - c0)), 0)
Gm = sp.Symbol("G", positive=True)          # current S + S_c
J2_cur = lambda cb: L**2 + Gm**2 + 2 * L * Gm * cb
ck.sym("collinear, aligned (beta = 0): J = L_* + (S+S_c), i.e. S+S_c = J - L_* (lower bound, needs J > L_*)",
       sp.expand(J2_cur(1) - (L + Gm) ** 2), 0)
ck.sym("collinear, anti-aligned (beta = pi): J = |L_* - (S+S_c)|, i.e. S+S_c = L_* - J (lower bound, J < L_*) "
       "or S+S_c = J + L_* (upper bound)", sp.expand(J2_cur(-1) - (L - Gm) ** 2), 0)
dG = sp.diff(G_X, X)
ck.sym("S+S_c decreases monotonically as the cloud depletes: d(S+S_c)/dX = m_a^2 (m_a^2-4 alpha^2)/(m_a^2+4 alpha^2)^2 "
       "S_c/(X(1+X)) > 0 for alpha < m_a/2, so only the lower bound |J - L_*| can be reached",
       red(dG - m**2 * (m**2 - 4 * al_X**2) / (m**2 + 4 * al_X**2) ** 2 * Sc_X / (X * (1 + X))), 0)

# ---------------------------------------------------------------------------
# C. eqn:critical-condition
# ---------------------------------------------------------------------------
print("\n-- C. eqn:critical-condition")
# eqn:critical-condition: 4 m_a alpha_0 M_0^2 (1+X_0)^3 / (m_a^2 + 4 alpha_0^2 (1+X_0)^2)
paper_Sx = 4 * m * al0 * M0**2 * (1 + X0) ** 3 / (m**2 + 4 * al0**2 * (1 + X0) ** 2)
ck.sym("eqn:critical-condition: (S+S_c)|_{X=0} along the reduced trajectory", red(G_X.subs(X, 0) - paper_Sx), 0)
Mf = M0 * (1 + X0)
ck.sym("   = threshold spin atilde M^2 at the BH mass M_0 (1+X_0)",
       red(lc.threshold_atilde(m, mu * Mf) * Mf**2 - paper_Sx), 0)

# ---------------------------------------------------------------------------
# D. eqn:spin-alignment, eqn:spin-anti-alignment
# ---------------------------------------------------------------------------
print("\n-- D. eqn:spin-alignment, eqn:spin-anti-alignment")
Sx = sp.Symbol("S_x", positive=True)        # S|_{X=0}
# eqn:spin-alignment:       cos(beta_0) >  S_x/G_0 - (G_0^2 - S_x^2)/(2 L_* G_0)
# eqn:spin-anti-alignment:  cos(beta_0) < -S_x/G_0 - (G_0^2 - S_x^2)/(2 L_* G_0)
R_al = Sx / G0 - (G0**2 - Sx**2) / (2 * L * G0)
R_an = -Sx / G0 - (G0**2 - Sx**2) / (2 * L * G0)
ck.sym("eqn:spin-alignment: J > L_* and S_x < J - L_*  <=>  J^2 - (L_* + S_x)^2 = 2 L_* G_0 [cos(beta_0) - RHS] > 0",
       red(J2 - (L + Sx) ** 2 - 2 * L * G0 * (c0 - R_al)), 0)
ck.sym("eqn:spin-anti-alignment: J < L_* and S_x < L_* - J  <=>  (L_* - S_x)^2 - J^2 = 2 L_* G_0 [RHS - cos(beta_0)] > 0 "
       "(together with L_* > S_x)", red((L - Sx) ** 2 - J2 - 2 * L * G0 * (R_an - c0)), 0)
ck.sym("   RHS(anti) + 1 = (G_0 - S_x)(2 L_* - G_0 - S_x)/(2 L_* G_0): anti-alignment exists iff L_* > (G_0+S_x)/2, "
       "which implies the extra condition L_* > S_x (no spurious solutions)",
       red(R_an + 1 - (G0 - Sx) * (2 * L - G0 - Sx) / (2 * L * G0)), 0)
ck.sym("   RHS(align) + 1 = (G_0 + S_x)(2 L_* - G_0 + S_x)/(2 L_* G_0): every beta_0 aligns iff L_* < (G_0 - S_x)/2",
       red(R_al + 1 - (G0 + Sx) * (2 * L - G0 + Sx) / (2 * L * G0)), 0)
ck.sym("   1 - RHS(align) = (G_0 - S_x)(2 L_* + G_0 + S_x)/(2 L_* G_0) > 0: the aligned region is never empty",
       red(1 - R_al - (G0 - Sx) * (2 * L + G0 + Sx) / (2 * L * G0)), 0)
ck.sym("large L_*: the two conditions become |cos(beta_0)| > S_x/(S_0+S_c0)",
       sp.Matrix([sp.limit(R_al, L, sp.oo) - Sx / G0, sp.limit(R_an, L, sp.oo) + Sx / G0]), sp.zeros(2, 1))
ck.true("small L_* (G_0 > S_x): RHS(align) -> -oo, all initial obliquities lead to alignment",
        sp.limit(R_al.subs({G0: 2, Sx: 1}), L, 0, "+") == -sp.oo and sp.limit(R_an.subs({G0: 2, Sx: 1}), L, 0, "+") == -sp.oo)

# ---------------------------------------------------------------------------
# E. eqn:Xf-locked
# ---------------------------------------------------------------------------
print("\n-- E. eqn:Xf-locked")
Dl = sp.Symbol("Delta", positive=True)      # |J - L_*|
us = sp.Symbol("u", positive=True)          # (1+X_0)/(1+X_f) = alpha_f/alpha_0
A = 1 + X0 - al0 * Dl / (m * M0**2)
G_u = G_X.subs(X, (1 + X0) / us - 1)
quad = 4 * A * al0**2 * us**2 - m**2 * us + A * m**2
ck.sym("S_f + S_c,f = |J - L_*| on the threshold with mass conservation is the quadratic "
       "4 A alpha_0^2 u^2 - m_a^2 u + A m_a^2 = 0,  u = (1+X_0)/(1+X_f),  A = 1 + X_0 - alpha_0 |J-L_*|/(m_a M_0^2)",
       red((G_u - Dl) * (al0 / (m * M0**2)) * (m**2 + 4 * al0**2 * us**2) - quad), 0)
R = sp.sqrt(1 - 16 * al0**2 / m**2 * A**2)
u_minus = m**2 * (1 - R) / (8 * A * al0**2)
u_plus = m**2 * (1 + R) / (8 * A * al0**2)
ck.sym("roots of the quadratic: u_(-+) = m_a^2 [1 -+ sqrt(1 - 16 alpha_0^2 A^2/m_a^2)]/(8 A alpha_0^2)",
       sp.Matrix([sp.simplify(quad.subs(us, u_minus)), sp.simplify(quad.subs(us, u_plus))]), sp.zeros(2, 1))


def paper_Xf(A_, root):
    """eqn:Xf-locked:  (1+X_0)/(2A) [1 + sqrt(1 - 16 alpha_0^2 A^2/m_a^2)] - 1,
    with A = 1 + X_0 - alpha_0 |J - L_*|/(m_a M_0^2)."""
    return (1 + X0) / (2 * A_) * (1 + root) - 1


ck.sym("eqn:Xf-locked = (1+X_0)/u_- - 1, the root with the smaller final alpha",
       sp.simplify((1 + X0) / u_minus - 1 - paper_Xf(A, R)), 0)
ck.sym("root choice (i): u_+ u_- = m_a^2/(4 alpha_0^2), i.e. alpha_f,+ alpha_f,- = m_a^2/4: exactly one root has "
       "alpha_f < m_a/2, where eqn:threshold is the superradiant threshold", sp.simplify(u_plus * u_minus - m**2 / (4 * al0**2)), 0)
# round trip: take any final state on the physical branch (alpha_f = alpha_0 u < m_a/2), compute
# |J - L_*| = S_f + S_c,f, and feed it to the paper's formula
Xf = sp.Symbol("X_f", positive=True)
uf = (1 + X0) / (1 + Xf)
alf = al0 * uf
A_f = red(1 + X0 - al0 * G_X.subs(X, Xf) / (m * M0**2))
rad = 1 - 16 * al0**2 / m**2 * A_f**2
root_f = (m**2 - 4 * alf**2) / (m**2 + 4 * alf**2)        # positive for alpha_f < m_a/2
ck.sym("   radicand of eqn:Xf-locked at Delta = S_f + S_c,f: 1 - 16 alpha_0^2 A^2/m_a^2 = [(m_a^2-4 alpha_f^2)/(m_a^2+4 alpha_f^2)]^2",
       red(rad - root_f**2), 0)
ck.sym("root choice (ii): eqn:Xf-locked returns X_f for every final state with alpha_f < m_a/2 (round trip)",
       red(paper_Xf(A_f, root_f) - Xf), 0)
ck.sym("   the other root would instead return (1+X_f) 4 alpha_f^2/m_a^2 - 1",
       red(((1 + X0) / (2 * A_f) * (1 - root_f) - 1) - ((1 + Xf) * 4 * alf**2 / m**2 - 1)), 0)
ck.sym("   special cases: |J-L_*| = S_0+S_c,0 gives X_f = X_0 (no evolution); |J-L_*| = S|_{X=0} gives X_f = 0",
       sp.Matrix([red(paper_Xf(A_f, root_f).subs(Xf, X0) - X0),
                  sp.limit(paper_Xf(A_f, root_f), Xf, 0)]), sp.zeros(2, 1))

# consistency with eqn:cosbeta-reduced: at S + S_c = |J - L_*| the obliquity is 0 or pi
Jsym = sp.Symbol("J", positive=True)
c0_of_J = (Jsym**2 - L**2 - G0**2) / (2 * L * G0)             # eqn:J-locked-initial solved for cos(beta_0)
for sgn, lab in ((1, "J > L_*: S+S_c = J - L_*  =>  cos(beta_f) = +1"), (-1, "J < L_*: S+S_c = L_* - J  =>  cos(beta_f) = -1")):
    Gf = sgn * (Jsym - L)
    cosf = (G0 * c0_of_J + (G0**2 - Gf**2) / (2 * L)) / Gf     # eqn:cosbeta-reduced
    ck.sym("eqn:cosbeta-reduced evaluated at the end point, " + lab, red(cosf - sgn), 0)

# ---------------------------------------------------------------------------
# F. eqn:betaf-locked
# ---------------------------------------------------------------------------
print("\n-- F. eqn:betaf-locked")
# eqn:cosbeta-reduced at X = 0, where S + S_c = S|_{X=0}
cosbf = (paper_G0 * c0 + (paper_G0**2 - paper_Sx**2) / (2 * L)) / paper_Sx
# eqn:betaf-locked:
#  (m_a^2+4 alpha_0^2 (1+X_0)^2)/(4 alpha_0^2 (1+X_0)^3) (X_0 + 4 alpha_0^2/(m_a^2+4 alpha_0^2))
#     x [cos(beta_0) + m_a M_0^2/(2 alpha_0 L_*) (X_0 + 4 alpha_0^2/(m_a^2+4 alpha_0^2))]
#  - 2 m_a alpha_0 M_0^2 (1+X_0)^3/(L_* [m_a^2 + 4 alpha_0^2 (1+X_0)^2])
Y = X0 + 4 * al0**2 / (m**2 + 4 * al0**2)
paper_cosbf = ((m**2 + 4 * al0**2 * (1 + X0) ** 2) / (4 * al0**2 * (1 + X0) ** 3) * Y
               * (c0 + m * M0**2 / (2 * al0 * L) * Y)
               - 2 * m * al0 * M0**2 * (1 + X0) ** 3 / (L * (m**2 + 4 * al0**2 * (1 + X0) ** 2)))
ck.sym("eqn:betaf-locked: eqn:cosbeta-reduced at X = 0", red(cosbf - paper_cosbf), 0)
cosbf_g = (G0 * c0 + (G0**2 - Sx**2) / (2 * L)) / Sx
s_p = sp.solve(sp.Eq(cosbf_g, 1), c0)[0]
s_m = sp.solve(sp.Eq(cosbf_g, -1), c0)[0]
ck.sym("cos(beta_f) = +1 reproduces the boundary of eqn:spin-alignment", red(s_p - R_al), 0)
ck.sym("cos(beta_f) = -1 reproduces the boundary of eqn:spin-anti-alignment", red(s_m - R_an), 0)

# ---------------------------------------------------------------------------
# G. eq:X_0_max
# ---------------------------------------------------------------------------
print("\n-- G. eq:X_0_max")
# Cloud grown in isolation from a BH of mass M_i and spin atilde_i up to the threshold:
#   M_i = M_0 (1 + X_0),   atilde_i M_i^2 = S_0 + S_c,0 = atilde_thr(alpha_0) M_0^2 + m_a X_0 M_0^2/alpha_0
ati = sp.Symbol("atilde_i", positive=True)
growth = ati * (1 + X0) ** 2 - (lc.threshold_atilde(m, al0) + m * X0 / al0)
x = sp.Symbol("x", positive=True)           # 2 alpha_0/m_a
q_ext = sp.expand(growth.subs(ati, 1))
ck.sym("extremal initial BH: X_0^2 + (2 - m_a/alpha_0) X_0 + 1 - 4 m_a alpha_0/(m_a^2+4 alpha_0^2) = 0",
       red(q_ext - (X0**2 + (2 - m / al0) * X0 + 1 - 4 * m * al0 / (m**2 + 4 * al0**2))), 0)
# eq:X_0_max: (m_a/(2 alpha_0) - 1) (1 - 1/sqrt(1 + (2 alpha_0/m_a)^2))
paper_X0max = (m / (2 * al0) - 1) * (1 - 1 / sp.sqrt(1 + (2 * al0 / m) ** 2))
other_root = (m / (2 * al0) - 1) * (1 + 1 / sp.sqrt(1 + (2 * al0 / m) ** 2))
ck.sym("eq:X_0_max is a root of the quadratic (mass + angular momentum conservation, extremal BH -> threshold)",
       sp.simplify(q_ext.subs(X0, paper_X0max)), 0)
ck.sym("   the other root is (m_a/(2 alpha_0) - 1)(1 + 1/sqrt(1+(2 alpha_0/m_a)^2))", sp.simplify(q_ext.subs(X0, other_root)), 0)
# root choice: the initial BH must itself be superradiant, alpha_i = alpha_0 (1+X_0) < m_a/2
xs = {al0: m * x / 2}
ck.sym("   root choice: alpha_i = alpha_0 (1+X_0) < m_a/2 requires X_0 < m_a/(2 alpha_0) - 1: "
       "eq:X_0_max/(m_a/(2 alpha_0) - 1) = 1 - 1/sqrt(1+x^2) < 1 while the other root gives 1 + 1/sqrt(1+x^2) > 1",
       sp.Matrix([sp.simplify((paper_X0max / (m / (2 * al0) - 1)).subs(xs) - (1 - 1 / sp.sqrt(1 + x**2))),
                  sp.simplify((other_root / (m / (2 * al0) - 1)).subs(xs) - (1 + 1 / sp.sqrt(1 + x**2)))]), sp.zeros(2, 1))
# "at most": X_0 grows with the initial spin
dX0 = sp.idiff(growth, X0, ati)
ck.sym("   X_0 increases with the initial spin: dX_0/d(atilde_i) = (1+X_0)^2/(m_a/alpha_0 - 2 (1+X_0) atilde_i) > 0 "
       "for alpha_i atilde_i < m_a/2, so the extremal BH gives the maximum",
       red(dX0 - (1 + X0) ** 2 / (m / al0 - 2 * (1 + X0) * ati)), 0)
ser = sp.series(paper_X0max.subs(xs), x, 0, 3).removeO()
ck.sym("small alpha_0/m_a: eq:X_0_max -> alpha_0/m_a [next term: -2 (alpha_0/m_a)^2]", sp.expand(ser - (x / 2 - x**2 / 2)), 0)
ck.val("caption of fig:final-state: X_0,max for alpha_0 = 0.1, m_a = 1",
       paper_X0max.subs({m: 1, al0: sp.Rational(1, 10)}).evalf(30), PRINTED["X0max_alpha0.1"])
ck.val("caption of fig:final-state: X_0,max for alpha_0 = 0.2, m_a = 1",
       paper_X0max.subs({m: 1, al0: sp.Rational(1, 5)}).evalf(30), PRINTED["X0max_alpha0.2"])
# Footnote: Eq. (2.18) of Hui et al. 2022 (arXiv:2208.06408; r_s = 2 M, a = atilde M, primes = final state):
#   mu r_s'/m = [1 - sqrt(1 - 4 P^2)]/(2 P),   a'/r_s' = P,   P = (mu r_s/m)(1 - mu a/m).
# For an extremal initial BH, a = r_s/2 = M_i and mu M_i/m = (x/2)(1 + X_0) with x = mu r_s'/m = 2 alpha_0/m.
yi = (x / 2) * (1 + paper_X0max.subs(xs))                 # mu M_i/m_a implied by eq:X_0_max
P = (2 * yi) * (1 - yi)
ck.sym("Hui et al. (2.18), extremal initial BH, with M_i/M_0 = 1 + X_0 from eq:X_0_max: P = x/(1+x^2), x = 2 alpha_0/m_a",
       sp.simplify(P - x / (1 + x**2)), 0)
P_ = x / (1 + x**2)
root_h = (1 - x**2) / (1 + x**2)                          # sqrt(1 - 4P^2) for x < 1
ck.sym("   1 - 4 P^2 = [(1-x^2)/(1+x^2)]^2 and Hui's first relation returns mu r_s'/m = x; the second is the threshold "
       "a'/r_s' = atilde_thr/2",
       sp.Matrix([red(1 - 4 * P_**2 - root_h**2), red((1 - root_h) / (2 * P_) - x),
                  red(P_ - lc.threshold_atilde(m, m * x / 2) / 2)]), sp.zeros(3, 1))

# ---------------------------------------------------------------------------
# H. eqn:backreaction-parameter and the statements about Fig. 2
# ---------------------------------------------------------------------------
print("\n-- H. eqn:backreaction-parameter")
B0, s = sp.symbols("B_0 s", positive=True)                # B_0 = (S_0+S_c0)/L_*,  s = S|_{X=0}/(S_0+S_c0) < 1
toB = {L: G0 / B0, Sx: s * G0}
ck.sym("in terms of B_0 = (S_0+S_c0)/L_*: alignment for cos(beta_0) > s - (B_0/2)(1-s^2), anti-alignment for "
       "cos(beta_0) < -s - (B_0/2)(1-s^2),  s = S|_{X=0}/(S_0+S_c0)",
       sp.Matrix([red(R_al.subs(toB) - (s - B0 * (1 - s**2) / 2)), red(R_an.subs(toB) - (-s - B0 * (1 - s**2) / 2))]),
       sp.zeros(2, 1))
cosbf_B = cosbf_g.subs(toB)
ck.sym("B_0 = 0: outcomes symmetric under cos(beta_0) -> -cos(beta_0): boundaries +-s, and cos(beta_f) = cos(beta_0)/s is odd",
       sp.Matrix([sp.limit(R_al.subs(toB) + R_an.subs(toB), B0, 0), sp.limit(cosbf_B, B0, 0) - c0 / s]), sp.zeros(2, 1))
# numbers for the published Fig. 2 panels (alpha_0 = 0.1, m_a = 1), at X_0 = 0.05
s_num = float((paper_Sx / paper_G0).subs({m: 1, al0: sp.Rational(1, 10), X0: sp.Rational(1, 20), M0: 1}))
ck.note("Sec. 3.5 (B_0 = 0): \"the outcomes are symmetric with respect to beta_0 = 0\"",
        "the symmetry verified above is cos(beta_0) -> -cos(beta_0), i.e. about beta_0 = pi/2 (the boundaries are "
        f"cos(beta_0) = +-S|_(X=0)/(S_0+S_c0) = +-{s_num:.3f} at alpha_0 = 0.1, X_0 = 0.05); "
        "beta_0 -> -beta_0 leaves every function of cos(beta_0) unchanged")
Jm = sp.sqrt(L**2 + G0**2 + 2 * L * G0 * c0)
ck.sym("B_0 = 0 (L_* -> oo): J - L_* -> (S_0+S_c0) cos(beta_0), so |J - L_*| and X_f depend on |cos(beta_0)| only",
       sp.limit(Jm - L, L, sp.oo) - G0 * c0, 0)
ck.sym("B_0 -> oo (L_* -> 0): |J - L_*| -> S_0+S_c0, hence X_f -> X_0: alignment at no cost in cloud mass",
       sp.limit(Jm - L, L, 0) - G0, 0)
ck.sym("increasing B_0 at fixed alpha_0, X_0 lowers both boundaries at the same rate -(1-s^2)/2: the aligned region "
       "grows, the anti-aligned one shrinks",
       sp.Matrix([sp.diff(R_al.subs(toB), B0) + (1 - s**2) / 2, sp.diff(R_an.subs(toB), B0) + (1 - s**2) / 2]), sp.zeros(2, 1))
ck.sym("   width of the exhaustion band in cos(beta_0) = 2 s, independent of B_0, as long as anti-alignment exists "
       "(B_0 < 2/(1+s)); it shrinks only for 2/(1+s) < B_0 < 2/(1-s) and vanishes beyond",
       sp.Matrix([red(R_al.subs(toB) - R_an.subs(toB) - 2 * s),
                  red(R_an.subs(toB).subs(B0, 2 / (1 + s)) + 1),
                  red(R_al.subs(toB).subs(B0, 2 / (1 - s)) + 1)]), sp.zeros(3, 1))
ck.note("Sec. 3.5: \"increasing B_0 ... enlarges the region of spin alignment, reducing the portions ... corresponding to "
        "spin anti-alignment and cloud exhaustion\"",
        f"the exhaustion band in cos(beta_0) keeps the width 2 S|_(X=0)/(S_0+S_c0) while anti-alignment exists "
        f"(B_0 < 2/(1+s)) and only moves down by (B_0/2)(1-s^2); at alpha_0 = 0.1, X_0 = 0.05 (s = {s_num:.3f}): "
        f"width {2 * s_num:.3f} for every B_0 < {2 / (1 + s_num):.2f} (the published panels B_0 = 0 and 1 have the "
        f"same width, shifted by {0.5 * (1 - s_num ** 2):.3f}); it narrows only for {2 / (1 + s_num):.2f} < B_0 < "
        f"{2 / (1 - s_num):.2f}.  Alignment grows at the expense of anti-alignment")
# smaller alpha_0 at fixed B_0, X_0: s = S|_{X=0}/(S_0+S_c0) decreases
y = sp.Symbol("y", positive=True)                         # 4 alpha_0^2/m_a^2
s_expr = (paper_Sx / paper_G0).subs(al0, m * sp.sqrt(y) / 2)
dlns = sp.simplify(sp.diff(sp.log(s_expr), y))
uu = 1 + X0
ck.sym("s = S|_{X=0}/(S_0+S_c0) grows with alpha_0: d ln s/dy = X_0 (1 + 2y - y^2 (1+X_0))/[y (X_0 + y(1+X_0))(1+y)(1+y(1+X_0)^2)], "
       "y = 4 alpha_0^2/m_a^2; positive on the threshold branch y (1+X_0)^2 < 1",
       red(dlns - X0 * (1 + 2 * y - y**2 * uu) / (y * (X0 + y * uu) * (1 + y) * (1 + y * uu**2))), 0)
ck.true("   1 + 2y - y^2 (1+X_0) > 1 + 2y - y/(1+X_0) > 0 when y (1+X_0)^2 < 1: a smaller alpha_0 gives a narrower exhaustion band",
        sp.simplify((1 + 2 * y - y**2 * uu) - (1 + 2 * y - y / uu) - y * (1 - y * uu**2) / uu) == 0)

raise SystemExit(ck.summary())
