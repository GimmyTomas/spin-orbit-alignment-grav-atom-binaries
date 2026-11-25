#!/usr/bin/env python3
"""Sec. 3.6 of the paper: alignment timescale and consistency of the locked regime.

Verified here, starting from the reduced flow (eqn:dotX-reduced,
eqn:dotbeta-reduced, eqn:dotphi-locked, eqn:Omega-z-locked, all re-derived in
check_locked_elimination.py / check_locked_reduced.py) and the Sec. 2
definitions (eqn:T_tidal, eqn:T_lt, eqn:T-abs-explicit, eqn:orbital-definitions,
eqn:geodetic, eqn:threshold, eqn:Gamma_nlm):

    eqn:Omegaz-Tlt-expanded (both numerical coefficients and all exponents)
    eqn:T_align (near-alignment limits; what "(at small alpha)" discards;
                 the beta -> pi - beta, B -> -B statement)
    the formula for S_c/L_*
    eqn:T_align-small and 2 C_1^2/m_a = 81, 729
    a_Omega and C_3 ~ 2.6, 12
    eqn:T_align-strong and its two limits
    eqn:T-align-explicit (2.6e-3 yr, 0.37 yr and all scalings)
    T_prec
    the consistency conditions of the last paragraph (threshold drift,
    the footnote on |c_b1/c_a|, the transverse cloud spin)

Run:  python symbolic/check_locked_timescales.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                    # checklib, locked_common
sys.path.insert(0, os.path.dirname(HERE))   # gravatom

import sympy as sp

from checklib.verify import Checker
from checklib import units
import locked_common as lc


def red(e):
    """Reduce a rational expression: put it over a common denominator and expand the numerator
    (returns 0 iff the numerator vanishes identically; much faster than ``simplify``)."""
    if isinstance(e, sp.MatrixBase):
        return e.applyfunc(red)
    num, den = sp.fraction(sp.together(e))
    num = sp.expand(num)
    return sp.Integer(0) if num == 0 else num / den


ck = Checker("Sec. 3.6 -- alignment timescale (eqn:Omegaz-Tlt-expanded ... eqn:T-align-explicit)")

#: numbers printed in the paper that are compared against below (one place, for revisions of the text)
PRINTED = {
    "Omegaz_c1": "0.0417",          # Sec. 3.6, eqn:Omegaz-Tlt-expanded, first coefficient
    "Omegaz_c2": "3.75e-4",         # Sec. 3.6, eqn:Omegaz-Tlt-expanded, second coefficient
    "2C1^2/m_a 211": "81",          # eqn:T_align-small
    "2C1^2/m_a 322": "729",
    "C3 211": "2.6",                # below eqn:T_align-small (a_Omega)
    "C3 322": "12",
    "T_align 211 [yr]": "2.6e-3",   # eqn:T-align-explicit
    "T_align 322 [yr]": "0.37",
}

R = sp.Rational
m = sp.Symbol("m_a", positive=True)
al, M, a, q, X = sp.symbols("alpha M a q X", positive=True)
e = sp.Symbol("e", nonnegative=True)
beta = sp.Symbol("beta", real=True)
sb, cb = sp.sin(beta), sp.cos(beta)
S, Sc, Ls, Tlt, Ttid, Tabs = sp.symbols("S S_c L_star T_lt T_tidal T_abs", positive=True)
C1, C2 = sp.symbols("C_1 C_2", positive=True)
gdS = sp.Symbol("gamma_dS", nonnegative=True)
G_b1, G_b2 = sp.symbols("Gamma_b1 Gamma_b2", real=True)

STATES = {"211": (2, 1), "322": (3, 2)}
# eqn:tidal-coefficients (C_1 column) -- consistent with C_1 = C (2 l_a - 1) sqrt(l_a/2), C = 9
C1_TABLE = {"211": 9 / sp.sqrt(2), "322": sp.Integer(27)}
ck.true("premise: eqn:tidal-coefficients C_1 = 9/sqrt2 (|211>), 27 (|322>) = C (2 l_a - 1) sqrt(l_a/2) with C = 9",
        all(sp.simplify(C1_TABLE[k] - lc.tidal_C1(lc.TIDAL_C[STATES[k]], STATES[k][1])) == 0 for k in STATES))


def on_threshold(n, l):
    """S, S_c, T_lt, T_tidal, L_*, gamma_dS for the state |n l l> on its threshold."""
    at = lc.threshold_atilde(l, al)
    d = dict(S=at * M**2, Sc=l * X * M**2 / al, Tlt=lc.T_lt_explicit(n, l, al, M),
             Ttid=lc.T_tidal(al, a, e, q, X, M), Ls=lc.L_star(q, M, X, a, e), gdS=lc.gamma_dS(q, a, e))
    return d


ok = True
for key, (n, l) in STATES.items():
    ok &= sp.simplify(lc.T_lt_general(n, l, al, lc.threshold_atilde(l, al), M) - lc.T_lt_explicit(n, l, al, M)) == 0
ck.true("premise: eqn:T_lt second line = first line on eqn:threshold (|211>, |322>)", ok)

# ---------------------------------------------------------------------------
# A. eqn:Omegaz-Tlt-expanded
# ---------------------------------------------------------------------------
print("\n-- A. eqn:Omegaz-Tlt-expanded")
d = on_threshold(2, 1)
k211 = sp.sqrt(2) * C1_TABLE["211"]                         # sqrt(2/m_a) C_1 = 9
# eqn:Omegaz-Tlt-expanded, first line = T_lt x eqn:Omega-z-locked:
#   -sqrt(2/m_a) C_1 (T_lt/T_tidal) (S_c/L_*) cos(beta) + gamma_dS T_lt (S + S_c)
term1 = -k211 * (d["Tlt"] / d["Ttid"]) * (d["Sc"] / d["Ls"]) * cb
term2 = d["gdS"] * d["Tlt"] * (d["S"] + d["Sc"])
aM = a / M
exact1 = -27 * X * (1 + 4 * al**2) * sp.sqrt(1 + q) * cb / (al**11 * aM ** R(7, 2) * sp.sqrt(1 + X) * (1 - e**2) ** 2)
ck.sym("|211>, first term, exact: -27 X (1+4 alpha^2) sqrt(1+q) cos(beta) / [alpha^11 (a/M)^(7/2) sqrt(1+X) (1-e^2)^2]",
       sp.simplify(term1 / exact1 - 1), 0)
exact2 = (2 + 3 * q / 2) * 12 / (al**6 * aM**3 * (1 - e**2) ** R(3, 2)) * (1 + X + X / (4 * al**2))
ck.sym("|211>, second term, exact: (2 + 3q/2) 12 [1 + X + X/(4 alpha^2)] / [alpha^6 (a/M)^3 (1-e^2)^(3/2)]",
       sp.simplify(term2 / exact2 - 1), 0)
# paper's second line:
#   ~ -0.0417 X (0.2/alpha)^11 (10^3/(a/M))^(7/2) + 3.75e-4 (1 + m_a^2 X/(4 alpha^2)) (0.2/alpha)^6 (10^3/(a/M))^3
shape1 = X * (R(1, 5) / al) ** 11 * (1000 / aM) ** R(7, 2)
shape2 = (1 + X / (4 * al**2)) * (R(1, 5) / al) ** 6 * (1000 / aM) ** 3
drop = {q: 0, e: 0, beta: 0}
coef1 = sp.simplify((term1 / shape1).subs(drop))            # still contains (1+4 alpha^2)/sqrt(1+X)
ck.sym("   first term / [X (0.2/alpha)^11 (1e3 M/a)^(7/2)] at q -> 0, e = 0, cos(beta) = 1 equals "
       "-(27/(0.2^11 10^10.5)) (1+4 alpha^2)/sqrt(1+X): exponents 11 and 7/2 confirmed",
       sp.simplify(coef1 + 27 / (R(1, 5) ** 11 * sp.Integer(10) ** R(21, 2)) * (1 + 4 * al**2) / sp.sqrt(1 + X)), 0)
c1_num = 27 / (R(1, 5) ** 11 * sp.Integer(10) ** R(21, 2))
# independent route: the first term of Omega_z T_lt evaluated numerically from the definitions (eqn:T_lt on the
# threshold, eqn:T_tidal, S_c = m_a X M^2/alpha, eqn:orbital-definitions) at alpha = 0.2, a = 1e3 M, cos(beta) = 1 in
# the stated limits (q, X -> 0, e = 0), with the factor (1 + 4 alpha^2) of T_lt removed
tiny = R(1, 10**30)
pt = [(a, 1000 * M), (M, 1), (al, R(1, 5)), (q, tiny), (X, tiny), (e, 0), (beta, 0)]
c1_route = -(term1 / X).subs(pt) / (1 + 4 * R(1, 5) ** 2)
ck.num("eqn:Omegaz-Tlt-expanded, first coefficient from the definitions (alpha = 0.2, a = 1e3 M, q, X -> 0, e = 0, "
       "cos(beta) = 1, (1+4 alpha^2) dropped) = 27/(0.2^11 10^10.5) = 0.04169",
       sp.N(c1_route, 30), sp.N(c1_num, 30), rtol=1e-20)
ck.val("eqn:Omegaz-Tlt-expanded, first coefficient: 27/(0.2^11 10^10.5), i.e. dropping (1+4 alpha^2), sqrt(1+q), "
       "1/sqrt(1+X) and (1-e^2)^(-2) at cos(beta) = 1",
       c1_num, PRINTED["Omegaz_c1"],
       note=f"{float(c1_num * R(29, 25)):.4f} keeping (1+4 alpha^2) at alpha = 0.2")
coef2 = sp.simplify((term2 / shape2).subs(drop))
ck.sym("   second term / [(1 + m_a^2 X/(4 alpha^2)) (0.2/alpha)^6 (1e3 M/a)^3] at q -> 0, e = 0 equals "
       "(24/(0.2^6 10^9)) [1 + X + X/(4 alpha^2)]/[1 + X/(4 alpha^2)]: exponents 6 and 3 confirmed; "
       "the paper's bracket drops the '+X'",
       sp.simplify(coef2 - 24 / (R(1, 5) ** 6 * 10**9) * (1 + X + X / (4 * al**2)) / (1 + X / (4 * al**2))), 0)
ck.val("eqn:Omegaz-Tlt-expanded, second coefficient: 2 x 12/(0.2^6 10^9), i.e. dropping 3q/2, (1-e^2)^(-3/2) and the '+X'",
       24 / (R(1, 5) ** 6 * 10**9), PRINTED["Omegaz_c2"])
rc = M / al**2
ck.sym("   the geodetic term is exactly gamma_dS T_lt S = 24 (1 + 3q/4) (r_c/a)^3/(1-e^2)^(3/2) for |211>: "
       "negligible once a >> 2.9 r_c", sp.simplify(d["gdS"] * d["Tlt"] * d["S"] - 24 * (1 + 3 * q / 4) * (rc / a) ** 3 / (1 - e**2) ** R(3, 2)), 0)

# ---------------------------------------------------------------------------
# B. eqn:T_align: near-alignment limits of the reduced flow
# ---------------------------------------------------------------------------
print("\n-- B. eqn:T_align")
kk = sp.sqrt(2 / m) * C1 / Ttid


def Omega_z_locked(cosb, Lstar=Ls):
    """eqn:Omega-z-locked."""
    return -kk * (Sc / Lstar) * cosb + gdS * (S + Sc)


def bracket(cosb, sinb, Lstar=Ls):
    """[...] of eqn:dotX-reduced / eqn:dotbeta-reduced with eqn:Omega-z-locked."""
    Oz = Omega_z_locked(cosb, Lstar)
    return (C1**2 * G_b1 * sinb**2 * cosb**2 / (1 + Sc / S - Oz * Tlt) ** 2
            + C2**2 * G_b2 * sinb**4 / (2 * (1 - Oz * Tlt) ** 2))


def Xdot_reduced(cosb, sinb, Lstar=Ls):
    """eqn:dotX-reduced."""
    return (2 * X * (1 + X) * (m**2 + 4 * al**2) ** 2 / (m**3 * (m**2 - 4 * al**2))
            * (Tlt / Ttid) ** 2 * bracket(cosb, sinb, Lstar))


def betadot_reduced(cosb, sinb, Lstar=Ls):
    """eqn:dotbeta-reduced, second line."""
    return ((2 / m) * (Tlt / Ttid) ** 2 * ((cosb / sinb) / (1 + S / Sc) + Sc / (Lstar * sinb))
            * bracket(cosb, sinb, Lstar))


B = (S + Sc) / Ls                                           # backreaction parameter at the current state
Oz1 = Omega_z_locked(1)                                     # "Omega_z is evaluated at cos(beta) = 1"
# eqn:T_align:  T_depl = (m_a/(2 C_1^2)) (1 + S_c/S - Omega_z T_lt)^2 T_abs (T_tidal/T_lt)^2,
#               T_align = (1 + S/S_c)/(1 + B) T_depl
T_depl = (m / (2 * C1**2)) * (1 + Sc / S - Oz1 * Tlt) ** 2 * Tabs * (Ttid / Tlt) ** 2
T_align = (1 + S / Sc) / (1 + B) * T_depl
thr = {G_b1: -1 / Tabs}                                     # eqn:T_abs: T_abs = 1/|Gamma_b1| on the threshold
s_, c_ = sp.symbols("s c", positive=True)                   # sin(beta), cos(beta) as algebraic symbols
ratio_b2_b1 = sp.simplify((C2**2 * G_b2 * s_**4 / 2) / (C1**2 * G_b1 * s_**2 * c_**2))
ck.sym("close to alignment the b_1 term dominates the bracket: (b_2 term)/(b_1 term) = tan^2(beta) x "
       "[C_2^2 Gamma_b2 D_1^2/(2 C_1^2 Gamma_b1 D_2^2)] -> 0", sp.simplify(ratio_b2_b1 - (s_ / c_) ** 2 * C2**2 * G_b2 / (2 * C1**2 * G_b1)), 0)
lim_beta = sp.limit((betadot_reduced(cb, sb) / sb).subs(thr), beta, 0)
ck.sym("eqn:T_align: lim_{beta->0} (dbeta/dt)/sin(beta) = -1/T_align (exact; no small-alpha approximation needed)",
       sp.simplify(lim_beta + 1 / T_align), 0)
lim_X = sp.limit((Xdot_reduced(cb, sb) / (X * sb**2)).subs(thr), beta, 0)
kappa = (m**2 + 4 * al**2) ** 2 / (m**2 * (m**2 - 4 * al**2))            # eqn:kappa
ck.sym("eqn:T_align: lim_{beta->0} (dX/dt)/(X sin^2 beta) = -(1+X) kappa/T_depl, kappa = (m_a^2+4 alpha^2)^2/(m_a^2 (m_a^2-4 alpha^2))",
       sp.simplify(lim_X + (1 + X) * kappa / T_depl), 0)
ck.sym("   \"(at small alpha)\": kappa = 1 + 12 alpha^2/m_a^2 + O(alpha^4); dX/dt ~ -X sin^2(beta)/T_depl also drops (1+X)",
       sp.series(kappa, al, 0, 4).removeO() - (1 + 12 * al**2 / m**2), 0)
print("      discarded factor kappa: |211> alpha = 0.1: %.3f, alpha = 0.2: %.3f, alpha = 0.3: %.3f;  |322> alpha = 0.2: %.3f"
      % tuple(float(kappa.subs({m: mm, al: av})) for mm, av in ((1, R(1, 10)), (1, R(1, 5)), (1, R(3, 10)), (2, R(1, 5)))))

# beta -> pi - beta together with L_* -> -L_* (i.e. B -> -B) is a symmetry of the reduced flow
ck.sym("symmetry: eqn:dotX-reduced is invariant under beta -> pi - beta, L_* -> -L_* (gamma_dS fixed)",
       sp.simplify(Xdot_reduced(-c_, s_, -Ls) - Xdot_reduced(c_, s_, Ls)), 0)
ck.sym("symmetry: eqn:dotbeta-reduced changes sign, as d(pi - beta)/dt must",
       sp.simplify(betadot_reduced(-c_, s_, -Ls) + betadot_reduced(c_, s_, Ls)), 0)
dlt = sp.Symbol("delta", positive=True)                     # pi - beta
lim_anti = sp.limit((-betadot_reduced(sp.cos(sp.pi - dlt), sp.sin(sp.pi - dlt)) / sp.sin(dlt)).subs(thr), dlt, 0)
T_align_anti = T_align.subs(Ls, -Ls)
ck.sym("close to anti-alignment: d(pi-beta)/dt = -sin(pi-beta)/T_align[B -> -B], with Omega_z at cos(beta) = -1 "
       "(= the L_* -> -L_* image of its value at cos(beta) = +1)", sp.simplify(lim_anti + 1 / T_align_anti), 0)
ck.sym("   T_align[B -> -B] = (1+S/S_c)/(1-B) T_depl[...]: negative for B > 1, where beta = pi is repulsive "
       "(consistent with the separatrix cos(beta) + B = 0)",
       sp.simplify(T_align_anti - (1 + S / Sc) / (1 - B) * T_depl.subs(Ls, -Ls)), 0)

# ---------------------------------------------------------------------------
# C. S_c/L_*
# ---------------------------------------------------------------------------
print("\n-- C. S_c/L_*")
Sc_def = m * X * M**2 / al                                  # S_c = (m_a X/alpha) M^2  (Sec. 2.1)
# paper: S_c/L_* = m_a X sqrt(1+q)/(alpha q (1+X)^(3/2)) sqrt(M/(a (1-e^2)))
paper_ScL = m * X * sp.sqrt(1 + q) / (al * q * (1 + X) ** R(3, 2)) * sp.sqrt(M / (a * (1 - e**2)))
ck.sym("S_c/L_* (unnumbered, below eqn:T_align) from S_c = m_a X M^2/alpha and eqn:orbital-definitions "
       "(both sides positive; squares compared)",
       sp.simplify((Sc_def / lc.L_star(q, M, X, a, e)) ** 2 - paper_ScL**2), 0)
ck.sym("   tidal part of Omega_z T_lt in terms of B: sqrt(2/m_a) C_1 (T_lt/T_tidal) (S_c/L_*) = sqrt(2/m_a) C_1 (T_lt/T_tidal) B/(1+S/S_c)",
       sp.simplify(Sc / Ls - B / (1 + S / Sc)), 0)

# "S_c/S ~ O(1) ... typically the case": on the threshold S_c/S = X (m_a^2 + 4 alpha^2)/(4 alpha^2)
ScS_thr = (m * X * M**2 / al) / (lc.threshold_atilde(m, al) * M**2)
ck.sym("S_c/S on the threshold = X (m_a^2 + 4 alpha^2)/(4 alpha^2)", red(ScS_thr - X * (m**2 + 4 * al**2) / (4 * al**2)), 0)
X0max = lambda av: (1 / (2 * av) - 1) * (1 - 1 / sp.sqrt(1 + (2 * av) ** 2))       # eq:X_0_max, m_a = 1
print("      for the largest cloud of eq:X_0_max (m_a = 1): S_c/S = %.2f (alpha = 0.1), %.2f (alpha = 0.2)"
      % tuple(float(ScS_thr.subs({m: 1, al: av, X: X0max(av)})) for av in (R(1, 10), R(1, 5))))

# ---------------------------------------------------------------------------
# D. eqn:T_align-small
# ---------------------------------------------------------------------------
print("\n-- D. eqn:T_align-small")
# eqn:T_align-small: T_depl ~ (m_a/(2 C_1^2)) (1 + S_c/S)^2 T_abs (T_tidal/T_lt)^2,  T_align ~ (1 + S/S_c) T_depl
T_depl_small = (m / (2 * C1**2)) * (1 + Sc / S) ** 2 * Tabs * (Ttid / Tlt) ** 2
T_align_small = (1 + S / Sc) * T_depl_small
ck.sym("eqn:T_align-small: eqn:T_align with Omega_z T_lt -> 0 and B -> 0 (L_* -> oo at gamma_dS = 0)",
       sp.Matrix([sp.limit(T_depl.subs(gdS, 0), Ls, sp.oo) - T_depl_small,
                  sp.limit(T_align.subs(gdS, 0), Ls, sp.oo) - T_align_small]), sp.zeros(2, 1))
x_ = sp.Symbol("x", positive=True)                          # 1/L_*
ser = sp.series((T_align.subs(gdS, 0) / T_align_small).subs(Ls, 1 / x_), x_, 0, 2).removeO()
eps = Tlt / Ttid
ck.sym("   first neglected correction: T_align/T_align-small = 1 - B [1 - 2 sqrt(2/m_a) C_1 (T_lt/T_tidal) S_c S/(S+S_c)^2] + O(B^2)",
       sp.simplify(ser - (1 - (S + Sc) * x_ * (1 - 2 * sp.sqrt(2 / m) * C1 * eps * Sc * S / (S + Sc) ** 2))), 0)
for key, (n, l) in STATES.items():
    ck.val(f"2 C_1^2/m_a for |{key}>", 2 * C1_TABLE[key] ** 2 / l, PRINTED[f"2C1^2/m_a {key}"])

# ---------------------------------------------------------------------------
# E. a_Omega and C_3
# ---------------------------------------------------------------------------
print("\n-- E. a_Omega, C_3")
# definition: at a = a_Omega the first term of eqn:Omegaz-Tlt-expanded equals 1 + S_c/S at cos(beta) = 1
TltM = sp.Symbol("tlt", positive=True)                      # T_lt/M (independent of a)
sig = sp.Symbol("sigma", positive=True)                     # S_c/S
first_term = (sp.sqrt(2 / m) * C1 * (TltM * M) / lc.T_tidal(al, a, e, q, X, M)
              * (m * X * M**2 / al) / lc.L_star(q, M, X, a, e))
ck.sym("the first term of Omega_z T_lt scales as a^(-7/2): a d(ln)/da = -7/2", sp.simplify(a * sp.diff(sp.log(first_term), a) + R(7, 2)), 0)
y72 = sp.simplify(first_term * (a / M) ** R(7, 2) / (1 + sig))       # (a_Omega/M)^(7/2)
# paper: a_Omega/M ~ C_3 (X/(1+S_c/S))^(2/7) alpha^(-22/7) (1-e^2)^(-4/7),  C_3 = (sqrt(2 m_a) C_1 alpha^7 T_lt/M)^(2/7)
C3 = (sp.sqrt(2 * m) * C1 * al**7 * TltM) ** R(2, 7)
paper_aOm = C3 * (X / (1 + sig)) ** R(2, 7) * al ** R(-22, 7) * (1 - e**2) ** R(-4, 7)
ck.sym("a_Omega: exact (a_Omega/M)^(7/2) = [paper's a_Omega/M]^(7/2) x sqrt((1+q)/(1+X)); exponents 2/7, -22/7, -4/7 confirmed; "
       "the paper's '~' drops the factor [(1+q)/(1+X)]^(1/7) (q << 1, X << 1)",
       sp.simplify(y72**2 / paper_aOm**7 - (1 + q) / (1 + X)), 0)
for key, (n, l) in STATES.items():
    C3v = (sp.sqrt(2 * l) * C1_TABLE[key] * al**7 * lc.T_lt_explicit(n, l, al, 1)) ** R(2, 7)
    ck.val(f"C_3 for |{key}> (alpha -> 0; T_lt on the threshold)", sp.limit(C3v, al, 0), PRINTED[f"C3 {key}"])
    print("      C_3(|%s>) at alpha = 0.2: %.3f   [C_3 carries the factor (1 + (4/m_a^2) alpha^2)^(2/7) of T_lt]"
          % (key, float(C3v.subs(al, R(1, 5)))))

# ---------------------------------------------------------------------------
# F. eqn:T_align-strong
# ---------------------------------------------------------------------------
print("\n-- F. eqn:T_align-strong")
yy = sp.Symbol("y", positive=True)                          # (a/a_Omega)^(7/2)
# definition of a_Omega + a^(-7/2) scaling:  sqrt(2/m_a) C_1 (T_lt/T_tidal) (S_c/L_*) = (1 + S_c/S)/y
at_aOm = {Ttid: sp.sqrt(2 / m) * C1 * Tlt * (Sc / Ls) * yy / (1 + Sc / S)}
# eqn:T_align-strong: T_depl ~ (S_c/L_*)^2 [1 + (a/a_Omega)^(7/2)]^2 T_abs,  T_align ~ (L_*/S_c) T_depl
T_depl_strong = (Sc / Ls) ** 2 * (1 + yy) ** 2 * Tabs
ck.sym("eqn:T_align-strong, T_depl: exact identity once the geodetic term is neglected (no B >> 1 needed)",
       sp.simplify(T_depl.subs(gdS, 0).subs(at_aOm) - T_depl_strong), 0)
Bs = sp.Symbol("B", positive=True)
ratio_al = sp.simplify(((1 + S / Sc) / (1 + B)) / (Ls / Sc))
ck.sym("eqn:T_align-strong, T_align: (1+S/S_c)/(1+B) = (L_*/S_c) B/(1+B) -> L_*/S_c for B >> 1 (first correction -1/B)",
       sp.simplify(ratio_al - B / (1 + B)), 0)
T_align_strong = (Ls / Sc) * T_depl_strong
small_at = T_depl_small.subs(at_aOm)
ck.sym("a >> a_Omega: T_depl of eqn:T_align-strong -> T_depl of eqn:T_align-small",
       sp.limit(sp.simplify(T_depl_strong / small_at), yy, sp.oo), 1)
ck.sym("a >> a_Omega: T_align of eqn:T_align-strong = T_align of eqn:T_align-small / B",
       sp.limit(sp.simplify(T_align_strong / (T_align_small.subs(at_aOm) / B)), yy, sp.oo), 1)
ck.sym("a << a_Omega: T_depl -> (S_c/L_*)^2 T_abs and T_align -> (S_c/L_*) T_abs, independent of the tide",
       sp.Matrix([sp.limit(T_depl_strong, yy, 0) - (Sc / Ls) ** 2 * Tabs, sp.limit(T_align_strong, yy, 0) - (Sc / Ls) * Tabs]),
       sp.zeros(2, 1))

# ---------------------------------------------------------------------------
# G. eqn:T-align-explicit
# ---------------------------------------------------------------------------
print("\n-- G. eqn:T-align-explicit")
paper_shape = {
    # (alpha/0.2)^10 / (1 + 4 alpha^2)
    "211": (al / R(1, 5)) ** 10 / (1 + 4 * al**2),
    # (alpha/0.2)^6 (1 + alpha^2)/(1 - alpha^2 + alpha^4)
    "322": (al / R(1, 5)) ** 6 * (1 + al**2) / (1 - al**2 + al**4),
}
quoted = {k: PRINTED[f"T_align {k} [yr]"] for k in ("211", "322")}
for key, (n, l) in STATES.items():
    T_al = T_align_small.subs({m: l, C1: C1_TABLE[key], Tabs: lc.T_abs_explicit(n, l, al, M),
                               Ttid: lc.T_tidal(al, a, e, q, X, M), Tlt: lc.T_lt_explicit(n, l, al, M)})
    # eqn:T-align-explicit: (1-e^2)^3 (1+X)^(-2)/q^2 (1+S_c/S)^2 (1+S/S_c) (M/10 Msun) ((a/M)/1e3)^6 x {prefactor x shape}
    common = (1 - e**2) ** 3 * (1 + X) ** (-2) / q**2 * (1 + Sc / S) ** 2 * (1 + S / Sc) * (a / M / 1000) ** 6
    pref_M = sp.simplify(T_al / (M * common * paper_shape[key]))
    ck.true(f"eqn:T-align-explicit |{key}>: eqn:T_align-small with eqn:T_tidal, eqn:T_lt, eqn:T-abs-explicit has exactly the "
            f"printed dependence on e, X, q, S_c/S, a/M, alpha, M (prefactor {pref_M} M)", pref_M.is_number)
    ck.val(f"eqn:T-align-explicit |{key}> prefactor [yr] for M = 10 Msun", units.M_to_years(pref_M, 10), quoted[key])

# ---------------------------------------------------------------------------
# H. T_prec
# ---------------------------------------------------------------------------
print("\n-- H. T_prec")
Jm = sp.Symbol("J", positive=True)
# eqn:dotphi-locked, line 3
phidot = Jm * (gdS - sp.sqrt(2 / m) * (C1 / Ttid) * cb / ((1 + S / Sc) * Ls))
rate = -phidot.subs({gdS: 0, beta: 0, Jm: Ls + S + Sc})      # at alignment J = L_* + S + S_c
# paper: T_prec = (1 + S/S_c)/(1 + B) T_tidal/(sqrt(2/m_a) C_1)
paper_Tprec = (1 + S / Sc) / (1 + B) * Ttid / (sp.sqrt(2 / m) * C1)
ck.sym("T_prec = 1/|dphi/dt| from eqn:dotphi-locked at cos(beta) = 1 without the geodetic term (J = L_* + S + S_c)",
       sp.simplify(1 / rate - paper_Tprec), 0)
ck.sym("   negligible backreaction: 1/T_prec -> sqrt(2/m_a) C_1/((1+S/S_c) T_tidal) = tau_(*,y)/((S+S_c) sin beta) at beta -> 0 "
       "(tidal torque on the cloud, eqn:locked-tidal-torque); strong backreaction: enhanced by 1 + B",
       sp.simplify(sp.limit(1 / paper_Tprec, Ls, sp.oo) - sp.sqrt(2 / m) * (C1 / Ttid) * Sc / (S + Sc)), 0)

# ---------------------------------------------------------------------------
# I. consistency conditions (last paragraph of Sec. 3.6)
# ---------------------------------------------------------------------------
print("\n-- I. consistency conditions")
# (i) "the characteristic timescale of [the threshold-restoring] backreaction is (S/S_c) T_abs".
# Near the threshold only |a> matters: dM/dt = -2 M_c Gamma_a, dS/dt = -(2 M_c/mu) m_a Gamma_a (eqn:master-Mdot/Sdot).
# With eqn:Gamma_nlm, Gamma_a = F_a(alpha, atilde) y/M, y = m_a M Omega_+ - alpha (y = 0 on the threshold), so
#   dy/dt = (dy/datilde) d(atilde)/dt + (dy/dalpha) d(alpha)/dt = -y/T_relax,
#   1/T_relax = (2 X F_a/M) [ (m_a/alpha - 2 atilde) dy/datilde - alpha ].
at = sp.Symbol("atilde", positive=True)
ss = sp.Symbol("s", positive=True)                          # sqrt(1 - atilde^2)
y_fun = m * at / (2 * (1 + sp.sqrt(1 - at**2))) - al
dy_dat = sp.diff(y_fun, at).subs(sp.sqrt(1 - at**2), ss)
ck.sym("d(m_a M Omega_+)/d(atilde) = m_a/(2 s (1+s)), s = sqrt(1 - atilde^2)",
       red(dy_dat.subs(at**2, 1 - ss**2) - m / (2 * ss * (1 + ss))).subs(at, sp.sqrt(1 - ss**2)), 0)
Gam_a_dot = sp.symbols("Gamma_a", real=True)
# kinematics: atilde = S/M^2, alpha = mu M
Xs, mu_ = sp.symbols("X mu", positive=True)
Mdot_a = -2 * (Xs * M) * Gam_a_dot
Sdot_a = -(2 * Xs * M / mu_) * m * Gam_a_dot
atdot = sp.simplify((Sdot_a / M**2 - 2 * at * Mdot_a / M).subs(mu_, al / M))
ck.sym("d(atilde)/dt = -2 X Gamma_a (m_a/alpha - 2 atilde),  d(alpha)/dt = -2 alpha X Gamma_a  (dominant state only)",
       sp.Matrix([sp.simplify(atdot + 2 * Xs * Gam_a_dot * (m / al - 2 * at)),
                  sp.simplify((mu_ * Mdot_a).subs(mu_, al / M) + 2 * al * Xs * Gam_a_dot)]), sp.zeros(2, 1))
br_gen = ((m / al - 2 * at) * (m / (2 * ss * (1 + ss))) - al).subs({at: lc.threshold_atilde(m, al), ss: lc.threshold_root(m, al)})
ck.sym("on the threshold [(m_a/alpha - 2 atilde) dy/datilde - alpha] = m_a^2/(4 alpha) > 0: 1/T_relax = X F_a m_a^2/(2 alpha M) > 0, "
       "the threshold is an attractor (\"this is a stable configuration\")", red(br_gen - m**2 / (4 * al)), 0)
for key, (n, l) in STATES.items():
    at_l, root_l = lc.threshold_atilde(l, al), lc.threshold_root(l, al)
    # F_a: eqn:Gamma_nlm (E ~ mu) with the factor M (m Omega_+ - mu) = y stripped, on the threshold
    rp = 1 + root_l
    pref = (sp.Integer(2) ** (4 * l + 2) * sp.factorial(n + l) / (sp.Integer(n) ** (2 * l + 4) * sp.factorial(n - l - 1))
            * (sp.factorial(l) / (sp.factorial(2 * l) * sp.factorial(2 * l + 1))) ** 2)
    g_a = sp.prod([k**2 * (1 - at_l**2) + (at_l * l - 2 * rp * al) ** 2 for k in range(1, l + 1)])
    Fa = pref * rp * al ** (4 * l + 5) * g_a                  # M Gamma_a = F_a y
    dyda = (l / (2 * ss * (1 + ss))).subs(ss, root_l)
    inv_T_relax = 2 * Xs * Fa * ((l / al - 2 * at_l) * dyda - al)           # in units of 1/M
    Gb1 = lc.Gamma_detweiler(n, l, l - 1, al, at_l, 1, root=root_l)         # M Gamma_b1 on the threshold
    ck.sym(f"|{key}>: M |Gamma_b1| on the threshold = M/T_abs of eqn:T-abs-explicit", sp.simplify(-Gb1 - 1 / lc.T_abs_explicit(n, l, al, 1)), 0)
    S_over_Sc = al * at_l / (l * Xs)
    ratio = sp.factor(sp.simplify(S_over_Sc * (1 / (-Gb1)) * inv_T_relax))  # (S/S_c) T_abs / T_relax
    ck.sym(f"|{key}>: threshold-restoring time T_relax = (S/S_c) T_abs/(2 m_a) x [1 + O(alpha^2)]: "
           f"(S/S_c) T_abs/T_relax -> 2 m_a = {2 * l} as alpha -> 0", sp.limit(ratio, al, 0), 2 * l)
    print(f"      (S/S_c) T_abs/T_relax for |{key}> = {ratio};  at alpha = 0.1: {float(ratio.subs(al, R(1, 10))):.3f}, "
          f"alpha = 0.2: {float(ratio.subs(al, R(1, 5))):.3f}")
    if key == "211":
        ck.sym("|211>: closed form (S/S_c) T_abs/T_relax = 2 (1-4 alpha^2)^2/(1+4 alpha^2)^3",
               sp.simplify(ratio - 2 * (1 - 4 * al**2) ** 2 / (1 + 4 * al**2) ** 3), 0)

# (ii) T_depl >> (S/S_c) T_abs  <=>  (T_lt/T_tidal)^2 << (m_a/(2 C_1^2)) (S_c/S) (1 + S_c/S - Omega_z T_lt)^2
Oz = sp.Symbol("Omega_z", real=True)
T_depl_gen = (m / (2 * C1**2)) * (1 + Sc / S - Oz * Tlt) ** 2 * Tabs * (Ttid / Tlt) ** 2
ck.sym("threshold-drift condition: T_depl/[(S/S_c) T_abs] = (m_a/(2 C_1^2)) (S_c/S)(1+S_c/S-Omega_z T_lt)^2 (T_tidal/T_lt)^2; "
       ">> 1 for S_c/S ~ 1 when T_lt << T_tidal, and -> 0 as S_c -> 0 (near exhaustion)",
       sp.simplify(T_depl_gen / ((S / Sc) * Tabs) - (m / (2 * C1**2)) * (Sc / S) * (1 + Sc / S - Oz * Tlt) ** 2 * (Ttid / Tlt) ** 2), 0)
print("      for S_c/S = 1, Omega_z = 0 the condition reads T_lt/T_tidal << %.3f (|211>), %.3f (|322>)"
      % (float(sp.sqrt(4 / R(81))), float(sp.sqrt(4 / R(729)))))

# (iii) footnote: |c_b1/c_a| << 1 for a << a_Omega only requires S_c >> L_*
ep = sp.Symbol("epsilon", positive=True)                    # T_lt/T_tidal
kq = sp.sqrt(2 / m) * C1
r1 = -ep * C1 * sb * cb / (1 + Sc / S + kq * ep * (Sc / Ls) * cb)        # eqn:locked-populations with eqn:Omega-z-locked, gamma_dS = 0
ck.sym("footnote: for sqrt(2/m_a) C_1 (T_lt/T_tidal) S_c/L_* >> 1 + S_c/S (a << a_Omega), c_b1/c_a -> -sqrt(m_a/2) (L_*/S_c) sin(beta), "
       "independent of T_lt/T_tidal (cos(beta) > 0)", sp.simplify(sp.limit(r1, ep, sp.oo) + sp.sqrt(m / 2) * (Ls / Sc) * sb), 0)
cpole = sp.solve(sp.denom(sp.together(r1)), cb)
ck.sym("   caveat: on retrograde orbits the same denominator vanishes at cos(beta) = -(1+S_c/S) L_*/(sqrt(2/m_a) C_1 (T_lt/T_tidal) S_c) "
       "= -(a/a_Omega)^(7/2), which lies in the physical range for a < a_Omega",
       sp.simplify(cpole[0] + (1 + Sc / S) * Ls / (kq * ep * Sc)), 0)
r2 = -(ep / 2) * C2 * sb**2 / (1 + kq * ep * (Sc / Ls) * cb)                # c_b2/c_a, same assumptions
cpole2 = sp.solve(sp.denom(sp.together(r2)), cb)
ck.sym("   caveat: the c_b2 denominator 1 - Omega_z T_lt vanishes at cos(beta) = -L_*/(sqrt(2/m_a) C_1 (T_lt/T_tidal) S_c) "
       "= -(a/a_Omega)^(7/2)/(1+S_c/S)", sp.simplify(cpole2[0] + Ls / (kq * ep * Sc)), 0)
# what happens there: the exact self-consistent quasi-steady state of the (2,1) triplet (full eqn:Omega-z, all
# pairs; no widths) at the point where the leading-order denominator vanishes
qs = lc.QuasiSteady(1, order=1)
sgv, cv, sv = R(7, 10), -R(3, 5), R(4, 5)
rho_pole = -(1 + sgv) / (9 * cv)                 # eqn:Omega-z-locked x T_lt = -C rho cos(beta) = 1 + S_c/S
fold = lambda ee: ee * 9 * sv**2 * cv**2 / (2 * ((1 + sgv) * sv**2 - cv**2))
ee = R(1, 10**8)
vals = {qs.C: 9, qs.sigma: sgv, qs.cb: cv, qs.sb: sv, qs.rho: rho_pole, qs.g: 0, qs.f_tau: 1, qs.eps: ee,
        qs.gam[0]: 0, qs.gam[1]: 0}
roots = [qs.solve_exact(vals, guess=[sgn * float(sp.sqrt(fold(ee))), float(ee) * 2.8])[0] for sgn in (1, -1)]
ck.num("   at that point the exact state stays finite but is enhanced from O(T_lt/T_tidal) to O((T_lt/T_tidal)^(1/2)), on two "
       "branches: (c_b1/c_a)^2 -> (T_lt/T_tidal) C sin^2 cos^2/(2 [(1+S_c/S) sin^2 - cos^2])   (numerically exact, "
       "T_lt/T_tidal = 1e-8, S_c/S = 0.7, cos(beta) = -0.6; geometric mean of the two branches)",
       abs(roots[0].real * roots[1].real), float(fold(ee)), rtol=1e-5)
ck.true("   the two exact branches are real with opposite signs of c_b1/c_a: the perturbative branch of eqn:locked-populations "
        "(which changes sign through infinity) is not continued smoothly across this point",
        roots[0].real > 0 > roots[1].real and abs(roots[0].imag) < 1e-30 and abs(roots[1].imag) < 1e-30, kind="NUM ")
y_half = R(1, 2) ** R(7, 2)                                 # (a/a_Omega)^(7/2) at a = a_Omega/2
ck.note("footnote in Sec. 3.6 (\"|c_b1/c_a| << 1, which for a << a_Omega only requires S_c >> L_*\") and the denominators "
        "of eqn:locked-populations",
        "for cos(beta) > 0 only: on retrograde orbits 1 + S_c/S - Omega_z T_lt and 1 - Omega_z T_lt vanish at "
        "cos(beta) = -(a/a_Omega)^(7/2) and -(a/a_Omega)^(7/2)/(1+S_c/S), inside [-1, 0] whenever a < a_Omega "
        f"(a = a_Omega/2, S_c/S = 1: cos(beta) = {-float(y_half):.3f} and {-float(y_half) / 2:.3f}); there the exact "
        "quasi-steady state stays finite but |c_b1/c_a| = O((T_lt/T_tidal)^(1/2)) (checked above), so "
        "eqn:locked-populations, eqn:dotX-reduced and eqn:dotbeta-reduced do not hold across these points")

# (iv) equatorial component of the cloud spin
Mc0, mu = sp.symbols("M_c0 mu", positive=True)
zr = sp.Symbol("Re_z", real=True)                           # Re(c_a^* c_b1)
Lx_ab1 = sp.sqrt(m / 2)                                     # eqn:Lx-Ly-ab1
Scx = (Mc0 / mu) * 2 * Lx_ab1 * zr                          # eqn:cloud-observables, pair (a, b_1)
absca2 = Sc * mu / (m * Mc0)                                # S_c = m_a M_c0 |c_a|^2/mu
r1_gen = -ep * C1 * sb * cb / (1 + Sc / S - Oz * Tlt)       # eqn:locked-populations
zi = sp.Symbol("Im_z", real=True)                           # Im(c_a^* c_b1)
zc = zr + sp.I * zi
Ly_ab1 = -sp.I * sp.sqrt(m / 2)                             # eqn:Lx-Ly-ab1
Scx_full = (Mc0 / mu) * (Lx_ab1 * zc + sp.conjugate(Lx_ab1 * zc))      # eqn:cloud-observables, pair (a, b_1)
Scy_full = (Mc0 / mu) * (Ly_ab1 * zc + sp.conjugate(Ly_ab1 * zc))
ck.sym("Sec. 3.6: S_c^perp = (2 M_c0/mu) (L_x)_{a b1} c_a^* c_b1 as printed is S_cx + i S_cy of eqn:cloud-observables "
       "for the pair (a, b_1); with eqn:locked-populations (c_a^* c_b1 real) it is S_cx",
       sp.Matrix([sp.expand(Scx_full + sp.I * Scy_full - 2 * (Mc0 / mu) * Lx_ab1 * zc),
                  sp.expand(Scx_full - Scx), sp.expand(Scy_full.subs(zi, 0))]), sp.zeros(3, 1))
ck.sym("S_c^perp = S_cx = 2 (M_c0/mu) (L_x)_{a b1} Re(c_a^* c_b1) = -sqrt(2/m_a) C_1 (T_lt/T_tidal) S_c sin(beta) cos(beta)/(1+S_c/S-Omega_z T_lt) "
       "~ (T_lt/T_tidal) S_c",
       sp.simplify(Scx.subs(zr, absca2 * r1_gen) + sp.sqrt(2 / m) * C1 * ep * Sc * sb * cb / (1 + Sc / S - Oz * Tlt)), 0)
# size for the locked alignment run of Sec. 5 (Table 1: alpha_0 = 0.2, X_0 = 0.08, cos(beta_0) = 0.85,
# T_lt/T_tidal = 0.02; BH on eqn:threshold; Omega_z T_lt = O(B_0) = O(0.04) neglected)
a5, X5, c5, e5 = R(1, 5), R(2, 25), R(17, 20), R(1, 50)
ScS5 = (X5 / a5) / lc.threshold_atilde(1, a5)
perp5 = -9 * e5 * sp.sqrt(1 - c5**2) * c5 / (1 + ScS5)       # S_cx/S_c, sqrt(2/m_a) C_1 = 9
ck.true("Sec. 3.6: \"S_c^perp ~ (T_lt/T_tidal) S_c\": |S_cx/S_c| = sqrt(2/m_a) C_1 |sin(beta) cos(beta)|/(1+S_c/S) "
        "(T_lt/T_tidal) is of order T_lt/T_tidal at the start of the locked alignment run of Table 1",
        0.5 * e5 < abs(perp5) < 10 * e5, kind="NUM ",
        note=f"S_cx/S_c = {float(perp5):.3f} = {float(perp5 / e5):.2f} T_lt/T_tidal; the prefactor 2 M_c0/mu = "
             f"2 S_c0/m_a = {float(2 * X5 / a5):.1f} M_0^2 there")

raise SystemExit(ck.summary())
