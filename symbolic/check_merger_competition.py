#!/usr/bin/env python3
r"""Sec. 6 (sec:alignment-merger) -- timescale competition: alignment vs GW inspiral.

Every analytical statement of Sec. 6 and of the caption of fig:alignment-merger
is re-derived from more primitive ingredients and compared with the paper as
printed:

  A. primitive ingredients (|211>, e = 0):
       * eqn:T_merger from the quadrupole formula (Peters), and the footnote
         a/|a-dot| = 4 T_merger;
       * the threshold eqn:threshold from m Omega_+ = mu;
       * T_lt from the hyperfine term of eqn:E_nlm, T_abs from eqn:Gamma_nlm of
         |210> (both on the threshold, E -> mu);
       * the tidal constants C = 9, C_1 = 9/sqrt2 (2 C_1^2/m_a = 81) from the
         hydrogenic <r^2> and angular integrals plus the L-algebra of
         eqn:Vbar-L*; eqn:T_align from the beta -> 0 limit of eqn:dotbeta-reduced.
  B. eqn:ratio-locked-merger      (from eqn:T_align-small)
  C. eqn:ratio-unlocked-merger    (from eqn:Talign-unlocked, small backreaction)
  D. the crossover T_lt/T_tidal = (1+S_c/S)^{3/2}/(sqrt(2/m_a) C_1) and
     eqn:ratio-crossover-merger (0.035, 10/3, (1+q)/q^{1/3})
  E. eqn:ratio-strong-merger, a_Omega, C_3, the a^{5/2}/a^{-9/2} scalings, the
     exact minimiser, eqn:ratio-strong-min (0.40, 9/7, -2/7, 22/7)
  F. the worked example (alpha = 0.05, M = 1e5 Msun, X = 0.01, q = 1e-5): 3e9 yr, 1e11 yr
  G. caption formulae of fig:alignment-merger (dashed, dotted, dash-dotted lines,
     gray region; read-offs of the published figure), and the footnote on the most
     energetic unlocked state (eqn:unlocked-frequencies)
  H. "T_align << T_merger for any alpha <~ 0.2" (q = 1, X = 0.01, threshold BH)
  M. mutation tests of the key checks.

The paper's "\simeq" relations drop O(X) and O(q) factors; each such relation is
checked as an exact identity  derived / printed = (dropped factor),  plus the
statement that the dropped factor -> 1 in the stated limit.

Run:  python symbolic/check_merger_competition.py      (exit code 0 iff no [FAIL])
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                    # for checklib
sys.path.insert(0, os.path.dirname(HERE))   # for gravatom

import math

import mpmath as mp
import sympy as sp
from scipy.optimize import brentq, minimize_scalar

from checklib.verify import Checker, is_zero, numeric_zero
from checklib import qm, units

ck = Checker("Sec. 6 -- alignment vs GW inspiral (eqn:T_merger ... eqn:ratio-strong-min, fig:alignment-merger)")

#: numbers printed in the paper that are compared against below (one place, for revisions of the text)
PRINTED = {
    "crossover prefactor": "0.035",     # eqn:ratio-crossover-merger
    "C3 211": "2.6",                    # Sec. 3.6, below eqn:T_align-small
    "C3 322": "12",
    "strong-min prefactor": "0.40",     # eqn:ratio-strong-min
    "example T_align [yr]": "3e9",      # Sec. 6
    "example T_merger [yr]": "1e11",    # Sec. 6
    "a_hyperfine prefactor": "3.8e3",   # eqn:a-hyperfine
}

# ----------------------------------------------------------------------------
# symbols
# ----------------------------------------------------------------------------
al, X, q, a, M = sp.symbols("alpha X q a M", positive=True)
sig = sp.Symbol("sigma", positive=True)          # S_c/S, kept independent as in the paper
lam = sp.Symbol("lambda", positive=True)         # S_c/L_*
x = sp.Symbol("x", positive=True)                # T_lt/T_tidal
ma, C1s = sp.symbols("m_a C_1", positive=True)   # generic m_a, C_1
Tabs_s = sp.Symbol("T_abs", positive=True)
mu = al / M
RANGES = {al: (0.01, 0.45), X: (0.001, 0.2), q: (1e-4, 2), a: (50, 1e5), M: (0.5, 3),
          sig: (0.01, 30), lam: (0.01, 100), x: (1e-3, 10), ma: (1, 3), C1s: (1, 30)}


def sym(label, lhs, rhs, note=""):
    return ck.sym(label, lhs, rhs, note=note, ranges=RANGES)


def P(e):
    """Aggressive power simplification for positive symbols."""
    return sp.simplify(sp.powsimp(sp.expand_power_base(sp.powdenest(e, force=True), force=True), force=True))


def info(msg):
    print("        " + msg)


# ============================================================================
# A. Primitive ingredients
# ============================================================================
print("\n--- A. primitive ingredients ---")

# A1. Peters' merger time from the quadrupole formula ------------------------
t = sp.Symbol("t", real=True)
m1, m2, A_ = sp.symbols("m1 m2 A", positive=True)
w_orb = sp.sqrt((m1 + m2) / A_**3)                    # Kepler
mu_r = m1 * m2 / (m1 + m2)
pos = [A_ * sp.cos(w_orb * t), A_ * sp.sin(w_orb * t), 0]
Qij = sp.Matrix(3, 3, lambda i, j: mu_r * (pos[i] * pos[j] - sp.KroneckerDelta(i, j) * A_**2 / 3))
Q3 = Qij.diff(t, 3)
P_gw = sp.simplify(sp.trigsimp(sum(Q3[i, j]**2 for i in range(3) for j in range(3)) / 5))   # G = c = 1
E_orb = -m1 * m2 / (2 * A_)
Adot = sp.simplify(-P_gw / sp.diff(E_orb, A_))                 # dA/dt from dE/dt = -P
ck.true("quadrupole luminosity of a circular binary is time independent", sp.diff(P_gw, t) == 0)
sym("P_GW = (32/5) mu_r^2 a^4 Omega^6 (quadrupole formula, circular orbit)", P_gw,
    sp.Rational(32, 5) * mu_r**2 * A_**4 * w_orb**6)
a0 = sp.Symbol("a0", positive=True)
T_merge_generic = sp.integrate(1 / (-Adot), (A_, 0, a0))
mass_sub = {m1: M * (1 + X), m2: q * M * (1 + X)}               # M + M_c and M_* = q(M + M_c)
T_merger = T_merge_generic.subs(mass_sub).subs(a0, a)
# eqn:T_merger (paper, as printed; M + M_c = M(1+X))
T_merger_paper = 5 * a**4 / (256 * q * (1 + q) * (M * (1 + X))**3)
sym("eqn:T_merger: Peters merger time, masses M+M_c and M_* = q(M+M_c), e = 0", T_merger, T_merger_paper)
a_over_adot = (A_ / (-Adot)).subs(mass_sub).subs(A_, a)
sym("eqn:T_merger footnote: a/|a-dot| = 4 T_merger", a_over_adot / T_merger_paper, 4)

# A2. superradiant threshold eqn:threshold from m Omega_+ = mu ---------------
mm = sp.Symbol("m", positive=True)
at_m = 4 * mm * al / (mm**2 + 4 * al**2)            # eqn:threshold
w_m = (mm**2 - 4 * al**2) / (mm**2 + 4 * al**2)    # positive root sqrt(1 - at^2) for 2 alpha < m
sym("eqn:threshold: sqrt(1-atilde^2) = (m^2-4alpha^2)/(m^2+4alpha^2) (squared)", w_m**2, 1 - at_m**2)
rp = M * (1 + w_m)
sym("eqn:threshold solves m Omega_+ = mu (Omega_+ = atilde/(2 r_+))", mm * at_m / (2 * rp), mu)

at = at_m.subs(mm, 1)            # |211> threshold spin
w1 = w_m.subs(mm, 1)

# A3. T_lt from the hyperfine term of eqn:E_nlm -------------------------------
def hyperfine_split(n, l, atil):
    """E_{nlm} - E_{nl,m-1} from the last term of eqn:E_nlm."""
    return mu * 2 * atil * al**5 / (n**3 * l * (l + sp.Rational(1, 2)) * (l + 1))


T_lt = sp.simplify(1 / hyperfine_split(2, 1, at))
sym("eqn:T_lt |211> on threshold = 3M(1+4alpha^2)/alpha^7", T_lt, 3 * M * (1 + 4 * al**2) / al**7)
T_lt322 = sp.simplify(1 / hyperfine_split(3, 2, at_m.subs(mm, 2)))
sym("eqn:T_lt |322> on threshold = 405M(1+alpha^2)/(4alpha^7)", T_lt322, 405 * M * (1 + al**2) / (4 * al**7))

# A4. T_abs from eqn:Gamma_nlm (|b_1> = |210>, threshold of |211>, E -> mu) --
def Gamma_det(n, l, m, atil, wroot):
    rplus = M * (1 + wroot)
    Om = atil / (2 * rplus)
    E = mu
    g = sp.Mul(*[k**2 * (1 - atil**2) + (atil * m - 2 * rplus * E)**2 for k in range(1, l + 1)])
    pref = (sp.Integer(2)**(4 * l + 2) * sp.factorial(n + l) / (sp.Integer(n)**(2 * l + 4) * sp.factorial(n - l - 1))
            * (sp.factorial(l) / (sp.factorial(2 * l) * sp.factorial(2 * l + 1)))**2)
    return pref * (1 + wroot) * (m * Om - E) * al**(4 * l + 5) * g


G210 = sp.simplify(Gamma_det(2, 1, 0, at, w1))
ck.true("Gamma_210 < 0 on the |211> threshold (sign of eqn:Gamma_nlm)", sp.simplify(G210 * M / al**10) < 0)
T_abs = sp.simplify(-1 / G210)                                     # eqn:T_abs
sym("eqn:T-abs-explicit |211> = 12M(1+4alpha^2)/alpha^10 (Detweiler, E->mu)", T_abs, 12 * M * (1 + 4 * al**2) / al**10)

# A5. tidal constants C, C_1 -------------------------------------------------
th, ph = sp.symbols("theta phi", real=True)
rc = M / al**2
r2_21 = qm.radial_moment(2, 1, 2, 1, 2, rc=rc)
sym("<r^2>_{21} = 30 r_c^2 (hydrogenic)", r2_21, 30 * rc**2)
# orbit-frame diagonal elements of eqn:Vbar-quad (L_* along z'), e = 0
Mstar = q * (1 + X) * M
Vdiag = {mp_: Mstar * mu / (4 * a**3) * r2_21 * qm.angular_element(1, mp_, 3 * sp.cos(th)**2 - 1, 1, mp_, th, ph)
         for mp_ in (1, 0, -1)}
T_tidal = al**3 * a**3 / (Mstar * M)                               # eqn:T_tidal (definition, e = 0)
C_211 = sp.simplify((Vdiag[0] - Vdiag[1]) * T_tidal)
sym("eqn:Vbar-L*: <1|Vbar|1> - <0|Vbar|0> = -C/T_tidal with C = 9 (|211>)", C_211, 9)
sym("eqn:Vbar-L*: m' -> -m' symmetric diagonal", Vdiag[1] - Vdiag[-1], 0)
# 322 multiplet: C = 9 as well (needed for C_3 of |322>)
r2_32 = qm.radial_moment(3, 2, 3, 2, 2, rc=rc)
V32 = {mp_: Mstar * mu / (4 * a**3) * r2_32 * qm.angular_element(2, mp_, 3 * sp.cos(th)**2 - 1, 2, mp_, th, ph)
       for mp_ in (2, 1, 0)}
sym("eqn:Vbar-L*: |322> multiplet C = 9 (m'=0 vs 1)", sp.simplify((V32[0] - V32[1]) * T_tidal), 9)
sym("eqn:Vbar-L*: |322> multiplet is quadratic in m' (m'=0 vs 2 gives 4C)", sp.simplify((V32[0] - V32[2]) * T_tidal), 36)
# C_1 from the L-algebra:  Vbar = A - (C/T_tidal) L_z'^2,  L_z' = cos(b) L_z + sin(b) L_x
b = sp.Symbol("beta", real=True)


def C1_of(l, C):
    Lx, Ly, Lz = qm.L_matrices(l)
    Lzp = sp.cos(b) * Lz + sp.sin(b) * Lx
    el = (Lzp * Lzp)[1, 0]        # <b_1| L_z'^2 |a>, basis m = l, l-1, ...
    return sp.simplify(C * el / (sp.sin(b) * sp.cos(b)))


C1 = C1_of(1, C_211)
sym("eqn:tidal-coefficients: C_1 = 9/sqrt2 for |211>", C1, 9 / sp.sqrt(2))
C1_322 = C1_of(2, 9)
sym("eqn:tidal-coefficients: C_1 = 27 for |322>", C1_322, 27)
sym("Sec. 3.6: 2 C_1^2/m_a = 81 for |211>", 2 * C1**2 / 1, 81)
sym("Sec. 3.6: 2 C_1^2/m_a = 729 for |322>", 2 * C1_322**2 / 2, 729)

# A6. angular momenta (eqn:orbital-definitions, eqn:cloud-observables), e = 0
S_bh = at * M**2
S_c = X * M**2 / al                                   # m_a = 1
L_star = sp.sqrt(q**2 * (M * (1 + X))**3 * a / (1 + q))
lam_exact = S_c / L_star
sym("Sec. 3.6: S_c/L_* = m_a X sqrt(1+q)/(alpha q (1+X)^{3/2}) sqrt(M/a) (m_a=1, e=0)",
    lam_exact, X * sp.sqrt(1 + q) / (al * q * (1 + X)**sp.Rational(3, 2)) * sp.sqrt(M / a))
sig_thr = sp.simplify(S_c / S_bh)
sym("S_c/S on the |211> threshold = X(1+4alpha^2)/(4alpha^2)", sig_thr, X * (1 + 4 * al**2) / (4 * al**2))
x_exact = sp.simplify(T_lt / T_tidal)                 # T_lt/T_tidal

# A7. eqn:T_align from the beta -> 0 limit of eqn:dotbeta-reduced -------------
Om, Gb1, Gb2, C2s = sp.symbols("OmegazTlt Gamma_b1 Gamma_b2 C_2", real=True)
betadot = (2 / ma) * x**2 * (sp.cot(b) / (1 + 1 / sig) + lam / sp.sin(b)) * (
    C1s**2 * Gb1 * sp.sin(b)**2 * sp.cos(b)**2 / (1 + sig - Om)**2
    + C2s**2 * Gb2 * sp.sin(b)**4 / (2 * (1 - Om)**2))
inv_Talign_from_betadot = sp.limit(sp.simplify(-betadot / sp.sin(b)), b, 0).subs(Gb1, -1 / Tabs_s)
B_par = lam * (1 + 1 / sig)                            # B = (S + S_c)/L_*
T_depl_gen = ma / (2 * C1s**2) * (1 + sig - Om)**2 * Tabs_s / x**2          # eqn:T_align
T_align_gen = (1 + 1 / sig) / (1 + B_par) * T_depl_gen                     # eqn:T_align
sym("eqn:T_align = (1+S/S_c)/(1+B) T_depl reproduces beta-dot ~ -sin(beta)/T_align of eqn:dotbeta-reduced",
    sp.simplify(1 / inv_Talign_from_betadot), T_align_gen)

# ============================================================================
# B. eqn:ratio-locked-merger
# ============================================================================
print("\n--- B. locked regime, small backreaction ---")
subs211 = {ma: 1, C1s: C1, Tabs_s: T_abs, x: x_exact}
# eqn:T_align-small = B -> 0, Omega_z T_lt -> 0 limit of eqn:T_align
T_align_small = sp.limit(T_align_gen.subs(Om, 0), lam, 0)
sym("eqn:T_align-small is the B -> 0, Omega_z T_lt -> 0 limit of eqn:T_align",
    T_align_small, (1 + 1 / sig) * ma / (2 * C1s**2) * (1 + sig)**2 * Tabs_s / x**2)
ser = sp.series(T_align_gen.subs(Om, 0) / T_align_small, lam, 0, 2).removeO()
sym("   first neglected correction: relative -B = -(1+S/S_c) S_c/L_*", ser, 1 - lam * (1 + 1 / sig))
RL_derived = P(T_align_small.subs(subs211) / T_merger_paper)
# eqn:ratio-locked-merger (as printed)
RL_paper = (sp.Rational(1024, 1215) * (1 + q) / q * (1 + sig)**2 * (1 + 1 / sig) * (a / M)**2
            * al**10 / (1 + 4 * al**2))
sym("eqn:ratio-locked-merger: derived/printed = (1+X) exactly (the '\\simeq' drops M+M_c -> M)",
    P(RL_derived / RL_paper), 1 + X)
sym("eqn:ratio-locked-merger: leading order in X (X -> 0) incl. coefficient 1024/1215",
    sp.limit(RL_derived / RL_paper, X, 0), 1)
sym("eqn:ratio-locked-merger scales as a^2 at fixed alpha", sp.simplify(a * sp.diff(sp.log(RL_derived), a)), 2)

# ============================================================================
# C. eqn:ratio-unlocked-merger
# ============================================================================
print("\n--- C. unlocked regime, small backreaction ---")
# eqn:Talign-unlocked, m' > 0:  T_align = [S_c/S + S_c/(L_* + S_c)]^{-1} T_abs
TaU = Tabs_s / (sig + lam / (1 + lam))
TaU_small = sp.limit(TaU, lam, 0)
sym("eqn:Talign-unlocked small backreaction: T_align -> (S/S_c) T_abs", TaU_small, Tabs_s / sig)
serU = sp.series(TaU / TaU_small, lam, 0, 2).removeO()
sym("   first neglected correction: relative -(S_c/L_*)/(S_c/S) = -S/L_*", serU, 1 - lam / sig)
RU_derived = P(TaU_small.subs(Tabs_s, T_abs) / T_merger_paper)
# eqn:ratio-unlocked-merger (as printed)
RU_paper = sp.Rational(3072, 5) * q * (1 + q) * (1 / sig) * (M / a)**4 * (1 + 4 * al**2) / al**10
sym("eqn:ratio-unlocked-merger: derived/printed = (1+X)^3 exactly (the '\\simeq' drops M+M_c -> M)",
    P(RU_derived / RU_paper), (1 + X)**3)
sym("eqn:ratio-unlocked-merger: leading order in X incl. coefficient 3072/5",
    sp.limit(RU_derived / RU_paper, X, 0), 1)
sym("eqn:ratio-unlocked-merger scales as a^-4 at fixed alpha", sp.simplify(a * sp.diff(sp.log(RU_derived), a)), -4)

# ============================================================================
# D. crossover and eqn:ratio-crossover-merger
# ============================================================================
print("\n--- D. crossover between the regimes ---")
# generic m_a, C_1: ratio of the two alignment times (same T_abs, same T_merger)
ratio_LU = sp.simplify(T_align_small / TaU_small)
sym("T_align|locked / T_align|unlocked = (m_a/2C_1^2)(1+S_c/S)^3 (T_tidal/T_lt)^2 (generic m_a, C_1)",
    ratio_LU, ma / (2 * C1s**2) * (1 + sig)**3 / x**2)
x_cross = [s for s in sp.solve(sp.Eq(ratio_LU, 1), x) if s.is_positive is not False]
ck.true("crossover equation has a single positive root in T_lt/T_tidal", len(x_cross) == 1)
# paper: T_lt/T_tidal = (1+S_c/S)^{3/2}/(sqrt(2/m_a) C_1)
sym("crossover: T_lt/T_tidal = (1+S_c/S)^{3/2}/(sqrt(2/m_a) C_1) -- exact for eqn:T_align-small vs eqn:Talign-unlocked",
    x_cross[0], (1 + sig)**sp.Rational(3, 2) / (sp.sqrt(2 / ma) * C1s))
sym("T_lt/T_tidal ~ a^{-3}: the locked side (T_lt/T_tidal below the line) is at larger a", sp.simplify(a * sp.diff(sp.log(x_exact), a)), -3)
sym("min over a of the piecewise ratio sits at the crossover: R_L/R_U ~ a^6 (R_L used above, R_U below)",
    sp.simplify(a * sp.diff(sp.log(RL_derived / RU_derived), a)), 6)
# the printed (X-truncated) ratios cross elsewhere: (1+X) shift
a3 = sp.Symbol("a3", positive=True)    # a^3
sol_printed = sp.solve(sp.Eq(P((RL_paper / RU_paper).subs(a, a3**sp.Rational(1, 3))), 1), a3)
x_at_printed = P(x_exact.subs(a, sol_printed[0]**sp.Rational(1, 3)))
sym("the PRINTED ratios (1+X dropped differently) cross at T_lt/T_tidal = (1+X)(1+S_c/S)^{3/2}/9",
    x_at_printed, (1 + X) * (1 + sig)**sp.Rational(3, 2) / 9, note="a 1% shift for X = 0.01")
# evaluate at the crossover
a_x3 = 27 * q * (1 + X) * (1 + 4 * al**2) * M**3 / (al**10 * (1 + sig)**sp.Rational(3, 2))
sym("crossover separation: (a/M)^3 = 27 q (1+X)(1+4alpha^2)/(alpha^10 (1+S_c/S)^{3/2})",
    P(x_exact.subs(a, a_x3**sp.Rational(1, 3))), (1 + sig)**sp.Rational(3, 2) / 9)
R_at_x = P(RL_derived.subs(a, a_x3**sp.Rational(1, 3)))
sym("at the crossover R_locked = R_unlocked (continuity)", P(R_at_x / RU_derived.subs(a, a_x3**sp.Rational(1, 3))), 1)
K_x = sp.Rational(1024, 135) * sp.Rational(1, 5)**sp.Rational(10, 3)
# eqn:ratio-crossover-merger (as printed, with its rounded 0.035 replaced by the exact K_x)
Rx_paper_exactK = K_x * (1 + q) / q**sp.Rational(1, 3) * (1 + sig) * (1 + 1 / sig) * (al / sp.Rational(1, 5))**sp.Rational(10, 3)
corr_x = P(R_at_x / Rx_paper_exactK)
sym("eqn:ratio-crossover-merger: derived/printed = (1+X)^{5/3}(1+4alpha^2)^{-1/3} (q, S_c/S, alpha^{10/3} exact)",
    corr_x, (1 + X)**sp.Rational(5, 3) * (1 + 4 * al**2)**sp.Rational(-1, 3))
sym("   'expanding at small alpha': (1+4alpha^2)^{-1/3} = 1 - 4alpha^2/3 + O(alpha^4)",
    sp.series((1 + 4 * al**2)**sp.Rational(-1, 3), al, 0, 4).removeO(), 1 - sp.Rational(4, 3) * al**2)
info("first neglected small-alpha correction at alpha = 0.2: (1.16)^{-1/3} - 1 = %.4f"
     % (1.16**(-1 / 3) - 1))
ck.val("eqn:ratio-crossover-merger prefactor (1024/135)(0.2)^{10/3}", K_x, PRINTED["crossover prefactor"])
info("unexpanded prefactor at alpha = 0.2: %.5f (would round to 0.034)" % float(K_x * sp.Rational(116, 100)**sp.Rational(-1, 3)))

# ============================================================================
# E. strong backreaction: eqn:T_align-strong, a_Omega, eqn:ratio-strong-merger/min
# ============================================================================
print("\n--- E. large backreaction ---")
# eqn:Omegaz-Tlt-expanded, first term at cos(beta) = 1, geodetic neglected
u_sym = sp.sqrt(2 / ma) * C1s * x * lam                    # = |Omega_z T_lt|
TaS_gen = T_align_gen.subs(Om, -u_sym)
TaS_paper_form = (1 / lam) * lam**2 * (1 + (1 + sig) / u_sym)**2 * Tabs_s
sym("eqn:T_align-strong: T_depl of eqn:T_align = (S_c/L_*)^2 [1 + (1+S_c/S)/|Omega_z T_lt|]^2 T_abs exactly",
    T_depl_gen.subs(Om, -u_sym), lam**2 * (1 + (1 + sig) / u_sym)**2 * Tabs_s)
sym("eqn:T_align-strong: T_align / [(L_*/S_c) T_depl] = B/(1+B) -> 1 for B >> 1 (first correction -1/B)",
    sp.simplify(TaS_gen / TaS_paper_form), B_par / (1 + B_par))
ck.true("Sec. 6 'Detweiler is conservative': T_align is linear in T_abs in eqn:T_align-small, eqn:Talign-unlocked, "
        "eqn:T_align-strong, and the crossover/a_Omega do not involve T_abs",
        all(sp.simplify(Tabs_s * sp.diff(sp.log(e), Tabs_s)) == 1 for e in (T_align_small, TaU_small, TaS_paper_form))
        and Tabs_s not in x_cross[0].free_symbols and Tabs_s not in u_sym.free_symbols,
        note="larger true |Gamma_b1| (smaller T_abs) lowers every ratio; whether Leaver |Gamma| > Detweiler is NOT checked here")
# a_Omega: |Omega_z T_lt| = 1 + S_c/S
u_exact = P(u_sym.subs({ma: 1, C1s: C1, x: x_exact, lam: lam_exact}))
sym("|Omega_z T_lt| (first term) scales as a^{-7/2}", sp.simplify(a * sp.diff(sp.log(u_exact), a)), sp.Rational(-7, 2))
aO7 = sp.solve(sp.Eq(u_exact.subs(a, sp.Symbol("y", positive=True)**2), 1 + sig), sp.Symbol("y", positive=True))
aOmega_exact = P(aO7[0]**2)
sym("(1+S_c/S)/|Omega_z T_lt| = (a/a_Omega)^{7/2} exactly", P((1 + sig) / u_exact), P((a / aOmega_exact)**sp.Rational(7, 2)))
C3_def = lambda m_a, C_1, Tlt: (sp.sqrt(2 * m_a) * C_1 * al**7 * Tlt / M)**sp.Rational(2, 7)   # Sec. 3.6
C3 = P(C3_def(1, C1, T_lt))
aOmega_paper = M * C3 * (X / (1 + sig))**sp.Rational(2, 7) * al**sp.Rational(-22, 7)        # Sec. 3.6, e = 0
sym("a_Omega: exact/printed = [(1+q)/(1+X)]^{1/7} (the '\\simeq' sets q, X -> 0)",
    P(aOmega_exact / aOmega_paper), ((1 + q) / (1 + X))**sp.Rational(1, 7))
sym("C_3(|211>) = (27(1+4alpha^2))^{2/7}", P(C3**sp.Rational(7, 2)), 27 * (1 + 4 * al**2))
ck.val("Sec. 3.6: C_3 ~ 2.6 for |211> (alpha -> 0)", sp.Integer(27)**sp.Rational(2, 7), PRINTED["C3 211"])
C3_322 = P(C3_def(2, C1_322, T_lt322))
ck.val("Sec. 3.6: C_3 ~ 12 for |322> (alpha -> 0)", C3_322.subs(al, 0), PRINTED["C3 322"])
# ratio-strong-merger
bracket = (1 + (a / aOmega_paper)**sp.Rational(7, 2))**2
RS_pref_derived = P(lam_exact * T_abs / T_merger_paper)
# eqn:ratio-strong-merger (as printed), without the a_Omega bracket
RS_pref_paper = 256 * X / (5 * al) * (T_abs / M) * (M / a)**sp.Rational(9, 2)
sym("eqn:ratio-strong-merger prefactor: derived/printed = (1+q)^{3/2}(1+X)^{3/2} (m_a = 1)",
    P(RS_pref_derived / RS_pref_paper), (1 + q)**sp.Rational(3, 2) * (1 + X)**sp.Rational(3, 2))
sym("eqn:ratio-strong-merger: 'the mass ratio has dropped out' holds at leading order in q (q -> 0, X -> 0)",
    sp.limit(sp.limit(RS_pref_derived / RS_pref_paper, q, 0), X, 0), 1)
# S_c >> L_* outside the cloud forces q << 1
lam_at_cloud = P(lam_exact.subs(a, 4 * M / al**2))
sym("max S_c/L_* outside the cloud (a = 4M/alpha^2) = X sqrt(1+q)/(2q(1+X)^{3/2}) => S_c > L_* needs q <~ X/2",
    lam_at_cloud, X * sp.sqrt(1 + q) / (2 * q * (1 + X)**sp.Rational(3, 2)))
info("so with X <= 0.1, S_c >> L_* (the caption's condition) implies q <~ 0.05 and (1+q)^{3/2} <= 1.08")
# scalings and minimum
f_of_a = (a / M)**sp.Rational(-9, 2) * bracket
dlog = sp.simplify(a * sp.diff(sp.log(f_of_a), a))
yv = sp.Symbol("y", positive=True)
dlog_y = sp.simplify(dlog.subs(a, aOmega_paper * yv**sp.Rational(2, 7)))
sym("d ln(ratio)/d ln a = -9/2 + 7u/(1+u), u = (a/a_Omega)^{7/2}", dlog_y, sp.Rational(-9, 2) + 7 * yv / (1 + yv))
sym("eqn:ratio-strong-merger ~ a^{5/2} for a >> a_Omega", sp.limit(dlog_y, yv, sp.oo), sp.Rational(5, 2))
sym("eqn:ratio-strong-merger ~ a^{-9/2} for a << a_Omega", sp.limit(dlog_y, yv, 0), sp.Rational(-9, 2))
u_min = sp.solve(sp.Eq(dlog_y, 0), yv)
sym("exact minimiser: (a/a_Omega)^{7/2} = 9/5, i.e. a_min = (9/5)^{2/7} a_Omega", u_min[0], sp.Rational(9, 5))
ck.true("   ... and it is a minimum (d/du of the log-slope > 0)", sp.diff(dlog_y, yv).subs(yv, sp.Rational(9, 5)) > 0)
info("a_min/a_Omega = (9/5)^{2/7} = %.4f ; bracket^2 at a_min = (14/5)^2 = 7.84 (vs 4 at a = a_Omega)"
     % float(sp.Rational(9, 5)**sp.Rational(2, 7)))
info("ratio(a_min)/ratio(a_Omega) = (49/25)(9/5)^{-9/7} = %.4f"
     % float(sp.Rational(49, 25) * sp.Rational(9, 5)**sp.Rational(-9, 7)))
# eqn:ratio-strong-min
a_min_exact = aOmega_exact * sp.Rational(9, 5)**sp.Rational(2, 7)
Rmin_derived = P((RS_pref_derived * (1 + sp.Rational(9, 5))**2).subs(a, a_min_exact))
Bmin = sp.Rational(196, 25) * sp.Rational(9, 5)**sp.Rational(-9, 7)
K_s = (sp.Rational(3072, 5) * sp.Integer(27)**sp.Rational(-9, 7) * Bmin
       * sp.Rational(1, 10)**sp.Rational(-2, 7) * sp.Rational(1, 5)**sp.Rational(22, 7))
# eqn:ratio-strong-min (as printed, 0.40 replaced by exact K_s)
Rmin_paper_exactK = (K_s * (1 + sig)**sp.Rational(9, 7) * (X / sp.Rational(1, 10))**sp.Rational(-2, 7)
                     * (al / sp.Rational(1, 5))**sp.Rational(22, 7))
corr_s = P(Rmin_derived / Rmin_paper_exactK)
sym("eqn:ratio-strong-min: derived/printed = (1+q)^{6/7}(1+X)^{15/7}(1+4alpha^2)^{-2/7} (exponents 9/7, -2/7, 22/7 exact)",
    corr_s, (1 + q)**sp.Rational(6, 7) * (1 + X)**sp.Rational(15, 7) * (1 + 4 * al**2)**sp.Rational(-2, 7))
ck.val("eqn:ratio-strong-min prefactor (exact minimiser, C_3 = 27^{2/7}, alpha,q,X -> 0)", K_s, PRINTED["strong-min prefactor"])
K_s_at_aOmega = K_s * 4 / Bmin
K_s_C3round = K_s * (sp.Rational(26, 10) / sp.Integer(27)**sp.Rational(2, 7))**sp.Rational(-9, 2)
info("sensitivity of 0.40: at a = a_Omega instead of a_min -> %.3f; with C_3 rounded to 2.6 -> %.3f;"
     % (float(K_s_at_aOmega), float(K_s_C3round)))
info("   dropped factors at X = 0.1 (the normalisation): (1.1)^{15/7} = %.3f; at alpha = 0.2: (1.16)^{-2/7} = %.3f"
     % (1.1**(15 / 7), 1.16**(-2 / 7)))
ck.note("Sec. 6: the '\\simeq' ratios drop O(X), O(q), O(alpha^2) factors (exact identities above)",
        "assembled from the definitions / printed = (1+X) [eqn:ratio-locked-merger], (1+X)^3 "
        "[eqn:ratio-unlocked-merger], (1+X)^(5/3) (1+4 alpha^2)^(-1/3) [eqn:ratio-crossover-merger], "
        "(1+q)^(3/2) (1+X)^(3/2) [eqn:ratio-strong-merger], (1+q)^(6/7) (1+X)^(15/7) (1+4 alpha^2)^(-2/7) "
        "[eqn:ratio-strong-min], and a_Omega x [(1+q)/(1+X)]^(1/7); for X = 0.01, alpha = 0.2: %.3f, %.3f, %.3f, "
        "%.3f (q -> 0), %.3f (q -> 0); a_Omega x %.3f at q = 1"
        % (1.01, 1.01**3, 1.01**(5 / 3) * 1.16**(-1 / 3), 1.01**1.5, 1.01**(15 / 7) * 1.16**(-2 / 7), 2**(1 / 7) / 1.01**(1 / 7)))
C3_02 = float((27 * sp.Rational(116, 100))**sp.Rational(2, 7))
C3_00 = float(sp.Integer(27)**sp.Rational(2, 7))
ck.note("Sec. 3.6/6: C_3 ~ 2.6 is the alpha -> 0 value of its definition",
        f"C_3 = (sqrt(2 m_a) C_1 alpha^7 T_lt/M)^(2/7) = [27 (1+4 alpha^2)]^(2/7) (verified above) is {C3_00:.3f} at "
        f"alpha -> 0 and {C3_02:.3f} at alpha = 0.2 (+{100 * (C3_02 / C3_00 - 1):.1f}%), which changes "
        f"eqn:ratio-strong-min (proportional to C_3^(-9/2)) by a factor {(C3_02 / C3_00)**-4.5:.3f}; the published "
        "Fig. 6 uses the alpha-dependent C_3")
ck.note("eqn:ratio-strong-min: the coefficient 0.40 is the X, q, alpha -> 0 limit, written with the normalisation "
        "(X/0.1)^(-2/7)",
        f"at X = 0.1 the dropped factor (1+X)^(15/7) is {1.1**(15 / 7):.3f} (+{100 * (1.1**(15 / 7) - 1):.0f}%), at the "
        f"X = 0.01 of the figure {1.01**(15 / 7):.3f}; with alpha = 0.2 also (1+4 alpha^2)^(-2/7) = {1.16**(-2 / 7):.3f}")

# ============================================================================
# F. worked example (Sec. 6)
# ============================================================================
print("\n--- F. worked example: alpha = 0.05, M = 1e5 Msun, X = 0.01, q = 1e-5 ---")
num = lambda e: float(sp.N(e, 30))
alv, Mv, qv = sp.Rational(5, 100), 10**5, sp.Rational(1, 10**5)


def example(Xv, sigv, at_min=True):
    """Paper chain: a_Omega (Sec. 3.6), a_min = (9/5)^{2/7} a_Omega, eqn:T_merger, eqn:ratio-strong-min."""
    aO = (aOmega_paper / M).subs({al: alv, X: Xv, sig: sigv})
    aa = aO * (sp.Rational(9, 5)**sp.Rational(2, 7) if at_min else 1)
    Tm = units.M_to_years((T_merger_paper / M).subs(a, aa * M).subs({q: qv, X: Xv, M: 1}), M_in_Msun=Mv)
    R = sp.Rational(40, 100) * (1 + sigv)**sp.Rational(9, 7) * (Xv / sp.Rational(1, 10))**sp.Rational(-2, 7) * (alv / sp.Rational(1, 5))**sp.Rational(22, 7)
    if not at_min:
        R = R * 4 / Bmin
    return num(aa), num(Tm), num(R * Tm), num(R)


X01 = sp.Rational(1, 100)
sig_ex = sig_thr.subs({al: alv, X: X01})
a_ex, Tm_ex, Ta_ex, R_ex = example(X01, sig_ex)
info("stated: X = 0.01; assumed: BH on the |211> threshold (S_c/S = %.3f), a = a_min = %.0f M"
     % (num(sig_ex), a_ex))
ck.val("Sec. 6: T_align ~ 3e9 yr at the minimum of eqn:ratio-strong-min", Ta_ex, PRINTED["example T_align [yr]"])
ck.val("Sec. 6: T_merger ~ 1e11 yr at the minimum of eqn:ratio-strong-min", Tm_ex, PRINTED["example T_merger [yr]"])
for lab, (Xv, sv, mn) in {"X=0.1, threshold": (sp.Rational(1, 10), sig_thr.subs({al: alv, X: sp.Rational(1, 10)}), True),
                          "X=0.01, S_c/S->0": (X01, 0, True),
                          "X=0.01, threshold, a=a_Omega": (X01, sig_ex, False)}.items():
    r = example(Xv, sv, mn)
    info("sensitivity [%s]: a/M = %.0f, T_merger = %.2e yr, T_align = %.2e yr" % (lab, r[0], r[1], r[2]))
# the same example from the full eqn:T_align (finite B, geodetic included) at the exact minimum
def T_align_full_over_M(aM, Xv, alv_, qv_):
    alv_, Xv, qv_ = float(alv_), float(Xv), float(qv_)
    atv = 4 * alv_ / (1 + 4 * alv_**2)
    S_, Sc_ = atv, Xv / alv_
    L_ = math.sqrt(qv_**2 * (1 + Xv)**3 * aM / (1 + qv_))
    Tlt = 3 * (1 + 4 * alv_**2) / alv_**7
    Ttid = alv_**3 * aM**3 / (qv_ * (1 + Xv))
    Tab = 12 * (1 + 4 * alv_**2) / alv_**10
    gdS = (2 + 1.5 * qv_) / aM**3                         # eqn:geodetic
    OmT = -math.sqrt(2) * (9 / math.sqrt(2)) * (Tlt / Ttid) * (Sc_ / L_) + gdS * Tlt * (S_ + Sc_)   # eqn:Omegaz-Tlt-expanded
    Td = 1 / 81 * (1 + Sc_ / S_ - OmT)**2 * Tab * (Ttid / Tlt)**2
    B_ = (S_ + Sc_) / L_
    return (1 + S_ / Sc_) / (1 + B_) * Td


def Tm_over_M(aM, Xv, qv_):
    return 5 * aM**4 / (256 * float(qv_) * (1 + float(qv_)) * (1 + float(Xv))**3)


res = minimize_scalar(lambda la: math.log(T_align_full_over_M(math.exp(la), X01, alv, qv) / Tm_over_M(math.exp(la), X01, qv)),
                      bounds=(math.log(2e3), math.log(5e4)), method="bounded", options={"xatol": 1e-10})
a_full = math.exp(res.x)
yr = lambda tM: num(units.M_to_years(tM, M_in_Msun=Mv))
Ta_full, Tm_full = yr(T_align_full_over_M(a_full, X01, alv, qv)), yr(Tm_over_M(a_full, X01, qv))
info("full eqn:T_align (finite B, geodetic, all (1+X),(1+q) kept): a_min = %.0f M, T_align = %.2e yr, T_merger = %.2e yr"
     % (a_full, Ta_full, Tm_full))
ck.val("Sec. 6 from the unapproximated eqn:T_align + eqn:T_merger: T_align ~ 3e9 yr", Ta_full, PRINTED["example T_align [yr]"])
ck.val("Sec. 6 from the unapproximated eqn:T_align + eqn:T_merger: T_merger ~ 1e11 yr", Tm_full, PRINTED["example T_merger [yr]"])
# regime consistency of the example
B_ex = num(((S_c + S_bh) / L_star).subs({a: a_ex * M}).subs({al: alv, X: X01, q: qv, M: 1}))
x_ex = num(x_exact.subs({a: a_ex * M}).subs({al: alv, X: X01, q: qv, M: 1}))
ahf_ex = num(((9 * (1 + qv) * (1 + X01))**sp.Rational(1, 3) * (1 + 4 * alv**2)**sp.Rational(2, 3) * alv**sp.Rational(-14, 3)))
ck.true("example is self-consistent: B >> 1, T_lt/T_tidal << 1, 4M/alpha^2 < a_min << a_hyperfine", B_ex > 100 and x_ex < 1e-2
        and 4 / float(alv)**2 < a_ex < ahf_ex / 100, kind="NUM ",
        note="B = %.0f, T_lt/T_tidal = %.1e, 4/alpha^2 = %.0f, a_min = %.0f, a_hf = %.2e" % (B_ex, x_ex, 4 / float(alv)**2, a_ex, ahf_ex))
# "all timescales increase linearly with M" (at fixed a/M, alpha, X, q)
aM_s = sp.Symbol("aM", positive=True)
ck.true("'all timescales increase linearly with M': T_merger/M, T_abs/M, T_lt/M, T_tidal/M are M-independent at fixed a/M",
        all(sp.simplify(e.subs(a, aM_s * M) / M).free_symbols.isdisjoint({M}) for e in (T_merger_paper, T_abs, T_lt, T_tidal)))

# ============================================================================
# G. caption of fig:alignment-merger and the footnote on eqn:unlocked-frequencies
# ============================================================================
print("\n--- G. caption formulae of fig:alignment-merger ---")
# hyperfine resonance Omega = E_211 - E_210 (eqn:a-hyperfine)
dE = hyperfine_split(2, 1, at)
a_hf3 = sp.solve(sp.Eq((1 + q) * M * (1 + X) / sp.Symbol("A3", positive=True), dE**2), sp.Symbol("A3", positive=True))[0]
a_hf = P(a_hf3**sp.Rational(1, 3))
sym("eqn:a-hyperfine (left form): Kepler Omega^2 = (1+q)(M+M_c)/a^3 at Omega = E_211 - E_210 = 1/T_lt",
    P(a_hf**3), (1 + q) * (1 + X) * M / dE**2)
hf_coeff = (a_hf / M / (((1 + q) * (1 + X))**sp.Rational(1, 3) * (1 + 4 * al**2)**sp.Rational(2, 3) * (sp.Rational(1, 5) / al)**sp.Rational(14, 3)))
hf_coeff3 = sp.factor(sp.simplify(hf_coeff**3))
ck.true("eqn:a-hyperfine: the right form is exact in alpha, q, X (no expansion)", hf_coeff3.free_symbols == set(),
        note="(coefficient)^3 = %s" % hf_coeff3)
hf_coeff = hf_coeff3**sp.Rational(1, 3)
ck.val("eqn:a-hyperfine prefactor 3.8e3 M", hf_coeff, PRINTED["a_hyperfine prefactor"])
info("dotted line: q = 1 (left) multiplies by 2^{1/3} = 1.26 the q << 1 line (right)")
# S_c = L_* (dash-dotted)
a_SL = sp.solve(sp.Eq(lam_exact, 1), a)[0]
sym("dash-dotted S_c = L_*: a/M = X^2 (1+q) / (alpha^2 q^2 (1+X)^3)", a_SL / M, X**2 * (1 + q) / (al**2 * q**2 * (1 + X)**3))
sym("S_c/L_* ~ a^{-1/2}: S_c >> L_* below the dash-dotted line", sp.simplify(a * sp.diff(sp.log(lam_exact), a)), sp.Rational(-1, 2))
# gray region: companion inside the cloud, a < n^2 r_c
sym("gray region boundary for |211>: n^2 r_c = 4M/alpha^2", 4 * rc, 4 * M / al**2)

# figure read-offs (600-dpi render of the published figure; pixel-centred
# curve positions; X = 0.01, BH on the |211> threshold) vs the formulae of this section
Xf = 0.01
sigf = lambda A: Xf * (1 + 4 * A**2) / (4 * A**2)
fRL = lambda A, aa, qq=1.0: 1024 / 1215 * (1 + qq) / qq * (1 + sigf(A))**2 * (1 + 1 / sigf(A)) * aa**2 * A**10 / (1 + 4 * A**2)
fRU = lambda A, aa, qq=1.0: 3072 / 5 * qq * (1 + qq) / sigf(A) * aa**-4 * (1 + 4 * A**2) / A**10
f_ax = lambda A, qq=1.0: (27 * qq * (1 + Xf) * (1 + 4 * A**2) / (A**10 * (1 + sigf(A))**1.5))**(1 / 3)
f_aO = lambda A: (27 * (1 + 4 * A**2))**(2 / 7) * (Xf / (1 + sigf(A)))**(2 / 7) * A**(-22 / 7)
fRS = lambda A, aa: 256 * Xf / (5 * A) * 12 * (1 + 4 * A**2) / A**10 * aa**-4.5 * (1 + (aa / f_aO(A))**3.5)**2
f_hf = lambda A, qq: (9 * (1 + qq) * (1 + Xf))**(1 / 3) * (1 + 4 * A**2)**(2 / 3) * A**(-14 / 3)
f_SL = lambda A, qq: Xf**2 * (1 + qq) / (A**2 * qq**2 * (1 + Xf)**3)
readoffs = [
    ("left dashed T_lt/T_tidal = (1+S_c/S)^{3/2}/(sqrt2 C_1)", 0.01030, 2.545e6, lambda A: f_ax(A), 0.03),
    ("left lower '1' contour, eqn:ratio-unlocked-merger, q = 1", 0.01030, 2.495e5, lambda A: brentq(lambda y: fRU(A, y) - 1, 10, f_ax(A)), 0.03),
    ("left upper '1' contour, eqn:ratio-locked-merger, q = 1", 0.01999, 3.091e7, lambda A: brentq(lambda y: fRL(A, y) - 1, f_ax(A), 1e12), 0.03),
    ("left dotted hyperfine line, q = 1", 0.15269, 1.818e4, lambda A: f_hf(A, 1.0), 0.05),
    ("left dotted hyperfine line, q = 1", 0.19423, 6053.0, lambda A: f_hf(A, 1.0), 0.05),
    ("right dashed a = a_Omega", 0.01030, 4.844e5, f_aO, 0.03),
    ("right lower '1' contour, eqn:ratio-strong-merger", 0.01030, 1.079e5, lambda A: brentq(lambda y: fRS(A, y) - 1, 10, f_aO(A)), 0.03),
    ("right upper '1' contour, eqn:ratio-strong-merger", 0.01030, 7.223e6, lambda A: brentq(lambda y: fRS(A, y) - 1, f_aO(A), 1e12), 0.03),
    ("right upper '1' contour, eqn:ratio-strong-merger", 0.01999, 1.040e6, lambda A: brentq(lambda y: fRS(A, y) - 1, f_aO(A), 1e12), 0.03),
    ("right dotted hyperfine line, q << 1", 0.24681, 1662.0, lambda A: f_hf(A, 0.0), 0.05),
    ("right dash-dotted S_c = L_*, q = 1e-3", 0.02376, 1.767e5, lambda A: f_SL(A, 1e-3), 0.05),
    ("right gray boundary a = 4M/alpha^2", 0.01999, 9909.0, lambda A: 4 / A**2, 0.03),
]
for lab, A, read, model, tol in readoffs:
    mval = model(A)
    ck.true("fig read-off: %s at alpha = %.4f" % (lab, A), abs(math.log(read / mval)) < tol, kind="NUM ",
            note="figure %.4g, formula %.4g, rel %.3f (tol %.2f)" % (read, mval, read / mval - 1, tol))
ck.true("fig read-off: left dotted line is NOT the q << 1 line (q = 1 in the left panel)",
        abs(math.log(1.818e4 / f_hf(0.15269, 0.0))) > 0.15, kind="NUM ")
ck.true("fig read-off: right dotted line is NOT the q = 1 line (q << 1 in the right panel)",
        abs(math.log(1662.0 / f_hf(0.24681, 1.0))) > 0.15, kind="NUM ")
info("dash-dotted read-offs sit ~3% above X^2(1+q)/(alpha^2 q^2 (1+X)^3): the drawn line omits (1+X)^3 (immaterial)")

# footnote: most energetic states
mq = sp.Symbol("m", integer=True)
nn, ll = sp.symbols("n l", positive=True)
ck.true("footnote: dE_{nlm}/dm = 2 atilde mu alpha^5/(n^3 l(l+1/2)(l+1)) > 0 (eqn:E_nlm) => |n l l> is the most energetic BH-aligned state",
        bool(hyperfine_split(nn, ll, sp.Symbol("atilde", positive=True)).is_positive))
cb, Ttid_s, Tlt_s, Cs = sp.symbols("cosbeta T_tidal T_lt C", real=True)
omega_p = lambda mp_: -Cs * mp_**2 / Ttid_s + mp_ * cb / Tlt_s          # eqn:unlocked-frequencies (minus E_nl0 + A)
ck.true("footnote: C = 9 > 0 (derived above), so -C m'^2/T_tidal favours m' = 0", C_211 > 0)
sym("eqn:unlocked-frequencies: omega'_{m'} - omega'_0 = (m'/T_tidal)(cos(beta) T_tidal/T_lt - C m')",
    omega_p(mq) - omega_p(0), mq / Ttid_s * (cb * Ttid_s / Tlt_s - Cs * mq))
info("=> |n l 0'> is the most energetic unlocked state iff C T_lt/T_tidal >= |cos beta| (all |m'| >= 1)")
sym("   on the dashed line C T_lt/T_tidal = (1+S_c/S)^{3/2} (C = 9 derived, sqrt(2/m_a) C_1 = 9)",
    C_211 * x_cross[0].subs({ma: 1, C1s: C1}), (1 + sig)**sp.Rational(3, 2))
ck.true("   ... >= 1 >= |cos beta|: so |n l 0'> is the most energetic state everywhere on the unlocked side",
        bool(sp.expand((1 + sig)**3 - 1).is_positive), note="(1+S_c/S)^3 - 1 = sigma^3 + 3 sigma^2 + 3 sigma > 0")

# ============================================================================
# H. "for q ~ 1, T_align << T_merger at some point for any alpha <~ 0.2"
# ============================================================================
print("\n--- H. where the minimal ratios cross unity (X = 0.01, threshold BH) ---")
Rx_print = lambda A, qq=1.0: float(PRINTED["crossover prefactor"]) * (1 + qq) / qq**(1 / 3) * (1 + sigf(A))**2 / sigf(A) * (A / 0.2)**(10 / 3)
Rx_exact = lambda A, qq=1.0: (float(K_x) * (1 + qq) / qq**(1 / 3) * (1 + sigf(A))**2 / sigf(A) * (A / 0.2)**(10 / 3)
                              * (1 + Xf)**(5 / 3) * (1 + 4 * A**2)**(-1 / 3))
Rs_print = lambda A: float(PRINTED["strong-min prefactor"]) * (1 + sigf(A))**(9 / 7) * (Xf / 0.1)**(-2 / 7) * (A / 0.2)**(22 / 7)
Rs_exact = lambda A: float(K_s) * (1 + sigf(A))**(9 / 7) * (Xf / 0.1)**(-2 / 7) * (A / 0.2)**(22 / 7) * (1 + Xf)**(15 / 7) * (1 + 4 * A**2)**(-2 / 7)
roots = {}
for lab, f in (("crossover (printed)", Rx_print), ("crossover (unexpanded)", Rx_exact),
               ("strong-min (printed)", Rs_print), ("strong-min (unexpanded)", Rs_exact)):
    r1 = brentq(lambda A: f(A) - 1, 0.02, 0.45)
    r01 = brentq(lambda A: f(A) - 0.1, 0.005, 0.45)
    roots[lab] = r1
    info("%-26s ratio(0.2) = %.3f ; ratio = 1 at alpha = %.4f ; ratio = 0.1 at alpha = %.4f" % (lab, f(0.2), r1, r01))
ck.true("eqn:ratio-crossover-merger (q = 1) crosses unity at alpha ~ 0.2 ('for any alpha <~ 0.2')",
        abs(roots["crossover (printed)"] - 0.2) < 0.01, kind="NUM ", note="alpha = %.4f; ratio(0.2) = %.2f > 1" % (roots["crossover (printed)"], Rx_print(0.2)))
ck.true("eqn:ratio-strong-min crosses unity at alpha ~ 0.2 ('alignment occurs ... for alpha <~ 0.2')",
        abs(roots["strong-min (printed)"] - 0.2) < 0.015, kind="NUM ", note="alpha = %.4f" % roots["strong-min (printed)"])
r01_cross = brentq(lambda A: Rx_print(A) - 0.1, 0.005, 0.45)
ck.note("Sec. 6: 'T_align << T_merger at some point in the inspiral for any alpha <~ 0.2' (q ~ 1, X = 0.01, BH on "
        "the threshold)",
        f"eqn:ratio-crossover-merger as printed is {Rx_print(0.2):.2f} at alpha = 0.2 (unexpanded: "
        f"{Rx_exact(0.2):.2f}); it equals 1 at alpha = {roots['crossover (printed)']:.3f} and 0.1 only at alpha = "
        f"{r01_cross:.3f}: '<<' is marginal at the quoted edge (the ratio is < 1 for alpha < "
        f"{roots['crossover (printed)']:.3f})")
ax02 = f_ax(0.2)
aOm02 = f_aO(0.2) * (9 / 5)**(2 / 7)
info("at alpha = 0.2: crossover a = %.0f M, strong-case a_min = %.0f M, n^2 r_c = 100 M (quadrupole needs a >> n^2 r_c)" % (ax02, aOm02))

# ============================================================================
# M. mutation tests: perturbed targets must FAIL
# ============================================================================
print("\n--- M. mutation tests ---")


def detects(diff):
    if is_zero(diff):
        return False
    ok, _ = numeric_zero(diff, ranges=RANGES)
    return not ok


def val_would_pass(value, quoted):
    value, qv_ = float(value), float(quoted)
    mant = quoted.lower().split("e")[0].replace("-", "").replace("+", "")
    sigf_ = max(len(mant.replace(".", "").lstrip("0")), 1)
    unit = 10 ** (math.floor(math.log10(abs(qv_))) - (sigf_ - 1))
    return math.isclose(float(f"{value:.{sigf_ - 1}e}"), qv_, rel_tol=1e-12) or abs(value - qv_) <= 1.0000001 * unit


muts = [
    ("eqn:T_merger with 256 -> 64", T_merger - T_merger_paper * 4),
    ("eqn:ratio-locked-merger with 1024/1215 -> 1024/1205", P(RL_derived / (RL_paper * sp.Rational(1215, 1205))) - (1 + X)),
    ("eqn:ratio-locked-merger with (a/M)^2 -> (a/M)^3", P(RL_derived / (RL_paper * a / M)) - (1 + X)),
    ("eqn:ratio-unlocked-merger with (1+4alpha^2) -> (1+2alpha^2)", P(RU_derived / (RU_paper * (1 + 2 * al**2) / (1 + 4 * al**2))) - (1 + X)**3),
    ("crossover with exponent 3/2 -> 1", x_cross[0] - (1 + sig) / (sp.sqrt(2 / ma) * C1s)),
    ("eqn:ratio-strong-merger with (M/a)^{9/2} -> (M/a)^4", P(RS_pref_derived / (RS_pref_paper * sp.sqrt(a / M))) - (1 + q)**sp.Rational(3, 2) * (1 + X)**sp.Rational(3, 2)),
    ("eqn:ratio-strong-min with (1+S_c/S)^{9/7} -> (1+S_c/S)^{8/7}", P(Rmin_derived / (Rmin_paper_exactK / (1 + sig)**sp.Rational(1, 7))) - corr_s),
    ("a_min with 9/5 -> 5/9", dlog_y.subs(yv, sp.Rational(5, 9))),
]
for lab, d in muts:
    ck.true("mutation detected: " + lab, detects(d))
for lab, v, qtd in (("0.035 vs crossover misplaced at T_lt/T_tidal = (1+S_c/S)^{3/2}/C_1 (sqrt(2/m_a) dropped)", K_x * sp.Integer(2)**sp.Rational(-1, 3), PRINTED["crossover prefactor"]),
                    ("0.40 vs evaluation at a = a_Omega", K_s_at_aOmega, PRINTED["strong-min prefactor"]),
                    ("0.40 vs C_3 rounded to 2.6", K_s_C3round, PRINTED["strong-min prefactor"]),
                    ("3e9 yr vs the example at a = a_Omega", example(X01, sig_ex, at_min=False)[2], PRINTED["example T_align [yr]"]),
                    ("3e9 yr vs the example with X = 0.1", example(sp.Rational(1, 10), sig_thr.subs({al: alv, X: sp.Rational(1, 10)}))[2], PRINTED["example T_align [yr]"])):
    ck.true("mutation detected (val would fail): " + lab, not val_would_pass(v, qtd))

raise SystemExit(ck.summary())
