#!/usr/bin/env python3
"""Sec. 4.3 (sec:unlocked-final) -- final states of the unlocked regime.

Derived from: the vector sum ``J = S + S_c + L_*`` with the cloud spin of a
pure orbit-aligned state (eqn:unlocked-J), mass conservation
(eqn:dotalpha-reduced), the threshold eqn:threshold as the zero of
eqn:Gamma_nlm, the master equations eqn:master-Mdot / eqn:master-Sdot, the
vector equations eqn:dotSc / eqn:dotL, and the Kerr horizon area.

Verified here: eqn:J-unlocked; (anti-)aligned final states sit on the
threshold; the three replacements eqn:branches for ``|J - L_*|`` in
eqn:Xf-locked (with their conditions on ``L_*``); eqn:SpSc-monotonic and its
sign; eqn:JpL-geometry (coefficient, sign in the three regimes of ``L_*``);
the angular-momentum bookkeeping of the cloud-tilt argument;
eqn:unlocked-exhausted-endpoint; the area-theorem inequality.

NOT verified here: eqn:T_flip (the linear stability analysis has its own
script); only its sign is compared with eqn:JpL-geometry.

Run:  python symbolic/check_unlocked_final_state.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                    # checklib, unlocked_helpers
sys.path.insert(0, os.path.dirname(HERE))   # gravatom

import mpmath as mp
import sympy as sp

from checklib.verify import Checker
from checklib import qm
import unlocked_helpers as uh
from unlocked_helpers import beta, is0

ck = Checker("Sec. 4.3 -- final states of the unlocked regime (sec:unlocked-final)")
c, s = sp.cos(beta), sp.sin(beta)
half = sp.Rational(1, 2)


def SYM(label, cond, note=""):
    return ck.true(label, cond, kind="SYM ", note=note)


def NUM(label, cond, note=""):
    return ck.true(label, cond, kind="NUM ", note=note)


S, Sc, Ls, J = sp.symbols("S S_c L_* J", positive=True)
zh = sp.Matrix([0, 0, 1])


def Lhat(b):
    """Lhat_* in the BH frame (eqn:axes)."""
    return sp.Matrix([sp.sin(b), 0, sp.cos(b)])


# ==========================================================================
# A. eqn:J-unlocked
# ==========================================================================
S0, Sc0, b0 = sp.symbols("S_0 S_c0 beta_0", positive=True)
okJ, rejected = True, False
for sg in (+1, -1):                                   # sgn(m'): cloud spin sgn(m') S_c,0 Lhat_*
    Jvec = S0 * zh + sg * Sc0 * Lhat(b0) + Ls * Lhat(b0)
    paper = sp.sqrt(S0 ** 2 + (Ls + sg * Sc0) ** 2 + 2 * S0 * (Ls + sg * Sc0) * sp.cos(b0))     # eqn:J-unlocked
    okJ &= sp.simplify(Jvec.dot(Jvec) - paper ** 2) == 0
    if sg < 0:                                        # mutant: sgn(m') dropped
        mutant = sp.sqrt(S0 ** 2 + (Ls + Sc0) ** 2 + 2 * S0 * (Ls + Sc0) * sp.cos(b0))
        rejected = sp.simplify(Jvec.dot(Jvec) - mutant ** 2) != 0
SYM("eqn:J-unlocked: J = |S_0 + (L_* + sgn(m') S_c,0) Lhat_*| for both signs of m' "
    "(S_c,0 = |m'| X_0 M_0^2/alpha_0 from the pure-state cloud spin)", okJ)
SYM("mutation test: dropping sgn(m') in eqn:J-unlocked is rejected for m' < 0", rejected)

# ==========================================================================
# B. An (anti-)aligned final state with X_f != 0 sits on the threshold
# ==========================================================================
ok = True
for l in (1, 2, 3):
    G = uh.gamma_symbols(l)
    d2 = uh.d2(l)
    for mp_ in qm.ms(l):
        j = uh.idx(l, mp_)
        gp = sum(d2[uh.idx(l, m), j] * G[uh.idx(l, m)] for m in qm.ms(l))        # eqn:unlocked-widths
        ok &= sp.simplify(gp.subs(beta, 0) - G[uh.idx(l, mp_)]) == 0             # beta = 0:  Gamma' = Gamma_{n l m'}
        ok &= sp.simplify(gp.subs(beta, sp.pi) - G[uh.idx(l, -mp_)]) == 0        # beta = pi: Gamma' = Gamma_{n l,-m'}
SYM("Gamma'_(n l m') = Gamma_(n l m') at beta = 0 and Gamma_(n l,-m') at beta = pi (l = 1,2,3): by eqn:dotX-unlocked a "
    "stationary state with X_f != 0 at beta_f = 0 (m' > 0) or pi (m' < 0) requires Gamma_(n l |m'|) = 0", ok)
al, at = sp.symbols("alpha atilde", positive=True)
mS = sp.Symbol("m", positive=True)
ath, sth = uh.threshold(mS, al), uh.threshold_sigma(mS, al)
SYM("eqn:threshold is the zero of the factor (m Omega_+ - mu) of eqn:Gamma_nlm (E = mu), for alpha < m/2; it is the "
    "only one because dOmega_+/datilde = 1/(2 sigma (1+sigma)) > 0",
    sp.simplify(sth ** 2 - (1 - ath ** 2)) == 0
    and sp.simplify(mS * uh.Omega_plus(ath, sigma=sth) - al) == 0
    and sp.simplify(sp.diff(uh.Omega_plus(at), at)
                    - 1 / (2 * sp.sqrt(1 - at ** 2) * (1 + sp.sqrt(1 - at ** 2)))) == 0)

# ==========================================================================
# C. eqn:branches: the collinear configurations
# ==========================================================================
dl = sp.Symbol("delta", positive=True)
Jv0 = S * zh + (Ls + Sc) * Lhat(0)                    # beta_f = 0,  m' > 0
Jvpi = S * zh + (Ls - Sc) * Lhat(sp.pi)               # beta_f = pi, m' < 0
J0 = sp.sqrt(Jv0.dot(Jv0))
Jpi_a = sp.sqrt(Jvpi.dot(Jvpi)).subs(Ls, S + Sc + dl)         # L_* > S_f + S_c,f
Jpi_b = sp.sqrt(Jvpi.dot(Jvpi)).subs(Ls, S + Sc - dl)         # L_* < S_f + S_c,f   (delta < S + S_c)
SYM("eqn:branches, 1st: beta_f = 0 (m' > 0)  =>  J = S_f + S_c,f + L_*, i.e. S_f + S_c,f = J - L_*",
    sp.simplify(J0 - (S + Sc + Ls)) == 0)
SYM("eqn:branches, 2nd: beta_f = pi (m' < 0) and L_* > S_f + S_c,f  =>  J = L_* - S_f - S_c,f, i.e. S_f + S_c,f = L_* - J",
    sp.simplify(Jpi_a - dl) == 0)
SYM("eqn:branches, 3rd: beta_f = pi (m' < 0) and L_* < S_f + S_c,f  =>  J = S_f + S_c,f - L_*, i.e. S_f + S_c,f = J + L_*",
    sp.simplify(Jpi_b - dl) == 0)

# ==========================================================================
# D. X_f: eqn:Xf-locked with m_a -> |m'| and |J - L_*| -> Sigma = S_f + S_c,f
# ==========================================================================
a0, X0, M0, Sig, u = sp.symbols("alpha_0 X_0 M_0 Sigma u", positive=True)       # u = 1 + X_f
m = sp.Symbol("m", positive=True)                                                # |m'|


def Xf_locked(a0_, X0_, M0_, m_, Sigma_):
    """eqn:Xf-locked, verbatim, with m_a -> m_ and |J - L_*| -> Sigma_."""
    D = 1 + X0_ - a0_ * Sigma_ / (m_ * M0_ ** 2)
    return (1 + X0_) / (2 * D) * (1 + sp.sqrt(1 - 16 * a0_ ** 2 / m_ ** 2 * D ** 2)) - 1


Mf = M0 * (1 + X0) / u                                # mass conservation
af = a0 * (1 + X0) / u                                # eqn:dotalpha-reduced
Sf = uh.threshold(m, af) * Mf ** 2                    # BH on the threshold of |n l |m'|>, eqn:threshold
Scf = m * (u - 1) * Mf ** 2 / af                      # S_c = |m'| X M^2/alpha
resid = sp.together(Sf + Scf - Sig)
w = sp.Symbol("w", positive=True)                     # w = sqrt(1 - 16 alpha_0^2 D^2/m^2)
Dd = 1 + X0 - a0 * Sig / (m * M0 ** 2)
num = sp.numer(sp.together(resid.subs(u, (1 + X0) / (2 * Dd) * (1 + w))))
rem = sp.rem(sp.expand(num), w ** 2 - (1 - 16 * a0 ** 2 / m ** 2 * Dd ** 2), w)
SYM("X_f of eqn:Xf-locked (m_a -> |m'|, |J - L_*| -> Sigma) solves S_f + S_c,f = Sigma exactly, with the BH on "
    "eqn:threshold and alpha_f, M_f from mass conservation", sp.simplify(rem) == 0)
quad = sp.Poly(sp.numer(sp.together(resid)) / u, u)   # the "quadratic equation" for u = 1 + X_f
SYM("the equation for 1 + X_f is u [quadratic] = 0; the two roots obey alpha_f(+) alpha_f(-) = m^2/4, so the root "
    "discarded by eqn:Xf-locked lies beyond the maximum alpha = m/2 of the threshold curve",
    quad.degree() == 2
    and sp.simplify(quad.all_coeffs()[2] / quad.all_coeffs()[0] - 4 * a0 ** 2 * (1 + X0) ** 2 / m ** 2) == 0)

# worked examples of the three branches: build a final state, compute J, recover X_f from initial data
mp.mp.dps = 40


def recover(branch, mprime, af_, Xf_, Ls_, X0_):
    """Construct a collinear final state on threshold; return (X_f from eqn:Xf-locked + eqn:branches, X_f)."""
    m_ = abs(mprime)
    Mf_ = sp.Integer(1)
    Sf_ = uh.threshold(m_, af_) * Mf_ ** 2
    Scf_ = m_ * Xf_ * Mf_ ** 2 / af_
    sg = 1 if mprime > 0 else -1
    bf = 0 if branch == 1 else sp.pi
    Jv = Sf_ * zh + (Ls_ + sg * Scf_) * Lhat(bf)
    Jn = sp.sqrt(Jv.dot(Jv))                                           # |J| of the final state = conserved J
    M0_ = Mf_ * (1 + Xf_) / (1 + X0_)                                  # any initial state with the same M + M_c
    a0_ = af_ * (1 + Xf_) / (1 + X0_)
    repl = {1: Jn - Ls_, 2: Ls_ - Jn, 3: Jn + Ls_}                     # eqn:branches
    cond = {1: True, 2: Ls_ > Sf_ + Scf_, 3: Ls_ < Sf_ + Scf_}[branch]
    assert cond
    return {b: sp.N(Xf_locked(a0_, X0_, M0_, m_, r), 30) for b, r in repl.items()}, sp.N(Xf_, 30)


R = sp.Rational
cases = [(1, +1, R(1, 5), R(3, 100), R(7, 10), R(6, 100)),
         (2, -1, R(1, 5), R(3, 100), R(2, 1), R(6, 100)),
         (3, -1, R(1, 5), R(3, 100), R(1, 10), R(6, 100)),
         (3, -2, R(3, 10), R(4, 100), R(1, 4), R(5, 100))]
ok_right, ok_wrong = True, True
for branch, mprime, af_, Xf_, Ls_, X0_ in cases:
    got, true = recover(branch, mprime, af_, Xf_, Ls_, X0_)
    ok_right &= abs(got[branch] - true) < sp.Float(10) ** -25
    ok_wrong &= all(abs(got[b] - true) > sp.Float(10) ** -6 for b in got if b != branch)
NUM("eqn:branches, worked examples (two with m' = -1, -2 on the J + L_* branch): eqn:Xf-locked with the stated "
    "replacement returns the X_f of the constructed final state to 25 digits", ok_right)
NUM("mutation test: in the same examples each of the two other replacements of eqn:branches returns a wrong X_f",
    ok_wrong)

# ==========================================================================
# E. eqn:SpSc-monotonic
# ==========================================================================
mu, Mc0, Om = sp.symbols("mu M_c0 Omega_+", positive=True)
ok_id, ok_sign = True, True
for l in (1, 2, 3):
    ma = l                                                             # |a> = |n l l>
    G = uh.gamma_symbols(l)
    p = [sp.Symbol(f"p_{i}", nonnegative=True) for i in range(2 * l + 1)]         # |c_b|^2
    Mdot = -2 * Mc0 * sum(g * q for g, q in zip(G, p))                            # eqn:master-Mdot
    Sdot = -(2 * Mc0 / mu) * sum(mb * g * q for mb, g, q in zip(qm.ms(l), G, p))  # eqn:master-Sdot
    lhs = Sdot + ma / mu * (-Mdot)                                                # d/dt (S + m_a M_c/mu), Mcdot = -Mdot
    paper = (2 * Mc0 / mu) * sum((ma - mb) * g * q for mb, g, q in zip(qm.ms(l), G, p) if mb != ma)
    ok_id &= sp.expand(lhs - paper) == 0
    A = [sp.Symbol(f"A_{i}", positive=True) for i in range(2 * l + 1)]
    on_thr = {g: Ai * (mb * Om - ma * Om) for mb, g, Ai in zip(qm.ms(l), G, A)}   # Gamma_b = A_b (m_b Omega_+ - E), E = m_a Omega_+
    squares = -(2 * Mc0 * Om / mu) * sum(Ai * (ma - mb) ** 2 * q for mb, Ai, q in zip(qm.ms(l), A, p))
    ok_sign &= sp.expand(paper.subs(on_thr) - squares) == 0
SYM("eqn:SpSc-monotonic: d/dt (S + m_a M_c/mu) = (2 M_c0/mu) sum_(b != a) (m_a - m_b) Gamma_b |c_b|^2 from "
    "eqn:master-Sdot and eqn:master-Mdot (l = 1,2,3; Gamma_a drops out identically)", ok_id)
SYM("... <= 0: on the threshold of |a>, Gamma_b = A_b (m_b - m_a) Omega_+ (so Gamma_b > 0 only if m_b > m_a) and the "
    "right-hand side is -(2 M_c0 Omega_+/mu) sum_b A_b (m_a - m_b)^2 |c_b|^2", ok_sign)
okG = True
for (n, l) in ((2, 1), (3, 2)):
    a_th, s_th = uh.threshold(l, al), uh.threshold_sigma(l, al)
    for mb in qm.ms(l):
        Gb = uh.Gamma_nlm(n, l, mb, al, a_th, sigma=s_th)
        Ab = uh.A_nlm(n, l, mb, al, a_th, sigma=s_th)
        okG &= sp.simplify(Gb - Ab * (sp.Integer(mb) / l - 1) * al) == 0          # (m_b Omega_+ - mu) = (m_b/m_a - 1) alpha
SYM("eqn:Gamma_nlm on the threshold of |n l l>: Gamma_(n l m_b) = A_b (m_b/l - 1) alpha, negative for every "
    "m_b < l  ((2,1) and (3,2))", okG)
# the single-state reduction of Sec. 4.2 obeys the same law with S_c = |m'| X M^2/alpha
X, M = sp.symbols("X M", positive=True)
ok = True
for l in (1, 2):
    G = uh.gamma_symbols(l)
    d2 = uh.d2(l)
    j = uh.idx(l, -l)                                                             # m' = -l
    w_ = [d2[uh.idx(l, mm), j] for mm in qm.ms(l)]
    g0 = sum(wi * gi for wi, gi in zip(w_, G))
    g1 = sum(mm * wi * gi for mm, wi, gi in zip(qm.ms(l), w_, G))
    alpha = mu * M
    Sdot = -(2 * X * M ** 2 / alpha) * g1                                         # eqn:dotS-unlocked
    Scdot = l * M ** 2 / alpha * (2 * X * (1 + X) * g0) / (1 + X)                 # d/dt(|m'| X M^2/alpha), eqn:dotX-unlocked
    rhs = (2 * X * M ** 2 / alpha) * sum((l - mm) * wi * gi for mm, wi, gi in zip(qm.ms(l), w_, G))
    ok &= is0(Sdot + Scdot - rhs)
SYM("single-state flow (m' = -l): d/dt (S + S_c) = (2 X M^2/alpha) sum_m (l - m) Gamma_m [d_(m,-l)]^2, i.e. "
    "eqn:SpSc-monotonic with |c_b|^2 = [d_(m_b,-l)]^2  (l = 1, 2)", ok)

# ==========================================================================
# F. eqn:JpL-geometry
# ==========================================================================
eps = sp.Symbol("epsilon", positive=True)                         # epsilon = pi - beta
P = sp.Symbol("P", positive=True)
Lam = Ls - Sc                                                     # m' < 0:  L_* + m' X M^2/alpha = L_* - S_c
J2 = S ** 2 + Lam ** 2 + 2 * S * Lam * sp.cos(sp.pi - eps)        # eqn:unlocked-beta-X solved for J^2
SYM("eqn:unlocked-beta-X at beta = pi - epsilon, m' < 0: J^2 = (S + S_c - L_*)^2 + 2 S (L_* - S_c)(1 - cos(epsilon))",
    sp.simplify(J2 - ((S + Sc - Ls) ** 2 + 2 * S * (Ls - Sc) * (1 - sp.cos(eps)))) == 0)
# J + L_* branch: P = S + S_c - L_* > 0
Jser = sp.series(sp.sqrt(P ** 2 + 2 * S * Lam * (1 - sp.cos(eps))), eps, 0, 6).removeO()
Delta = sp.expand((S + Sc - (Jser + Ls)).subs(Ls, S + Sc - P))    # S + S_c - (J + L_*)
kap = (S * (Sc - Ls) / (2 * (S + Sc - Ls))).subs(Ls, S + Sc - P)  # coefficient of eqn:JpL-geometry
c2, c4 = Delta.coeff(eps, 2), Delta.coeff(eps, 4)
SYM("eqn:JpL-geometry: S + S_c - (J + L_*) = [S (S_c - L_*)/(2 (S + S_c - L_*))] (pi - beta)^2 + O((pi - beta)^4), "
    "for L_* < S + S_c", sp.simplify(c2 - kap) == 0 and Delta.coeff(eps, 0) == 0 and Delta.coeff(eps, 1) == 0)
SYM("first neglected term of eqn:JpL-geometry: -(k/12)(1 + 3 S (L_* - S_c)/(S + S_c - L_*)^2) (pi - beta)^4, "
    "k the coefficient above",
    sp.simplify(c4 + kap / 12 * (1 + 3 * S * (Lam / P ** 2).subs(Ls, S + Sc - P))) == 0)
SYM("mutation test: the coefficient S (S_c - L_*)/(2 (S + S_c + L_*)) is rejected",
    sp.simplify(c2 - (S * (Sc - Ls) / (2 * (S + Sc + Ls))).subs(Ls, S + Sc - P)) != 0)
x, y = sp.symbols("x y", positive=True)                           # 0 < x, y < 1 below
k_mid = sp.simplify((S * (Sc - Ls) / (2 * (S + Sc - Ls))).subs(Ls, Sc + x * S))       # S_c < L_* < S + S_c
k_low = sp.simplify((S * (Sc - Ls) / (2 * (S + Sc - Ls))).subs(Ls, y * Sc))           # L_* < S_c
SYM("sign of eqn:JpL-geometry: for S_c < L_* < S + S_c (L_* = S_c + x S, 0 < x < 1) the coefficient is "
    "-x S/(2(1-x)) < 0; for L_* < S_c (L_* = y S_c, 0 < y < 1) it is S S_c (1-y)/(2 (S + S_c (1-y))) > 0",
    sp.simplify(k_mid + x * S / (2 * (1 - x))) == 0
    and sp.simplify(k_low - S * Sc * (1 - y) / (2 * (S + Sc * (1 - y)))) == 0)
# L_* - J branch (L_* > S + S_c): same coefficient, now positive
Jser2 = sp.series(sp.sqrt(P ** 2 + 2 * S * Lam * (1 - sp.cos(eps))), eps, 0, 4).removeO()   # here P = L_* - S - S_c
Delta2 = sp.expand((S + Sc - (Ls - Jser2)).subs(Ls, S + Sc + P))
kap2 = (S * (Sc - Ls) / (2 * (S + Sc - Ls))).subs(Ls, S + Sc + P)
SYM("companion statement for L_* > S + S_c: S + S_c - (L_* - J) = [same coefficient] (pi - beta)^2 > 0, "
    "so the L_* - J endpoint is approached from above",
    sp.simplify(Delta2.coeff(eps, 2) - kap2) == 0 and sp.simplify(kap2 - S * (S + P) / (2 * P)) == 0)
# aligned branch, m' > 0, beta -> 0
bsm = sp.Symbol("b", positive=True)
Q = sp.Symbol("Q", positive=True)                                 # Q = S + S_c + L_*
Jser3 = sp.series(sp.sqrt(Q ** 2 - 2 * S * (Ls + Sc) * (1 - sp.cos(bsm))), bsm, 0, 4).removeO()
Delta3 = sp.expand(S + Sc - (Jser3 - Ls)).subs(Q, S + Sc + Ls)
SYM("companion statement for the aligned branch (m' > 0): S + S_c - (J - L_*) = "
    "[S (L_* + S_c)/(2 (S + S_c + L_*))] beta^2 > 0",
    sp.simplify(Delta3 - S * (Ls + Sc) / (2 * (S + Sc + Ls)) * bsm ** 2) == 0)
# numerical illustration of eqn:JpL-geometry and of the size of the correction
vals = {S: mp.mpf("0.4"), Sc: mp.mpf("0.3"), Ls: mp.mpf("0.45")}
e0 = mp.mpf("0.05")
Jex = mp.sqrt(vals[S] ** 2 + (vals[Ls] - vals[Sc]) ** 2 - 2 * vals[S] * (vals[Ls] - vals[Sc]) * mp.cos(e0))
exact = vals[S] + vals[Sc] - (Jex + vals[Ls])
lead = vals[S] * (vals[Sc] - vals[Ls]) / (2 * (vals[S] + vals[Sc] - vals[Ls])) * e0 ** 2
ck.num("eqn:JpL-geometry at (S, S_c, L_*) = (0.4, 0.3, 0.45), pi - beta = 0.05: leading term vs exact "
       "(relative correction of order (pi-beta)^2 = 2.5e-3)", lead, exact, rtol=3e-3)

# ==========================================================================
# G. Bookkeeping of the cloud-tilt argument
# ==========================================================================
gdS = sp.Symbol("gamma_dS", positive=True)
tau = sp.Matrix(sp.symbols("tau_x tau_y tau_z", real=True))
taus = sp.Matrix(sp.symbols("taustar_x taustar_y taustar_z", real=True))
Sv = sp.Matrix(sp.symbols("S_x S_y S_z", real=True))
Scv = sp.Matrix(sp.symbols("Sc_x Sc_y Sc_z", real=True))
Lv = sp.Matrix(sp.symbols("L_x L_y L_z", real=True))
Scdot = -tau + taus + gdS * Lv.cross(Scv)                         # eqn:dotSc
Ldot = -taus + gdS * (Sv + Scv).cross(Lv)                         # eqn:dotL
SYM("the tidal torque drops out of d/dt (S_c + L_*) = -tau + gamma_dS S x L_*  (eqn:dotSc + eqn:dotL): the tide "
    "conserves S_c + L_*", (Scdot + Ldot + tau - gdS * Sv.cross(Lv)).applyfunc(sp.expand) == sp.zeros(3, 1)
    and not any(e.has(*taus) for e in (Scdot + Ldot).applyfunc(sp.expand)))
dlt = sp.Symbol("delta", positive=True)
dprime = sp.asin(Sc / Ls * sp.sin(dlt))                           # S_c sin(delta) = L_* sin(delta'): S_c + L_* stays along S
Scv_t = Sc * sp.Matrix([sp.sin(dlt), 0, sp.cos(dlt)])             # cloud tilted by delta from Shat = zhat
Lv_t = -Ls * sp.Matrix([sp.sin(dprime), 0, sp.cos(dprime)])       # orbit anti-aligned, axis -Lhat_* tilted by delta'
ser = sp.series(dprime, dlt, 0, 4).removeO()
SYM("with S_c + L_* kept along the BH spin, a cloud tilt delta moves the orbital axis by "
    "delta' = (S_c/L_*) delta + O(delta^3) in the same direction; for L_* < S_c the cloud lies between the BH spin "
    "and the orbital axis, with cloud-orbit tilt (S_c/L_* - 1) delta",
    sp.simplify((Scv_t + Lv_t)[0]) == 0 and (Scv_t + Lv_t)[1] == 0
    and sp.simplify(ser.coeff(dlt, 1) - Sc / Ls) == 0
    and sp.simplify(ser.coeff(dlt, 3) - Sc * (Sc ** 2 - Ls ** 2) / (6 * Ls ** 3)) == 0)
Tabs = sp.Symbol("T_abs", positive=True)
Tflip = (Sc - Ls) / Ls * Tabs                                     # eqn:T_flip (NOT derived here)
SYM("consistency only (eqn:T_flip is not derived in this script): T_flip > 0 exactly where eqn:JpL-geometry has a "
    "positive coefficient on the J + L_* branch, i.e. for L_* < S_c; both change sign at L_* = S_c",
    sp.simplify(Tflip.subs(Ls, y * Sc) - (1 - y) / y * Tabs) == 0
    and sp.simplify(Tflip.subs(Ls, Sc + x * S) + x * S / (Sc + x * S) * Tabs) == 0)

# ==========================================================================
# H. eqn:unlocked-exhausted-endpoint
# ==========================================================================
Sfin, bfin, cb = sp.symbols("S_f beta_f cb", positive=True)
Jv = Sfin * zh + Ls * Lhat(bfin)                                  # X_f = 0: no cloud spin
sol = sp.solve(sp.Eq(J ** 2, sp.simplify(Jv.dot(Jv)).subs(sp.cos(bfin), cb)), cb)
paper = (J ** 2 - Sfin ** 2 - Ls ** 2) / (2 * Sfin * Ls)          # eqn:unlocked-exhausted-endpoint
SYM("eqn:unlocked-exhausted-endpoint: cos(beta_f) = (J^2 - S_f^2 - L_*^2)/(2 S_f L_*) from J = |S_f + L_*|",
    len(sol) == 1 and sp.simplify(sol[0] - paper) == 0)
SYM("|cos(beta_f)| <= 1 is equivalent to |J - L_*| <= S_f <= J + L_*: "
    "1 - cos^2 = [S_f^2 - (J-L_*)^2][(J+L_*)^2 - S_f^2]/(2 S_f L_*)^2",
    sp.simplify(1 - paper ** 2 - (Sfin ** 2 - (J - Ls) ** 2) * ((J + Ls) ** 2 - Sfin ** 2) / (2 * Sfin * Ls) ** 2) == 0)
# (M_f = (1 + X_0) M_0 for X_f = 0 is M + M_c = M (1 + X) = const, eqn:dotalpha-reduced; nothing to check.)

# ==========================================================================
# I. The area-theorem inequality
# ==========================================================================
Mm, Ss = sp.symbols("M S", positive=True)
area, resid_metric = uh.kerr_horizon_area(Mm, Ss)
SYM("area-theorem inequality: A_H/(8 pi) = M^2 + sqrt(M^4 - S^2) (Kerr horizon area from the metric), so "
    "A_H(M_f, S_f) >= A_H(M_0, S_0) is the inequality printed below eqn:unlocked-exhausted-endpoint",
    resid_metric == 0 and sp.simplify(area / (8 * sp.pi) - (Mm ** 2 + sp.sqrt(Mm ** 4 - Ss ** 2))) == 0)
Md, Sd = sp.symbols("Mdot Sdot", real=True)
root = sp.sqrt(Mm ** 4 - Ss ** 2)
sigma = root / Mm ** 2
Om_MS = (Ss / Mm ** 2) / (2 * Mm * (1 + sigma))                   # Omega_+ = atilde/(2 r_+)
rate = sp.diff(Mm ** 2 + root, Mm) * Md + sp.diff(Mm ** 2 + root, Ss) * Sd
SYM("d/dt [M^2 + sqrt(M^4 - S^2)] = [2 M (1+sigma)/sigma] (Mdot - Omega_+ Sdot): the inequality is respected by the "
    "master equations whenever every populated mode has Gamma_a (m_a Omega_+ - mu) >= 0 (see check_unlocked_evolution.py)",
    sp.simplify(rate - 2 * Mm * (1 + sigma) / sigma * (Md - Om_MS * Sd)) == 0)
a_0, Mf_ = sp.symbols("a_0 M_f", positive=True)                   # a_0 = M_0^2 + sqrt(M_0^4 - S_0^2)
Smax = sp.sqrt(a_0 * (2 * Mf_ ** 2 - a_0))
SYM("solved for the final spin: with a_0 = M_0^2 + sqrt(M_0^4 - S_0^2), the inequality is S_f <= "
    "sqrt(a_0 (2 M_f^2 - a_0)) if a_0 > M_f^2, and no constraint beyond S_f <= M_f^2 otherwise",
    sp.simplify((Mf_ ** 2 + sp.sqrt(Mf_ ** 4 - Smax ** 2)).subs(a_0, Mf_ ** 2 * (1 + x / (1 + x)))
                - Mf_ ** 2 * (1 + x / (1 + x))) == 0
    and sp.simplify(Smax.subs(a_0, Mf_ ** 2) - Mf_ ** 2) == 0)

raise SystemExit(ck.summary())
