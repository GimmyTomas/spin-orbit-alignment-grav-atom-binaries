#!/usr/bin/env python3
"""Sec. 4.4 (sec:unlocked-timescales) -- depletion, alignment and precession
timescales of an unlocked cloud.

The three timescales are leading-order statements near (anti-)alignment, so
they are checked as such: the reduced equations of Sec. 4.2 (eqn:dotX-unlocked,
eqn:dotS-unlocked, eqn:dotbeta-unlocked, eqn:dotvarphi-unlocked, with the
explicit Wigner weights) are expanded around ``beta = 0`` (``m' = +l``) and
``beta = pi`` (``m' = -l``), and the leading terms are compared with
eqn:Tdepl-unlocked, eqn:Talign-unlocked, eqn:Tprec-unlocked.  The first
neglected corrections, and the assumptions that the leading terms rely on
(BH on the threshold of ``|n l l>``, ``Gamma_a = 0``), are made explicit.

In addition, the reduced flow of Sec. 4.2 is integrated numerically with the
widths eqn:Gamma_nlm, to test whether the leading-order statements describe
the actual approach to alignment.

Notation: ``|a> = |n l l>``, ``|b_1> = |n l, l-1>``,
``T_abs = 1/|Gamma_b1|`` on the threshold of ``|a>`` (eqn:T_abs),
``S_c = |m'| X M^2/alpha``.

Run:  python symbolic/check_unlocked_timescales.py
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                    # checklib, unlocked_helpers
sys.path.insert(0, os.path.dirname(HERE))   # gravatom

import numpy as np
import sympy as sp

from checklib.verify import Checker
from checklib import qm
import unlocked_helpers as uh
from unlocked_helpers import beta, t, rat, is0

ck = Checker("Sec. 4.4 -- unlocked depletion, alignment and precession timescales (sec:unlocked-timescales)")
c, s = sp.cos(beta), sp.sin(beta)
half = sp.Rational(1, 2)


def SYM(label, cond, note=""):
    return ck.true(label, cond, kind="SYM ", note=note)


def NUM(label, cond, note=""):
    return ck.true(label, cond, kind="NUM ", note=note)


X, S, Sc, Ls, Tabs, Tlt = sp.symbols("X S S_c L_* T_abs T_lt", positive=True)
tau_ = sp.Symbol("tau", positive=True)      # tau = tan((pi - beta)/2) = 1/t


def at_zero(expr):
    """Value of a trigonometric expression at beta -> 0."""
    return sp.simplify(sp.cancel(rat(expr)).subs(t, 0))


def at_pi(expr):
    """Value of a trigonometric expression at beta -> pi."""
    return sp.simplify(sp.cancel(rat(expr).subs(t, 1 / tau_)).subs(tau_, 0))


def widths(l, mp_, G):
    """(sum_m Gamma_m d^2, sum_m m Gamma_m d^2) for the state |n l m'>."""
    d2 = uh.d2(l)
    j = uh.idx(l, mp_)
    w = [d2[uh.idx(l, m), j] for m in qm.ms(l)]
    return (sum(wi * gi for wi, gi in zip(w, G)), sum(m * wi * gi for m, wi, gi in zip(qm.ms(l), w, G)))


# ==========================================================================
# A. eqn:Tdepl-unlocked
# ==========================================================================
# A1. expansion of the width of a general |n l m'> state around beta = 0
ok_gen, ok_top = True, True
for l in (1, 2, 3):
    G = uh.gamma_symbols(l)
    Gof = lambda m: G[uh.idx(l, m)] if abs(m) <= l else 0
    for mp_ in qm.ms(l):
        g0, _ = widths(l, mp_, G)
        ser = sp.series(sp.cancel(rat(g0)), t, 0, 4).removeO()              # beta^2 = 4 t^2 + O(t^4)
        c2 = ser.coeff(t, 2) / 4                                            # coefficient of beta^2
        target = sp.Rational(1, 4) * ((l * (l + 1) - mp_ * (mp_ + 1)) * (Gof(mp_ + 1) - Gof(mp_))
                                      + (l * (l + 1) - mp_ * (mp_ - 1)) * (Gof(mp_ - 1) - Gof(mp_)))
        ok_gen &= sp.expand(ser.coeff(t, 0) - Gof(mp_)) == 0 and sp.expand(c2 - target) == 0 and ser.coeff(t, 1) == 0
        if mp_ == l:
            ok_top &= sp.expand(c2 - sp.Rational(l, 2) * (Gof(l - 1) - Gof(l))) == 0
SYM("Gamma'_(n l m') = Gamma_m' + (beta^2/4)[(l(l+1)-m'(m'+1))(Gamma_(m'+1)-Gamma_m') + "
    "(l(l+1)-m'(m'-1))(Gamma_(m'-1)-Gamma_m')] + O(beta^4)  (l = 1,2,3, all m')", ok_gen)
SYM("for m' = l: Gamma'_(n l l) = Gamma_a + (l beta^2/2)(Gamma_b1 - Gamma_a) + O(beta^4): the factor |m'| of "
    "eqn:Tdepl-unlocked is the weight l beta^2/2 of |b_1> and is specific to |m'| = l", ok_top)

# A2. eqn:dotX-unlocked on the threshold of |a> (Gamma_a = 0), Gamma_b1 = -1/T_abs
for (n, l) in ((2, 1), (3, 2), (4, 3)):
    G = uh.gamma_symbols(l)
    on_thr = {G[0]: 0, G[1]: -1 / Tabs}
    Xdot_p = (2 * X * (1 + X) * widths(l, l, G)[0]).subs(on_thr)            # eqn:dotX-unlocked, m' = +l
    Xdot_m = (2 * X * (1 + X) * widths(l, -l, G)[0]).subs(on_thr)           # m' = -l (|a>, |b_1> still m = l, l-1)
    lim_p = at_zero(Xdot_p / (-X * s ** 2 / Tabs))
    lim_m = at_pi(Xdot_m / (-X * s ** 2 / Tabs))
    SYM(f"eqn:Tdepl-unlocked, ({n},{l}): with Gamma_a = 0, Xdot -> -(1+X) |m'| X sin^2(beta)/T_abs for beta -> 0 "
        f"(m' = +{l}) and beta -> pi (m' = -{l}); the paper's T_depl = T_abs/|m'| drops the factor 1+X",
        lim_p == l * (1 + X) and lim_m == l * (1 + X))
    if l == 2:
        SYM("mutation test: T_depl = T_abs (no 1/|m'|) is rejected for (3,2) by the same expansion",
            sp.simplify(lim_p / (1 + X) - 1) != 0)

# exact forms and first corrections
G1, G0, Gm1 = uh.gamma_symbols(1)
Xdot21 = (2 * X * (1 + X) * widths(1, 1, [0, -1 / Tabs, Gm1])[0])
rho = sp.Symbol("rho", positive=True)             # rho = Gamma_21-1/Gamma_210 > 0
SYM("(2,1), Gamma_211 = 0, exactly: Xdot = -(1+X) X (sin^2(beta)/T_abs) [1 + (rho/2) tan^2(beta/2)], "
    "rho = Gamma_21-1/Gamma_210",
    is0(Xdot21.subs(Gm1, -rho / Tabs) + (1 + X) * X * s ** 2 / Tabs * (1 + rho / 2 * sp.tan(beta / 2) ** 2)))
al = sp.Symbol("alpha", positive=True)
a1, s1 = uh.threshold(1, al), uh.threshold_sigma(1, al)
rho21 = uh.Gamma_nlm(2, 1, -1, al, a1, sigma=s1) / uh.Gamma_nlm(2, 1, 0, al, a1, sigma=s1)
SYM("(2,1), eqn:Gamma_nlm on eqn:threshold: rho = 2 (1 + 3 atilde^2), so the first neglected correction to "
    "eqn:Tdepl-unlocked is the relative term (1 + 3 atilde^2) beta^2/4",
    sp.simplify(rho21 - 2 * (1 + 3 * a1 ** 2)) == 0)
Q = uh.gamma_symbols(2)
r0 = sp.Symbol("rho_0", positive=True)            # Gamma_320/Gamma_321
ser = sp.series(sp.cancel(rat((2 * X * (1 + X) * widths(2, 2, Q)[0]).subs({Q[0]: 0, Q[1]: -1 / Tabs, Q[2]: -r0 / Tabs})
                              / (-2 * (1 + X) * X * s ** 2 / Tabs))), t, 0, 4).removeO()
a2, s2 = uh.threshold(2, al), uh.threshold_sigma(2, al)
rho32 = uh.Gamma_nlm(3, 2, 0, al, a2, sigma=s2) / uh.Gamma_nlm(3, 2, 1, al, a2, sigma=s2)
SYM("(3,2), Gamma_322 = 0: Xdot = -(1+X) X (2 sin^2(beta)/T_abs) [1 + (3 rho_0/8 - 1/2) beta^2 + ...], "
    "rho_0 = Gamma_320/Gamma_321 = 8 (1 + 3 atilde^2)/(4 - 3 atilde^2) on eqn:threshold (eqn:Gamma_nlm)",
    ser.coeff(t, 0) == 1 and sp.simplify(ser.coeff(t, 2) / 4 - (3 * r0 / 8 - half)) == 0
    and sp.simplify(rho32 - 8 * (1 + 3 * a2 ** 2) / (4 - 3 * a2 ** 2)) == 0)

# A3. how close to the threshold must the BH be?
at = sp.Symbol("atilde", positive=True)
dGa = sp.diff(uh.Gamma_nlm(2, 1, 1, al, at), at)
dGa_thr = sp.simplify(dGa.subs(sp.sqrt(1 - at ** 2), s1).subs(at, a1))
Gb_thr = sp.simplify(uh.Gamma_nlm(2, 1, 0, al, a1, sigma=s1))
ok = (sp.simplify(Gb_thr + al ** 10 / (12 * (1 + 4 * al ** 2))) == 0
      and sp.simplify(dGa_thr / (-Gb_thr) - (1 - 4 * al ** 2) / (4 * al)) == 0)
SYM("assumption behind eqn:Tdepl-unlocked: off threshold Xdot = 2 X (1+X) Gamma_a + ..., with Gamma_211 ~ "
    "[(1-4 alpha^2)/(4 alpha)] (atilde - atilde_th)/T_abs (eqn:Gamma_nlm; T_abs = 12 (1+4 alpha^2)/alpha^10), "
    "so the sin^2(beta) term dominates only if |atilde - atilde_th| << 2 alpha sin^2(beta)/(1 - 4 alpha^2)", ok)

# ==========================================================================
# B. eqn:Talign-unlocked
# ==========================================================================
def betadot_unlocked(l, mp_, G, L):
    """eqn:dotbeta-unlocked with eqn:dotX-unlocked and eqn:dotS-unlocked substituted, in terms of
    S, L_* and S_c = |m'| X M^2/alpha (so X M^2/alpha = S_c/l for |m'| = l)."""
    k = Sc / l                                          # X M^2/alpha
    g0, g1 = widths(l, mp_, G)
    Sdot = -2 * k * g1                                  # eqn:dotS-unlocked
    Lam = L + mp_ * k                                   # L_* + m' X M^2/alpha
    cloud = mp_ * 2 * k * g0                            # (m' M^2/alpha) Xdot/(1+X), eqn:dotX-unlocked
    return (Sdot * (S + Lam * c) + cloud * (Lam + S * c)) / (S * Lam * s)        # eqn:dotbeta-unlocked


def Talign_paper(sgn, L=Ls):
    """eqn:Talign-unlocked, verbatim."""
    return (Sc / S + sgn * Sc / (L + sgn * Sc)) ** -1 * Tabs


for (n, l) in ((2, 1), (3, 2)):
    G = uh.gamma_symbols(l)
    Ga, Gb = sp.symbols("Gamma_a Gamma_b1", real=True)
    # m' = +l, beta -> 0
    Gp = [Ga, Gb] + G[2:]
    rate_p = at_zero(betadot_unlocked(l, l, Gp, Ls) / s)                    # betadot/sin(beta) at beta -> 0
    SYM(f"({n},{l}), m' = +{l}, beta -> 0: betadot/sin(beta) -> S_c [Gamma_b1 (1/S + 1/(L_*+S_c)) + "
        f"Gamma_a (1/S - 1/(L_*+S_c))]  (general spin)",
        sp.simplify(rate_p - Sc * (Gb * (1 / S + 1 / (Ls + Sc)) + Ga * (1 / S - 1 / (Ls + Sc)))) == 0)
    SYM(f"eqn:Talign-unlocked, ({n},{l}), m' > 0: on the threshold (Gamma_a = 0, Gamma_b1 = -1/T_abs) "
        f"betadot = -sin(beta)/T_align (1 + O(beta^2))",
        sp.simplify(rate_p.subs({Ga: 0, Gb: -1 / Tabs}) + 1 / Talign_paper(+1)) == 0)
    # m' = -l, beta -> pi: the BH-frame state with m = +l is |a>, m = l-1 is |b_1>
    Gm = [Ga, Gb] + G[2:]
    rate_m = at_pi(betadot_unlocked(l, -l, Gm, Ls) / s)
    SYM(f"({n},{l}), m' = -{l}, beta -> pi: betadot/sin(beta) -> -S_c [Gamma_b1 (1/S - 1/(L_*-S_c)) + "
        f"Gamma_a (1/S + 1/(L_*-S_c))]  (general spin)",
        sp.simplify(rate_m + Sc * (Gb * (1 / S - 1 / (Ls - Sc)) + Ga * (1 / S + 1 / (Ls - Sc)))) == 0)
    SYM(f"eqn:Talign-unlocked, ({n},{l}), m' < 0: on the threshold d(pi - beta)/dt = -sin(beta)/T_align, i.e. "
        f"betadot = +sin(beta)/T_align: the relation 'betadot ~ -sin(beta)/T_align' of the text holds for m' < 0 "
        f"only after beta -> pi - beta (the convention stated in Sec. 3.6)",
        sp.simplify(rate_m.subs({Ga: 0, Gb: -1 / Tabs}) - 1 / Talign_paper(-1)) == 0)
    if l == 1:
        SYM("mutation test: eqn:Talign-unlocked with sgn(m') -> +1 is rejected for m' < 0, and with the opposite "
            "overall sign for m' > 0",
            sp.simplify(rate_m.subs({Ga: 0, Gb: -1 / Tabs}) - 1 / Talign_paper(+1)) != 0
            and sp.simplify(rate_p.subs({Ga: 0, Gb: -1 / Tabs}) - 1 / Talign_paper(+1)) != 0)
        # first neglected correction, (2,1) on threshold
        expr = rat(betadot_unlocked(1, 1, [0, -1 / Tabs, -rho / Tabs], Ls) / s) * Talign_paper(+1)
        k2 = sp.simplify(sp.series(sp.cancel(expr), t, 0, 3).removeO().coeff(t, 2) / 4)
        target = -(1 + (rho / 4 - S / (2 * (S + Ls + Sc))))          # hand expansion, see comment below
        # by hand: g0 = (beta^2/2) G_0 [1 - beta^2/3 + rho beta^2/8], Sdot = 2 S_c (beta^4/16) rho G_0,
        # Lam + S cos = (Lam + S) - S beta^2/2, sin^2 = beta^2 (1 - beta^2/3)  =>  k = rho/4 - S/(2 (S + Lam))
        SYM("(2,1), m' = +1, on threshold: betadot = -(sin(beta)/T_align)[1 + k beta^2 + ...] with "
            "k = rho/4 - S/(2 (S + L_* + S_c)), rho = Gamma_21-1/Gamma_210 = 2(1 + 3 atilde^2): first neglected term",
            sp.simplify(-1 + k2 - target) == 0)

x, y, P = sp.symbols("x y P", positive=True)
inv_m = 1 / Talign_paper(-1)
SYM("eqn:Talign-unlocked, limits: T_align -> (S/S_c) T_abs for L_* -> oo and -> T_abs/(1 + S_c/S) for L_* -> 0, "
    "for both signs of m'",
    all(sp.simplify(sp.limit(Talign_paper(sg), Ls, sp.oo) - S / Sc * Tabs) == 0
        and sp.simplify(Talign_paper(sg).subs(Ls, 0) - Tabs / (1 + Sc / S)) == 0 for sg in (+1, -1)))
SYM("eqn:Talign-unlocked, m' < 0: 1/T_align = S_c (L_* - S - S_c)/(S (L_* - S_c) T_abs); negative for "
    "S_c < L_* < S + S_c (L_* = S_c + x S, 0<x<1: -S_c (1-x)/(x S T_abs)), positive for L_* < S_c and for "
    "L_* > S + S_c",
    sp.simplify(inv_m - Sc * (Ls - S - Sc) / (S * (Ls - Sc) * Tabs)) == 0
    and sp.simplify(inv_m.subs(Ls, Sc + x * S) + Sc * (1 - x) / (x * S * Tabs)) == 0
    and sp.simplify(inv_m.subs(Ls, y * Sc) - (S + (1 - y) * Sc) / (S * (1 - y) * Tabs)) == 0
    and sp.simplify(inv_m.subs(Ls, S + Sc + P) - Sc * P / (S * (S + P) * Tabs)) == 0)
# independent route: eqn:JpL-geometry + eqn:SpSc-monotonic
ok = True
for l in (1, 2):
    G = uh.gamma_symbols(l)
    d2 = uh.d2(l)
    j = uh.idx(l, -l)
    lhs = (2 * Sc / l) * sum((l - m) * G[uh.idx(l, m)] * d2[uh.idx(l, m), j] for m in qm.ms(l))  # d/dt (S + S_c)
    ok &= sp.simplify(at_pi(lhs / s ** 2) - Sc * G[1]) == 0
kJpL = S * (Sc - Ls) / (2 * (S + Sc - Ls))                         # coefficient of eqn:JpL-geometry
SYM("independent route (m' < 0): d/dt (S + S_c) -> S_c Gamma_b1 (pi-beta)^2 (eqn:SpSc-monotonic for the single state) "
    "and S + S_c - (J + L_*) = k (pi-beta)^2 (eqn:JpL-geometry) give d(pi-beta)/dt = -(pi-beta) S_c/(2 k T_abs), "
    "which is eqn:Talign-unlocked", ok and sp.simplify(Sc / (2 * kJpL * Tabs) - inv_m) == 0)

# ==========================================================================
# C. eqn:Tprec-unlocked
# ==========================================================================
def phidot_LT(sgn, J, L=Ls):
    """eqn:dotvarphi-unlocked without the geodetic term; m' X M^2/alpha = sgn S_c."""
    return J / (L + sgn * Sc) * (sgn * Sc / (S * Tlt))


def Tprec_paper(sgn, L=Ls):
    """eqn:Tprec-unlocked, verbatim: (T_align/T_abs) T_lt."""
    return Talign_paper(sgn, L) / Tabs * Tlt


Qs = sp.Symbol("Q", positive=True)                                                  # Q = S + S_c + L_* = J(beta = 0)
J2 = S ** 2 + (Ls + Sc) ** 2 + 2 * S * (Ls + Sc) * c                                # eqn:unlocked-J squared, m' > 0
Jb = sp.sqrt(Qs ** 2 - 2 * S * (Ls + Sc) * (1 - c))
ok_J = sp.expand(J2 - (Jb ** 2).subs(Qs, S + Sc + Ls)) == 0
prod = sp.simplify(phidot_LT(+1, Jb) * Tprec_paper(+1))                             # phidot T_prec
SYM("eqn:Tprec-unlocked, m' > 0: phidot T_prec = J(beta)/(S + S_c + L_*), exactly 1 at beta = 0 "
    "(geodetic term dropped)",
    ok_J and sp.simplify(prod - Jb / (S + Sc + Ls)) == 0
    and sp.simplify((Jb / Qs).subs(beta, 0) - 1) == 0)
b_ = sp.Symbol("b", positive=True)
ser = sp.series((Jb / Qs).subs(beta, b_), b_, 0, 3).removeO()
SYM("... for small beta: phidot T_prec = 1 - S (L_*+S_c) beta^2/(2 (S+L_*+S_c)^2) + ...: the only approximations in "
    "eqn:Tprec-unlocked are beta -> 0 in J and the neglect of gamma_dS",
    sp.simplify(ser - (1 - S * (Ls + Sc) * b_ ** 2 / (2 * Qs ** 2))) == 0)
# m' < 0, beta = pi: J = |S + S_c - L_*| (eqn:unlocked-J), in the three regimes of L_*
JpiA = P                                                                            # L_* = S + S_c + P   (L_* - J branch)
JpiB = (1 - x) * S                                                                  # L_* = S_c + x S, 0 < x < 1
JpiC = S + (1 - y) * Sc                                                             # L_* = y S_c, 0 < y < 1   (J + L_* branch)
okJ = all(sp.expand((S ** 2 + (Ls - Sc) ** 2 - 2 * S * (Ls - Sc)).subs(Ls, L_) - J_ ** 2) == 0
          for L_, J_ in ((S + Sc + P, JpiA), (Sc + x * S, JpiB), (y * Sc, JpiC)))
resA = sp.simplify((phidot_LT(-1, JpiA) * Tprec_paper(-1)).subs(Ls, S + Sc + P))
resB = sp.simplify((phidot_LT(-1, JpiB) * Tprec_paper(-1)).subs(Ls, Sc + x * S))
resC = sp.simplify((phidot_LT(-1, JpiC) * Tprec_paper(-1)).subs(Ls, y * Sc))
SYM("eqn:Tprec-unlocked, m' < 0, beta = pi: phidot T_prec = -1 for L_* > S + S_c and +1 for L_* < S + S_c, i.e. "
    "|phidot| = 1/|T_prec| exactly, with phidot = -sgn(L_* - S - S_c)/T_prec",
    okJ and resA == -1 and resB == 1 and resC == 1)
gdS = sp.Symbol("gamma_dS", positive=True)
sig = sp.Symbol("sigma_c", real=True, nonzero=True)
full = 1 / (Ls + sig) * (gdS * Ls + sig / (S * Tlt))                                # eqn:dotvarphi-unlocked / J
SYM("neglected in eqn:Tprec-unlocked: the geodetic term, of relative size gamma_dS L_* S T_lt/(m' X M^2/alpha)",
    sp.simplify(full / (sig / ((Ls + sig) * S * Tlt)) - (1 + gdS * Ls * S * Tlt / sig)) == 0)

# ==========================================================================
# D. Do the leading-order statements describe the reduced flow of Sec. 4.2?
#    (numerical integration with eqn:Gamma_nlm, E = mu, units M_0 = 1)
# ==========================================================================
def kappa(m, a):
    """eqn:kappa."""
    return (m * m + 4 * a * a) ** 2 / (m * m * (m * m - 4 * a * a))


def Tabs_num(n, l, a_now, M_now):
    """T_abs = 1/|Gamma_b1| on the threshold of |n l l> (eqn:T_abs) at the current alpha and M."""
    return M_now / abs(uh.gamma_num(n, l, l - 1, a_now, 4 * l * a_now / (l * l + 4 * a_now * a_now)))


def Talign_num(sgn, S_, Sc_, L_, Tabs_):
    """eqn:Talign-unlocked."""
    return Tabs_ / (Sc_ / S_ + sgn * Sc_ / (L_ + sgn * Sc_))


def Xf_locked_num(a0_, X0_, m_, Sigma_):
    """eqn:Xf-locked with m_a -> |m'|, |J - L_*| -> Sigma (M_0 = 1)."""
    D = 1 + X0_ - a0_ * Sigma_ / m_
    return (1 + X0_) / (2 * D) * (1 + math.sqrt(1 - 16 * a0_ ** 2 / m_ ** 2 * D ** 2)) - 1


def approach(n, l, a0_, X0_, b0_, L_, n_e=25.0):
    """Start on the threshold of |n l l> at obliquity b0_ with m' = +l and integrate for n_e alignment times."""
    at0 = 4 * l * a0_ / (l * l + 4 * a0_ * a0_)
    Sc0 = l * X0_ / a0_
    Ta0 = Talign_num(+1, at0, Sc0, L_, Tabs_num(n, l, a0_, 1.0))
    out = uh.unlocked_flow(n, l, l, a0_, X0_, at0, b0_, L_, n_e * Ta0, n_out=6001)
    Tab = np.array([Tabs_num(n, l, a, M_) for a, M_ in zip(out["alpha"], out["M"])])
    paper_rate = -out["X"] * np.sin(out["beta"]) ** 2 * l / Tab             # Xdot ~ -X sin^2(beta)/T_depl, T_depl = T_abs/|m'|
    dX_paper = float(np.sum(0.5 * (paper_rate[1:] + paper_rate[:-1]) * np.diff(out["t"])))
    dX_true = out["X"][-1] - X0_
    J = math.sqrt(at0 ** 2 + (L_ + Sc0) ** 2 + 2 * at0 * (L_ + Sc0) * math.cos(b0_))   # eqn:J-unlocked
    Xf = Xf_locked_num(a0_, X0_, l, J - L_)                                 # eqn:Xf-locked + eqn:branches (1st)
    Scs = l * out["X"] * out["M"] ** 2 / out["alpha"]
    Tal = np.array([Talign_num(+1, S_, c_, L_, T_) for S_, c_, T_ in zip(out["S"], Scs, Tab)])
    inst = out["Xdot"] / np.where(paper_rate != 0, paper_rate, np.nan)      # Xdot / (-X sin^2 beta/T_depl)
    return dict(out=out, dX_true=dX_true, dX_paper=dX_paper, Xf=Xf, Ta0=Ta0, Talign=Tal, inst=inst)


r21 = approach(2, 1, 0.05, 0.03, 0.1, 5.0)
r21b = approach(2, 1, 0.2, 0.05, 0.1, 5.0)
r32 = approach(3, 2, 0.1, 0.03, 0.1, 5.0)

for name, r, l in (("(2,1), alpha_0 = 0.05", r21, 1), ("(3,2), alpha_0 = 0.1", r32, 2)):
    o = r["out"]
    NUM(f"flow {name}: started on threshold at beta_0 = 0.1 the system aligns (beta < 1e-4 after 25 T_align) and ends "
        f"on the threshold with the X_f of eqn:Xf-locked + eqn:J-unlocked + eqn:branches",
        o["beta"][-1] < 1e-4 and abs(r["dX_true"] / (r["Xf"] - o["X"][0]) - 1) < 1e-4,
        note=f"X_0 - X_f: flow {-r['dX_true']:.6e}, conservation laws {o['X'][0] - r['Xf']:.6e}")
    # alignment rate: -d ln(beta)/dt against 1/T_align(t), for 0.5 < t/T_align < 6
    sel = (o["t"] > 0.5 * r["Ta0"]) & (o["t"] < 6 * r["Ta0"])
    rate = -np.gradient(np.log(np.sin(o["beta"][sel])), o["t"][sel])
    dev = np.max(np.abs(rate * r["Talign"][sel] - 1))
    NUM(f"flow {name}: eqn:Talign-unlocked is the e-folding time of beta (|T_align dln(sin beta)/dt + 1| < 2% over "
        f"0.5 < t/T_align < 6)", dev < 0.02, note=f"max deviation {dev:.2e}")
    NUM(f"flow {name}: at t = 0 (BH exactly on threshold) Xdot/(-X sin^2(beta)/T_depl) = (1+X)(1+O(beta^2)), "
        f"T_depl = T_abs/|m'|: the literal statement of eqn:Tdepl-unlocked",
        abs(r["inst"][0] / (1 + o["X"][0]) - 1) < 0.01, note=f"ratio {r['inst'][0]:.4f}")

ratio21, ratio21b, ratio32 = (r["dX_true"] / r["dX_paper"] for r in (r21, r21b, r32))
ck.num("flow (2,1), alpha_0 = 0.05: total depletion during the approach to alignment / integral of "
       "-X sin^2(beta)/T_depl with T_depl = T_abs/|m'|  (paper: 1; neglected: O(alpha^2, X), see kappa (1+X) below)",
       ratio21, 1.0, rtol=0.10)
# Caveat (recorded as a [NOTE], not as a failure): eqn:Tdepl-unlocked is the *instantaneous* rate for a BH sitting
# exactly on the threshold of the dominant state (verified literally above).  Along the flow the absorption of |b_1>
# moves the BH off that threshold at the same order sin^2(beta), and the time-integrated depletion differs from the
# integral of -X sin^2(beta)/T_depl by the factor kappa (1+X)/|m'| verified by the three checks that follow: ~1 for
# |211> at small alpha, but ~1/2 for |322> (absorbing |321> spins the BH above the |322> threshold and |322> regrows).
ck.note("eqn:Tdepl-unlocked (Sec. 4.4): T_depl = T_abs/|m'| for a dominant state \"generically living away from "
        "the superradiant threshold\"",
        note="the rate -X sin^2(beta)/T_depl holds only instantaneously, with the BH exactly on the threshold of |a> "
             "(checked above); along the approach to alignment the absorption of |b_1> moves the BH off it, and the total "
             "depletion is kappa (1+X)/|m'| times the integral of X sin^2(beta)/T_depl: "
             f"{ratio21:.2f} (|211>, alpha_0 = 0.05), {ratio21b:.2f} (|211>, alpha_0 = 0.2), {ratio32:.2f} (|322>, "
             "alpha_0 = 0.1, where |322> regrows and depletion stalls), i.e. an effective T_abs/[kappa (1+X)], "
             "independent of |m'|")
for name, ratio, l, a0_, X0_ in (("(2,1), alpha_0 = 0.05", ratio21, 1, 0.05, 0.03),
                                 ("(2,1), alpha_0 = 0.2", ratio21b, 1, 0.2, 0.05),
                                 ("(3,2), alpha_0 = 0.1", ratio32, 2, 0.1, 0.03)):
    ck.num(f"flow {name}: the same ratio equals kappa (1+X)/|m'| (kappa of eqn:kappa with m_a -> |m'|), as implied by "
           f"J conservation between two states on the threshold; i.e. the effective T_depl is T_abs/kappa, "
           f"independent of |m'|", ratio, kappa(l, a0_) * (1 + X0_) / l, rtol=0.02)
late = (r32["out"]["t"] > 2 * r32["Ta0"]) & (r32["out"]["t"] < 6 * r32["Ta0"])
NUM("flow (3,2): for 2 < t/T_align < 6 the instantaneous Xdot/(-X sin^2(beta)/T_depl) is no longer ~1 "
    "(|ratio| < 0.25: depletion has stalled although beta is still decaying)",
    np.nanmax(np.abs(r32["inst"][late])) < 0.25,
    note=f"range [{np.nanmin(r32['inst'][late]):.3f}, {np.nanmax(r32['inst'][late]):.3f}]")
late = (r21b["out"]["t"] > 2 * r21b["Ta0"]) & (r21b["out"]["t"] < 6 * r21b["Ta0"])
NUM("flow (2,1), alpha_0 = 0.2: for 2 < t/T_align < 6 the instantaneous ratio exceeds 4 and keeps growing (the BH has "
    "dropped below the |211> threshold and Xdot ~ 2 X Gamma_211 dominates): 'Xdot ~ -X sin^2(beta)/T_depl' is a "
    "statement about the first alignment time only",
    np.nanmin(r21b["inst"][late]) > 4, note=f"min {np.nanmin(r21b['inst'][late]):.1f}")

# anti-aligned side: sign statement "T_align < 0 for S_c < L_* < S + S_c: the system moves away from anti-alignment"
def away(a0_, X0_, L_, eps0=0.01):
    at0 = 4 * a0_ / (1 + 4 * a0_ * a0_)
    Sc0 = X0_ / a0_
    Ta = Talign_num(-1, at0, Sc0, L_, Tabs_num(2, 1, a0_, 1.0))
    out = uh.unlocked_flow(2, 1, -1, a0_, X0_, at0, math.pi - eps0, L_, 0.5 * abs(Ta), n_out=201)
    e = math.pi - out["beta"]
    rate = np.gradient(np.log(e), out["t"])[1:20].mean()              # d ln(pi - beta)/dt at early times
    return at0, Sc0, Ta, rate


at0, Sc0, Ta, rate = away(0.1, 0.05, 0.7)                             # S_c = 0.5 < L_* = 0.7 < S + S_c = 0.885
NUM("flow (2,1), m' = -1, S_c < L_* < S + S_c: pi - beta grows, at the rate -1/T_align of eqn:Talign-unlocked "
    "(T_align < 0)", Sc0 < 0.7 < at0 + Sc0 and Ta < 0 and rate > 0 and abs(rate * (-Ta) - 1) < 0.02,
    note=f"measured rate x |T_align| = {rate * (-Ta):.4f}")
at0, Sc0, Ta, rate = away(0.1, 0.05, 1.5)                             # L_* > S + S_c
NUM("flow (2,1), m' = -1, L_* > S + S_c: pi - beta decays at the rate 1/T_align (T_align > 0)",
    1.5 > at0 + Sc0 and Ta > 0 and rate < 0 and abs(-rate * Ta - 1) < 0.02,
    note=f"measured rate x T_align = {-rate * Ta:.4f}")
at0, Sc0, Ta, rate = away(0.1, 0.05, 0.3)                             # L_* < S_c (single-state flow is attracted)
NUM("flow (2,1), m' = -1, L_* < S_c: within the single-state reduction pi - beta decays at the rate 1/T_align "
    "(T_align > 0); the instability of this branch (eqn:T_flip) is outside the reduction",
    0.3 < Sc0 and Ta > 0 and rate < 0 and abs(-rate * Ta - 1) < 0.02,
    note=f"measured rate x T_align = {-rate * Ta:.4f}")

raise SystemExit(ck.summary())
