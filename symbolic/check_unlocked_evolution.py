#!/usr/bin/env python3
"""Sec. 4.2 (sec:unlocked-bh-backreaction) -- backreaction and evolution of an
unlocked cloud, i.e. a cloud in a pure orbit-aligned state ``|n l m'>``.

Derived from the Sec. 2 definitions and master equations:

* eqn:rotated-nlm (amplitudes ``c_m = d_{mm'}``), eqn:cloud-observables;
* eqn:master-Mdot, eqn:master-Sdot, mass conservation (eqn:dotalpha-reduced);
* eqn:torques (literal double sum over states), eqn:dotS, eqn:dotSc, eqn:dotL;
* eqn:azimuth-rate and eqn:master-varphi;
* the Kerr metric (horizon area) for the area-theorem footnote.

Verified here: eqn:dotX-unlocked, eqn:dotS-unlocked, the factorisation of
``Gamma'`` with the effective ``mbar``, eqn:dotS-on-dotM=0 and its footnote,
eqn:unlocked-J, eqn:unlocked-beta-X, eqn:dotbeta-unlocked (three independent
routes), eqn:dotbeta-unlocked-reservoir, the cloud spin components, the
``tau_y`` computation, eqn:dotvarphi-unlocked and its limits.

Run:  python symbolic/check_unlocked_evolution.py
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
from unlocked_helpers import beta, rat, is0

ck = Checker("Sec. 4.2 -- backreaction and evolution of an unlocked cloud (sec:unlocked-bh-backreaction)")
c, s = sp.cos(beta), sp.sin(beta)
half = sp.Rational(1, 2)


def SYM(label, cond, note=""):
    return ck.true(label, cond, kind="SYM ", note=note)


def NUM(label, cond, note=""):
    return ck.true(label, cond, kind="NUM ", note=note)


X, M, mu, Mc0, Mtot, S, Ls = sp.symbols("X M mu M_c0 M_tot S L_*", positive=True)
alpha = mu * M                                    # alpha = mu M
Tlt, gdS, E0 = sp.symbols("T_lt gamma_dS E_nl0", positive=True)

# ==========================================================================
# A. Observables of a pure |n l m'> state; eqn:dotX-unlocked, eqn:dotS-unlocked
# ==========================================================================
G0sum, G1sum = {}, {}                             # sum_m Gamma_m d^2,  sum_m m Gamma_m d^2
for l in (1, 2, 3):
    Lx, Ly, Lz = qm.L_matrices(l)
    G = uh.gamma_symbols(l)
    d2 = uh.d2(l)
    ok_spin, ok_X, ok_S = True, True, True
    for mp_ in qm.ms(l):
        cv = uh.primed_state(l, mp_)              # c_m = d_{m m'}  (eqn:rotated-nlm), unit norm
        ev = lambda O: (cv.H * O * cv)[0]
        # eqn:cloud-observables with M_c = M_c0 sum|c|^2 = X M:  S_c = (M_c0/mu) <c|L|c>
        Sc = [X * M / mu * ev(O) for O in (Lx, Ly, Lz)]
        paper = [mp_ * X * M ** 2 / alpha * s, 0, mp_ * X * M ** 2 / alpha * c]       # (m' X M^2/alpha) Lhat_*
        ok_spin &= all(is0(a - b) for a, b in zip(Sc, paper)) and is0(ev(sp.eye(2 * l + 1)) - 1)
        pops = [cv[uh.idx(l, m)] ** 2 for m in qm.ms(l)]                              # |c_m|^2
        j = uh.idx(l, mp_)
        g0 = sum(G[uh.idx(l, m)] * d2[uh.idx(l, m), j] for m in qm.ms(l))
        g1 = sum(m * G[uh.idx(l, m)] * d2[uh.idx(l, m), j] for m in qm.ms(l))
        G0sum[(l, mp_)], G1sum[(l, mp_)] = g0, g1
        # eqn:master-Mdot with M_c0 = M_c = M_tot - M at this instant; X = (M_tot - M)/M
        Mdot = -2 * (Mtot - M) * sum(g * p for g, p in zip(G, pops))
        Xdot = (sp.diff((Mtot - M) / M, M) * Mdot).subs(Mtot, M * (1 + X))
        ok_X &= is0(Xdot - 2 * X * (1 + X) * g0)                                      # eqn:dotX-unlocked
        # eqn:master-Sdot with M_c0 = X M, mu = alpha/M
        Sdot = -(2 * X * M / mu) * sum(m * g * p for m, g, p in zip(qm.ms(l), G, pops))
        ok_S &= is0(Sdot - (-(2 * X * M ** 2 / alpha) * g1))                          # eqn:dotS-unlocked
    SYM(f"l={l}: pure |n l m'> has S_c = (m' X M^2/alpha) Lhat_*, i.e. S_cx = (m' X M^2/alpha) sin(beta), "
        f"S_cy = 0, S_cz = (m' X M^2/alpha) cos(beta)  (all m')", ok_spin)
    SYM(f"eqn:dotX-unlocked, l={l}: Xdot = 2 X (1+X) sum_m Gamma_nlm [d_mm']^2 from eqn:master-Mdot and "
        f"M + M_c = const (all m')", ok_X)
    SYM(f"eqn:dotS-unlocked, l={l}: Sdot = -(2 X M^2/alpha) sum_m m Gamma_nlm [d_mm']^2 from eqn:master-Sdot (all m')",
        ok_S)
# mutation: the factor (1+X) of eqn:dotX-unlocked is needed
l, mp_ = 1, 1
cv = uh.primed_state(l, mp_)
G = uh.gamma_symbols(l)
Mdot = -2 * (Mtot - M) * sum(g * cv[i] ** 2 for i, g in enumerate(G))
Xdot = (sp.diff((Mtot - M) / M, M) * Mdot).subs(Mtot, M * (1 + X))
SYM("mutation test: Xdot = 2 X Gamma' (without the factor 1+X) is rejected", not is0(Xdot - 2 * X * G0sum[(1, 1)]))

# ==========================================================================
# B. Gamma' = (sum d^2 A)(mbar Omega_+ - E) and eqn:dotS-on-dotM=0
# ==========================================================================
Om, En = sp.symbols("Omega_+ E", positive=True)
for l in (1, 2):
    A = [sp.Symbol(f"A_{i}", positive=True) for i in range(2 * l + 1)]       # A_nlm > 0, m = l..-l
    d2 = uh.d2(l)
    ok_fac, ok_dS, ok_exact, ok_mut = True, True, True, True
    for mp_ in qm.ms(l):
        j = uh.idx(l, mp_)
        w = [d2[uh.idx(l, m), j] for m in qm.ms(l)]
        norm = sum(wi * Ai for wi, Ai in zip(w, A))
        mbar = sum(m * wi * Ai for m, wi, Ai in zip(qm.ms(l), w, A)) / norm          # definition of mbar
        Gam = [Ai * (m * Om - En) for m, Ai in zip(qm.ms(l), A)]                     # Gamma = A (m Omega_+ - E)
        Gp = sum(wi * gi for wi, gi in zip(w, Gam))
        ok_fac &= is0(Gp - norm * (mbar * Om - En))
        Sdot = -(2 * X * M / mu) * sum(m * wi * gi for m, wi, gi in zip(qm.ms(l), w, Gam))   # eqn:dotS-unlocked
        paper = -(2 * X * M * Om / mu) * sum(Ai * wi * (m - mbar) ** 2 for m, wi, Ai in zip(qm.ms(l), w, A))
        ok_dS &= is0(Sdot.subs(En, mbar * Om) - paper)                               # eqn:dotS-on-dotM=0
        ok_mut &= not is0(Sdot.subs(En, mbar * Om) + paper)
        # exact version: keep the hyperfine splitting, E_nlm = E_nl0 + m/T_lt
        Gam_x = [Ai * (m * Om - E0 - m / Tlt) for m, Ai in zip(qm.ms(l), A)]
        Gp_x = sum(wi * gi for wi, gi in zip(w, Gam_x))
        Om_eff = Om - 1 / Tlt
        Sdot_x = -(2 * X * M / mu) * sum(m * wi * gi for m, wi, gi in zip(qm.ms(l), w, Gam_x))
        ok_exact &= is0(Gp_x - norm * (mbar * Om_eff - E0))
        ok_exact &= is0(Sdot_x.subs(E0, mbar * Om_eff)
                        + (2 * X * M * Om_eff / mu) * sum(Ai * wi * (m - mbar) ** 2 for m, wi, Ai in zip(qm.ms(l), w, A)))
    SYM(f"l={l}: Gamma' = (sum_m [d_mm']^2 A_nlm)(mbar Omega_+ - E) with mbar as defined below eqn:dotS-unlocked (all m')",
        ok_fac)
    SYM(f"eqn:dotS-on-dotM=0, l={l}: Sdot|_(E = mbar Omega_+) = -(2 M_c Omega_+/mu) sum_m A_nlm [d_mm']^2 (m-mbar)^2 "
        f"(all m')", ok_dS)
    if l == 1:
        SYM("mutation test: eqn:dotS-on-dotM=0 with the opposite sign is rejected", ok_mut)
    SYM(f"l={l}: the common-E approximation is not needed: with E_nlm = E_nl0 + m/T_lt both statements hold exactly "
        f"with Omega_+ -> Omega_+ - 1/T_lt and E -> E_nl0", ok_exact)

# A_nlm > 0, so every term of eqn:dotS-on-dotM=0 is <= 0
al_, at_ = sp.symbols("alpha atilde", positive=True)
okA = True
for (n, l) in ((2, 1), (3, 2)):
    for m in qm.ms(l):
        g_paper = sp.Mul(*[k ** 2 * (1 - at_ ** 2) + (at_ * m - 2 * uh.r_plus(at_) * al_) ** 2 for k in range(1, l + 1)])
        g_sq = sp.Mul(*[k ** 2 * (1 - at_ ** 2) + 4 * uh.r_plus(at_) ** 2 * (m * uh.Omega_plus(at_) - al_) ** 2
                        for k in range(1, l + 1)])
        okA &= sp.simplify(g_paper - g_sq) == 0
        okA &= sp.simplify(uh.Gamma_nlm(n, l, m, al_, at_) - uh.A_nlm(n, l, m, al_, at_) * (m * uh.Omega_plus(at_) - al_)) == 0
SYM("eqn:Gamma_nlm = A_nlm (m Omega_+ - E) with A_nlm = (positive prefactor) x prod_k [k^2(1-atilde^2) + "
    "4 r_+^2 (m Omega_+ - E)^2] > 0 for atilde < 1  ((2,1) and (3,2))", okA)

# the sum has a single nonzero term only at beta = 0, pi (variance of m is sin^2(beta)[l(l+1)-m'^2]/2 > 0 otherwise)
ok_var, ok_ends = True, True
for l in (1, 2, 3):
    d2 = uh.d2(l)
    dim = 2 * l + 1
    flip = sp.Matrix(dim, dim, lambda i, j: 1 if i + j == dim - 1 else 0)
    ok_ends &= d2.subs(beta, 0) == sp.eye(dim) and d2.subs(beta, sp.pi) == flip
    for mp_ in qm.ms(l):
        j = uh.idx(l, mp_)
        w = [d2[uh.idx(l, m), j] for m in qm.ms(l)]
        var = sum(m ** 2 * wi for m, wi in zip(qm.ms(l), w)) - sum(m * wi for m, wi in zip(qm.ms(l), w)) ** 2
        ok_var &= is0(var - s ** 2 * (l * (l + 1) - mp_ ** 2) / 2)
SYM("eqn:dotS-on-dotM=0 vanishes only at beta = 0, pi: [d_mm']^2 has variance sin^2(beta)[l(l+1)-m'^2]/2 > 0 in m "
    "for 0 < beta < pi (at least two terms), and is a single term (m = m' or m = -m') at beta = 0, pi  (l = 1,2,3)",
    ok_var and ok_ends)

# numerical illustration with eqn:Gamma_nlm (E = mu): the effective threshold mbar Omega_+ = mu and the sign of Sdot there
mp.mp.dps = 30
ok_eff, notes = True, []
for (n, l, a0, bdeg) in ((2, 1, sp.Rational(1, 10), 60), (3, 2, sp.Rational(1, 5), 40)):
    w = [sp.N(uh.d2(l)[uh.idx(l, m), 0].subs(beta, sp.rad(bdeg)), 40) for m in qm.ms(l)]      # m' = +l
    Gf = [sp.lambdify(at_, uh.Gamma_nlm(n, l, m, a0, at_), "mpmath") for m in qm.ms(l)]
    Af = [sp.lambdify(at_, uh.A_nlm(n, l, m, a0, at_), "mpmath") for m in qm.ms(l)]
    Gp = lambda x_: sum(mp.mpf(wi) * g(x_) for wi, g in zip(w, Gf))
    thr = mp.mpf(uh.threshold(l, a0))
    x0 = mp.findroot(Gp, (thr, mp.mpf("0.999999")), solver="anderson")       # Gamma' = 0  (Mdot = 0)
    Om0 = x0 / (2 * (1 + mp.sqrt(1 - x0 ** 2)))
    Av = [a(x0) for a in Af]
    mbar0 = sum(m * wi * ai for m, wi, ai in zip(qm.ms(l), w, Av)) / sum(wi * ai for wi, ai in zip(w, Av))
    Sdot0 = -sum(m * wi * g(x0) for m, wi, g in zip(qm.ms(l), w, Gf))        # eqn:dotS-unlocked / (2 X M^2/alpha)
    rhs0 = -Om0 * sum(ai * wi * (m - mbar0) ** 2 for m, wi, ai in zip(qm.ms(l), w, Av))   # eqn:dotS-on-dotM=0, same units
    ok_eff &= (thr < x0 < 1 and abs(mbar0 * Om0 / mp.mpf(a0) - 1) < mp.mpf(10) ** -20
               and abs(Sdot0 / rhs0 - 1) < mp.mpf(10) ** -20 and Sdot0 < 0)
    notes.append(f"({n},{l}) alpha={float(a0)} beta={bdeg}deg: atilde={float(x0):.4f} (threshold {float(thr):.4f}), "
                 f"mbar={float(mbar0):.4f}")
NUM("eqn:Gamma_nlm, examples: the root of Gamma' = 0 in the spin satisfies mbar Omega_+ = mu, lies above the "
    "threshold of |n l l>, and there Sdot of eqn:dotS-unlocked equals eqn:dotS-on-dotM=0 and is negative",
    ok_eff, note="; ".join(notes))

# ==========================================================================
# C. Footnote: the area theorem
# ==========================================================================
area, resid = uh.kerr_horizon_area(M, S)
SYM("Kerr horizon area from the Boyer-Lindquist metric: A_H = 8 pi M r_+ = 8 pi (M^2 + sqrt(M^4 - S^2))",
    resid == 0 and sp.simplify(area - 8 * sp.pi * (M ** 2 + sp.sqrt(M ** 4 - S ** 2))) == 0)
root = sp.sqrt(M ** 4 - S ** 2)                               # = M^2 sqrt(1 - atilde^2)
Om_MS = (S / M ** 2) / (2 * M * (1 + root / M ** 2))          # Omega_+ = atilde/(2 r_+), r_+ = M (1 + sqrt(1-atilde^2))
dAdM, dAdS = sp.diff(area, M), sp.diff(area, S)
SYM("dA_H = (dA_H/dM)(dM - Omega_+ dS) with dA_H/dM = 16 pi M (1+sigma)/sigma > 0 (sigma = sqrt(1-atilde^2)): "
    "the area theorem is dM - Omega_+ dS >= 0",
    sp.simplify(dAdS + Om_MS * dAdM) == 0
    and sp.simplify(dAdM - 16 * sp.pi * M * (1 + root / M ** 2) / (root / M ** 2)) == 0)

nmodes = 5
p = [sp.Symbol(f"p_{i}", nonnegative=True) for i in range(nmodes)]      # populations |c_m|^2, m = 2..-2
Gs = uh.gamma_symbols(2)
As = [sp.Symbol(f"A_{i}", positive=True) for i in range(nmodes)]
Mdot = -2 * Mc0 * sum(g * q for g, q in zip(Gs, p))                                   # eqn:master-Mdot
Sdot = -(2 * Mc0 / mu) * sum(m * g * q for m, g, q in zip(qm.ms(2), Gs, p))           # eqn:master-Sdot
flux = (2 * Mc0 / mu) * sum(q * g * (m * Om - mu) for m, g, q in zip(qm.ms(2), Gs, p))
ok1 = sp.expand(Mdot - Om * Sdot - flux) == 0
sr = {g: a * (m * Om - mu) for m, g, a in zip(qm.ms(2), Gs, As)}                      # Gamma = A (m Omega_+ - mu)
squares = (2 * Mc0 / mu) * sum(q * a * (m * Om - mu) ** 2 for m, a, q in zip(qm.ms(2), As, p))
ok2 = sp.expand((Mdot - Om * Sdot).subs(sr) - squares) == 0
SYM("footnote: master equations give Mdot - Omega_+ Sdot = (2 M_c0/mu) sum_a |c_a|^2 Gamma_a (m_a Omega_+ - mu); "
    "with Gamma_a = A_a (m_a Omega_+ - mu) this is a sum of squares, zero for a single mode only on its threshold "
    "m_a Omega_+ = mu", ok1 and ok2)
# two modes with different m cannot both be on threshold: (m_1 - m_2) Omega_+ != 0.  Hence Mdot = 0 => Sdot < 0.
l = 2
d2 = uh.d2(l)
ok = True
for mp_ in qm.ms(l):
    j = uh.idx(l, mp_)
    w = [d2[uh.idx(l, m), j] for m in qm.ms(l)]
    norm = sum(wi * Ai for wi, Ai in zip(w, As))
    mbar = sum(m * wi * Ai for m, wi, Ai in zip(qm.ms(l), w, As)) / norm
    lhs = -squares.subs({q: wi for q, wi in zip(p, w)}).subs(Mc0, X * M).subs(mu, mbar * Om) / Om   # Sdot at Mdot=0
    paper = -(2 * X * M * Om / (mbar * Om)) * sum(Ai * wi * (m - mbar) ** 2 for m, wi, Ai in zip(qm.ms(l), w, As))
    ok &= is0(lhs - paper)
SYM("footnote: at Mdot = 0 (mu = mbar Omega_+) the area theorem gives Sdot = -(Mdot - Omega_+ Sdot)/Omega_+ < 0, and "
    "this is identically eqn:dotS-on-dotM=0 (l = 2, all m')", ok)

# caveat: the footnote (and the sign of every term) needs widths that vanish at m Omega_+ = mu
a_ex = sp.Rational(1, 5)
E211 = lambda x: uh.E_nlm(2, 1, 1, a_ex, x)
x_ex = sp.nsolve(uh.Omega_plus(at_) - (E211(at_) + a_ex) / 2, at_, 0.67, prec=40)       # E_211 < Omega_+ < mu
G_ex = sp.N(uh.Gamma_nlm(2, 1, 1, a_ex, x_ex, E=E211(x_ex)), 40)
flux_ex = G_ex * (sp.N(uh.Omega_plus(x_ex), 40) - a_ex)
NUM("CAVEAT (consistency of the approximations, not an error of Sec. 4): if eqn:Gamma_nlm is used with E_nlm of "
    "eqn:E_nlm instead of E = mu, a single |211> mode with E_211 < Omega_+ < mu grows (Gamma > 0) while "
    "Mdot - Omega_+ Sdot < 0; the footnote is exact only for widths vanishing at m Omega_+ = mu",
    G_ex > 0 and flux_ex < 0, note=f"alpha = 0.2, atilde = {float(x_ex):.5f}: M Gamma_211 = {float(G_ex):.3e}")

# ==========================================================================
# D. eqn:unlocked-J, eqn:unlocked-beta-X, eqn:dotbeta-unlocked, eqn:dotbeta-unlocked-reservoir
# ==========================================================================
mpS = sp.Symbol("m'", real=True, nonzero=True)
J = sp.Symbol("J", positive=True)
zh = sp.Matrix([0, 0, 1])
Lh = sp.Matrix([s, 0, c])                                   # Lhat_* in the BH frame, eqn:axes
Lam = Ls + mpS * X * M ** 2 / alpha                         # L_* + m' X M^2/alpha
Jvec = S * zh + (mpS * X * M ** 2 / alpha) * Lh + Ls * Lh   # S + S_c + L_*
SYM("eqn:unlocked-J: J = S + (L_* + m' X M^2/alpha) Lhat_*, and J^2 = S^2 + Lam^2 + 2 S Lam cos(beta)",
    is0(Jvec - (S * zh + Lam * Lh)) and is0(Jvec.dot(Jvec) - (S ** 2 + Lam ** 2 + 2 * S * Lam * c)))
cb = sp.Symbol("cb")
sol = sp.solve(sp.Eq(J ** 2, S ** 2 + Lam ** 2 + 2 * S * Lam * cb), cb)
paper_cos = (J ** 2 - S ** 2 - Lam ** 2) / (2 * S * Lam)    # eqn:unlocked-beta-X
SYM("eqn:unlocked-beta-X: cos(beta) = [J^2 - S^2 - (L_* + m' X M^2/alpha)^2]/[2 S (L_* + m' X M^2/alpha)]",
    len(sol) == 1 and sp.simplify(sol[0] - paper_cos) == 0)

# D3. differentiate eqn:unlocked-beta-X along the flow; M = M_tot/(1+X), alpha = mu M both vary with X
tt = sp.Symbol("tau", real=True)
Xf, Sf, bf = sp.Function("X")(tt), sp.Function("S")(tt), sp.Function("beta")(tt)
Mf = Mtot / (1 + Xf)
alf = mu * Mf
Lamf = Ls + mpS * Xf * Mf ** 2 / alf
constraint = Sf ** 2 + Lamf ** 2 + 2 * Sf * Lamf * sp.cos(bf) - J ** 2            # = 0 at all times
bdot = sp.solve(sp.diff(constraint, tt), sp.diff(bf, tt))
Xd, Sd = sp.Symbol("Xdot", real=True), sp.Symbol("Sdot", real=True)
rep = {sp.diff(Xf, tt): Xd, sp.diff(Sf, tt): Sd}


def paper_betadot(Sdot, Xdot, S_, X_, M_, al_x, be, mp_=mpS, L=Ls):
    """eqn:dotbeta-unlocked, verbatim."""
    Lam_ = L + mp_ * X_ * M_ ** 2 / al_x
    return (1 / (S_ * Lam_ * sp.sin(be))
            * (Sdot * (S_ + Lam_ * sp.cos(be))
               + mp_ * M_ ** 2 / al_x * Xdot / (1 + X_) * (Lam_ + S_ * sp.cos(be))))


derived = bdot[0].subs(rep)
paper = paper_betadot(Sd, Xd, Sf, Xf, Mf, alf, bf)
SYM("eqn:dotbeta-unlocked from d/dt of eqn:unlocked-beta-X at fixed J, L_*, M + M_c (general m')",
    len(bdot) == 1 and sp.simplify(derived - paper) == 0)
mutant = (1 / (Sf * Lamf * sp.sin(bf))
          * (Sd * (Sf + Lamf * sp.cos(bf)) + mpS * Mf ** 2 / alf * Xd * (Lamf + Sf * sp.cos(bf))))
SYM("mutation test: eqn:dotbeta-unlocked with Xdot instead of Xdot/(1+X) (i.e. M^2/alpha held fixed) is rejected",
    sp.simplify(derived - mutant) != 0)
SYM("d/dt (m' X M^2/alpha) = (m' M^2/alpha) Xdot/(1+X): the cloud-spin rate entering eqn:dotbeta-unlocked",
    sp.simplify(sp.diff(Lamf, tt).subs(rep) - mpS * Mf ** 2 / alf * Xd / (1 + Xf)) == 0)

# D4. independent numerical check: finite differences of eqn:unlocked-beta-X along an arbitrary smooth trajectory
mp.mp.dps = 40
num = dict(Mtot=mp.mpf("1.07"), mu=mp.mpf("0.21"), Ls=mp.mpf("0.9"), mp=-1)
X_t = lambda x: mp.mpf("0.05") * mp.exp(-mp.mpf("0.3") * x) * (1 + mp.mpf("0.2") * mp.sin(x))
S_t = lambda x: mp.mpf("0.55") + mp.mpf("0.1") * mp.cos(mp.mpf("0.7") * x)
M_t = lambda x: num["Mtot"] / (1 + X_t(x))
Lam_t = lambda x: num["Ls"] + num["mp"] * X_t(x) * M_t(x) ** 2 / (num["mu"] * M_t(x))
t0 = mp.mpf("0.4")
J2 = S_t(0) ** 2 + Lam_t(0) ** 2 + 2 * S_t(0) * Lam_t(0) * mp.cos(mp.mpf("2.2"))      # beta(0) = 2.2
beta_t = lambda x: mp.acos((J2 - S_t(x) ** 2 - Lam_t(x) ** 2) / (2 * S_t(x) * Lam_t(x)))
lhs = mp.diff(beta_t, t0)
Xd0, Sd0, b0 = mp.diff(X_t, t0), mp.diff(S_t, t0), beta_t(t0)
al0 = num["mu"] * M_t(t0)
rhs = (1 / (S_t(t0) * Lam_t(t0) * mp.sin(b0))
       * (Sd0 * (S_t(t0) + Lam_t(t0) * mp.cos(b0))
          + num["mp"] * M_t(t0) ** 2 / al0 * Xd0 / (1 + X_t(t0)) * (Lam_t(t0) + S_t(t0) * mp.cos(b0))))
ck.num("eqn:dotbeta-unlocked against a finite-difference derivative of eqn:unlocked-beta-X along an arbitrary "
       "trajectory S(t), X(t) (m' = -1)", lhs, rhs, rtol=1e-25)

# D5. the same equation from the vector equations of motion eqn:dotS, eqn:dotSc, eqn:dotL,
#     requiring only that the cloud spin stays along Lhat_* (pure orbit-aligned state)
sigc = sp.Symbol("sigma_c", real=True, nonzero=True)       # signed cloud spin, S_c = sigma_c Lhat_*
tx, ty, tz = sp.symbols("tau_x tau_y tau_z", real=True)
ax, ay, az = sp.symbols("taustar_x taustar_y taustar_z", real=True)
tau, taus = sp.Matrix([tx, ty, tz]), sp.Matrix([ax, ay, az])
Svec, Scvec, Lvec = S * zh, sigc * Lh, Ls * Lh
Sdot_v = tau + gdS * Lvec.cross(Svec)                                   # eqn:dotS
Scdot_v = -tau + taus + gdS * Lvec.cross(Scvec)                         # eqn:dotSc
Ldot_v = -taus + gdS * (Svec + Scvec).cross(Lvec)                       # eqn:dotL
keep = Scdot_v.cross(Lvec) + Scvec.cross(Ldot_v)                        # d/dt (S_c x L_*) = 0
eqs = [sp.simplify(e) for e in keep] + [taus.dot(Lh)]                   # ... and tau_* . Lhat_* = 0 (eqn:Lcons)
solt = sp.solve(eqs, [ax, ay, az], dict=True)
taus_sol = taus.subs(solt[0])
Shat_dot = (Sdot_v - zh * Sdot_v.dot(zh)) / S
Lhat_dot = Ldot_v.subs(solt[0]) / Ls
betadot_vec = sp.simplify(-(Shat_dot.dot(Lh) + zh.dot(Lhat_dot)) / s)   # d cos(beta)/dt = -sin(beta) betadot
Smag_dot = Sdot_v.dot(zh)                                               # = tau_z
sig_dot = sp.simplify(Scdot_v.subs(solt[0]).dot(Lh))                    # d|S_c|/dt
Lam_s = Ls + sigc
paper_vec = (Smag_dot * (S + Lam_s * c) + sig_dot * (Lam_s + S * c)) / (S * Lam_s * s)
SYM("eqn:dotbeta-unlocked from eqn:dotS, eqn:dotSc, eqn:dotL with S_c kept parallel to L_* (the tidal torque is "
    "whatever keeps the cloud aligned with the orbit); geodetic terms drop out of betadot",
    len(solt) == 1 and is0(betadot_vec - paper_vec) and gdS not in betadot_vec.free_symbols)
SYM("... in that derivation tau_*,perp = [L_*/(L_* + sigma_c)] tau_perp + (geodetic part along y), and betadot equals "
    "eqn:master-beta, -tau_x/S + tau_*,z/(L_* sin(beta)), with d|S_c|/dt = -tau.Lhat_*",
    is0(betadot_vec - (-tx / S + taus_sol[2] / (Ls * s))) and is0(sig_dot + tau.dot(Lh))
    and is0(taus_sol[2] - Ls / (Ls + sigc) * (tz - tau.dot(Lh) * c)))

# D6. reservoir limit, with eqn:dotX-unlocked and eqn:dotS-unlocked substituted
Lsym = sp.Symbol("L", positive=True)
for l in (1, 2):
    G = uh.gamma_symbols(l)
    d2 = uh.d2(l)
    Lx, Ly, Lz = qm.L_matrices(l)
    ok_lim, ok_split, ok_tau = True, True, True
    for mp_ in qm.ms(l):
        if mp_ == 0:
            continue                                          # no cloud spin: eqn:unlocked-beta-X is trivial
        g0, g1 = G0sum[(l, mp_)], G1sum[(l, mp_)]
        Xdot = 2 * X * (1 + X) * g0                           # eqn:dotX-unlocked
        Sdot = -(2 * X * M ** 2 / alpha) * g1                 # eqn:dotS-unlocked
        full = paper_betadot(Sdot, Xdot, S, X, M, alpha, beta, mp_=mp_, L=Lsym)
        j = uh.idx(l, mp_)
        reservoir = (2 * X * M ** 2 / (alpha * S * s)
                     * sum((mp_ - m * c) * G[uh.idx(l, m)] * d2[uh.idx(l, m), j] for m in qm.ms(l)))
        fr = rat(full)
        lim = sp.limit(fr, Lsym, sp.oo)
        ok_lim &= sp.simplify(lim - rat(reservoir)) == 0      # eqn:dotbeta-unlocked-reservoir
        corr = (2 * X * M ** 2 / (alpha * s * (Lsym + mp_ * X * M ** 2 / alpha))
                * sum((mp_ * c - m) * G[uh.idx(l, m)] * d2[uh.idx(l, m), j] for m in qm.ms(l)))
        ok_split &= sp.simplify(fr - rat(reservoir + corr)) == 0
        # the reservoir limit is -tau_x/S of eqn:master-beta, with tau_x from eqn:torques (literal double sum)
        cv = uh.primed_state(l, mp_)
        Em = [E0 + m / Tlt for m in qm.ms(l)]
        dim = 2 * l + 1
        taux = -(X * M / mu) * sum((sp.I * (Em[a] - Em[b]) + (G[a] + G[b])) * Lx[a, b] * sp.conjugate(cv[a]) * cv[b]
                                   for a in range(dim) for b in range(dim))
        ok_tau &= is0(-taux / S - reservoir)
    SYM(f"eqn:dotbeta-unlocked-reservoir, l={l}: L_* -> oo limit of eqn:dotbeta-unlocked with eqn:dotX-unlocked, "
        f"eqn:dotS-unlocked substituted (all m' != 0)", ok_lim)
    SYM(f"l={l}: exactly, betadot = [reservoir] + (2 X M^2/(alpha sin(beta))) sum_m (m' cos(beta) - m) Gamma_m [d_mm']^2 "
        f"/ (L_* + m' X M^2/alpha): the neglected term is O((S, S_c)/L_*)", ok_split)
    SYM(f"l={l}: eqn:dotbeta-unlocked-reservoir = -tau_x/S with tau_x from the double sum eqn:torques "
        f"(independent route through eqn:master-beta)", ok_tau)

# ==========================================================================
# E. tau_y and the azimuth
# ==========================================================================
ok_comm, ok_ty, ok_anti, ok_tz = True, True, True, True
for l in (1, 2):
    Lx, Ly, Lz = qm.L_matrices(l)
    G = uh.gamma_symbols(l)
    dim = 2 * l + 1
    ok_comm &= (Lz * Ly - Ly * Lz + sp.I * Lx) == sp.zeros(dim, dim)                  # [L_z, L_y] = -i L_x
    Em = [E0 + m / Tlt for m in qm.ms(l)]                                             # Re H = E_nl0 + L_z/T_lt
    for mp_ in qm.ms(l):
        cv = uh.primed_state(l, mp_)
        pair = lambda a, b: sp.conjugate(cv[a]) * cv[b]
        tauy = -(X * M / mu) * sum((sp.I * (Em[a] - Em[b]) + (G[a] + G[b])) * Ly[a, b] * pair(a, b)
                                   for a in range(dim) for b in range(dim))           # eqn:torques, y component
        tauz = -(X * M / mu) * sum((sp.I * (Em[a] - Em[b]) + (G[a] + G[b])) * Lz[a, b] * pair(a, b)
                                   for a in range(dim) for b in range(dim))
        anti = sum((G[a] + G[b]) * Ly[a, b] * pair(a, b) for a in range(dim) for b in range(dim))
        Scx = mp_ * X * M ** 2 / alpha * s
        ok_ty &= is0(tauy + Scx / Tlt)
        ok_anti &= is0(anti)
        ok_tz &= is0(tauz - (-(2 * X * M ** 2 / alpha) * G1sum[(l, mp_)]))
SYM("[L_z, L_y] = -i L_x  (l = 1, 2)", ok_comm)
# sign of the commutator form used in the text: eqn:torques = -(M_c0/mu) [ i <c|[Re H, L]|c> + <c|{Im H, L}|c> ]
Lx, Ly, Lz = qm.L_matrices(1)
cg = sp.Matrix(sp.symbols("c_1 c_0 c_m1"))                            # generic complex amplitudes
Ed, Gd_ = sp.diag(*sp.symbols("E_1 E_0 E_m1", real=True)), sp.diag(*uh.gamma_symbols(1))
ok_form = True
for Lj in (Lx, Ly, Lz):
    double_sum = sum((sp.I * (Ed[a, a] - Ed[b, b]) + (Gd_[a, a] + Gd_[b, b])) * Lj[a, b] * sp.conjugate(cg[a]) * cg[b]
                     for a in range(3) for b in range(3))
    ops = (cg.H * (sp.I * (Ed * Lj - Lj * Ed) + (Gd_ * Lj + Lj * Gd_)) * cg)[0]
    ok_form &= sp.expand(double_sum - ops) == 0
SYM("eqn:torques (double sum) = -(M_c0/mu) [ i <c|[Re H, L]|c> + <c|{Im H, L}|c> ] for arbitrary complex amplitudes "
    "(l = 1): the sign of the expression for tau_y in the text", ok_form)
SYM("<c'|{Im H, L_y}|c'> = 0 for a pure |n l m'> state (real amplitudes, imaginary antisymmetric L_y)  (l = 1, 2, all m')",
    ok_anti)
SYM("tau_y = -S_cx/T_lt for a pure |n l m'> state, from the double sum eqn:torques with E_nlm = E_nl0 + m/T_lt "
    "(l = 1, 2, all m')", ok_ty)
SYM("consistency: tau_z of eqn:torques equals Sdot of eqn:dotS-unlocked (l = 1, 2, all m')", ok_tz)

# eqn:dotvarphi-unlocked from eqn:azimuth-rate, with dShat/dt from eqn:dotS
Scx = sigc * s                                              # S_cx; S_cy = 0
tau_pure = sp.Matrix([tx, -Scx / Tlt, tz])                  # tau_y = -S_cx/T_lt; tau_x, tau_z arbitrary
Sdot_v = tau_pure + gdS * Lvec.cross(Svec)                  # eqn:dotS
Shat_dot = (Sdot_v - zh * Sdot_v.dot(zh)) / S
Jv = Svec + Scvec + Lvec
Jmag = sp.Symbol("J", positive=True)                        # |J|; J^2 = Jv.Jv
phidot = (Jv / Jmag).dot(zh.cross(Shat_dot)) / (1 - (Jv.dot(zh) / Jmag) ** 2)        # eqn:azimuth-rate
phidot = phidot.subs(Jmag ** 2, Jv.dot(Jv))                 # no-op unless J^2 appears explicitly
phidot = sp.simplify(Jmag * Jv.dot(zh.cross(Shat_dot)) / (Jv.dot(Jv) - Jv.dot(zh) ** 2))
paper_phidot = Jmag / (Ls + sigc) * (gdS * Ls + sigc / (S * Tlt))                    # eqn:dotvarphi-unlocked
SYM("eqn:azimuth-rate rewritten as J [J.(Shat x dShat/dt)]/(J_x^2 + J_y^2)  (uses J^2 = J.J)",
    sp.simplify((1 - (Jv.dot(zh)) ** 2 / Jv.dot(Jv)) - (Jv[0] ** 2 + Jv[1] ** 2) / Jv.dot(Jv)) == 0)
SYM("eqn:dotvarphi-unlocked from eqn:azimuth-rate and eqn:dotS for a pure |n l m'> state "
    "(sigma_c = m' X M^2/alpha; tau_x drops out because S_cy = 0)",
    is0(phidot - paper_phidot) and tx not in phidot.free_symbols)
Scy = 0
master_phi = (Jmag / S * (Scy * tx + (Ls * s + Scx) * (gdS * Ls * S * s - tau_pure[1]))
              / ((Ls * s + Scx) ** 2 + Scy ** 2))           # eqn:master-varphi, verbatim
SYM("eqn:dotvarphi-unlocked from eqn:master-varphi as printed", is0(master_phi - paper_phidot))
mut = Jmag / (Ls + sigc) * (gdS * Ls - sigc / (S * Tlt))
SYM("mutation test: eqn:dotvarphi-unlocked with the opposite sign of the Lense-Thirring term is rejected",
    not is0(phidot - mut))

# limits of large L_* (negligible orbital backreaction)
Sc = sp.Symbol("S_c", positive=True)
Jbeta = sp.sqrt(S ** 2 + (Ls + Sc) ** 2 + 2 * S * (Ls + Sc) * c)                      # eqn:unlocked-J, m' > 0
lt_part = Jbeta / (Ls + Sc) * Sc / (S * Tlt)
SYM("large L_*: the Lense-Thirring part of eqn:dotvarphi-unlocked tends to S_c/(S T_lt) (m' > 0), "
    "first correction S_c cos(beta)/(T_lt L_*)",
    sp.limit(lt_part, Ls, sp.oo) == Sc / (S * Tlt)
    and sp.simplify(sp.limit((lt_part - Sc / (S * Tlt)) * Ls, Ls, sp.oo) - Sc * c / Tlt) == 0)
geo = Jbeta / (Ls + Sc) * gdS * Ls
SYM("large L_*: the geodetic part of eqn:dotvarphi-unlocked is gamma_dS L_* (1 + S cos(beta)/L_* + ...), "
    "the same leading term gamma_dS J ~ gamma_dS L_* as in eqn:dotphi-locked",
    sp.limit(geo / (gdS * Ls), Ls, sp.oo) == 1
    and sp.simplify(sp.limit((geo / (gdS * Ls) - 1) * Ls, Ls, sp.oo) - S * c) == 0)
nS, lS = sp.symbols("n l", positive=True)
at_s = S / M ** 2
Tlt_gen = M * nS ** 3 * lS * (lS + half) * (lS + 1) / (2 * at_s * (mu * M) ** 6)       # eqn:T_lt, first line
SYM("S T_lt = n^3 l (l+1/2)(l+1)/(2 mu^6 M^3) does not depend on the BH spin: the Lense-Thirring precession rate "
    "sigma_c/(S T_lt) is set by the cloud alone", sp.simplify(sp.diff(S * Tlt_gen, S)) == 0)

# comparison with the locked result eqn:dotphi-locked (large L_*, geodetic term dropped)
C1, Ttid, ma = sp.symbols("C_1 T_tidal m_a", positive=True)
locked = -sp.sqrt(2 / ma) * C1 / Ttid * c / (1 + S / Sc)                               # eqn:dotphi-locked, J/L_* -> 1
unlocked = Sc / (S * Tlt)
ratio = sp.simplify(unlocked / locked.subs(Ttid, Tlt))                                 # after T_tidal -> T_lt
SYM("NOTE on 'mirrors (up to constant pre-factors) eqn:dotphi-locked with T_tidal -> T_lt': the ratio is "
    "-(1 + S_c/S)/(sqrt(2/m_a) C_1 cos(beta)); it has the opposite sign for cos(beta) > 0 and is constant only for "
    "S_c << S and fixed beta (locked: the pair S + S_c precesses; unlocked: the BH alone)",
    sp.simplify(ratio + (1 + Sc / S) / (sp.sqrt(2 / ma) * C1 * c)) == 0
    and sp.simplify(sp.diff(ratio, Sc)) != 0 and sp.simplify(sp.diff(ratio, beta)) != 0)

raise SystemExit(ck.summary())
