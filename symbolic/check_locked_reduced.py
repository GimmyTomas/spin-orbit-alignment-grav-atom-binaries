#!/usr/bin/env python3
"""Secs. 3.3-3.4 of the paper: threshold drift and the reduced locked flow.

Verified here, starting from eqn:master-Mdot, eqn:master-Sdot, eqn:master-beta,
eqn:master-varphi, eqn:threshold, eqn:Scons, mass conservation and the
populations eqn:locked-populations (derived in check_locked_elimination.py):

    eqn:dotM-adiabatic, eqn:dotS-adiabatic, eqn:dotM-threshold, eqn:kappa   (Sec. 3.3)
    eqn:dotX-reduced, eqn:cosbeta-reduced, eqn:dotbeta-reduced,
    eqn:S+Sc-decreases, eqn:dotphi-locked                                   (Sec. 3.4)

and the sign statements of the text (Gamma_{b_1}, Gamma_{b_2} < 0 on the
threshold; dX/dt < 0; the sign of dbeta/dt; d(S+S_c)/dt < 0).

eqn:dotbeta-reduced is obtained in the paper from the conservation law
eqn:cosbeta-reduced.  Besides repeating that derivation, part I re-derives it
*directly* from eqn:master-beta (-tau_x/S + tau_{*,z}/(L_* sin beta) +
gamma_dS S_cy) evaluated on the exact quasi-steady state of the multiplet at
second order in T_lt/T_tidal, without using any conservation law.

Run:  python symbolic/check_locked_reduced.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                    # checklib, locked_common
sys.path.insert(0, os.path.dirname(HERE))   # gravatom

import mpmath as mp
import sympy as sp

from checklib.verify import Checker
import locked_common as lc

I = sp.I

def red(e):
    """Reduce a rational expression: put it over a common denominator and expand the numerator
    (returns 0 iff the numerator vanishes identically; much faster than ``simplify``)."""
    if isinstance(e, sp.MatrixBase):
        return e.applyfunc(red)
    num, den = sp.fraction(sp.together(e))
    num = sp.expand(num)
    return sp.Integer(0) if num == 0 else num / den

ck = Checker("Secs. 3.3-3.4 -- threshold drift and reduced locked flow "
             "(eqn:dotM-adiabatic ... eqn:dotphi-locked)")

m = sp.Symbol("m_a", positive=True)
mu, M, Mc0 = sp.symbols("mu M M_c0", positive=True)
G_a, G_b1, G_b2 = sp.symbols("Gamma_a Gamma_b1 Gamma_b2", real=True)
r1sq, r2sq = sp.symbols("r1sq r2sq", positive=True)      # |c_b1/c_a|^2, |c_b2/c_a|^2
absca2 = sp.Symbol("|c_a|^2", positive=True)

# ---------------------------------------------------------------------------
# A. eqn:dotM-adiabatic, eqn:dotS-adiabatic
# ---------------------------------------------------------------------------
print("\n-- A. eqn:dotM-adiabatic, eqn:dotS-adiabatic")
states = [(m, G_a, absca2), (m - 1, G_b1, absca2 * r1sq), (m - 2, G_b2, absca2 * r2sq)]   # (m_j, Gamma_j, |c_j|^2)
Mdot_master = -2 * Mc0 * sum(G * p for (_, G, p) in states)                 # eqn:master-Mdot
Sdot_master = -(2 * Mc0 / mu) * sum(mj * G * p for (mj, G, p) in states)    # eqn:master-Sdot
Mc = sp.Symbol("M_c", positive=True)
to_Mc = {absca2: Mc / Mc0}          # Sec. 3.1: M_c ~ M_c0 |c_a|^2
# eqn:dotM-adiabatic: -2 M_c (Gamma_a + Gamma_b1 |c_b1/c_a|^2 + Gamma_b2 |c_b2/c_a|^2)
paper_Mdot_ad = -2 * Mc * (G_a + G_b1 * r1sq + G_b2 * r2sq)
# eqn:dotS-adiabatic: -(2 M_c/mu) (m_a Gamma_a + (m_a-1) Gamma_b1 |c_b1/c_a|^2 + (m_a-2) Gamma_b2 |c_b2/c_a|^2)
paper_Sdot_ad = -(2 * Mc / mu) * (m * G_a + (m - 1) * G_b1 * r1sq + (m - 2) * G_b2 * r2sq)
ck.sym("eqn:dotM-adiabatic from eqn:master-Mdot (states a, b_1, b_2; M_c = M_c0 |c_a|^2)",
       sp.expand(Mdot_master.subs(to_Mc) - paper_Mdot_ad), 0)
ck.sym("eqn:dotS-adiabatic from eqn:master-Sdot (states a, b_1, b_2; M_c = M_c0 |c_a|^2)",
       sp.expand(Sdot_master.subs(to_Mc) - paper_Sdot_ad), 0)
Mc_exact = Mc0 * sum(p for (_, _, p) in states)                             # eqn:cloud-observables
ck.sym("   the identification M_c = M_c0 |c_a|^2 neglects the relative correction |c_b1/c_a|^2 + |c_b2/c_a|^2 "
       "= O((T_lt/T_tidal)^2)", sp.expand(Mc_exact / (Mc0 * absca2) - 1 - r1sq - r2sq), 0)

# ---------------------------------------------------------------------------
# B. eqn:dotM-threshold: eliminate Gamma_a with dS/dt = (dS/dM)|_thr dM/dt
# ---------------------------------------------------------------------------
print("\n-- B. eqn:dotM-threshold")
Mdot, Sp = sp.symbols("Mdot Sprime", real=True)           # Sprime = dS/dM along the threshold
sol = sp.solve([Mdot - paper_Mdot_ad, Sp * Mdot - paper_Sdot_ad], [Mdot, G_a], dict=True)
assert len(sol) == 1
# eqn:dotM-threshold: -(2 M_c/m_a) (1 - (mu/m_a) dS/dM)^(-1) [Gamma_b1 |c_b1/c_a|^2 + 2 Gamma_b2 |c_b2/c_a|^2]
paper_Mdot_thr = -(2 * Mc / m) * (1 - (mu / m) * Sp) ** (-1) * (G_b1 * r1sq + 2 * G_b2 * r2sq)
ck.sym("eqn:dotM-threshold (eliminating Gamma_a between eqn:dotM-adiabatic and eqn:dotS-adiabatic)",
       red(sol[0][Mdot] - paper_Mdot_thr), 0)
kap = sp.Symbol("kappa", positive=True)                   # (1 - (mu/m_a) dS/dM)^(-1)
Ga_drift = red(sol[0][G_a].subs(Sp, (m / mu) * (1 - 1 / kap)))
ck.sym("   implied width of the dominant state during the drift: "
       "Gamma_a = (kappa/m_a - 1) Gamma_b1 |c_b1/c_a|^2 + (2 kappa/m_a - 1) Gamma_b2 |c_b2/c_a|^2",
       red(Ga_drift - ((kap / m - 1) * G_b1 * r1sq + (2 * kap / m - 1) * G_b2 * r2sq)), 0)
# Sec. 3.3: eqn:dotM-threshold "takes into account the absorption of the dominant state |a>".  With Gamma_b1, Gamma_b2 < 0
# on the threshold, |a> is absorbed (Gamma_a < 0) iff both coefficients are positive.  kappa of eqn:kappa:
al_ = sp.Symbol("alpha", positive=True)
kap_of = lambda mm: (mm**2 + 4 * al_**2) ** 2 / (mm**2 * (mm**2 - 4 * al_**2))
c1_211 = sp.factor(kap_of(1) / 1 - 1)                       # b_1 coefficient, m_a = 1
c2_211 = sp.factor(2 * kap_of(1) / 1 - 1)
c1_322 = sp.factor(kap_of(2) / 2 - 1)                       # b_1 coefficient, m_a = 2
ck.sym("   m_a = 1 (|211>): kappa - 1 = 4 alpha^2 (3 + 4 alpha^2)/(1 - 4 alpha^2) > 0 and 2 kappa - 1 > 0 for alpha < 1/2: "
       "Gamma_a < 0, the dominant state is absorbed during the drift", c1_211 - 4 * al_**2 * (3 + 4 * al_**2) / (1 - 4 * al_**2), 0)
ck.sym("   m_a = 2 (|322>): kappa/2 - 1 = -(1 - 4 alpha^2 - alpha^4)/(2 (1 - alpha^2)) < 0 for alpha < (sqrt5 - 2)^(1/2) = 0.486: "
       "near alignment (b_1 term dominant, |c_b2/c_a|^2/|c_b1/c_a|^2 ~ tan^2 beta) Gamma_a > 0, the dominant state grows",
       c1_322 + (1 - 4 * al_**2 - al_**4) / (2 * (1 - al_**2)), 0)
ck.note("Sec. 3.3: eqn:dotM-threshold \"takes into account the absorption of the dominant state |a>\"",
        "true for m_a = 1: during the drift Gamma_a = (kappa/m_a - 1) Gamma_b1 |c_b1/c_a|^2 + (2 kappa/m_a - 1) Gamma_b2 "
        f"|c_b2/c_a|^2 with kappa - 1 = {float(c1_211.subs(al_, sp.Rational(1, 5))):.2f} at alpha = 0.2 (|211>: absorbed); "
        f"for |322> the b_1 coefficient is kappa/2 - 1 = {float(c1_322.subs(al_, sp.Rational(1, 5))):.2f} at alpha = 0.2, "
        "so near alignment Gamma_a > 0: |a> grows while |b_1>, |b_2> are absorbed (the mass loss of eqn:dotM-threshold "
        "is unaffected)")

# ---------------------------------------------------------------------------
# C. eqn:kappa from eqn:threshold
# ---------------------------------------------------------------------------
print("\n-- C. eqn:kappa")
al = sp.Symbol("alpha", positive=True)
# premise: eqn:threshold solves m_a Omega_+ = mu, Omega_+ = atilde/(2 r_+), on the branch alpha < m_a/2
at_thr = lc.threshold_atilde(m, al)
root = lc.threshold_root(m, al)
ck.sym("premise: on eqn:threshold, 1 - atilde^2 = [(m_a^2 - 4 alpha^2)/(m_a^2 + 4 alpha^2)]^2", red(1 - at_thr**2 - root**2), 0)
ck.sym("premise: eqn:threshold solves m_a Omega_+ = mu (branch alpha < m_a/2, positive root)",
       red(m * at_thr / (2 * (1 + root)) - al), 0)
S_of_M = lc.threshold_atilde(m, mu * M) * M**2            # S = atilde M^2 on the threshold, alpha = mu M
dSdM = sp.diff(S_of_M, M)
kappa_derived = red((1 / (1 - (mu / m) * dSdM)).subs(mu, al / M))
# eqn:kappa: (m_a^2 + 4 alpha^2)^2 / (m_a^2 (m_a^2 - 4 alpha^2))
paper_kappa = (m**2 + 4 * al**2) ** 2 / (m**2 * (m**2 - 4 * al**2))
ck.sym("eqn:kappa: (1 - (mu/m_a) dS/dM|_thr)^(-1) with S = atilde M^2, eqn:threshold, alpha = mu M",
       red(kappa_derived - paper_kappa), 0)
ck.sym("   dS/dM|_thr = 4 m_a alpha M (3 m_a^2 + 4 alpha^2)/(m_a^2 + 4 alpha^2)^2",
       red(dSdM.subs(mu, al / M) - 4 * m * al * M * (3 * m**2 + 4 * al**2) / (m**2 + 4 * al**2) ** 2), 0)

# "the net effect on the BH mass is always an increase ... a consequence of Hawking's area law":
# horizon area A = 8 pi M r_+ = 8 pi M^2 (1 + sqrt(1 - atilde^2)); on the threshold sqrt(1 - atilde^2) = root
A_thr = 8 * sp.pi * M**2 * (1 + lc.threshold_root(m, mu * M))
ck.sym("horizon area along the threshold: A = 16 pi m_a^2 M^2/(m_a^2 + 4 alpha^2), dA/dM = 32 pi m_a^4 M/(m_a^2+4 alpha^2)^2 > 0: "
       "the area law only allows drifting towards larger M (larger alpha)",
       sp.Matrix([red(A_thr - 16 * sp.pi * m**2 * M**2 / (m**2 + 4 * (mu * M) ** 2)),
                  red(sp.diff(A_thr, M) - 32 * sp.pi * m**4 * M / (m**2 + 4 * (mu * M) ** 2) ** 2)]), sp.zeros(2, 1))

# ---------------------------------------------------------------------------
# D. eqn:dotX-reduced
# ---------------------------------------------------------------------------
print("\n-- D. eqn:dotX-reduced")
X, X0, al0, M0 = sp.symbols("X X_0 alpha_0 M_0", positive=True)
# mass conservation: M + M_c = M (1 + X) = M_0 (1 + X_0), alpha = mu M  =>  eqn:dotalpha-reduced
M_of_X = M0 * (1 + X0) / (1 + X)
ck.sym("eqn:dotalpha-reduced: alpha = alpha_0 (1+X_0)/(1+X) from M (1+X) = const and alpha = mu M",
       red((al0 / M0) * M_of_X - (1 + X0) / (1 + X) * al0), 0)
# X = M_c/M with dM_c/dt = -dM/dt:
tt = sp.Symbol("t")
Mf, Mcf = sp.Function("M")(tt), sp.Function("M_c")(tt)
Xdot_kin = sp.diff(Mcf / Mf, tt).subs(sp.Derivative(Mcf, tt), -sp.Derivative(Mf, tt))
Xdot_kin = Xdot_kin.subs(sp.Derivative(Mf, tt), Mdot).subs({Mcf: X * M, Mf: M})
ck.sym("dX/dt = -(1+X) (dM/dt)/M  (X = M_c/M, mass conservation)", red(Xdot_kin + (1 + X) * Mdot / M), 0)

beta = sp.Symbol("beta", real=True)
Tlt, Ttid = sp.symbols("T_lt T_tidal", positive=True)
C1, C2 = sp.symbols("C_1 C_2", positive=True)
S, Sc, Ls = sp.symbols("S S_c L_star", positive=True)
Oz = sp.Symbol("Omega_z", real=True)
sb, cb = sp.sin(beta), sp.cos(beta)
# eqn:locked-populations
pop = {r1sq: ((Tlt / Ttid) * C1 * sb * cb / (1 + Sc / S - Oz * Tlt)) ** 2,
       r2sq: ((Tlt / (2 * Ttid)) * C2 * sb**2 / (1 - Oz * Tlt)) ** 2}
Mdot_red = paper_Mdot_thr.subs((1 - (mu / m) * Sp) ** (-1), paper_kappa).subs(Mc, X * M).subs(pop)
Xdot_derived = Xdot_kin.subs(Mdot, Mdot_red)


def bracket(Gb1, Gb2, D1, D2):
    """[...] of eqn:dotX-reduced and eqn:dotbeta-reduced."""
    return C1**2 * Gb1 * sb**2 * cb**2 / D1**2 + C2**2 * Gb2 * sb**4 / (2 * D2**2)


D1, D2 = 1 + Sc / S - Oz * Tlt, 1 - Oz * Tlt
# eqn:dotX-reduced:
#   2X(1+X) (m_a^2+4 alpha^2)^2/(m_a^3 (m_a^2-4 alpha^2)) (T_lt/T_tidal)^2
#     x [ C_1^2 Gamma_b1 sin^2 cos^2/(1+S_c/S-Omega_z T_lt)^2 + C_2^2 Gamma_b2 sin^4/(2 (1-Omega_z T_lt)^2) ]
paper_Xdot = (2 * X * (1 + X) * (m**2 + 4 * al**2) ** 2 / (m**3 * (m**2 - 4 * al**2))
              * (Tlt / Ttid) ** 2 * bracket(G_b1, G_b2, D1, D2))
ck.sym("eqn:dotX-reduced (eqn:dotM-threshold + eqn:kappa + eqn:locked-populations + mass conservation)",
       red(Xdot_derived - paper_Xdot), 0)

# ---------------------------------------------------------------------------
# E. sign statements: Gamma_b1, Gamma_b2 < 0 on the threshold of |a>; dX/dt < 0
# ---------------------------------------------------------------------------
print("\n-- E. signs")
mb = sp.Symbol("m_b", real=True)
MOm_thr = at_thr / (2 * (1 + root))                      # M Omega_+ on the threshold
ck.sym("eqn:Gamma_nlm sign factor on the threshold of |a>: M (m_b Omega_+ - mu) = alpha (m_b - m_a)/m_a  (< 0 for m_b < m_a)",
       red(mb * MOm_thr - al - al * (mb - m) / m), 0)
# with the exact energies: m_a Omega_+ = E_a and E_a - E_{b_i} = i/T_lt give
#   (m_a - i) Omega_+ - E_{b_i} = -i (E_a/m_a - 1/T_lt), negative since E_a T_lt >> m_a
Ea, ii = sp.symbols("E_a i", positive=True)
ck.sym("   with hyperfine-split energies: (m_a - i) Omega_+ - E_{b_i} = -i (E_a/m_a - 1/T_lt)",
       red((m - ii) * (Ea / m) - (Ea - ii / Tlt) + ii * (Ea / m - 1 / Tlt)), 0)
ok = True
Mone = sp.Integer(1)
closed = {}
for (n, l) in ((2, 1), (3, 2)):
    at_l, root_l = lc.threshold_atilde(l, al), lc.threshold_root(l, al)
    for i in (1, 2):
        Gam = sp.factor(sp.simplify(lc.Gamma_detweiler(n, l, l - i, al, at_l, Mone, root=root_l)))
        closed[(n, l, i)] = Gam
        for av in [sp.Rational(k, 200) * l for k in range(1, 100)]:       # 0 < alpha < m_a/2
            ok &= bool(Gam.subs(al, av) < 0)
    ok &= sp.simplify(lc.Gamma_detweiler(n, l, l, al, at_l, Mone, root=root_l)) == 0
ck.true("Gamma_b1, Gamma_b2 < 0 and Gamma_a = 0 on eqn:threshold, from eqn:Gamma_nlm (E ~ mu), for |211> and |322>, "
        "0 < alpha < m_a/2 (99 sampled values each)", ok, kind="NUM ")
ck.sym("   closed form: Gamma_210 on the threshold of |211> = -alpha^10/(12 M (1+4 alpha^2)) = -1/T_abs (eqn:T-abs-explicit)",
       red(closed[(2, 1, 1)] + 1 / lc.T_abs_explicit(2, 1, al, Mone)), 0)
ck.sym("   closed form: Gamma_321 on the threshold of |322> = -1/T_abs (eqn:T-abs-explicit)",
       red(closed[(3, 2, 1)] + 1 / lc.T_abs_explicit(3, 2, al, Mone)), 0)
print("      Gamma_21-1|_thr =", closed[(2, 1, 2)], "   Gamma_320|_thr =", closed[(3, 2, 2)])
# dX/dt < 0: the bracket is  -(|Gamma_b1| A^2 + |Gamma_b2| B^2/2)  with real A, B, and the prefactor is positive
g1, g2 = sp.symbols("gamma_b1 gamma_b2", positive=True)       # |Gamma_b1|, |Gamma_b2|
A_, B_ = C1 * sb * cb / D1, C2 * sb**2 / D2
ck.sym("bracket of eqn:dotX-reduced = -(|Gamma_b1| A^2 + |Gamma_b2| B^2/2) with real A = C_1 sin cos/D_1, B = C_2 sin^2/D_2",
       red(bracket(-g1, -g2, D1, D2) + g1 * A_**2 + g2 * B_**2 / 2), 0)
ck.true("dX/dt < 0 unless sin(beta) = 0: B vanishes only at beta = 0, pi (at beta = pi/2 the b_2 term alone drives it), "
        "and the prefactor 2X(1+X)(m_a^2+4 alpha^2)^2/(m_a^3 (m_a^2-4 alpha^2)) is positive for alpha < m_a/2",
        sp.solveset(sp.sin(beta) ** 2, beta, sp.Interval(0, sp.pi)) == sp.FiniteSet(0, sp.pi)
        and sp.simplify(B_.subs(beta, sp.pi / 2)) != 0 and A_.subs(beta, sp.pi / 2) == 0)

# ---------------------------------------------------------------------------
# F. eqn:Scons and eqn:cosbeta-reduced
# ---------------------------------------------------------------------------
print("\n-- F. eqn:cosbeta-reduced")
gx, gy, gz = sp.symbols("G_x G_y G_z", real=True)         # S + S_c, arbitrary direction
Gv = sp.Matrix([gx, gy, gz])
Lhat = sp.Matrix([sb, 0, cb])                             # eqn:axes
Jv = Gv + Ls * Lhat
K_def = (Jv.dot(Jv) - Ls**2) / (2 * Ls)
ck.sym("eqn:Scons: (J^2 - L_*^2)/(2 L_*) = (S+S_c).L_hat_* + |S+S_c|^2/(2 L_*)",
       sp.simplify(K_def - (Gv.dot(Lhat) + Gv.dot(Gv) / (2 * Ls))), 0)
Gm, G0, b0 = sp.symbols("G G_0 beta_0", positive=True)    # G = S + S_c (locked: along S_hat)
K_locked = K_def.subs({gx: 0, gy: 0, gz: Gm})
ck.sym("locked case: K = (S+S_c) cos(beta) + (S+S_c)^2/(2 L_*)", sp.simplify(K_locked - (Gm * cb + Gm**2 / (2 * Ls))), 0)
cosb_sym = sp.Symbol("cosbeta", real=True)
K0 = G0 * sp.cos(b0) + G0**2 / (2 * Ls)
solc = sp.solve(sp.Eq(Gm * cosb_sym + Gm**2 / (2 * Ls), K0), cosb_sym)
# eqn:cosbeta-reduced: [ (S_0+S_c0) cos(beta_0) + ((S_0+S_c0)^2 - (S+S_c)^2)/(2 L_*) ] / (S+S_c)
paper_cosb = (G0 * sp.cos(b0) + (G0**2 - Gm**2) / (2 * Ls)) / Gm
ck.sym("eqn:cosbeta-reduced (conservation of K between the initial and the current state)", red(solc[0] - paper_cosb), 0)
ck.sym("   limit L_* >> S+S_c: conservation of (S+S_c) cos(beta)", sp.limit(paper_cosb * Gm, Ls, sp.oo) - G0 * sp.cos(b0), 0)

# ---------------------------------------------------------------------------
# G. eqn:S+Sc-decreases
# ---------------------------------------------------------------------------
print("\n-- G. eqn:S+Sc-decreases")
Mcdot = -Mdot                                             # mass conservation
# first equality:  dS/dt + dS_c/dt = (dS/dM)|_thr dM/dt + (m_a/mu) dM_c/dt      [S_c = m_a M_c/mu]
total = (dSdM * Mdot + (m / mu) * Mcdot).subs(mu, al / M)
# eqn:S+Sc-decreases: -m_a^3 (m_a^2 - 4 alpha^2)/(mu (m_a^2 + 4 alpha^2)^2) dM/dt
paper_SScdot = (-(m**3 * (m**2 - 4 * al**2)) / (mu * (m**2 + 4 * al**2) ** 2) * Mdot).subs(mu, al / M)
ck.sym("eqn:S+Sc-decreases (second equality)", red(total - paper_SScdot), 0)
ck.sym("   equivalently dS/dt + dS_c/dt = -(m_a/(mu kappa)) dM/dt with kappa of eqn:kappa",
       red(paper_SScdot + (m / (al / M)) / paper_kappa * Mdot), 0)
# sign: dM/dt > 0 from eqn:dotM-threshold (Gamma_b < 0, kappa > 0 for alpha < m_a/2)
Mdot_sign = paper_Mdot_thr.subs((1 - (mu / m) * Sp) ** (-1), kap).subs({G_b1: -g1, G_b2: -g2})
ck.sym("   dM/dt = +(2 M_c kappa/m_a)(|Gamma_b1| |c_b1/c_a|^2 + 2 |Gamma_b2| |c_b2/c_a|^2) > 0, hence d(S+S_c)/dt < 0 for alpha < m_a/2",
       red(Mdot_sign - (2 * Mc * kap / m) * (g1 * r1sq + 2 * g2 * r2sq)), 0)
# independent route: S + S_c as an explicit function of X along (threshold + mass conservation)
u = (1 + X0) / (1 + X)
M_X, al_X = M0 * u, al0 * u
S_X = lc.threshold_atilde(m, al_X) * M_X**2               # eqn:threshold, S = atilde M^2
Sc_X = m * X * M_X**2 / al_X                              # S_c = m_a X M^2/alpha
G_X = S_X + Sc_X
dGdX = sp.diff(G_X, X)
via_paper = (-(m**3 * (m**2 - 4 * al_X**2)) / ((al0 / M0) * (m**2 + 4 * al_X**2) ** 2)) * sp.diff(M_X, X)
ck.sym("   cross-check: d(S+S_c)/dX computed from S(X) + S_c(X) explicitly = eqn:S+Sc-decreases with dM = M'(X) dX",
       red(dGdX - via_paper), 0)
ck.sym("   d(S+S_c)/dX = [m_a^2 (m_a^2-4 alpha^2)/(m_a^2+4 alpha^2)^2] S_c/(X(1+X)) > 0: S+S_c decreases with the cloud",
       red(dGdX - (m**2 * (m**2 - 4 * al_X**2) / (m**2 + 4 * al_X**2) ** 2) * Sc_X / (X * (1 + X))), 0)

# ---------------------------------------------------------------------------
# H. eqn:dotbeta-reduced by differentiating eqn:cosbeta-reduced along the flow
# ---------------------------------------------------------------------------
print("\n-- H. eqn:dotbeta-reduced")
Xdot = sp.Symbol("Xdot", real=True)
Kc = sp.Symbol("K", real=True)
c_, s_ = sp.symbols("c_beta s_beta", positive=True)       # cos(beta), sin(beta) at the current state
# eqn:cosbeta-reduced as a function of G = S + S_c at fixed K (= (S_0+S_c0) cos(beta_0) + (S_0+S_c0)^2/(2 L_*)):
Gv_ = sp.Symbol("G", positive=True)
cosb_G = (Kc - Gv_**2 / (2 * Ls)) / Gv_
dcos_dG = sp.diff(cosb_G, Gv_).subs(Kc, Gv_ * c_ + Gv_**2 / (2 * Ls))     # K re-expressed at the current state
# along the flow G = G(X), with dG/dX = [m_a^2 (m_a^2-4 alpha^2)/(m_a^2+4 alpha^2)^2] S_c/(X(1+X))  (part G, explicit S(X)+S_c(X))
pref1 = m**2 * (m**2 - 4 * al**2) / (m**2 + 4 * al**2) ** 2
dGdX_flow = pref1 * Sc / (X * (1 + X))
betadot_derived = (-dcos_dG * dGdX_flow * Xdot / s_).subs(Gv_, S + Sc)     # d(cos beta)/dt = -sin(beta) dbeta/dt
# eqn:dotbeta-reduced, first line:
#   m_a^2 (m_a^2-4 alpha^2)/(m_a^2+4 alpha^2)^2  Xdot/(X(1+X))  ( cot(beta)/(1+S/S_c) + S_c/(L_* sin(beta)) )
paper_bd1 = pref1 * Xdot / (X * (1 + X)) * ((c_ / s_) / (1 + S / Sc) + Sc / (Ls * s_))
ck.sym("eqn:dotbeta-reduced, first line (derivative of eqn:cosbeta-reduced along threshold + mass conservation)",
       red(betadot_derived - paper_bd1), 0)
# second line: insert eqn:dotX-reduced
geom = (cb / sb) / (1 + S / Sc) + Sc / (Ls * sb)
line1 = pref1 * paper_Xdot / (X * (1 + X)) * geom
# eqn:dotbeta-reduced, second line:
#   (2/m_a) (T_lt/T_tidal)^2 ( cot/(1+S/S_c) + S_c/(L_* sin) ) [ same bracket as eqn:dotX-reduced ]
paper_bd2 = (2 / m) * (Tlt / Ttid) ** 2 * geom * bracket(G_b1, G_b2, D1, D2)
ck.sym("eqn:dotbeta-reduced, second line (first line with eqn:dotX-reduced; the factor of eqn:kappa cancels)",
       red(line1 - paper_bd2), 0)
ck.sym("sign of dbeta/dt: cot(beta)/(1+S/S_c) + S_c/(L_* sin(beta)) = S_c [cos(beta) + (S+S_c)/L_*]/((S+S_c) sin(beta)); "
       "with dX/dt < 0, dbeta/dt < 0 iff cos(beta) + (S+S_c)/L_* > 0",
       red(geom - Sc * (cb + (S + Sc) / Ls) / ((S + Sc) * sb)), 0)

# fixed points of the reduced flow (Sec. 3.5: "two possible final states, where dX/dt = dbeta/dt = 0")
core = C1**2 * G_b1 * cb**2 / D1**2 + C2**2 * G_b2 * sb**2 / (2 * D2**2)     # < 0: cos and sin never vanish together
ck.sym("fixed points: dX/dt = X sin^2(beta) x 2(1+X) kappa/m_a (T_lt/T_tidal)^2 [C_1^2 Gamma_b1 cos^2/D_1^2 + C_2^2 Gamma_b2 sin^2/(2 D_2^2)], "
       "with a negative-definite bracket: zero iff X = 0 or sin(beta) = 0",
       red(paper_Xdot - X * sb**2 * 2 * (1 + X) * paper_kappa / m * (Tlt / Ttid) ** 2 * core), 0)
ck.sym("fixed points: dbeta/dt = S_c sin(beta) x (2/m_a)(T_lt/T_tidal)^2 [cos(beta) + (S+S_c)/L_*]/(S+S_c) x [same bracket]: "
       "zero if S_c = 0 or sin(beta) = 0 (and on the separatrix cos(beta) = -(S+S_c)/L_*, where dX/dt != 0)",
       red(paper_bd2 - Sc * sb * (2 / m) * (Tlt / Ttid) ** 2 * (cb + (S + Sc) / Ls) / (S + Sc) * core), 0)

# ---------------------------------------------------------------------------
# I. eqn:dotbeta-reduced directly from eqn:master-beta on the exact quasi-steady state
# ---------------------------------------------------------------------------
print("\n-- I. eqn:dotbeta-reduced directly from eqn:master-beta (no conservation law)")
lam = sp.Symbol("lambda")
for l in (1, 2):
    name = "(2,1) triplet" if l == 1 else "(3,2) quintet"
    # (i) strong orbital backreaction, eps*S_c/L_* = rho fixed: dbeta/dt starts at first order in T_lt/T_tidal
    qs = lc.QuasiSteady(l, order=1)
    qs.solve_series()
    sg, cq, sq = qs.sigma, qs.cb, qs.sb
    Cl1, Cl2 = lc.tidal_C1(qs.C, l), lc.tidal_C2(qs.C, l)
    k_l = sp.sqrt(sp.Rational(2, l)) * Cl1
    w0 = -k_l * qs.rho * cq + qs.g * (1 + sg)             # eqn:Omega-z-locked x T_lt
    bd = qs.series_of(qs.betadot.subs(qs.f_tau, 1), kmax=1)
    scale = {x: lam * x for x in qs.gam}
    lin = red(sp.diff(red(bd[1]).subs(scale), lam).subs(lam, 0))          # leading order in the widths
    gq1, gq2 = qs.gam[0], qs.gam[1]
    target = (sp.Rational(2, l) * (qs.rho / sq)
              * (Cl1**2 * (-gq1) * sq**2 * cq**2 / (1 + sg - w0) ** 2 + Cl2**2 * (-gq2) * sq**4 / (2 * (1 - w0) ** 2)))
    ck.sym(f"{name}: eqn:master-beta at order T_lt/T_tidal (S_c/L_* ~ T_tidal/T_lt) = the S_c/(L_* sin beta) term of "
           "eqn:dotbeta-reduced", red(lin - target), 0)
    # (ii) fixed orbit (L_* -> oo): dbeta/dt = -tau_x/S starts at second order
    qs = lc.QuasiSteady(l, order=2, rho=0, g=0)
    qs.solve_series()
    sg, cq, sq = qs.sigma, qs.cb, qs.sb
    Cl1, Cl2 = lc.tidal_C1(qs.C, l), lc.tidal_C2(qs.C, l)
    full = {qs.f_tau: 1}
    bd = [red(x.subs(full)) for x in qs.series_of(qs.betadot, kmax=2)]
    scale = {x: lam * x for x in qs.gam}
    lin = red(sp.diff(bd[2].subs(scale), lam).subs(lam, 0))
    gq1, gq2 = qs.gam[0], qs.gam[1]
    target = (sp.Rational(2, l) * (cq / sq) / (1 + 1 / sg)
              * (Cl1**2 * (-gq1) * sq**2 * cq**2 / (1 + sg) ** 2 + Cl2**2 * (-gq2) * sq**4 / 2))
    ck.true(f"{name}, fixed orbit: eqn:master-beta vanishes at orders (T_lt/T_tidal)^0 and ^1", bd[0] == 0 and bd[1] == 0)
    ck.sym(f"{name}, fixed orbit: eqn:master-beta (-tau_x/S) at order (T_lt/T_tidal)^2, leading order in the widths "
           "= the cot(beta)/(1+S/S_c) term of eqn:dotbeta-reduced", red(lin - target), 0)

# numerically exact quasi-steady state at fixed L_*/S (all terms of eqn:dotbeta-reduced at once)
qs = lc.QuasiSteady(1, order=1)
qs.solve_series()
sgv, cv, sv, Lam, gv = sp.Rational(7, 10), sp.Rational(4, 5), sp.Rational(3, 5), sp.Integer(2), sp.Rational(1, 20)
gam1v, gam2v = sp.Rational(1, 10**5), sp.Rational(3, 10**5)
res = []
for ee in (sp.Rational(1, 10**4), sp.Rational(1, 10**5)):
    vals = {qs.C: 9, qs.sigma: sgv, qs.cb: cv, qs.sb: sv, qs.rho: ee * sgv / Lam, qs.g: gv, qs.f_tau: 1,
            qs.eps: ee, qs.gam[0]: gam1v, qs.gam[1]: gam2v}
    r = qs.solve_exact(vals, dps=50)
    with mp.workdps(60):
        rsub = {}
        for j, z in enumerate(r):
            rsub[qs.r[j]] = sp.Float(mp.re(z), 55) + I * sp.Float(mp.im(z), 55)
            rsub[qs.rb[j]] = sp.Float(mp.re(z), 55) - I * sp.Float(mp.im(z), 55)
        bd_exact = sp.N(qs.betadot.subs(vals).subs(rsub), 50)
    # eqn:dotbeta-reduced (second line), units T_lt = S = 1, m_a = 1, C_1 = 9/sqrt2, C_2 = 9/2,
    # with Omega_z T_lt of eqn:Omega-z-locked
    w = -9 * ee * (sgv / Lam) * cv + gv * (1 + sgv)
    paper = (2 * ee**2 * ((cv / sv) / (1 + 1 / sgv) + sgv / (Lam * sv))
             * (sp.Rational(81, 2) * (-gam1v) * sv**2 * cv**2 / (1 + sgv - w) ** 2
                + sp.Rational(81, 4) * (-gam2v) * sv**4 / (2 * (1 - w) ** 2)))
    res.append((sp.re(bd_exact), sp.N(paper, 40)))
ck.num("(2,1) triplet, numerically exact quasi-steady state at fixed L_*/S = 2 (S_c/S=0.7, cos(beta)=0.8, "
       "gamma_dS S T_lt=0.05, T_lt/T_tidal=1e-5): eqn:master-beta = eqn:dotbeta-reduced",
       res[1][0], res[1][1], rtol=3e-4)
dev = [abs(float(a / b - 1)) for a, b in res]
ck.num("   the relative deviation is O(T_lt/T_tidal): ratio of deviations at 1e-4 and 1e-5", dev[0] / dev[1], 10, rtol=0.05)

# ---------------------------------------------------------------------------
# J. eqn:dotphi-locked
# ---------------------------------------------------------------------------
print("\n-- J. eqn:dotphi-locked")
# S_cx ~ -T_lt tau_y: pair (a, b_1), eqn:cloud-observables and eqn:torques with eqn:Lx-Ly-ab1
zz, zc = sp.symbols("z zbar")                             # c_a^* c_b1 and its conjugate
sL = sp.sqrt(m / 2)
Scx_pair = (Mc0 / mu) * (sL * zz + sL * zc)
Scy_pair = (Mc0 / mu) * (-I * sL * zz + I * sL * zc)
D1E = sp.Symbol("Delta_1", positive=True)                 # E_a - E_b1 = 1/T_lt
Gs1 = G_a + G_b1
tx_pair = -(Mc0 / mu) * ((I * D1E + Gs1) * sL * zz + (-I * D1E + Gs1) * sL * zc)
ty_pair = -(Mc0 / mu) * ((I * D1E + Gs1) * (-I * sL) * zz + (-I * D1E + Gs1) * (I * sL) * zc)
ck.sym("exact pair relation: tau_y = -S_cx/T_lt - (Gamma_a+Gamma_b1) S_cy  =>  S_cx ~ -T_lt tau_y for T_lt << T_abs",
       sp.expand(ty_pair - (-D1E * Scx_pair - Gs1 * Scy_pair)), 0)
ck.sym("exact pair relation: tau_x = +S_cy/T_lt - (Gamma_a+Gamma_b1) S_cx",
       sp.expand(tx_pair - (D1E * Scy_pair - Gs1 * Scx_pair)), 0)
# "S_cy can be neglected": on the exact-in-Gamma state c_b1/c_a = Vbar/[(1+sigma)(1+i gamma_1) - w]/T_lt
gam1, w_, sg_ = sp.symbols("gamma_1 w sigma", positive=True)
r1 = 1 / ((1 + sg_) * (1 + I * gam1) - w_)                # up to a real factor
r1c = lc.formal_conj(r1, {})
ck.sym("   S_cy/S_cx = Im(c_a^* c_b1)/Re(c_a^* c_b1) = -(1+S_c/S) |Gamma_b1| T_lt/(1+S_c/S-Omega_z T_lt) = O(T_lt/T_abs)",
       red((r1 - r1c) / (I * (r1 + r1c)) + (1 + sg_) * gam1 / (1 + sg_ - w_)), 0)

Jm, gdS, tau_y, tau_x, Scx, Scy = sp.symbols("J gamma_dS tau_y tau_x S_cx S_cy", real=True)
# eqn:master-varphi
phidot_master = (Jm / S) * (Scy * tau_x + (Ls * sb + Scx) * (gdS * Ls * S * sb - tau_y)) / ((Ls * sb + Scx) ** 2 + Scy**2)
line1_derived = phidot_master.subs({Scy: 0, Scx: -Tlt * tau_y})
# eqn:dotphi-locked, line 1:  J (gamma_dS L_* sin(beta) - tau_y/S)/(L_* sin(beta) - T_lt tau_y)
paper_l1 = Jm * (gdS * Ls * sb - tau_y / S) / (Ls * sb - Tlt * tau_y)
ck.sym("eqn:dotphi-locked, line 1: eqn:master-varphi with S_cy -> 0, S_cx -> -T_lt tau_y", red(line1_derived - paper_l1), 0)
# line 2 with eqn:tau_y_simple and eqn:Omega-z-locked
kk = sp.sqrt(2 / m) * C1 / Ttid
Oz_locked = -kk * (Sc / Ls) * cb + gdS * (S + Sc)                              # eqn:Omega-z-locked
ty_simple = kk * Sc * sb * cb / (1 + Sc / S - Oz_locked * Tlt)                 # eqn:tau_y_simple
# eqn:dotphi-locked, line 2:  J Omega_z/(S + S_c)
paper_l2 = Jm * Oz_locked / (S + Sc)
ck.sym("eqn:dotphi-locked, line 2: J Omega_z/(S+S_c) (exact identity given eqn:tau_y_simple and eqn:Omega-z-locked)",
       sp.simplify(paper_l1.subs(tau_y, ty_simple) - paper_l2), 0)
# line 3:  J [ gamma_dS - sqrt(2/m_a) (C_1/T_tidal) cos(beta)/((1+S/S_c) L_*) ]
paper_l3 = Jm * (gdS - sp.sqrt(2 / m) * (C1 / Ttid) * cb / ((1 + S / Sc) * Ls))
ck.sym("eqn:dotphi-locked, line 3", sp.simplify(paper_l2 - paper_l3), 0)

# independent route: rigid BH+cloud pair.  Sum of eqn:dotS and eqn:dotSc with S + S_c = G S_hat:
#   d(G S_hat)/dt = tau_* + gamma_dS L_* x (G S_hat),  tau_* = tau_{*,y} y_hat  (eqn:locked-tidal-torque),
# then eqn:azimuth-rate with J = G S_hat + L_*.
Shat = sp.Matrix([0, 0, 1])
Gtot = S + Sc
tsy = kk * Sc * sb * cb                                                       # eqn:locked-tidal-torque
dG = sp.Matrix([0, tsy, 0]) + gdS * (Ls * Lhat).cross(Gtot * Shat)
dShat = (dG - dG.dot(Shat) * Shat) / Gtot
Jvec = Gtot * Shat + Ls * Lhat
Jn = sp.sqrt(Jvec.dot(Jvec))
Jhat = Jvec / Jn
phidot_vec = Jhat.dot(Shat.cross(dShat)) / (1 - Jhat.dot(Shat) ** 2)           # eqn:azimuth-rate
ck.sym("eqn:dotphi-locked, line 3, independently: rigid pair d(S+S_c)/dt = tau_* + gamma_dS L_* x (S+S_c) "
       "inserted in eqn:azimuth-rate", sp.simplify(phidot_vec - paper_l3.subs(Jm, Jn)), 0)
# large-L_* interpretation: J/L_* -> 1 and the non-geodetic part is -tau_{*,y}/((S+S_c) sin beta)
nong = (paper_l3 - Jm * gdS).subs(Jm, Jn)
ck.sym("large L_*: precession rate (beyond geodetic) -> -sqrt(2/m_a) (C_1/T_tidal) cos(beta)/(1+S/S_c) "
       "= -tau_(*,y)/((S+S_c) sin(beta))", sp.simplify(sp.limit(nong, Ls, sp.oo) + tsy / ((S + Sc) * sb)), 0)

raise SystemExit(ck.summary())
