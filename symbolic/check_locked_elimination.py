#!/usr/bin/env python3
"""Secs. 3.1-3.2 of the paper: adiabatic elimination and self-consistent torques.

Verified here, starting from the master equations and definitions of Sec. 2
(eqn:master-ca, eqn:torques, eqn:tidal-torques, eqn:Omega-z,
eqn:cloud-observables, eqn:Lxy-matrix-elements, eqn:Vbar-L*, eqn:T_lt):

    eqn:tildecb, eqn:mathcal-V, eqn:adiabatic-elimination        (Sec. 3.1)
    eqn:Lx-Ly-ab1, eqn:tau_x, eqn:tau_y, eqn:locked-torque-combination,
    eqn:locked-feedback, eqn:locked-populations, eqn:tau_y_simple,
    eqn:locked-tidal-torque, eqn:Omega-z-locked                  (Sec. 3.2)

together with the statements made in the text: tau_x = 0, the size of the
neglected corrections (O(T_lt/T_tidal), O(T_lt/T_abs)), the suppression of
c_{b_i} for i >= 3 and the interpretation of the factor 1/(1 + S_c/S).

The last part compares the paper's leading-order formulae with the *exact*
quasi-steady state of the complete multiplet (all pairs of states in the
torques, the full eqn:Omega-z), expanded to next order: symbolically as a power
series and numerically (Newton iteration, 40 digits).

Run:  python symbolic/check_locked_elimination.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                    # checklib, locked_common
sys.path.insert(0, os.path.dirname(HERE))   # gravatom

import mpmath as mp
import sympy as sp

from checklib.verify import Checker
from checklib import qm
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

ck = Checker("Secs. 3.1-3.2 -- adiabatic elimination and torques "
             "(eqn:tildecb ... eqn:Omega-z-locked)")

# ---------------------------------------------------------------------------
# A. Sec. 3.1: eqn:tildecb, eqn:mathcal-V, eqn:adiabatic-elimination
# ---------------------------------------------------------------------------
print("\n-- A. Sec. 3.1: adiabatic elimination")
tau_x, tau_y, S, Oz_s = sp.symbols("tau_x tau_y S Omega_z", real=True)

# Premise: eqn:schrodinger-components with eqn:Omega (Omega_x = -tau_y/S,
# Omega_y = tau_x/S) gives the bracket of eqn:master-ca.
ok = True
for l in (1, 2, 3):
    Lx, Ly, Lz = qm.L_matrices(l)
    minus_Omega_dot_L = -((-tau_y / S) * Lx + (tau_x / S) * Ly + Oz_s * Lz)
    ok &= (minus_Omega_dot_L - ((tau_y * Lx - tau_x * Ly) / S - Oz_s * Lz)).expand() == sp.zeros(2 * l + 1)
ck.true("eqn:master-ca from eqn:schrodinger-components + eqn:Omega: "
        "-(Omega.L) = (tau_y L_x - tau_x L_y)/S - Omega_z L_z  (l = 1, 2, 3)", ok)

t, tp = sp.symbols("t t'", real=True)
E_a, E_b, G_b = sp.symbols("E_a E_b Gamma_b", real=True)
m_a, m_b = sp.symbols("m_a m_b", real=True)
c_a, c_b = sp.Function("c_a")(t), sp.Function("c_b")(t)
Oz_t = sp.Function("Omega_z", real=True)
V_ba = sp.Function("calV_ba")(t)        # depends on time through the torques

# eqn:master-ca for |b>, keeping only the dominant state |a> in the sum:
#   dc_b/dt = (-i E_b + Gamma_b + i m_b Omega_z) c_b - i calV_ba c_a ,
#   calV_ba = Vbar_ba + (tau_y L_x - tau_x L_y)_ba / S                 (eqn:mathcal-V)
dcb = (-I * E_b + G_b + I * m_b * Oz_t(t)) * c_b - I * V_ba * c_a
# eqn:tildecb:  ctilde_b = c_b exp[ i int_0^t (E_a - m_a Omega_z) dt' ]
phase = sp.exp(I * sp.Integral(E_a - m_a * Oz_t(tp), (tp, 0, t)))
ct_b, ct_a = c_b * phase, c_a * phase
lhs = sp.diff(ct_b, t).subs(sp.Derivative(c_b, t), dcb)
# eqn:mathcal-V (paper):  [i(E_a - E_b - (m_a - m_b) Omega_z) + Gamma_b] ctilde_b - i calV_ba ctilde_a
rhs = (I * (E_a - E_b - (m_a - m_b) * Oz_t(t)) + G_b) * ct_b - I * V_ba * ct_a
ck.sym("eqn:tildecb + eqn:master-ca (dominant state only) => eqn:mathcal-V", sp.expand(lhs - rhs), 0)

# quasi-steady state: d ctilde_b/dt = 0
cb_s, ca_s, V_s = sp.symbols("c_b c_a calV_ba")
sol = sp.solve((I * (E_a - E_b - (m_a - m_b) * Oz_s) + G_b) * cb_s - I * V_s * ca_s, cb_s)
assert len(sol) == 1
# eqn:adiabatic-elimination (paper):  c_b = calV_ba c_a / (E_a - E_b - (m_a - m_b) Omega_z - i Gamma_b)
paper_ae = V_s * ca_s / (E_a - E_b - (m_a - m_b) * Oz_s - I * G_b)
ck.sym("eqn:adiabatic-elimination = stationary point of eqn:mathcal-V", red(sol[0] - paper_ae), 0)

# "any subdominant state with Gamma_b < 0 will relax to the quasi-steady state":
# with constant coefficients the general solution is steady + K exp[(i delta + Gamma_b) t].
dlt, K = sp.symbols("delta K")
gen = paper_ae.subs(E_a - E_b - (m_a - m_b) * Oz_s, dlt) + K * sp.exp((I * dlt + G_b) * t)
ode = sp.diff(gen, t) - ((I * dlt + G_b) * gen - I * V_s * ca_s)
ck.sym("general solution of eqn:mathcal-V (constant coefficients) = steady state + K exp[(i delta + Gamma_b) t], "
       "transient decays iff Gamma_b < 0", red(ode), 0)

# ---------------------------------------------------------------------------
# B. eqn:Lx-Ly-ab1 for general l_a = m_a
# ---------------------------------------------------------------------------
print("\n-- B. eqn:Lx-Ly-ab1")
ok = True
for l in range(1, 7):
    Lx, Ly, Lz = qm.L_matrices(l)
    s = sp.sqrt(sp.Rational(l, 2))
    # paper: (L_x)_{a b1} = (L_x)_{b1 a} = sqrt(m_a/2);  (L_y)_{a b1} = -(L_y)_{b1 a} = -i sqrt(m_a/2)
    ok &= sp.simplify(Lx[0, 1] - s) == 0 and sp.simplify(Lx[1, 0] - s) == 0
    ok &= sp.simplify(Ly[0, 1] + I * s) == 0 and sp.simplify(Ly[1, 0] - I * s) == 0
ck.true("eqn:Lx-Ly-ab1 from the explicit multiplet matrices, l_a = m_a = 1..6", ok)

ok = True
for l in range(1, 5):
    Lx, Ly, Lz = qm.L_matrices(l)
    for j in range(2 * l + 1):
        for k in range(2 * l + 1):
            if abs(j - k) != 1:
                ok &= (Lx[j, k] == 0 and Ly[j, k] == 0)
            if j != k:
                ok &= Lz[j, k] == 0
ck.true("\"tau only receives contributions from adjacent states\": L_x, L_y connect Delta m = +-1 only, L_z is diagonal (l = 1..4)", ok)

lsym = sp.Symbol("l", positive=True)
# eqn:Lxy-matrix-elements with |a> = |l,l>, |b_1> = |l,l-1>:
Lp_ab = sp.sqrt(lsym * (lsym + 1) - (lsym - 1) * ((lsym - 1) + 1))   # (L_x + i L_y)_{a b1}: m_a = m_b + 1
Lm_ab = 0                                                           # (L_x - i L_y)_{a b1}: needs m_a = m_b - 1
ck.sym("eqn:Lx-Ly-ab1, symbolic l: (L_x)_{a b1} = sqrt(m_a/2)", sp.simplify((Lp_ab + Lm_ab) / 2 - sp.sqrt(lsym / 2)), 0)
ck.sym("eqn:Lx-Ly-ab1, symbolic l: (L_y)_{a b1} = -i sqrt(m_a/2)",
       sp.simplify((Lp_ab - Lm_ab) / (2 * I) + I * sp.sqrt(lsym / 2)), 0)

# ---------------------------------------------------------------------------
# C. eqn:tau_x, eqn:tau_y from eqn:torques restricted to the pair (a, b_1)
# ---------------------------------------------------------------------------
print("\n-- C. eqn:tau_x, eqn:tau_y")
Mc0, mu = sp.symbols("M_c0 mu", positive=True)
ar, ai, br, bi = sp.symbols("a_r a_i b_r b_i", real=True)
ca_, cb_ = ar + I * ai, br + I * bi
z = sp.expand(sp.conjugate(ca_) * cb_)
Rez, Imz = sp.re(z), sp.im(z)
okx = oky = okz = True
for l in (1, 2, 3):
    dim = 2 * l + 1
    Es = sp.symbols(f"E0:{dim}", real=True)
    Gs = sp.symbols(f"G0:{dim}", real=True)
    c = sp.zeros(dim, 1)
    c[0], c[1] = ca_, cb_
    tau = []
    for Li in qm.L_matrices(l):
        # eqn:torques: tau = -(M_c0/mu) sum_{a,b} [i(E_a - E_b) + (Gamma_a + Gamma_b)] L_ab c_a^* c_b
        tot = 0
        for j in range(dim):
            for k in range(dim):
                tot += (I * (Es[j] - Es[k]) + Gs[j] + Gs[k]) * Li[j, k] * sp.conjugate(c[j]) * c[k]
        tau.append(sp.expand(-(Mc0 / mu) * tot))
    D1, Gsum = Es[0] - Es[1], Gs[0] + Gs[1]
    # eqn:tau_x: -(M_c0/mu) sqrt(2 m_a) [ -(E_a - E_b1) Im(c_a^* c_b1) + (Gamma_a + Gamma_b1) Re(c_a^* c_b1) ]
    paper_tx = -(Mc0 / mu) * sp.sqrt(2 * l) * (-D1 * Imz + Gsum * Rez)
    # eqn:tau_y: -(M_c0/mu) sqrt(2 m_a) [ (E_a - E_b1) Re(c_a^* c_b1) + (Gamma_a + Gamma_b1) Im(c_a^* c_b1) ]
    paper_ty = -(Mc0 / mu) * sp.sqrt(2 * l) * (D1 * Rez + Gsum * Imz)
    okx &= sp.expand(tau[0] - paper_tx) == 0
    oky &= sp.expand(tau[1] - paper_ty) == 0
    # z component for the same state: the right-hand side of eqn:master-Sdot
    okz &= sp.expand(tau[2] + (2 * Mc0 / mu) * (l * Gs[0] * (ar**2 + ai**2) + (l - 1) * Gs[1] * (br**2 + bi**2))) == 0
ck.true("eqn:tau_x from eqn:torques, state (c_a, c_b1, 0, ...), explicit matrices l = 1, 2, 3", okx)
ck.true("eqn:tau_y from eqn:torques, state (c_a, c_b1, 0, ...), explicit matrices l = 1, 2, 3", oky)
ck.true("tau_z of the same state reproduces eqn:master-Sdot (l = 1, 2, 3)", okz)

# general m_a, formal conjugates: z = c_a^* c_b1, zc = c_a c_b1^*
m = sp.Symbol("m_a", positive=True)
ca, cab, cb1, cb1b = sp.symbols("c_a cbar_a c_b1 cbar_b1")
E_b1, G_a, G_b1, G_b2 = sp.symbols("E_b1 Gamma_a Gamma_b1 Gamma_b2", real=True)
Dl1 = sp.Symbol("Delta_1", positive=True)          # E_a - E_b1
zz, zc = cab * cb1, ca * cb1b
Lx_ab = Lx_ba = sp.sqrt(m / 2)                      # eqn:Lx-Ly-ab1
Ly_ab, Ly_ba = -I * sp.sqrt(m / 2), I * sp.sqrt(m / 2)
Gs1 = G_a + G_b1
tx_pair = -(Mc0 / mu) * ((I * Dl1 + Gs1) * Lx_ab * zz + (-I * Dl1 + Gs1) * Lx_ba * zc)
ty_pair = -(Mc0 / mu) * ((I * Dl1 + Gs1) * Ly_ab * zz + (-I * Dl1 + Gs1) * Ly_ba * zc)
Re_z, Im_z = (zz + zc) / 2, (zz - zc) / (2 * I)
ck.sym("eqn:tau_x, general m_a (pair sum of eqn:torques with eqn:Lx-Ly-ab1)",
       sp.expand(tx_pair - (-(Mc0 / mu) * sp.sqrt(2 * m) * (-Dl1 * Im_z + Gs1 * Re_z))), 0)
ck.sym("eqn:tau_y, general m_a (pair sum of eqn:torques with eqn:Lx-Ly-ab1)",
       sp.expand(ty_pair - (-(Mc0 / mu) * sp.sqrt(2 * m) * (Dl1 * Re_z + Gs1 * Im_z))), 0)

# ---------------------------------------------------------------------------
# D. eqn:locked-torque-combination, eqn:locked-feedback, eqn:locked-populations
# ---------------------------------------------------------------------------
print("\n-- D. self-consistent populations")
comb_exact = sp.expand(ty_pair - I * tx_pair)
# exact:  tau_y - i tau_x = -(M_c0/mu) sqrt(2 m_a) [ (E_a - E_b1) - i (Gamma_a + Gamma_b1) ] c_a^* c_b1
ck.sym("exact pair identity: tau_y - i tau_x = -(M_c0/mu) sqrt(2 m_a) [(E_a-E_b1) - i(Gamma_a+Gamma_b1)] c_a^* c_b1",
       sp.expand(comb_exact - (-(Mc0 / mu) * sp.sqrt(2 * m) * (Dl1 - I * Gs1) * zz)), 0)
# eqn:locked-torque-combination (paper): tau_y - i tau_x ~ -(M_c0/mu) sqrt(2 m_a) (E_a - E_b1) c_a^* c_b1
paper_comb = -(Mc0 / mu) * sp.sqrt(2 * m) * Dl1 * zz
lam = sp.Symbol("lambda", positive=True)   # bookkeeping: Gamma -> lambda Gamma
ratio = sp.simplify(comb_exact.subs({G_a: lam * G_a, G_b1: lam * G_b1}) / paper_comb)
ck.sym("eqn:locked-torque-combination = leading term for Gamma/(E_a-E_b1) -> 0", ratio.subs(lam, 0), 1)
ck.sym("   first neglected relative correction: -i (Gamma_a+Gamma_b1)/(E_a-E_b1) = O(T_lt/T_abs)",
       sp.diff(ratio, lam).subs(lam, 0), -I * Gs1 / Dl1)

# eqn:locked-feedback, first equality:
#   calV_{b1 a} c_a = Vbar_{b1 a} c_a + sqrt(m_a/2) (tau_y - i tau_x)/S c_a
Vb1a, Sc, S_ = sp.symbols("Vbar_b1a S_c S", real=True)
calV_b1a = Vb1a + (tau_y * Lx_ba - tau_x * Ly_ba) / S_          # eqn:mathcal-V with eqn:Lx-Ly-ab1
ck.sym("eqn:locked-feedback, 1st equality: calV_{b1 a} = Vbar_{b1 a} + sqrt(m_a/2) (tau_y - i tau_x)/S",
       sp.expand(calV_b1a - (Vb1a + sp.sqrt(m / 2) * (tau_y - I * tau_x) / S_)), 0)
# second equality, with the leading-order torque and S_c = m_a M_c0 |c_a|^2 / mu  (Sec. 3.1)
Sc_ident = m * Mc0 * ca * cab / mu
fb = (sp.sqrt(m / 2) * paper_comb / S_ * ca)
# paper: ... ~ Vbar_{b1 a} c_a - (S_c/S)(E_a - E_b1) c_b1
ck.sym("eqn:locked-feedback, 2nd equality: sqrt(m_a/2)(tau_y - i tau_x) c_a/S = -(S_c/S)(E_a-E_b1) c_b1 "
       "with S_c = m_a M_c0 |c_a|^2/mu", sp.expand(fb - (-(Sc_ident / S_) * Dl1 * cb1)), 0)

# calV_{b2 a} = Vbar_{b2 a}: the torque term has no (b_2, a) element
ok = True
for l in (1, 2, 3):
    Lx, Ly, Lz = qm.L_matrices(l)
    ok &= (Lx[2, 0] == 0 and Ly[2, 0] == 0 and Lx[0, 2] == 0 and Ly[0, 2] == 0)
ck.true("calV_{b2 a} = Vbar_{b2 a}: (L_x)_{b2 a} = (L_y)_{b2 a} = 0 (l = 1, 2, 3)", ok)

# E_a - E_{b_i} = i / T_lt  (eqn:E_nlm is linear in m; eqn:T_lt)
n_, al, at, M_ = sp.symbols("n alpha atilde M", positive=True)
okE = True
for i in (1, 2):
    dE = lc.E_hyperfine(n_, lsym, lsym, al, at, al / M_) - lc.E_hyperfine(n_, lsym, lsym - i, al, at, al / M_)
    okE &= sp.simplify(dE - i / lc.T_lt_general(n_, lsym, al, at, M_)) == 0
ck.true("E_a - E_{b_i} = i/T_lt for i = 1, 2 (eqn:E_nlm, eqn:T_lt)", okE)

# Vbar_{b1 a}, Vbar_{b2 a} from eqn:Vbar-L* (explicit L_{z'}^2) = eqn:Vb1a-Vb2a
beta = sp.Symbol("beta", real=True)
Cc, Ttid, Tlt = sp.symbols("C T_tidal T_lt", positive=True)
ok = True
for l in (1, 2, 3):
    V = lc.Vbar_matrix(l, beta, Cc, Ttid)
    C1, C2 = lc.tidal_C1(Cc, l), lc.tidal_C2(Cc, l)
    ok &= sp.simplify(V[1, 0] - (-(C1 / Ttid) * sp.sin(beta) * sp.cos(beta))) == 0
    ok &= sp.simplify(V[2, 0] - (-(C2 / Ttid) * sp.sin(beta) ** 2)) == 0
    if l >= 2:
        ok &= all(sp.simplify(V[j, 0]) == 0 for j in range(3, 2 * l + 1))
ck.true("premise eqn:Vb1a-Vb2a (and Vbar_{b_i a} = 0 for i >= 3) from -(C/T_tidal) L_{z'}^2, l = 1, 2, 3", ok)

# Self-consistent linear problem for c_b1: eqn:adiabatic-elimination with the EXACT pair torque
Oz, C1s, C2s = sp.symbols("Omega_z C_1 C_2", real=True)
eq_b1 = cb1 * (Dl1 - Oz - I * G_b1) - (Vb1a * ca + sp.sqrt(m / 2) * comb_exact / S_ * ca)
assert sp.diff(eq_b1, cb1, 2) == 0 and sp.diff(eq_b1, cb1b) == 0     # linear in c_b1, no c_b1^*
cb1_exact = sp.solve(eq_b1, cb1)[0]
cb1_exact = red(cb1_exact.subs(Mc0, Sc * mu / (m * ca * cab)))        # S_c = m_a M_c0 |c_a|^2/mu
sig = Sc / S_
ck.sym("exact-in-Gamma solution: c_b1/c_a = Vbar_{b1 a} / [(1+S_c/S)(E_a-E_b1 - i Gamma_b1) - i (S_c/S) Gamma_a - Omega_z]",
       red(cb1_exact / ca - Vb1a / ((1 + sig) * (Dl1 - I * G_b1) - I * sig * G_a - Oz)), 0)
cb1_lead = cb1_exact.subs({G_a: 0, G_b1: 0, Dl1: 1 / Tlt,
                           Vb1a: -(C1s / Ttid) * sp.sin(beta) * sp.cos(beta)})
# eqn:locked-populations (paper):
#   c_b1 ~ -(T_lt/T_tidal) C_1 sin(beta) cos(beta) / (1 + S_c/S - Omega_z T_lt) c_a
paper_cb1 = -(Tlt / Ttid) * C1s * sp.sin(beta) * sp.cos(beta) / (1 + Sc / S_ - Oz * Tlt) * ca
ck.sym("eqn:locked-populations, c_b1 (leading order in T_lt/T_abs)", red(cb1_lead - paper_cb1), 0)
gam1 = sp.Symbol("gamma_1", positive=True)          # -Gamma_b1 T_lt
rel = (cb1_exact.subs({G_a: 0, G_b1: -gam1 / Tlt, Dl1: 1 / Tlt}) / cb1_exact.subs({G_a: 0, G_b1: 0, Dl1: 1 / Tlt}))
ck.sym("   first neglected correction to c_b1: relative -i (1+S_c/S) |Gamma_b1| T_lt / (1+S_c/S-Omega_z T_lt) = O(T_lt/T_abs)",
       red(sp.diff(rel, gam1).subs(gam1, 0) - (-I * (1 + sig) / (1 + sig - Oz * Tlt))), 0)

# c_b2: eqn:adiabatic-elimination with calV_{b2 a} = Vbar_{b2 a}, E_a - E_b2 = 2/T_lt, m_a - m_b2 = 2
Vb2a, cb2 = sp.symbols("Vbar_b2a c_b2")
cb2_exact = sp.solve(cb2 * (2 / Tlt - 2 * Oz - I * G_b2) - Vb2a * ca, cb2)[0]
cb2_lead = cb2_exact.subs({G_b2: 0, Vb2a: -(C2s / Ttid) * sp.sin(beta) ** 2})
# eqn:locked-populations (paper):  c_b2 ~ -(T_lt/(2 T_tidal)) C_2 sin^2(beta) / (1 - Omega_z T_lt) c_a
paper_cb2 = -(Tlt / (2 * Ttid)) * C2s * sp.sin(beta) ** 2 / (1 - Oz * Tlt) * ca
ck.sym("eqn:locked-populations, c_b2 (factor 1/2 from E_a-E_b2 = 2/T_lt; no S_c/S term)", red(cb2_lead - paper_cb2), 0)

# "c_a^* c_b1 is real" => tau_x = 0, and eqn:tau_y_simple.
# The derived leading-order ratio c_b1/c_a contains no imaginary unit: it is real for real parameters.
r1_lead = red(cb1_lead / ca)
ck.true("leading-order c_b1/c_a (derived) is real, hence c_a^* c_b1 = |c_a|^2 c_b1/c_a is real",
        not r1_lead.has(I) and lc.formal_conj(r1_lead, {}) == r1_lead)
abs2 = Sc * mu / (m * Mc0)                                # |c_a|^2 from S_c = m_a M_c0 |c_a|^2/mu
lead = {zz: abs2 * r1_lead, zc: abs2 * lc.formal_conj(r1_lead, {}), G_a: 0, G_b1: 0, Dl1: 1 / Tlt}
tx_lead = red(tx_pair.subs(lead))                         # eqn:torques (pair), Gamma terms neglected
ty_lead = red(ty_pair.subs(lead))
ck.sym("tau_x = 0 (eqn:torques for the pair, Gamma terms neglected, with the derived c_b1)", tx_lead, 0)
# eqn:tau_y_simple (paper): C_1 sqrt(2/m_a) (S_c/T_tidal) sin(beta) cos(beta) / (1 + S_c/S - Omega_z T_lt)
paper_ty_simple = C1s * sp.sqrt(2 / m) * (Sc / Ttid) * sp.sin(beta) * sp.cos(beta) / (1 + Sc / S_ - Oz * Tlt)
ck.sym("eqn:tau_y_simple (eqn:torques for the pair, Gamma terms neglected, with the derived c_b1)",
       red(ty_lead - paper_ty_simple), 0)

# exact-in-Gamma torques of the pair (Gamma_a = 0): size of tau_x and of the correction to tau_y
r1x = (cb1_exact / ca).subs({G_a: 0, G_b1: -gam1 / Tlt, Dl1: 1 / Tlt,
                             Vb1a: -(C1s / Ttid) * sp.sin(beta) * sp.cos(beta)})
r1x_c = lc.formal_conj(r1x, {})
subs_pair = {zz: abs2 * r1x, zc: abs2 * r1x_c}
tx_ex = red((-(Mc0 / mu) * sp.sqrt(2 * m) * (-(1 / Tlt) * Im_z + (-gam1 / Tlt) * Re_z)).subs(subs_pair))
ty_ex = red((-(Mc0 / mu) * sp.sqrt(2 * m) * ((1 / Tlt) * Re_z + (-gam1 / Tlt) * Im_z)).subs(subs_pair))
w_ = Oz * Tlt
ck.sym("exact-in-Gamma pair torques: tau_x/tau_y = gamma_1 Omega_z T_lt / (1+S_c/S-Omega_z T_lt + (1+S_c/S) gamma_1^2), "
       "gamma_1 = |Gamma_b1| T_lt  [tau_x = O(T_lt/T_abs) tau_y, and vanishes if Omega_z = 0]",
       red(tx_ex / ty_ex - gam1 * w_ / (1 + sig - w_ + (1 + sig) * gam1**2)), 0)
ck.sym("   tau_y(exact)/eqn:tau_y_simple = 1 + O(gamma_1^2): first derivative in gamma_1 vanishes",
       red(sp.diff(ty_ex / paper_ty_simple, gam1).subs(gam1, 0)), 0)
ck.sym("   tau_y(exact)/eqn:tau_y_simple at gamma_1 = 0", red((ty_ex / paper_ty_simple).subs(gam1, 0)), 1)

# ---------------------------------------------------------------------------
# E. eqn:locked-tidal-torque from eqn:tidal-torques (explicit multiplets)
# ---------------------------------------------------------------------------
print("\n-- E. eqn:locked-tidal-torque")
for l in (1, 2, 3):
    dim = 2 * l + 1
    Ls = qm.L_matrices(l)
    V = lc.Vbar_matrix(l, beta, Cc, Ttid)
    e_a = sp.zeros(dim, 1)
    e_a[0] = 1
    absca2 = Sc * mu / (l * Mc0)            # |c_a|^2 from S_c = m_a M_c0 |c_a|^2/mu
    # eqn:tidal-torques: tau_* = (i M_c0/mu) sum (Vbar_ai L_ib - L_ai Vbar_ib) c_a^* c_b = (i M_c0/mu) <c|[Vbar, L]|c>
    taus = [sp.simplify((I * Mc0 / mu) * absca2 * (e_a.T * (V * Li - Li * V) * e_a)[0, 0]) for Li in Ls]
    C1 = lc.tidal_C1(Cc, l)
    # eqn:locked-tidal-torque (paper): tau_{*,y} ~ sqrt(2/m_a) C_1 S_c/T_tidal sin(beta) cos(beta)
    paper_tsy = sp.sqrt(sp.Rational(2, l)) * C1 * Sc / Ttid * sp.sin(beta) * sp.cos(beta)
    ck.sym(f"eqn:locked-tidal-torque, l = {l}: tau_(*,y) of the pure state |a> (explicit {dim}x{dim} matrices)",
           sp.simplify(taus[1] - paper_tsy), 0)
    ck.true(f"   l = {l}: tau_(*,x) = tau_(*,z) = 0 at this order", taus[0] == 0 and taus[2] == 0)

# tau_* . L_hat = 0 for an arbitrary state (used in Sec. 2.6; needed for eqn:Omega-z)
ok = True
for l in (1, 2):
    dim = 2 * l + 1
    Ls = qm.L_matrices(l)
    V = lc.Vbar_matrix(l, beta, Cc, Ttid)
    Lzp = lc.Lzprime(l, beta)
    ok &= sp.simplify(V * Lzp - Lzp * V) == sp.zeros(dim)
ck.true("premise: [Vbar, L.L_hat_*] = 0, hence tau_* . L_hat_* = 0 for any state (l = 1, 2)", ok)

# ---------------------------------------------------------------------------
# F. eqn:Omega-z-locked from eqn:Omega-z
# ---------------------------------------------------------------------------
print("\n-- F. eqn:Omega-z-locked")
Ls_, gdS = sp.symbols("L_star gamma_dS", positive=True)
Scx, Scz = sp.symbols("S_cx S_cz", real=True)
cot = sp.cos(beta) / sp.sin(beta)
# eqn:Omega-z:  Omega_z = -cot(beta) tau_y/S - tau_{*,y}/(L_* sin(beta)) + gamma_dS (S + S_cz - cot(beta) S_cx)
tsy = sp.Symbol("tau_star_y", real=True)
Omega_z_full = -cot * tau_y / S_ - tsy / (Ls_ * sp.sin(beta)) + gdS * (S_ + Scz - cot * Scx)
tsy_lead = sp.sqrt(2 / m) * C1s * Sc / Ttid * sp.sin(beta) * sp.cos(beta)       # eqn:locked-tidal-torque
# eqn:Omega-z-locked (paper): -sqrt(2/m_a) (C_1/T_tidal) (S_c/L_*) cos(beta) + gamma_dS (S + S_c)
paper_Oz = -sp.sqrt(2 / m) * (C1s / Ttid) * (Sc / Ls_) * sp.cos(beta) + gdS * (S_ + Sc)
kept = Omega_z_full.subs({tau_y: 0, Scx: 0, Scz: Sc, tsy: tsy_lead})
ck.sym("eqn:Omega-z-locked = eqn:Omega-z with tau_(*,y) -> eqn:locked-tidal-torque, S_cz -> S_c, "
       "dropping -cot(beta) tau_y/S and -gamma_dS cot(beta) S_cx", sp.simplify(kept - paper_Oz), 0)
# sizes of the dropped terms (leading-order values of tau_y and S_cx = -T_lt tau_y)
eps = sp.Symbol("epsilon", positive=True)       # T_lt/T_tidal
Dden = sp.Symbol("D", positive=True)            # 1 + S_c/S - Omega_z T_lt
ty_l = paper_ty_simple.subs({1 + Sc / S_ - Oz * Tlt: Dden}).subs(Ttid, Tlt / eps)
drop1 = sp.simplify((-cot * ty_l / S_) * Tlt)
ck.sym("   dropped term 1: -cot(beta) tau_y T_lt/S = -(T_lt/T_tidal) sqrt(2/m_a) C_1 (S_c/S) cos^2(beta)/D, "
       "D = 1+S_c/S-Omega_z T_lt   [O(T_lt/T_tidal), to be compared with D]",
       sp.simplify(drop1 + eps * sp.sqrt(2 / m) * C1s * (Sc / S_) * sp.cos(beta) ** 2 / Dden), 0)
drop2 = sp.simplify(gdS * (-cot * (-Tlt * ty_l)) / (gdS * Sc))
ck.sym("   dropped term 2: -gamma_dS cot(beta) S_cx relative to the kept gamma_dS S_c = "
       "(T_lt/T_tidal) sqrt(2/m_a) C_1 cos^2(beta)/D   [O(T_lt/T_tidal)]",
       sp.simplify(drop2 - eps * sp.sqrt(2 / m) * C1s * sp.cos(beta) ** 2 / Dden), 0)

# ---------------------------------------------------------------------------
# G. Exact quasi-steady state of the complete multiplet, expanded to next order
# ---------------------------------------------------------------------------
print("\n-- G. exact quasi-steady state of the multiplet (all pairs, full eqn:Omega-z)")

# G0. validation of the machinery: without feedback (sigma -> 0, fixed orbit, no geodetic term) the
#     self-consistent state must reduce to second-order Rayleigh-Schroedinger perturbation theory.
qs0 = lc.QuasiSteady(1, order=2, rho=0, g=0, gammas=[0, 0])
ser0 = qs0.solve_series()
Lzp = qs0.L[2] * qs0.cb + qs0.L[0] * qs0.sb
Vh = -qs0.C * Lzp * Lzp                         # Vbar T_lt / eps;  E_a - E_k = (m_a - m_k)
rs1 = [Vh[k, 0] / k for k in (1, 2)]
rs2 = [sum(Vh[b, k] * Vh[k, 0] / (b * k) for k in (1, 2)) - Vh[0, 0] * Vh[b, 0] / b**2 for b in (1, 2)]
ok = all(red(ser0[(j, 1)].subs(qs0.sigma, 0) - rs1[j - 1]) == 0 for j in (1, 2))
ok &= all(red(ser0[(j, 2)].subs(qs0.sigma, 0) - rs2[j - 1]) == 0 for j in (1, 2))
ck.true("machinery test (l = 1): for S_c/S -> 0 the quasi-steady series equals 1st+2nd order "
        "Rayleigh-Schroedinger perturbation theory in Vbar", ok)

for l in (1, 2):
    name = "(2,1) triplet" if l == 1 else "(3,2) quintet"
    qs = lc.QuasiSteady(l, order=1)                 # everything symbolic, leading order
    ser = qs.solve_series()
    sg, cb_, sb_ = qs.sigma, qs.cb, qs.sb
    C1, C2 = lc.tidal_C1(qs.C, l), lc.tidal_C2(qs.C, l)
    k_l = sp.sqrt(sp.Rational(2, l)) * C1           # sqrt(2/m_a) C_1
    # eqn:Omega-z-locked in units T_lt = S = 1:  Omega_z T_lt = -sqrt(2/m_a) C_1 (T_lt/T_tidal)(S_c/L_*) cos(beta)
    #                                                           + gamma_dS T_lt (S + S_c)
    w0 = -k_l * qs.rho * cb_ + qs.g * (1 + sg)
    Oz_series = qs.series_of(qs.Omega_z.subs(qs.f_tau, 1), kmax=1)
    ck.sym(f"{name}: eqn:Omega-z on the exact quasi-steady state, order (T_lt/T_tidal)^0 = eqn:Omega-z-locked",
           red(Oz_series[0] - w0), 0)
    g1_, g2_ = qs.gam[0], qs.gam[1]
    # exact in the widths, leading order in T_lt/T_tidal
    ex1 = -C1 * sb_ * cb_ / ((1 + sg) * (1 + I * g1_) - w0)
    ex2 = -C2 * sb_**2 / (2 * (1 - w0) + I * g2_)
    ck.sym(f"{name}: order (T_lt/T_tidal)^1 of c_b1/c_a = -C_1 sin cos/[(1+S_c/S)(1 + i gamma_1) - Omega_z T_lt]",
           red(ser[(1, 1)] - ex1), 0)
    ck.sym(f"{name}: order (T_lt/T_tidal)^1 of c_b2/c_a = -C_2 sin^2/[2(1 - Omega_z T_lt) + i gamma_2]",
           red(ser[(2, 1)] - ex2), 0)
    # eqn:locked-populations (paper), in the same units
    p1 = -C1 * sb_ * cb_ / (1 + sg - w0)
    p2 = -C2 * sb_**2 / (2 * (1 - w0))
    ck.sym(f"{name}: eqn:locked-populations (b_1) = leading order in T_lt/T_tidal and T_lt/T_abs of the exact state",
           red(ser[(1, 1)].subs({g1_: 0}) - p1), 0)
    ck.sym(f"{name}: eqn:locked-populations (b_2) = leading order in T_lt/T_tidal and T_lt/T_abs of the exact state",
           red(ser[(2, 1)].subs({g2_: 0}) - p2), 0)
    ck.sym(f"{name}:    O(T_lt/T_abs) correction to c_b2: relative -i gamma_2 / (2 (1 - Omega_z T_lt))",
           red(sp.diff(ser[(2, 1)] / p2, g2_).subs(g2_, 0) + I / (2 * (1 - w0))), 0)
    if l == 2:
        ck.true("(3,2) quintet: c_b3, c_b4 vanish at first order in Vbar (\"suppressed by higher powers of Vbar\")",
                ser[(3, 1)] == 0 and ser[(4, 1)] == 0)
    # leading-order torques and transverse cloud spin on the exact state (gamma -> 0)
    zero_g = {x: 0 for x in qs.gam}
    ty1 = qs.series_of(qs.tau[1], kmax=1)[1].subs(zero_g)
    tsy1 = qs.series_of(qs.taus_hat[1], kmax=0)[0]
    scx1 = qs.series_of(qs.Sc[0], kmax=1)[1].subs(zero_g)
    ck.sym(f"{name}: tau_y/S at order T_lt/T_tidal (all pairs) = eqn:tau_y_simple",
           red(ty1 - k_l * sg * sb_ * cb_ / (1 + sg - w0)), 0)
    ck.sym(f"{name}: tau_(*,y)/S at order T_lt/T_tidal = eqn:locked-tidal-torque",
           red(tsy1 - k_l * sg * sb_ * cb_), 0)
    ck.sym(f"{name}: S_cx = -T_lt tau_y at this order (no dissipation)", red(scx1 + ty1), 0)
    scz = qs.series_of(qs.Sc[2], kmax=1)
    ck.true(f"{name}: S_cz = S_c + O((T_lt/T_tidal)^2) with S_c = m_a M_c0 |c_a|^2/mu (third approximation in eqn:Omega-z-locked)",
            red(scz[0] - sg) == 0 and scz[1] == 0)

    # next order in T_lt/T_tidal (no dissipation): explicit coefficient of the neglected correction
    qs2 = lc.QuasiSteady(l, order=2, gammas=[0] * (2 * l))
    ser2 = qs2.solve_series()
    sg, cb_, sb_ = qs2.sigma, qs2.cb, qs2.sb
    C1, C2 = lc.tidal_C1(qs2.C, l), lc.tidal_C2(qs2.C, l)
    k_l = sp.sqrt(sp.Rational(2, l)) * C1
    w0 = -k_l * qs2.rho * cb_ + qs2.g * (1 + sg)
    kap1 = red(ser2[(1, 2)] / ser2[(1, 1)])         # c_b1 = paper * (1 + eps*kap1 + ...)
    kap2 = red(ser2[(2, 2)] / ser2[(2, 1)])
    # the part of kap1 due to the tau_y-dependence of Omega_z (first term of eqn:Omega-z), isolated by f_tau
    assert sp.diff(kap1, qs2.f_tau, 2) == 0
    part_tau = red(sp.diff(kap1, qs2.f_tau))
    ck.sym(f"{name}: correction to c_b1 from the tau_y-dependence of Omega_z: relative "
           "-(T_lt/T_tidal) sqrt(2/m_a) C_1 (S_c/S) cos^2(beta)/(1+S_c/S-Omega_z T_lt)^2  [\"at most O(T_lt/T_tidal)\"]",
           red(part_tau + k_l * sg * cb_**2 / (1 + sg - w0) ** 2), 0)
    if l == 2:
        ck.true("(3,2) quintet: c_b3, c_b4 first appear at second order in Vbar (non-zero coefficients of (T_lt/T_tidal)^2)",
                ser2[(3, 1)] == 0 and ser2[(4, 1)] == 0 and red(ser2[(3, 2)]) != 0 and red(ser2[(4, 2)]) != 0)
    if l == 1:
        fixed = {qs2.rho: 0, qs2.g: 0, qs2.f_tau: 1}
        # fixed orbit, no geodetic term: closed form of the first neglected correction
        ck.sym("(2,1) triplet, fixed orbit: c_b1 = eqn:locked-populations x {1 + (T_lt/T_tidal) C "
               "[4 cos^2 + (3 S_c/S - 1)(1 + S_c/S) sin^2] / [4 (1+S_c/S)^2] + ...}",
               red(kap1.subs(fixed) - qs2.C * (4 * cb_**2 + (3 * sg - 1) * (1 + sg) * sb_**2) / (4 * (1 + sg) ** 2)), 0)

    # numerically exact solution of the nonlinear quasi-steady equations (40 digits)
    vals = {qs2.C: lc.TIDAL_C[(l + 1, l)], sg: sp.Rational(7, 10), cb_: sp.Rational(4, 5), sb_: sp.Rational(3, 5),
            qs2.rho: sp.Rational(3, 10), qs2.g: sp.Rational(1, 20), qs2.f_tau: 1}
    k1v, k2v = complex(kap1.subs(vals)), complex(kap2.subs(vals))
    lead1, lead2 = ser2[(1, 1)].subs(vals), ser2[(2, 1)].subs(vals)
    dev = {}
    for ee in (sp.Rational(1, 10**3), sp.Rational(1, 10**4), sp.Rational(1, 10**6)):
        v = dict(vals)
        v[qs2.eps] = ee
        r = qs2.solve_exact(v)
        dev[ee] = (r[0] / mp.mpf(sp.N(ee * lead1, 45)) - 1, r[1] / mp.mpf(sp.N(ee * lead2, 45)) - 1)
    e6, e3, e4 = sp.Rational(1, 10**6), sp.Rational(1, 10**3), sp.Rational(1, 10**4)
    ck.num(f"{name}: exact c_b1/eqn:locked-populations - 1 = (T_lt/T_tidal) x [series coefficient] "
           "(numerically exact state at T_lt/T_tidal = 1e-6; S_c/S=0.7, cos(beta)=0.8, eps S_c/L_*=0.3, gamma_dS S T_lt=0.05)",
           mp.re(dev[e6][0]) / mp.mpf(10) ** -6, k1v.real, rtol=1e-4)
    ck.num(f"{name}: same for c_b2", mp.re(dev[e6][1]) / mp.mpf(10) ** -6, k2v.real, rtol=1e-4)
    rem3 = dev[e3][0] - mp.mpf(10) ** -3 * k1v.real
    rem4 = dev[e4][0] - mp.mpf(10) ** -4 * k1v.real
    ck.num(f"{name}: the remainder after the first correction is second order (ratio of remainders at 1e-3 and 1e-4)",
           mp.re(rem3 / rem4), 100, rtol=0.05)
    print(f"      relative O(T_lt/T_tidal) coefficients at this point: c_b1: {k1v.real:+.4f}, c_b2: {k2v.real:+.4f}")

# with dissipation: the numerically exact state against the paper's formula (T_lt/T_tidal = 1e-16, so
# that only the dependence on the widths is probed)
qs = lc.QuasiSteady(1, order=1)
ser = qs.solve_series()
vals = {qs.C: 9, qs.sigma: sp.Rational(7, 10), qs.cb: sp.Rational(4, 5), qs.sb: sp.Rational(3, 5),
        qs.rho: sp.Rational(3, 10), qs.g: sp.Rational(1, 20), qs.f_tau: 1, qs.eps: sp.Rational(1, 10**16)}
w0v = (-9 * sp.Rational(3, 10) * sp.Rational(4, 5) + sp.Rational(1, 20) * sp.Rational(17, 10))
p1v = -(9 / sp.sqrt(2)) * sp.Rational(12, 25) / (sp.Rational(17, 10) - w0v)     # eqn:locked-populations / eps
xv = sp.Rational(17, 10) / (sp.Rational(17, 10) - w0v)                           # (1+sigma)/(1+sigma-w0)
gv = sp.Rational(1, 1000)
v = dict(vals)
v[qs.gam[0]], v[qs.gam[1]] = gv, 2 * gv
r = qs.solve_exact(v)
dev = r[0] / mp.mpf(sp.N(vals[qs.eps] * p1v, 45)) - 1
ck.num("(2,1) triplet with widths: Im[exact c_b1/eqn:locked-populations - 1]/gamma_1 -> -(1+S_c/S)/(1+S_c/S-Omega_z T_lt) "
       "(numerically exact state, gamma_1 = |Gamma_b1| T_lt = 1e-3)  [phase of c_b1: O(T_lt/T_abs)]",
       mp.im(dev) / mp.mpf(10) ** -3, mp.mpf(sp.N(-xv, 30)), rtol=1e-4)
ck.num("(2,1) triplet with widths: Re[exact c_b1/eqn:locked-populations - 1]/gamma_1^2 -> -[(1+S_c/S)/(1+S_c/S-Omega_z T_lt)]^2 "
       " [modulus of c_b1: only O((T_lt/T_abs)^2)]",
       mp.re(dev) / mp.mpf(10) ** -6, mp.mpf(sp.N(-xv**2, 30)), rtol=1e-4)

# ---------------------------------------------------------------------------
# H. Interpretation of the factor 1/(1 + S_c/S)
# ---------------------------------------------------------------------------
print("\n-- H. the factor 1/(1 + S_c/S)")
# (i) fixed orbital plane (Omega_z = 0): the BH receives the fraction S/(S+S_c) of the tidal torque, i.e.
#     BH and cloud precess at the common rate tau_(*,y)/(S+S_c)
ty0 = paper_ty_simple.subs(Oz, 0)
ck.sym("Omega_z = 0: tau_y/S = tau_(*,y)/(S+S_c) (BH precession rate = rigid precession of the pair)",
       sp.simplify(ty0 / S_ - tsy_lead / (S_ + Sc)), 0)
ck.sym("Omega_z = 0: (tau_(*,y) - tau_y)/S_c = tau_y/S (cloud and BH co-precess)",
       sp.simplify((tsy_lead - ty0) / Sc - ty0 / S_), 0)
# (ii) independent derivation of eqn:tau_y_simple: angular-momentum balance of the cloud in the rotating
#      BH frame.  eqn:dotSc without the geodetic term (freely falling frame): dS_c/dt|_ff = -tau + tau_*;
#      kinematics: dS_c/dt|_ff = dS_c/dt|_rot + Omega x S_c with Omega of eqn:Omega; stationary transverse
#      components in the BH frame; S_cx = -T_lt tau_y, S_cy = T_lt tau_x (Lense-Thirring torque, Gamma -> 0).
txu, tyu, tsx = sp.symbols("tau_x tau_y tau_star_x", real=True)
Om = sp.Matrix([-tyu / S_, txu / S_, Oz])                       # eqn:Omega
Scv = sp.Matrix([-Tlt * tyu, Tlt * txu, Sc])
bal = Om.cross(Scv) - sp.Matrix([-txu + tsx, -tyu + tsy, 0])
solb = sp.solve([bal[0], bal[1]], [txu, tyu], dict=True)[0]
ck.sym("independent route: cloud angular-momentum balance in the BH frame gives tau_y = tau_(*,y)/(1+S_c/S-Omega_z T_lt)",
       sp.simplify(solb[tyu] - tsy / (1 + Sc / S_ - Oz * Tlt)), 0)
ck.sym("   and tau_x = tau_(*,x)/(1+S_c/S-Omega_z T_lt) = 0 at leading order",
       sp.simplify(solb[txu] - tsx / (1 + Sc / S_ - Oz * Tlt)), 0)

raise SystemExit(ck.summary())
