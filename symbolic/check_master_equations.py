#!/usr/bin/env python3
"""Sec. 2.9 (sec:master-equations) -- the assembled closed system.

Part A (symbolic, arbitrary states): eqn:master-ca follows term by term from
eqn:schrodinger-components with eqn:Omega; eqn:master-Mdot, eqn:master-Sdot
(= tau_z of eqn:torques), eqn:master-beta, eqn:master-varphi are the equations
derived in Secs. 2.5-2.8.

Part B (the closed system as a whole).  The right-hand sides of
eqn:master-ca ... eqn:master-varphi are coded *exactly as printed* (function
``master``) and evaluated on random states of the (2,1) triplet and of the
(3,2) quintuplet with random parameters, in exact arithmetic (Gaussian-rational
amplitudes, rational parameters, rational sin/cos of beta and beta/2) and, for
the triplet, also fully symbolically.  The spectrum (E_a, Gamma_a) is left
completely arbitrary.  Tests:

 (a) d(M + M_c)/dt = 0;
 (b) dJ/dt = 0 for the vector J = S + S_c + L_* in the external frame, the
     external-frame rate of each vector being reconstructed from the frame
     rates (Omega, betadot) and from the BH-frame components (this tests
     eqn:Omega-z and eqn:master-beta jointly); each of eqn:dotS, eqn:dotSc,
     eqn:dotL is also recovered separately;
 (c) eqn:master-cprime with the printed Omega' is equivalent to eqn:master-ca
     under c = d(beta(t)) c';
 (d) |L_*| and K (eqn:Scons) are conserved;
 (e) eqn:master-varphi equals the azimuth rate of S_hat about J computed from
     the external-frame dS/dt.

Part C: every sign in the printed system is flipped in turn and shown to be
caught by at least one of (a)-(e).

Part D (numerical, end to end): the master equations are integrated in time and
compared with an independent, gauge-free integration in a fixed external frame
(Schroedinger equation with H_dS, eqn:dotS and eqn:dotL for the vectors S and
L_*; no rotating frame, no Omega, no betadot).  Amplitudes (including their
phases), M, S, beta and the azimuth agree; the spectrum used there is a toy one
with O(1) rates, since the equivalence must hold for any spectrum.

Run:  python symbolic/check_master_equations.py
"""
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import sympy as sp

from checklib import qm
from checklib.verify import Checker
import frames_common as fc

I = sp.I
_T0 = time.time()


def section(title):
    print(f"\n-- {title} " + "-" * max(3, 74 - len(title)) + f" [t = {time.time() - _T0:.1f} s]")


ck = Checker("Sec. 2.9 -- master equations (eqn:master-ca ... eqn:master-varphi) as a closed system")


# ===========================================================================
# The master equations, exactly as printed
# ===========================================================================
def cloud_spin(l, c, Mc0, mu):
    # eqn:cloud-observables:  S_c = (M_c0/mu) sum_{a,b} c_a^* L_ab c_b
    L = qm.L_matrices(l)
    dim = 2 * l + 1
    return [(Mc0 / mu) * sum(sp.conjugate(c[a]) * L[k][a, b] * c[b] for a in range(dim) for b in range(dim)
                             if L[k][a, b] != 0) for k in range(3)]


def torque(l, c, E, G, Mc0, mu, sg=lambda name: 1):
    # eqn:torques:  tau = -(M_c0/mu) sum_{a,b} [ i (E_a - E_b) + (Gamma_a + Gamma_b) ] L_ab c_a^* c_b
    L = qm.L_matrices(l)
    dim = 2 * l + 1
    return [-sg("tau: overall sign") * (Mc0 / mu) * sum(
        (sg("tau: i(E_a - E_b)") * I * (E[a] - E[b]) + (G[a] + G[b])) * L[k][a, b] * sp.conjugate(c[a]) * c[b]
        for a in range(dim) for b in range(dim) if L[k][a, b] != 0) for k in range(3)]


def tidal_torque(l, c, V, Mc0, mu, sg=lambda name: 1):
    # eqn:tidal-torques:  tau_* = (i M_c0/mu) sum_{a,b,i} ( Vbar_ai L_ib - L_ai Vbar_ib ) c_a^* c_b
    L = qm.L_matrices(l)
    dim = 2 * l + 1
    out = []
    for k in range(3):
        VL = V * L[k] - L[k] * V          # sum_i ( Vbar_ai L_ib - L_ai Vbar_ib )
        out.append(sg("tau_*: overall sign") * I * (Mc0 / mu) * sum(
            VL[a, b] * sp.conjugate(c[a]) * c[b] for a in range(dim) for b in range(dim)))
    return out


def master(l, c, p, mut=(), norm=lambda e: e):
    """Right-hand sides of the master equations as printed.

    ``c``: column of BH-frame amplitudes; ``p``: dict with the spectrum
    ``E``, ``G`` (lists, m = l..-l), the tidal matrix ``V`` (BH basis), and
    ``Mc0, mu, S, sb, cb, Ls, gam`` (sb, cb = sin, cos of beta).
    ``mut``: names of printed signs to flip (mutation tests).
    ``norm``: optional normal form applied to intermediate results (``sp.expand``
    keeps exact numbers compact); it does not change any value.
    """
    sg = lambda name: -1 if name in mut else 1
    E, G, V, Mc0, mu, S, sb, cb, Ls, gam = (p[k] for k in ("E", "G", "V", "Mc0", "mu", "S", "sb", "cb", "Ls", "gam"))
    L = qm.L_matrices(l)
    ms = qm.ms(l)
    dim = 2 * l + 1
    tau = [norm(t) for t in torque(l, c, E, G, Mc0, mu, sg)]          # eqn:torques
    taus = [norm(t) for t in tidal_torque(l, c, V, Mc0, mu, sg)]      # eqn:tidal-torques
    Sc = [norm(t) for t in cloud_spin(l, c, Mc0, mu)]                 # eqn:cloud-observables
    cot = cb / sb
    # eqn:Omega-z:
    #   Omega_z = -cot(beta) tau_y/S - tau_{*,y}/(L_* sin(beta)) + gamma_dS ( S + S_cz - cot(beta) S_cx )
    Oz = (-sg("Omega_z: cot(beta) tau_y/S") * cot * tau[1] / S
          - sg("Omega_z: tau_*y/(L_* sin(beta))") * taus[1] / (Ls * sb)
          + sg("Omega_z: gamma_dS (...)") * gam * (S + sg("Omega_z: S_cz") * Sc[2]
                                                   - sg("Omega_z: cot(beta) S_cx") * cot * Sc[0]))
    Oz = norm(Oz)
    # eqn:master-ca:
    #   dc_a/dt = (-i E_a + Gamma_a + i m_a Omega_z) c_a - i sum_b [ Vbar_ab + (tau_y L_x - tau_x L_y)_ab / S ] c_b
    cdot = sp.zeros(dim, 1)
    for a in range(dim):
        cdot[a] = ((-I * E[a] + G[a] + sg("master-ca: i m_a Omega_z") * I * ms[a] * Oz) * c[a]
                   - I * sum((V[a, b] + sg("master-ca: (tau_y L_x - tau_x L_y)/S")
                              * (tau[1] * L[0][a, b] - sg("master-ca: relative sign of tau_x L_y") * tau[0] * L[1][a, b]) / S)
                             * c[b] for b in range(dim)))
        cdot[a] = norm(cdot[a])
    # eqn:master-Mdot:  dM/dt = -2 M_c0 sum_a Gamma_a |c_a|^2
    Mdot = -sg("master-Mdot") * 2 * Mc0 * sum(G[a] * sp.conjugate(c[a]) * c[a] for a in range(dim))
    # eqn:master-Sdot:  dS/dt = -(2 M_c0/mu) sum_a m_a Gamma_a |c_a|^2
    Sdot = -sg("master-Sdot") * (2 * Mc0 / mu) * sum(ms[a] * G[a] * sp.conjugate(c[a]) * c[a] for a in range(dim))
    # eqn:master-beta:  dbeta/dt = -tau_x/S + tau_{*,z}/(L_* sin(beta)) + gamma_dS S_cy
    bdot = (-sg("master-beta: tau_x/S") * tau[0] / S + sg("master-beta: tau_*z/(L_* sin(beta))") * taus[2] / (Ls * sb)
            + sg("master-beta: gamma_dS S_cy") * gam * Sc[1])
    Mdot, Sdot, bdot = norm(Mdot), norm(Sdot), norm(bdot)
    # eqn:master-varphi:
    #   dvarphi/dt = (J/S) [ S_cy tau_x + (L_* sin(beta) + S_cx)(gamma_dS L_* S sin(beta) - tau_y) ]
    #                      / [ (L_* sin(beta) + S_cx)^2 + S_cy^2 ]
    J2 = norm((Ls * sb + Sc[0]) ** 2 + Sc[1] ** 2 + (S + Sc[2] + Ls * cb) ** 2)        # |S + S_c + L_*|^2
    J = sp.sqrt(J2)
    phi_num = norm(sg("master-varphi: S_cy tau_x") * Sc[1] * tau[0]
                   + (Ls * sb + Sc[0]) * (sg("master-varphi: gamma_dS L_* S sin(beta)") * gam * Ls * S * sb
                                          - sg("master-varphi: tau_y") * tau[1]))
    phi_den = norm((Ls * sb + Sc[0]) ** 2 + sg("master-varphi: S_cy^2 in the denominator") * Sc[1] ** 2)
    phi_pref = (J / S) ** sg("master-varphi: prefactor J/S (inverted)")
    phidot = phi_pref * phi_num / phi_den
    # eqn:Omega (x, y) and eqn:Omega-x-prime, eqn:Omega-y-prime, eqn:Omega-z-prime
    Om = [-sg("eqn:Omega: Omega_x = -tau_y/S") * tau[1] / S, sg("eqn:Omega: Omega_y = tau_x/S") * tau[0] / S, Oz]
    Omp = [-(tau[1] / S) * cb - sg("Omega'_x': Omega_z sin(beta)") * Oz * sb,
           tau[0] / S + sg("Omega'_y': betadot") * bdot,
           -sg("Omega'_z': (tau_y/S) sin(beta)") * (tau[1] / S) * sb + Oz * cb]
    Omp = [norm(o) for o in Omp]
    return dict(cdot=cdot, Mdot=Mdot, Sdot=Sdot, bdot=bdot, phidot=phidot, tau=tau, taus=taus, Sc=Sc, Om=Om, Omp=Omp,
                J=J, J2=J2, phi_pref=phi_pref, phi_num=phi_num, phi_den=phi_den)


def master_cprime(l, cp, p, r, d):
    # eqn:master-cprime:  dc_a'/dt = -i sum_b' [ H_a'b' + Vbar_a'b' - Omega' . L_a'b' ] c_b'
    # with H_a'b', Vbar_a'b' the matrices of H, Vbar on the orbit-frame states (H' = d^dag H d, Vbar' = d^dag Vbar d)
    dim = 2 * l + 1
    H = sp.diag(*[p["E"][a] + I * p["G"][a] for a in range(dim)])
    Hp, Vp = d.T * H * d, d.T * p["V"] * d
    return -I * (Hp + Vp - qm.L_dot(l, r["Omp"])) * cp


# ===========================================================================
# The tests (a)-(e)
# ===========================================================================
def closed_system_residuals(l, c, p, d, d_beta, mut=(), norm=lambda e: e, with_c=True):
    """Residuals (all must vanish identically) of the tests (a)-(e) described in the module docstring."""
    r = master(l, c, p, mut, norm)
    Mc0, mu, S, sb, cb, Ls, gam = (p[k] for k in ("Mc0", "mu", "S", "sb", "cb", "Ls", "gam"))
    L = qm.L_matrices(l)
    dim = 2 * l + 1
    cdot, cc, cdc = r["cdot"], c.conjugate(), r["cdot"].conjugate()
    ex, ez = sp.Matrix([1, 0, 0]), sp.Matrix([0, 0, 1])
    zp, xp = sb * ex + cb * ez, cb * ex - sb * ez                 # eqn:axes
    Svec, Lvec, Sc = S * ez, Ls * zp, sp.Matrix(r["Sc"])
    tau, taus = sp.Matrix(r["tau"]), sp.Matrix(r["taus"])
    res = {}
    # (a) M_c = M_c0 sum |c_a|^2
    Mc_dot = Mc0 * sum(cdc[a] * c[a] + cc[a] * cdot[a] for a in range(dim))
    res["(a) d(M + M_c)/dt"] = [r["Mdot"] + Mc_dot]
    # (b) external-frame rates on the BH axes: the BH axes rotate at Omega w.r.t. the ff frame, which precesses
    #     at gamma_dS L_* w.r.t. external axes (eqn:geodetic):  dA/dt|_ext = d(components)/dt + (Omega + gamma_dS L_*) x A
    w = sp.Matrix(r["Om"]) + gam * Lvec
    dSc_comp = sp.Matrix([norm((Mc0 / mu) * ((cdc.T * L[k] * c)[0, 0] + (cc.T * L[k] * cdot)[0, 0])) for k in range(3)])
    dS_ext = r["Sdot"] * ez + fc.cross(w, Svec)
    dSc_ext = dSc_comp + fc.cross(w, Sc)
    dL_ext = Ls * r["bdot"] * xp + fc.cross(w, Lvec)              # |L_*| constant, direction (sin b, 0, cos b)
    res["(b) dJ/dt, J = S + S_c + L_* (external frame)"] = list(dS_ext + dSc_ext + dL_ext)
    res["(b1) reconstructed dS/dt - [eqn:dotS]"] = list(dS_ext - (tau + gam * fc.cross(Lvec, Svec)))
    res["(b2) reconstructed dS_c/dt - [eqn:dotSc]"] = list(dSc_ext - (-tau + taus + gam * fc.cross(Lvec, Sc)))
    res["(b3) reconstructed dL_*/dt - [eqn:dotL]"] = list(dL_ext - (-taus + gam * fc.cross(Svec + Sc, Lvec)))
    # (c) orbit frame: c = d(beta(t)) c'  ==>  dc'/dt = d^T ( dc/dt - d(d)/dbeta betadot c' )
    if with_c:
        cp = (d.T * c).applyfunc(norm)
        cp_dot_from_bh = d.T * (cdot - d_beta * r["bdot"] * cp)
        res["(c) eqn:master-cprime - [eqn:master-ca transformed with c = d(beta(t)) c']"] = list(master_cprime(l, cp, p, r, d) - cp_dot_from_bh)
    # (d) |L_*|: projection of eqn:dotL on L_hat_*;  K of eqn:Scons from the BH-frame scalars S, S_c, beta
    res["(d) d|L_*|/dt = L_hat_* . (eqn:dotL)"] = [fc.dot(-taus + gam * fc.cross(Svec + Sc, Lvec), zp)]
    # K = (S + S_c).L_hat_* + |S + S_c|^2/(2 L_*)
    #   = S cos(b) + S_cx sin(b) + S_cz cos(b) + (S^2 + 2 S S_cz + S_c.S_c)/(2 L_*)
    dK = (r["Sdot"] * (cb + (S + Sc[2]) / Ls)
          + dSc_comp[0] * (sb + Sc[0] / Ls) + dSc_comp[1] * Sc[1] / Ls + dSc_comp[2] * (cb + (S + Sc[2]) / Ls)
          + r["bdot"] * (-S * sb + Sc[0] * cb - Sc[2] * sb))
    res["(d) dK/dt (eqn:Scons)"] = [dK]
    # (e) eqn:azimuth-rate with the reconstructed external-frame dS/dt (S_hat = z, J on the BH axes):
    #       varphidot = J_hat.(S_hat x dS_hat/dt)/(1 - (J_hat.S_hat)^2) = J [J.(z x dS_hat/dt)] / (J_x^2 + J_y^2),
    #     to be compared with eqn:master-varphi = pref * phi_num/phi_den, pref = J/S.  Both sides are proportional
    #     to J = |J|; dividing by J and cross-multiplying gives a residual without square roots or denominators:
    Jvec = Svec + Sc + Lvec
    dShat = (dS_ext - ez * dS_ext[2]) / S
    direct = fc.dot(Jvec, fc.cross(ez, dShat))                 # J . (S_hat x dS_hat/dt)
    res["(e) eqn:master-varphi - [azimuth rate of S_hat about J from dS/dt]"] = [
        (r["phi_pref"] / r["J"]) * r["phi_num"] * (Jvec[0] ** 2 + Jvec[1] ** 2) - direct * r["phi_den"]]
    return res


# ===========================================================================
# A. term-by-term derivation
# ===========================================================================
section("A. the master equations, term by term")
S_, Ls_, gam_, Mc0_, mu_ = sp.symbols("S L_* gamma_dS M_c0 mu", positive=True)
tx, ty, Ozs = sp.symbols("tau_x tau_y Omega_z", real=True)
for l in (1, 2):
    dim = 2 * l + 1
    ms = qm.ms(l)
    L = qm.L_matrices(l)
    E = list(sp.symbols(f"E0:{dim}", real=True))
    G = list(sp.symbols(f"Gamma0:{dim}", real=True))
    V = sp.Matrix(dim, dim, lambda i, j: sp.Symbol(f"V_{i}{j}"))
    # eqn:schrodinger-components with eqn:Omega (Omega_x = -tau_y/S, Omega_y = tau_x/S):
    Om = [-ty / S_, tx / S_, Ozs]
    gen_sc = sp.zeros(dim, dim)
    for a in range(dim):
        for b in range(dim):
            gen_sc[a, b] = -I * ((E[a] + I * G[a]) * (1 if a == b else 0) + V[a, b]
                                 - sum(Om[k] * L[k][a, b] for k in range(3)))
    # eqn:master-ca as a matrix acting on c
    gen_m = sp.zeros(dim, dim)
    for a in range(dim):
        for b in range(dim):
            gen_m[a, b] = ((-I * E[a] + G[a] + I * ms[a] * Ozs) * (1 if a == b else 0)
                           - I * (V[a, b] + (ty * L[0][a, b] - tx * L[1][a, b]) / S_))
    ck.sym(f"eqn:master-ca (l={l}) = eqn:schrodinger-components with eqn:Omega, for any Vbar and any state",
           (gen_sc - gen_m).applyfunc(sp.expand), sp.zeros(dim))
    # term by term
    ck.sym(f"   (l={l}) the term -(Omega_z L_z)_ab of eqn:schrodinger-components gives +i m_a Omega_z c_a",
           -I * (-Ozs * L[2]), sp.diag(*[I * m * Ozs for m in ms]))
    ck.sym(f"   (l={l}) the term -(Omega_x L_x + Omega_y L_y)_ab gives -i (tau_y L_x - tau_x L_y)_ab/S",
           -I * (-(Om[0] * L[0] + Om[1] * L[1])), -I * (ty * L[0] - tx * L[1]) / S_)
    ck.true(f"   control (l={l}): -i m_a Omega_z, or -i (tau_x L_x + ...) variants, are rejected",
            (gen_sc - gen_m.subs(Ozs, -Ozs)).applyfunc(sp.expand) != sp.zeros(dim)
            and (gen_sc - gen_m.subs(tx, -tx)).applyfunc(sp.expand) != sp.zeros(dim)
            and (gen_sc - gen_m.subs(ty, -ty)).applyfunc(sp.expand) != sp.zeros(dim))
    # eqn:master-Sdot is the z component of eqn:torques; eqn:master-Mdot is eqn:dotM
    cr = sp.symbols(f"cr0:{dim}", real=True)
    ci = sp.symbols(f"ci0:{dim}", real=True)
    c = sp.Matrix([cr[k] + I * ci[k] for k in range(dim)])
    p = dict(E=E, G=G, V=sp.zeros(dim), Mc0=Mc0_, mu=mu_, S=S_, sb=sp.Symbol("s_b"), cb=sp.Symbol("c_b"), Ls=Ls_, gam=gam_)
    r = master(l, c, p)
    ck.sym(f"eqn:master-Sdot (l={l}): dS/dt = tau_z of eqn:torques = -(2 M_c0/mu) sum_a m_a Gamma_a |c_a|^2",
           sp.expand(r["Sdot"] - r["tau"][2]), 0)
    ck.true(f"   (l={l}) the energies E_a drop out of tau_z; tau and S_c are real",
            not (set(E) & sp.expand(r["tau"][2]).free_symbols)
            and all(sp.im(sp.expand(t)) == 0 for t in r["tau"] + r["Sc"]))

# eqn:master-cprime at the level of the generators (any state, any Vbar, any spectrum, symbolic beta(t)):
bq = sp.Symbol("beta", real=True)
dbq = sp.Symbol("betadot", real=True)
for l in (1, 2):
    dim = 2 * l + 1
    L = qm.L_matrices(l)
    E = list(sp.symbols(f"E0:{dim}", real=True))
    G = list(sp.symbols(f"Gamma0:{dim}", real=True))
    V = sp.Matrix(dim, dim, lambda i, j: sp.Symbol(f"V_{i}{j}"))
    H = sp.diag(*[E[a] + I * G[a] for a in range(dim)])
    lau = lambda A: fc.laurent(A, half_angles=[bq])
    d = qm.wigner_d(l, bq)
    dL, dTL, ddL = lau(d), lau(d.T), lau(d.diff(bq))

    def mul(*Ms):
        out = Ms[0]
        for A in Ms[1:]:
            out = (out * A).applyfunc(sp.expand)
        return out

    # eqn:master-ca as a generator (matrix acting on c), with tau_x, tau_y, Omega_z, betadot as free symbols
    gen_m = sp.zeros(dim, dim)
    for a in range(dim):
        for b in range(dim):
            gen_m[a, b] = ((-I * E[a] + G[a] + I * qm.ms(l)[a] * Ozs) * (1 if a == b else 0)
                           - I * (V[a, b] + (ty * L[0][a, b] - tx * L[1][a, b]) / S_))
    # c = d(beta(t)) c'  ==>  dc'/dt = [ d^T gen d - d^T d(d)/dbeta betadot ] c'
    gen_from_bh = mul(dTL, gen_m, dL) - mul(dTL, ddL) * dbq
    # eqn:master-cprime with eqn:Omega-x-prime, eqn:Omega-y-prime, eqn:Omega-z-prime
    Omp = [-(ty / S_) * sp.cos(bq) - Ozs * sp.sin(bq), tx / S_ + dbq, -(ty / S_) * sp.sin(bq) + Ozs * sp.cos(bq)]
    gen_p = -I * (mul(dTL, H, dL) + mul(dTL, V, dL) - lau(qm.L_dot(l, Omp)))
    ck.true(f"eqn:master-cprime (l={l}) with the printed Omega' is eqn:master-ca under c = d(beta(t)) c', "
            "for any state, spectrum and Vbar", all(sp.expand(e) == 0 for e in (gen_from_bh - gen_p)))

# eqn:master-Mdot is eqn:dotM, eqn:master-beta is eqn:obliquity-kinematics and eqn:master-varphi is
# eqn:azimuth-rate-explicit, printed identically (derived in check_backreaction.py / check_frame_kinematics.py);
# they are tested below as parts of the closed system.


# ===========================================================================
# B. the closed system on random states, exact arithmetic
# ===========================================================================
def exact_zero(e):
    """(is_zero, exact?) for a number built from rationals, i and square roots."""
    e = sp.expand(e)
    if e == 0:
        return True, True
    e2 = sp.simplify(sp.radsimp(e))
    if e2 == 0:
        return True, True
    return abs(sp.N(e, 60)) < sp.Float(10) ** -50, False


def random_point(l, rng):
    """Random exact state and parameters.  beta/4 has a rational tangent, so that sin and cos of beta and of
    beta/2 (needed by the Wigner matrix) are all rational."""
    dim = 2 * l + 1
    c = sp.Matrix([fc.rand_rational(rng) + I * fc.rand_rational(rng) for _ in range(dim)])
    t4 = sp.Rational(rng.randint(2, 28), 31)                           # tan(beta/4) < 1:  0.26 < beta < 2.94
    c2, s2 = (1 - t4 ** 2) / (1 + t4 ** 2), 2 * t4 / (1 + t4 ** 2)     # cos(beta/2), sin(beta/2)
    sb, cb = 2 * s2 * c2, c2 ** 2 - s2 ** 2
    eta = sp.Symbol("eta", real=True)
    d_sym = qm.wigner_d(l, 2 * eta)                                    # d(beta), beta = 2 eta
    num = {sp.cos(eta): c2, sp.sin(eta): s2}
    d = d_sym.subs(num)
    d_beta = (d_sym.diff(eta) / 2).subs(num)                           # d(d)/d(beta)
    p = dict(E=[fc.rand_rational(rng, -2, 2) for _ in range(dim)],
             G=[fc.rand_rational(rng, -1, 1) for _ in range(dim)],
             Mc0=fc.rand_rational(rng, sp.Rational(1, 5), 1), mu=fc.rand_rational(rng, sp.Rational(1, 10), 1),
             S=fc.rand_rational(rng, sp.Rational(1, 2), 3), Ls=fc.rand_rational(rng, sp.Rational(1, 2), 4),
             gam=fc.rand_rational(rng, sp.Rational(1, 20), 1), sb=sb, cb=cb)
    v0 = fc.rand_rational(rng, sp.Rational(1, 5), 2)                   # M_* mu <r^2>/(4 a^3 (1-e^2)^(3/2)) > 0
    p["V"] = v0 * fc.quad_matrix_sc(l, sb, cb)                         # eqn:Vbar-quad on the multiplet
    return c, p, d, d_beta


section("B. closed system at random exact points")
NPTS = {1: 3, 2: 2}
points = {}
for l in (1, 2):
    name = {1: "(2,1) triplet", 2: "(3,2) quintuplet"}[l]
    rng = random.Random(20261124 + l)
    points[l] = []
    agg = {}
    for ipt in range(NPTS[l]):
        c, p, d, d_beta = random_point(l, rng)
        points[l].append((c, p, d, d_beta))
        # sanity of the exact point: d is orthogonal and d(d)/dbeta = -i L_y d
        assert (d.T * d - sp.eye(2 * l + 1)).applyfunc(sp.expand) == sp.zeros(2 * l + 1)
        assert (d_beta + I * qm.L_matrices(l)[1] * d).applyfunc(sp.expand) == sp.zeros(2 * l + 1)
        res = closed_system_residuals(l, c, p, d, d_beta, norm=sp.expand)
        for key, vals in res.items():
            ok, exact = True, True
            for v in vals:
                z, ex_ = exact_zero(v)
                ok, exact = ok and z, exact and ex_
            a_ok, a_exact = agg.get(key, (True, True))
            agg[key] = (a_ok and ok, a_exact and exact)
    for key, (ok, exact) in agg.items():
        ck.true(f"{name}: {key} = 0", ok, kind="NUM ",
                note=f"{NPTS[l]} random states and parameter sets, "
                     + ("exact arithmetic, residual identically zero" if exact else "60 digits"))
    print("      beta at the random points:", ", ".join(f"{float(sp.atan2(pt[1]['sb'], pt[1]['cb'])):.3f}" for pt in points[l]))

# --- fully symbolic on the triplet --------------------------------------------------------------
section("B'. closed system, fully symbolic on the (2,1) triplet")
l, dim = 1, 3
cr = sp.symbols("cr0:3", real=True)
ci = sp.symbols("ci0:3", real=True)
c = sp.Matrix([cr[k] + I * ci[k] for k in range(dim)])
sbs, cbs = sp.symbols("s_beta c_beta", real=True)                      # sin(beta), cos(beta), s^2 + c^2 = 1
v0 = sp.Symbol("v_0", positive=True)
p = dict(E=list(sp.symbols("E0:3", real=True)), G=list(sp.symbols("Gamma0:3", real=True)),
         Mc0=Mc0_, mu=mu_, S=S_, Ls=Ls_, gam=gam_, sb=sbs, cb=cbs, V=v0 * fc.quad_matrix_sc(l, sbs, cbs))
res = closed_system_residuals(l, c, p, None, None, with_c=False)


def poly_zero(e):
    """Exact zero test: clear the denominators S, L_*, sin(beta), expand, and reduce with cos^2 = 1 - sin^2."""
    num = sp.expand(e * (S_ * Ls_ * sbs) ** 2)
    P = sp.Poly(num, cbs)
    red = sum(coef * (1 - sbs ** 2) ** (deg // 2) * cbs ** (deg % 2) for (deg,), coef in P.terms())
    return sp.expand(red) == 0


for key, vals in res.items():
    ck.true(f"(2,1) triplet, symbolic in the state, the spectrum, beta and all parameters: {key} = 0",
            all(poly_zero(v) for v in vals))

# ===========================================================================
# C. mutation tests: every printed sign is caught by (a)-(e)
# ===========================================================================
section("C. mutation tests")
MUTATIONS = [
    "master-ca: i m_a Omega_z", "master-ca: (tau_y L_x - tau_x L_y)/S", "master-ca: relative sign of tau_x L_y",
    "master-Mdot", "master-Sdot",
    "master-beta: tau_x/S", "master-beta: tau_*z/(L_* sin(beta))", "master-beta: gamma_dS S_cy",
    "master-varphi: S_cy tau_x", "master-varphi: gamma_dS L_* S sin(beta)", "master-varphi: tau_y",
    "master-varphi: S_cy^2 in the denominator", "master-varphi: prefactor J/S (inverted)",
    "tau: overall sign", "tau: i(E_a - E_b)", "tau_*: overall sign",
    "eqn:Omega: Omega_x = -tau_y/S", "eqn:Omega: Omega_y = tau_x/S",
    "Omega_z: cot(beta) tau_y/S", "Omega_z: tau_*y/(L_* sin(beta))", "Omega_z: gamma_dS (...)",
    "Omega_z: S_cz", "Omega_z: cot(beta) S_cx",
    "Omega'_x': Omega_z sin(beta)", "Omega'_y': betadot", "Omega'_z': (tau_y/S) sin(beta)",
]
TESTS = ("(a)", "(b) dJ", "(c)", "(d) d|L", "(d) dK", "(e)")
for l in (1, 2):
    c, p, d, d_beta = points[l][0]
    for mname in MUTATIONS:
        res = closed_system_residuals(l, c, p, d, d_beta, mut=(mname,), norm=sp.expand)
        caught = []
        for key, vals in res.items():
            if not key.startswith(TESTS):
                continue
            if any(abs(sp.N(v, 30)) > sp.Float(10) ** -12 for v in vals):
                caught.append(key.split()[0] + ("K" if "dK" in key else "L" if "d|L" in key else ""))
        ck.true(f"control (l={l}): mutated [{mname}] is caught by {', '.join(caught) if caught else 'NOTHING'}",
                bool(caught), kind="NUM ")


# ===========================================================================
# D. end-to-end: time integration vs a gauge-free external-frame formulation
# ===========================================================================
def toy_spectrum(l, M, S):
    """Toy spectrum with O(1) rates (the frame equivalence must hold for ANY spectrum):
    hyperfine-like splitting and widths that depend on the evolving M and S."""
    at = S / M ** 2
    E = [(0.3 + 0.9 * m * at) / M for m in qm.ms(l)]
    G = [(0.04 + 0.01 * (l - m)) * (m * at - 0.5) / M for m in qm.ms(l)]
    return E, G


TOY = dict(Mc0=0.3, mu=0.25, Ls=2.0, gam=0.03, v00=0.25)                # v0 = v00/M^2


T_END, NSAMP = 30.0, 121
_EXT_CACHE = {}


def _initial_data(l):
    import numpy as np
    dim = 2 * l + 1
    c0 = np.array([0.8, 0.3 + 0.2j, -0.1 + 0.25j, 0.15 - 0.1j, 0.05 + 0.1j][:dim], dtype=complex)
    c0 /= np.linalg.norm(c0)
    return c0, 1.0, 0.8, 0.9                                  # c(0), M(0), S(0), beta(0)


def master_run(l, mut=()):
    """(i) The master equations exactly as printed (function ``master``), lambdified and integrated."""
    import numpy as np
    from scipy.integrate import solve_ivp

    dim = 2 * l + 1
    cr = sp.symbols(f"cr0:{dim}", real=True)
    ci = sp.symbols(f"ci0:{dim}", real=True)
    Ms, Ss, bs = sp.symbols("M S beta", positive=True)
    csym = sp.Matrix([cr[k] + I * ci[k] for k in range(dim)])
    Es, Gs = toy_spectrum(l, Ms, Ss)
    ps = dict(E=Es, G=Gs, V=(TOY["v00"] / Ms ** 2) * fc.quad_matrix_sc(l, sp.sin(bs), sp.cos(bs)),
              Mc0=TOY["Mc0"], mu=TOY["mu"], S=Ss, sb=sp.sin(bs), cb=sp.cos(bs), Ls=TOY["Ls"], gam=TOY["gam"])
    r = master(l, csym, ps, mut)
    f_master = sp.lambdify([*cr, *ci, Ms, Ss, bs], [*r["cdot"], r["Mdot"], r["Sdot"], r["bdot"], r["phidot"]],
                           modules="numpy", cse=True)

    ncall = [0]

    def rhs(t, y):
        ncall[0] += 1
        if ncall[0] > 400000:                                 # a wrong system may become singular or stiff
            raise RuntimeError("too many steps")
        out = f_master(*y[:2 * dim + 3])
        cd = np.array(out[:dim], dtype=complex)
        return np.concatenate([cd.real, cd.imag, np.real(out[dim:])])

    def leaves_chart(t, y):                                   # stop if sin(beta) -> 0 (singular node-locked frame)
        return np.sin(y[2 * dim + 2]) - 1e-3
    leaves_chart.terminal = True

    c0, M0, S0, b0 = _initial_data(l)
    y0 = np.concatenate([c0.real, c0.imag, [M0, S0, b0, 0.0]])
    try:
        with np.errstate(all="ignore"):
            sol = solve_ivp(rhs, (0, T_END), y0, method="DOP853", rtol=1e-12, atol=1e-13,
                            t_eval=np.linspace(0, T_END, NSAMP), events=leaves_chart)
    except RuntimeError:
        return None
    if not sol.success or sol.y.shape[1] != NSAMP or not np.all(np.isfinite(sol.y)):
        return None                                           # e.g. a mutated system running into sin(beta) = 0
    y = sol.y
    return dict(c=(y[:dim] + 1j * y[dim:2 * dim]).T, M=y[2 * dim], S=y[2 * dim + 1], beta=y[2 * dim + 2], varphi=y[2 * dim + 3])


def external_run(l):
    """(ii) Gauge-free formulation in a fixed external frame, from first principles.

    State: the wavefunction psi on a FIXED basis (quantised along the external z axis), the vectors S and L_*,
    and M.  Equations: Schroedinger equation with H = R (H_BH + Vbar) R^dagger + gamma_dS L_*.L, where R is the
    rotation operator of the instantaneous BH-aligned triad built from (S, L_*); eqn:dotS; eqn:dotL; eqn:dotM.
    No angular velocity of any frame and no betadot enter.
    """
    if l in _EXT_CACHE:
        return _EXT_CACHE[l]
    import numpy as np
    from scipy.integrate import solve_ivp

    dim = 2 * l + 1
    ms = np.array(qm.ms(l), dtype=float)
    Lm = [np.array(A.evalf(17).tolist(), dtype=complex) for A in qm.L_matrices(l)]
    evals, W = np.linalg.eigh(Lm[1])                          # exp(-i theta L_y) = W exp(-i theta evals) W^dagger
    parts, ident = fc.quad_matrix_parts(l)
    qp = {k: np.array(sp.Matrix(v).evalf(17).tolist(), dtype=float) for k, v in parts.items()}
    qid = np.array(sp.Matrix(ident).tolist(), dtype=float)
    N0 = TOY["Mc0"] / TOY["mu"]

    def triad(Sv, Lv):
        zh = Sv / np.linalg.norm(Sv)                          # z = S_hat
        yv = np.cross(zh, Lv / np.linalg.norm(Lv))            # y = S_hat x L_hat_* / sin(beta)   (eqn:axes)
        sinb = np.linalg.norm(yv)
        yh = yv / sinb
        return np.column_stack([np.cross(yh, zh), yh, zh]), np.arctan2(sinb, zh @ Lv / np.linalg.norm(Lv))

    def rot_op(Qm):
        """exp(-i phi L_z) exp(-i theta L_y) exp(-i chi L_z) for Qm = Rz(phi) Ry(theta) Rz(chi)."""
        phi = np.arctan2(Qm[1, 2], Qm[0, 2])
        theta = np.arctan2(np.hypot(Qm[0, 2], Qm[1, 2]), Qm[2, 2])
        chi = np.arctan2(Qm[2, 1], -Qm[2, 0])
        dmat = (W * np.exp(-1j * theta * evals)) @ W.conj().T
        return (np.exp(-1j * ms * phi)[:, None] * dmat) * np.exp(-1j * ms * chi)[None, :]

    def cloud_spin_ext(psi):
        return N0 * np.array([np.real(psi.conj() @ Lk @ psi) for Lk in Lm])

    def rhs(t, y):
        psi = y[:dim] + 1j * y[dim:2 * dim]
        Sv, Lv, Mv = y[2 * dim:2 * dim + 3], y[2 * dim + 3:2 * dim + 6], y[2 * dim + 6]
        Qm, b = triad(Sv, Lv)
        U = rot_op(Qm)
        c = U.conj().T @ psi                                   # BH-frame amplitudes
        E, G = toy_spectrum(l, Mv, np.linalg.norm(Sv))
        HR, HI = np.diag(E).astype(complex), np.diag(G).astype(complex)
        sb, cb = np.sin(b), np.cos(b)
        V = (TOY["v00"] / Mv ** 2) * (qp["cc"] * cb ** 2 + qp["sc"] * sb * cb + qp["ss"] * sb ** 2 + qid)
        ev = lambda A: np.real(c.conj() @ A @ c)
        # torque on the BH = -(Lense-Thirring + horizon flux);  tidal torque = i<[Vbar, L]>     (BH axes)
        tau = np.array([-N0 * ev(1j * (HR @ Lk - Lk @ HR) + (HI @ Lk + Lk @ HI)) for Lk in Lm])
        taus = np.array([N0 * ev(1j * (V @ Lk - Lk @ V)) for Lk in Lm])
        Hext = U @ (HR + 1j * HI + V) @ U.conj().T + TOY["gam"] * sum(Lv[k] * Lm[k] for k in range(3))
        dpsi = -1j * Hext @ psi
        dS = Qm @ tau + TOY["gam"] * np.cross(Lv, Sv)                                # eqn:dotS
        dL = -Qm @ taus + TOY["gam"] * np.cross(Sv + cloud_spin_ext(psi), Lv)        # eqn:dotL
        dM = -2 * TOY["Mc0"] * float(np.sum(np.array(G) * np.abs(c) ** 2))           # eqn:dotM
        return np.concatenate([dpsi.real, dpsi.imag, dS, dL, [dM]])

    c0, M0, S0, b0 = _initial_data(l)
    a1, a2, a3 = 0.7, 1.1, -0.4                               # arbitrary orientation of the BH axes at t = 0
    Rz = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Ry = lambda a: np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Q0 = Rz(a1) @ Ry(a2) @ Rz(a3)
    Sv0 = S0 * Q0[:, 2]
    Lv0 = TOY["Ls"] * Q0 @ np.array([np.sin(b0), 0, np.cos(b0)])
    psi0 = rot_op(triad(Sv0, Lv0)[0]) @ c0
    y0 = np.concatenate([psi0.real, psi0.imag, Sv0, Lv0, [M0]])
    sol = solve_ivp(rhs, (0, T_END), y0, method="DOP853", rtol=1e-12, atol=1e-13, t_eval=np.linspace(0, T_END, NSAMP))
    assert sol.success
    out = dict(c=[], M=[], S=[], beta=[], az=[], J=[])
    for i in range(NSAMP):
        y = sol.y[:, i]
        psi = y[:dim] + 1j * y[dim:2 * dim]
        Sv, Lv = y[2 * dim:2 * dim + 3], y[2 * dim + 3:2 * dim + 6]
        Qm, b = triad(Sv, Lv)
        Jv = Sv + Lv + cloud_spin_ext(psi)
        if i == 0:
            Jh = Jv / np.linalg.norm(Jv)                       # constant direction of J
            e1 = np.cross(Jh, [0.3, -0.5, 0.8])
            e1 /= np.linalg.norm(e1)                           # fixed direction perpendicular to J
            e2 = np.cross(Jh, e1)
        out["c"].append(rot_op(Qm).conj().T @ psi)            # amplitudes on the instantaneous BH-aligned basis
        out["M"].append(y[2 * dim + 6])
        out["S"].append(np.linalg.norm(Sv))
        out["beta"].append(b)
        out["az"].append(np.arctan2(Sv @ e2, Sv @ e1))         # azimuth of S about J
        out["J"].append(Jv)
    out = {k: np.array(v) for k, v in out.items()}
    _EXT_CACHE[l] = out
    return out


def end_to_end(l, mut=()):
    """Maximal differences between the two integrations (and J conservation of the reference run)."""
    import numpy as np
    m, e = master_run(l, mut), external_run(l)
    if m is None:
        return None, None
    daz = (e["az"] - e["az"][0]) - m["varphi"]
    diffs = dict(c=np.max(np.abs(m["c"] - e["c"])), M=np.max(np.abs(m["M"] - e["M"])), S=np.max(np.abs(m["S"] - e["S"])),
                 beta=np.max(np.abs(m["beta"] - e["beta"])),
                 varphi=np.max(np.abs(np.angle(np.exp(1j * daz)))),          # compared modulo 2 pi
                 J=np.max(np.linalg.norm(e["J"] - e["J"][0], axis=1)) / np.linalg.norm(e["J"][0]))
    info = dict(beta_range=(float(m["beta"].min()), float(m["beta"].max())), phi_end=float(m["varphi"][-1]),
                M_end=float(m["M"][-1]), S_end=float(m["S"][-1]), pop_end=[float(v) for v in np.abs(m["c"][-1]) ** 2])
    return diffs, info


section("D. end-to-end integration vs gauge-free external-frame formulation")
TOL = 1e-8
for l in (1, 2):
    diffs, info = end_to_end(l)
    if diffs is None:
        ck.fail(f"master equations (l={l}) could not be integrated up to t = {T_END:g}")
        continue
    print(f"   l={l}: beta in [{info['beta_range'][0]:.3f}, {info['beta_range'][1]:.3f}], varphi(T) = {info['phi_end']:.3f}, "
          f"M(T) = {info['M_end']:.4f}, S(T) = {info['S_end']:.4f}, |c_a(T)|^2 = "
          + ", ".join(f"{v:.3f}" for v in info["pop_end"]))
    ck.true(f"external-frame reference run (l={l}): the vector J = S + S_c + L_* is constant", diffs["J"] < TOL,
            kind="NUM ", note=f"max |J(t) - J(0)|/J = {diffs['J']:.1e}")
    for key, lab in (("c", "amplitudes c_a(t) (moduli and phases, BH frame)"), ("M", "M(t)"), ("S", "S(t)"),
                     ("beta", "beta(t)"), ("varphi", "varphi(t) mod 2 pi (eqn:master-varphi vs azimuth of S about J)")):
        ck.true(f"master equations vs external-frame integration (l={l}), t in [0, 30]: {lab}", diffs[key] < TOL,
                kind="NUM ", note=f"max difference {diffs[key]:.1e}")
for mname in ("Omega_z: gamma_dS (...)", "Omega_z: tau_*y/(L_* sin(beta))", "Omega_z: cot(beta) tau_y/S",
              "master-ca: i m_a Omega_z", "master-beta: gamma_dS S_cy", "master-varphi: gamma_dS L_* S sin(beta)"):
    diffs, _ = end_to_end(1, mut=(mname,))
    if diffs is None:
        # no comparison is possible: not counted as a check (this mutation is caught by the controls of part C)
        print(f"   control (l=1) not applicable: with the sign of [{mname}] flipped the mutated system runs into "
              "sin(beta) = 0 before t = 30")
        continue
    worst = max(diffs[k] for k in ("c", "beta", "varphi"))
    ck.true(f"   control (l=1): with the sign of [{mname}] flipped the two integrations disagree", worst > 1e-4,
            kind="NUM ", note=f"max difference {worst:.1e}")

raise SystemExit(ck.summary())
