#!/usr/bin/env python3
"""Sec. 4.1 (sec:diagonalization) -- diagonalization of the tidal perturbation.

Everything is derived from the definitions of Sec. 2:

* the frames, eqn:axes, and the rotated states, eqn:rotated-nlm, with
  ``d^{(l)}(beta) = exp(-i beta L_y)`` and the Condon--Shortley matrices
  eqn:Lz-matrix-elements, eqn:Lxy-matrix-elements;
* the orbit-averaged tide ``Vbar = A - (C/T_tidal) L_{z'}^2``, eqn:Vbar-L*;
* the isolated-BH Hamiltonian, diagonal in ``|n l m>`` with entries
  ``E_{nlm} + i Gamma_{nlm}`` and ``E_{nlm} - E_{nl0} = m/T_lt`` (eqn:E_nlm,
  eqn:T_lt);
* the analytic widths eqn:Gamma_nlm where a statement is about them.

Verified here: eqn:hyperfine-primed, the degenerate-perturbation-theory
statements, eqn:unlocked-frequencies, eqn:unlocked-widths, the eight explicit
``Gamma'`` formulae of the (2,1) and (3,2) multiplets, the probability
interpretation of ``[d_{mm'}]^2``, the statement about which ``m'`` has the
largest width (with its exact domain of validity), and the footnote on
``beta = pi/2``.

Run:  python symbolic/check_unlocked_spectrum.py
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

ck = Checker("Sec. 4.1 -- diagonalization of the tidal perturbation (sec:diagonalization)")
c, s = sp.cos(beta), sp.sin(beta)
half = sp.Rational(1, 2)
LS = (1, 2, 3)                      # multiplets treated explicitly


def SYM(label, cond, note=""):
    return ck.true(label, cond, kind="SYM ", note=note)


def NUM(label, cond, note=""):
    return ck.true(label, cond, kind="NUM ", note=note)


# ==========================================================================
# A. Frames, rotated states and eqn:hyperfine-primed
# ==========================================================================
xh, yh, zh = sp.Matrix([1, 0, 0]), sp.Matrix([0, 1, 0]), sp.Matrix([0, 0, 1])
zp = s * xh + c * zh                # eqn:axes
xp = c * xh - s * zh
SYM("eqn:axes inverted: zhat = cos(beta) zhat' - sin(beta) xhat'  (vector form of eqn:hyperfine-primed)",
    is0(c * zp - s * xp - zh))
SYM("mutation test: zhat = cos(beta) zhat' + sin(beta) xhat' is rejected",
    not is0(c * zp + s * xp - zh))

for l in LS:
    Lx, Ly, Lz = qm.L_matrices(l)
    dl = uh.d(l)
    one = sp.eye(2 * l + 1)
    SYM(f"l={l}: Wigner's formula solves d'(beta) = -i L_y d, d(0) = 1, i.e. d = exp(-i beta L_y) (eqn:rotated-nlm)",
        is0(dl.diff(beta) + sp.I * Ly * dl) and dl.subs(beta, 0) == one)
    SYM(f"l={l}: |n l m'> = sum_m d_mm' |n l m> is the eigenstate of L.Lhat_* = L_z cos(beta) + L_x sin(beta) "
        f"with eigenvalue m' (fixes the sense of the rotation in eqn:axes)",
        is0((Lz * c + Lx * s) * dl - dl * Lz))
    SYM(f"l={l}: in the primed basis L_x', L_y', L_z' have the matrix elements "
        f"eqn:Lz-matrix-elements, eqn:Lxy-matrix-elements with m -> m'",
        is0(dl.T * (Lx * c - Lz * s) * dl - Lx) and is0(dl.T * Ly * dl - Ly)
        and is0(dl.T * (Lz * c + Lx * s) * dl - Lz))
    # eqn:hyperfine-primed:  L_z = L_z' cos(beta) - L_x' sin(beta)   (matrices in the primed basis)
    SYM(f"eqn:hyperfine-primed, l={l}: d^T L_z d = L_z' cos(beta) - L_x' sin(beta)",
        is0(dl.T * Lz * dl - (Lz * c - Lx * s)))
    if l == 1:
        SYM("mutation test: d^T L_z d = L_z' cos(beta) + L_x' sin(beta) is rejected",
            not is0(dl.T * Lz * dl - (Lz * c + Lx * s)))

# ==========================================================================
# B. The tide in the primed basis; degenerate perturbation theory
# ==========================================================================
Acal, Ccal, Ttid, Tlt, E0 = sp.symbols("A C T_tidal T_lt E_nl0", positive=True)
for l in LS:
    Lx, Ly, Lz = qm.L_matrices(l)
    dl = uh.d(l)
    one = sp.eye(2 * l + 1)
    Vbar = Acal * one - Ccal / Ttid * (Lz * c + Lx * s) ** 2          # eqn:Vbar-L* in the BH-frame basis
    Vp = dl.T * Vbar * dl
    SYM(f"l={l}: Vbar is diagonal in |n l m'> with eigenvalues A - C m'^2/T_tidal (degenerate in +-m')",
        is0(Vp - (Acal * one - Ccal / Ttid * Lz ** 2)))
    ok_block, ok_split = True, True
    Hlt_p = (Lz * c - Lx * s) / Tlt                                   # eqn:hyperfine-primed
    for mp in range(1, l + 1):
        i, j = uh.idx(l, mp), uh.idx(l, -mp)
        blockLx = sp.Matrix([[Lx[i, i], Lx[i, j]], [Lx[j, i], Lx[j, j]]])
        ok_block &= blockLx == sp.zeros(2, 2)
        blockH = sp.Matrix([[Hlt_p[i, i], Hlt_p[i, j]], [Hlt_p[j, i], Hlt_p[j, j]]])
        ok_split &= sp.simplify(blockH - sp.diag(mp * c / Tlt, -mp * c / Tlt)) == sp.zeros(2, 2)
        ok_split &= sp.simplify(blockH[0, 0] - blockH[1, 1] - 2 * mp * c / Tlt) == 0
    SYM(f"l={l}: L_x' vanishes identically on every degenerate subspace {{|m'>, |-m'>}}", ok_block)
    SYM(f"l={l}: H_lt restricted to {{|m'>, |-m'>}} is diagonal, with splitting 2 m' cos(beta)/T_lt", ok_split)

# ==========================================================================
# C. eqn:unlocked-frequencies and eqn:unlocked-widths
# ==========================================================================
nS, lS, mS = sp.symbols("n l m", positive=True)
al, at = sp.symbols("alpha atilde", positive=True)
Tlt_gen = nS ** 3 * lS * (lS + half) * (lS + 1) / (2 * at * al ** 6)       # eqn:T_lt, first line (M = 1)
ck.sym("eqn:E_nlm: E_nlm - E_nl0 = m/T_lt exactly, with T_lt of eqn:T_lt (general n, l, m)",
       uh.E_nlm(nS, lS, mS, al, at) - uh.E_nlm(nS, lS, 0, al, at), mS / Tlt_gen)

for l in LS:
    Lx, Ly, Lz = qm.L_matrices(l)
    dl, d2 = uh.d(l), uh.d2(l)
    one = sp.eye(2 * l + 1)
    G = uh.gamma_symbols(l)
    H = sp.diag(*[E0 + m / Tlt + sp.I * G[uh.idx(l, m)] for m in qm.ms(l)])   # isolated-BH Hamiltonian
    Vbar = Acal * one - Ccal / Ttid * (Lz * c + Lx * s) ** 2
    Hp = dl.T * (H + Vbar) * dl                                               # primed basis
    ok_re, ok_im, ok_mut = True, True, True
    for mp in qm.ms(l):
        j = uh.idx(l, mp)
        widths = sum(d2[uh.idx(l, m), j] * G[uh.idx(l, m)] for m in qm.ms(l))          # eqn:unlocked-widths
        paper = E0 + Acal - Ccal * mp ** 2 / Ttid + mp * c / Tlt + sp.I * widths       # eqn:unlocked-frequencies
        diff = Hp[j, j] - paper
        ok_re &= is0(sp.re(sp.expand(diff)))
        ok_im &= is0(sp.im(sp.expand(diff)))
        if mp != 0:
            ok_mut &= not is0(Hp[j, j] - (paper - 2 * mp * c / Tlt))
    SYM(f"eqn:unlocked-frequencies, l={l}: Re <n l m'|H + Vbar|n l m'> = E_nl0 + A - C m'^2/T_tidal + m' cos(beta)/T_lt "
        f"(all m')", ok_re)
    SYM(f"eqn:unlocked-widths, l={l}: Im <n l m'|H + Vbar|n l m'> = sum_m [d_mm']^2 Gamma_nlm (all m')", ok_im)
    if l == 1:
        SYM("mutation test: flipping the sign of m' cos(beta)/T_lt in eqn:unlocked-frequencies is rejected", ok_mut)

# ==========================================================================
# D. Explicit Gamma' of the (2,1) triplet and of the (3,2) quintuplet
# ==========================================================================
def primed_width(l, mp, G):
    d2 = uh.d2(l)
    return sum(d2[uh.idx(l, m), uh.idx(l, mp)] * G[uh.idx(l, m)] for m in qm.ms(l))


G1, G0, Gm1 = uh.gamma_symbols(1)
for sg in (+1, -1):
    # paper, first unnumbered equation below eqn:unlocked-widths
    paper = ((1 + sg * c) / 2) ** 2 * G1 + s ** 2 / 2 * G0 + ((1 - sg * c) / 2) ** 2 * Gm1
    SYM(f"Gamma'_(2 1 {sg:+d}) = ((1{'+' if sg > 0 else '-'}cos)/2)^2 G_211 + (sin^2/2) G_210 + "
        f"((1{'-' if sg > 0 else '+'}cos)/2)^2 G_21-1", is0(primed_width(1, sg, [G1, G0, Gm1]) - paper))
paper = c ** 2 * G0 + s ** 2 / 2 * (G1 + Gm1)
SYM("Gamma'_(2 1 0) = cos^2 G_210 + (sin^2/2)(G_211 + G_21-1)", is0(primed_width(1, 0, [G1, G0, Gm1]) - paper))

Q2, Q1, Q0, Qm1, Qm2 = Q = uh.gamma_symbols(2)
s2b = sp.sin(2 * beta)
for sg in (+1, -1):
    up, dn = (1 + sg * c) / 2, (1 - sg * c) / 2
    paper = (up ** 4 * Q2 + up ** 2 * s ** 2 * Q1 + sp.Rational(3, 8) * s ** 4 * Q0
             + dn ** 2 * s ** 2 * Qm1 + dn ** 4 * Qm2)
    SYM(f"Gamma'_(3 2 {2 * sg:+d}): all five coefficients", is0(primed_width(2, 2 * sg, Q) - paper))
    if sg > 0:
        mutant = paper + sp.Rational(3, 8) * s ** 4 * Q0          # 3/8 -> 3/4
        SYM("mutation test: coefficient 3/8 -> 3/4 of G_320 in Gamma'_(3 2 +2) is rejected",
            not is0(primed_width(2, 2, Q) - mutant))
    paper = (up ** 2 * s ** 2 * Q2 + up ** 2 * (2 * c - sg) ** 2 * Q1 + sp.Rational(3, 8) * s2b ** 2 * Q0
             + dn ** 2 * (2 * c + sg) ** 2 * Qm1 + dn ** 2 * s ** 2 * Qm2)
    SYM(f"Gamma'_(3 2 {sg:+d}): all five coefficients", is0(primed_width(2, sg, Q) - paper))
paper = (sp.Rational(3, 8) * s ** 4 * (Q2 + Qm2) + sp.Rational(3, 8) * s2b ** 2 * (Q1 + Qm1)
         + ((3 * c ** 2 - 1) / 2) ** 2 * Q0)
SYM("Gamma'_(3 2 0): all five coefficients", is0(primed_width(2, 0, Q) - paper))

# ==========================================================================
# E. [d_mm']^2 as a probability distribution over m
# ==========================================================================
for l in LS:
    d2 = uh.d2(l)
    okn, okm, okv, okr = True, True, True, True
    for mp in qm.ms(l):
        j = uh.idx(l, mp)
        col = [d2[uh.idx(l, m), j] for m in qm.ms(l)]
        mean = sum(m * w for m, w in zip(qm.ms(l), col))
        var = sum(m ** 2 * w for m, w in zip(qm.ms(l), col)) - mean ** 2
        okn &= is0(sum(col) - 1)
        okm &= is0(mean - mp * c)
        okv &= is0(var - s ** 2 * (l * (l + 1) - mp ** 2) / 2)
        okr &= all(sp.im(e) == 0 for e in uh.d(l)[:, j])
    SYM(f"l={l}: d is real, so [d_mm']^2 >= 0, and sum_m [d_mm']^2 = 1 (all m')", okn and okr)
    SYM(f"l={l}: mean  sum_m m [d_mm']^2 = <n l m'|L_z|n l m'> = m' cos(beta)", okm)
    SYM(f"l={l}: variance  sum_m m^2 [d_mm']^2 - (m' cos)^2 = sin^2(beta) [l(l+1) - m'^2]/2  (> 0 for 0 < beta < pi)", okv)

# ==========================================================================
# F. Which m' has the largest width?
#    Paper: "As Gamma_nlm increases with m, the largest width is generally
#    attained at m' = l for beta < pi/2 and at m' = -l for beta > pi/2".
# ==========================================================================
# F1. m' = l against m' = -l: true for ANY widths increasing in m.
for l in LS:
    d2 = uh.d2(l)
    ok = True
    for m in range(1, l + 1):
        lhs = d2[uh.idx(l, m), 0] - d2[uh.idx(l, -m), 0]
        # binomial weights: manifestly of the sign of (1 - t^{4m}), i.e. of cos(beta)
        rhs = sp.binomial(2 * l, l + m) * (t / (1 + t ** 2)) ** (2 * (l - m)) * (1 - t ** (4 * m)) / (1 + t ** 2) ** (2 * m)
        ok &= sp.simplify(rat(lhs) - rhs) == 0
        ok &= is0(d2[uh.idx(l, m), uh.idx(l, -l)] - d2[uh.idx(l, -m), 0])       # d^2_{m,-l} = d^2_{-m,l}
    ok &= is0(d2[uh.idx(l, 0), uh.idx(l, -l)] - d2[uh.idx(l, 0), 0])
    SYM(f"l={l}: Gamma'_l - Gamma'_-l = sum_(m>0) w_m (Gamma_m - Gamma_-m) with "
        f"w_m = C(2l,l+m) (sin/2)^(2(l-m)) [cos^(4m)(beta/2) - sin^(4m)(beta/2)] > 0 iff beta < pi/2: "
        f"m'=l beats m'=-l for any Gamma increasing in m", ok)

# F2. l = 1: exact criterion against the intermediate state m' = 0.
u, v = G1 - G0, G0 - Gm1                     # u, v > 0 for widths increasing in m
gp = {mp: primed_width(1, mp, [G1, G0, Gm1]) for mp in (1, 0, -1)}
SYM("l=1: Gamma'_1 - Gamma'_0 = cos(beta) u + (v-u)(3cos+1)(1-cos)/4, u = G_1-G_0, v = G_0-G_-1",
    is0(gp[1] - gp[0] - (c * u + (v - u) * (3 * c + 1) * (1 - c) / 4)))
SYM("l=1: Gamma'_-1 - Gamma'_0 = -cos(beta) u + (v-u)(1-3cos)(1+cos)/4  (mirror image)",
    is0(gp[-1] - gp[0] - (-c * u + (v - u) * (1 - 3 * c) * (1 + c) / 4)))
SYM("l=1: Gamma'_1 - Gamma'_-1 = cos(beta) (G_1 - G_-1)", is0(gp[1] - gp[-1] - c * (G1 - Gm1)))
# => for l = 1 the claim holds for all beta iff v >= u, i.e. iff G_0 >= (G_1 + G_-1)/2 ("concave" widths).
cx = {G1: 0, G0: -2, Gm1: -3}                # increasing in m, but convex (u = 2 > v = 1)
b85 = sp.rad(85)
vals = [sp.N(gp[mp].subs(cx).subs(beta, b85), 30) for mp in (1, 0, -1)]
SYM("monotonicity alone is NOT sufficient: for Gamma_(1,0,-1) = (0,-2,-3) (increasing in m) and beta = 85 deg "
    "the largest width is at m' = 0", vals[1] > vals[0] and vals[1] > vals[2],
    note=f"Gamma'_(1,0,-1) = ({float(vals[0]):.4f}, {float(vals[1]):.4f}, {float(vals[2]):.4f})")

# F3. (2,1) with the analytic widths eqn:Gamma_nlm: the claim is a theorem.
sig = sp.sqrt(1 - at ** 2)
Gd = {m: uh.Gamma_nlm(2, 1, m, al, at) for m in (1, 0, -1)}                    # E ~ mu
r1 = ck.sym("eqn:Gamma_nlm (E=mu): G_211 + G_21-1 - 2 G_210 = -alpha^10 atilde^2 (1+sqrt(1-atilde^2))/4 < 0 (M=1)",
            Gd[1] + Gd[-1] - 2 * Gd[0], -al ** 10 * at ** 2 * (1 + sig) / 4)
Ef = {m: uh.E_nlm(2, 1, m, al, at) for m in (1, 0, -1)}
Gf = {m: uh.Gamma_nlm(2, 1, m, al, at, E=Ef[m]) for m in (1, 0, -1)}           # E = E_nlm of eqn:E_nlm
wp = uh.Omega_plus(at) - 1 / uh.T_lt(2, 1, al, at)
r2 = ck.sym("eqn:Gamma_nlm (E=E_nlm): G_211 + G_21-1 - 2 G_210 = -alpha^9 r_+^3 E_210 (Omega_+ - 1/T_lt)^2 < 0",
            Gf[1] + Gf[-1] - 2 * Gf[0], -al ** 9 * uh.r_plus(at) ** 3 * Ef[0] * wp ** 2,
            ranges={al: (0.02, 0.5), at: (0.05, 0.95)})
y1, y0 = uh.Omega_plus(at) - al, -al
r3 = ck.sym("eqn:Gamma_nlm (E=mu): G_211 - G_210 = (alpha^9 r_+ Omega_+/24)[1-atilde^2 + 4 r_+^2 (y_1^2+y_1 y_0+y_0^2)] > 0, "
            "y_m = m Omega_+ - mu",
            Gd[1] - Gd[0],
            al ** 9 * uh.r_plus(at) * uh.Omega_plus(at) / 24
            * (1 - at ** 2 + 4 * uh.r_plus(at) ** 2 * (y1 ** 2 + y1 * y0 + y0 ** 2)))
crit = is0(gp[1] - gp[0] - (c * u + (v - u) * (3 * c + 1) * (1 - c) / 4)) and is0(gp[1] - gp[-1] - c * (u + v))
SYM("(2,1), eqn:Gamma_nlm: u > 0 and v - u > 0 for all alpha > 0, 0 < atilde < 1  =>  the largest width is at "
    "m' = +1 for every beta < pi/2 and at m' = -1 for every beta > pi/2 (no exception)", r1 and r2 and r3 and crit,
    note="follows from the l=1 criterion and the three identities above")

# numerical confirmation on a grid, both versions of E in eqn:Gamma_nlm
def detweiler_grid(n, l, alphas, spins, full_E):
    ms = qm.ms(l)
    f = sp.lambdify((al, at), [uh.Gamma_nlm(n, l, m, al, at, E=(uh.E_nlm(n, l, m, al, at) if full_E else None))
                               for m in ms], "numpy")
    A, B = np.meshgrid(alphas, spins, indexing="ij")
    return np.array(f(A, B), dtype=float)                 # (m, na, ns)


betas = np.linspace(1e-4, np.pi / 2 - 1e-4, 181)
W1 = np.array([np.array(sp.lambdify(beta, uh.d2(1), "numpy")(b), dtype=float) for b in betas])   # (nb, m, m')
W2 = np.array([np.array(sp.lambdify(beta, uh.d2(2), "numpy")(b), dtype=float) for b in betas])
alphas1, spins = np.linspace(0.005, 0.495, 60), np.linspace(0.002, 0.998, 120)
nbad = 0
for full_E in (False, True):
    Gg = detweiler_grid(2, 1, alphas1, spins, full_E)
    Gp = np.einsum("bmp,mas->bpas", W1, Gg)
    nbad += int(np.count_nonzero(np.argmax(Gp, axis=1) != 0))
NUM("(2,1) grid scan (60 alpha x 120 atilde x 181 beta < pi/2, E=mu and E=E_nlm): m'=+1 always has the largest "
    "Gamma'", nbad == 0, note=f"{nbad} exceptions")

# F4. (3,2) with eqn:Gamma_nlm: true near/below the threshold, but NOT everywhere.
alphas2 = np.linspace(0.004, 0.996, 125)
Gg = detweiler_grid(3, 2, alphas2, spins, False)
Gp = np.einsum("bmp,mas->bpas", W2, Gg)
bad = np.argmax(Gp, axis=1) != 0                           # (nb, na, ns)
A2, S2 = np.meshgrid(alphas2, spins, indexing="ij")
below_thr = S2 <= 2 * A2 / (1 + A2 ** 2)                   # at or below the |322> threshold, eqn:threshold
slow = S2 <= math.sqrt(2) / 3
NUM("(3,2) grid scan, BH at or below the |322> threshold (atilde <= 2 alpha/(1+alpha^2)): m'=+2 always has the "
    "largest Gamma' for beta < pi/2", not bad[:, below_thr].any())
NUM("(3,2) grid scan, any alpha, atilde <= sqrt(2)/3: m'=+2 always has the largest Gamma' for beta < pi/2",
    not bad[:, slow].any())

# the exception: far above threshold (growth phase) at small alpha
ex = dict(al=sp.Rational(1, 100), at=sp.Rational(9, 10), be=sp.rad(70))
Gex = [sp.N(uh.Gamma_nlm(3, 2, m, ex["al"], ex["at"]), 40) for m in qm.ms(2)]
gpex = [sp.N(primed_width(2, mp, Gex).subs(beta, ex["be"]), 40) for mp in qm.ms(2)]
NUM("exception to 'generally' for (3,2): at alpha = 0.01, atilde = 0.9, beta = 70 deg the largest width is "
    "Gamma'_(32,+1), not Gamma'_(32,+2)", gpex[1] > gpex[0] > 0 and gpex[1] == max(gpex),
    note=f"Gamma'_(+1)/Gamma'_(+2) = {float(gpex[1] / gpex[0]):.4f}")

# analytic form of the exception region for alpha -> 0 (mu << Omega_+): the widths become odd in m
R = sp.Symbol("R", positive=True)
odd = {Q2: R * Q1, Q0: 0, Qm1: -Q1, Qm2: -R * Q1}
diff21 = (primed_width(2, 2, Q) - primed_width(2, 1, Q)).subs(odd)
SYM("(3,2), odd widths (G_0 = 0, G_-m = -G_m, R = G_322/G_321): "
    "Gamma'_2 - Gamma'_1 = G_321 cos(beta) [R (3cos^2-1)/2 + 2 - 3cos^2]",
    is0(diff21 - Q1 * c * (R * (3 * c ** 2 - 1) / 2 + 2 - 3 * c ** 2)))
Rdet = sp.limit(uh.Gamma_nlm(3, 2, 2, al, at) / uh.Gamma_nlm(3, 2, 1, al, at), al, 0)
ck.sym("(3,2), eqn:Gamma_nlm, alpha -> 0: G_322/G_321 -> R(atilde) = 8(1+3 atilde^2)/(4-3 atilde^2)",
       Rdet, 8 * (1 + 3 * at ** 2) / (4 - 3 * at ** 2))
Rf = 8 * (1 + 3 * at ** 2) / (4 - 3 * at ** 2)
SYM("(3,2), alpha -> 0: Gamma'_(32,1) > Gamma'_(32,2) iff cos^2(beta) < (R-4)/(3(R-2)), which requires R > 4, "
    "i.e. atilde > sqrt(2)/3 = 0.471",
    sp.simplify(Rf.subs(at, sp.sqrt(2) / 3) - 4) == 0
    and sp.simplify(sp.diff(Rf, at) - 240 * at / (4 - 3 * at ** 2) ** 2) == 0          # R increases with the spin
    and sp.simplify(sp.solve(sp.Eq(R * (3 * c ** 2 - 1) / 2 + 2 - 3 * c ** 2, 0), c ** 2)[0] - (R - 4) / (3 * (R - 2))) == 0)


def any_exception(alpha, spin):
    G = np.array([uh.gamma_num(3, 2, m, alpha, spin) for m in qm.ms(2)])
    return bool((np.argmax(np.einsum("bmp,m->bp", W2f, G), axis=1) != 0).any())


betas_f = np.linspace(1e-5, np.pi / 2 - 1e-5, 2001)
W2f = np.array([np.array(sp.lambdify(beta, uh.d2(2), "numpy")(b), dtype=float) for b in betas_f])
lo, hi = 0.05, 0.10                                         # bisection on alpha at atilde -> 1
for _ in range(40):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if any_exception(mid, 1 - 1e-12) else (lo, mid)
alpha_max = lo
lo, hi = 1e-6, 1 - 1e-12                                    # smallest exceptional spin at alpha = 1e-6
for _ in range(50):
    mid = 0.5 * (lo + hi)
    lo, hi = (lo, mid) if any_exception(1e-6, mid) else (mid, hi)
NUM("(3,2) exception region (eqn:Gamma_nlm, E=mu): alpha < 0.0756 and atilde > atilde_min(alpha), with "
    "atilde_min(0) = sqrt(2)/3 rising to 1 at alpha = 0.0756; there m'=+1 wins in a window of beta below pi/2",
    abs(alpha_max - 0.0756) < 2e-4 and abs(hi - math.sqrt(2) / 3) < 1e-3,
    note=f"alpha_max = {alpha_max:.5f}, atilde_min(1e-6) = {hi:.5f}")

# ==========================================================================
# G. Footnote: the sliver around beta = pi/2
# ==========================================================================
for l in (1, 2):
    Lx, Ly, Lz = qm.L_matrices(l)
    dl = uh.d(l).subs(beta, sp.pi / 2)
    G = uh.gamma_symbols(l)
    one = sp.eye(2 * l + 1)
    H = sp.diag(*[E0 + m / Tlt + sp.I * G[uh.idx(l, m)] for m in qm.ms(l)])
    Hp = (dl.T * (H + Acal * one - Ccal / Ttid * Lx ** 2) * dl).applyfunc(sp.simplify)   # L.Lhat_* = L_x at pi/2
    flip = sp.Matrix(2 * l + 1, 2 * l + 1, lambda i, j: 1 if i + j == 2 * l else 0)      # |m'> <-> |-m'>
    SYM(f"footnote, l={l}: at beta = pi/2 the primed Hamiltonian is invariant under m' <-> -m' "
        f"(first-order splitting 2 m' cos(beta)/T_lt = 0), so its eigenstates are the combinations |m'> +- |-m'>",
        (flip * Hp * flip - Hp).applyfunc(sp.simplify) == sp.zeros(2 * l + 1, 2 * l + 1))
    if l == 1:
        vec = sp.Matrix([1, 0, -1]) / sp.sqrt(2)                     # (|1'> - |-1'>)/sqrt2
        lam = E0 + Acal - Ccal / Ttid + sp.I * G[1]
        bh = (dl * vec).applyfunc(sp.simplify)                       # the same state in the BH-aligned basis
        SYM("footnote, l=1: (|1'> - |-1'>)/sqrt2 is an exact eigenstate at beta = pi/2, with eigenvalue "
            "E_nl0 + A - C/T_tidal + i Gamma_210 (it is the BH-aligned |n 1 0>, up to a sign)",
            (Hp * vec - lam * vec).applyfunc(sp.simplify) == sp.zeros(3, 1)
            and bh[0] == 0 and bh[2] == 0 and bh[1] ** 2 == 1)

# second-order hyperfine coupling of the doublet m' = +-1 (no dissipation), exact 3x3 problem at beta = pi/2
Lx, Ly, Lz = qm.L_matrices(1)
eps = sp.Symbol("epsilon", positive=True)                  # epsilon = T_tidal/T_lt << 1 in the unlocked regime
Hc = (-Ccal * Lz ** 2 - eps * Lx)                          # T_tidal (H_lt + Vbar - A) at beta = pi/2
eigs = list(Hc.eigenvals().keys())
near = [e for e in eigs if sp.limit(e, eps, 0) == -Ccal]
split = sp.series(sp.simplify(near[0] - near[1]), eps, 0, 4).removeO()
SYM("footnote, l=1: at beta = pi/2 the doublet m' = +-1 is split at second order in the hyperfine interaction, "
    "by T_tidal/(C T_lt^2) (1 + O(T_tidal^2/T_lt^2))",
    len(near) == 2 and sp.simplify(sp.Abs(split) - eps ** 2 / Ccal) == 0)
dlb = uh.d(1)
offdiag = (dlb.T * sp.diag(G1, G0, Gm1) * dlb)[uh.idx(1, 1), uh.idx(1, -1)]
SYM("footnote, l=1: dissipative coupling of the doublet, (d^T Gamma d)_(1',-1') = (sin^2(beta)/4)(G_211 + G_21-1 - 2 G_210)",
    is0(offdiag - s ** 2 / 4 * (G1 + Gm1 - 2 * G0)))
# size of the sliver for |211> on its threshold (eqn:threshold, eqn:T_lt): where 2|cos beta|/T_lt drops below the couplings
ath, sth = uh.threshold(1, al), uh.threshold_sigma(1, al)
SYM("eqn:threshold, m=1: sqrt(1 - atilde^2) = (1-4 alpha^2)/(1+4 alpha^2) for alpha < 1/2",
    sp.simplify(sth ** 2 - (1 - ath ** 2)) == 0)
Gth = {m: uh.Gamma_nlm(2, 1, m, al, ath, sigma=sth) for m in (1, 0, -1)}
sec = Gth[1] + Gth[-1] - 2 * Gth[0]
ck.sym("footnote, |211> on threshold: dissipative half-width of the sliver, |cos(beta)| ~ (T_lt/8)|G_211+G_21-1-2G_210| "
       "= 3 alpha^5/(1+4 alpha^2)^2  (hyperfine half-width: T_tidal/(2 C T_lt)); both << 1: a narrow band indeed",
       sp.simplify(-uh.T_lt(2, 1, al, ath) * sec / 8), 3 * al ** 5 / (1 + 4 * al ** 2) ** 2)

# ==========================================================================
# G2. The +-m' splitting with the frame term of eqn:master-cprime
# ==========================================================================
# eqn:master-cprime evolves the orbit-frame amplitudes with H' + Vbar' - Omega'.L, where Omega' is the angular
# velocity of the orbit frame (x', y', z' = L_hat_*) relative to the frame in which the BH-frame equations are
# written (which itself precesses at gamma_dS L_* with respect to fixed axes, Sec. 2.4).  Sec. 4.1 diagonalises
# H' + Vbar' only.  Restricted to {|m'>, |-m'>} the frame term adds -m' Omega'_z' to the diagonal:
Wx, Wy, Wz = sp.symbols("Omega_x' Omega_y' Omega_z'", real=True)
ok_frame = True
for l in (1, 2):
    Lx, Ly, Lz = qm.L_matrices(l)
    Hf = (Lz * c - Lx * s) / Tlt - (Wx * Lx + Wy * Ly + Wz * Lz)           # eqn:hyperfine-primed - Omega'.L (primed basis)
    for mp in range(1, l + 1):
        i, j = uh.idx(l, mp), uh.idx(l, -mp)
        blk = sp.Matrix([[Hf[i, i], Hf[i, j]], [Hf[j, i], Hf[j, j]]])
        ok_frame &= sp.simplify(blk - sp.diag(mp * (c / Tlt - Wz), -mp * (c / Tlt - Wz))) == sp.zeros(2, 2)
SYM("l=1,2: with the frame term -Omega'.L of eqn:master-cprime, H' restricted to {|m'>, |-m'>} is still diagonal, "
    "with splitting 2 m' [cos(beta)/T_lt - Omega'_z']", ok_frame)
# rigid precession of the unlocked state: every vector turns about J_hat at the rate of eqn:dotvarphi-unlocked, so the
# node-locked orbit frame rotates at phidot J_hat (fixed axes), i.e. at phidot J_hat - gamma_dS L_* relative to the
# frame of eqn:master-cprime.  s = signed cloud spin along L_hat_*, Lam = L_* + s, J_hat.L_hat_* = (Lam + S cos b)/J.
Sb, Ls_, sc_, gd = sp.symbols("S L_star s gamma_dS", real=True)
Lam = Ls_ + sc_
Jm = sp.sqrt(Sb**2 + Lam**2 + 2 * Sb * Lam * c)
phidot = Jm / Lam * (gd * Ls_ + sc_ / (Sb * Tlt))                          # eqn:dotvarphi-unlocked
Wz_rigid = phidot * (Lam + Sb * c) / Jm - gd * Ls_
split = 2 * (c / Tlt - Wz_rigid)                                           # per unit m'
SYM("rigid precession: 2 [cos(beta)/T_lt - Omega'_z'] = (2/(T_lt Lam)) [L_* (1 - gamma_dS S T_lt) cos(beta) - Lam s/S], "
    "Lam = L_* + s: the splitting vanishes at cos(beta) = (s/S)(1 + s/L_*)/(1 - gamma_dS S T_lt), not at beta = pi/2",
    is0(sp.together(split - 2 / (Tlt * Lam) * (Ls_ * (1 - gd * Sb * Tlt) * c - Lam * sc_ / Sb))))
cos_star = lambda S_, L_, s_, g_: (s_ / S_) * (1 + s_ / L_) / (1 - g_)
# the unlocked runs of Table 1: alpha_0 = 0.08, q = 0.0017, a = 460 M_0 (as printed), |21m'_0> with m'_0 = sgn(cos beta_0), BH on
# the threshold, Leaver spectrum (gravatom.leaver.LeaverTable); geodetic rate of eqn:geodetic
from gravatom import timescales as ts_
from gravatom.leaver import LeaverTable
tab = LeaverTable.load()
a5, q5, aorb = 0.08, 0.0017, 460.0
S5 = tab.threshold(2, 1, 1, a5)
gST = float(ts_.gamma_dS(q5, aorb)) * S5 / tab.dE(2, 1, 1, 0, a5, S5)
runs5 = {"alignment": (0.0128, 0.75), "exhaustion": (0.0018, -0.9), "flip #1": (0.01, -0.9), "flip #2": (0.006, -0.6)}
cst = {}
for nm, (X5, cb5) in runs5.items():
    s5 = (1 if cb5 >= 0 else -1) * X5 / a5
    cst[nm] = cos_star(S5, float(ts_.L_star(q5, aorb, 1 + X5)), s5, gST)
inrange = [nm for nm, v in cst.items() if abs(v) <= 1]
NUM("unlocked runs of Table 1 (alpha_0 = 0.08, q = 0.0017, a = 460 M_0, Leaver): gamma_dS S T_lt = 0.91, and at "
    "t = 0 the +-1' degeneracy lies inside [-1, 1] only for the exhaustion run (cos beta_0 = -0.9 -> cos beta_f ~ -0.28)",
    abs(gST - 0.914) < 0.005 and inrange == ["exhaustion"] and -0.9 < cst["exhaustion"] < -0.28,
    note=f"gamma_dS S T_lt = {gST:.4f} (0.9158 with the unrounded orbit of the runs, q = 0.001735, a = 459.66 M_0); "
         "cos(beta) of the degeneracy: " + ", ".join(f"{k} {v:+.2f}" for k, v in cst.items()))
ck.note("Sec. 4.1 and its footnote: the splitting 2 m' cos(beta)/T_lt of |n l, +-m'> \"vanishes for "
        "cos(beta) = 0\"",
        "the diagonalisation omits the frame term -Omega'.L of eqn:master-cprime; with it (rigid precession, verified "
        "above) the splitting is (2 m'/(T_lt (L_* + s))) [L_* (1 - gamma_dS S T_lt) cos(beta) - (L_* + s) s/S] and "
        "vanishes at cos(beta) = (s/S)(1 + s/L_*)/(1 - gamma_dS S T_lt) (= (S_c/S)(1 + S_c/L_*) for m' > 0 without "
        f"geodetic precession).  For the unlocked runs of Table 1 gamma_dS S T_lt = {gST:.2f}, which enhances the shift "
        f"{1 / (1 - gST):.0f}-fold: the degeneracy sits at cos(beta) = {cst['exhaustion']:.2f} for the exhaustion run "
        "(inside the range it explores) and outside [-1, 1] for the other three")

# ==========================================================================
# H. "the cloud can still decay even if the BH spin satisfies the superradiant condition"
# ==========================================================================
on_thr = primed_width(1, 1, [0, G0, Gm1])                  # Gamma_211 = 0
SYM("|211> threshold (Gamma_211 = 0): Gamma'_(21,+1) = (sin^2/2) G_210 + ((1-cos)/2)^2 G_21-1 < 0 for beta != 0",
    is0(on_thr - (s ** 2 / 2 * G0 + ((1 - c) / 2) ** 2 * Gm1)))
a0, b0 = 0.1, math.radians(60)
f = lambda x: sum(w * uh.gamma_num(2, 1, m, a0, x) for w, m in zip(uh.d2_num(1, 1, b0), (1, 0, -1)))
thr0 = float(uh.threshold(1, a0))
lo, hi = thr0, 0.999999
for _ in range(80):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
NUM("example alpha = 0.1, beta = 60 deg (eqn:Gamma_nlm): Gamma'_(21,+1) < 0 for every spin between the |211> "
    "threshold and the effective threshold mbar Omega_+ = mu, which lies well above it",
    f(thr0) < 0 and f(1.5 * thr0) < 0 and f(0.5 * (thr0 + lo)) < 0 and lo > 1.5 * thr0 and f(0.999999) > 0,
    note=f"|211> threshold atilde = {thr0:.4f}; Gamma'_(21,+1) changes sign at atilde = {lo:.4f}")

raise SystemExit(ck.summary())
