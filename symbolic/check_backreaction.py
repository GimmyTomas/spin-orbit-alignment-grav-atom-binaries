#!/usr/bin/env python3
"""Secs. 2.5-2.6 (sec:BHback, sec:integrals) -- backreaction on the BH and on the orbit; conserved quantities.

Derived from the (non-Hermitian) Schroedinger equation with explicit matrices
on the l = 1 and l = 2 multiplets and arbitrary states:

* eqn:dotMc, eqn:dotM;
* eqn:cloud-spin-fluxes: d<psi|L_ff|psi>/dt in the freely falling frame,
  expressed on the BH axes (explicit Euler rotation operators), and the
  identification of its three terms (Lense-Thirring precession about S, horizon
  flux, tidal torque = -<r x grad Vbar>);
* eqn:torques (component form, overall sign, sign of the i(E_a - E_b) term) and
  eqn:tidal-torques;
* the geodetic terms of eqn:dotS, eqn:dotSc, eqn:dotL from
  H_dS = gamma_dS L_*.(S + S_c) (operator commutators and Lie-Poisson brackets),
  conservation of J = S + S_c + L_*, and d|S|/dt = tau_z;
* Sec. 2.6: tau_*.L_hat_* = 0 from the axisymmetry of eqn:Vbar-quad, eqn:Lcons,
  eqn:Scons, eqn:dotalpha-reduced, constancy of q, and the statement that the
  momentum conjugate to the mean anomaly is L_*/sqrt(1-e^2).

Run:  python symbolic/check_backreaction.py
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import mpmath as mp
import sympy as sp

from checklib import qm
from checklib.verify import Checker
import frames_common as fc

I = sp.I
_T0 = time.time()


def section(title):
    print(f"\n-- {title} " + "-" * max(3, 74 - len(title)) + f" [t = {time.time() - _T0:.1f} s]")


def zero(M):
    """Exact zero test for (matrices of) polynomials in real symbols."""
    if isinstance(M, sp.MatrixBase):
        return all(sp.expand(e) == 0 for e in M)
    return sp.expand(M) == 0


def mul(*Ms):
    out = Ms[0]
    for M in Ms[1:]:
        out = (out * M).applyfunc(sp.expand)
    return out


ck = Checker("Secs. 2.5-2.6 -- backreaction and conserved quantities (eqn:dotMc ... eqn:Scons)")

Mc0, mu = sp.symbols("M_c0 mu", positive=True)
Ox, Oy, Oz = sp.symbols("Omega_x Omega_y Omega_z", real=True)
Omega = sp.Matrix([Ox, Oy, Oz])
beta = sp.Symbol("beta", real=True)
X, Y, Z = fc.XYZ


def state(l):
    """Arbitrary state: column of c_a = cr_a + i ci_a."""
    dim = 2 * l + 1
    cr = sp.symbols(f"cr0:{dim}", real=True)
    ci = sp.symbols(f"ci0:{dim}", real=True)
    return sp.Matrix([cr[k] + I * ci[k] for k in range(dim)])


def spectrum(l):
    dim = 2 * l + 1
    return list(sp.symbols(f"E0:{dim}", real=True)), list(sp.symbols(f"Gamma0:{dim}", real=True))


def generic_hermitian(l, name="v"):
    dim = 2 * l + 1
    V = sp.zeros(dim, dim)
    for i in range(dim):
        V[i, i] = sp.Symbol(f"{name}{i}{i}", real=True)
        for j in range(i + 1, dim):
            re, im = sp.symbols(f"{name}r{i}{j} {name}i{i}{j}", real=True)
            V[i, j] = re + I * im
            V[j, i] = re - I * im
    return V


def ev(c, A):
    """<c|A|c>, expanded."""
    return sp.expand(fc.expval(c, A))


# ===========================================================================
# A. eqn:dotMc, eqn:dotM
# ===========================================================================
section("A. eqn:dotMc, eqn:dotM")
for l in (1, 2):
    dim = 2 * l + 1
    c = state(l)
    E, G = spectrum(l)
    H = sp.diag(*[E[k] + I * G[k] for k in range(dim)])
    V = generic_hermitian(l)
    # eqn:schrodinger-components (checked in check_noninertial_schrodinger.py), fictitious term included
    cdot = -I * (H + V - qm.L_dot(l, Omega)) * c
    # eqn:cloud-observables: M_c = M_c0 sum_a |c_a|^2
    Mc_dot = sp.expand(Mc0 * ((fc.dagger(cdot) * c)[0, 0] + (fc.dagger(c) * cdot)[0, 0]))
    # eqn:dotMc:  dM_c/dt = 2 M_c0 <c|Im H|c> = 2 M_c0 sum_a Gamma_a |c_a|^2
    paper = 2 * Mc0 * sum(G[k] * c[k] * sp.conjugate(c[k]) for k in range(dim))
    ck.true(f"eqn:dotMc (l={l}): dM_c/dt = 2 M_c0 sum_a Gamma_a |c_a|^2 for any Hermitian Vbar and any Omega",
            zero(Mc_dot - paper))
    ck.true(f"eqn:dotMc (l={l}): ... = 2 M_c0 <c|Im H|c>", zero(Mc_dot - 2 * Mc0 * ev(c, sp.diag(*G))))
    # eqn:dotM: conservation of M + M_c  ==>  dM/dt = -2 M_c0 sum_a Gamma_a |c_a|^2
    M_dot_paper = -2 * Mc0 * sum(G[k] * c[k] * sp.conjugate(c[k]) for k in range(dim))
    ck.true(f"eqn:dotM (l={l}): dM/dt = -dM_c/dt, i.e. d(M + M_c)/dt = 0", zero(M_dot_paper + Mc_dot))

# ===========================================================================
# B. eqn:cloud-spin-fluxes
# ===========================================================================
section("B. eqn:cloud-spin-fluxes")
ph, th, ch = sp.symbols("phi theta chi", real=True)
EUL = dict(half_angles=[th], angles=[ph, ch])
Q = fc.euler_Q(ph, th, ch)                 # BH axes (columns) in the freely falling frame
QL = fc.laurent(Q, **EUL)


def fluxes_paper(l, E, G, V):
    """eqn:cloud-spin-fluxes, operators whose expectation value <c|.|c> gives (mu/M_c0) dS_c/dt|_ff:
    [ i [Re H, L]  (Lense-Thirring),  {Im H, L}  (horizon flux),  i [Vbar, L]  (tidal) ]."""
    L = qm.L_matrices(l)
    HR, HI = sp.diag(*E), sp.diag(*G)
    return ([I * fc.comm(HR, L[k]) for k in range(3)],
            [fc.acomm(HI, L[k]) for k in range(3)],
            [I * fc.comm(V, L[k]) for k in range(3)])


for l in (1, 2):
    dim = 2 * l + 1
    L = qm.L_matrices(l)
    E, G = spectrum(l)
    H = sp.diag(*[E[k] + I * G[k] for k in range(dim)])
    V = generic_hermitian(l)
    Gm, Gd = H + V, fc.dagger(H) + V       # generator H + Vbar and its adjoint (Vbar Hermitian)
    U = fc.U_euler(l, ph, th, ch)          # R: |psi> = R|c>
    UL, UdL = fc.laurent(U, **EUL), fc.laurent(fc.dagger(U), **EUL)
    # the angular momentum is a vector operator:  R^dagger L_ff,j R = sum_k Q_jk L_k
    W = [mul(UdL, L[j], UL) for j in range(3)]
    ck.true(f"vector operator (l={l}): R^dagger L_ff,j R = sum_k Q_jk L_k (L_ff along the free-falling axes)",
            all(zero(W[j] - sum((QL[j, k] * L[k] for k in range(3)), sp.zeros(dim))) for j in range(3)))
    # S_c,j = (M_c0/mu) <psi|L_ff,j|psi>,  d(psi)/dt = -i R (H + Vbar) R^dagger psi  (eqn:schrodinger-rotated):
    #   (mu/M_c0) dS_c,j/dt = <psi| i G_ff^dagger L_j - i L_j G_ff |psi>,  G_ff = R (H + Vbar) R^dagger
    #                       = <c| i (R^d R) G^dagger (R^d L_j R) - i (R^d L_j R) G (R^d R) |c>
    UdU = mul(UdL, UL)
    rate_ff = [I * mul(UdU, Gd, W[j]) - I * mul(W[j], Gm, UdU) for j in range(3)]
    # components of the vector d(S_c)/dt|_ff along the BH axes: sum_j Q_jk (...)_j
    rate_bh = [sum((QL[j, k] * rate_ff[j] for j in range(3)), sp.zeros(dim)) for k in range(3)]
    lt, hor, tid = fluxes_paper(l, E, G, V)
    ck.true(f"eqn:cloud-spin-fluxes (l={l}): dS_c/dt|_ff on the BH axes = (M_c0/mu) <c| i[Re H, L] + {{Im H, L}} "
            "+ i[Vbar, L] |c>, explicit R(t), arbitrary states",
            all(zero(rate_bh[k] - (lt[k] + hor[k] + tid[k])) for k in range(3)))
    ck.true(f"   control (l={l}): fails with -{{Im H, L}} or with i[L, Vbar]",
            (not all(zero(rate_bh[k] - (lt[k] - hor[k] + tid[k])) for k in range(3)))
            and (not all(zero(rate_bh[k] - (lt[k] + hor[k] - tid[k])) for k in range(3))))
    # the derivative of the BH-frame *components* <c|L_k|c> differs by the transport term -Omega x S_c
    c = state(l)
    cdot = -I * (Gm - qm.L_dot(l, Omega)) * c
    Sc = [ev(c, L[k]) for k in range(3)]
    comp_rate = [sp.expand((fc.dagger(cdot) * L[k] * c)[0, 0] + (fc.dagger(c) * L[k] * cdot)[0, 0]) for k in range(3)]
    ff_rate = [ev(c, lt[k] + hor[k] + tid[k]) for k in range(3)]
    OxS = fc.cross(Omega, Sc)
    ck.true(f"frame consistency (l={l}): d<c|L_k|c>/dt from eqn:schrodinger-components = (dS_c/dt|_ff)_k "
            "- (Omega x S_c)_k", all(zero(comp_rate[k] - (ff_rate[k] - OxS[k])) for k in range(3)))

# --- the three terms ---------------------------------------------------------------------------------
section("B'. identification of the three terms")
alpha, at, M = sp.symbols("alpha atilde M", positive=True)


def E_nlm(n, l, m):
    # eqn:E_nlm (with mu = alpha/M)
    return (alpha / M) * (1 - alpha ** 2 / (2 * n ** 2) - alpha ** 4 / (8 * n ** 4)
                          - (3 * n - 2 * l - 1) * alpha ** 4 / (n ** 4 * (l + sp.Rational(1, 2)))
                          + 2 * at * m * alpha ** 5 / (n ** 3 * l * (l + sp.Rational(1, 2)) * (l + 1)))


for (n, l) in ((2, 1), (3, 2)):
    dim = 2 * l + 1
    L = qm.L_matrices(l)
    HR = sp.diag(*[E_nlm(n, l, m) for m in qm.ms(l)])
    HR0 = HR.subs(at, 0)
    ck.true(f"Lense-Thirring term (n={n}, l={l}): the spin-independent part of Re H (eqn:E_nlm at atilde = 0) "
            "commutes with L", all(zero(fc.comm(HR0, L[k])) for k in range(3)))
    # eqn:T_lt (first equality): T_lt = M n^3 l (l+1/2)(l+1) / (2 atilde alpha^6)
    T_lt = M * n ** 3 * l * (l + sp.Rational(1, 2)) * (l + 1) / (2 * at * alpha ** 6)
    zxL = [-L[1], L[0], sp.zeros(dim)]            # z x L
    ck.true(f"Lense-Thirring term (n={n}, l={l}): i[Re H, L] = (z x L)/T_lt, i.e. S_c precesses about +S_hat "
            "at the rate 1/T_lt (eqn:T_lt)",
            all(zero((I * fc.comm(HR, L[k]) - zxL[k] / T_lt).applyfunc(sp.simplify)) for k in range(3)))
for l in (1, 2):
    L = qm.L_matrices(l)
    Sv = sp.symbols("S_1 S_2 S_3", real=True)
    SL = qm.L_dot(l, Sv)                           # S.L  (eqn:hyperfine: H_lt = 2 S.L / r^3)
    SxL = [Sv[1] * L[2] - Sv[2] * L[1], Sv[2] * L[0] - Sv[0] * L[2], Sv[0] * L[1] - Sv[1] * L[0]]
    ck.true(f"   (l={l}) for H_lt = 2 S.L/r^3 (eqn:hyperfine): i[S.L, L] = S x L (precession about S, positive sense)",
            all(zero(I * fc.comm(SL, L[k]) - SxL[k]) for k in range(3)))
for l in (1, 2):
    dim = 2 * l + 1
    c = state(l)
    E, G = spectrum(l)
    L = qm.L_matrices(l)
    _, hor, _ = fluxes_paper(l, E, G, sp.zeros(dim))
    flux_z = ev(c, hor[2])
    ck.true(f"horizon-flux term (l={l}): z component = 2 sum_a m_a Gamma_a |c_a|^2, i.e. each absorbed boson of "
            "energy mu carries angular momentum m_a (dS_c,z = (m_a/mu) dM_c for a pure state)",
            zero(flux_z - 2 * sum(m * G[k] * c[k] * sp.conjugate(c[k]) for k, m in enumerate(qm.ms(l)))))

# tidal term: i[V, L] is minus the torque operator r x grad V
f = sp.Function("f")(X, Y, Z)
Vf = sp.Function("V")(X, Y, Z)
LVf = fc.L_op(Vf * f)
Lf = fc.L_op(f)
grad = [sp.diff(Vf, v) for v in (X, Y, Z)]
torque_density = fc.cross(sp.Matrix([X, Y, Z]), sp.Matrix(grad))      # r x grad V
ck.true("tidal term: for ANY potential, i[V, L] psi = -(r x grad V) psi  (L = -i r x grad), i.e. i<[Vbar, L]> "
        "is the torque exerted by the companion on the cloud",
        all(zero(I * (Vf * Lf[k] - LVf[k]) + torque_density[k] * f) for k in range(3)))
nvec = sp.Matrix([sp.sin(beta), 0, sp.cos(beta)])         # L_hat_* on the BH axes
Vq_poly = fc.quad_poly(nvec)                              # r^2 [3 (rhat.L_hat_*)^2 - 1]   (eqn:Vbar-quad)
gradq = sp.Matrix([sp.diff(Vq_poly, v) for v in (X, Y, Z)])
tq_poly = -fc.cross(sp.Matrix([X, Y, Z]), gradq)          # -(r x grad Vbar): torque density on the cloud
VQ = {}
for l in (1, 2):
    L = qm.L_matrices(l)
    VQ[l] = fc.quad_matrix(l, beta)
    ok = True
    for k in range(3):
        Tk = fc.angular_matrix(l, tq_poly[k])             # matrix of -(r x grad Vbar)_k on the multiplet
        ok = ok and fc.is_zero_trig(Tk - I * fc.comm(VQ[l], L[k]), half_angles=[beta])
    ck.true(f"tidal term (l={l}): matrix of -(r x grad Vbar) for eqn:Vbar-quad, by direct angular integration, "
            "equals i[Vbar, L]", ok)

# ===========================================================================
# C. eqn:torques, eqn:tidal-torques
# ===========================================================================
section("C. eqn:torques, eqn:tidal-torques")


def tau_paper(l, c, E, G, sign_E=+1, overall=-1):
    # eqn:torques: tau = -(M_c0/mu) sum_{a,b} [ i (E_a - E_b) + (Gamma_a + Gamma_b) ] L_ab c_a^* c_b
    L = qm.L_matrices(l)
    dim = 2 * l + 1
    return [sp.expand(overall * (Mc0 / mu) * sum(
        (sign_E * I * (E[a] - E[b]) + (G[a] + G[b])) * L[k][a, b] * sp.conjugate(c[a]) * c[b]
        for a in range(dim) for b in range(dim))) for k in range(3)]


def tau_star_paper(l, c, V, swap=False):
    # eqn:tidal-torques: tau_* = (i M_c0/mu) sum_{a,b,i} ( Vbar_ai L_ib - L_ai Vbar_ib ) c_a^* c_b
    L = qm.L_matrices(l)
    dim = 2 * l + 1
    sgn = -1 if swap else 1
    return [sp.expand(sgn * I * (Mc0 / mu) * sum(
        (V[a, i] * L[k][i, b] - L[k][a, i] * V[i, b]) * sp.conjugate(c[a]) * c[b]
        for a in range(dim) for b in range(dim) for i in range(dim))) for k in range(3)]


for l in (1, 2):
    dim = 2 * l + 1
    c = state(l)
    E, G = spectrum(l)
    V = generic_hermitian(l)
    lt, hor, tid = fluxes_paper(l, E, G, V)
    # the torque on the BH is minus the Lense-Thirring + horizon-flux rates of the cloud spin
    tau_derived = [-(Mc0 / mu) * ev(c, lt[k] + hor[k]) for k in range(3)]
    tau = tau_paper(l, c, E, G)
    ck.true(f"eqn:torques (l={l}): tau = -(M_c0/mu) sum_ab [i(E_a - E_b) + (Gamma_a + Gamma_b)] L_ab c_a^* c_b "
            "= -(Lense-Thirring + horizon flux)", all(zero(tau[k] - tau_derived[k]) for k in range(3)))
    ck.true(f"   control (l={l}): detected if the sign of i(E_a - E_b) is flipped",
            not all(zero(tau_paper(l, c, E, G, sign_E=-1)[k] - tau_derived[k]) for k in range(3)))
    ck.true(f"   control (l={l}): detected if the overall sign is flipped",
            not all(zero(tau_paper(l, c, E, G, overall=+1)[k] - tau_derived[k]) for k in range(3)))
    ck.true(f"eqn:torques (l={l}): tau is real", all(sp.im(t) == 0 for t in tau))
    # z component, used as eqn:master-Sdot
    ck.true(f"eqn:torques (l={l}): tau_z = -(2 M_c0/mu) sum_a m_a Gamma_a |c_a|^2",
            zero(tau[2] + 2 * (Mc0 / mu) * sum(m * G[k] * c[k] * sp.conjugate(c[k]) for k, m in enumerate(qm.ms(l)))))
    # explicit transverse components in terms of ladder elements (sign of the E-term made visible)
    tstar = tau_star_paper(l, c, V)
    tstar_derived = [(Mc0 / mu) * ev(c, tid[k]) for k in range(3)]
    ck.true(f"eqn:tidal-torques (l={l}): tau_* = (i M_c0/mu) sum (Vbar_ai L_ib - L_ai Vbar_ib) c_a^* c_b "
            "= (M_c0/mu) i<c|[Vbar, L]|c>, real", all(zero(tstar[k] - tstar_derived[k]) for k in range(3))
            and all(sp.im(t) == 0 for t in tstar))
    ck.true(f"   control (l={l}): detected if the two terms are swapped",
            not all(zero(tau_star_paper(l, c, V, swap=True)[k] - tstar_derived[k]) for k in range(3)))
    # cloud-spin budget in the free-falling frame: dS_c/dt|_ff = -tau + tau_*
    total = [(Mc0 / mu) * ev(c, lt[k] + hor[k] + tid[k]) for k in range(3)]
    ck.true(f"eqn:cloud-spin-fluxes (l={l}) = -tau + tau_* (the non-geodetic part of eqn:dotSc)",
            all(zero(total[k] - (-tau[k] + tstar[k])) for k in range(3)))

# physical meaning of the sign of the i(E_a - E_b) term: for a purely hyperfine spectrum E_a = E_0 + m_a/T_lt and no
# absorption, BH and cloud form a torque-free pair and must precess about S + S_c in the SAME sense
Tlt, E0s, S_mag = sp.symbols("T_lt E_0 S", positive=True)
for l in (1, 2):
    dim = 2 * l + 1
    c = state(l)
    Ehf = [E0s + m / Tlt for m in qm.ms(l)]
    tau = tau_paper(l, c, Ehf, [0] * dim)
    Scl = sp.Matrix([(Mc0 / mu) * ev(c, qm.L_matrices(l)[k]) for k in range(3)])
    Sbh = sp.Matrix([0, 0, S_mag])
    w_common = (Sbh + Scl) / (S_mag * Tlt)                       # common angular velocity (S + S_c)/(S T_lt)
    ck.true(f"eqn:torques (l={l}), hyperfine spectrum, Gamma = 0: dS/dt|_ff = tau = w x S and dS_c/dt|_ff = -tau = "
            "w x S_c with the same w = (S + S_c)/(S T_lt): BH and cloud co-precess about S + S_c",
            zero(sp.Matrix(tau) - fc.cross(w_common, Sbh)) and zero(-sp.Matrix(tau) - fc.cross(w_common, Scl)))
    tau_bad = tau_paper(l, c, Ehf, [0] * dim, sign_E=-1)
    ck.true(f"   control (l={l}): with the opposite sign of i(E_a - E_b) the BH would counter-precess",
            zero(sp.Matrix(tau_bad) + fc.cross(w_common, Sbh)) and not zero(sp.Matrix(tau_bad) - fc.cross(w_common, Sbh)))

# ===========================================================================
# D. geodetic precession: eqn:dotS, eqn:dotSc, eqn:dotL
# ===========================================================================
section("D. geodetic terms of eqn:dotS, eqn:dotSc, eqn:dotL")
gam = sp.Symbol("gamma_dS", positive=True)
# (i) operators: three independent angular momenta acting on a product space (spin 1 x spin 1 x spin 1)
L1 = qm.L_matrices(1)
one = sp.eye(3)
kron = lambda A, B, C: sp.kronecker_product(A, B, C)
S_op = [kron(L1[k], one, one) for k in range(3)]
Sc_op = [kron(one, L1[k], one) for k in range(3)]
Ls_op = [kron(one, one, L1[k]) for k in range(3)]
# H_dS = gamma_dS L_* . (S + S_c)
HdS = gam * sum((Ls_op[k] * (S_op[k] + Sc_op[k]) for k in range(3)), sp.zeros(27))


def cross_ops(A, B):
    return [A[1] * B[2] - A[2] * B[1], A[2] * B[0] - A[0] * B[2], A[0] * B[1] - A[1] * B[0]]


LxS, LxSc = cross_ops(Ls_op, S_op), cross_ops(Ls_op, Sc_op)
SSc_op = [S_op[k] + Sc_op[k] for k in range(3)]
SScxL = cross_ops(SSc_op, Ls_op)
ck.true("commutation relations [S_i, S_j] = i eps_ijk S_k of the operators used",
        zero(fc.comm(S_op[0], S_op[1]) - I * S_op[2]) and zero(fc.comm(Ls_op[1], Ls_op[2]) - I * Ls_op[0]))
ck.true("eqn:dotS (geodetic term): i[H_dS, S] = +gamma_dS L_* x S",
        all(zero(I * fc.comm(HdS, S_op[k]) - gam * LxS[k]) for k in range(3)))
ck.true("eqn:dotSc (geodetic term): i[H_dS, S_c] = +gamma_dS L_* x S_c",
        all(zero(I * fc.comm(HdS, Sc_op[k]) - gam * LxSc[k]) for k in range(3)))
ck.true("eqn:dotL (geodetic term): i[H_dS, L_*] = +gamma_dS (S + S_c) x L_*",
        all(zero(I * fc.comm(HdS, Ls_op[k]) - gam * SScxL[k]) for k in range(3)))
ck.true("   control: i[H_dS, L_*] = gamma_dS L_* x (S + S_c) (opposite sign) is rejected",
        not all(zero(I * fc.comm(HdS, Ls_op[k]) + gam * SScxL[k]) for k in range(3)))
Jop = [S_op[k] + Sc_op[k] + Ls_op[k] for k in range(3)]
ck.true("H_dS commutes with J = S + S_c + L_*", all(zero(fc.comm(HdS, Jop[k])) for k in range(3)))

# (ii) classical Lie-Poisson brackets {A_i, A_j} = eps_ijk A_k, dA/dt = {A, H}
Sv = sp.Matrix(sp.symbols("S_1 S_2 S_3", real=True))
Scv = sp.Matrix(sp.symbols("Sc_1 Sc_2 Sc_3", real=True))
Lsv = sp.Matrix(sp.symbols("Ls_1 Ls_2 Ls_3", real=True))


def bracket(F, Hh):
    out = 0
    for vec in (Sv, Scv, Lsv):
        gF = sp.Matrix([sp.diff(F, v) for v in vec])
        gH = sp.Matrix([sp.diff(Hh, v) for v in vec])
        out += fc.dot(vec, fc.cross(gF, gH))
    return sp.expand(out)


H_cl = gam * fc.dot(Lsv, Sv + Scv)
ck.true("Lie-Poisson brackets: {S, H_dS} = gamma_dS L_* x S, {S_c, H_dS} = gamma_dS L_* x S_c, "
        "{L_*, H_dS} = gamma_dS (S + S_c) x L_*",
        zero(sp.Matrix([bracket(v, H_cl) for v in Sv]) - gam * fc.cross(Lsv, Sv))
        and zero(sp.Matrix([bracket(v, H_cl) for v in Scv]) - gam * fc.cross(Lsv, Scv))
        and zero(sp.Matrix([bracket(v, H_cl) for v in Lsv]) - gam * fc.cross(Sv + Scv, Lsv)))

# gamma_dS depends on the orbit through a and e; any dependence on |L_*| leaves the equations unchanged
gfun = sp.Function("g")
H_cl2 = gfun(fc.dot(Lsv, Lsv)) * fc.dot(Lsv, Sv + Scv)
ck.true("   ... also if gamma_dS is a function of |L_*|: {L_*, g(|L_*|^2) L_*.(S + S_c)} = g (S + S_c) x L_*",
        zero(sp.Matrix([bracket(v, H_cl2) for v in Lsv]) - gfun(fc.dot(Lsv, Lsv)) * fc.cross(Sv + Scv, Lsv)))

tauv = sp.Matrix(sp.symbols("tau_1 tau_2 tau_3", real=True))
tausv = sp.Matrix(sp.symbols("taus_1 taus_2 taus_3", real=True))
# eqn:dotS, eqn:dotSc, eqn:dotL as printed
dS = tauv + gam * fc.cross(Lsv, Sv)
dSc = -tauv + tausv + gam * fc.cross(Lsv, Scv)
dLs = -tausv + gam * fc.cross(Sv + Scv, Lsv)
ck.true("eqn:dotS + eqn:dotSc + eqn:dotL: J = S + S_c + L_* is conserved", zero(dS + dSc + dLs))
ck.true("   control: not conserved if the geodetic term of eqn:dotL is written L_* x (S + S_c)",
        not zero(dS + dSc + (-tausv + gam * fc.cross(Lsv, Sv + Scv))))
ck.true("   control: not conserved if eqn:dotL has +tau_*", not zero(dS + dSc + (tausv + gam * fc.cross(Sv + Scv, Lsv))))
# |S| changes only through tau_z (the component of tau along S)
Smag = sp.sqrt(fc.dot(Sv, Sv))
dSmag = sum(sp.diff(Smag, Sv[k]) * dS[k] for k in range(3))
ck.sym("eqn:dotS: d|S|/dt = tau.S_hat (= tau_z): the geodetic term does not change |S|",
       dSmag, fc.dot(tauv, Sv) / Smag)

# ===========================================================================
# E. Sec. 2.6: conserved quantities
# ===========================================================================
section("E. conserved quantities (Sec. 2.6)")
ck.true("eqn:Vbar-quad is axisymmetric about L_hat_*: (L_hat_* . L) Vbar = 0 with L = -i r x grad",
        zero(sp.simplify(fc.dot(nvec, sp.Matrix(fc.L_op(Vq_poly))))))
ck.true("classical torque density -(r x grad Vbar) of eqn:Vbar-quad is perpendicular to L_hat_*",
        zero(sp.simplify(fc.dot(nvec, tq_poly))))
xp_hat = sp.Matrix([sp.cos(beta), 0, -sp.sin(beta)])      # x' of eqn:axes
for l in (1, 2):
    dim = 2 * l + 1
    L = qm.L_matrices(l)
    LdotLhat = L[0] * sp.sin(beta) + L[2] * sp.cos(beta)   # L . L_hat_*
    ck.true(f"[Vbar, L.L_hat_*] = 0 (l={l}) for the explicit matrix of eqn:Vbar-quad",
            fc.is_zero_trig(fc.comm(VQ[l], LdotLhat), half_angles=[beta]))
    c = state(l)
    v0 = sp.Symbol("v_0", positive=True)                   # M_* mu <r^2> / (4 a^3 (1-e^2)^(3/2))
    tstar = tau_star_paper(l, c, v0 * VQ[l])
    ck.true(f"tau_* . L_hat_* = 0 (l={l}) for arbitrary states (eqn:tidal-torques with eqn:Vbar-quad)",
            fc.is_zero_trig(tstar[0] * sp.sin(beta) + tstar[2] * sp.cos(beta), half_angles=[beta]))
    ck.true(f"   (l={l}) the tidal torque itself does not vanish: tau_*,y and tau_*.x' are nonzero",
            (not fc.is_zero_trig(tstar[1], half_angles=[beta]))
            and (not fc.is_zero_trig(tstar[0] * sp.cos(beta) - tstar[2] * sp.sin(beta), half_angles=[beta])))
    # control: the instantaneous (non-averaged) quadrupole of a companion sitting on the x' axis
    V_inst = fc.angular_matrix(l, fc.quad_poly(xp_hat))
    ck.true(f"   control (l={l}): a non-axisymmetric quadrupole (companion frozen on x') does NOT commute "
            "with L.L_hat_*", not fc.is_zero_trig(fc.comm(V_inst, LdotLhat), half_angles=[beta]))
    # eqn:Lcons: d(L_*)/dt . L_hat_* = 0, using eqn:dotL with the explicit tidal torque
    Lmag = sp.Symbol("L_*", positive=True)
    Lvec = Lmag * nvec
    Ssym = sp.Symbol("S", positive=True)
    Scsym = sp.Matrix(sp.symbols("S_cx S_cy S_cz", real=True))
    dL = -sp.Matrix(tstar) + gam * fc.cross(sp.Matrix([0, 0, Ssym]) + Scsym, Lvec)     # eqn:dotL
    ck.true(f"eqn:Lcons (l={l}): d(L_*)/dt . L_hat_* = 0, so |L_*| is constant",
            fc.is_zero_trig(fc.dot(dL, nvec), half_angles=[beta]))

# eqn:Scons
Lmag = sp.Symbol("L_*", positive=True)
psi = sp.Symbol("psi", real=True)
nhat = sp.Matrix([sp.sin(beta) * sp.cos(psi), sp.sin(beta) * sp.sin(psi), sp.cos(beta)])   # generic unit vector
Lgen = Lmag * nhat
SS = Sv + Scv
J2 = fc.dot(SS + Lgen, SS + Lgen)
# eqn:Scons: K = (J^2 - L_*^2)/(2 L_*) = (S + S_c).L_hat_* + |S + S_c|^2/(2 L_*)
K_def = (J2 - Lmag ** 2) / (2 * Lmag)
K_paper = fc.dot(SS, nhat) + fc.dot(SS, SS) / (2 * Lmag)
ck.sym("eqn:Scons: (J^2 - L_*^2)/(2 L_*) = (S + S_c).L_hat_* + |S + S_c|^2/(2 L_*)", K_def, K_paper)
ck.true("   control: detected if the last term is |S + S_c|^2/L_*",
        sp.simplify(K_def - (fc.dot(SS, nhat) + fc.dot(SS, SS) / Lmag)) != 0)
# K is conserved by eqn:dotS, eqn:dotSc, eqn:dotL whenever tau_*.L_hat_* = 0
# (general vectors; tau_* = t1 e1 + t2 e2 with e1, e2 perpendicular to L_hat_*)
e1 = sp.Matrix([sp.cos(beta) * sp.cos(psi), sp.cos(beta) * sp.sin(psi), -sp.sin(beta)])
e2 = sp.Matrix([-sp.sin(psi), sp.cos(psi), 0])
t1, t2, t3 = sp.symbols("t_1 t_2 t_3", real=True)
Lsym = sp.Matrix(sp.symbols("Lv_1 Lv_2 Lv_3", real=True))


def K_rate(tau_star):
    dS_ = tauv + gam * fc.cross(Lsym, Sv)                       # eqn:dotS
    dSc_ = -tauv + tau_star + gam * fc.cross(Lsym, Scv)         # eqn:dotSc
    dL_ = -tau_star + gam * fc.cross(Sv + Scv, Lsym)            # eqn:dotL
    Lm = sp.sqrt(fc.dot(Lsym, Lsym))
    Kexpr = fc.dot(Sv + Scv, Lsym) / Lm + fc.dot(Sv + Scv, Sv + Scv) / (2 * Lm)
    rate = (sum(sp.diff(Kexpr, Sv[k]) * dS_[k] + sp.diff(Kexpr, Scv[k]) * dSc_[k] + sp.diff(Kexpr, Lsym[k]) * dL_[k]
                for k in range(3)))
    return rate.subs(dict(zip(Lsym, Lgen)))


ck.true("eqn:Scons: dK/dt = 0 under eqn:dotS, eqn:dotSc, eqn:dotL for any tau and any tau_* perpendicular to L_*",
        sp.simplify(K_rate(t1 * e1 + t2 * e2)) == 0)
bad_rate = K_rate(t1 * e1 + t2 * e2 + t3 * nhat)
pt = {s_: sp.Rational(3 + 2 * k, 7 + k) for k, s_ in enumerate(sorted(bad_rate.free_symbols, key=lambda s_: s_.name))}
ck.true("   control: K is NOT conserved if tau_* had a component along L_hat_*",
        abs(sp.N(bad_rate.subs(pt), 30)) > sp.Rational(1, 1000), kind="NUM ")

# eqn:dotalpha-reduced, constancy of q
Mbh, X_, M0, X0, Ms = sp.symbols("M X M_0 X_0 M_*", positive=True)
# M + M_c = M (1 + X) is constant:  M (1 + X) = M_0 (1 + X_0);  alpha = mu M
M_of_X = sp.solve(sp.Eq(Mbh * (1 + X_), M0 * (1 + X0)), Mbh)[0]
alpha0 = mu * M0
# eqn:dotalpha-reduced: alpha = (1 + X_0)/(1 + X) alpha_0
ck.sym("eqn:dotalpha-reduced: alpha = alpha_0 (1 + X_0)/(1 + X) from M + M_c = const", mu * M_of_X,
       (1 + X0) / (1 + X_) * alpha0)
Mc_s, dM_s, dMc_s = sp.symbols("M_c Mdot Mcdot", real=True)
q_expr = Ms / (Mbh + Mc_s)                                   # eqn:orbital-definitions
dq = sp.diff(q_expr, Mbh) * dM_s + sp.diff(q_expr, Mc_s) * dMc_s
ck.sym("q = M_*/(M + M_c) is constant when dM/dt = -dM_c/dt (eqn:dotM) and M_* is fixed", dq.subs(dM_s, -dMc_s), 0)

# momentum conjugate to the mean anomaly
aa, ee, qq, Mt = sp.symbols("a e q M_T", positive=True)     # M_T = M + M_c
# eqn:orbital-definitions: L_* = sqrt( q^2 (M + M_c)^3 a (1 - e^2) / (1 + q) )
Lstar = sp.sqrt(qq ** 2 * Mt ** 3 * aa * (1 - ee ** 2) / (1 + qq))
m_red = qq * Mt / (1 + qq)                                   # reduced mass  M_* (M+M_c)/(M_* + M + M_c)
M_bin = (1 + qq) * Mt                                        # total mass of the binary
ck.sym("eqn:orbital-definitions: L_* is the Newtonian orbital angular momentum m_red sqrt(M_bin a (1 - e^2))",
       Lstar, m_red * sp.sqrt(M_bin * aa * (1 - ee ** 2)))
Lambda = Lstar / sp.sqrt(1 - ee ** 2)                        # the paper's conjugate momentum of the mean anomaly
# Keplerian energy as a function of Lambda:  H = -m_red M_bin/(2a)
a_of_Lam = sp.solve(sp.Eq(sp.Symbol("Lam", positive=True), sp.simplify(Lambda)), aa)[0]
H_kep = -m_red * M_bin / (2 * a_of_Lam)
n_mean = sp.diff(H_kep, sp.Symbol("Lam", positive=True)).subs(sp.Symbol("Lam", positive=True), sp.simplify(Lambda))
# orbital period quoted below eqn:V:  T = 2 pi sqrt( a^3 / ((1 + q)(M + M_c)) )
T_paper = 2 * sp.pi * sp.sqrt(aa ** 3 / ((1 + qq) * Mt))
ck.sym("Sec. 2.6: with Lambda = L_*/sqrt(1 - e^2), dH_Kepler/dLambda = 2 pi/T: its conjugate angle advances "
       "uniformly at the mean motion, i.e. it is the mean anomaly", n_mean, 2 * sp.pi / T_paper)
ck.true("   Lambda = L_*/sqrt(1-e^2) depends on a only (not on e): with q, M + M_c fixed, Lambda = const <=> a = const",
        sp.simplify(sp.diff(Lambda, ee)) == 0 and sp.simplify(sp.diff(Lambda, aa)) != 0)
with mp.workdps(30):
    ok = True
    for (av, evv, qv, Mv) in ((mp.mpf("7.3"), mp.mpf("0.31"), mp.mpf("0.4"), mp.mpf("1.7")),
                              (mp.mpf("55"), mp.mpf("0.83"), mp.mpf("2.5"), mp.mpf("0.9"))):
        mr = qv * Mv / (1 + qv)
        Mb = (1 + qv) * Mv
        En = -mr * Mb / (2 * av)
        Lv = mr * mp.sqrt(Mb * av * (1 - evv ** 2))
        # radial action J_r = (1/pi) int_{r-}^{r+} p_r dr,  p_r^2 = 2 m_red (E + m_red M_bin/r) - L^2/r^2
        pr = lambda r: mp.sqrt(max(2 * mr * (En + mr * Mb / r) - Lv ** 2 / r ** 2, 0))
        Jr = mp.quad(pr, mp.linspace(av * (1 - evv), av * (1 + evv), 5)) / mp.pi
        # Delaunay action conjugate to the mean anomaly: Lambda = J_r + L
        ok = ok and abs((Jr + Lv) - Lv / mp.sqrt(1 - evv ** 2)) < mp.mpf(10) ** -15 * Lv
ck.true("   independent route: the action J_r + L_* (radial action by quadrature) equals L_*/sqrt(1 - e^2)", ok,
        kind="NUM ")

raise SystemExit(ck.summary())
