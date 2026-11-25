#!/usr/bin/env python3
"""Sec. 2.4 (sec:non-inertial) -- the Schroedinger equation in the non-inertial frames.

Verified from first principles (explicit rotations of explicit wavefunctions):

* the sign conventions behind eqn:rotated-nlm: the orbit-frame harmonics,
  written on the axes of eqn:axes, are ``sum_m d_{m m'}(beta) Y_lm`` with
  ``d = exp(-i beta L_y)``;
* a wavefunction described from axes ``Q(t)`` that rotate w.r.t. the freely
  falling frame is ``|psi> = R|c>`` with ``R = exp(-i phi L_z) exp(-i theta L_y)
  exp(-i chi L_z)`` for ``Q = Rz(phi) Ry(theta) Rz(chi)``;
* eqn:rotation-identity: ``i R^dagger dR/dt = Omega . L`` where ``Omega`` is the
  angular velocity of the rotating frame *with components along the rotating
  axes* (and it is NOT true with the components along the fixed axes, nor with
  the opposite sign);
* eqn:schrodinger-transformation, eqn:schrodinger-components;
* eqn:schrodinger-cprime, with ``H' = d^dagger H d``, ``Vbar' = d^dagger Vbar d``
  and ``Omega'`` the angular velocity of the orbit frame along its own axes;
* ``Vbar'`` is diagonal in the primed basis, ``H'`` is not;
* the operator rule ``Vbar_ff = R Vbar R^dagger`` on the explicit matrices of
  eqn:Vbar-quad;
* eqn:geodetic: the orbit average ``<1/R_*^3>``, the q -> 0 limit and the
  centre-of-mass algebra leading to ``2 + 3q/2``.  The underlying 1PN
  spin-precession law is a literature input and is NOT re-derived.

Run:  python symbolic/check_noninertial_schrodinger.py
"""
import os
import random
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


ck = Checker("Sec. 2.4 -- non-inertial Schroedinger equation "
             "(eqn:geodetic ... eqn:schrodinger-cprime)")

X, Y, Z = fc.XYZ
beta = sp.Symbol("beta", real=True)
ph, th, ch = sp.symbols("phi theta chi", real=True)          # Euler angles of the rotating axes
dph, dth, dch, dbeta = sp.symbols("phidot thetadot chidot betadot", real=True)
EUL = dict(half_angles=[th], angles=[ph, ch])
EULB = dict(half_angles=[th, beta], angles=[ph, ch])

# ===========================================================================
# 0. building blocks (verified here, used by all four frame scripts)
# ===========================================================================
section("0. building blocks")
t_, p_ = sp.symbols("vartheta varphi", real=True)
sph = (sp.sin(t_) * sp.cos(p_), sp.sin(t_) * sp.sin(p_), sp.cos(t_))
for l in (1, 2):
    mine = sp.Matrix(fc.harmonics(l, sph))
    ref = sp.Matrix([qm.Ylm(l, m, t_, p_) for m in qm.ms(l)])
    ck.true(f"setup: polynomial harmonics r^l Y_lm (l={l}) equal SymPy's Ynm (Condon-Shortley)",
            fc.is_zero_trig(mine - ref, angles=[t_, p_]))

ok = True
for mon in [(2, 0, 0), (0, 2, 2), (2, 2, 2), (4, 0, 2), (0, 0, 4), (1, 1, 0), (1, 0, 2), (2, 4, 0)]:
    direct = sp.integrate(sp.integrate(
        sph[0] ** mon[0] * sph[1] ** mon[1] * sph[2] ** mon[2] * sp.sin(t_), (p_, 0, 2 * sp.pi)), (t_, 0, sp.pi))
    ok = ok and sp.simplify(direct - fc.sphere_integral(X ** mon[0] * Y ** mon[1] * Z ** mon[2])) == 0
ck.true("setup: closed-form monomial integrals over the sphere equal direct integration (8 monomials)", ok)

for l in (1, 2):
    Yl = fc.harmonics(l)
    Ls = qm.L_matrices(l)
    ok = True
    for k in range(3):
        for j in range(2 * l + 1):
            lhs = fc.L_op(Yl[j])[k]                               # L_k Y_m,  L = -i r x grad
            rhs = sum(Yl[i] * Ls[k][i, j] for i in range(2 * l + 1))  # sum_m' Y_m' (L_k)_{m' m}
            ok = ok and sp.expand(lhs - rhs) == 0
    ck.true(f"setup: L = -i r x grad acting on Y_lm (l={l}) reproduces eqn:Lz-matrix-elements, "
            "eqn:Lxy-matrix-elements", ok)

for l in (1, 2):
    d = qm.wigner_d(l, beta)
    Ly = qm.L_matrices(l)[1]
    ode = d.diff(beta) + I * Ly * d
    ck.true(f"setup: Wigner's formula d^({l})(beta) solves d' = -i L_y d, d(0) = 1, i.e. d = exp(-i beta L_y); real",
            fc.is_zero_trig(ode, half_angles=[beta]) and d.subs(beta, 0) == sp.eye(2 * l + 1)
            and all(sp.im(e) == 0 for e in d))

# ===========================================================================
# 1. eqn:rotated-nlm -- orbit-frame states in terms of BH-frame states
# ===========================================================================
section("1. eqn:axes / eqn:rotated-nlm")
# eqn:axes:  x' = cos(b) x - sin(b) z,  y' = y,  z' = sin(b) x + cos(b) z
xhp = sp.Matrix([sp.cos(beta), 0, -sp.sin(beta)])
yhp = sp.Matrix([0, 1, 0])
zhp = sp.Matrix([sp.sin(beta), 0, sp.cos(beta)])
ck.sym("eqn:axes: (x', y', z') is the right-handed triad Ry(beta)(x, y, z), with y' = S x L_*/sin(beta)",
       sp.Matrix.hstack(xhp, yhp, zhp) - fc.Ry(beta), sp.zeros(3, 3))
ck.sym("eqn:axes: y' = (S_hat x L_hat_*)/sin(beta)",
       fc.cross(sp.Matrix([0, 0, 1]), zhp) / sp.sin(beta), yhp)
rvec = sp.Matrix([X, Y, Z])
prime_coords = (fc.dot(rvec, xhp), fc.dot(rvec, yhp), fc.dot(rvec, zhp))   # coordinates along x', y', z'
for l in (1, 2):
    Yl = fc.harmonics(l)                      # Y_lm(x, y, z):   BH-frame states |n l m>
    Ylp = fc.harmonics(l, prime_coords)       # Y_lm'(x', y', z'): orbit-frame states |n l m'>
    d = qm.wigner_d(l, beta)
    dim = 2 * l + 1
    # eqn:rotated-nlm:  |n l m'> = sum_m d_{m m'}(beta) |n l m>
    res = sp.Matrix([Ylp[j] - sum(d[i, j] * Yl[i] for i in range(dim)) for j in range(dim)])
    ck.true(f"eqn:rotated-nlm (l={l}): |n l m'> = sum_m d_mm'(beta) |n l m>, checked on the wavefunctions",
            fc.is_zero_trig(res, half_angles=[beta]))
    res_bad = sp.Matrix([Ylp[j] - sum(d[j, i] * Yl[i] for i in range(dim)) for j in range(dim)])
    ck.true(f"   control (l={l}): the transposed matrix d(-beta) does NOT relate the two bases",
            not fc.is_zero_trig(res_bad, half_angles=[beta]))
    # eqn:rotated-nlm (second half):  c_{nlm} = sum_m' d_{m m'} c_{nlm'}
    cp = sp.Matrix(sp.symbols(f"cp0:{dim}"))
    wave_orbit = sum(cp[j] * Ylp[j] for j in range(dim))
    cb = d * cp
    wave_bh = sum(cb[i] * Yl[i] for i in range(dim))
    ck.true(f"eqn:rotated-nlm (l={l}): c_nlm = sum_m' d_mm'(beta) c_nlm' reproduces the same wavefunction",
            fc.is_zero_trig(wave_orbit - wave_bh, half_angles=[beta]))

# ===========================================================================
# 2. |psi> = R |c> for a generic rotating frame, and its angular velocity
# ===========================================================================
section("2. rotating frames: |psi> = R|c>, angular velocity")
Q = fc.euler_Q(ph, th, ch)                    # columns: rotating axes in the freely falling frame
rot_coords = tuple(Q.T * rvec)                # coordinates of a point along the rotating axes
U = {}
for l in (1, 2):
    U[l] = fc.U_euler(l, ph, th, ch)
    Yl = fc.harmonics(l)
    Yrot = fc.harmonics(l, rot_coords)        # basis function |l m> of the rotating frame
    dim = 2 * l + 1
    # a state with rotating-frame amplitudes c is  psi(x) = sum_m c_m Y_m(Q^T x) = sum_m' (U c)_m' Y_m'(x)
    res = sp.Matrix([Yrot[j] - sum(U[l][i, j] * Yl[i] for i in range(dim)) for j in range(dim)])
    ck.true(f"|psi> = R|c> (l={l}): for axes Q = Rz(phi)Ry(theta)Rz(chi), "
            "R = exp(-i phi L_z) exp(-i theta L_y) exp(-i chi L_z)",
            fc.is_zero_trig(res, **EUL))
    ck.true(f"R is unitary (l={l})", fc.is_zero_trig(fc.dagger(U[l]) * U[l] - sp.eye(dim), **EUL))

Qdot = Q.diff(ph) * dph + Q.diff(th) * dth + Q.diff(ch) * dch
Wb = Q.T * Qdot          # body frame:  d(e_i)/dt = Omega x e_i, components along the rotating axes
Ws = Qdot * Q.T          # same vector, components along the fixed axes
ck.true("Q^T dQ/dt is antisymmetric (defines the angular velocity)", fc.is_zero_trig(Wb + Wb.T, **EUL))
# compact form of vee(Q^T dQ/dt) (zyz Euler kinematics), verified rather than assumed:
Om_b = sp.Matrix([-dph * sp.sin(th) * sp.cos(ch) + dth * sp.sin(ch),
                  dph * sp.sin(th) * sp.sin(ch) + dth * sp.cos(ch),
                  dph * sp.cos(th) + dch])
ck.true("angular velocity along the rotating axes, vee(Q^T dQ/dt) = (-phidot sin(theta) cos(chi) + thetadot sin(chi), "
        "phidot sin(theta) sin(chi) + thetadot cos(chi), phidot cos(theta) + chidot)",
        fc.is_zero_trig(fc.vee(Wb) - Om_b, **EUL))
Om_s = Q * Om_b          # the same vector along the fixed axes
ck.true("components along the fixed axes: vee(dQ/dt Q^T) = Q Omega_rot",
        fc.is_zero_trig(fc.vee(Ws) - Om_s, **EUL))
ck.true("each rotating axis obeys d e_k/dt = Omega x e_k",
        all(fc.is_zero_trig(Qdot[:, k] - fc.cross(Om_s, Q[:, k]), **EUL) for k in range(3)))

# ===========================================================================
# 3. eqn:rotation-identity
# ===========================================================================
section("3. eqn:rotation-identity")


def lau(M):
    """Exact Laurent-polynomial form (in exp(i phi), exp(i theta/2), exp(i chi), exp(i beta/2))."""
    return fc.laurent(M, **EULB)


def mul(*Ms):
    """Matrix product, expanded after every multiplication."""
    out = Ms[0]
    for M in Ms[1:]:
        out = (out * M).applyfunc(sp.expand)
    return out


def zero(M):
    return all(sp.expand(e) == 0 for e in M)


UL, UdL, UdotL, UddotL, RdR = {}, {}, {}, {}, {}
for l in (1, 2):
    Ul, Ud = U[l], fc.dagger(U[l])
    Udot = Ul.diff(ph) * dph + Ul.diff(th) * dth + Ul.diff(ch) * dch          # dR/dt
    Ud_dot = Ud.diff(ph) * dph + Ud.diff(th) * dth + Ud.diff(ch) * dch        # d(R^dagger)/dt
    UL[l], UdL[l], UdotL[l], UddotL[l] = lau(Ul), lau(Ud), lau(Udot), lau(Ud_dot)
    RdR[l] = mul(UdL[l], UdotL[l])                                            # R^dagger dR/dt
    lhs = I * RdR[l]
    # eqn:rotation-identity:  i R^dagger Rdot = Omega . L
    ck.true(f"eqn:rotation-identity (l={l}): i R^dagger dR/dt = Omega.L, Omega = components along the ROTATING axes",
            zero(lhs - lau(qm.L_dot(l, Om_b))))
    ck.true(f"   control (l={l}): fails with the components of Omega along the fixed axes",
            not zero(lhs - lau(qm.L_dot(l, Om_s))))
    ck.true(f"   control (l={l}): fails with the opposite sign, i R^dagger dR/dt = -Omega.L",
            not zero(lhs + lau(qm.L_dot(l, Om_b))))

# ===========================================================================
# 4. eqn:schrodinger-transformation, eqn:schrodinger-components
# ===========================================================================
section("4. eqn:schrodinger-transformation, eqn:schrodinger-components")
Ox, Oy, Oz = sp.symbols("Omega_x Omega_y Omega_z", real=True)
Omega = sp.Matrix([Ox, Oy, Oz])
Om_of_rates = dict(zip(Omega, Om_b))      # Omega of the explicit rotating axes


def spectrum_symbols(l):
    E = sp.symbols(f"E0:{2 * l + 1}", real=True)
    G = sp.symbols(f"Gamma0:{2 * l + 1}", real=True)
    return sp.diag(*E), sp.diag(*G)


def generic_matrix(l, name="V"):
    """A completely generic perturbation matrix (the identities below are linear in it)."""
    dim = 2 * l + 1
    return sp.Matrix(dim, dim, lambda i, j: sp.Symbol(f"{name}_{i}{j}"))


for l in (1, 2):
    dim = 2 * l + 1
    ER, GI = spectrum_symbols(l)
    H = ER + I * GI                     # isolated-BH Hamiltonian in the BH frame: diag(E_a + i Gamma_a)
    V = generic_matrix(l)               # Vbar: any matrix
    UdU = mul(UdL[l], UL[l])            # = 1 (checked above); computed, not assumed
    # psi = R c  and eqn:schrodinger-rotated  d(psi)/dt = -i R (H + V) R^dagger psi   ==>
    # dc/dt = d(R^dagger)/dt psi + R^dagger d(psi)/dt = [ d(R^dagger)/dt R - i R^dagger R (H+V) R^dagger R ] c
    gen_derived = mul(UddotL[l], UL[l]) - I * mul(UdU, H + V, UdU)
    # eqn:schrodinger-transformation:  dc/dt = -i (H + Vbar - i R^dagger Rdot) c
    gen_paper = -I * (H + V - I * RdR[l])
    ck.true(f"eqn:schrodinger-transformation (l={l}): dc/dt = -i(H + Vbar - i R^dagger Rdot) c",
            zero(gen_derived - gen_paper))
    gen_bad = -I * (H + V + I * RdR[l])
    ck.true(f"   control (l={l}): fails with +i R^dagger Rdot", not zero(gen_derived - gen_bad))
    # eqn:schrodinger-components: dc_a/dt = -i sum_b [ (E_a + i Gamma_a) delta_ab + Vbar_ab - (Omega.L)_ab ] c_b
    L = qm.L_matrices(l)
    gen_comp = sp.zeros(dim, dim)
    for a in range(dim):
        for b in range(dim):
            gen_comp[a, b] = -I * ((ER[a, a] + I * GI[a, a]) * (1 if a == b else 0) + V[a, b]
                                   - (Ox * L[0][a, b] + Oy * L[1][a, b] + Oz * L[2][a, b]))
    ck.true(f"eqn:schrodinger-components (l={l}): fictitious term is -(Omega.L)_ab, for arbitrary states",
            zero(gen_derived - lau(gen_comp.subs(Om_of_rates))))

# operators: text above eqn:schrodinger-rotated, Vbar_ff = R Vbar R^dagger.  The matrix of eqn:Vbar-quad computed
# directly on the free-falling axes (where L_hat_* = Q L_hat_*|BH points in an arbitrary direction) must equal
# R Vbar R^dagger, Vbar being the BH-frame matrix with L_hat_* = (sin beta, 0, cos beta).  Exact arithmetic on
# random rotations with rational cos/sin of phi, theta/2, chi, beta.
rng = random.Random(24)
for l in (1, 2):
    ok = True
    for _ in range(2):
        (u_ph, _), (w_half, _), (u_ch, _), (w_b, _) = (fc.rand_unit_phase(rng) for _ in range(4))
        w_th = sp.expand(w_half ** 2)                                        # exp(i theta), w_half = exp(i theta/2)
        trig = {sp.cos(ph): sp.re(u_ph), sp.sin(ph): sp.im(u_ph), sp.cos(ch): sp.re(u_ch), sp.sin(ch): sp.im(u_ch),
                sp.cos(th): sp.re(w_th), sp.sin(th): sp.im(w_th)}
        sbv, cbv = sp.im(w_b), sp.re(w_b)                                   # sin(beta), cos(beta)
        n_ff = Q.subs(trig) * sp.Matrix([sbv, 0, cbv])                       # L_hat_* on the free-falling axes
        V_ff = fc.angular_matrix(l, fc.quad_poly(tuple(n_ff)))               # eqn:Vbar-quad on the ff harmonics
        V_bh = fc.quad_matrix_sc(l, sbv, cbv)                                # ... on the BH-frame harmonics
        num = {sp.Symbol("u_phi"): u_ph, sp.Symbol("u_chi"): u_ch, sp.Symbol("w_theta"): w_half}
        Un, Udn = UL[l].subs(num), UdL[l].subs(num)                          # R and R^dagger for the same rotation
        ok = ok and all(sp.expand(e) == 0 for e in (V_ff - Un * V_bh * Udn))
    ck.true(f"Vbar_ff = R Vbar R^dagger (l={l}): eqn:Vbar-quad integrated directly on free-falling axes vs the rotated "
            "BH-frame matrix", ok, kind="NUM ", note="2 random rotations and obliquities, exact arithmetic")

# elementary sign check: a state at rest in the freely falling frame, seen from axes spinning about z
Om0, tt = sp.symbols("Omega_0 t", real=True)
for l in (1, 2):
    Yl = fc.harmonics(l)
    # x_ff = Rz(Om0 t) x_rot ;  psi(x_ff) = Y_lm(x_ff)  ==>  c(x_rot) = Y_lm(Rz(Om0 t) x_rot)
    spun = fc.harmonics(l, tuple(fc.Rz(Om0 * tt) * rvec))
    ok = all(fc.is_zero_trig(spun[j] - sp.exp(I * m * Om0 * tt) * Yl[j], angles=[tt])
             for j, m in enumerate(qm.ms(l)))
    ck.true(f"sign check (l={l}): a static state seen from axes rotating about z at rate Omega_z has "
            "c_m ~ exp(+i m Omega_z t), i.e. dc_a/dt = +i m_a Omega_z c_a as in eqn:schrodinger-components", ok)

# transport theorem: a fixed vector has rotating-frame components obeying dA/dt = -Omega x A
A_ff = sp.Matrix(sp.symbols("A_1 A_2 A_3", real=True))
A_rot = Q.T * A_ff
A_rot_dot = Qdot.T * A_ff
ck.true("classical transport theorem: a vector fixed in the free-falling frame has dA/dt|_rot = -Omega x A",
        fc.is_zero_trig(A_rot_dot + fc.cross(Om_b, A_rot), **EUL))
for l in (1, 2):
    L = qm.L_matrices(l)
    OL = qm.L_dot(l, Omega)
    # with H = V = 0, eqn:schrodinger-components gives dc/dt = +i Omega.L c, hence
    # d<c|L_k|c>/dt = <c| -i (Omega.L) L_k + i L_k (Omega.L) |c>
    rate_ops = [(-I * OL * L[k] + I * L[k] * OL) for k in range(3)]
    target = [Oy * L[2] - Oz * L[1], Oz * L[0] - Ox * L[2], Ox * L[1] - Oy * L[0]]   # (Omega x L)_k as operators
    ck.true(f"eqn:schrodinger-components (l={l}) reproduces it: d<c|L|c>/dt = -Omega x <c|L|c> when H = Vbar = 0",
            all(zero(rate_ops[k] + target[k]) for k in range(3)))
    bad_ops = [(I * OL * L[k] - I * L[k] * OL) for k in range(3)]   # fictitious term with the opposite sign
    ck.true(f"   control (l={l}): a term +(Omega.L)_ab in eqn:schrodinger-components would give +Omega x <L>",
            not all(zero(bad_ops[k] + target[k]) for k in range(3)))

# ===========================================================================
# 5. eqn:schrodinger-cprime -- the orbit-aligned frame
# ===========================================================================
section("5. eqn:schrodinger-cprime")
# orbit-frame axes Q' = Q Ry(beta(t)).  Its angular velocity is Omega + betadot y (rotation about the common
# y axis); along the primed axes:
Ryb = fc.Ry(beta)
Om_p = Ryb.T * (Omega + dbeta * sp.Matrix([0, 1, 0]))
print("   Omega' along (x', y', z'):", list(Om_p))
Qp = Q * Ryb
Qp_dot = Qdot * Ryb + Q * Ryb.diff(beta) * dbeta
ck.true("angular velocity of the orbit frame, vee(Q'^T dQ'/dt) for the explicit axes Q' = Q Ry(beta(t)), "
        "equals Omega + betadot y projected on (x', y', z')",
        fc.is_zero_trig(fc.vee(Qp.T * Qp_dot) - Om_p.subs(Om_of_rates), **EULB))

for l in (1, 2):
    dim = 2 * l + 1
    ER, GI = spectrum_symbols(l)
    H = ER + I * GI
    V = generic_matrix(l)
    L = qm.L_matrices(l)
    d = qm.wigner_d(l, beta)
    dL, dTL, ddL = lau(d), lau(d.T), lau(d.diff(beta))          # d is real: d^dagger = d^T
    # R' = R d maps |c'> to |psi>:  i R'^dagger dR'/dt = d^T (i R^dagger Rdot) d + i d^T d(d)/dt
    lhs = mul(dTL, qm.L_dot(l, Omega), dL) + I * mul(dTL, ddL) * dbeta
    OpL = lau(qm.L_dot(l, Om_p))
    ck.true(f"rotation identity for the orbit frame (l={l}): i R'^dagger dR'/dt = Omega'.L, "
            "Omega' along the primed axes", zero(lhs - OpL))
    # c = d(beta(t)) c'  in eqn:schrodinger-components  ==>  dc'/dt = d^T [ gen d - d(d)/dt betadot ] c'
    gen_bh = -I * (H + V - qm.L_dot(l, Omega))
    gen_prime = mul(dTL, gen_bh, dL) - mul(dTL, ddL) * dbeta
    # eqn:schrodinger-cprime: dc'/dt = -i [ H' + Vbar' - Omega'.L ] c',  H' = d^dagger H d, Vbar' = d^dagger Vbar d
    Hp, Vp = mul(dTL, H, dL), mul(dTL, V, dL)
    gen_paper = -I * (Hp + Vp - OpL)
    ck.true(f"eqn:schrodinger-cprime (l={l}): dc'/dt = -i[H' + Vbar' - Omega'.L]c' with H' = d^dag H d, "
            "Vbar' = d^dag Vbar d", zero(gen_prime - gen_paper))
    ck.true(f"   control (l={l}): fails if Omega' = Omega - betadot y",
            not zero(gen_prime + I * (Hp + Vp - lau(qm.L_dot(l, Om_p.subs(dbeta, -dbeta))))))
    ck.true(f"   control (l={l}): fails with H' = d H d^dag",
            not zero(gen_prime + I * (mul(dL, H, dTL) + Vp - OpL)))

    # Vbar' is diagonal in the primed basis, H' is not
    Vq = fc.quad_matrix(l, beta)                       # angular matrix of eqn:Vbar-quad in the BH basis
    Vq_prime = mul(dTL, lau(Vq), dL)
    Vq_direct = fc.angular_matrix(l, fc.quad_poly((0, 0, 1)))   # same operator on orbit-frame coordinates
    ck.true(f"Vbar' = d^dag Vbar d (l={l}) equals the matrix of eqn:Vbar-quad computed directly on the "
            "orbit-frame harmonics, and is diagonal",
            zero(Vq_prime - Vq_direct) and Vq_direct.is_diagonal())
    print("      diagonal of 3 cos^2(theta') - 1:", list(Vq_direct.diagonal()))
    offdiag = [Hp[i, j] for i in range(dim) for j in range(dim) if i != j]
    ck.true(f"H' = d^dag H d (l={l}) is NOT diagonal for a generic spectrum (off-diagonal elements nonzero)",
            any(e != 0 for e in offdiag))
    h0, h1 = sp.symbols("h_0 h_1", real=True)
    Hlin = h0 * sp.eye(dim) + h1 * L[2]                # hyperfine structure: E = h0 + h1 m
    ck.true(f"   e.g. (l={l}) H = h0 + h1 L_z  ->  H' = h0 + h1 (cos(beta) L_z' - sin(beta) L_x')",
            zero(mul(dTL, Hlin, dL) - lau(h0 * sp.eye(dim) + h1 * (sp.cos(beta) * L[2] - sp.sin(beta) * L[0]))))

# ===========================================================================
# 6. eqn:geodetic -- orbit average
# ===========================================================================
section("6. eqn:geodetic")
a, e, q, Mt, f = sp.symbols("a e q M_tot f", positive=True)
# Kepler orbit: R = a(1-e^2)/(1+e cos f), R^2 df/dt = h = sqrt(M_tot a (1-e^2)), T = 2 pi sqrt(a^3/M_tot)
Rorb = a * (1 - e ** 2) / (1 + e * sp.cos(f))
h = sp.sqrt(Mt * a * (1 - e ** 2))
T = 2 * sp.pi * sp.sqrt(a ** 3 / Mt)
avg = sp.integrate(sp.simplify(Rorb ** -3 * Rorb ** 2 / h), (f, 0, 2 * sp.pi)) / T
# eqn:geodetic: gamma_dS = (2 + 3q/2) / (a^3 (1 - e^2)^(3/2))
gamma_dS = (2 + 3 * q / 2) / (a ** 3 * (1 - e ** 2) ** sp.Rational(3, 2))
ck.sym("eqn:geodetic: orbit average <1/R_*^3> = 1/(a^3 (1-e^2)^(3/2)), so gamma_dS = (2 + 3q/2) <1/R_*^3>",
       avg * (2 + 3 * q / 2), gamma_dS)
with mp.workdps(40):
    ok = True
    for ev in (mp.mpf("0.137"), mp.mpf("0.52"), mp.mpf("0.91")):
        # independent route: eccentric anomaly, R = a(1 - e cos u), n dt = (1 - e cos u) du
        val = mp.quad(lambda u: (1 - ev * mp.cos(u)) ** -2, [0, mp.pi, 2 * mp.pi]) / (2 * mp.pi)
        ok = ok and abs(val - (1 - ev ** 2) ** mp.mpf(-1.5)) < mp.mpf(10) ** -30
ck.true("   same average via the eccentric anomaly, e = 0.137, 0.52, 0.91 (40 digits)", ok, kind="NUM ")
# consistency with the paper's own spin-orbit coupling eqn:hyperfine, H = 2 S.L / r^3: for a light companion
# (q -> 0) the BH spin feels  H = 2 S.L_*/R_*^3,  whose orbit average must be gamma_dS(q=0) L_*.S
ck.sym("eqn:geodetic at q -> 0 agrees with the orbit average of the coupling 2 S.L/r^3 of eqn:hyperfine",
       gamma_dS.subs(q, 0), 2 * avg)
# mass-ratio dependence: the 1PN precession of a gyroscope of velocity v_1 in the field of a mass m_2 moving
# with velocity v_2 is  Omega = (m_2/r^3) [ (3/2) r x v_1 - 2 r x v_2 ],  r = x_1 - x_2  (de Sitter + gravitomagnetic
# terms; LITERATURE INPUT, not derived here).  In the centre-of-mass frame this gives (2 + 3q/2) L_*/r^3:
m1, m2 = sp.symbols("m_1 m_2", positive=True)                  # m_1 = M + M_c,  m_2 = M_*
rv = sp.Matrix(sp.symbols("r_1 r_2 r_3", real=True))
vv = sp.Matrix(sp.symbols("v_1 v_2 v_3", real=True))           # relative velocity v = v_1 - v_2
v1, v2 = m2 / (m1 + m2) * vv, -m1 / (m1 + m2) * vv
r3 = sp.Symbol("r3", positive=True)                            # r^3
Om_1pn = (m2 / r3) * (sp.Rational(3, 2) * fc.cross(rv, v1) - 2 * fc.cross(rv, v2))
L_N = (m1 * m2 / (m1 + m2)) * fc.cross(rv, vv)                 # Newtonian orbital angular momentum = L_*
ck.sym("eqn:geodetic: (2 + 3q/2) L_*/r^3 with q = M_*/(M + M_c) is the centre-of-mass form of the 1PN de Sitter + "
       "gravitomagnetic precession (1PN formula taken from the literature)",
       Om_1pn, ((2 + 3 * q / 2) * L_N / r3).subs(q, m2 / m1))
print("   NOTE: the 1PN spin-precession law itself (Barker-O'Connell / Kidder) is a literature input; only the\n"
      "         orbit average, the mass-ratio algebra and the q -> 0 limit are verified here.")

raise SystemExit(ck.summary())
