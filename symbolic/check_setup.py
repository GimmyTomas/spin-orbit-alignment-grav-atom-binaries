#!/usr/bin/env python3
"""Sec. 2.1 (sec:setup): orbit, frames, superradiant threshold, rotated states.

Verified from first principles:

* eqn:orbital-definitions -- L_* from the Newtonian two-body problem with
  masses M + M_c and M_* = q (M + M_c) (Binet equation + reduced mass), and
  M_* = q (1 + X) M;
* eqn:axes -- the primed axes are the right-handed rotation exp(beta [y]x) of
  the BH-frame axes; orthonormality, handedness, y' = S x L_* / sin(beta);
* eqn:threshold -- the zero of eqn:Gamma_nlm with E -> mu, solved for the spin
  (with its domain of validity), and the fact that g_lm adds no other zero;
* eqn:Lz-matrix-elements, eqn:Lxy-matrix-elements -- from the differential
  operators L_z = -i d_phi, L_+- = e^{+-i phi}(+- d_theta + i cot(theta) d_phi)
  acting on Condon--Shortley harmonics;
* eqn:rotated-nlm -- d = exp(-i beta L_y) is real (ODE + matrix exponential);
  its columns are the L_{z'} eigenvectors; they are the hydrogenic harmonics
  quantised along z' = L_*-hat (explicit overlap integrals); coefficient map;
* eqn:cloud-observables -- spin of pure |a> and pure |a'> states.

Run:  python symbolic/check_setup.py   [--mutate: perturb a few paper targets;
                                         every mutated check must then FAIL]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import sympy as sp

from checklib.verify import Checker, is_zero
from checklib import qm
from sphere_sec2 import (S, X, Z, unit_vec, ylm, ylm_cart, conj_sxz, sphere_integral,
                         d_theta, d_phi, to_sxz, reduce_s, TH, PH, weier)

MUTATE = "--mutate" in sys.argv
ck = Checker("Sec. 2.1 -- setup (eqn:orbital-definitions ... eqn:cloud-observables)"
             + ("   [MUTATION RUN]" if MUTATE else ""))

# ---------------------------------------------------------------------------
# symbols (G = c = hbar = 1)
# ---------------------------------------------------------------------------
M, Mc, Ms, q, a, e, X_, mu, alpha = sp.symbols("M M_c M_* q a e X mu alpha", positive=True)
f, t, h = sp.symbols("f t h", positive=True)
beta = sp.Symbol("beta", positive=True)
at = sp.Symbol("atilde", positive=True)          # dimensionless spin
m_ = sp.Symbol("m", positive=True, integer=True)

# ===========================================================================
# 1. eqn:orbital-definitions -- Newtonian two-body problem
# ===========================================================================
m1 = M + Mc                       # BH + cloud treated as one body
m2 = q * (M + Mc)                 # companion, M_* = q (M + M_c)   [eqn:orbital-definitions]
Mtot = m1 + m2
p = a * (1 - e**2)                # semi-latus rectum of an ellipse of semi-major axis a

# ellipse r(f) = p/(1 + e cos f): pericentre + apocentre = 2a
r_f = p / (1 + e * sp.cos(f))
ck.sym("Kepler ellipse r(f)=p/(1+e cos f): r_peri + r_apo = 2a, r_peri = a(1-e)",
       sp.Matrix([r_f.subs(f, 0) + r_f.subs(f, sp.pi) - 2 * a, r_f.subs(f, 0) - a * (1 - e)]),
       sp.zeros(2, 1))

# relative motion: r'' - r f'^2 = -Mtot/r^2 with f' = h/r^2 (h conserved).
# d/dt = (h/r^2) d/df  ->  plug r(f) and solve for h^2.
rdot = sp.diff(r_f, f) * h / r_f**2
rddot = sp.diff(rdot, f) * h / r_f**2
radial_eq = sp.simplify((rddot - r_f * (h / r_f**2) ** 2 + Mtot / r_f**2) * r_f**2)
h2_sol = sp.solve(sp.Eq(radial_eq, 0), h**2)
ck.true("radial EOM r''-r f'^2=-G Mtot/r^2 holds for all f iff h^2 = Mtot a(1-e^2)",
        len(h2_sol) == 1 and is_zero(h2_sol[0] - Mtot * p))
h_kep = sp.sqrt(Mtot * p)

# total angular momentum about the centre of mass:
#   r1 = -(m2/Mtot) r, r2 = (m1/Mtot) r  ->  L = m1 r1 x v1 + m2 r2 x v2
rv = sp.Matrix(sp.symbols("rx ry rz", real=True))
vv = sp.Matrix(sp.symbols("vx vy vz", real=True))
L_cm = m1 * (-(m2 / Mtot) * rv).cross(-(m2 / Mtot) * vv) + m2 * ((m1 / Mtot) * rv).cross((m1 / Mtot) * vv)
mu_red = m1 * m2 / Mtot
ck.sym("two-body L about the CM = mu_red r x v, mu_red = m1 m2/(m1+m2)", L_cm - mu_red * rv.cross(vv),
       sp.zeros(3, 1))
# |r x v| = r^2 f' = h
L_star_derived = mu_red * h_kep
# eqn:orbital-definitions (as printed): L_* = sqrt( q^2 (M+M_c)^3 a (1-e^2) / (1+q) )
L_star_paper = sp.sqrt(q**2 * (M + Mc) ** 3 * a * (1 - e**2) / (1 + q))
if MUTATE:
    L_star_paper = sp.sqrt(q**2 * (M + Mc) ** 3 * a * (1 - e**2) / (1 + q) ** 2)
ck.sym("eqn:orbital-definitions: |L_*| = mu_red |r x v| = mu_red sqrt(Mtot a(1-e^2))", L_star_derived, L_star_paper,
       ranges={e: (0, 0.9)})
# M_* = q (1 + X) M  with X = M_c/M
ck.sym("M_* = q(1+X)M  (X = M_c/M)", m2.subs(Mc, X_ * M), q * (1 + X_) * M)

# ===========================================================================
# 2. eqn:axes -- primed frame = right-handed rotation by beta about y
# ===========================================================================
yx = sp.Matrix([[0, 0, 1], [0, 0, 0], [-1, 0, 0]])     # [y-hat]_x : v -> y-hat x v
ck.sym("[y]_x is the cross-product matrix of y-hat", yx * sp.Matrix(sp.symbols("u1 u2 u3"))
       - sp.Matrix([0, 1, 0]).cross(sp.Matrix(sp.symbols("u1 u2 u3"))), sp.zeros(3, 1))
Ry = (beta * yx).exp().applyfunc(lambda u: sp.simplify(u.rewrite(sp.cos)))
xh, yh, zh = sp.eye(3).col(0), sp.eye(3).col(1), sp.eye(3).col(2)
xp_d, yp_d, zp_d = Ry * xh, Ry * yh, Ry * zh
# eqn:axes as printed
zp = sp.sin(beta) * xh + sp.cos(beta) * zh
xp = sp.cos(beta) * xh - sp.sin(beta) * zh
yp = yh
L_hat = zp
S_hat = zh
ck.sym("eqn:axes: z' = sin(b) x + cos(b) z = R_y(b) z", zp_d, zp)
ck.sym("eqn:axes: x' = cos(b) x - sin(b) z = R_y(b) x", xp_d, xp)
ck.sym("eqn:axes: y' = y = R_y(b) y", yp_d, yp)
Pp = sp.Matrix.hstack(xp, yp, zp)
ck.sym("eqn:axes: primed axes orthonormal", sp.simplify(Pp.T * Pp), sp.eye(3))
ck.sym("eqn:axes: primed frame right-handed (x' x y' = z', det = +1)",
       sp.Matrix.vstack(xp.cross(yp) - zp, sp.Matrix([sp.simplify(Pp.det()) - 1])), sp.zeros(4, 1))
ck.sym("eqn:axes: y' = (S-hat x L_*-hat)/sin(beta)", S_hat.cross(L_hat) / sp.sin(beta), yp)
ck.sym("obliquity: S-hat . L_*-hat = cos(beta)", S_hat.dot(L_hat), sp.cos(beta))
ck.true("L_*-hat = (sin b, 0, cos b): in the xz plane, x component sin(b) > 0 for 0 < b < pi",
        L_hat[1] == 0 and L_hat[0] == sp.sin(beta))

# ===========================================================================
# 3. eqn:threshold from eqn:Gamma_nlm with E -> mu
# ===========================================================================
sq = sp.sqrt(1 - at**2)
r_plus = M * (1 + sq)                  # horizon radius
Om_plus = at / (2 * r_plus)            # horizon angular velocity
# Gamma ~ (positive prefactor) (1+sqrt(1-a^2)) (m Omega_+ - E) alpha^(4l+5) g_lm.
# Zero of (m Omega_+ - mu): m a/(2(1+s)) = alpha, s = sqrt(1-a^2) >= 0.
ssym = sp.Symbol("s", nonnegative=True)
cond = m_ * at - 2 * alpha * (1 + ssym)           # = 0 at threshold (times 2M(1+s)/M)
# eliminate s: s = (m a - 2 alpha)/(2 alpha), s^2 = 1 - a^2
a_free = sp.Symbol("a_free")                      # unrestricted unknown for the solve
poly = sp.expand((m_ * a_free - 2 * alpha) ** 2 - 4 * alpha**2 * (1 - a_free**2))
roots = sp.solve(poly, a_free)
thr_paper = 4 * m_ * alpha / (m_**2 + 4 * alpha**2)        # eqn:threshold (as printed)
if MUTATE:
    thr_paper = 4 * m_ * alpha / (m_**2 + 2 * alpha**2)
nonzero = [rt for rt in roots if not is_zero(rt)]
ck.true("squared threshold condition has roots {0, a_th}; a=0 is spurious (m*0 - 2alpha(1+1) != 0)",
        len(roots) == 2 and len(nonzero) == 1 and not is_zero(cond.subs({at: 0, ssym: 1})))
ck.sym("eqn:threshold: m Omega_+ = mu  <=>  atilde = 4 m alpha/(m^2 + 4 alpha^2)", nonzero[0], thr_paper)
# branch: s = (m a_th - 2 alpha)/(2 alpha) = (m^2 - 4 alpha^2)/(m^2 + 4 alpha^2) must be >= 0
s_th = sp.simplify((m_ * nonzero[0] - 2 * alpha) / (2 * alpha))
ck.sym("threshold branch: sqrt(1-a_th^2) = (m^2-4alpha^2)/(m^2+4alpha^2)  (needs alpha <= m/2)",
       s_th, (m_**2 - 4 * alpha**2) / (m_**2 + 4 * alpha**2))
ck.sym("threshold branch: s_th^2 = 1 - a_th^2 identically", s_th**2, 1 - nonzero[0] ** 2)
# direct substitution into m Omega_+ - mu for alpha < m/2 (mu = alpha/M)
al_s = sp.Symbol("alpha_s", positive=True)        # alpha = m/2 * al_s, 0 < al_s < 1
at_th = thr_paper.subs(alpha, m_ * al_s / 2)
sq_th = (m_**2 - 4 * (m_ * al_s / 2) ** 2) / (m_**2 + 4 * (m_ * al_s / 2) ** 2)
ck.sym("eqn:threshold: (m Omega_+ - mu) vanishes on a_th for alpha < m/2",
       (m_ * at_th / (2 * M * (1 + sq_th)) - (m_ * al_s / 2) / M), 0)
# uniqueness: F(a) = m a /(2(1+s(a))) increases strictly on [0,1): F(0)=0, F(1)=m/2
F = m_ * at / (2 * (1 + sq))
dF = sp.diff(F, at)
dF_form = m_ / (2 * (1 + sq)) + m_ * at**2 / (2 * sq * (1 + sq) ** 2)
ck.sym("F(a) = M m Omega_+: dF/da = m/(2(1+s)) + m a^2/(2 s (1+s)^2),  s = sqrt(1-a^2)",
       dF, dF_form, ranges={at: (0.01, 0.99)})
s_pos = sp.Symbol("s_pos", positive=True)
ck.true("dF/da > 0 on 0 < a < 1 (sum of positive terms)  => the threshold root is unique",
        (m_ / (2 * (1 + s_pos)) + m_ * at**2 / (2 * s_pos * (1 + s_pos) ** 2)).is_positive is True)
ck.true("threshold exists iff alpha = mu M < F(1) = m/2 (eqn:threshold gives atilde = 1 at alpha = m/2)",
        is_zero(F.subs(at, 1) - m_ / 2) and is_zero(thr_paper.subs(alpha, m_ / 2) - 1))
# g_lm > 0 for atilde < 1: each factor k^2(1-a^2) + (a m - 2 r_+ E)^2 is a positive + square
u_pos = sp.Symbol("u", positive=True)       # 1 - atilde^2 > 0
w_real = sp.Symbol("w", real=True)          # a m - 2 r_+ E
kk = sp.Symbol("k", positive=True, integer=True)
ck.true("g_lm: each factor k^2(1-a^2) + (a m - 2 r_+ E)^2 > 0 for a < 1 (no extra zeros)",
        (kk**2 * u_pos + w_real**2).is_positive is True)
Eg = sp.Symbol("E", positive=True)
fac_extremal = (kk**2 * (1 - at**2) + (at * m_ - 2 * r_plus * Eg) ** 2).subs(at, 1)
ck.true("g_lm at a=1: factor = (m - 2ME)^2 vanishes only at E = m/(2M) = m Omega_+ (the threshold itself)",
        set(sp.solve(fac_extremal, Eg)) == {m_ / (2 * M)} and is_zero(Om_plus.subs(at, 1) - 1 / (2 * M)))

# ===========================================================================
# 4. eqn:Lz-matrix-elements, eqn:Lxy-matrix-elements from differential operators
# ===========================================================================
def paper_L(l):
    """(Lx, Ly, Lz) transcribed from eqn:Lz/eqn:Lxy, basis m = l..-l."""
    ms = list(range(l, -l - 1, -1))
    n = len(ms)
    Lz = sp.Matrix(n, n, lambda i, j: ms[i] if i == j else 0)
    Lp = sp.Matrix(n, n, lambda i, j: sp.sqrt(l * (l + 1) - ms[j] * (ms[j] + 1)) if ms[i] == ms[j] + 1 else 0)
    Lm = sp.Matrix(n, n, lambda i, j: sp.sqrt(l * (l + 1) - ms[j] * (ms[j] - 1)) if ms[i] == ms[j] - 1 else 0)
    return (Lp + Lm) / 2, (Lp - Lm) / (2 * sp.I), Lz


def Lz_op(F):
    return sp.expand(-sp.I * d_phi(F))


def Lp_op(F):     # e^{i phi} ( d_theta + i cot(theta) d_phi )
    return sp.expand(Z * (d_theta(F) + sp.I * X / S * d_phi(F)))


def Lm_op(F):     # e^{-i phi} ( -d_theta + i cot(theta) d_phi )
    return sp.expand(Z**-1 * (-d_theta(F) + sp.I * X / S * d_phi(F)))


# sanity of the representation: our Y_lm = SymPy's Ynm (Condon--Shortley), orthonormal
ok_ynm = all(reduce_s(ylm(l, m) - to_sxz(sp.Ynm(l, m, TH, PH).expand(func=True))) == 0
             for l in range(5) for m in range(-l, l + 1))
ck.true("Y_lm (textbook CS definition) = SymPy Ynm for l <= 4", ok_ynm)
ok_on = all(sphere_integral(conj_sxz(ylm(l1, m1)) * ylm(l2, m2)) == (1 if (l1, m1) == (l2, m2) else 0)
            for l1 in range(4) for m1 in range(-l1, l1 + 1) for l2 in range(4) for m2 in range(-l2, l2 + 1))
ck.true("Y_lm orthonormal on the sphere, l <= 3 (exact integrals)", ok_on)

for l in (1, 2, 3):
    ms = list(range(l, -l - 1, -1))
    n = len(ms)
    def mel(op):
        return sp.Matrix(n, n, lambda i, j: sphere_integral(conj_sxz(ylm(l, ms[i])) * op(ylm(l, ms[j]))))
    Lz_d, Lp_d, Lm_d = mel(Lz_op), mel(Lp_op), mel(Lm_op)
    Lx_p, Ly_p, Lz_p = paper_L(l)
    ck.sym(f"eqn:Lz-matrix-elements, l={l}: <lm|-i d_phi|lm'> = m delta", Lz_d, Lz_p)
    Lp_target = Lx_p + sp.I * Ly_p
    if MUTATE and l == 2:
        Lp_target[0, 1] = -Lp_target[0, 1]          # mutation: flip one Condon--Shortley sign
    ck.sym(f"eqn:Lxy-matrix-elements, l={l}: <lm|L_+|lm'> (differential operator, CS phases)",
           Lp_d, Lp_target)
    ck.sym(f"eqn:Lxy-matrix-elements, l={l}: <lm|L_-|lm'>", Lm_d, Lx_p - sp.I * Ly_p)

for l in (1, 2, 3, 4):
    Lx_p, Ly_p, Lz_p = paper_L(l)
    comm = sp.Matrix.vstack(Lx_p * Ly_p - Ly_p * Lx_p - sp.I * Lz_p,
                            Ly_p * Lz_p - Lz_p * Ly_p - sp.I * Lx_p,
                            Lz_p * Lx_p - Lx_p * Lz_p - sp.I * Ly_p)
    ck.sym(f"paper L matrices (l={l}) obey [L_i, L_j] = i eps_ijk L_k", comm, sp.zeros(*comm.shape))
    ck.sym(f"paper L matrices (l={l}): L^2 = l(l+1) 1", Lx_p**2 + Ly_p**2 + Lz_p**2, l * (l + 1) * sp.eye(2 * l + 1))

# ===========================================================================
# 5. eqn:rotated-nlm -- Wigner d = exp(-i beta L_y)
# ===========================================================================
for l in (1, 2, 3, 4):
    Lx_p, Ly_p, Lz_p = paper_L(l)
    d = qm.wigner_d(l, beta)                  # Wigner's explicit (manifestly real) formula
    gen = -sp.I * Ly_p
    ck.true(f"l={l}: -i L_y is a real antisymmetric matrix (so exp(-i beta L_y) is real orthogonal)",
            all(sp.im(v) == 0 for v in gen) and is_zero(gen + gen.T))
    # exp(-i beta L_y) is the unique solution of d' = -i L_y d, d(0) = 1
    ck.sym(f"eqn:rotated-nlm, l={l}: d(beta) solves d' = -i L_y d, d(0)=1  => d = exp(-i beta L_y)",
           sp.Matrix.vstack(weier(sp.diff(d, beta) - gen * d, beta), d.subs(beta, 0) - sp.eye(2 * l + 1)),
           sp.zeros(2 * (2 * l + 1), 2 * l + 1))
    ck.sym(f"l={l}: d real orthogonal, d^T d = 1", weier(d.T * d - sp.eye(2 * l + 1), beta),
           sp.zeros(2 * l + 1, 2 * l + 1))
    Lzp = sp.cos(beta) * Lz_p + sp.sin(beta) * Lx_p        # L.z'  with z' from eqn:axes
    mprime = sp.diag(*range(l, -l - 1, -1))
    ck.sym(f"eqn:rotated-nlm, l={l}: L_z' d = d diag(m'), L_z' = L.z' = cos(b) L_z + sin(b) L_x",
           weier(Lzp * d - d * mprime, beta), sp.zeros(2 * l + 1, 2 * l + 1))
    ck.sym(f"l={l}: d L_z d^T = L_z' (rotation of the operator)", weier(d * Lz_p * d.T - Lzp, beta),
           sp.zeros(2 * l + 1, 2 * l + 1))
for l in (1, 2, 3):
    Lx_p, Ly_p, Lz_p = paper_L(l)
    d = qm.wigner_d(l, beta)
    Lprime = [sum((v[k] * Lj for k, Lj in enumerate((Lx_p, Ly_p, Lz_p))), sp.zeros(2 * l + 1)) for v in (xp, yp, zp)]
    ck.sym(f"Sec. 2.1, l={l}: in the primed basis L_x', L_y', L_z' have the same matrices (d^T (L.e') d = L_e)",
           weier(sp.Matrix.vstack(*[d.T * Lpj * d - Lj for Lpj, Lj in zip(Lprime, (Lx_p, Ly_p, Lz_p))]), beta),
           sp.zeros(3 * (2 * l + 1), 2 * l + 1))
for l in (1, 2):
    Lx_p, Ly_p, Lz_p = paper_L(l)
    dexp = sp.simplify((-sp.I * beta * Ly_p).exp())
    ck.sym(f"l={l}: direct matrix exponential exp(-i beta L_y) = Wigner d (real)",
           dexp, qm.wigner_d(l, beta))

# Physical meaning: the orbit-frame hydrogenic harmonic Y_{lm'}(theta', phi') (angles
# measured in the x'y'z' axes of eqn:axes) equals sum_m d_{m m'} Y_lm(theta, phi).
n_hat = unit_vec()
coords_p = [sp.expand(n_hat.dot(v)) for v in (xp, yp, zp)]     # coordinates in the primed frame
for l in (1, 2, 3):
    ms = list(range(l, -l - 1, -1))
    d = qm.wigner_d(l, beta)
    over = sp.Matrix(2 * l + 1, 2 * l + 1, lambda i, j: sphere_integral(
        conj_sxz(ylm(l, ms[i])) * sp.expand(ylm_cart(l, ms[j], *coords_p))))
    ck.sym(f"eqn:rotated-nlm, l={l}: <lm | Y_lm' quantised along L_*-hat> = d_mm'(beta) (overlap integrals)",
           weier(over - d, beta), sp.zeros(2 * l + 1, 2 * l + 1))

# coefficient relation: |c> = sum_m' c_m' |m'>  =>  c_m = sum_m' d_mm' c_m'
for l in (1, 2):
    dim = 2 * l + 1
    d = qm.wigner_d(l, beta)
    cpr = sp.Matrix(sp.symbols(f"cp0:{dim}"))
    state_unprimed = sum((cpr[j] * d.col(j) for j in range(dim)), sp.zeros(dim, 1))  # sum_m' c_m' |m'>
    paper_cm = sp.Matrix(dim, 1, lambda i, _: sum(d[i, j] * cpr[j] for j in range(dim)))
    ck.sym(f"eqn:rotated-nlm, l={l}: components of sum_m' c_m'|m'> are c_m = sum_m' d_mm' c_m'",
           state_unprimed, paper_cm)
    Lx_p, Ly_p, Lz_p = paper_L(l)
    Lzp = sp.cos(beta) * Lz_p + sp.sin(beta) * Lx_p
    cre = sp.Matrix(sp.symbols(f"cr0:{dim}", real=True)); cim = sp.Matrix(sp.symbols(f"ci0:{dim}", real=True))
    cc = cre + sp.I * cim
    cm = d * cc
    lhs = sp.expand((cm.H * Lzp * cm)[0])
    rhs = sp.expand(sum(m * (cre[i] ** 2 + cim[i] ** 2) for i, m in enumerate(range(l, -l - 1, -1))))
    ck.sym(f"l={l}: <c|L_z'|c> = sum_m' m' |c_m'|^2 with c_m = sum d_mm' c_m'", weier(lhs - rhs, beta), 0)

# ===========================================================================
# 6. eqn:cloud-observables -- pure states
# ===========================================================================
Mc0, N = sp.symbols("M_c0 N", positive=True)
chi = sp.Symbol("chi", real=True)
for l in (1, 2, 3):
    Lx_p, Ly_p, Lz_p = paper_L(l)
    dim = 2 * l + 1
    ms = list(range(l, -l - 1, -1))
    d = qm.wigner_d(l, beta)
    ok_a, ok_ap = True, True
    for i, ma in enumerate(ms):
        c = sp.sqrt(N) * sp.exp(sp.I * chi) * sp.eye(dim).col(i)       # pure |a>
        Mc_ = Mc0 * sp.expand((c.H * c)[0])
        Sc = sp.Matrix([sp.simplify((c.H * Lj * c)[0]) for Lj in (Lx_p, Ly_p, Lz_p)]) * Mc0 / mu
        target = ma * Mc_ * S_hat / mu
        target2 = (ma * X_ / alpha) * M**2 * S_hat
        ok_a &= is_zero(Sc - target) and is_zero((target - target2).subs({Mc0 * N: X_ * M, mu: alpha / M}).subs(N, X_ * M / Mc0))
        cp = sp.sqrt(N) * d.col(i)                                    # pure |a'>
        Mcp = Mc0 * N                                                 # d orthogonal (checked above)
        Scp = sp.Matrix([(cp.T * Lj * cp)[0] for Lj in (Lx_p, Ly_p, Lz_p)]) * Mc0 / mu
        tgt_p = ma * Mcp * L_hat / mu
        if MUTATE and l == 2 and ma == 1:
            tgt_p = ma * Mcp * sp.Matrix([sp.sin(beta), 0, -sp.cos(beta)]) / mu
        ok_ap &= weier(Scp - tgt_p, beta) == sp.zeros(3, 1)
    ck.true(f"eqn:cloud-observables, l={l}: pure |a>: S_c = m_a M_c S-hat/mu = (m_a X/alpha) M^2 S-hat (all m_a)", ok_a)
    ck.true(f"eqn:cloud-observables, l={l}: pure |a'>: S_c = m'_a M_c L_*-hat/mu (all m'_a, any beta)", ok_ap)

raise SystemExit(ck.summary())
