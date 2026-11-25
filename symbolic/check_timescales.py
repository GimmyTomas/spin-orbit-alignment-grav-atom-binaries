#!/usr/bin/env python3
"""Sec. 2.3 (sec:timescales): T_tidal, T_lt, T_abs and the tidal coefficients.

Verified from first principles:

* eqn:Vbar-L* -- the full matrix of eqn:Vbar-quad inside the (2,1), (3,2)
  (and (3,1), (4,1), (4,2), (4,3)) multiplets, by explicit angular + radial
  integration at arbitrary beta, equals A - (C/T_tidal) L_{z'}^2; A and C are
  extracted; the general C(n, l) from <r^2> and the Wigner--Eckart reduced
  element; its classical (large-n) limit reproduces the nodal precession rate
  of a circular ring;
* eqn:T_tidal -- both forms, the 1.25e-5 yr prefactor, and the "nodal
  precession of a test orbit at r_c" interpretation with its exact O(1) factor;
* eqn:Vb1a-Vb2a, the general-l formulas for C_1, C_2 and eqn:tidal-coefficients;
  b_i with i >= 3 decouple from |a>;
* eqn:hyperfine -- frame dragging omega = -g_tphi/g_phiphi -> 2 S/r^3 (Kerr),
  <r^-3> by integration, and the hyperfine term of eqn:E_nlm;
* eqn:T_lt (general form, |211>, |322>, prefactors), eqn:timescales-ratio
  (0.0293, 0.989), eqn:T_abs / eqn:T-abs-explicit (closed forms, prefactors).

Run:  python symbolic/check_timescales.py   [--mutate]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import sympy as sp

from checklib.verify import Checker, is_zero
from checklib import qm, units
from sphere_sec2 import S, X, Z, unit_vec, multiplet_matrix, matrix_element, weier, ylm, ylm_cart, reduce_s

MUTATE = "--mutate" in sys.argv
ck = Checker("Sec. 2.3 -- timescales (eqn:Vbar-L* ... eqn:T-abs-explicit)"
             + ("   [MUTATION RUN]" if MUTATE else ""))

M, Ms, a, e, alpha, q, X_ = sp.symbols("M M_* a e alpha q X", positive=True)
at = sp.Symbol("atilde", positive=True)
beta = sp.Symbol("beta", positive=True)
mu = alpha / M                     # boson mass
rc = M / alpha**2                  # cloud radius

# eqn:T_tidal (as printed, both forms)
T_tidal = alpha**3 * a**3 * (1 - e**2) ** sp.Rational(3, 2) / (Ms * M)
T_tidal_2 = alpha**3 * a**3 * (1 - e**2) ** sp.Rational(3, 2) / (q * (1 + X_) * M**2)
ck.sym("eqn:T_tidal: second form follows from M_* = q(1+X)M", T_tidal.subs(Ms, q * (1 + X_) * M), T_tidal_2)


def paper_L(l):
    """(Lx, Ly, Lz) from eqn:Lz-matrix-elements / eqn:Lxy-matrix-elements (basis m = l..-l)."""
    ms = list(range(l, -l - 1, -1))
    n = len(ms)
    Lz = sp.Matrix(n, n, lambda i, j: ms[i] if i == j else 0)
    Lp = sp.Matrix(n, n, lambda i, j: sp.sqrt(l * (l + 1) - ms[j] * (ms[j] + 1)) if ms[i] == ms[j] + 1 else 0)
    Lm = sp.Matrix(n, n, lambda i, j: sp.sqrt(l * (l + 1) - ms[j] * (ms[j] - 1)) if ms[i] == ms[j] - 1 else 0)
    return (Lp + Lm) / 2, (Lp - Lm) / (2 * sp.I), Lz


# ===========================================================================
# 1. eqn:Vbar-L* by explicit integration
# ===========================================================================
nh = unit_vec()
L_hat = sp.Matrix([sp.sin(beta), 0, sp.cos(beta)])          # eqn:axes
f_ang = sp.expand(3 * nh.dot(L_hat) ** 2 - 1)               # 3 (r.L)^2 - 1
K = Ms * mu / (4 * a**3 * (1 - e**2) ** sp.Rational(3, 2))  # eqn:Vbar-quad prefactor

# Sec. 2.3: r^2 P_2(r.L_*) is the m'=0 component of a rank-2 spherical tensor about L_*-hat:
# P_2(r.L) = (4 pi/5) sum_q conj(Y_2q(L_*-hat)) Y_2q(r-hat)  (addition theorem; BH-frame components)
P2_rL = sp.expand(sp.legendre(2, nh.dot(L_hat)))
addition = sum(sp.conjugate(ylm_cart(2, qq, sp.sin(beta), 0, sp.cos(beta))) * ylm(2, qq) for qq in range(-2, 3))
ck.sym("Sec. 2.3: P_2(r.L_*) = (4pi/5) sum_q Y*_2q(L_*) Y_2q(r) (rank-2 tensor, m'=0 about L_*)",
       weier(reduce_s(P2_rL - 4 * sp.pi / 5 * sp.expand(addition)), beta), 0)

Asym, Csym = sp.symbols("A_T C_fit")
results = {}
Vbar_store = {}
for (n, l) in [(2, 1), (3, 2), (3, 1), (4, 1), (4, 2), (4, 3)]:
    r2 = qm.radial_moment(n, l, n, l, 2, rc)                      # <r^2> (exact integral)
    ang = multiplet_matrix(l, f_ang)                              # exact angular integrals, any beta
    VT = sp.simplify(K * r2 * T_tidal) * ang                      # Vbar * T_tidal (dimensionless)
    Vbar_store[(n, l)] = VT
    Lx, Ly, Lz = paper_L(l)
    Lzp = sp.cos(beta) * Lz + sp.sin(beta) * Lx                   # L_z' = L.z'
    if MUTATE and (n, l) == (2, 1):
        Lzp = sp.cos(beta) * Lz - sp.sin(beta) * Lx               # wrong axis: must leave no solution
    resid = weier(VT - (Asym * sp.eye(2 * l + 1) - Csym * Lzp**2), beta)
    eqs = []
    for el in resid:
        poly = sp.Poly(el, *sorted(el.free_symbols - {Asym, Csym}, key=str)) if el.free_symbols - {Asym, Csym} else None
        eqs.extend(poly.coeffs() if poly is not None else [el])
    sol = sp.solve([sp.expand(x) for x in eqs if x != 0], [Asym, Csym], dict=True)
    ok = len(sol) == 1
    ck.true(f"eqn:Vbar-L*, (n,l)=({n},{l}): explicit <lm|Vbar|lm'> (any beta) = A - (C/T_tidal) L_z'^2 "
            f"has a solution (A, C)", ok, note=(f"A T_tidal = {sol[0][Asym]}, C = {sol[0][Csym]}" if ok else "no solution"))
    nosol = sp.Symbol("NO_SOLUTION")       # makes every downstream comparison FAIL (never NaN)
    results[(n, l)] = (sol[0][Asym], sol[0][Csym], r2) if ok else (nosol, nosol, r2)

# eqn:tidal-coefficients: C = 9 for both |211> and |322>
C_paper = {(2, 1): sp.Integer(9), (3, 2): sp.Integer(9)}
if MUTATE:
    C_paper[(3, 2)] = sp.Integer(12)
for nl, Cp in C_paper.items():
    ck.sym(f"eqn:tidal-coefficients: C = 9 for (n,l)={nl} (explicit integration)", results[nl][1], Cp)
ck.sym("A = 6/T_tidal for (2,1) and 18/T_tidal for (3,2) (irrelevant multiple of the identity)",
       sp.Matrix([results[(2, 1)][0], results[(3, 2)][0]]), sp.Matrix([6, 18]))
ck.sym("<r^2>: 30 r_c^2 for (2,1), 126 r_c^2 for (3,2) (hydrogenic radial integrals)",
       sp.Matrix([results[(2, 1)][2], results[(3, 2)][2]]), sp.Matrix([30 * rc**2, 126 * rc**2]))

# Wigner-Eckart ingredients and the general C(n, l)
nn, ll, mm = sp.symbols("n l m", positive=True)
r2_gen = nn**2 * (5 * nn**2 + 1 - 3 * ll * (ll + 1)) / 2              # <r^2>/r_c^2
ok_r2 = all(is_zero(qm.radial_moment(n, l, n, l, 2) - r2_gen.subs({nn: n, ll: l}))
            for n in range(1, 8) for l in range(n))
ck.true("<r^2>_{nl} = n^2 [5n^2 + 1 - 3l(l+1)] r_c^2/2 (explicit integrals, all n <= 7)", ok_r2)
P2_gen = (ll * (ll + 1) - 3 * mm**2) / ((2 * ll - 1) * (2 * ll + 3))   # <lm|P_2(cos th)|lm>
ok_p2 = all(is_zero(matrix_element(l, m, sp.expand((3 * X**2 - 1) / 2), l, m) - P2_gen.subs({ll: l, mm: m}))
            for l in range(1, 7) for m in range(-l, l + 1))
ck.true("<lm|P_2(cos th)|lm> = [l(l+1) - 3m^2]/[(2l-1)(2l+3)] (explicit integrals, l <= 6)", ok_p2)
for l in range(1, 5):
    Lx, Ly, Lz = paper_L(l)
    ck.sym(f"L^2 = l(l+1) on the l={l} multiplet (so a quadratic polynomial in L_z' is the general form)",
           Lx**2 + Ly**2 + Lz**2, l * (l + 1) * sp.eye(2 * l + 1))
# Vbar T_tidal = (<r^2>/(4 r_c^2)) * 2 <P_2>  ->  diagonal at beta = 0 = A' - C m^2
VT_gen = r2_gen / 4 * 2 * P2_gen
C_gen = -sp.diff(VT_gen, mm, 2) / 2
A_gen = VT_gen.subs(mm, 0)
ck.sym("general C(n,l) = 3 n^2 [5n^2 + 1 - 3l(l+1)] / [4 (2l-1)(2l+3)]",
       C_gen, 3 * nn**2 * (5 * nn**2 + 1 - 3 * ll * (ll + 1)) / (4 * (2 * ll - 1) * (2 * ll + 3)))
ck.sym("general A(n,l) T_tidal = C(n,l) l(l+1)/3", A_gen, C_gen * ll * (ll + 1) / 3)
for (n, l), (A_, C_, _) in results.items():
    ck.sym(f"general C(n,l), A(n,l) reproduce explicit integration at (n,l)=({n},{l})",
           sp.Matrix([C_, A_]), sp.Matrix([C_gen.subs({nn: n, ll: l}), A_gen.subs({nn: n, ll: l})]))
C_circ = sp.factor(C_gen.subs(ll, nn - 1))
ck.sym("l = n-1 states (|211>, |322>, |433>, ...): C = 3 n^2 (n+1)/(4(2n-3))", C_circ,
       3 * nn**2 * (nn + 1) / (4 * (2 * nn - 3)))
ck.sym("C(n,n-1) for n = 2,3,4,5 = 9, 9, 12, 225/14  -> C = 9 for |211>, |322> is a coincidence",
       sp.Matrix([C_circ.subs(nn, k) for k in (2, 3, 4, 5)]), sp.Matrix([9, 9, 12, sp.Rational(225, 14)]))

# ===========================================================================
# 2. eqn:Vb1a-Vb2a, C_1, C_2 and eqn:tidal-coefficients
# ===========================================================================
table = {1: (9 / sp.sqrt(2), sp.Rational(9, 2), 9), 2: (sp.Integer(27), 27 / sp.sqrt(6), 9)}   # eqn:tidal-coefficients
if MUTATE:
    table[2] = (sp.Integer(27), 27 / sp.sqrt(3), 9)
for (n, l) in [(2, 1), (3, 2)]:
    VT = Vbar_store[(n, l)]
    C1p, C2p, _ = table[l]
    # basis m = l, l-1, ...: row/col index i <-> m = l - i;  a = index 0, b_i = index i
    ck.sym(f"eqn:Vb1a-Vb2a, |{n}{l}{l}>: Vbar_b1a = -(C_1/T_tidal) sin b cos b with C_1 from the table",
           weier(VT[1, 0] + C1p * sp.sin(beta) * sp.cos(beta), beta), 0)
    ck.sym(f"eqn:Vb1a-Vb2a, |{n}{l}{l}>: Vbar_b2a = -(C_2/T_tidal) sin^2 b with C_2 from the table",
           weier(VT[2, 0] + C2p * sp.sin(beta) ** 2, beta), 0)
    if 2 * l + 1 > 3:
        ck.sym(f"|{n}{l}{l}>: Vbar_{{b_i a}} = 0 for i >= 3 (explicit integration)",
               weier(sp.Matrix(VT[3:, 0]), beta), sp.zeros(2 * l - 2, 1))
VT43 = Vbar_store[(4, 3)]
ck.sym("|433>: Vbar_{b_i a} = 0 for i = 3..6 (explicit integration)", weier(sp.Matrix(VT43[3:, 0]), beta), sp.zeros(4, 1))
# general-l formulas: C_1 = C (2l-1) sqrt(l/2), C_2 = C sqrt((2l-1) l)/2
Cs = sp.Symbol("C", positive=True)
C1_formula = lambda l: Cs * (2 * l - 1) * sp.sqrt(sp.Rational(l, 2))
C2_formula = lambda l: Cs * sp.sqrt((2 * l - 1) * l) / 2
for l in range(1, 7):
    Lx, Ly, Lz = paper_L(l)
    Lzp2 = (sp.cos(beta) * Lz + sp.sin(beta) * Lx) ** 2
    ok = (weier(-Cs * Lzp2[1, 0] + C1_formula(l) * sp.sin(beta) * sp.cos(beta), beta) == 0
          and weier(-Cs * Lzp2[2, 0] + C2_formula(l) * sp.sin(beta) ** 2, beta) == 0
          and all(weier(Lzp2[i, 0], beta) == 0 for i in range(3, 2 * l + 1)))
    ck.true(f"l={l}: -(C/T)(L_z'^2)_(b_i a) = -(C_1/T) sb cb, -(C_2/T) sb^2, 0 (i>=3) with the general-l C_1, C_2", ok)
# symbolic l: (L_x)_{b1 a} = sqrt(2l)/2, (L_z L_x + L_x L_z)_{b1 a} = (2l-1)(L_x)_{b1a}, (L_x^2)_{b2 a} = (L_-)_{b2 b1}(L_-)_{b1 a}/4
lsym = sp.Symbol("l", positive=True)
Lm_b1a = sp.sqrt(lsym * (lsym + 1) - lsym * (lsym - 1))               # eqn:Lxy with m_b = l, lower sign
Lm_b2b1 = sp.sqrt(lsym * (lsym + 1) - (lsym - 1) * (lsym - 2))
ck.sym("symbolic l: (L_z'^2)_{b1 a} = (2l-1)(L_x)_{b1a} sin b cos b = (2l-1) sqrt(l/2) sin b cos b",
       (2 * lsym - 1) * Lm_b1a / 2, (2 * lsym - 1) * sp.sqrt(lsym / 2))
ck.sym("symbolic l: (L_z'^2)_{b2 a} = (L_x^2)_{b2a} sin^2 b = sqrt((2l-1)l)/2 sin^2 b",
       Lm_b2b1 * Lm_b1a / 4, sp.sqrt((2 * lsym - 1) * lsym) / 2)
for l in (1, 2):
    ck.sym(f"eqn:tidal-coefficients l={l}: (C_1, C_2) = general-l formulas with C = 9",
           sp.Matrix([C1_formula(l), C2_formula(l)]).subs(Cs, 9), sp.Matrix(table[l][:2]))

# ===========================================================================
# 3. T_tidal: units and the nodal-precession interpretation
# ===========================================================================
T_fid = T_tidal_2.subs({e: 0, q: 1, X_: 0, alpha: sp.Rational(1, 5), a: 1000 * M}) / M   # in units of M
ck.val("eqn:T_tidal prefactor 1.25e-5 yr (M = 10 M_sun, a = 1e3 M, alpha = 0.2)",
       units.M_to_years(T_fid), "1.25e-5" if not MUTATE else "1.26e-5")
m10, A3, al = sp.symbols("m10 Ahat alphahat", positive=True)     # M/10Msun, (a/M)/1e3, alpha/0.2
T_scal = T_tidal_2.subs({a: 1000 * A3 * M, alpha: al / 5}) / M
ratio = sp.simplify(T_scal / ((1 - e**2) ** sp.Rational(3, 2) / (q * (1 + X_)) * A3**3 * al**3))
ck.true("eqn:T_tidal scalings (1-e^2)^{3/2}/(q(1+X)) (a/M/1e3)^3 (alpha/0.2)^3 exact (ratio constant)",
        ratio.free_symbols == set(), note=f"T_tidal = {ratio} M x scalings; x M/(10 Msun) from t = (T/M) G M/c^3")

# paper's order-of-magnitude form: (M/M_*)(a/r_c)^3 sqrt(r_c^3/M)
ck.sym("T_tidal(e=0) = (M/M_*)(a/r_c)^3 sqrt(r_c^3/M) exactly (Sec. 2.3)",
       T_tidal.subs(e, 0), (M / Ms) * (a / rc) ** 3 * sp.sqrt(rc**3 / M))
# classical nodal precession of a circular test ring of radius r, inclination i to L_*
rr, inc, psi = sp.symbols("r i psi", positive=True)
xyz = sp.Matrix(sp.symbols("x y z", real=True))
Lz_hat = sp.Matrix([0, 0, 1])
Phi = Ms / (4 * a**3 * (1 - e**2) ** sp.Rational(3, 2)) * (3 * xyz.dot(Lz_hat) ** 2 - xyz.dot(xyz))   # Vbar/mu
force = -sp.Matrix([sp.diff(Phi, c) for c in xyz])
nring = sp.Matrix([sp.sin(inc), 0, sp.cos(inc)])
Pr, Qr = sp.Matrix([sp.cos(inc), 0, -sp.sin(inc)]), sp.Matrix([0, 1, 0])
pos = rr * (Pr * sp.cos(psi) + Qr * sp.sin(psi))
torque = (pos.cross(force.subs(dict(zip(xyz, pos))))).applyfunc(
    lambda u: sp.integrate(sp.expand(u), (psi, 0, 2 * sp.pi)) / (2 * sp.pi))
hring = sp.sqrt(M * rr)                      # specific angular momentum of a circular Keplerian ring
wsym = sp.Symbol("w")
sol = sp.solve(list((wsym * Lz_hat).cross(hring * nring) - torque), wsym, dict=True)
w_prec = sp.simplify(sol[0][wsym])
ck.sym("ring torque = Omega_p x h n with Omega_p = -(3/4)(M_*/M)(r/a)^3 sqrt(M/r^3) cos i/(1-e^2)^{3/2} L_*-hat",
       w_prec, -sp.Rational(3, 4) * (Ms / M) * (rr / a) ** 3 * sp.sqrt(M / rr**3) * sp.cos(inc) / (1 - e**2) ** sp.Rational(3, 2))
ck.sym("exact O(1) factor: at r = r_c, |Omega_p| T_tidal = (3/4)|cos i|, i.e. 1/|Omega_p| = 4 T_tidal/(3 cos i)",
       w_prec.subs(rr, rc) * T_tidal, -sp.Rational(3, 4) * sp.cos(inc))
# correspondence principle: for |n, l=n-1, m=l>, -C L_z'^2/T_tidal precesses l at 2 C l cos(beta)/T_tidal;
# classical ring at r = n^2 r_c precesses at (3/4) n^3 cos i / T_tidal
ck.sym("large-n limit: 2 C(n,n-1)(n-1) / n^3 -> 3/4 (quantum precession = classical ring at r = n^2 r_c)",
       sp.limit(2 * C_circ * (nn - 1) / nn**3, nn, sp.oo), sp.Rational(3, 4))
ck.sym("classical ring at r = n^2 r_c: |Omega_p| T_tidal = (3/4) n^3 cos i",
       -w_prec.subs(rr, nn**2 * rc) * T_tidal, sp.Rational(3, 4) * nn**3 * sp.cos(inc))

# ===========================================================================
# 4. eqn:hyperfine
# ===========================================================================
r, th, aK = sp.symbols("r theta a_K", positive=True)       # Boyer-Lindquist; a_K = S/M
Sig = r**2 + aK**2 * sp.cos(th) ** 2
Del = r**2 - 2 * M * r + aK**2
g_tt = -(1 - 2 * M * r / Sig)
g_tph = -2 * M * aK * r * sp.sin(th) ** 2 / Sig
g_phph = (r**2 + aK**2 + 2 * M * aK**2 * r * sp.sin(th) ** 2 / Sig) * sp.sin(th) ** 2
blk = sp.Matrix([[g_tt, g_tph], [g_tph, g_phph]]).inv()
omega_fd = -g_tph / g_phph
ck.sym("Kerr: g^{t phi}/g^{tt} = -g_{t phi}/g_{phi phi} = frame-dragging omega (dE/dL_z of a test particle)",
       sp.simplify(blk[0, 1] / blk[0, 0] - omega_fd), 0)
u = sp.Symbol("u", positive=True)                         # u = 1/r
lead = sp.series(sp.simplify(omega_fd.subs(r, 1 / u)), u, 0, 4).removeO()
ck.sym("Kerr: omega = 2 M a/r^3 + O(r^-4) = 2 S/r^3  =>  H_lt = 2 S.L/r^3 (eqn:hyperfine)",
       lead, 2 * M * aK * u**3)
ok_rm3 = all(is_zero(qm.radial_moment(n, l, n, l, -3) - 1 / (n**3 * l * (l + sp.Rational(1, 2)) * (l + 1)))
             for n in range(2, 7) for l in range(1, n))
ck.true("<r^-3>_{nl} = 1/(n^3 l(l+1/2)(l+1) r_c^3) (explicit integrals, n <= 6)", ok_rm3)
nS, lS, mS = sp.symbols("n l m", positive=True)
rm3 = 1 / (nS**3 * lS * (lS + sp.Rational(1, 2)) * (lS + 1) * rc**3)
H_lt_expect = 2 * at * M**2 * mS * rm3                    # <nlm| 2 S L_z / r^3 |nlm>, S = atilde M^2 z-hat
H_lt_paper = mu * 2 * at * mS * alpha**5 / (nS**3 * lS * (lS + sp.Rational(1, 2)) * (lS + 1))   # eqn:hyperfine
if MUTATE:
    H_lt_paper = mu * 2 * at * mS * alpha**5 / (nS**3 * lS * (lS + 1) ** 2)
ck.sym("eqn:hyperfine: <nlm|2S.L/r^3|nlm> = mu 2 atilde m alpha^5/(n^3 l(l+1/2)(l+1))", H_lt_expect, H_lt_paper)
mu_s = sp.Symbol("mu", positive=True)


def E_nlm(n, l, m):
    """eqn:E_nlm (as printed)."""
    return mu_s * (1 - alpha**2 / (2 * n**2) - alpha**4 / (8 * n**4)
                   - (3 * n - 2 * l - 1) * alpha**4 / (n**4 * (l + sp.Rational(1, 2)))
                   + 2 * at * m * alpha**5 / (n**3 * l * (l + sp.Rational(1, 2)) * (l + 1)))


ck.sym("eqn:hyperfine reproduces the atilde-dependent (last) term of eqn:E_nlm",
       (E_nlm(nS, lS, mS) - E_nlm(nS, lS, mS).subs(at, 0)).subs(mu_s, mu), H_lt_expect)
for (n, l) in [(2, 1), (3, 2)]:
    Lx, Ly, Lz = paper_L(l)
    # radial part factorises: matrix = 2 S <r^-3> L_z
    H_mat = 2 * at * M**2 * qm.radial_moment(n, l, n, l, -3, rc) * Lz
    T_lt_gen = M * n**3 * l * (l + sp.Rational(1, 2)) * (l + 1) / (2 * at * alpha**6)
    ck.sym(f"({n},{l}) multiplet: H_lt = L_z/T_lt with T_lt = M n^3 l(l+1/2)(l+1)/(2 atilde alpha^6)",
           H_mat, Lz / T_lt_gen)

# ===========================================================================
# 5. eqn:T_lt, eqn:timescales-ratio
# ===========================================================================
T_lt_derived = 1 / (E_nlm(nS, lS, mS) - E_nlm(nS, lS, mS - 1)).subs(mu_s, mu)
ck.sym("eqn:T_lt: 1/(E_nlm - E_nl,m-1) = M n^3 l(l+1/2)(l+1)/(2 atilde alpha^6)",
       T_lt_derived, M * nS**3 * lS * (lS + sp.Rational(1, 2)) * (lS + 1) / (2 * at * alpha**6))
thr = lambda m: 4 * m * alpha / (m**2 + 4 * alpha**2)        # eqn:threshold
T_lt_211 = T_lt_derived.subs({nS: 2, lS: 1, mS: 1}).subs(at, thr(1))
T_lt_322 = T_lt_derived.subs({nS: 3, lS: 2, mS: 2}).subs(at, thr(2))
ck.sym("eqn:T_lt |211> on threshold: 3M(1+4alpha^2)/alpha^7", T_lt_211, 3 * M * (1 + 4 * alpha**2) / alpha**7)
ck.sym("eqn:T_lt |322> on threshold: 405M(1+alpha^2)/(4alpha^7)", T_lt_322,
       405 * M * (1 + alpha**2) / (4 * alpha**7) if not MUTATE else 405 * M * (1 + 4 * alpha**2) / (4 * alpha**7))
for lab, Tl, extra, quoted in [("|211>", T_lt_211, 1 + 4 * alpha**2, "3.66e-7"), ("|322>", T_lt_322, 1 + alpha**2, "1.23e-5")]:
    coeff = sp.simplify(Tl / M * (alpha / sp.Rational(1, 5)) ** 7 / extra)
    ck.true(f"eqn:T_lt {lab}: scaling (M/10Msun)(0.2/alpha)^7 x {extra} exact", coeff.free_symbols == set(),
            note=f"T_lt = {coeff} M x scalings")
    ck.val(f"eqn:T_lt {lab} prefactor [yr]", units.M_to_years(coeff), quoted)
for lab, Tl, extra, quoted in [("|211>", T_lt_211, 1 + 4 * alpha**2, "0.0293"), ("|322>", T_lt_322, 1 + alpha**2, "0.989")]:
    R = Tl / T_tidal_2
    coeff = sp.simplify(R * (1 - e**2) ** sp.Rational(3, 2) / (q * (1 + X_)) * (alpha / sp.Rational(1, 5)) ** 10
                        * (a / M / 1000) ** 3 / extra)
    ck.true(f"eqn:timescales-ratio {lab}: scalings q(1+X)/(1-e^2)^1.5 (0.2/alpha)^10 (1e3 M/a)^3 x {extra} exact",
            coeff.free_symbols == set(), note=f"coefficient = {coeff}")
    ck.val(f"eqn:timescales-ratio {lab} coefficient", coeff, quoted)

# ===========================================================================
# 6. eqn:T_abs, eqn:T-abs-explicit
# ===========================================================================
def Gamma_nlm(n, l, m, E):
    """eqn:Gamma_nlm (as printed), with r_+ = M(1+sqrt(1-a^2)), Omega_+ = a/(2 r_+)."""
    rp = M * (1 + sp.sqrt(1 - at**2))
    Omp = at / (2 * rp)
    g = sp.Mul(*[k**2 * (1 - at**2) + (at * m - 2 * rp * E) ** 2 for k in range(1, l + 1)])
    return (sp.Integer(2) ** (4 * l + 2) * sp.factorial(n + l) / (sp.Integer(n) ** (2 * l + 4) * sp.factorial(n - l - 1))
            * (sp.factorial(l) / (sp.factorial(2 * l) * sp.factorial(2 * l + 1))) ** 2
            * (1 + sp.sqrt(1 - at**2)) * (m * Omp - E) * alpha ** (4 * l + 5) * g)


al_pos = sp.Symbol("alpha", positive=True)


def on_threshold(expr, m_a):
    """Substitute atilde = eqn:threshold (alpha < m_a/2, so sqrt(1-a^2) = (m^2-4alpha^2)/(m^2+4alpha^2))."""
    sq = (m_a**2 - 4 * alpha**2) / (m_a**2 + 4 * alpha**2)
    return sp.simplify(expr.subs(sp.sqrt(1 - at**2), sq).subs(at, thr(m_a)))


ck.sym("threshold check: Gamma_211 = 0 on eqn:threshold (E -> mu)", on_threshold(Gamma_nlm(2, 1, 1, mu), 1), 0)
ck.sym("threshold check: Gamma_322 = 0 on eqn:threshold (E -> mu)", on_threshold(Gamma_nlm(3, 2, 2, mu), 2), 0)
G210 = on_threshold(Gamma_nlm(2, 1, 0, mu), 1)
G321 = on_threshold(Gamma_nlm(3, 2, 1, mu), 2)
T_abs_211 = -1 / G210
T_abs_322 = -1 / G321
ck.true("Gamma_b1 < 0 on threshold (b1 decays), so T_abs = 1/|Gamma_b1| = -1/Gamma_b1",
        all(sp.N(G.subs(alpha, v)) < 0 for G in (G210, G321) for v in (0.05, 0.2, 0.4)), kind="NUM ",
        note="evaluated at alpha = 0.05, 0.2, 0.4; closed forms below are manifestly negative")
ck.sym("eqn:T-abs-explicit |211>: 12 M (1+4alpha^2)/alpha^10", T_abs_211,
       12 * M * (1 + 4 * alpha**2) / alpha**10)
T_abs_322_paper = 5 * 3**11 * M / (2**5 * alpha**14) * (1 + alpha**2) ** 3 / (1 - alpha**2 + alpha**4)
if MUTATE:
    T_abs_322_paper = 5 * 3**11 * M / (2**5 * alpha**14) * (1 + alpha**2) ** 3 / (1 + alpha**2 + alpha**4)
ck.sym("eqn:T-abs-explicit |322>: 5 3^11 M (1+alpha^2)^3/(2^5 alpha^14 (1-alpha^2+alpha^4))", T_abs_322, T_abs_322_paper)
for lab, Ta, extra, p_al, quoted in [("|211>", T_abs_211, 1 + 4 * alpha**2, 10, "1.83e-4"),
                                     ("|322>", T_abs_322, (1 + alpha**2) ** 3 / (1 - alpha**2 + alpha**4), 14, "2.64e2")]:
    coeff = sp.simplify(Ta / M * (alpha / sp.Rational(1, 5)) ** p_al / extra)
    ck.true(f"eqn:T-abs-explicit {lab}: scaling (M/10Msun)(0.2/alpha)^{p_al} x {extra} exact",
            coeff.free_symbols == set(), note=f"T_abs = {coeff} M x scalings")
    ck.val(f"eqn:T-abs-explicit {lab} prefactor [yr]", units.M_to_years(coeff), quoted)
# "States b_i with i >= 2 have a decay timescale of comparable order": Gamma_bi/Gamma_b1 on threshold
ratios = {"211: b2/b1": on_threshold(Gamma_nlm(2, 1, -1, mu), 1) / G210}
for i in (2, 3, 4):
    ratios[f"322: b{i}/b1"] = on_threshold(Gamma_nlm(3, 2, 2 - i, mu), 2) / G321
lims = {k: sp.limit(sp.simplify(v), alpha, 0) for k, v in ratios.items()}
ck.sym("Gamma_{b_i}/Gamma_{b_1} on threshold -> i (i >= 2) as alpha -> 0 (comparable order)",
       sp.Matrix(list(lims.values())), sp.Matrix([2, 2, 3, 4]),
       note="; ".join(f"{k} = {float(sp.N(sp.simplify(v).subs(alpha, sp.Rational(1, 5)))):.3g} at alpha=0.2"
                      for k, v in ratios.items()))

raise SystemExit(ck.summary())
