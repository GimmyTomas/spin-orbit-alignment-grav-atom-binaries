#!/usr/bin/env python3
r"""Leaver's method from first principles (Sec. 2.1, below eqn:Gamma_nlm; Sec. 5.1).

The paper computes the frequencies ``omega_{nlm}`` "numerically using Leaver's
method" without further detail.  This script proves that the recurrences
implemented in :mod:`gravatom.leaver` -- imported from the module, not
re-typed -- follow from the Klein--Gordon equation on the Kerr metric:

 A. ``(Box - mu^2) Phi = 0`` on Kerr separates into the radial and angular
    equations quoted in the module docstring (from the covariant metric);
 B. Leaver's radial series turns the radial equation into the three-term
    recurrence of :func:`gravatom.leaver.radial_recurrence` /
    :func:`radial_constants`, for symbolic ``n``;
 C. Leaver's angular series gives :func:`gravatom.leaver.angular_recurrence`;
 D. the polynomial form of the radial equation used by the direct-integration
    solver (:func:`radial_ode_polynomials`), its exponents at the horizon and
    at infinity, and the matrix elements of ``cos^2(theta)`` used by the
    spectral angular solver;
 E. end-to-end numerical confirmation (mpmath, 40 digits) that the series
    built with the module's recurrences solve the differential equations;
 F. mutation tests: perturbed recurrences are rejected by the same checks.

Units ``G = c = hbar = M = 1``; time dependence ``exp(-i omega t)``.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                    # for checklib
sys.path.insert(0, os.path.dirname(HERE))   # for gravatom

import mpmath as mp  # noqa: E402
import sympy as sp  # noqa: E402

from checklib import qm  # noqa: E402
from checklib.verify import Checker  # noqa: E402
from gravatom import leaver as L  # noqa: E402

ck = Checker("Leaver's method -- derivation of the recurrences from Klein-Gordon on Kerr")

# -----------------------------------------------------------------------------
# A. Separation of the Klein-Gordon equation on Kerr
# -----------------------------------------------------------------------------
t, r, th, ph = sp.symbols("t r theta phi", real=True)
a, w, m, mu, Lam = sp.symbols("a omega m mu Lambda")
Sigma = r**2 + a**2 * sp.cos(th) ** 2
Delta = r**2 - 2 * r + a**2

# Kerr metric in Boyer-Lindquist coordinates (t, r, theta, phi), M = 1
g = sp.zeros(4, 4)
g[0, 0] = -(1 - 2 * r / Sigma)
g[0, 3] = g[3, 0] = -2 * a * r * sp.sin(th) ** 2 / Sigma
g[1, 1] = Sigma / Delta
g[2, 2] = Sigma
g[3, 3] = (r**2 + a**2 + 2 * a**2 * r * sp.sin(th) ** 2 / Sigma) * sp.sin(th) ** 2
ck.sym("Kerr metric: det g = -(Sigma sin(theta))^2", sp.simplify(g.det()), -(Sigma * sp.sin(th)) ** 2)
ginv = sp.simplify(g.inv())
sqrtg = Sigma * sp.sin(th)

Rf, Sf = sp.Function("R")(r), sp.Function("S")(th)
phase = sp.exp(-sp.I * w * t + sp.I * m * ph)
Phi = phase * Sf * Rf
X = [t, r, th, ph]
box = sum(sp.diff(sqrtg * ginv[i, j] * sp.diff(Phi, X[j]), X[i]) for i in range(4) for j in range(4)) / sqrtg

V = w**2 * (r**2 + a**2) ** 2 - 4 * a * m * w * r + a**2 * m**2 - Delta * (mu**2 * r**2 + a**2 * w**2 + Lam)
radial_op = lambda R_: Delta * sp.diff(Delta * sp.diff(R_, r), r) + V * R_                      # = 0
angular_op = lambda S_: (sp.diff(sp.sin(th) * sp.diff(S_, th), th) / sp.sin(th)
                         + (a**2 * (w**2 - mu**2) * sp.cos(th) ** 2 - m**2 / sp.sin(th) ** 2 + Lam) * S_)  # = 0
# difference of the two sides; derivatives of the arbitrary functions R(r), S(theta) -> symbols,
# sin/cos -> polynomial variables with sn^2 + cs^2 = 1, then exact rational reduction
kg_diff = (Sigma * (box - mu**2 * Phi) / phase - (Sf * radial_op(Rf) / Delta + Rf * angular_op(Sf))).doit()
R0, R1, R2, S0, S1, S2, sn, cs = sp.symbols("R0 R1 R2 S0 S1 S2 sn cs")
kg_diff = (kg_diff.subs({sp.Derivative(Rf, (r, 2)): R2, sp.Derivative(Sf, (th, 2)): S2})
           .subs({sp.Derivative(Rf, r): R1, sp.Derivative(Sf, th): S1}).subs({Rf: R0, Sf: S0})
           .subs({sp.sin(th): sn, sp.cos(th): cs}))
kg_num = sp.fraction(sp.cancel(sp.together(kg_diff)))[0]
kg_num = sp.rem(sp.Poly(sp.expand(kg_num), sn), sp.Poly(sn**2 + cs**2 - 1, sn)).as_expr()
ck.sym("Klein-Gordon on Kerr: Sigma (Box - mu^2) Phi = e^{-i w t + i m phi} [S * radial(R)/Delta + R * angular(S)]",
       kg_num, 0, exact_only=True,
       note="radial(R) = Delta (Delta R')' + [w^2 (r^2+a^2)^2 - 4 a m w r + a^2 m^2 - Delta (mu^2 r^2 + a^2 w^2 + Lambda)] R; "
            "angular(S) = (sin S')'/sin + [a^2 (w^2-mu^2) cos^2 - m^2/sin^2 + Lambda] S; arbitrary R(r), S(theta)")
ck.true("mutation: the separation fails if the mass term mu^2 r^2 is dropped from the radial operator",
        sp.rem(sp.Poly(sp.expand(sp.fraction(sp.cancel(sp.together(kg_diff + R0 * S0 * mu**2 * r**2)))[0]), sn),
               sp.Poly(sn**2 + cs**2 - 1, sn)).as_expr() != 0, kind="SYM ")

# -----------------------------------------------------------------------------
# B. Radial three-term recurrence (symbolic n)
# -----------------------------------------------------------------------------
x, n, q, bh = sp.symbols("x n q b_h")       # b_h = sqrt(1 - a^2),  q^2 = mu^2 - omega^2
rp, rm = 1 + bh, 1 - bh
b = rp - rm
sigma = (2 * rp * w - a * m) / b             # 2 r_+ (omega - m Omega_+)/(r_+ - r_-), Omega_+ = a/(2 r_+)
chi = (mu**2 - 2 * w**2) / q


def reduce(expr, extra=1):
    """Exact normal form: impose mu^2 = omega^2 + q^2 and a^2 = 1 - b_h^2, clear 1/q, 1/b_h."""
    e = sp.expand(sp.expand(expr * extra).subs(mu, sp.sqrt(w**2 + q**2)))
    e = sp.expand(e * q**4 * bh**4)
    return sp.expand(sp.rem(sp.Poly(e, a), sp.Poly(a**2 + bh**2 - 1, a)).as_expr())


# r and Delta in terms of x = (r - r_+)/(r - r_-)
r_of_x = (rp - rm * x) / (1 - x)
ck.sym("x = (r - r_+)/(r - r_-):  Delta = b^2 x/(1-x)^2,  Delta d/dr = b x d/dx",
       sp.Matrix([sp.cancel((r_of_x - rp) * (r_of_x - rm) - b**2 * x / (1 - x) ** 2),
                  sp.cancel(b**2 * x / (1 - x) ** 2 / sp.diff(r_of_x, x) - b * x)]), sp.zeros(2, 1))

# one term of Leaver's series, R_n = (r-r_+)^{-i sigma} (r-r_-)^{i sigma + chi - 1} e^{q r} x^n
#                                  = const * x^{n - i sigma} (1-x)^{1-chi} exp(q b/(1-x))
logRn = (n - sp.I * sigma) * sp.log(x) + (1 - chi) * sp.log(1 - x) + q * b / (1 - x)
g1 = sp.diff(logRn, x)                        # R_n'/R_n
# radial(R_n)/R_n with Delta d/dr = b x d/dx:   b^2 x (x R')'/R + V
V_x = (w**2 * (r_of_x**2 + a**2) ** 2 - 4 * a * m * w * r_of_x + a**2 * m**2
       - (b**2 * x / (1 - x) ** 2) * (mu**2 * r_of_x**2 + a**2 * w**2 + Lam))
LR = b**2 * x * (g1 + x * sp.diff(g1, x) + x * g1**2) + V_x


def radial_identity(consts):
    al = L.radial_recurrence(n - 1, consts)[0]
    be = L.radial_recurrence(n, consts)[1]
    ga = L.radial_recurrence(n + 1, consts)[2]
    target = 4 * bh**2 * (al + be * x + ga * x**2) / (1 - x) ** 2
    return reduce(sp.cancel(sp.together((LR - target) * (1 - x) ** 4)))


consts = L.radial_constants(w, q, a, bh, m, Lam, I=sp.I)
ck.sym("radial: radial(R_n)/R_n = 4 (1-a^2) [alpha_{n-1} + beta_n x + gamma_{n+1} x^2]/(1-x)^2  "
       "=> alpha_n a_{n+1} + beta_n a_n + gamma_n a_{n-1} = 0 (gravatom.leaver.radial_recurrence)",
       radial_identity(consts), 0, note="symbolic n, omega, q, a, m, Lambda")
ck.sym("radial: alpha_{n-1} = n (n - 2 i sigma): the series starts at n = 0 (ingoing exponent -i sigma)",
       reduce(L.radial_recurrence(n - 1, consts)[0] - n * (n - 2 * sp.I * sigma)), 0)
c0, c1, c2, c3, c4 = consts
ck.sym("radial: c0 + c1 + c2 = 4 q sqrt(1-a^2)  (=> a_{n+1}/a_n -> 1 -+ sqrt(-4 q b_h/n), depth estimate cf_depth)",
       reduce(c0 + c1 + c2 - 4 * q * bh), 0)

# -----------------------------------------------------------------------------
# C. Angular three-term recurrence (symbolic p)
# -----------------------------------------------------------------------------
u, p, c, km = sp.symbols("u p c k_m")       # k_m = |m|
logSp = c * u + (km / 2) * (sp.log(1 - u) + sp.log(1 + u)) + p * sp.log(1 + u)
s1 = sp.diff(logSp, u)
# angular(S)/S in u = cos(theta):  [(1-u^2) S']'/S + c^2 u^2 - m^2/(1-u^2) + Lambda
LS = (1 - u**2) * (sp.diff(s1, u) + s1**2) - 2 * u * s1 + c**2 * u**2 - km**2 / (1 - u**2) + Lam


def angular_identity(rec):
    al, be, ga = rec(p - 1)[0], rec(p)[1], rec(p + 1)[2]
    return sp.expand(sp.cancel(sp.together((LS + (al + be * (1 + u) + ga * (1 + u) ** 2) / (1 + u)) * (1 - u**2))))


ck.sym("angular: angular(S_p)/S_p = -[alpha_{p-1} + beta_p (1+u) + gamma_{p+1} (1+u)^2]/(1+u)  "
       "=> gravatom.leaver.angular_recurrence",
       angular_identity(lambda pp: L.angular_recurrence(pp, c, km, Lam)), 0,
       note="S_p = e^{c u} (1-u^2)^{|m|/2} (1+u)^p, c^2 = a^2 (omega^2 - mu^2); symbolic p, |m|, c, Lambda")
th_ = sp.Symbol("theta_")
ck.sym("angular: (sin S')'/sin = d/du[(1-u^2) dS/du] for u = cos(theta)",
       sp.simplify((sp.diff(sp.sin(th_) * sp.diff(sp.Function("S")(sp.cos(th_)), th_), th_) / sp.sin(th_)).doit()
                   - (sp.diff((1 - u**2) * sp.diff(sp.Function("S")(u), u), u)).subs(u, sp.cos(th_)).doit()), 0)
ck.sym("angular: at c = 0 the inverted continued fraction is l(l+1) - Lambda",
       sp.Matrix([L.angular_recurrence(l_ - abs(m_), 0, abs(m_), Lam)[1] - (l_ * (l_ + 1) - Lam)
                  for l_ in range(0, 5) for m_ in range(-l_, l_ + 1)]), sp.zeros(25, 1))

# -----------------------------------------------------------------------------
# D. Ingredients of the direct-integration solver
# -----------------------------------------------------------------------------
yf = sp.Function("y")(r)
P2, P1, P0 = [sum(cf * r**k for k, cf in enumerate(P)) for P in L.radial_ode_polynomials(w, mu, a, m, Lam, q)]
ck.sym("direct solver: P2 y'' + P1 y' + P0 y = e^{-q r} radial(e^{q r} y)  (gravatom.leaver.radial_ode_polynomials)",
       sp.expand(P2 * sp.diff(yf, r, 2) + P1 * sp.diff(yf, r) + P0 * yf),
       sp.expand(sp.simplify(sp.exp(-q * r) * radial_op(sp.exp(q * r) * yf))))
P0c = sp.Poly(sp.expand(P0), r).all_coeffs()[::-1]
P1c = sp.Poly(sp.expand(P1), r).all_coeffs()[::-1]
ck.sym("direct solver: r^4 coefficient of P0 is omega^2 - mu^2 + q^2 (= 0 on the branch q^2 = mu^2 - omega^2)",
       P0c[4], w**2 - mu**2 + q**2)
ck.sym("direct solver: exponent at infinity s = -P0[3]/P1[4] = chi - 1, chi = (mu^2 - 2 omega^2)/q",
       reduce(-P0c[3] / P1c[4] - (chi - 1)), 0)
# indicial equation at the horizon: A2 rho (rho - 1) + B1 rho + C0 = 0 with rho = -+ i sigma
tt = sp.Symbol("tt")
A2 = sp.Poly(sp.expand(P2.subs(r, rp + tt)), tt).coeff_monomial(tt**2)
B1 = sp.Poly(sp.expand(P1.subs(r, rp + tt)), tt).coeff_monomial(tt)
C0 = sp.expand(P0.subs(r, rp))
for sgn, name in ((-1, "ingoing"), (+1, "outgoing")):
    rho = sgn * sp.I * sigma
    ck.sym(f"direct solver: horizon exponent rho = {'-' if sgn < 0 else '+'}i sigma ({name}) solves the indicial equation",
           reduce(A2 * rho * (rho - 1) + B1 * rho + C0), 0)
# ingoing <=> regular in ingoing Kerr coordinates: R ~ exp(-i (omega - m Omega_+) r_*),
# r_* ~ [2 r_+/(r_+ - r_-)] ln(r - r_+)  (d r_*/dr = (r^2 + a^2)/Delta)
ck.sym("horizon: residue of (r^2+a^2)/Delta at r_+ is 2 r_+/(r_+ - r_-), so sigma = (omega - m Omega_+) * residue",
       sp.Matrix([reduce((rp**2 + a**2) / (rp - rm) - 2 * rp / b),
                  reduce(sigma - (w - m * a / (2 * rp)) * 2 * rp / b, extra=rp)]), sp.zeros(2, 1))

# matrix elements of cos^2(theta) used by the spectral angular solver
theta, phi = sp.symbols("theta phi", real=True)
ok = True
for l_, m_ in [(1, 1), (1, 0), (2, 1), (2, -2), (3, 0), (3, 2)]:
    dia, off2 = L.spheroidal_matrix_elements(l_, m_)
    d_exact = qm.angular_element(l_, m_, sp.cos(theta) ** 2, l_, m_, theta, phi)
    o_exact = qm.angular_element(l_ + 2, m_, sp.cos(theta) ** 2, l_, m_, theta, phi)
    ok = ok and sp.simplify(d_exact - sp.Rational(dia.numerator, dia.denominator)) == 0
    ok = ok and sp.simplify(o_exact**2 - sp.Rational(off2.numerator, off2.denominator)) == 0
ck.true("spectral angular solver: <l m|cos^2|l m> and <l+2,m|cos^2|l m>^2 equal the explicit integrals "
        "for (l,m) = (1,1),(1,0),(2,1),(2,-2),(3,0),(3,2)", ok)

# -----------------------------------------------------------------------------
# E. End-to-end numerics: the series built with the module's recurrences solve the ODEs
# -----------------------------------------------------------------------------
mp.mp.dps = 40
om = mp.mpc("0.31", "0.02")                  # arbitrary complex frequency (not an eigenvalue)
mu_, a_, m_, Lam_ = mp.mpf("0.37"), mp.mpf("0.83"), 2, mp.mpc("6.2", "-0.4")
bh_ = mp.sqrt(1 - a_**2)
q_ = -mp.sqrt(mu_**2 - om**2)
cons = L.radial_constants(om, q_, a_, bh_, m_, Lam_, I=mp.j)
an = [mp.mpf(1)]
an.append(-L.radial_recurrence(0, cons)[1] / L.radial_recurrence(0, cons)[0] * an[0])
for k in range(1, 400):
    al, be, ga = L.radial_recurrence(k, cons)
    an.append(-(be * an[k] + ga * an[k - 1]) / al)
rp_, rm_ = 1 + bh_, 1 - bh_
sig_ = (2 * rp_ * om - a_ * m_) / (rp_ - rm_)
chi_ = (mu_**2 - 2 * om**2) / q_


def R_series(rr):
    xx = (rr - rp_) / (rr - rm_)
    return ((rr - rp_) ** (-mp.j * sig_) * (rr - rm_) ** (mp.j * sig_ + chi_ - 1) * mp.exp(q_ * rr)
            * mp.fsum(an[k] * xx**k for k in range(len(an))))


def radial_residual(rr):
    D_ = lambda s: s**2 - 2 * s + a_**2
    V_ = (om**2 * (rr**2 + a_**2) ** 2 - 4 * a_ * m_ * om * rr + a_**2 * m_**2
          - D_(rr) * (mu_**2 * rr**2 + a_**2 * om**2 + Lam_))
    kin = D_(rr) * mp.diff(lambda s: D_(s) * mp.diff(R_series, s), rr)
    return abs(kin + V_ * R_series(rr)) / (abs(kin) + abs(V_ * R_series(rr)))


with mp.workdps(60):
    res = max(radial_residual(rp_ + d) for d in (mp.mpf("0.05"), mp.mpf("0.2"), mp.mpf("0.5")))
ck.num("numeric: Leaver radial series (forward recurrence, 400 terms) solves the radial ODE at r - r_+ = 0.05, 0.2, 0.5",
       res, 0, atol=1e-25, note="relative residual, generic complex omega and Lambda")

c_ = mp.mpc("0.3", "0.45")
ap = [mp.mpf(1)]
ap.append(-L.angular_recurrence(0, c_, abs(m_), Lam_)[1] / L.angular_recurrence(0, c_, abs(m_), Lam_)[0])
for k in range(1, 200):
    al, be, ga = L.angular_recurrence(k, c_, abs(m_), Lam_)
    ap.append(-(be * ap[k] + ga * ap[k - 1]) / al)
S_series = lambda uu: mp.exp(c_ * uu) * (1 - uu**2) ** (mp.mpf(abs(m_)) / 2) * mp.fsum(
    ap[k] * (1 + uu) ** k for k in range(len(ap)))


def angular_residual(uu):
    kin = mp.diff(lambda s: (1 - s**2) * mp.diff(S_series, s), uu)
    pot = (c_**2 * uu**2 - m_**2 / (1 - uu**2) + Lam_) * S_series(uu)
    return abs(kin + pot) / (abs(kin) + abs(pot))


with mp.workdps(60):
    res = max(angular_residual(mp.mpf(v)) for v in ("-0.8", "-0.3", "0.1"))
ck.num("numeric: Leaver angular series (forward recurrence, 200 terms) solves the angular ODE at u = -0.8, -0.3, 0.1",
       res, 0, atol=1e-25, note="relative residual, generic complex c and Lambda")

# -----------------------------------------------------------------------------
# F. Mutation tests: the identities above are sensitive to every coefficient
# -----------------------------------------------------------------------------
mutations = 0
for k in range(5):
    for delta in (sp.Rational(1, 7), sp.I * w / 3):
        mutated = list(consts)
        mutated[k] = mutated[k] + delta
        mutations += radial_identity(tuple(mutated)) != 0
ck.true("mutation: perturbing any of c0..c4 (by 1/7 or by i omega/3) breaks the radial identity (10/10 rejected)",
        mutations == 10, kind="SYM ")
bad = lambda pp: tuple(v + (pp if i == 1 else 0) * sp.Rational(1, 5) for i, v in
                       enumerate(L.angular_recurrence(pp, c, km, Lam)))
ck.true("mutation: beta_p -> beta_p + p/5 breaks the angular identity",
        angular_identity(bad) != 0, kind="SYM ")
ck.true("mutation: flipping the sign of q (growing solution at infinity) breaks the radial identity",
        radial_identity(L.radial_constants(w, -q, a, bh, m, Lam, I=sp.I)) != 0, kind="SYM ")

raise SystemExit(ck.summary())
