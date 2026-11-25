#!/usr/bin/env python3
"""Sec. 2.2 (sec:tidal-perturbation): multipole expansion and orbit average.

Verified from first principles:

* eqn:V -- expansion in r/R_*: the monopole is r-independent (a global energy
  shift), the dipole cancels the indirect potential exactly, the quadrupole is
  as printed (Sec. 2.2); the octupole has no matrix elements inside an (n, l)
  multiplet (parity), so "higher multipoles" start at the hexadecapole;
* the orbital period T (Sec. 2.2) from the Kepler problem, via the eccentric
  anomaly;
* eqn:Vbar-quad -- the orbit average of R_i R_j / R^5 over a Keplerian ellipse
  of arbitrary eccentricity, orientation and apsidal angle (time average done
  in the true anomaly, cross-checked numerically in the mean anomaly);
  independence of the apsidal line; invariance under L_* -> -L_* (reversed
  orbit); the averaged potential; r.L_* = cos b cos th + sin b sin th cos ph;
* hydrogenic radial functions (Bohr radius r_c = M/alpha^2) solve the radial
  Schroedinger equation; the cloud size <a|1/r|a>^-1 = n_a^2 r_c;
* eqn:a-hyperfine -- the hyperfine resonance 2 pi/T = E_211 - E_210 on the
  threshold, its scalings and the prefactor 3.8e3;
* the selection-rule statements of the text (states quadrupole-coupled to
  |211> outside its multiplet have n >= 3; |322> couples to |300>).

Run:  python symbolic/check_tidal_perturbation.py   [--mutate]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import mpmath as mp
import sympy as sp

from checklib.verify import Checker, is_zero
from checklib import qm
from sphere_sec2 import S, X, Z, unit_vec, ylm, matrix_element, multiplet_matrix, weier

MUTATE = "--mutate" in sys.argv
ck = Checker("Sec. 2.2 -- orbit-averaged tidal perturbation (eqn:V ... eqn:Vbar-quad)"
             + ("   [MUTATION RUN]" if MUTATE else ""))

M, Mc, Ms, mu, q, a, e, alpha, X_ = sp.symbols("M M_c M_* mu q a e alpha X", positive=True)
f, h, E_ = sp.symbols("f h E", positive=True)
lam = sp.Symbol("lambda", positive=True)
beta = sp.Symbol("beta", positive=True)

# ===========================================================================
# 1. eqn:V -- multipole expansion
# ===========================================================================
rv = sp.Matrix(sp.symbols("x y z", real=True))
Rv = sp.Matrix(sp.symbols("X_* Y_* Z_*", real=True))
Rn = sp.sqrt(Rv.dot(Rv))
rn = sp.sqrt(rv.dot(rv))
# eqn:V with r -> lambda r
V_l = -Ms * mu / sp.sqrt((lam * rv - Rv).dot(lam * rv - Rv)) + Ms * mu / Rn**3 * Rv.dot(lam * rv)
ser = sp.series(V_l, lam, 0, 4).removeO()
V0, V1, V2, V3 = [sp.simplify(ser.coeff(lam, k)) for k in range(4)]
ck.sym("eqn:V monopole = -M_* mu/R_* (r-independent: global energy shift, grad_r = 0)",
       sp.Matrix([V0 + Ms * mu / Rn] + [sp.diff(V0, c) for c in rv]), sp.zeros(4, 1))
ck.sym("eqn:V dipole of -M_* mu/|r-R_*| cancels the indirect potential exactly", V1, 0)
# quadrupole as printed (Sec. 2.2): -M_* mu/(2 R^3) (3 (R-hat.r)^2 - r^2)
V2_paper = -Ms * mu / (2 * Rn**3) * (3 * (Rv.dot(rv) / Rn) ** 2 - rv.dot(rv))
if MUTATE:
    V2_paper = -Ms * mu / (4 * Rn**3) * (3 * (Rv.dot(rv) / Rn) ** 2 - rv.dot(rv))
ck.sym("eqn:V quadrupole: -M_* mu/(2R^3) (3 (R-hat.r)^2 - r^2)", V2, V2_paper,
       ranges={s: (-1, 1) for s in list(rv) + list(Rv)})
# octupole: -M_* mu r^3 P_3(cos gamma)/R^4
cg = Rv.dot(rv) / (Rn * rn)
ck.sym("eqn:V octupole = -M_* mu r^3 P_3(r-hat.R-hat)/R^4 (next order, suppressed by r/R)",
       V3, -Ms * mu * rn**3 * sp.legendre(3, cg) / Rn**4, ranges={s: (-1, 1) for s in list(rv) + list(Rv)})

# matrix elements of P_k(r-hat.R-hat) inside one multiplet, for a generic R-hat
nh = unit_vec()
th_R, ph_R = sp.symbols("Theta_R Phi_R", real=True)
R_hat = sp.Matrix([sp.sin(th_R) * sp.cos(ph_R), sp.sin(th_R) * sp.sin(ph_R), sp.cos(th_R)])
cosg = sp.expand(nh.dot(R_hat))
for l in (1, 2):
    for k in (3, 4):
        Mk = multiplet_matrix(l, sp.expand(sp.legendre(k, cosg)))
        vanishes = all(sp.simplify(v) == 0 for v in Mk)
        expect = (k % 2 == 1) or (k > 2 * l)     # parity or triangle rule
        ck.true(f"(n,l={l}) multiplet: <l m|P_{k}(r.R)|l m'> {'= 0' if expect else '!= 0'} "
                f"({'parity' if k % 2 else ('triangle rule' if k > 2 * l else 'survives')})",
                vanishes == expect)

# ===========================================================================
# 2. Kepler orbit: h^2 = Mtot p, period T
# ===========================================================================
Mtot = (1 + q) * (M + Mc)          # M + M_c + M_*,  M_* = q (M + M_c)
p = a * (1 - e**2)
r_f = p / (1 + e * sp.cos(f))
rdot = sp.diff(r_f, f) * h / r_f**2
rddot = sp.diff(rdot, f) * h / r_f**2
h2 = sp.solve(sp.Eq(sp.simplify((rddot - h**2 / r_f**3 + Mtot / r_f**2) * r_f**2), 0), h**2)
ck.true("relative orbit: r'' - r f'^2 = -Mtot/r^2 for all f iff h^2 = Mtot a (1-e^2)",
        len(h2) == 1 and is_zero(h2[0] - Mtot * p))
h_k = sp.sqrt(Mtot * p)

# eccentric anomaly substitution: cos f = (cos E - e)/(1 - e cos E), sin f = sqrt(1-e^2) sin E/(1 - e cos E)
cf = (sp.cos(E_) - e) / (1 - e * sp.cos(E_))
sf = sp.sqrt(1 - e**2) * sp.sin(E_) / (1 - e * sp.cos(E_))
dfdE = sp.sqrt(1 - e**2) / (1 - e * sp.cos(E_))
ck.sym("eccentric anomaly: cos^2 f + sin^2 f = 1", cf**2 + sf**2, 1, ranges={e: (0, 0.9)})
ck.sym("eccentric anomaly: d(cos f)/dE = -sin f df/dE with df/dE = sqrt(1-e^2)/(1-e cos E)",
       sp.diff(cf, E_), -sf * dfdE, ranges={e: (0, 0.9)})
ck.sym("eccentric anomaly: r = a(1-e^2)/(1+e cos f) = a(1 - e cos E)", r_f.subs(sp.cos(f), cf), a * (1 - e * sp.cos(E_)),
       ranges={e: (0, 0.9)})
# T = int dt = int r^2/h df = (1/h) int r(E)^2 (df/dE) dE over one revolution
T_int = sp.integrate(sp.simplify((a * (1 - e * sp.cos(E_))) ** 2 * dfdE / h_k), (E_, 0, 2 * sp.pi))
T_paper = 2 * sp.pi * sp.sqrt(a**3 / ((1 + q) * (M + Mc)))          # Sec. 2.2
ck.sym("orbital period T = 2 pi sqrt(a^3/[(1+q)(M+M_c)]) (Sec. 2.2)", T_int, T_paper, ranges={e: (0, 0.9)})
with mp.workdps(30):
    for ev in ("0.3", "0.8"):
        ev = mp.mpf(ev)
        val = mp.quad(lambda ff: 1 / (1 + ev * mp.cos(ff)) ** 2, [0, mp.pi, 2 * mp.pi])
        ck.num(f"int_0^2pi df/(1+e cos f)^2 = 2 pi/(1-e^2)^(3/2), e={float(ev)} (quadrature)",
               val, 2 * mp.pi / (1 - ev**2) ** 1.5, rtol=1e-25)

# ===========================================================================
# 3. eqn:Vbar-quad -- orbit average over a Keplerian ellipse
# ===========================================================================
om, Om, inc = sp.symbols("omega Omega_n i", real=True)     # apsidal angle, node, inclination
Rz = lambda g: sp.Matrix([[sp.cos(g), -sp.sin(g), 0], [sp.sin(g), sp.cos(g), 0], [0, 0, 1]])
Rx = lambda g: sp.Matrix([[1, 0, 0], [0, sp.cos(g), -sp.sin(g)], [0, sp.sin(g), sp.cos(g)]])
Rorient = Rz(Om) * Rx(inc)
L_hat_orbit = Rorient * sp.Matrix([0, 0, 1])


def orbit_average(direction=+1):
    """(1/T) int_0^T R-hat_i R-hat_j / R^3 dt, dt = r^2 df/h; direction=-1 reverses the orbit."""
    n_plane = sp.Matrix([sp.cos(f + om), direction * sp.sin(f + om), 0])   # f measured from pericentre
    integrand = n_plane * n_plane.T * (1 + e * sp.cos(f)) / p          # (1/r^3)(r^2) = 1/r
    In = integrand.applyfunc(lambda u: sp.simplify(sp.integrate(sp.expand(sp.expand_trig(u)), (f, 0, 2 * sp.pi))))
    return Rorient * In * Rorient.T / (h_k * T_paper)


avg = orbit_average(+1)
avg_rev = orbit_average(-1)
# eqn:Vbar-quad (as printed): (delta_ij - L_i L_j)/(2 a^3 (1-e^2)^(3/2))
avg_paper = (sp.eye(3) - L_hat_orbit * L_hat_orbit.T) / (2 * a**3 * (1 - e**2) ** sp.Rational(3, 2))
if MUTATE:
    avg_paper = (sp.eye(3) - L_hat_orbit * L_hat_orbit.T) / (2 * a**3 * (1 - e**2) ** 2)
diff_avg = (avg - avg_paper).applyfunc(lambda u: sp.simplify(sp.expand_trig(u)))
ck.sym("eqn:Vbar-quad: <R_i R_j/R^5> = (delta_ij - L_i L_j)/(2a^3(1-e^2)^{3/2}), any e, node, inclination",
       diff_avg, sp.zeros(3, 3), ranges={e: (0, 0.9)})
ck.true("eqn:Vbar-quad: the average is independent of the apsidal angle omega", not avg.has(om))
ck.sym("eqn:Vbar-quad: reversed orbit (L_* -> -L_*) gives the same average",
       (avg_rev - avg).applyfunc(sp.simplify), sp.zeros(3, 3))
n_rev = sp.Matrix([sp.cos(f), -sp.sin(f), 0])
ck.sym("reversed orbit n = (cos f, -sin f, 0): n x dn/df = -z, i.e. its angular momentum is -L_*-hat",
       n_rev.cross(sp.diff(n_rev, f)), sp.Matrix([0, 0, -1]))

# independent route: time average via Kepler's equation (mean anomaly) -- numerical
with mp.workdps(30):
    for ev in ("0.4", "0.85"):
        ev = mp.mpf(ev)
        # in-plane unit vector (pericentre along x), r = a(1 - e cos E), dMean = (1 - e cos E) dE, a = 1
        def avg_comp(fun):
            return mp.quad(lambda EE: fun(EE) / (1 - ev * mp.cos(EE)) ** 3 * (1 - ev * mp.cos(EE)),
                           [0, mp.pi, 2 * mp.pi]) / (2 * mp.pi)
        nx = lambda EE: (mp.cos(EE) - ev) / (1 - ev * mp.cos(EE))
        ny = lambda EE: mp.sqrt(1 - ev**2) * mp.sin(EE) / (1 - ev * mp.cos(EE))
        target = 1 / (2 * (1 - ev**2) ** mp.mpf(1.5))
        ck.num(f"mean-anomaly average <n_x^2/R^3> = 1/(2a^3(1-e^2)^1.5), e={float(ev)}",
               avg_comp(lambda EE: nx(EE) ** 2), target, rtol=1e-25)
        ck.num(f"mean-anomaly average <n_y^2/R^3> = 1/(2a^3(1-e^2)^1.5), e={float(ev)}",
               avg_comp(lambda EE: ny(EE) ** 2), target, rtol=1e-25)
        ck.num(f"mean-anomaly average <n_x n_y/R^3> = 0, e={float(ev)}",
               avg_comp(lambda EE: nx(EE) * ny(EE)), 0, atol=1e-25)

# averaged potential: Vbar = -(M_* mu/2) [3 r_i r_j <R_i R_j/R^5> - r^2 <1/R^3>]
Lh = sp.Matrix(sp.symbols("l_x l_y l_z", real=True))
tens = (sp.eye(3) - Lh * Lh.T) / (2 * a**3 * (1 - e**2) ** sp.Rational(3, 2))
Vbar_derived = -Ms * mu / 2 * (3 * (rv.T * tens * rv)[0] - rv.dot(rv) * tens.trace())
unit = {Lh[2]: sp.sqrt(1 - Lh[0] ** 2 - Lh[1] ** 2)}
Vbar_paper = Ms * mu * rv.dot(rv) / (4 * a**3 * (1 - e**2) ** sp.Rational(3, 2)) * (
    3 * (rv.dot(Lh) / rn) ** 2 - 1)                                         # eqn:Vbar-quad (as printed)
ck.sym("eqn:Vbar-quad: Vbar = M_* mu r^2/(4a^3(1-e^2)^{3/2}) [3 (r-hat.L_*-hat)^2 - 1] for |L_*-hat|=1",
       Vbar_derived.subs(unit), Vbar_paper.subs(unit),
       ranges={**{s: (-0.5, 0.5) for s in Lh[:2]}, e: (0, 0.9), **{s: (-1, 1) for s in rv}})
ck.sym("eqn:Vbar-quad: Vbar even under L_*-hat -> -L_*-hat", Vbar_paper - Vbar_paper.subs({Lh[0]: -Lh[0], Lh[1]: -Lh[1], Lh[2]: -Lh[2]}, simultaneous=True), 0)
# r-hat . L_*-hat with L_* = (sin b, 0, cos b) (eqn:axes)
th, ph = sp.symbols("theta phi", real=True)
rhat = sp.Matrix([sp.sin(th) * sp.cos(ph), sp.sin(th) * sp.sin(ph), sp.cos(th)])
ck.sym("r-hat . L_*-hat = cos b cos th + sin b sin th cos ph (Sec. 2.2)",
       rhat.dot(sp.Matrix([sp.sin(beta), 0, sp.cos(beta)])),
       sp.cos(beta) * sp.cos(th) + sp.sin(beta) * sp.sin(th) * sp.cos(ph))

# ===========================================================================
# 4. hydrogenic radial functions and the cloud size
# ===========================================================================
r = sp.Symbol("r", positive=True)
rc = M / alpha**2                       # cloud radius r_c = M/alpha^2
mu_b = alpha / M                        # boson mass mu = alpha/M
for n in range(1, 5):
    for l in range(n):
        R = qm.R_nl(n, l, r, rc)
        En = -mu_b * alpha**2 / (2 * n**2)
        res = -(sp.diff(R, r, 2) + 2 / r * sp.diff(R, r) - l * (l + 1) / r**2 * R) / (2 * mu_b) \
            - M * mu_b / r * R - En * R
        ok = is_zero(sp.simplify(res / R)) and is_zero(sp.integrate(R**2 * r**2, (r, 0, sp.oo)) - 1)
        ck.true(f"R_{n}{l} (Bohr radius r_c=M/alpha^2) solves the radial Schroedinger eq. with -M mu/r, "
                f"E = -mu alpha^2/(2n^2); normalised", ok)
for n in range(1, 6):
    for l in range(n):
        inv_r = qm.radial_moment(n, l, n, l, -1, rc)
        ck.sym(f"cloud size <{n}{l}m|1/r|{n}{l}m>^-1 = n^2 r_c", 1 / inv_r, n**2 * rc if not (MUTATE and n == 2) else n**2 * rc * 2)
ck.sym("pericentre distance of r(f): r(0) = a(1-e)", r_f.subs(f, 0), a * (1 - e))

# ===========================================================================
# 5. eqn:a-hyperfine
# ===========================================================================
at = sp.Symbol("atilde", positive=True)
mu_s = sp.Symbol("mu", positive=True)


def E_nlm(n, l, m):
    """eqn:E_nlm (as printed), with mu = alpha/M."""
    return mu_s * (1 - alpha**2 / (2 * n**2) - alpha**4 / (8 * n**4)
                   - (3 * n - 2 * l - 1) * alpha**4 / (n**4 * (l + sp.Rational(1, 2)))
                   + 2 * at * m * alpha**5 / (n**3 * l * (l + sp.Rational(1, 2)) * (l + 1)))


at_thr = 4 * 1 * alpha / (1**2 + 4 * alpha**2)      # eqn:threshold, m_a = 1
dE = sp.simplify((E_nlm(2, 1, 1) - E_nlm(2, 1, 0)).subs(mu_s, alpha / M).subs(at, at_thr))
ck.sym("hyperfine splitting on threshold: E_211 - E_210 = alpha^7/(3M(1+4alpha^2))", dE,
       alpha**7 / (3 * M * (1 + 4 * alpha**2)))
# resonance: orbital frequency 2pi/T = sqrt(Mtot/a^3) = (E_a - E_b)/(m_a - m_b) = E_211 - E_210
Omega_orb = 2 * sp.pi / T_paper
A3 = sp.Symbol("A3", positive=True)                  # a_res^3
a3_res = sp.solve(sp.Eq((Omega_orb**2).subs(a, A3 ** sp.Rational(1, 3)).subs(Mc, X_ * M), dE**2), A3)
ck.true("2pi/T decreases monotonically with a, so 2pi/T >> dE  <=>  a << a_res",
        sp.diff(Omega_orb, a).is_negative is True)
a_paper_first = ((1 + q) * (1 + X_) * M / (E_nlm(2, 1, 1) - E_nlm(2, 1, 0)) ** 2) ** sp.Rational(1, 3)
ck.sym("eqn:a-hyperfine: a_res^3 = (1+q)(1+X)M/(E_211-E_210)^2 from 2pi/T = E_211 - E_210",
       a3_res[0], (a_paper_first**3).subs(mu_s, alpha / M).subs(at, at_thr))
P = sp.Symbol("P", positive=True)
a_paper_scal = P * M * ((1 + q) * (1 + X_)) ** sp.Rational(1, 3) * (1 + 4 * alpha**2) ** sp.Rational(2, 3) \
    * (sp.Rational(1, 5) / alpha) ** sp.Rational(14, 3)
ratio3 = sp.simplify(a3_res[0] / sp.powsimp(sp.expand_power_base(a_paper_scal**3, force=True), force=True))
ck.true("eqn:a-hyperfine scalings [(1+q)(1+X)]^(1/3) (1+4alpha^2)^(2/3) (0.2/alpha)^(14/3) exact (ratio constant)",
        ratio3.free_symbols == {P}, note=f"a_res^3/scaling^3 = {ratio3}")
pref = sp.solve(sp.Eq(ratio3, 1), P)[0]
ck.sym("eqn:a-hyperfine prefactor = (9 * 5^14)^(1/3) [M]", pref**3, 9 * 5**14)
ck.val("eqn:a-hyperfine prefactor 3.8e3 M", float(sp.N(pref, 20)), "3.8e3" if not MUTATE else "4.0e3")
ck.sym("resonant orbit vs cloud size n^2 r_c (n=2): (a_res/(4 r_c))^3 = 9(1+q)(1+X)(1+4alpha^2)^2/(64 alpha^8) >> 1",
       a3_res[0] / (4 * rc) ** 3, 9 * (1 + q) * (1 + X_) * (1 + 4 * alpha**2) ** 2 / (64 * alpha**8))

# ===========================================================================
# 6. Selection rules quoted in the text
# ===========================================================================
def coupled_l(l, m, lmax=5):
    """l' such that some Y_2q has a nonzero <l' m'|Y_2q|l m>."""
    out = set()
    for lp in range(lmax + 1):
        for mp_ in range(-lp, lp + 1):
            for qq in range(-2, 3):
                if matrix_element(lp, mp_, ylm(2, qq), l, m) != 0:
                    out.add(lp)
    return out


cl211 = coupled_l(1, 1)
ck.true("quadrupole couples |l=1,m=1> only to l' in {1,3}; outside the (2,1) multiplet n' >= 3 (n' > l', n' != 2 for l'=1)",
        cl211 == {1, 3})
ck.true("radial overlaps <31|r^2|21> != 0 and <43|r^2|21> != 0 (so |31m>, |43m> are actually coupled)",
        qm.radial_moment(3, 1, 2, 1, 2) != 0 and qm.radial_moment(4, 3, 2, 1, 2) != 0)
cl322 = coupled_l(2, 2)
ck.true("quadrupole couples |l=2,m=2> to l' in {0,2,4}: |300> is coupled to |322>", cl322 == {0, 2, 4})
Lb = sp.Matrix([sp.sin(beta), 0, sp.cos(beta)])
fq = sp.expand(3 * nh.dot(Lb) ** 2 - 1)
ang = matrix_element(0, 0, fq, 2, 2)
rad = qm.radial_moment(3, 0, 3, 2, 2)
ck.sym("<300|Vbar|322> = (M_* mu/(4a^3(1-e^2)^1.5)) <R30|r^2|R32> <00|3(r.L)^2-1|22> != 0, prop. to sin^2 beta",
       weier(ang - sp.sqrt(sp.Rational(6, 5)) / 2 * sp.sin(beta) ** 2 * 1, beta), 0,
       note=f"angular part = sqrt(6/5)/2 sin^2(beta); radial <R30|r^2|R32> = {rad} r_c^2")

raise SystemExit(ck.summary())
