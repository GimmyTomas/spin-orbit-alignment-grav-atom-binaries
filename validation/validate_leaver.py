#!/usr/bin/env python3
r"""Validation of the Leaver spectrum (:mod:`gravatom.leaver`) and of its shipped table.

Run ``python validation/validate_leaver.py`` (about two minutes on 10 cores;
``--jobs N`` to change the number of processes).  Exit code 0 iff every check
passes.  The script answers, with tagged checks, the questions a sceptical
reader would ask:

 A. Is the continued fraction evaluated correctly and converged -- in depth
    and in working precision?  Is the angular eigenvalue right?
 B. Do two independent solvers agree?  (Leaver's continued fraction, the
    analytic-continuation solver of ``gravatom.leaver``, and a brute-force
    integration of the radial ODE with SciPy that shares no code with either.)
 C. Small-alpha limit: eqn:E_nlm including the alpha^5 hyperfine term, with
    an O(alpha^6) remainder, and eqn:Gamma_nlm.
 D. Exact property: Gamma_211 = 0 precisely where E_211 = Omega_+.
 E. Literature: Table I of Dolan, Phys. Rev. D 76, 084001 (2007)
    [arXiv:0705.2880] -- maximum growth rate of the l = m = 1 state.
 F. Shipped table: interpolation accuracy at random off-grid points,
    derivatives, threshold curve, speed.
 G. Numbers used by the paper on the |211> threshold (eqn:threshold,
    eqn:T_lt, eqn:T-abs-explicit, eqn:kappa) and the accuracy statements of
    Secs. 2.3, 5.1 and 6.
"""
import argparse
import math
import multiprocessing
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "symbolic"))

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.special import pro_cv  # noqa: E402

from checklib.verify import Checker  # noqa: E402
from gravatom import leaver as L  # noqa: E402
from gravatom.spectrum import Detweiler, threshold_analytic  # noqa: E402


# =============================================================================
#  Workers (top level: they run in a process pool)
# =============================================================================
def _solve(task):
    """(n, l, m, alpha, atilde, digits, method) -> (re, im) as 60-digit strings."""
    n, l, m, alpha, atilde, digits, method = task
    w = L.solve_omega(n, l, m, alpha, atilde, digits=digits, method=method)
    return mp.nstr(mp.re(w), 60), mp.nstr(mp.im(w), 60)


def _threshold_exact(alpha):
    """Roots in atilde of (i) E_211 = Omega_+ and (ii) Gamma_211 = 0, found independently."""
    n, l, m = 2, 1, 1
    digits = 12
    D = L.required_digits(n, l, alpha, digits) + 10
    with mp.workdps(D + 10):
        Om = lambda at: at / (2 * (1 + mp.sqrt(1 - at * at)))
        fE = lambda at: mp.re(L.solve_omega(n, l, m, alpha, at, digits=digits + 10)) - m * Om(at)
        fG = lambda at: mp.im(L.solve_omega(n, l, m, alpha, at, digits=digits + 10))

        def secant(f):
            a0 = mp.mpf(threshold_analytic(m, alpha))
            a1 = a0 * (1 - mp.mpf("1e-3"))
            f0, f1 = f(a0), f(a1)
            for _ in range(30):
                a2 = a1 - f1 * (a1 - a0) / (f1 - f0)
                a0, f0, a1 = a1, f1, a2
                if abs(a1 - a0) < mp.mpf(10) ** (-(digits + 12)):
                    return a1
                f1 = f(a1)
            raise RuntimeError("no convergence")

        at_E = secant(fE)
        at_G = secant(fG)
        w_star = L.solve_omega(n, l, m, alpha, at_E, digits=digits + 10)
        w_off = L.solve_omega(n, l, m, alpha, at_E * (1 + mp.mpf("1e-2")), digits=digits + 10)
        return (alpha, float(at_E), float(abs(at_E - at_G)), float(abs(mp.im(w_star)) / abs(mp.im(w_off))),
                float(mp.re(w_star)))


def _depth_convergence(task):
    """Shift of the continued-fraction root as a function of the depth."""
    n, l, m, alpha, atilde = task
    D = 40
    with mp.workdps(D + 10):
        w = L.solve_omega(n, l, m, alpha, atilde, digits=30, method="direct")
        q = mp.sqrt(mp.mpf(alpha) ** 2 - mp.re(w) ** 2)
        bh = mp.sqrt(1 - mp.mpf(atilde) ** 2)
        s = float(mp.sqrt(4 * q * bh))
        N_default = L.cf_depth(q, bh, L.required_digits(n, l, alpha, 10))
        rows = []
        for frac in (0.02, 0.05, 0.1, 0.2, 0.4, 1.0):
            N = max(8, int(frac * N_default))
            shift = L.cf_newton_shift(w, n, l, m, alpha, atilde, digits=D, depth=N)
            rows.append((N, float(abs(shift) / abs(w))))
        return task, s, N_default, rows, L.required_digits(n, l, alpha, 10), float(abs(mp.im(w)) / abs(w))


def _precision_convergence(task):
    """Error of the continued-fraction root when the arithmetic carries P digits only."""
    n, l, m, alpha, atilde = task
    w = L.solve_omega(n, l, m, alpha, atilde, digits=30, method="cf")
    with mp.workdps(40):
        depth = L.cf_depth(mp.sqrt(mp.mpf(alpha) ** 2 - mp.re(w) ** 2), mp.sqrt(1 - mp.mpf(atilde) ** 2),
                           L.required_digits(n, l, alpha, 10))

    def F(P, omega):
        with mp.workdps(P):
            mu, a = mp.mpf(alpha), mp.mpf(atilde)
            om = +mp.mpmathify(omega)                    # the frequency itself rounded to P digits
            q = -mp.sqrt(mu * mu - om * om)
            Lam = L.spheroidal_eigenvalue(mp.j * a * q, l, m)
            return L.radial_cf(L.radial_constants(om, q, a, mp.sqrt(1 - a * a), m, Lam, I=mp.j), depth, "mpmath")

    with mp.workdps(80):
        dw = w * mp.mpf(10) ** (-25)
        f_ref = F(80, w)
        slope = (F(80, w + dw) - f_ref) / dw
        rows = [(P, float(abs((F(P, w) - f_ref) / slope) / abs(w))) for P in (16, 20, 25, 30, 40)]
        return task, rows, float(abs(mp.im(w)) / abs(w))


def _solve_point(task):
    """Whole multiplet at one point: continued fraction if its depth is below ``cap``, else direct."""
    n, l, alpha, atilde, cap = task
    D = L.required_digits(n, l, alpha, 12, atilde_min=max(atilde, 1e-3))
    method = "cf" if L.cf_depth(alpha**2 / n, math.sqrt(1 - atilde**2), D) <= cap else "direct"
    out = []
    for m in range(l, -l - 1, -1):
        w = L.solve_omega(n, l, m, alpha, atilde, digits=12, method=method)
        out.append((mp.nstr(mp.re(w), 60), mp.nstr(mp.im(w), 60)))
    return out, method


# =============================================================================
#  Brute-force integration of the radial ODE (SciPy; no code from gravatom.leaver)
# =============================================================================
def brute_force_mismatch(omega, alpha, atilde, l, m, rtol=1e-12):
    r"""Normalised Wronskian of the ingoing and decaying solutions by direct ODE integration.

    Radial equation ``Delta (Delta R')' + V R = 0`` (module docstring of
    gravatom.leaver).  Ingoing solution: started at ``r - r_+ = 1e-6 (r_+ - r_-)``
    with two terms of its Frobenius series and integrated outwards in
    ``s = ln(r - r_+)``; decaying solution: started at ``r_m + 30/|q|`` from its
    leading asymptotics ``R'/R = q + (chi-1)/r`` (the error of this start decays
    as ``exp(-2|q| (r_far - r))``) and integrated inwards.  Matching at
    ``r_m = r_+ + 4``.  The angular eigenvalue comes from a dense
    diagonalisation of ``L^2 - c^2 cos^2(theta)`` in spherical harmonics.
    """
    a, mu = float(atilde), float(alpha)
    omega = complex(omega)
    bh = math.sqrt(1 - a * a)
    rp, rm = 1 + bh, 1 - bh
    b = rp - rm
    q = -np.sqrt(mu * mu - omega * omega + 0j)
    # angular eigenvalue
    c2 = a * a * (omega * omega - mu * mu)
    km = abs(m)
    ls = [km + (l - km) % 2 + 2 * i for i in range(14)]
    A2 = lambda ll: (ll * ll - m * m) / (4.0 * ll * ll - 1.0)
    T = np.zeros((14, 14), complex)
    for i, ll in enumerate(ls):
        T[i, i] = ll * (ll + 1) - c2 * (A2(ll + 1) + A2(ll))
        if i + 1 < 14:
            T[i, i + 1] = T[i + 1, i] = -c2 * math.sqrt(A2(ll + 1) * A2(ll + 2))
    ev = np.linalg.eigvals(T)
    Lam = ev[np.argmin(abs(ev - l * (l + 1)))]

    def V(r):
        return (omega**2 * (r * r + a * a) ** 2 - 4 * a * m * omega * r + a * a * m * m
                - (r - rp) * (r - rm) * (mu * mu * r * r + a * a * omega**2 + Lam))

    def dV(r):
        return (4 * omega**2 * r * (r * r + a * a) - 4 * a * m * omega
                - (2 * r - 2) * (mu * mu * r * r + a * a * omega**2 + Lam)
                - (r - rp) * (r - rm) * 2 * mu * mu * r)

    # --- ingoing solution, variable s = ln z, z = r - r_+ ;  u = (R, dR/ds)
    sigma = (2 * rp * omega - a * m) / b
    rho = -1j * sigma
    h1 = -(2 * b * rho * (rho - 1) + 3 * b * rho + dV(rp)) / (b * b * (1 + rho) * rho + b * b * (1 + rho) + V(rp))
    z0 = 1e-6 * b
    R0 = z0**rho * (1 + h1 * z0)
    U0 = z0**rho * (rho + (rho + 1) * h1 * z0)

    def rhs_s(s, u):
        z = math.exp(s)
        return [u[1], -z / (z + b) * u[1] - V(rp + z) / (z + b) ** 2 * u[0]]

    zm = 4.0
    sol = solve_ivp(rhs_s, [math.log(z0), math.log(zm)], [R0, U0], method="DOP853", rtol=rtol, atol=1e-300)
    Rh, dRh = sol.y[0, -1], sol.y[1, -1] / zm
    # --- decaying solution, variable r ;  y = (R, R')
    chi = (mu * mu - 2 * omega * omega) / q
    r_far = rp + zm + 30.0 / abs(q)

    def rhs_r(r, y):
        D = (r - rp) * (r - rm)
        return [y[1], -(2 * r - 2) / D * y[1] - V(r) / D**2 * y[0]]

    sol = solve_ivp(rhs_r, [r_far, rp + zm], [1.0 + 0j, q + (chi - 1) / r_far], method="DOP853",
                    rtol=rtol, atol=1e-300)
    Ri, dRi = sol.y[0, -1], sol.y[1, -1]
    return (Rh * dRi - dRh * Ri) / (abs(Rh * dRi) + abs(dRh * Ri))


def _brute_force(task):
    n, l, m, alpha, atilde = task
    w = complex(L.solve_omega(n, l, m, alpha, atilde, digits=12, method="cf"))
    dw = abs(w) * 1e-6
    f0 = brute_force_mismatch(w, alpha, atilde, l, m)
    f1 = brute_force_mismatch(w + dw, alpha, atilde, l, m)
    shift = -f0 * dw / (f1 - f0)
    return task, w, abs(f0), abs(shift)


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=max(1, os.cpu_count() or 2))
    ap.add_argument("--points", type=int, default=16, help="random points for the table accuracy test")
    args = ap.parse_args()
    pool = multiprocessing.Pool(args.jobs)
    ck = Checker("Leaver spectrum of the gravitational atom -- validation (Secs. 2.1, 2.3, 5.1)")
    det_full = Detweiler(E_in_Gamma="full")       # eqn:Gamma_nlm exactly as printed
    det_mu = Detweiler(E_in_Gamma="mu")           # ... with E -> mu (eqn:threshold, eqn:T-abs-explicit)

    def solve_all(tasks):
        """Solve a list of (n, l, m, alpha, atilde, digits, method) in parallel -> list of mpc."""
        with mp.workdps(60):
            return [mp.mpc(re_, im_) for re_, im_ in pool.map(_solve, tasks, chunksize=1)]

    # -------------------------------------------------------------------------
    print("\n--- A. Solver internals: angular eigenvalue, arithmetic, convergence ---")
    with mp.workdps(30):
        worst_cf_spec = worst_eig = 0
        for c2, l, m in [(mp.mpf("-0.09"), 1, 1), (mp.mpc("0.03", "0.04"), 2, 0), (mp.mpf("-0.25"), 3, 1),
                         (mp.mpf("0.16"), 1, 0), (mp.mpf("-1.7"), 4, -2), (mp.mpc("-0.4", "0.3"), 5, 3)]:
            c = mp.sqrt(c2)
            lam_cf = L.spheroidal_eigenvalue(c, l, m)
            lam_sp = L.spheroidal_eigenvalue_spectral(c2, l, m)
            worst_cf_spec = max(worst_cf_spec, abs(lam_cf - lam_sp))
            # dense diagonalisation of L^2 - c^2 cos^2 in the |l' m> basis
            km = abs(m)
            ls = [km + (l - km) % 2 + 2 * i for i in range(16)]
            A2 = lambda ll: mp.mpf(ll * ll - m * m) / (4 * ll * ll - 1)
            T = mp.zeros(16, 16)
            for i, ll in enumerate(ls):
                T[i, i] = ll * (ll + 1) - c2 * (A2(ll + 1) + A2(ll))
                if i + 1 < 16:
                    T[i, i + 1] = T[i + 1, i] = -c2 * mp.sqrt(A2(ll + 1) * A2(ll + 2))
            ev = mp.eig(T, left=False, right=False)
            worst_eig = max(worst_eig, abs(min(ev, key=lambda e: abs(e - l * (l + 1))) - lam_cf))
        ck.num("angular: Leaver continued fraction = tridiagonal spectral solver (6 cases, complex c^2, l <= 5)",
               worst_cf_spec, 0, atol=1e-25, note="max |difference|")
        ck.num("angular: Leaver continued fraction = dense diagonalisation of L^2 - c^2 cos^2 (mpmath eig, 16x16)",
               worst_eig, 0, atol=1e-25, note="max |difference|")
        worst = 0
        for mm, ll, cc in [(1, 1, 0.3), (0, 1, 0.4), (1, 3, 0.9), (2, 2, 0.15), (0, 4, 1.2)]:
            worst = max(worst, abs(float(mp.re(L.spheroidal_eigenvalue(mp.mpc(0, cc), ll, mm))) - pro_cv(mm, ll, cc)))
        ck.num("angular: Lambda_lm(c^2 = -c0^2) = scipy.special.pro_cv(m, l, c0) (prolate characteristic value)",
               worst, 0, atol=5e-12, note="max |difference|, double precision reference")

    with mp.workdps(40):
        om = mp.mpc("0.19954851", "-1.4e-14")
        mu_, a_ = mp.mpf("0.2"), mp.mpf("0.7")
        q_ = -mp.sqrt(mu_**2 - om**2)
        cons = L.radial_constants(om, q_, a_, mp.sqrt(1 - a_**2), 0, L.spheroidal_eigenvalue(mp.j * a_ * q_, 2, 0), I=mp.j)
        f_mp, f_fx = L.radial_cf(cons, 3000, "mpmath"), L.radial_cf(cons, 3000, "fixed")
        ck.num("radial: fixed-point integer evaluation of the continued fraction = mpmath evaluation (depth 3000)",
               abs(f_fx - f_mp) / abs(f_mp), 0, atol=1e-36, note="relative difference at 40 digits")

    conv_tasks = [(2, 1, 1, 0.2, 0.7), (2, 1, 0, 0.06, 0.3), (3, 2, 2, 0.25, 0.9)]
    for task, s, N_def, rows, D, gam in pool.map(_depth_convergence, conv_tasks, chunksize=1):
        n, l, m, alpha, atilde = task
        print(f"    ({n},{l},{m}) alpha={alpha} atilde={atilde}: |Gamma|/|omega| = {gam:.1e}; "
              f"omega needs {D} digits; default depth {N_def}")
        for N, sh in rows:
            print(f"        depth {N:7d}: |omega_CF(N) - omega|/|omega| = {sh:.2e}   "
                  f"[exp(-4 s sqrt N) = {math.exp(-4 * s * math.sqrt(N)):.1e}]")
        # slope of ln(error) against sqrt(N), from the second and the last-but-one row
        (N1, e1), (N2, e2) = rows[1], rows[-2]
        slope = -(math.log(e2) - math.log(e1)) / (math.sqrt(N2) - math.sqrt(N1)) / (4 * s)
        ck.num(f"depth convergence ({n},{l},{m}) alpha={alpha}: error ~ exp(-4 s sqrt(N)), s^2 = 2|q|(r_+ - r_-)",
               slope, 1.0, rtol=0.1, note="measured exponent / predicted exponent")
        ck.true(f"depth convergence ({n},{l},{m}) alpha={alpha}: default depth reaches the {D} digits needed for omega",
                rows[-1][1] < 10.0 ** (-D), kind="NUM ", note=f"shift {rows[-1][1]:.1e} at depth {rows[-1][0]}")

    # convergence in working precision
    for task, rows, gam in pool.map(_precision_convergence, [(2, 1, 1, 0.15, 0.8), (2, 1, 0, 0.04, 0.16)], chunksize=1):
        n, l, m, alpha, atilde = task
        print(f"    ({n},{l},{m}) alpha={alpha} atilde={atilde}: |Gamma|/|omega| = {gam:.1e}; error of the root when "
              "the arithmetic carries P digits:")
        for P, e in rows:
            print(f"        P = {P:2d}: |delta omega|/|omega| = {e:.1e}   |delta omega|/|Gamma| = {e / gam:.1e}")
        gained = math.log10(rows[1][1] / rows[-1][1])
        ck.num(f"precision convergence ({n},{l},{m}) alpha={alpha}: 20 more digits of working precision (20 -> 40) "
               "give 20 more digits of omega", gained, 20.0, rtol=0.15, note="digits gained")
        if alpha < 0.05:
            ck.true(f"   ... 16-digit (double precision) arithmetic cannot give Gamma of ({n},{l},{m}) at alpha={alpha} "
                    "to 1e-6: multiprecision is necessary at small alpha", rows[0][1] / gam > 1e-6, kind="NUM ",
                    note=f"|delta omega|/|Gamma| = {rows[0][1] / gam:.1e} at P = 16")

    # branch identification
    al_, at_ = 0.3, 0.9
    with mp.workdps(30):
        mu_, a_ = mp.mpf(al_), mp.mpf(at_)

        def F200(w_):
            q_ = -mp.sqrt(mu_ * mu_ - w_ * w_)
            return L.radial_cf(L.radial_constants(w_, q_, a_, mp.sqrt(1 - a_ * a_), 0,
                                                  L.spheroidal_eigenvalue(mp.j * a_ * q_, 0, 0), I=mp.j), 3000)

        g200 = L.hydrogenic_omega(2, 0, 0, al_, at_)
        raw = mp.findroot(F200, (g200, g200 * (1 + mp.mpf("1e-3"))), solver="secant", tol=1e-20, maxsteps=200)
        w100, w200 = L.solve_omega(1, 0, 0, al_, at_), L.solve_omega(2, 0, 0, al_, at_)
        try:
            L.solve_omega(2, 0, 0, al_, at_, guess=g200, guess_error=1e-3, method="cf")
            rejected = False
        except L.BranchError:
            rejected = True
        print(f"    (2,0,0) at alpha={al_}, atilde={at_}: eqn:E_nlm guess {mp.nstr(g200, 8)}; an unguarded secant search "
              f"from it converges to {mp.nstr(raw, 10)}")
        print(f"        tracked (1,0,0): {mp.nstr(w100, 10)};  tracked (2,0,0): {mp.nstr(w200, 10)}")
        ck.true("branch tracking: an unguarded search for (2,0,0) from eqn:E_nlm at alpha = 0.3 lands on the (1,0,0) "
                "overtone; solve_omega rejects that root (BranchError) and tracks the state from small alpha instead",
                rejected and abs(raw - w100) < 1e-15 and abs(w200 - w100) > 1e-3, kind="NUM ")

    # -------------------------------------------------------------------------
    print("\n--- B. Independent solvers ---")
    cases = [(2, 1, 1, 0.42, 0.99), (2, 1, 0, 0.2, 0.6), (2, 1, -1, 0.45, 0.998), (2, 1, 1, 0.03, 0.2),
             (3, 2, 2, 0.3, 0.9), (3, 2, -1, 0.12, 0.4), (3, 1, 1, 0.3, 0.9), (2, 0, 0, 0.3, 0.9),
             (1, 0, 0, 0.2, 0.5), (4, 3, 3, 0.5, 0.9), (5, 2, -1, 0.25, 0.7), (2, 1, 1, 0.3, 0.0)]
    sols = solve_all([(n, l, m, al, at, 12, meth) for (n, l, m, al, at) in cases for meth in ("cf", "direct")])
    worst_g = worst_w = 0.0
    for i, (n, l, m, al, at) in enumerate(cases):
        wc, wd = sols[2 * i], sols[2 * i + 1]
        dg, dw = float(abs(wc - wd) / abs(mp.im(wc))), float(abs(wc - wd) / abs(wc))
        worst_g, worst_w = max(worst_g, dg), max(worst_w, dw)
        print(f"    ({n},{l},{m:+d}) alpha={al:<5} atilde={at:<5}: M omega = {mp.nstr(mp.re(wc), 18)} "
              f"{'+' if mp.im(wc) > 0 else '-'} {mp.nstr(abs(mp.im(wc)), 12)} i   |CF - direct|/|Gamma| = {dg:.1e}")
    ck.num("continued fraction = direct integration (analytic continuation), 12 states incl. n_r > 0, l = 0, atilde = 0",
           worst_g, 0, atol=1e-10, note=f"max |omega_CF - omega_direct|/|Gamma|; relative to |omega|: {worst_w:.1e}")
    info = L.LeaverTable.load().info()
    ck.true("table build: every node solution (direct solver) with continued-fraction depth <= "
            f"{info['cf_crosscheck_depth']} is a root of the continued fraction "
            f"({info['cf_crosscheck_nodes']} of {info['grid'][0] * info['grid'][1] * 3} solutions; Newton step)",
            info["cf_crosscheck_max_shift_over_gamma"] < 1e-10, kind="NUM ",
            note=f"max |omega_CF - omega_direct|/|Gamma| = {info['cf_crosscheck_max_shift_over_gamma']:.1e}")

    bf_cases = [(2, 1, 1, 0.42, 0.99), (2, 1, -1, 0.45, 0.998), (2, 1, 0, 0.3, 0.7), (2, 0, 0, 0.3, 0.9),
                (3, 2, 2, 0.45, 0.95), (2, 1, 1, 0.2, 0.687045), (2, 1, 0, 0.2, 0.687045)]
    bf = pool.map(_brute_force, bf_cases, chunksize=1)
    split = abs(bf[-2][1].real - bf[-1][1].real)
    ck.num("brute-force ODE integration confirms the hyperfine splitting E_211 - E_210 (i.e. 1/T_lt) at alpha = 0.2 "
           "on the |211> threshold", (bf[-2][3] + bf[-1][3]) / split, 0, atol=1e-7,
           note=f"M (E_211 - E_210) = {split:.9e}; implied relative uncertainty shown")
    for task, w, resid, shift in bf[:-2]:
        n, l, m, alpha, atilde = task
        ck.num(f"brute-force ODE integration (SciPy DOP853) at the continued-fraction root of ({n},{l},{m:+d}), "
               f"alpha={alpha}, atilde={atilde}: ingoing solution matches the decaying one",
               shift / abs(w), 0, atol=3e-10,
               note=f"|Wronskian|/scale = {resid:.1e}; implied |delta omega|/|omega| (shown) = "
                    f"{shift / abs(w):.1e}, /|Gamma| = {shift / abs(w.imag):.1e}")
        if abs(w.imag) / abs(w) > 1e-7:
            ck.true(f"   ... which confirms Gamma of ({n},{l},{m:+d}) itself (|Gamma|/|omega| = {abs(w.imag) / abs(w):.1e})",
                    shift / abs(w.imag) < 1e-3, kind="NUM ", note=f"|delta omega|/|Gamma| = {shift / abs(w.imag):.1e}")

    # -------------------------------------------------------------------------
    print("\n--- C. Small-alpha limit: eqn:E_nlm and eqn:Gamma_nlm ---")
    at = 0.6
    states = [(1, 0, 0), (2, 0, 0), (2, 1, 1), (2, 1, 0), (2, 1, -1), (3, 1, 1), (3, 2, 2), (3, 2, 0), (3, 2, -1), (4, 3, 3)]
    alphas = [0.00125, 0.0025, 0.005, 0.01, 0.02]
    sols = solve_all([(n, l, m, al, at, 12, "direct") for (n, l, m) in states for al in alphas])
    W = {(st, al): sols[i * len(alphas) + j] for i, st in enumerate(states) for j, al in enumerate(alphas)}
    print("    remainder of eqn:E_nlm, [E_Leaver - E_paper]/(mu alpha^6), at alpha = 0.005, 0.01, 0.02 (atilde = 0.6):")
    for st in states:
        n, l, m = st
        with mp.workdps(80):
            res = [(mp.re(W[st, al]) - L.hydrogenic_omega(n, l, m, mp.mpf(al), mp.mpf(at))) / mp.mpf(al) ** 7
                   for al in alphas[2:]]
            expo = [6 + float(mp.log(abs(res[j + 1] / res[j])) / mp.log(2)) for j in range(2)]
        print(f"        ({n},{l},{m:+d}): " + ", ".join(f"{float(r):+.4f}" for r in res)
              + f"   local scaling exponent {expo[0]:.2f}, {expo[1]:.2f}")
        ck.true(f"eqn:E_nlm ({n},{l},{m:+d}): E_Leaver - E_paper scales as alpha^6 mu (terms through alpha^5 are right)",
                all(5.7 < e < 6.3 for e in expo), kind="NUM ",
                note=f"exponent {expo[0]:.2f}, {expo[1]:.2f} between alpha = 0.005, 0.01, 0.02; "
                     f"remainder/(mu alpha^6) = {float(res[0]):+.3f}" + ("  [alpha^6 ln(alpha) for l = 0]" if l == 0 else ""))
        if l == 0:
            d1, d2 = float(res[1] - res[0]), float(res[2] - res[1])
            ck.true(f"   ... for ({n},{l},{m:+d}) the remainder is O(alpha^6 ln alpha): remainder/alpha^6 is linear in ln(alpha)",
                    abs(d1 - d2) < 0.1 * abs(d1), kind="NUM ",
                    note=f"increments per factor 2 in alpha: {d1:+.2f}, {d2:+.2f}")
    print("    hyperfine splitting over its eqn:E_nlm value, h = (E_m - E_0) n^3 l(l+1/2)(l+1)/(2 atilde m alpha^6),")
    print("    at alpha = 0.00125, 0.0025, 0.005, 0.01, 0.02 (atilde = 0.6):")
    for st in [(2, 1, 1), (2, 1, -1), (3, 2, 2), (3, 2, -1)]:
        n, l, m = st
        with mp.workdps(80):
            h = [float(mp.re(W[st, al] - W[(n, l, 0), al]) / (L._hyperfine_coefficient(n, l) * m * at * mp.mpf(al) ** 6))
                 for al in alphas]
        print(f"        ({n},{l},{m:+d}): h = " + ", ".join(f"{x:.6f}" for x in h))
        ck.num(f"eqn:E_nlm hyperfine term ({n},{l},{m:+d}): (E_m - E_0)/(paper's alpha^5 term) -> 1 for alpha -> 0 "
               "(linear extrapolation from alpha = 0.0025, 0.00125)", 2 * h[0] - h[1], 1.0, rtol=1e-4,
               note=f"h - 1 = {h[0] - 1:+.2e}, {h[1] - 1:+.2e}, {h[2] - 1:+.2e}: O(atilde alpha) corrections")
    print("    Gamma_Leaver / Gamma_Detweiler (eqn:Gamma_nlm as printed) at alpha = 0.00125, 0.0025, 0.005, 0.01, 0.02:")
    for st in states:
        n, l, m = st
        G = [float(mp.im(W[st, al])) / det_full.Gamma(n, l, m, al, at) for al in alphas]
        print(f"        ({n},{l},{m:+d}): " + ", ".join(f"{g:.6f}" for g in G))
        ck.num(f"eqn:Gamma_nlm ({n},{l},{m:+d}): Gamma_Leaver/Gamma_Detweiler -> 1 for alpha -> 0 "
               "(linear extrapolation from alpha = 0.0025, 0.00125)", 2 * G[0] - G[1], 1.0, rtol=1e-3,
               note=f"ratio - 1 = {G[0] - 1:+.2e}, {G[1] - 1:+.2e}, {G[2] - 1:+.2e}, {G[3] - 1:+.2e} at "
                    "alpha = 0.00125, 0.0025, 0.005, 0.01")
    # spin dependence of eqn:Gamma_nlm (the factor g_lm)
    sp_states = [(2, 1, 1), (2, 1, -1), (3, 2, 1)]
    sp_spins = [0.2, 0.95]
    sols = solve_all([(n, l, m, al, a_, 12, "direct") for (n, l, m) in sp_states for a_ in sp_spins
                      for al in (0.00125, 0.0025)])
    worst = 0.0
    for i, (n, l, m) in enumerate(sp_states):
        for j, a_ in enumerate(sp_spins):
            G = [float(mp.im(sols[(i * 2 + j) * 2 + k])) / det_full.Gamma(n, l, m, al, a_)
                 for k, al in enumerate((0.00125, 0.0025))]
            worst = max(worst, abs(2 * G[0] - G[1] - 1))
    ck.num("eqn:Gamma_nlm spin dependence (g_lm): same limit at atilde = 0.2 and 0.95 for (2,1,1), (2,1,-1), (3,2,1)",
           worst, 0, atol=1e-3, note="max |2 G(0.00125) - G(0.0025) - 1|")

    # -------------------------------------------------------------------------
    print("\n--- D. Exact property: Gamma_211 = 0 where E_211 = Omega_+ ---")
    for alpha, at_E, d_at, ratio, E_star in pool.map(_threshold_exact, [0.05, 0.1, 0.2, 0.3, 0.4], chunksize=1):
        print(f"    alpha={alpha}: E_211 = Omega_+ at atilde = {at_E:.12f} (eqn:threshold: {threshold_analytic(1, alpha):.6f}); "
              f"root of Gamma_211 differs by {d_at:.1e}")
        ck.num(f"alpha = {alpha}: the spin where E_211 = Omega_+ is the spin where Gamma_211 = 0",
               d_at, 0, atol=1e-11, note="|difference of the two roots in atilde|, found independently")
        ck.num(f"alpha = {alpha}: |Gamma_211| at E_211 = Omega_+, relative to its value 1% away in spin",
               ratio, 0, atol=1e-9)

    # -------------------------------------------------------------------------
    print("\n--- E. Literature benchmark: Dolan (2007), Table I ---")
    tab = L.LeaverTable.load()
    dolan = [("0.70", "0.187", "3.33e-10"), ("0.80", "0.231", "2.16e-9"), ("0.90", "0.293", "1.55e-8"),
             ("0.95", "0.343", "4.88e-8"), ("0.98", "0.393", "1.11e-7"), ("0.99", "0.421", "1.50e-7")]
    # locate the maxima with the table, then solve the five points alpha* + k*0.004 from scratch
    stars = []
    for a_s, mu_s, rate_s in dolan:
        f = lambda al: tab.Gamma(2, 1, 1, al, float(a_s))
        grid = np.linspace(0.12, 0.449, 600)
        k = int(np.argmax([f(x) for x in grid]))
        stars.append(float(grid[k]))
    offs = (-0.008, -0.004, 0.0, 0.004, 0.008)
    sols = solve_all([(2, 1, 1, st + o, float(a_s), 10, "cf") for st, (a_s, _, _) in zip(stars, dolan) for o in offs])
    for i, (a_s, mu_s, rate_s) in enumerate(dolan):
        xs = np.array([stars[i] + o for o in offs])
        ys = np.array([float(mp.im(sols[i * 5 + j])) for j in range(5)])
        pc = np.polyfit(xs - stars[i], ys / ys.max(), 4)
        roots = np.roots(np.polyder(pc))
        x0 = min((r.real for r in roots if abs(r.imag) < 1e-9), key=abs)
        ck.val(f"Dolan Table I, a = {a_s}: maximum growth rate M*Gamma_211 (continued fraction, from scratch)",
               np.polyval(pc, x0) * ys.max(), rate_s)
        ck.val(f"Dolan Table I, a = {a_s}: M*mu of the maximum", stars[i] + x0, mu_s)
    w = L.solve_omega(2, 1, 1, "0.42", "0.99", digits=12, method="cf", verify=True)
    ck.val("Dolan abstract: growth rate ~ 1.5e-7 at M mu = 0.42, a = 0.99 (l = m = 1)", mp.im(w), "1.5e-7",
           note=f"M omega = {mp.nstr(mp.re(w), 16)} + {mp.nstr(mp.im(w), 12)} i")

    # -------------------------------------------------------------------------
    print("\n--- F. Shipped table (LeaverTable.load()) ---")
    info = tab.info()
    print(f"    grid {info['grid'][0]} x {info['grid'][1]} Chebyshev nodes in (alpha, arcsin atilde), alpha in "
          f"{info['alpha_range']}, atilde in [0, {info['atilde_max']}]; built {info['date']} in "
          f"{info['build_wall_seconds']:.0f} s ({info['processes']} processes)")
    amin, amax, atmax = tab.domain()
    rng = np.random.default_rng(20261124)
    pts = [(float(math.exp(rng.uniform(math.log(amin), math.log(amax)))), float(rng.uniform(0, atmax)))
           for _ in range(args.points)]
    pts += [(amin, 0.0), (amax, atmax), (amin, atmax), (amax, 0.0), (0.2, 0.6039), (0.08, 0.3116)]   # corners, near thresholds
    res = pool.map(_solve_point, [(2, 1, al, a_, 300000) for (al, a_) in pts], chunksize=1)
    n_cf = sum(meth == "cf" for _, meth in res)
    print(f"    {len(pts)} test points: {n_cf} solved with Leaver's continued fraction (depth <= 3e5), "
          f"{len(pts) - n_cf} with direct integration")
    eG = eS = eE = 0.0
    for i, (al, a_) in enumerate(pts):
        Es, Gs = tab.multiplet(2, 1, al, a_)
        with mp.workdps(60):
            ex = [mp.mpc(re_, im_) for re_, im_ in res[i][0]]
            g = max(float(abs(Gs[k] / mp.im(ex[k]) - 1)) for k in range(3))
            e = max(float(abs(Es[k] - mp.re(ex[k])) / (mp.mpf(al) - mp.re(ex[k]))) for k in range(3))
            s_ = 0.0
            if a_ > 0:
                s_ = max(float(abs(tab.dE(2, 1, 1, 0, al, a_) / mp.re(ex[0] - ex[1]) - 1)),
                         float(abs(tab.dE(2, 1, 0, -1, al, a_) / mp.re(ex[1] - ex[2]) - 1)),
                         float(abs(tab.dE(2, 1, 1, -1, al, a_) / mp.re(ex[0] - ex[2]) - 1)))
        eG, eS, eE = max(eG, g), max(eS, s_), max(eE, e)
    ck.num(f"table: widths Gamma_21m at {len(pts)} random/corner off-grid points vs fresh solutions",
           eG, 0, atol=1e-7, note="max relative error (target 1e-6)")
    ck.num("table: hyperfine splittings E_21m - E_21m' at the same points (dE, all three pairs)",
           eS, 0, atol=1e-7, note="max relative error (target 1e-6)")
    ck.num("table: binding energies mu - E_21m at the same points", eE, 0, atol=1e-9,
           note="max relative error (E itself: double-precision rounding)")
    # beyond the last node (atilde_max < atilde <= 1): the documented polynomial continuation
    ext = [(0.02, 0.999), (0.3, 0.999), (0.44, 0.999), (0.05, 0.9995), (0.1, 0.9999), (0.2, 0.9999)]
    res_ext = pool.map(_solve_point, [(2, 1, al, a_, 300000) for (al, a_) in ext], chunksize=1)
    bound_G = lambda al, a_: (5e-4 if al > 0.3 else (5e-6 if a_ <= 0.999 else 2e-3))
    bound_S = lambda al: 1e-5 if al > 0.3 else 1e-6
    rows_ext, ok_ext = [], True
    for (al, a_), (sol_, _) in zip(ext, res_ext):
        Es, Gs = tab.multiplet(2, 1, al, a_)
        with mp.workdps(60):
            ex = [mp.mpc(re_, im_) for re_, im_ in sol_]
            g = max(float(abs(Gs[k] / mp.im(ex[k]) - 1)) for k in range(3))
            s_ = max(float(abs(tab.dE(2, 1, 1, 0, al, a_) / mp.re(ex[0] - ex[1]) - 1)),
                     float(abs(tab.dE(2, 1, 0, -1, al, a_) / mp.re(ex[1] - ex[2]) - 1)))
        ok_ext &= g < bound_G(al, a_) and s_ < bound_S(al)
        rows_ext.append(f"({al}, {a_}): {g:.1e}, {s_:.1e}")
    ck.true(f"table continued beyond atilde_max = {atmax} (documented accuracy): widths and splittings vs fresh "
            "solutions within 5e-6 (atilde <= 0.999) / 2e-3 (atilde <= 0.9999) and 1e-6 for alpha <= 0.3; "
            "5e-4 and 1e-5 at alpha = 0.44", ok_ext, kind="NUM ",
            note="(alpha, atilde): max rel. error of Gamma, of dE -- " + "; ".join(rows_ext))
    Es1, Gs1 = tab.multiplet(2, 1, 0.2, 1.0)
    Om1 = 0.5                                                    # Omega_+ at atilde = 1
    ck.true("table at atilde = 1: finite, and sign(Gamma_21m) = sign(m Omega_+ - E_21m) for m = 1, 0, -1",
            all(np.isfinite(Es1)) and all(np.isfinite(Gs1))
            and all((G > 0) == (m * Om1 - E > 0) for m, E, G in zip((1, 0, -1), Es1, Gs1)), kind="NUM ")

    # derivatives and threshold
    al0, at0 = 0.2173, 0.4711
    worst = 0.0
    for m in (1, 0, -1):
        E, Ea, Et = tab.E_partials(2, 1, m, al0, at0)
        h = 1e-5
        Ea_fd = (tab.E(2, 1, m, al0 + h, at0) - tab.E(2, 1, m, al0 - h, at0)) / (2 * h)
        Et_fd = (tab.E(2, 1, m, al0, at0 + h) - tab.E(2, 1, m, al0, at0 - h)) / (2 * h)
        worst = max(worst, abs(Ea - Ea_fd), abs(Et - Et_fd) / al0**5)
    ck.num("table: analytic partial derivatives of E (used for the threshold slope) = finite differences",
           worst, 0, atol=1e-8)
    worst = 0.0
    for al in (0.02, 0.1, 0.2, 0.3, 0.4):
        h = 1e-5
        fd = (tab.threshold(2, 1, 1, al + h) - tab.threshold(2, 1, 1, al - h)) / (2 * h)
        worst = max(worst, abs(tab.dthreshold_dalpha(2, 1, 1, al) / fd - 1))
        at_thr = tab.threshold(2, 1, 1, al)
        Es, Gs = tab.multiplet(2, 1, al, at_thr)
        assert abs(Gs[0]) < 1e-12 * abs(Gs[1])
    ck.num("table: d(atilde_threshold)/d(alpha) by implicit differentiation = finite difference of threshold()",
           worst, 0, atol=1e-7, note="max relative difference, alpha = 0.02 ... 0.4")
    at_od = L.Leaver(digits=10).threshold(2, 1, 1, 0.2)
    ck.num("table.threshold(2,1,1, 0.2) = Leaver().threshold (root in atilde of the on-demand Gamma_211)",
           tab.threshold(2, 1, 1, 0.2), at_od, rtol=1e-9)
    # scalar vs array evaluation, negative spin
    al_arr, at_arr = np.array([0.03, 0.2, 0.41]), np.array([0.1, -0.7, 0.99])
    Ea_, Ga_ = tab.multiplet(2, 1, al_arr, at_arr)
    worst = 0.0
    for k in range(3):
        Es, Gs = tab.multiplet(2, 1, float(al_arr[k]), float(at_arr[k]))
        worst = max(worst, max(abs(Ea_[j, k] / Es[j] - 1) for j in range(3)), max(abs(Ga_[j, k] / Gs[j] - 1) for j in range(3)))
        worst = max(worst, abs(tab.dE(2, 1, 1, 0, al_arr, at_arr)[k] / tab.dE(2, 1, 1, 0, float(al_arr[k]), float(at_arr[k])) - 1))
    Es, Gs = tab.multiplet(2, 1, 0.2, -0.7)
    Es2, Gs2 = tab.multiplet(2, 1, 0.2, 0.7)
    worst = max(worst, abs(Es[0] - Es2[2]), abs(Gs[0] / Gs2[2] - 1),
                abs(tab.dE(2, 1, 1, 0, 0.2, -0.7) - tab.dE(2, 1, -1, 0, 0.2, 0.7)) / abs(tab.dE(2, 1, -1, 0, 0.2, 0.7)))
    ck.num("table: array and scalar evaluation agree; omega_{21m}(-atilde) = omega_{21,-m}(atilde)", worst, 0, atol=1e-12)
    t0 = time.perf_counter()
    for k in range(20000):
        tab.multiplet(2, 1, 0.2 + 1e-9 * k, 0.6)
    dt = (time.perf_counter() - t0) / 20000
    ck.true("table: cost of one multiplet() call (E and Gamma for m = 1, 0, -1)", dt < 1e-4, kind="NUM ",
            note=f"{dt * 1e6:.1f} microseconds")
    rng_s = np.random.default_rng(7)
    al_r, at_r = rng_s.uniform(0.02, 0.44, 100000), rng_s.uniform(0.0, 0.998, 100000)
    al_g = np.repeat(rng_s.uniform(0.02, 0.44, 200), 500)
    t0 = time.perf_counter()
    tab.multiplet(2, 1, al_r, at_r)
    dt_r = (time.perf_counter() - t0) / al_r.size
    t0 = time.perf_counter()
    tab.multiplet(2, 1, al_g, at_r)
    dt_g = (time.perf_counter() - t0) / al_g.size
    ck.true("table: vectorised multiplet() on arrays of 1e5 points (distinct alpha / 200 distinct alpha)",
            dt_r < 2e-5 and dt_g < 2e-5, kind="NUM ", note=f"{dt_r * 1e6:.2f} / {dt_g * 1e6:.2f} microseconds per point")
    ck.true("table: l = 0 states fall back to the analytic (Detweiler) spectrum",
            tab.Gamma(2, 0, 0, 0.2, 0.6) == det_mu.Gamma(2, 0, 0, 0.2, 0.6)
            and tab.E(1, 0, 0, 0.2, 0.6) == det_mu.E(1, 0, 0, 0.2, 0.6), kind="NUM ")

    # -------------------------------------------------------------------------
    print("\n--- G. Numbers for the paper: the |211> superradiant threshold ---")
    alist = [0.02, 0.05, 0.08, 0.1, 0.2, 0.3]
    thr = [tab.threshold(2, 1, 1, al) for al in alist]
    sols = solve_all([(2, 1, m, al, a_, 12, "auto") for al, a_ in zip(alist, thr) for m in (1, 0, -1)])
    print("    alpha   atilde_thr(Leaver)  eqn:threshold   ratio  | T_lt/M (Leaver)  eqn:T_lt    ratio  |"
          " T_abs/M (Leaver)  eqn:T-abs    ratio  | Gamma_21-1/Gamma_210 | (E210-E21-1)/(E211-E210)")
    worst = 0.0
    rows = {}
    for i, (al, a_) in enumerate(zip(alist, thr)):
        w1, w0, wm = sols[3 * i: 3 * i + 3]
        with mp.workdps(60):
            T_lt = float(1 / mp.re(w1 - w0))
            T_abs = float(1 / abs(mp.im(w0)))
            rat = float(mp.im(wm) / mp.im(w0))
            worst = max(worst, float(abs(mp.im(w1) / mp.im(w0))))
        Es, Gs = tab.multiplet(2, 1, al, a_)
        with mp.workdps(60):
            asym = float(mp.re(w0 - wm) / mp.re(w1 - w0))
        tab_err = max(abs(1 / tab.dE(2, 1, 1, 0, al, a_) / T_lt - 1), abs(1 / abs(Gs[1]) / T_abs - 1),
                      abs(Gs[2] / Gs[1] / rat - 1))
        T_lt_paper = 3 * (1 + 4 * al**2) / al**7                  # eqn:T_lt, |211>
        T_abs_paper = 12 * (1 + 4 * al**2) / al**10               # eqn:T-abs-explicit, |211>
        a_paper = threshold_analytic(1, al)                       # eqn:threshold
        rows[al] = (a_, a_paper, T_lt, T_lt_paper, T_abs, T_abs_paper, rat, tab_err)
        print(f"    {al:<6}  {a_:.10f}        {a_paper:.10f}   {a_ / a_paper:.4f} | {T_lt:.6e}    {T_lt_paper:.4e}  "
              f"{T_lt_paper / T_lt:.4f} | {T_abs:.6e}     {T_abs_paper:.4e}  {T_abs_paper / T_abs:.4f} | {rat:.5f}"
              f"   | {asym:.4f}")
    ck.num("on-threshold numbers: direct solutions at (alpha, atilde_thr) reproduce the table and have Gamma_211 = 0",
           max(max(r[7] for r in rows.values()), worst), 0, atol=1e-6,
           note=f"max rel. deviation of T_lt, T_abs, Gamma ratio; |Gamma_211/Gamma_210| <= {worst:.1e}")

    # accuracy of the analytic formulae along the threshold, as functions of alpha (table)
    def errors(al):
        a_ = tab.threshold(2, 1, 1, al)
        Es, Gs = tab.multiplet(2, 1, al, a_)
        return (threshold_analytic(1, al) / a_ - 1,                               # eqn:threshold
                3 * (1 + 4 * al**2) / al**7 * tab.dE(2, 1, 1, 0, al, a_) - 1,     # eqn:T_lt / exact - 1
                12 * (1 + 4 * al**2) / al**10 * abs(Gs[1]) - 1)                   # eqn:T-abs-explicit / exact - 1

    print("    relative error of the analytic expressions on the |211> threshold (formula/exact - 1):")
    print("      alpha    eqn:threshold   eqn:T_lt    eqn:T-abs-explicit")
    for al in (0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4):
        e = errors(al)
        print(f"      {al:<6}   {e[0]:+.4f}        {e[1]:+.4f}     {e[2]:+.4f}")
    a10_abs = brentq(lambda al: errors(al)[2] - 0.10, 0.0101, 0.2)
    a10_lt = brentq(lambda al: abs(errors(al)[1]) - 0.10, 0.0101, 0.3)
    print(f"    eqn:T-abs-explicit (|211>) overestimates T_abs by 10% at alpha = {a10_abs:.4f}; "
          f"eqn:T_lt (|211>) is off by 10% at alpha = {a10_lt:.4f}")
    ck.val("Sec. 2.3 (below eqn:T-abs-explicit): 'an error of less than 10% requires alpha <~ 0.05' -- "
           "alpha at which eqn:T-abs-explicit (|211>) is off by 10%", a10_abs, "0.05")
    ck.true("Sec. 6 (below eqn:ratio-unlocked-merger): Detweiler's approximation underestimates the decay rate "
            "|Gamma_210| on the |211> threshold, for all alpha in the table",
            all(errors(al)[2] > 0 for al in np.linspace(amin, min(amax, 0.449), 200)), kind="NUM ",
            note=f"T_abs(eqn:T-abs-explicit)/T_abs(Leaver) = {1 + errors(0.1)[2]:.3f}, {1 + errors(0.2)[2]:.3f}, "
                 f"{1 + errors(0.3)[2]:.3f} at alpha = 0.1, 0.2, 0.3")
    # eqn:kappa: analytic prefactor vs the exact threshold slope
    print("    eqn:kappa, (1 - (mu/m) dS/dM)^-1 on the |211> threshold: exact (Leaver) vs analytic")
    for al in (0.05, 0.1, 0.2, 0.3):
        k_exact = tab.kappa_threshold(2, 1, 1, al)
        k_paper = (1 + 4 * al**2) ** 2 / (1 - 4 * al**2)          # eqn:kappa, m_a = 1
        print(f"      alpha = {al:<5}: exact {k_exact:.5f}   eqn:kappa {k_paper:.5f}   ratio {k_paper / k_exact:.4f}")
    k0 = tab.kappa_threshold(2, 1, 1, 0.0101)
    ck.num("eqn:kappa: exact prefactor from the Leaver threshold -> analytic expression at small alpha (alpha = 0.0101)",
           k0, (1 + 4 * 0.0101**2) ** 2 / (1 - 4 * 0.0101**2), rtol=2e-4,
           note="first neglected correction O(alpha^3): eqn:kappa uses eqn:threshold, i.e. E_211 = mu")
    # -------------------------------------------------------------------------
    if os.path.exists(L.LeaverTable.path(3, 2)):
        print("\n--- H. The (3,2) quintuplet: shipped table and the |322> threshold ---")
        t32 = L.LeaverTable.load((3, 2))
        i32 = t32.info(3, 2)
        amin, amax, atmax = t32.domain(3, 2)
        print(f"    grid {i32['grid'][0]} x {i32['grid'][1]}, alpha in {i32['alpha_range']}, atilde in [0, {atmax}]; "
              f"built in {i32['build_wall_seconds']:.0f} s ({i32['processes']} processes)")
        pts = [(float(math.exp(rng.uniform(math.log(amin), math.log(amax)))), float(rng.uniform(0, atmax)))
               for _ in range(max(4, args.points // 2))] + [(0.3, 0.553), (amax, atmax)]
        res = pool.map(_solve_point, [(3, 2, al, a_, 300000) for (al, a_) in pts], chunksize=1)
        eG = eS = eE = 0.0
        ms = [2, 1, 0, -1, -2]
        for i, (al, a_) in enumerate(pts):
            Es, Gs = t32.multiplet(3, 2, al, a_)
            with mp.workdps(80):
                ex = [mp.mpc(re_, im_) for re_, im_ in res[i][0]]
                eG = max(eG, max(float(abs(Gs[k] / mp.im(ex[k]) - 1)) for k in range(5)))
                eE = max(eE, max(float(abs(Es[k] - mp.re(ex[k])) / (mp.mpf(al) - mp.re(ex[k]))) for k in range(5)))
                eS = max(eS, max(float(abs(t32.dE(3, 2, ms[k], ms[k + 1], al, a_) / mp.re(ex[k] - ex[k + 1]) - 1))
                                 for k in range(4)))
        ck.num(f"(3,2) table: widths Gamma_32m at {len(pts)} random off-grid points vs fresh solutions",
               eG, 0, atol=1e-7, note="max relative error (target 1e-6)")
        ck.num("(3,2) table: hyperfine splittings E_32m - E_32,m-1 at the same points", eS, 0, atol=1e-7,
               note="max relative error (target 1e-6)")
        ck.num("(3,2) table: binding energies mu - E_32m at the same points", eE, 0, atol=1e-9)
        ck.true("(3,2) table build: node solutions with continued-fraction depth <= "
                f"{i32['cf_crosscheck_depth']} are roots of the continued fraction "
                f"({i32['cf_crosscheck_nodes']} of {i32['grid'][0] * i32['grid'][1] * 5} solutions)",
                i32["cf_crosscheck_max_shift_over_gamma"] < 1e-10, kind="NUM ",
                note=f"max |omega_CF - omega_direct|/|Gamma| = {i32['cf_crosscheck_max_shift_over_gamma']:.1e}")

        def errors322(al):
            a_ = t32.threshold(3, 2, 2, al)
            Es, Gs = t32.multiplet(3, 2, al, a_)
            T_lt_paper = 405 * (1 + al**2) / (4 * al**7)                                         # eqn:T_lt, |322>
            T_abs_paper = 5 * 3**11 / (2**5 * al**14) * (1 + al**2) ** 3 / (1 - al**2 + al**4)   # eqn:T-abs-explicit, |322>
            return (threshold_analytic(2, al) / a_ - 1, T_lt_paper * t32.dE(3, 2, 2, 1, al, a_) - 1,
                    T_abs_paper * abs(Gs[1]) - 1, a_, 1 / t32.dE(3, 2, 2, 1, al, a_), 1 / abs(Gs[1]), Gs[2] / Gs[1])

        print("    on the |322> threshold (Gamma_322 = 0):")
        print("    [T_lt = 1/(E_322 - E_321), T_abs = 1/|Gamma_321|; eqn:threshold = 2 alpha/(1 + alpha^2)]")
        print("    alpha   atilde_thr(Leaver)  eqn:threshold/exact | T_lt/M (Leaver)  eqn:T_lt/exact |"
              " T_abs/M (Leaver)  eqn:T-abs/exact | Gamma_320/Gamma_321")
        for al in (0.02, 0.05, 0.08, 0.1, 0.2, 0.3, 0.4):
            e = errors322(al)
            print(f"    {al:<6}  {e[3]:.10f}        {1 + e[0]:.4f}              | {e[4]:.6e}    {1 + e[1]:.4f}         "
                  f"| {e[5]:.6e}     {1 + e[2]:.4f}          | {e[6]:.5f}")
        a10 = brentq(lambda al: abs(errors322(al)[2]) - 0.10, amin * 1.01, 0.4)
        a10_lt = brentq(lambda al: abs(errors322(al)[1]) - 0.10, amin * 1.01, amax * 0.999)
        print(f"    eqn:T-abs-explicit (|322>) is off by 10% at alpha = {a10:.4f}; eqn:T_lt (|322>) at alpha = {a10_lt:.4f}")
        ck.true("Sec. 2.3: 'an error of less than 10% requires alpha <~ 0.05' -- for |322> eqn:T-abs-explicit is "
                "within 10% up to alpha = 0.068 (the quoted 0.05 is the |211> value; at alpha = 0.05 the |322> error is 5.6%)",
                0.06 < a10 < 0.075 and 0.05 < errors322(0.05)[2] < 0.06, kind="NUM ",
                note=f"10% at alpha = {a10:.4f}; error at alpha = 0.05: {errors322(0.05)[2]:+.3f}")
    else:
        print("\n(no shipped (3,2) table: section H skipped)")
    pool.close()
    return ck.summary()


if __name__ == "__main__":
    raise SystemExit(main())
