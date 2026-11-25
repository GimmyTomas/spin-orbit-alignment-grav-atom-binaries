#!/usr/bin/env python3
"""Numerical validation of the reduced equations, final states and timescales.

Covers ``gravatom.timescales``, ``gravatom.locked``, ``gravatom.unlocked`` and
``gravatom.alignment_merger`` (Secs. 2.3, 3, 4, 5.1, 6 of the paper).  Every
check compares two computations with independent content, e.g. integrating a
reduced flow vs. the closed-form endpoint from conservation laws, a printed
formula vs. the same quantity assembled from definitions, a rate vs. finite
differences of the conserved geometry.  Quoted numbers use ``Checker.val``.

Run:  python validation/validate_reduced.py      (exit code 0 iff all pass)
"""
from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "symbolic"))

import numpy as np                                   # noqa: E402
from scipy.integrate import solve_ivp, quad         # noqa: E402
from scipy.linalg import expm                       # noqa: E402
from scipy.optimize import brentq                   # noqa: E402
from scipy.special import genlaguerre, lpmv, roots_legendre  # noqa: E402

from checklib.verify import Checker                 # noqa: E402
from gravatom import timescales as ts               # noqa: E402
from gravatom import locked as lk                   # noqa: E402
from gravatom import unlocked as ul                 # noqa: E402
from gravatom import alignment_merger as am         # noqa: E402
from gravatom.spectrum import Detweiler, threshold_analytic  # noqa: E402

np.seterr(all="ignore")
ck = Checker("validate_reduced -- reduced flows, endpoints, timescales (Secs. 2.3, 3, 4, 5.1, 6)")
DET = Detweiler(E_in_Gamma="mu")

# -----------------------------------------------------------------------------
# Numbers quoted in the paper that the checks compare against (strings keep the
# printed digits; the comment gives the equation label and where it is printed).
# Update here when the paper is revised.
# -----------------------------------------------------------------------------
PRINTED = {
    "T_lt_prefactor_yr": {st: f"{v:.3g}" for st, v in ts.T_LT_PREFACTOR_YR.items()},     # eqn:T_lt, Sec. 2.3
    "T_abs_prefactor_yr": {st: f"{v:.3g}" for st, v in ts.T_ABS_PREFACTOR_YR.items()},   # eqn:T-abs-explicit, Sec. 2.3
    "T_tidal_prefactor_yr": "1.25e-5",                    # eqn:T_tidal, Sec. 2.3
    "timescales_ratio": {"211": "0.0293", "322": "0.989"},  # eqn:timescales-ratio, Sec. 2.3
    "a_hyperfine": "3.8e3",                               # eqn:a-hyperfine, Sec. 2.2
    "X0_max": {0.1: "0.078", 0.2: "0.107"},               # eq:X_0_max, caption of fig:final-state
    "C3": {"211": "2.6", "322": "12"},                    # below eqn:T_align-small, Sec. 3.6
    "T_align_explicit_yr": {"211": "2.6e-3", "322": "0.37"},   # eqn:T-align-explicit, Sec. 3.6
    "Omegaz_Tlt_first": "0.0414",                         # eqn:Omegaz-Tlt-expanded, Sec. 3.6
    "Omegaz_Tlt_second": "3.75e-4",                       # eqn:Omegaz-Tlt-expanded, Sec. 3.6
    "ratio_crossover": "0.035",                           # eqn:ratio-crossover-merger, Sec. 6
    "ratio_strong_min": "0.40",                           # eqn:ratio-strong-min, Sec. 6
    # Table 1 (tab:runs) and Sec. 5.1
    "locked": {"alignment": dict(X0=0.08, cosb0=0.85, q="1.02", a="1144", final=("X_f", "0.024")),
               "exhaustion": dict(X0=0.08, cosb0=0.65, q="1.02", a="1144", final=("cosbeta_f", "0.83")),
               "anti-alignment": dict(X0=0.10, cosb0=-0.92, q="1.08", a="1176", final=("X_f", "0.063"))},
    "B0": "0.04", "Tlt_over_Ttidal": "0.02",
    "unlocked": {"alignment": dict(X0=0.0128, cosb0=0.75, par="4.2", final="0.010"),
                 "exhaustion": dict(X0=0.0018, cosb0=-0.9, par="0.60", final=None),
                 "orbit flip #1": dict(X0=0.01, cosb0=-0.9, par="3.3", final="0.0029"),
                 "orbit flip #2": dict(X0=0.006, cosb0=-0.6, par="2.0", final=None)},
    "unlocked_q": "0.0017", "unlocked_a": "459", "S0_over_L": "8.3",
    "a_over_rc_locked": "46", "a_over_rc_unlocked": "3",
}
#: What the stated definitions give, rounded as in the paper, for the entries
#: that are not reproduced to the printed digits (each is gated below on this
#: value through two routes, and a [NOTE] records both numbers).
RECOMPUTED = {
    "Omegaz_Tlt_first": "0.0417",
    "locked_q_a": {"alignment": ("1.01", "1148"), "exhaustion": ("1.01", "1148"), "anti-alignment": ("1.08", "1180")},
    "unlocked_a": "460",
}


def close(label, a, b, rtol, note="", atol=0.0):
    """Array identity ``a == b``: max over entries of ``|a-b| / (atol/rtol + |b|)`` <= ``rtol``."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    err = float(np.max(np.abs(a - b) / np.maximum(np.abs(b) + atol / rtol, 1e-300)))
    ok = bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b))) and err <= rtol
    return ck.true(label, ok, kind="NUM ",
                   note=(note + "; " if note else "") + f"max rel.err {err:.2e} (tol {rtol:.0e}"
                   + (f", atol {atol:.0e}" if atol else "") + ")")


def info(msg):
    print(f"       info: {msg}")


# =============================================================================
print("\n--- 1. Coefficients and basic timescales (Sec. 2.3) -------------------------")
# 1a. C from the hydrogenic <r^2> and the angular average of 3cos^2-1 (quadrature)
def r2_hydrogen(n, l):
    norm = (2.0 / n) ** 3 * math.factorial(n - l - 1) / (2 * n * math.factorial(n + l))
    Lg = genlaguerre(n - l - 1, 2 * l + 1)
    R2 = lambda r: norm * math.exp(-2 * r / n) * (2 * r / n) ** (2 * l) * Lg(2 * r / n) ** 2
    return quad(lambda r: r**4 * R2(r), 0, np.inf, limit=200)[0], quad(lambda r: r**2 * R2(r), 0, np.inf)[0]


xg, wg = roots_legendre(40)


def ang(l, m):  # <l m| 3 cos^2(theta) - 1 |l m>
    P = lpmv(abs(m), l, xg)
    nrm = (2 * l + 1) / 2 * math.factorial(l - abs(m)) / math.factorial(l + abs(m))
    return nrm * np.sum(wg * P**2 * (3 * xg**2 - 1))


for (n, l) in [(2, 1), (3, 2), (4, 2), (4, 3), (5, 3)]:
    r2, nr = r2_hydrogen(n, l)
    C_quad = -0.25 * r2 / nr * (ang(l, 1) - ang(l, 0))
    ok = ck.num(f"C(n={n},l={l}) from <r^2> and <3cos^2-1> quadrature vs tidal_C", C_quad, ts.tidal_C(n, l), rtol=1e-10)
    # L_{z'}^2 structure: the diagonal must be A - C m'^2/T (check m' = 2 too)
    if l >= 2:
        ck.num(f"C(n={n},l={l}) from the m'=2 vs m'=0 diagonal (quadratic in m', eqn:Vbar-L*)",
               -0.25 * r2 / nr * (ang(l, 2) - ang(l, 0)) / 4, ts.tidal_C(n, l), rtol=1e-10)
for st, (n, l) in [("211", (2, 1)), ("322", (3, 2))]:
    C1p, C2p, Cp = ts.TIDAL_COEFFICIENTS[st]
    close(f"eqn:tidal-coefficients |{st}> (C1, C2, C) vs quadrature-derived C and the formulas below eqn:Vb1a-Vb2a",
          [ts.tidal_C1(n, l), ts.tidal_C2(n, l), ts.tidal_C(n, l)], [C1p, C2p, Cp], 1e-12)

# 1b. C1, C2 formulas from explicit L_{z'}^2 matrices (general l)
def Lmats(l):
    ms = np.arange(l, -l - 1, -1)
    dim = 2 * l + 1
    Lp = np.zeros((dim, dim))
    for j, m in enumerate(ms):
        if m + 1 <= l:
            Lp[j - 1, j] = math.sqrt(l * (l + 1) - m * (m + 1))
    Lx = (Lp + Lp.T) / 2
    Ly = (Lp - Lp.T) / 2j
    return Lx, Ly, np.diag(ms.astype(float))


for l in (1, 2, 3, 4):
    Lx, Ly, Lz = Lmats(l)
    b = 0.7
    Lzp = Lz * math.cos(b) + Lx * math.sin(b)
    V = -(Lzp @ Lzp)                              # V-bar * T_tidal / C (eqn:Vbar-L*)
    C = 1.0
    got = [V[1, 0], V[2, 0] if l >= 1 else 0.0, V[3, 0] if l >= 2 else 0.0]
    want = [-ts.tidal_C1(2 if l == 1 else l + 1, l) / ts.tidal_C(2 if l == 1 else l + 1, l) * math.sin(b) * math.cos(b),
            -ts.tidal_C2(2 if l == 1 else l + 1, l) / ts.tidal_C(2 if l == 1 else l + 1, l) * math.sin(b) ** 2, 0.0]
    ck.true(f"eqn:Vb1a-Vb2a for l_a=m_a={l}: (L_z'^2)_(b1 a), (b2 a) match C1/C, C2/C; (b3 a) = 0",
            np.allclose(got, want, rtol=1e-13, atol=1e-13), kind="NUM ")

# 1c,d. T_lt and T_abs: definitions through the Detweiler spectrum vs explicit forms
alphas = np.linspace(0.02, 0.45, 44)
for st, (n, l) in [("211", (2, 1)), ("322", (3, 2))]:
    close(f"eqn:T_lt |{st}>: 1/(E_a - E_b1) on eqn:threshold (Detweiler) vs explicit form",
          ts.T_lt_threshold(alphas, n, l), ts.T_lt_explicit(alphas, st), 1e-13)
    close(f"eqn:T-abs-explicit |{st}>: 1/|Gamma_b1| at Gamma_a = 0 (eqn:Gamma_nlm, E=mu) vs explicit form",
          ts.T_abs(alphas, n, l), ts.T_abs_explicit(alphas, st), 1e-12)
ats = np.linspace(0.1, 0.99, 7)[:, None]
close("eqn:T_lt second expression M n^3 l(l+1/2)(l+1)/(2 atilde alpha^6) vs 1/dE (any spin)",
      ts.T_lt_detweiler(alphas[None, :], ats, 3, 2), ts.T_lt(alphas[None, :], ats, 3, 2), 1e-13)
for st, (n, l) in [("211", (2, 1)), ("322", (3, 2))]:
    corr = (1 + 4 * 0.04) if st == "211" else (1 + 0.04)
    ck.val(f"eqn:T_lt |{st}> prefactor [yr] (alpha=0.2, M=10 Msun)",
           ts.to_years(ts.T_lt_threshold(0.2, n, l)) / corr, PRINTED["T_lt_prefactor_yr"][st])
    corr = (1 + 4 * 0.04) if st == "211" else (1 + 0.04) ** 3 / (1 - 0.04 + 0.0016)
    ck.val(f"eqn:T-abs-explicit |{st}> prefactor [yr]", ts.to_years(ts.T_abs(0.2, n, l)) / corr,
           PRINTED["T_abs_prefactor_yr"][st])
ck.val("eqn:T_tidal prefactor [yr] (alpha=0.2, a=1e3 M, q=1)", ts.to_years(ts.T_tidal(0.2, 1.0, 1e3)),
       PRINTED["T_tidal_prefactor_yr"])
ck.val("eqn:timescales-ratio |211> coefficient", ts.timescales_ratio(0.2, 1, 1e3) / 1.16,
       PRINTED["timescales_ratio"]["211"])
ck.val("eqn:timescales-ratio |322> coefficient", ts.timescales_ratio(0.2, 1, 1e3, n=3, l=2) / 1.04,
       PRINTED["timescales_ratio"]["322"])
ck.val("eqn:a-hyperfine coefficient [M] (definition, q=X=0, alpha=0.2)", ts.a_hyperfine(0.2, 0.0) / 1.16 ** (2 / 3),
       PRINTED["a_hyperfine"])
close("eqn:a-hyperfine: definition / printed is alpha-independent (= 3804.6/3800)",
      ts.a_hyperfine(alphas, 0.3, 0.05) / ts.a_hyperfine_printed(alphas, 0.3, 0.05),
      np.full_like(alphas, float(ts.a_hyperfine(0.2, 0, 0) / ts.a_hyperfine_printed(0.2, 0, 0))), 1e-12)

# =============================================================================
print("\n--- 2. Locked co-precession: threshold drift and reduced flow (Secs. 3.1-3.4) --")
# 2a. kappa: eqn:kappa vs finite-difference dS/dM along the analytic threshold
for m in (1, 2):
    al = np.linspace(0.03, 0.45 * m, 20)
    h = 1e-5
    S_of_M = lambda Mv, mu: threshold_analytic(m, mu * Mv) * Mv**2
    dSdM = (S_of_M(1 + h, al) - S_of_M(1 - h, al)) / (2 * h)       # M = 1, mu = alpha
    close(f"eqn:kappa (m_a={m}): (1 - (mu/m) dS/dM)^-1 by finite differences vs closed form",
          1 / (1 - al / m * dSdM), lk.kappa_analytic(al, m), 1e-8)

# reference locked systems (Table 1 parameters, Detweiler spectrum)
LOCKED_RUNS = {}
for name, X0, cb0 in [("alignment", 0.08, 0.85), ("exhaustion", 0.08, 0.65), ("anti-alignment", 0.10, -0.92)]:
    q, a = ts.solve_locked_orbit(0.2, X0, 0.04, 0.02)
    LOCKED_RUNS[name] = lk.Locked(0.2, X0, cb0, q, a)
ref = LOCKED_RUNS["exhaustion"]

# 2b. eqn:dotX-reduced vs a direct solve of eqn:dotM-adiabatic, eqn:dotS-adiabatic + threshold constraint
Xs = np.array([0.07, 0.04, 0.01])
for sysm in (ref, lk.Locked(0.15, 0.06, 0.3, 0.05, 400.0, n=3, l=2)):
    m = sysm.m
    out = []
    for X in Xs * sysm.X0 / 0.08:
        cb1, cb2 = sysm.populations(X)
        G1, G2 = float(sysm.Gamma_b(X, 1)), float(sysm.Gamma_b(X, 2))
        M, Mc, mu = float(sysm.M(X)), float(X * sysm.M(X)), sysm.mu
        h = 1e-6
        Sfun = lambda Mv: float(sysm.thr(mu * Mv)) * Mv**2
        dSdM = (Sfun(M * (1 + h)) - Sfun(M * (1 - h))) / (2 * M * h)
        r1, r2 = float(abs(cb1) ** 2), float(abs(cb2) ** 2)
        # unknowns (Gamma_a, Mdot):  Mdot + 2Mc Gamma_a = -2Mc(G1 r1 + G2 r2)
        #                           dSdM Mdot + (2Mc/mu) m Gamma_a = -(2Mc/mu)((m-1)G1 r1 + (m-2)G2 r2)
        A = np.array([[2 * Mc, 1.0], [2 * Mc * m / mu, dSdM]])
        rhs = np.array([-2 * Mc * (G1 * r1 + G2 * r2), -2 * Mc / mu * ((m - 1) * G1 * r1 + (m - 2) * G2 * r2)])
        Mdot = np.linalg.solve(A, rhs)[1]
        out.append([-(1 + X) * Mdot / M, float(sysm.Xdot(X))])
    out = np.array(out)
    close(f"eqn:dotX-reduced (|{sysm.n}{sysm.l}{sysm.m}>) vs 2x2 solve of eqn:dotM-adiabatic/eqn:dotS-adiabatic "
          f"with Sdot = dS/dM|_thr Mdot (numerical dS/dM)", out[:, 1], out[:, 0], 1e-7)

# 2c. eqn:locked-populations vs the exact self-consistent solution with the Gamma terms of eqn:tau_x/eqn:tau_y
def cb1_exact(sysm, X, scale=1.0):
    """Solve c_b1 (E_a - E_b1 - Omega_z - i Gamma_b1) = V_b1a with the torque feedback of eqn:mathcal-V,
    the torques from eqn:tau_x/eqn:tau_y *including* Gamma_b1 (Gamma_a = 0), c_a = 1.
    ``scale`` multiplies Gamma_b1 (to test the O(T_lt/T_abs) scaling)."""
    m = sysm.m
    cb = float(sysm.cosbeta(X))
    sb = math.sqrt(1 - cb * cb)
    dE = 1 / float(sysm.T_lt(X))
    G1 = scale * float(sysm.Gamma_b(X, 1))
    Om = float(sysm.Omega_z(X, cb))
    Vbar = -sysm.C1 / float(sysm.T_tidal(X)) * sb * cb
    k = float(sysm.S_c(X) / sysm.S(X)) / m * math.sqrt(2 * m) * math.sqrt(m / 2)   # (M_c0/mu) sqrt(2m) sqrt(m/2)/S
    # tau_y - i tau_x = -(Mc0/mu) sqrt(2m) [dE (Re z + i Im z) ... ] written for z = x + i y:
    #   tau_x = -(Mc0/mu)sqrt(2m)[-dE y + G1 x],  tau_y = -(Mc0/mu)sqrt(2m)[dE x + G1 y]
    #   z (dE - Om - i G1) = Vbar + sqrt(m/2)(tau_y - i tau_x)/S
    def resid(v):
        x, y = v
        tx = -(-dE * y + G1 * x)
        ty = -(dE * x + G1 * y)
        lhs = complex(x, y) * complex(dE - Om, -G1)
        rhs = Vbar + k * complex(ty, -tx)
        return lhs - rhs
    # linear in (x, y): build the real 2x2 system
    r0 = resid((0, 0)); rx = resid((1, 0)) - r0; ry = resid((0, 1)) - r0
    Mm = np.array([[rx.real, ry.real], [rx.imag, ry.imag]])
    x, y = np.linalg.solve(Mm, [-r0.real, -r0.imag])
    return complex(x, y)


X = 0.05
z1 = cb1_exact(ref, X)
z_half = cb1_exact(ref, X, 0.5)
pop = float(ref.populations(X)[0])
eps = float(ref.T_lt(X) / ref.T_abs(X))
d1, d_half = abs(z1 - pop) / abs(pop), abs(z_half - pop) / abs(pop)
ck.true("eqn:locked-populations c_b1 vs exact self-consistent solution with Gamma in eqn:tau_x/eqn:tau_y: "
        "relative difference O(T_lt/T_abs) and halves when Gamma_b1 is halved",
        d1 < 5 * eps and abs(d_half / d1 - 0.5) < 0.02, kind="NUM ",
        note=f"rel.diff {d1:.2e}, T_lt/T_abs = {eps:.2e}, ratio after halving {d_half / d1:.3f}")
ck.true("eqn:tau_y_simple / eqn:locked-populations: c_a* c_b1 real at leading order (tau_x = 0)",
        abs(z1.imag / z1.real) < 5 * eps, kind="NUM ", note=f"|Im/Re| = {abs(z1.imag / z1.real):.2e}")

# 2d. integrating the reduced flow reproduces the closed-form endpoints (three outcome classes)
for name, sysm in LOCKED_RUNS.items():
    tr = sysm.integrate()
    f = sysm.final_state()
    expect = {"alignment": lk.ALIGN, "exhaustion": lk.EXHAUST, "anti-alignment": lk.ANTI}[name]
    ck.true(f"locked {name} run (alpha0=0.2, B0=0.04): closed-form outcome is {name}", f.outcome == expect)
    if f.outcome == lk.EXHAUST:
        close(f"locked {name}: integrated cos(beta) at X -> 0 vs eqn:betaf-locked", tr.cosbeta[-1], f.cosbeta_f, 1e-8,
              note=f"X_end = {tr.X[-1]:.1e}")
    else:
        close(f"locked {name}: integrated X(t_end) vs eqn:Xf-locked, and |cos beta| -> 1",
              [tr.X[-1], abs(tr.cosbeta[-1])], [f.X_f, 1.0], 1e-8, note=f"status {tr.status}")
    info(f"{name}: X_f = {f.X_f:.4f}, cos b_f = {f.cosbeta_f:.4f}, t_end = {tr.t_end / sysm.T_align():.1f} T_align,0 (Detweiler)")
# endpoints are independent of kappa / Omega_z / geodetic options and of the integrator path
for opts in [dict(kappa="numeric"), dict(omega_z=False), dict(geodetic=False), dict(n=3, l=2)]:
    s = lk.Locked(0.12, 0.05, 0.4, 0.3, 900.0, **opts)
    tr, f = s.integrate(), s.final_state()
    val = tr.X[-1] if f.outcome != lk.EXHAUST else tr.cosbeta[-1]
    ref_v = f.X_f if f.outcome != lk.EXHAUST else f.cosbeta_f
    close(f"locked endpoint by integration vs closed form with options {opts} ({lk.OUTCOME_NAMES[f.outcome]})", val, ref_v, 1e-7)
for B0, cb0 in [(0.0, -0.8), (5.0, -0.3), (1.0, 0.2)]:
    s = lk.Locked(0.1, 0.05, cb0, 1.0, 2e4, B0=B0)       # T_lt/T_tidal ~ 4e-3 (locked regime)
    s.q, s.a = 1.0, 2e4
    tr, f = s.integrate(), s.final_state()
    val = tr.X[-1] if f.outcome != lk.EXHAUST else tr.cosbeta[-1]
    ref_v = f.X_f if f.outcome != lk.EXHAUST else f.cosbeta_f
    close(f"locked endpoint, B0 = {B0}, cos b0 = {cb0} ({lk.OUTCOME_NAMES[f.outcome]}): integration vs closed form", val, ref_v, 1e-7)

# 2e. independent integration of beta with eqn:dotbeta-reduced: K (eqn:Scons) conserved, beta = algebraic map
for name in ("alignment", "anti-alignment", "exhaustion"):
    s = LOCKED_RUNS[name]
    def rhs(t, y, s=s):
        X, b = math.exp(y[0]), y[1]
        cb = math.cos(b)
        return [float(s.Xdot(X, cb)) / X, float(s.betadot(X, "printed", cb))]
    T = 6 * float(s.T_align())
    sol = solve_ivp(rhs, (0, T), [math.log(s.X0), math.acos(s.cosbeta0)], method="DOP853", rtol=1e-11, atol=1e-13,
                    dense_output=True)
    tt = np.linspace(0, T, 200)
    Xt, bt = np.exp(sol.sol(tt)[0]), sol.sol(tt)[1]
    Sig = s.Sigma(Xt)
    K = Sig * np.cos(bt) + Sig**2 * s.invL / 2
    close(f"locked {name}: K = (S+S_c)cos b + (S+S_c)^2/(2L) (eqn:Scons) conserved when beta is integrated with "
          "eqn:dotbeta-reduced", K, np.full_like(K, K[0]), 2e-9)
    close(f"locked {name}: integrated beta(t) vs eqn:cosbeta-reduced at the same X(t)",
          np.cos(bt), s.cosbeta(Xt, clip=False), 2e-9)

# 2f. eqn:dotbeta-reduced vs finite differences of eqn:cosbeta-reduced along the X(t) flow
s = LOCKED_RUNS["alignment"]
tr = s.integrate()
tt = np.linspace(0.05, 2.0, 25) * float(s.T_align())
h = 1e-4 * float(s.T_align())
Xp, Xm = np.exp(tr.solver.sol(tt + h)[0]), np.exp(tr.solver.sol(tt - h)[0])
bfd = (np.arccos(s.cosbeta(Xp)) - np.arccos(s.cosbeta(Xm))) / (2 * h)
close("eqn:dotbeta-reduced (second line) vs finite differences of eqn:cosbeta-reduced along the integrated flow",
      s.betadot(np.exp(tr.solver.sol(tt)[0])), bfd, 1e-6)
close("eqn:dotbeta-reduced: first line (with eqn:kappa) = second line",
      s.betadot(tr.X[5:-5], "first"), s.betadot(tr.X[5:-5], "printed"), 1e-12)

# 2g. eqn:S+Sc-decreases and the area/mass statements of Sec. 3.3 along the trajectory
Xt = np.exp(tr.solver.sol(tt)[0])
Sfd = (s.Sigma(Xp) - s.Sigma(Xm)) / (2 * h)
Mdot = -s.M(Xt) * s.Xdot(Xt) / (1 + Xt)
m, al = s.m, s.alpha(Xt)
close("eqn:S+Sc-decreases: d(S+S_c)/dt (finite differences) vs -m^3(m^2-4a^2)/(mu(m^2+4a^2)^2) Mdot",
      -m**3 * (m * m - 4 * al**2) / (s.mu * (m * m + 4 * al**2) ** 2) * Mdot, Sfd, 1e-6)
ck.true("Sec. 3.3: along threshold drift Mdot > 0 and S + S_c decreases (all three locked runs, up to 1e-10 "
        "dense-output noise at convergence)",
        all(np.all(np.diff(r.integrate().M) >= -1e-10) and np.all(np.diff(r.Sigma(r.integrate().X)) <= 1e-10)
            and r.Xdot(r.X0) < 0 for r in LOCKED_RUNS.values()), kind="NUM ")

# 2h. sign of eqn:dotbeta-reduced
grid_ok = True
for B0 in (0.0, 0.5, 3.0):
    s2 = lk.Locked(0.15, 0.06, -0.5, 0.5, 2000.0, B0=B0)
    s2.q, s2.a = 0.5, 2000.0
    for cb in np.linspace(-0.95, 0.95, 39):
        bd = float(s2.betadot(0.03, "printed", cb))
        crit = cb + float(s2.Sigma(0.03)) * s2.invL
        if abs(crit) > 1e-9 and np.sign(bd) != -np.sign(crit):
            grid_ok = False
ck.true("Sec. 3.4: beta decreases iff cos(beta) + (S+S_c)/L_* > 0 (eqn:dotbeta-reduced on a grid, B0 = 0, 0.5, 3)",
        grid_ok, kind="NUM ")

# 2i. eqn:dotphi-locked: the three lines agree
s = lk.Locked(0.18, 0.07, 0.6, 0.02, 600.0)
Xs = np.linspace(max(s.final_state().X_f, 0) + 0.005, 0.07, 6)
close("eqn:dotphi-locked line 1 (tau_y of eqn:tau_y_simple, S_c,x = -T_lt tau_y) = line 3",
      s.phidot_first_line(Xs), s.phidot(Xs), 1e-12)
close("eqn:dotphi-locked line 2 (J Omega_z/(S+S_c)) = line 3",
      s.J_over_L / s.invL * s.Omega_z(Xs) / s.Sigma(Xs), s.phidot(Xs), 1e-12)

# =============================================================================
print("\n--- 3. Locked final states (Sec. 3.5, Fig. 2) --------------------------------")
rng = np.random.default_rng(7)
a0s, X0s, cbs = rng.uniform(0.05, 0.3, 400), rng.uniform(0.001, 0.12, 400), rng.uniform(-1, 1, 400)
B0s = rng.choice([0.0, 0.1, 1.0, 5.0], 400)
Sig0 = lk.Sigma_threshold(X0s, a0s, X0s)
close("display below eqn:J-locked-initial: S_0 + S_c0 = (m M0^2/a0)(X0 + 4a0^2/(m^2+4a0^2)) vs threshold map",
      Sig0, 1 / a0s * (X0s + 4 * a0s**2 / (1 + 4 * a0s**2)), 1e-13)
close("eqn:critical-condition (printed) vs BH spin on eqn:threshold at M = M0(1+X0)",
      lk.S_exhausted_printed(a0s, X0s), lk.S_exhausted(a0s, X0s), 1e-13)
D, _ = lk.J_minus_L(Sig0, cbs, B0s / Sig0)
Lam = np.abs(D)
ok = Lam > lk.S_exhausted(a0s, X0s)
close("eqn:Xf-locked (closed form) vs bisection of S_f + S_cf = |J - L_*| on the threshold",
      lk.Xf_closed_form(Lam[ok], a0s[ok], X0s[ok]), lk.Xf_root(Lam[ok], a0s[ok], X0s[ok]), 1e-12)
Lfin = np.where(B0s > 0, Sig0 / np.where(B0s > 0, B0s, 1), np.inf)
close("eqn:betaf-locked (printed) vs eqn:cosbeta-reduced at X = 0",
      lk.cosbetaf_locked_printed(a0s, X0s, cbs, Lfin),
      lk.cosbetaf_exhausted(Sig0, cbs, lk.S_exhausted(a0s, X0s), B0s / Sig0), 1e-12)
J = lk.J_from_initial(Sig0[B0s > 0], cbs[B0s > 0], Lfin[B0s > 0])
close("J - L_* (stable form used in the code) vs eqn:J-locked-initial", D[B0s > 0], J - Lfin[B0s > 0], 1e-9)

fig2 = [(0.1, 0.0), (0.1, 5.0), (0.1, 1.0), (0.2, 1.0)]
Xg, Cg = np.linspace(0.0005, 0.1, 200), np.linspace(-1, 1, 401)
for a0, B0 in fig2:
    r = lk.locked_final_state_map(a0, B0, Xg, Cg)
    c_al, c_an = lk.alignment_bounds_printed(r.Sigma0, r.Z, r.invL)
    printed = np.where(r.cosbeta0 > c_al, lk.ALIGN, np.where(r.cosbeta0 < c_an, lk.ANTI, lk.EXHAUST))
    ck.true(f"Fig. 2 (a0={a0}, B0={B0}): eqn:spin-alignment / eqn:spin-anti-alignment == |J-L| vs S|_(X=0) "
            "classification on a 200x401 grid", np.array_equal(printed, r.outcome), kind="NUM ")
    # boundaries: X_f -> 0 and cos(beta_f) -> +-1 there
    bnd_ok = True
    for X0 in (0.02, 0.06, 0.1):
        for c_b, sgn in ((float(np.broadcast_to(c_al, r.X0.shape)[0, np.argmin(abs(Xg - X0))]), 1),):
            pass
        S0 = float(lk.Sigma_threshold(X0, a0, X0))
        Z = float(lk.S_exhausted(a0, X0))
        iL = B0 / S0
        ca, cn = lk.alignment_bounds_printed(S0, Z, iL)
        for cbnd, target in ((ca, 1.0), (cn, -1.0)):
            if abs(cbnd) <= 1:
                cbf = float(lk.cosbetaf_locked_printed(a0, X0, cbnd, S0 / B0 if B0 else np.inf))
                Dd, _ = lk.J_minus_L(S0, cbnd + 1e-12 * target, iL)
                xf = float(lk.Xf_closed_form(abs(Dd), a0, X0))
                bnd_ok &= abs(cbf - target) < 1e-10 and abs(xf) < 1e-9
    ck.true(f"Fig. 2 (a0={a0}, B0={B0}): on the thick boundary X_f = 0 and cos(beta_f) = +-1", bnd_ok, kind="NUM ")
r0 = lk.locked_final_state_map(0.1, 0.0, Xg, Cg)
ck.true("Sec. 3.5: B0 = 0 outcomes symmetric under cos b0 -> -cos b0 (align <-> anti), |cos b0| > S|_(X=0)/(S0+Sc0)",
        np.array_equal(r0.outcome, np.where(r0.outcome[::-1] == lk.EXHAUST, lk.EXHAUST, 1 - r0.outcome[::-1]))
        and np.array_equal(r0.outcome != lk.EXHAUST, np.abs(r0.cosbeta0) > r0.Z / r0.Sigma0), kind="NUM ")
rbig = lk.locked_final_state_map(0.1, 1e3, Xg[Xg > 0.002], Cg)
ck.true("Sec. 3.5: large backreaction (B0 = 1e3, X0 > 0.002) -> spin alignment for all initial obliquities",
        np.all(rbig.outcome == lk.ALIGN), kind="NUM ")
frac = [np.mean(lk.locked_final_state_map(0.1, B0, Xg, Cg).outcome == lk.ALIGN) for B0 in (0.0, 0.5, 1.0, 5.0)]
ck.true("Sec. 3.5: increasing B0 enlarges the alignment region (a0 = 0.1)", np.all(np.diff(frac) > 0), kind="NUM ",
        note="alignment fractions " + ", ".join(f"{f:.3f}" for f in frac))
fr = [np.mean(lk.locked_final_state_map(a0, 1.0, Xg, Cg).outcome != lk.EXHAUST) for a0 in (0.05, 0.1, 0.2)]
ck.true("Sec. 3.5: at fixed B0 = 1 a smaller a0 gives a larger (anti-)alignment region", np.all(np.diff(fr) < 0),
        kind="NUM ", note="(anti-)alignment fractions at a0 = 0.05, 0.1, 0.2: " + ", ".join(f"{f:.3f}" for f in fr))

# eq:X_0_max vs an independent derivation: extremal BH spun down along dS = (m/mu) dM to eqn:threshold
def X0max_direct(a0, m=1):
    # final BH: M_f = 1 (alpha_f = a0 = mu); initial M_i = 1 + X, S_i = M_i^2; S_f = S_i - (m/mu)(M_i - M_f)
    f = lambda X: (1 + X) ** 2 - m * X / a0 - threshold_analytic(m, a0)
    return brentq(f, 1e-12, 0.5 * (m / a0 - 2) * 0.999)
a0g = np.array([0.02, 0.05, 0.1, 0.2, 0.3])
close("eq:X_0_max vs direct solution (extremal BH, dS = (m/mu)dM, endpoint on eqn:threshold)",
      ts.X0_max(a0g), [X0max_direct(a) for a in a0g], 1e-10)
close("eq:X_0_max (m=2) vs direct solution", ts.X0_max(a0g, 2), [X0max_direct(a, 2) for a in a0g], 1e-10)
ck.val("eq:X_0_max at alpha0 = 0.1 (caption of fig:final-state)", ts.X0_max(0.1), PRINTED["X0_max"][0.1])
ck.val("eq:X_0_max at alpha0 = 0.2 (caption of fig:final-state)", ts.X0_max(0.2), PRINTED["X0_max"][0.2])
close("eq:X_0_max small-alpha limit X0 -> alpha0/m", ts.X0_max(1e-4, 2) / 0.5e-4, 1.0, 2e-4)

# =============================================================================
print("\n--- 4. Locked timescales (Sec. 3.6) ------------------------------------------")
for B0 in (0.04, 3.0):
    s = lk.Locked(0.15, 0.06, 0.9, 0.05, 300.0)
    if B0 != 0.04:
        s = lk.Locked(0.15, 0.06, 0.9, 1e-4, 300.0)
    for branch in (+1, -1):
        X = 0.05
        cb = branch * math.cos(1e-5)
        rate = -float(s.betadot(X, "printed", cb)) / math.sin(1e-5) * branch
        close(f"eqn:T_align (B = {float(s.B(X)):.3g}, branch {branch:+d}): lim -dbeta/dt / sin(beta) at beta -> "
              f"{'0' if branch > 0 else 'pi'} = 1/T_align", rate * float(s.T_align(X, branch)), 1.0, 1e-7)
        if branch > 0:
            lim = -float(s.Xdot(X, cb)) / (X * math.sin(1e-5) ** 2) * float(s.T_depl(X))
            close(f"eqn:T_align (B = {float(s.B(X)):.3g}): lim -Xdot/(X sin^2 beta) * T_depl = kappa (1+X) "
                  "(the paper's T_depl holds 'at small alpha')", lim, float(s.kappa(X)) * (1 + X), 1e-7)
for aM in (1e5, 1e7):
    s = lk.Locked(0.12, 0.05, 0.9, 1.0, aM, geodetic=False)
    Bv, OT = float(s.B(0.05)), abs(float(s.Omega_z(0.05, 1.0) * s.T_lt(0.05)))
    close("eqn:T_align-small: T_align / T_align_small = 1 + O(B, Omega_z T_lt) (B = %.1e, |Omega_z T_lt| = %.1e)"
          % (Bv, OT), float(s.T_align(0.05)) / float(s.T_align_small(0.05)), 1.0, 1.5 * (Bv + 2 * OT))
s = lk.Locked(0.12, 0.05, 0.9, 1e-6, 30000.0, geodetic=False)
Bv = float(s.B(0.05))
Td, Ta = s.T_align_strong(0.05)
close(f"eqn:T_align-strong T_depl (exact a_Omega, no geodetic) vs eqn:T_align (B = {Bv:.1e})", Td, float(s.T_depl(0.05)), 1e-12)
close(f"eqn:T_align-strong T_align = (L/S_c) T_depl vs eqn:T_align (B = {Bv:.1e}; rel. corr. ~ 1/B)",
      Ta, float(s.T_align(0.05)), 3.0 / Bv)
for (n, l, st) in [(2, 1, "211"), (3, 2, "322")]:
    close(f"Sec. 3.6: 2 C1^2/m_a for |{st}>", 2 * ts.tidal_C1(n, l) ** 2 / l, {"211": 81, "322": 729}[st], 1e-13)
    ck.val(f"C3 for |{st}> (small alpha)", ts.C3(n, l), PRINTED["C3"][st])
al, X, r, q = np.array([0.05, 0.1, 0.2]), 0.03, 0.4, 0.01
close("a_Omega (printed, C3 at alpha -> 0) vs exact definition: ratio = ((1+q)/(1+X))^{1/7} (C3(alpha)/C3(0))",
      ts.a_Omega(al, X, r, q) / ts.a_Omega_printed(al, X, r),
      ((1 + q) / (1 + X)) ** (1 / 7) * ts.C3(2, 1, al) / ts.C3(2, 1), 1e-12)
close("S_c/L_* display below eqn:T_align vs definitions", ts.Sc_over_L_printed(al, X, q, 1e4, 0.3),
      ts.Sc_over_L(al, X, q, 1e4, 0.3), 1e-13)
# eqn:T-align-explicit vs eqn:T_align-small assembled from the definitions
for st, (n, l) in [("211", (2, 1)), ("322", (3, 2))]:
    al = np.array([0.05, 0.1, 0.2, 0.3])
    q, aM, X, e = 0.3, 2e3, 0.02, 0.2
    rS = ts.Sc_over_S_threshold(al, X, n, l)
    Tdepl = l / (2 * ts.tidal_C1(n, l) ** 2) * (1 + rS) ** 2 * ts.T_abs(al, n, l) * (
        ts.T_tidal(al, q, aM, X, e) / ts.T_lt_threshold(al, n, l)) ** 2
    Tal = ts.to_years((1 + 1 / rS) * Tdepl)
    pr = lk.T_align_explicit(al, aM, q, X, rS, e, st)
    ratio = Tal / pr
    close(f"eqn:T-align-explicit |{st}>: assembled/printed is alpha-, q-, X-, e-independent", ratio,
          np.full_like(ratio, ratio[0]), 1e-12)
    ck.val(f"eqn:T-align-explicit |{st}> prefactor [yr]", ratio[0] * float(PRINTED["T_align_explicit_yr"][st]),
           PRINTED["T_align_explicit_yr"][st])
# eqn:Omegaz-Tlt-expanded coefficients (|211>, alpha = 0.2, a = 1e3 M, O(1) factors dropped: q -> 0, X -> 0)
first = math.sqrt(2) * ts.tidal_C1(2, 1) * ts.T_lt_explicit(0.2) / 1.16 / ts.T_tidal(0.2, 1e-9, 1e3, 1e-9) \
    * ts.Sc_over_L(0.2, 1e-9, 1e-9, 1e3) / 1e-9
# the first coefficient in closed form: sqrt(2) C_1 = 9, alpha^7 T_lt/M -> 3, so 27 alpha^-11 (a/M)^-7/2 X
close("eqn:Omegaz-Tlt-expanded: first coefficient, sqrt(2/m)C1 (T_lt/T_tidal)(S_c/L)/X at alpha=0.2, a/M=1e3 with q, X, "
      "(1+4a^2) dropped, assembled from the definitions = 27/(0.2^11 10^10.5)", first, 27.0 / (0.2**11 * 10**10.5), 1e-8)
ck.val("eqn:Omegaz-Tlt-expanded: first coefficient, rounded as in the paper (differs from the printed one: see the [NOTE])",
       first, RECOMPUTED["Omegaz_Tlt_first"])
ck.note("eqn:Omegaz-Tlt-expanded, first coefficient (Sec. 3.6)",
        f"the paper prints {PRINTED['Omegaz_Tlt_first']}; the stated definitions give {first:.4f} = 27/(0.2^11 10^10.5) "
        f"(two routes above). {PRINTED['Omegaz_Tlt_first']} is sqrt(2) x {PRINTED['timescales_ratio']['211']} = "
        f"{math.sqrt(2) * float(PRINTED['timescales_ratio']['211']):.4f}, i.e. sqrt(2) times the coefficient of "
        "eqn:timescales-ratio with C_1/(alpha sqrt(a/M)) set to 1; the second coefficient is reproduced")
second = ts.gamma_dS(0.0, 1e3) * ts.T_lt_explicit(0.2) / 1.16 * threshold_analytic(1, 0.2) * 1.16
ck.val("eqn:Omegaz-Tlt-expanded: second coefficient gamma_dS T_lt S (q -> 0, (1+4a^2) dropped)", second,
       PRINTED["Omegaz_Tlt_second"])
s = lk.Locked(0.15, 0.06, 1.0, 0.02, 800.0, geodetic=False)
close("T_prec (Sec. 3.6) = 1/|dphi/dt| of eqn:dotphi-locked at cos(beta) = 1 (no geodetic)",
      1 / abs(float(s.J_over_L * math.sqrt(2) * s.C1 / (s.T_tidal(0.06) * (1 + s.S(0.06) / s.S_c(0.06))))),
      float(s.T_prec(0.06)), 1e-12)

# =============================================================================
print("\n--- 5. Unlocked alignment (Sec. 4, Fig. 3) -----------------------------------")
for l in (1, 2, 3):
    Lx, Ly, Lz = Lmats(l)
    for b in (0.3, 1.2, 2.9):
        ck.true(f"wigner_d(l={l}, beta={b}) == expm(-i beta L_y) (eqn:rotated-nlm)",
                np.allclose(ul.wigner_d(l, b), expm(-1j * b * Ly).real, atol=1e-13)
                and np.allclose(expm(-1j * b * Ly).imag, 0, atol=1e-13), kind="NUM ")
cb = np.linspace(-1, 1, 21)
d2 = ul.wigner_d2(2, cosb=cb)
ms = np.arange(2, -3, -1)
close("Sec. 4.1: [d_(m m')]^2 is a distribution over m with mean m' cos(beta)",
      np.concatenate([d2.sum(-2).ravel(), np.einsum("...mk,m->...k", d2, ms).ravel()]),
      np.concatenate([np.ones(21 * 5), (cb[:, None] * ms[None, :]).ravel()]) + 0.0, 1e-13, atol=1e-14)
# explicit widths
G21 = (0.3, -1.1, -2.7)
G32 = (0.4, -0.2, -1.3, -2.2, -4.1)
cbv = np.linspace(-0.98, 0.98, 15)
close("eqn:unlocked-widths: printed (2,1) expressions vs sum_m d^2 Gamma_m",
      np.array(ul.orbit_widths_printed("21", cbv, G21)).T,
      np.einsum("m,kmj->kj", np.array(G21), ul.wigner_d2(1, cosb=cbv)), 1e-13)
close("eqn:unlocked-widths: printed (3,2) expressions vs sum_m d^2 Gamma_m",
      np.array(ul.orbit_widths_printed("32", cbv, G32)).T,
      np.einsum("m,kmj->kj", np.array(G32), ul.wigner_d2(2, cosb=cbv)), 1e-13)
# dominant state rule
alg = np.linspace(0.02, 0.4, 39)[:, None, None]
atg = np.linspace(0.02, 0.99, 50)[None, :, None]
for (n, l) in [(2, 1), (3, 2)]:
    bb = np.linspace(0.001, np.pi - 0.001, 182)
    cbg = np.cos(bb)[None, None, :]
    dom = ul.dominant_mprime(n, l, alg, atg, cbg)
    rule = np.broadcast_to(np.where(cbg >= 0, l, -l), dom.shape)
    bad = (dom != rule)
    off = np.abs(np.broadcast_to(cbg, dom.shape)) > 1e-12
    thr = ts.spec_threshold(None, n, l, l, alg)
    near = np.abs(np.broadcast_to(atg, dom.shape) - np.broadcast_to(thr, dom.shape)) < 0.05
    if l == 1:
        ck.true("Sec. 4.1: (2,1) largest Gamma' at m' = +1 (beta < pi/2) / -1 (beta > pi/2) for all Detweiler "
                "spins/alpha on a grid", not np.any(bad & off), kind="NUM ")
    else:
        bv = np.degrees(np.arccos(np.broadcast_to(cbg, dom.shape)[bad]))
        ck.true("Sec. 4.1: (3,2) sign rule holds within |atilde - atilde_thr| < 0.05 ('generally'); exceptions "
                "elsewhere only for 57 deg < beta < 123 deg", (not np.any(bad & near)) and bv.min() > 55 and bv.max() < 125,
                kind="NUM ", note=f"exception fraction on full grid {bad.mean():.2e}, beta in [{bv.min():.0f}, {bv.max():.0f}] deg")
# eqn:dotS-on-dotM=0
okS, sgnS = [], True
for alv in (0.05, 0.1, 0.2):
    for cbv1 in (0.95, 0.8, 0.6, -0.8):
        mp = 1 if cbv1 > 0 else -1
        j = 0 if mp == 1 else 2
        fz = lambda at: float(ul.orbit_widths(2, 1, alv, at, cbv1)[..., j])
        if fz(0.9999) <= 0:
            continue
        at0 = brentq(fz, 0.01, 0.9999, xtol=1e-15)
        u = ul.Unlocked(alv, 0.01, cbv1, L_star=np.inf, atilde0=at0, mprime=mp)
        a_, b_ = float(u.Sdot(0.01, at0)), float(ul.Sdot_on_Mdot_zero(2, 1, mp, alv, at0, cbv1, X=0.01))
        okS.append(abs(a_ - b_) / abs(b_))
        sgnS &= a_ < 0
ck.true("eqn:dotS-on-dotM=0: eqn:dotS-unlocked at the spin where Gamma'_{21m'} = 0 equals the printed "
        "negative-definite form", max(okS) < 1e-9 and sgnS, kind="NUM ", note=f"{len(okS)} points, max rel.err {max(okS):.1e}")
# tau_y = -S_c,x / T_lt from the torque sum eqn:torques on an orbit-aligned state
Lx, Ly, Lz = Lmats(1)
alv, atv, bv = 0.12, 0.6, 1.1
c = ul.wigner_d(1, bv)[:, 0]                                       # BH-frame amplitudes of |21,m'=+1>
E = np.array([float(DET.E(2, 1, m, alv, atv)) for m in (1, 0, -1)])
G = np.array([float(DET.Gamma(2, 1, m, alv, atv)) for m in (1, 0, -1)])
tau_y = -sum(((1j * (E[a] - E[b]) + (G[a] + G[b])) * Ly[a, b] * c[a] * c[b]) for a in range(3) for b in range(3)).real
Scx = (c @ Lx @ c)
Tlt = 1 / (E[0] - E[1])
close("Sec. 4.2: tau_y from eqn:torques on an orbit-aligned state = -S_c,x / T_lt (per unit M_c0/mu)",
      tau_y, -Scx / Tlt, 1e-12)
close("Sec. 4.2: S_c,x = m' sin(beta) for |21, m'=+1> (per unit M_c/mu)", Scx, math.sin(bv), 1e-13)

# eqn:unlocked-frequencies vs the diagonal of d^T (H + V-bar) d built from explicit matrices
Lx, Ly, Lz = Lmats(1)
alv, atv, bv, Tt = 0.15, 0.55, 0.9, 3e5
d = ul.wigner_d(1, bv)
Hm = np.diag([complex(DET.E(2, 1, m, alv, atv), DET.Gamma(2, 1, m, alv, atv)) for m in (1, 0, -1)])
Lzp = Lz * math.cos(bv) + Lx * math.sin(bv)
Hp = d.T @ (Hm - ts.tidal_C(2, 1) / Tt * (Lzp @ Lzp)) @ d
om = ul.unlocked_frequencies(2, 1, alv, atv, math.cos(bv), Tt, float(ts.T_lt(alv, atv)))
E0 = float(DET.E(2, 1, 0, alv, atv))
close("eqn:unlocked-frequencies: diagonal of d^T (H + V-bar) d (explicit matrices) minus E_{nl0} (real and imaginary parts)",
      np.concatenate([np.diag(Hp).real - E0, np.diag(Hp).imag]), np.concatenate([om.real, om.imag]), 1e-9,
      atol=1e-15)     # atol: roundoff of E_m - E_0 ~ 1e-16 * alpha
ck.true("Sec. 3.4: Gamma_b1, Gamma_b2 < 0 on the threshold of |a> (Detweiler, |211> and |322>, alpha in [0.02, 0.45])",
        all(np.all(ts.spec_Gamma(None, n, l, l - i, al_, ts.spec_threshold(None, n, l, l, al_)) < 0)
            for (n, l) in ((2, 1), (3, 2)) for i in (1, 2) for al_ in [np.linspace(0.02, 0.45, 40)]), kind="NUM ")

# reference unlocked systems: Table 1 rows (Detweiler, q = 0.0017, T_tidal/T_lt = 0.2)
UNLOCKED_RUNS = {}
for name, X0, cb0 in [("alignment", 0.0128, 0.75), ("exhaustion", 0.0018, -0.9), ("orbit flip #1", 0.01, -0.9),
                      ("orbit flip #2", 0.006, -0.6)]:
    a = ts.solve_unlocked_orbit(0.08, X0, 0.0017, 0.2)
    UNLOCKED_RUNS[name] = ul.Unlocked(0.08, X0, cb0, 0.0017, a)
u = UNLOCKED_RUNS["exhaustion"]
Xs, Ss = np.array([0.0015, 0.001]), np.array([0.31, 0.309])
Lam = 1 / u.invL + u.s(Xs)
Jt = (1 / u.invL + u.J_minus_L)
cbv = u.cosbeta(Xs, Ss)
sb = np.sqrt(1 - cbv**2)
phid = Jt / Ss * ((1 / u.invL * sb + u.s(Xs) * sb) * (u.gamma / u.invL * Ss * sb + u.s(Xs) * sb / u.T_lt(Xs, Ss))) \
    / (1 / u.invL * sb + u.s(Xs) * sb) ** 2
close("eqn:dotvarphi-unlocked vs eqn:master-varphi with S_c,y = 0, S_c,x = s sin(beta), tau_y = -S_c,x/T_lt",
      u.phidot(Xs, Ss), phid, 1e-12)

# integration endpoints
fin = {}
for name, u in UNLOCKED_RUNS.items():
    tr, f = u.integrate(), u.final_state()
    fin[name] = (tr, f)
    info(f"unlocked {name}: S0/L = {u.S0 * u.invL:.3f}, Sc0/L = {u.Sc0 * u.invL:.3f}, class = "
         f"{ul.OUTCOME_NAMES[int(f.outcome)]}, reduced flow -> {tr.status} X = {tr.X[-1]:.5f}, cos b = {tr.cosbeta[-1]:+.4f}; "
         f"X_f(J-L) = {f.X_f_align:.5f}, X_f(L-J) = {f.X_f_anti:.5f}, X_f(J+L) = {f.X_f_JpL:.5f}")
tr, f = fin["alignment"]
close("unlocked alignment run: integrated X(t_end) = X_f of branch J - L_* (eqn:branches + eqn:Xf-locked, m_a->|m'|)",
      tr.X[-1], f.X_f_align, 1e-7, note=f"status {tr.status}")
for name in ("orbit flip #1", "orbit flip #2"):
    tr, f = fin[name]
    close(f"unlocked {name}: the single-state reduction is attracted to the J + L_* branch (S_c0 > L_*)",
          tr.X[-1], f.X_f_JpL, 1e-7, note=f"status {tr.status}, cos b_end = {tr.cosbeta[-1]:+.6f}")
u = ul.Unlocked(0.1, 0.04, -0.9, L_star=float(ts.spec_threshold(None, 2, 1, 1, 0.1)) / 0.5, q=0.01, a=1e3)
u.q = u.a = None
u.gamma = 0.0
tr, f = u.integrate(), u.final_state()
close("unlocked anti-alignment (a0=0.1, S0/L=0.5, X0=0.04, cos b0=-0.9): integrated X(t_end) = X_f of branch L_* - J",
      tr.X[-1], f.X_f_anti, 1e-7, note=f"status {tr.status}, class {ul.OUTCOME_NAMES[int(f.outcome)]}")
# eqn:dotbeta-unlocked vs finite differences of eqn:unlocked-beta-X along the flow; reservoir limit
for name in ("alignment", "exhaustion"):
    u = UNLOCKED_RUNS[name]
    tr, _ = fin[name]
    Ta = float(u.T_abs())
    tt = np.linspace(0.05, 1.5, 12) * Ta
    h = 1e-4 * Ta
    yp, ym, y0 = tr.solver.sol(tt + h), tr.solver.sol(tt - h), tr.solver.sol(tt)
    bfd = (np.arccos(u.cosbeta(np.exp(yp[0]), yp[1])) - np.arccos(u.cosbeta(np.exp(ym[0]), ym[1]))) / (2 * h)
    close(f"eqn:dotbeta-unlocked vs finite differences of eqn:unlocked-beta-X along the {name} flow",
          u.betadot(np.exp(y0[0]), y0[1]), bfd, 2e-6)
u = ul.Unlocked(0.1, 0.03, 0.5, L_star=1e9)
uR = ul.Unlocked(0.1, 0.03, 0.5, L_star=np.inf)
close("eqn:dotbeta-unlocked-reservoir = large-L_* limit of eqn:dotbeta-unlocked (L_* = 1e9)",
      u.betadot(0.02, 0.37), uR.betadot_reservoir(0.02, 0.37), 1e-7)
# independent beta integration: J conserved; exhausted endpoint = eqn:unlocked-exhausted-endpoint
for name in ("exhaustion", "alignment"):
    u = UNLOCKED_RUNS[name]
    def rhs(t, y, u=u):
        X, S, b = math.exp(y[0]), y[1], y[2]
        cb = math.cos(b)
        return [float(u.Xdot(X, S, cb)) / X, float(u.Sdot(X, S, cb)), float(u.betadot(X, S, cb))]
    T = 3 * float(u.T_abs())
    sol = solve_ivp(rhs, (0, T), [math.log(u.X0), u.S0, math.acos(u.cosbeta0)], method="DOP853", rtol=1e-11,
                    atol=1e-13, dense_output=True)
    tt = np.linspace(0, T, 100)
    X, S, b = np.exp(sol.sol(tt)[0]), sol.sol(tt)[1], sol.sol(tt)[2]
    L = 1 / u.invL
    Lam = L + u.s(X)
    J2 = S**2 + Lam**2 + 2 * S * Lam * np.cos(b)
    close(f"unlocked {name}: J^2 = S^2 + (L + m'XM^2/alpha)^2 + 2 S (...) cos b conserved when beta is integrated "
          "with eqn:dotbeta-unlocked", J2, np.full_like(J2, J2[0]), 1e-10)
    if name == "exhaustion":
        Jv = math.sqrt(J2[0])
        close("unlocked exhaustion: integrated cos(beta) at late times vs eqn:unlocked-exhausted-endpoint with the "
              "integrated S_f (cloud remnant X ~ %.0e)" % X[-1],
              math.cos(b[-1]), (Jv**2 - S[-1] ** 2 - (L + u.s(X[-1])) ** 2) / (2 * S[-1] * (L + u.s(X[-1]))), 1e-9)
# eqn:JpL-geometry
Sv, Scv, Lv = 0.3, 0.9, 0.5
res = []
for eps in (1e-2, 5e-3):
    Lam = Lv - Scv
    Jv = math.sqrt(Sv**2 + Lam**2 + 2 * Sv * Lam * math.cos(math.pi - eps))
    res.append((Sv + Scv - (Jv + Lv)) - ul.JpL_geometry_printed(Sv, Scv, Lv, eps))
ck.true("eqn:JpL-geometry: exact S+S_c-(J+L) minus the printed eps^2 term is O(eps^4)",
        abs(res[0] / res[1] - 16) < 0.1, kind="NUM ", note=f"residual ratio for eps halving = {res[0] / res[1]:.3f} (expect 16)")
# timescales near alignment
for (X0, cb, L, mp, lbl) in [(0.02, 0.99, 3.0, +1, "m'>0, beta->0"), (0.02, -0.99, 3.0, -1, "m'<0, S_c<L<S+S_c? no"),
                             (0.04, -0.99, 0.2, -1, "m'<0, L<S_c"), (0.005, -0.99, 0.2, -1, "m'<0, S_c<L<S+S_c")]:
    u = ul.Unlocked(0.1, X0, cb, L_star=L, mprime=mp)
    Xv = X0
    Sv = float(ts.spec_threshold(None, 2, 1, 1, u.alpha(Xv))) * float(u.M(Xv)) ** 2
    epsb = 1e-4
    cbx = mp * math.cos(epsb)
    rate = -float(u.betadot(Xv, Sv, cbx)) / math.sin(epsb) * (1 if mp > 0 else -1)
    Sc = abs(float(u.s(Xv)))
    close(f"eqn:Talign-unlocked ({lbl}; S={Sv:.3f}, S_c={Sc:.3f}, L={L}): lim -d(beta)/dt / sin(beta) = 1/T_align",
          rate * float(u.T_align(Xv, Sv)), 1.0, 1e-6)
    if mp > 0:
        dep = -float(u.Xdot(Xv, Sv, cbx)) / (Xv * math.sin(epsb) ** 2) * float(u.T_depl(Xv, Sv))
        close("eqn:Tdepl-unlocked: lim -Xdot/(X sin^2 beta) * T_abs/|m'| = 1 + X (small-X form)", dep, 1 + Xv, 1e-6)
        uu = ul.Unlocked(0.1, X0, 1.0, L_star=L, mprime=mp, geodetic=False)     # exactly aligned
        phi = abs(float(uu.phidot(X0, uu.S0)))
        close("eqn:Tprec-unlocked = 1/|dphi/dt| (eqn:dotvarphi-unlocked) at an exactly aligned state, no geodetic",
              1 / phi, float(uu.T_prec(X0, uu.S0)), 1e-12)
u1 = ul.Unlocked(0.1, 0.005, -0.9, L_star=0.2)
u2 = ul.Unlocked(0.1, 0.04, -0.9, L_star=0.2)
ck.true("Sec. 4.4: for m' < 0, T_align < 0 iff S_c < L_* < S + S_c (examples on both sides)",
        float(u1.T_align()) < 0 < float(u2.T_align()) and u1.Sc0 < 0.2 < u1.S0 + u1.Sc0 and u2.Sc0 > 0.2)
# Fig. 3 logic
Xg3, Cg3 = np.linspace(0.0005, 0.1, 120), np.linspace(-0.995, 0.995, 121)
fig3 = [(0.1, 0.0), (0.1, 0.5), (0.1, 2.0), (0.2, 2.0)]
for a0, r0 in fig3:
    r = ul.unlocked_final_state_map(a0, r0, Xg3, Cg3)
    ck.true(f"Fig. 3 (a0={a0}, S0/L={r0}): 'exhaustion only' and 'exhaustion excluded' regions are disjoint",
            not np.any(r.exhaustion_only & r.exhaustion_excluded), kind="NUM ")
    viable = np.maximum(r.J_minus_L, -r.J_minus_L)
    ck.true(f"Fig. 3 (a0={a0}, S0/L={r0}): 'exhaustion only' <=> max(J-L, L-J) <= S|_(X=0) (thick black line = X_f 0)",
            np.array_equal(r.exhaustion_only, viable <= r.Z), kind="NUM ")
r = ul.unlocked_final_state_map(0.1, 2.0, Xg3, Cg3)
corner = r.exhaustion_excluded & (r.cosbeta0 < 0)
ck.true("Fig. 3 (a0=0.1, S0/L=2), region with cos b0 < 0 where exhaustion is excluded (green in the paper): the only "
        "branch with X_f > 0 is J - L_* (alignment), X_f there spans the 0.04 contour",
        corner.any() and np.all(r.X_f_align[corner] > 0) and np.all(~(r.X_f_anti[corner] > 0))
        and r.X_f_align[corner].min() < 0.04 < r.X_f_align[corner].max(), kind="NUM ",
        note=f"{corner.sum()} grid points; the paper colours this region as anti-alignment")
rb = ul.unlocked_final_state_map(0.1, 2.0, Xg3, Cg3, color_by="mprime0")
info("color_by='branch' vs 'mprime0' differ on %d of %d points of panel (0.1, 2)" % ((rb.outcome != r.outcome).sum(), r.outcome.size))
for opt in (dict(growing="initial"), dict(area_theorem=False)):
    diffs = []
    for a0, r0 in fig3:
        ra = ul.unlocked_final_state_map(a0, r0, Xg3, Cg3)
        rb = ul.unlocked_final_state_map(a0, r0, Xg3, Cg3, **opt)
        diffs.append(int((ra.outcome != rb.outcome).sum()))
    info(f"Fig. 3 classification with {opt}: points changed per panel = {diffs}")

# =============================================================================
print("\n--- 6. Alignment vs GW inspiral (Sec. 6, Fig. 6) -----------------------------")
al = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.25])
for X, q, aM in [(0.01, 1.0, 1e4), (0.05, 0.1, 3e5)]:
    close(f"eqn:ratio-locked-merger: assembled (eqn:T_align-small/eqn:T_merger from definitions) / printed = 1 + X (X={X})",
          am.ratio_locked_merger(al, aM, q, X, "assembled") / am.ratio_locked_merger(al, aM, q, X), 1 + X, 1e-12)
    close(f"eqn:ratio-unlocked-merger: assembled / printed = (1 + X)^3 (X={X})",
          am.ratio_unlocked_merger(al, aM, q, X, "assembled") / am.ratio_unlocked_merger(al, aM, q, X), (1 + X) ** 3, 1e-12)
# crossover: where the assembled locked and unlocked small-backreaction T_align coincide
for alv in (0.05, 0.1, 0.2):
    q, X = 1.0, 0.01
    g = lambda la: math.log(float(am.ratio_locked_merger(alv, math.exp(la), q, X, "assembled"))
                            / float(am.ratio_unlocked_merger(alv, math.exp(la), q, X, "assembled")))
    a_c = math.exp(brentq(g, math.log(10.0), math.log(1e12), xtol=1e-14))
    close(f"Sec. 6 crossover T_lt/T_tidal = (1+S_c/S)^(3/2)/(sqrt(2/m)C1) where locked = unlocked T_align (alpha={alv})",
          float(ts.timescales_ratio(alv, q, a_c, X)), float(am.crossover_ratio(alv, X)), 1e-9)
ck.val("eqn:ratio-crossover-merger coefficient (3072/405) 0.2^(10/3)", 3072 / 405 * 0.2 ** (10 / 3),
       PRINTED["ratio_crossover"])
X, q = 0.01, 1.0
close("eqn:ratio-crossover-merger: assembled/printed = (0.035484/0.035)(1+X)^(5/3)(1+4a^2)^(-1/3) "
      "(small-alpha expansion, X dropped)",
      am.ratio_crossover_merger(al, q, X, "assembled") / am.ratio_crossover_merger(al, q, X),
      3072 / 405 * 0.2 ** (10 / 3) / 0.035 * (1 + X) ** (5 / 3) * (1 + 4 * al**2) ** (-1 / 3), 1e-10)
# strong backreaction
alv = np.array([0.01, 0.02, 0.05])
for X in (0.01, 0.05):
    aM = 0.05 * am.a_Omega_line(alv, X)      # a << a_Omega: the a_Omega approximation is irrelevant
    close(f"eqn:ratio-strong-merger: assembled (eqn:T_align-strong / eqn:T_merger, q = 1e-9) / printed -> (1+X)^(3/2) "
          f"for a << a_Omega (X={X})",
          am.ratio_strong_merger(alv, aM, X, 1e-9, "assembled") / am.ratio_strong_merger(alv, aM, X),
          (1 + 1e-9) ** 1.5 * (1 + X) ** 1.5 * (1 + (aM / am.a_Omega_line(alv, X, 1e-9, "exact")) ** 3.5) ** 2
          / (1 + (aM / am.a_Omega_line(alv, X)) ** 3.5) ** 2, 1e-9)
ck.val("eqn:ratio-strong-min coefficient (exact minimum of eqn:ratio-strong-merger, alpha->0 form)",
       float(am.ratio_strong_min(0.2, 0.1, "minimized") / (1 + am.Sc_over_S(0.2, 0.1)) ** (9 / 7) / 1.16),
       PRINTED["ratio_strong_min"])
coef = (256 * 12 / 5 * ts.C3(2, 1) ** -4.5 * (9 / 5) ** (-9 / 7) * (14 / 5) ** 2 * 0.1 ** (-2 / 7) * 0.2 ** (22 / 7))
close("eqn:ratio-strong-min: numerical minimum of the printed eqn:ratio-strong-merger / printed minimum = "
      "(c/0.40)(1+4a^2), c = (3072/5) C3^(-9/2) (9/5)^(-9/7) (14/5)^2 0.1^(-2/7) 0.2^(22/7) (T_abs's (1+4a^2) "
      "dropped at small alpha)", am.ratio_strong_min(al, 0.03, "minimized") / am.ratio_strong_min(al, 0.03),
      coef / 0.40 * (1 + 4 * al**2), 1e-9)
ck.val("eqn:ratio-strong-min coefficient c (closed form of the minimum)", coef, PRINTED["ratio_strong_min"])
amin = am.a_min_strong(0.1, 0.02)
ck.true("Sec. 6: eqn:ratio-strong-merger is minimal at a = a_Omega (9/5)^(2/7)",
        float(am.ratio_strong_merger(0.1, amin, 0.02)) < min(float(am.ratio_strong_merger(0.1, amin * f, 0.02))
                                                             for f in (0.99, 1.01)), kind="NUM ")
sl = lambda a1, a2: math.log(float(am.ratio_strong_merger(0.1, a2, 0.02)) / float(am.ratio_strong_merger(0.1, a1, 0.02))) / math.log(a2 / a1)
aO = float(am.a_Omega_line(0.1, 0.02))
close("Sec. 6: eqn:ratio-strong-merger slopes a^(5/2) (a >> a_Omega) and a^(-9/2) (a << a_Omega)",
      [sl(1e3 * aO, 2e3 * aO), sl(1e-3 * aO, 2e-3 * aO)], [2.5, -4.5], 1e-4)
Ta, Tm, aex = am.T_align_strong_min_years(0.05, 0.01, 1e-5, 1e5)
ck.true("Sec. 6 example (alpha=0.05, M=1e5 Msun, q=1e-5, X=0.01 assumed): T_align ~ 3e9 yr, T_merger ~ 1e11 yr "
        "(within a factor 2)", 0.5 < Ta / 3e9 < 2 and 0.5 < Tm / 1e11 < 2, kind="NUM ",
        note=f"T_align = {Ta:.2e} yr, T_merger = {Tm:.2e} yr at a = {aex:.0f} M")
for mode in ("printed", "assembled"):
    f = lambda a_: math.log(float(am.ratio_crossover_merger(a_, 1.0, 0.01, mode)))
    astar = brentq(f, 0.05, 0.3)
    info(f"alpha where min T_align/T_merger = 1 (q=1, X=0.01, {mode}): {astar:.3f}")
f = lambda a_: math.log(float(am.ratio_strong_min(a_, 0.01)))
info(f"alpha where eqn:ratio-strong-min = 1 (X=0.01): {brentq(f, 0.05, 0.4):.3f}")
ck.true("Sec. 6 claim 'alignment beats the inspiral at some stage for alpha <~ 0.2' (q=1, X=0.01): the crossover "
        "minimum equals 1 at alpha in [0.17, 0.23]",
        0.17 < brentq(lambda a_: math.log(float(am.ratio_crossover_merger(a_, 1.0, 0.01, "assembled"))), 0.05, 0.3) < 0.23,
        kind="NUM ")

# =============================================================================
print("\n--- 7. Table 1 (tab:runs) inverse problems -----------------------------------")
PL, PU = PRINTED["locked"], PRINTED["unlocked"]
B0_P, RATIO_P = float(PRINTED["B0"]), float(PRINTED["Tlt_over_Ttidal"])
for X0 in (0.08, 0.1):
    q, a = ts.solve_locked_orbit(0.2, X0, B0_P, RATIO_P)
    S0 = float(ts.spec_threshold(None, 2, 1, 1, 0.2))
    close(f"solve_locked_orbit (X0={X0}): B0 and T_lt/T_tidal reproduced",
          [(S0 + X0 / 0.2) / float(ts.L_star(q, a, 1 + X0)), float(ts.timescales_ratio(0.2, q, a, X0))], [B0_P, RATIO_P], 1e-10)
    q2, a2 = ts.solve_locked_orbit(0.2, X0, B0_P, RATIO_P, Sc0=0.9 * X0 / 0.2)
    close(f"solve_locked_orbit (X0={X0}, Sc0 = 0.9 X0/alpha0): B0 built with the given cloud spin",
          [(S0 + 0.9 * X0 / 0.2) / float(ts.L_star(q2, a2, 1 + X0)), float(ts.timescales_ratio(0.2, q2, a2, X0))],
          [B0_P, RATIO_P], 1e-10)
    row = [r for r in PL.values() if r["X0"] == X0][0]
    info(f"locked X0={X0}: Detweiler (q, a) = ({q:.3f}, {a:.0f}); a/r_c0 = {a * 0.04:.1f}; table: ({row['q']}, {row['a']})")
for r in PU.values():
    a = ts.solve_unlocked_orbit(0.08, r["X0"], float(PRINTED["unlocked_q"]), 0.2)
    close(f"solve_unlocked_orbit (X0={r['X0']}): T_tidal/T_lt = 0.2 reproduced",
          1 / float(ts.timescales_ratio(0.08, float(PRINTED["unlocked_q"]), a, r["X0"])), 0.2, 1e-12)
q, a = ts.solve_shared_unlocked_orbit(0.08, 0.006, 2.0, 0.2)
close("solve_shared_unlocked_orbit (X0_ref = 0.006): S_c0 = 2 L_* and T_tidal/T_lt = 0.2 reproduced at the reference run",
      [float(ts.Sc_over_L(0.08, 0.006, q, a)), 1 / float(ts.timescales_ratio(0.08, q, a, 0.006))], [2.0, 0.2], 1e-10)
ck.val(f"Sec. 5.1: a ~ 46 r_c0 for the locked runs (table a = {PL['alignment']['a']}, alpha0 = 0.2)",
       float(PL["alignment"]["a"]) * 0.2**2, PRINTED["a_over_rc_locked"])
ck.val(f"Sec. 5.1: a ~ 3 r_c0 for the unlocked runs (table a = {PRINTED['unlocked_a']}, alpha0 = 0.08)",
       float(PRINTED["unlocked_a"]) * 0.08**2, PRINTED["a_over_rc_unlocked"])
# predictions for the unlocked final states with the text's S0/L = 8.3
for name, r in PU.items():
    if r["final"] is None:
        continue
    f = ul.unlocked_final_state(0.08, r["X0"], r["cosb0"], S0_over_L=float(PRINTED["S0_over_L"]))
    info(f"unlocked {name} with S0/L = {PRINTED['S0_over_L']} (Detweiler): predicted alignment X_f = {float(f.X_f_align):.5f} "
         f"(table, from the master equations with Leaver: {r['final']})")

# locked endpoints: Sec. 3.5 as printed vs with the transverse cloud spin of the adiabatic initial state
for name, r in PL.items():
    X0, cb0, q, a = r["X0"], r["cosb0"], float(r["q"]), float(r["a"])
    f0 = lk.Locked(0.2, X0, cb0, q, a).final_state()
    f1 = lk.Locked(0.2, X0, cb0, q, a, transverse_spin=True).final_state()
    f2 = lk.Locked(0.2, X0, cb0, q, a, initial_K="seeded").final_state()
    key = r["final"][0]
    info(f"locked {name} (Detweiler, table q, a): {key} = {getattr(f0, key):.4f} (eqn:J-locked-initial as printed), "
         f"{getattr(f1, key):.4f} (J including S_c,x(0) = -T_lt tau_y), {getattr(f2, key):.4f} (K of the explicit "
         "adiabatic initial state in eqn:cosbeta-reduced)")
# the transverse option is consistent: the integrated flow ends on its own closed-form endpoint
qT, aT = float(PL["alignment"]["q"]), float(PL["alignment"]["a"])
s_t = lk.Locked(0.2, 0.08, 0.85, qT, aT, transverse_spin=True)
tr_t = s_t.integrate()
close("locked alignment with transverse_spin=True: integrated X(t_end) vs its closed-form endpoint; cos b(X0) = cos b0",
      [tr_t.X[-1], float(s_t.cosbeta(s_t.X0))], [s_t.final_state().X_f, s_t.cosbeta0], 1e-8)
# the seeded-K option: K of the explicit adiabatic initial state inserted in eqn:cosbeta-reduced as printed
s_k = lk.Locked(0.2, 0.08, 0.85, qT, aT, initial_K="seeded")
tr_k = s_k.integrate()
close("locked alignment with initial_K='seeded': integrated X(t_end) vs its closed-form endpoint; the flow starts at "
      "cos b = cosbeta_start", [tr_k.X[-1], float(s_k.cosbeta(s_k.X0))], [s_k.final_state().X_f, s_k.cosbeta_start], 1e-8)
sd = s_k.seed
Sx_lead = float(s_k.S_perp(s_k.X0, s_k.cosbeta0))                   # -T_lt tau_y of eqn:tau_y_simple
close("initial_K='seeded': equatorial cloud spin of the seed = -T_lt tau_y (eqn:tau_y_simple) at leading order in "
      "T_lt/T_tidal, T_lt/T_abs", sd.Sc[0], Sx_lead, 0.02, note=f"S_c,x = {sd.Sc[0]:+.5f}, S_c,y = {sd.Sc[1]:+.1e}")
close("initial_K='seeded' and initial_K=<the same number> give the same endpoint",
      lk.Locked(0.2, 0.08, 0.85, qT, aT, initial_K=sd.K).final_state().X_f, s_k.final_state().X_f, 1e-12)
close("initial_K='seeded': K - K(eqn:J-locked-initial) = S_c,x sin(beta_0) at leading order (next: the populations "
      "|c_b1|^2, |c_b2|^2 lower S_c,z by a relative O((T_lt/T_tidal)^2 C_1^2) ~ 0.1%, i.e. ~5% of S_c,x sin(beta_0))",
      sd.K - lk.Locked(0.2, 0.08, 0.85, qT, aT).K, sd.Sc[0] * math.sqrt(1 - 0.85**2), 0.10)
for spl in ("linear", "spectrum"):
    s_l = lk.Locked(0.2, 0.08, 0.6, qT, aT, splitting=spl)
    close(f"splitting='{spl}' with the analytic spectrum eqn:E_nlm: f_2 = (E_a - E_b2) T_lt/2 = 1 (the two options "
          "coincide)", [float(s_l.f2(0.05)), float(s_l.Xdot(0.05))],
          [1.0, float(lk.Locked(0.2, 0.08, 0.6, qT, aT).Xdot(0.05))], 1e-12)
# status of the time integration at a pole of eqn:dotX-reduced (retrograde orbit with a < a_Omega)
import warnings                                       # noqa: E402
s_p = lk.Locked(0.2, 0.08, -0.8, 1e-3, 150.0)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    tr_p = s_p.integrate(t_max=1e3 * float(s_p.T_abs(0.08)))
D1p, D2p = s_p._denoms(tr_p.X[-1])
ck.true("Locked.integrate reports 'aborted' (not 't_max') when the solver stops at a pole of eqn:dotX-reduced",
        tr_p.status == "aborted" and tr_p.t_end < 1e3 * float(s_p.T_abs(0.08)) and min(abs(float(D1p)), abs(float(D2p))) < 0.05,
        kind="NUM ", note=f"status '{tr_p.status}' at t_end/t_max = {tr_p.t_end / (1e3 * float(s_p.T_abs(0.08))):.2e}, "
                           f"denominators {float(D1p):+.3f}, {float(D2p):+.3f}; a/a_Omega = {150.0 / float(s_p.a_Omega()):.2f}")

# exact (Leaver) spectrum: the numbers of tab:runs / Fig. 4
LEAV, LEAV_FAST = None, False
try:
    from gravatom.leaver import LeaverTable          # noqa: E402
    LEAV, LEAV_FAST = LeaverTable.load(), True
except Exception as exc:                             # table not built: on-demand solver (slow, ~1 min)
    info(f"LeaverTable.load() unavailable ({type(exc).__name__}); using the on-demand gravatom.leaver.Leaver solver")
    try:
        from gravatom.leaver import Leaver           # noqa: E402
        LEAV = Leaver()
    except Exception as exc2:                        # pragma: no cover
        info(f"no Leaver spectrum available ({exc2!r}); Leaver-based checks skipped")
if LEAV is not None:
    thr02 = lk.ThresholdCurve(LEAV, 2, 1, 1, alpha_range=(0.2, 0.22), npts=129 if LEAV_FAST else 11)
    # --- locked rows.  The recipe of the runs: B0 = 0.04 with |S_c,0| of the adiabatically eliminated, normalised
    #     initial state, and T_lt,0/T_tidal,0 = 0.02; (q, a) and |S_c,0| iterated to self-consistency
    from gravatom.master import table_orbit          # noqa: E402
    T_lt02 = float(ts.T_lt_threshold(0.2, 2, 1, None, 1.0, LEAV))
    orbit, txt, implied = {}, [], []
    for name, r in PL.items():
        X0, cb0 = r["X0"], r["cosb0"]
        Sc = X0 / 0.2
        for _ in range(30):
            q, a = ts.solve_locked_orbit(0.2, X0, B0_P, RATIO_P, spectrum=LEAV, Sc0=Sc)
            Sc_new = lk.Locked(0.2, X0, cb0, q, a, spectrum=LEAV, threshold=thr02).seed_state().Sc_norm
            if abs(Sc_new - Sc) < 1e-14:
                break
            Sc = Sc_new
        orbit[name] = (q, a)
        qm, am_ = table_orbit("locked-" + name, LEAV)
        close(f"tab:runs locked {name}: (q, a) from gravatom.timescales + Locked.seed_state (iterated) = "
              "gravatom.master.table_orbit (two implementations of the recipe)", [q, a], [qm, am_], 1e-9,
              note=f"|S_c,0| = {Sc:.6f}")
        q_r, a_r = RECOMPUTED["locked_q_a"][name]
        ck.val(f"tab:runs locked {name}: q from B0 = {PRINTED['B0']} and T_lt,0/T_tidal,0 = {PRINTED['Tlt_over_Ttidal']} "
               "(Leaver), rounded as in the table", q, q_r, source="expected")
        ck.val(f"tab:runs locked {name}: a/M0, rounded as in the table", a, a_r, source="expected")
        txt.append(f"{name}: printed ({r['q']}, {r['a']}), recomputed ({q:.4f}, {a:.1f})")
        qp = brentq(lambda qq: (thr02(0.2) + Sc) / float(ts.L_star(qq, float(r["a"]), 1 + X0)) - B0_P, 0.1, 10.0)
        implied.append(RATIO_P * float(ts.T_tidal(0.2, qp, float(r["a"]), X0)) / T_lt02)
    ck.note("tab:runs, (q, a/M_0) of the locked runs (Table 1)",
            "; ".join(txt) + f". With B_0 = {PRINTED['B0']} and T_lt,0/T_tidal,0 = {PRINTED['Tlt_over_Ttidal']} the printed "
            f"a/M_0 require a T_lt,0 equal to " + ", ".join(f"{x:.4f}" for x in implied) + f" (+-0.0013 from the rounding) "
            f"times the Leaver 1/(E_211 - E_210) = {T_lt02:.6g} M_0, i.e. a hyperfine splitting about "
            f"{1 / np.mean(implied) - 1:.1%} larger")
    # --- locked final states: Sec. 3.5 with the K of the initial state of the runs (the convention of Table 1 and of
    #     the stars of Fig. 4), on the orbit of the recipe
    literal = []
    for name, r in PL.items():
        X0, cb0 = r["X0"], r["cosb0"]
        q, a = orbit[name]
        key, quoted = r["final"]
        res = {}
        for label, kw in (("printed", {}), ("transverse", dict(transverse_spin=True)), ("seeded", dict(initial_K="seeded"))):
            sL = lk.Locked(0.2, X0, cb0, q, a, spectrum=LEAV, threshold=thr02, **kw)
            res[label] = getattr(sL.final_state(), key)
        ck.val(f"tab:runs / Fig. 4 locked {name}: {key} from Sec. 3.5 with the K of the adiabatically eliminated initial "
               "state (initial_K='seeded'; Leaver threshold)", res["seeded"], quoted)
        ck.val(f"tab:runs / Fig. 4 locked {name}: {key} from Sec. 3.5 with J including the initial transverse cloud "
               f"spin S_c,x = -T_lt tau_y (Leaver threshold)", res["transverse"], quoted)
        ck.true(f"tab:runs / Fig. 4 locked {name}: eqn:J-locked-initial as printed (S_c,0 parallel to S_0) gives a different "
                f"{key}", abs(res["printed"] - res["seeded"]) > 5 * abs(res["transverse"] - res["seeded"])
                and abs(res["printed"] - res["seeded"]) > 2e-3, kind="NUM ",
                note=f"as printed {res['printed']:.4f}, seeded {res['seeded']:.4f}, transverse {res['transverse']:.4f}")
        literal.append(f"{name}: printed {quoted}, K of the initial state {res['seeded']:.4f}, eqn:J-locked-initial "
                       f"{res['printed']:.4f}")
    ck.note("tab:runs / Fig. 4, final states of the locked runs 'predicted in Sec. 3.5' (Table 1, Sec. 5.2)",
            "; ".join(literal) + ". The printed values follow from Sec. 3.5 with the J of the initial state of the runs, "
            "which carries the equatorial cloud spin S_c,x ~ -T_lt tau_y of eqn:adiabatic-elimination; eqn:J-locked-initial "
            "as printed assumes S_c,0 parallel to S_0 and differs at relative order T_lt/T_tidal")
    # --- unlocked rows: one orbit, fixed by S_c,0 = 2 L_* and T_tidal,0 = 0.2 T_lt,0 at X_0 = 0.006
    thr08 = lk.ThresholdCurve(LEAV, 2, 1, 1, alpha_range=(0.08, 0.0811), npts=129 if LEAV_FAST else 5)
    S0L = float(thr08(0.08))
    qq, aq = ts.solve_shared_unlocked_orbit(0.08, 0.006, 2.0, 0.2, spectrum=LEAV)
    from gravatom.master import MasterSystem          # noqa: E402
    sy_ref = MasterSystem.from_ratios(0.08, 0.006, -0.6, 5.0, Sc0_over_Lstar=2.0, spectrum=LEAV)
    close("tab:runs unlocked: shared orbit, gravatom.timescales.solve_shared_unlocked_orbit = "
          "gravatom.master.MasterSystem.from_ratios at X_0 = 0.006 (two implementations)", [qq, aq],
          [sy_ref.q, sy_ref.a_orb], 1e-9)
    close("tab:runs unlocked: gravatom.master.table_orbit returns that orbit for the four runs",
          [table_orbit(n, LEAV) for n in ("unlocked-alignment", "unlocked-exhaustion", "unlocked-flip-1", "unlocked-flip-2")],
          [[qq, aq]] * 4, 1e-12)
    a17 = [ts.solve_unlocked_orbit(0.08, r["X0"], float(PRINTED["unlocked_q"]), 0.2, spectrum=LEAV) for r in PU.values()]
    ck.val("tab:runs unlocked / Sec. 5.1: q of the shared orbit (Leaver)", qq, PRINTED["unlocked_q"])
    ck.val("tab:runs unlocked: a/M0 of the shared orbit (Leaver), rounded as in the table", aq, RECOMPUTED["unlocked_a"], source="expected")
    ck.note("tab:runs, a/M_0 of the unlocked runs (Table 1)",
            f"printed {PRINTED['unlocked_a']}, recomputed {aq:.2f} with q = {qq:.7f}: one orbit, fixed at X_0 = 0.006 by "
            "S_c,0 = 2 L_* and T_tidal,0 = 0.2 T_lt,0 (a ~ T_lt,0^(2/7) at fixed L_*: the printed value corresponds to a "
            f"T_lt,0 smaller by the factor {(float(PRINTED['unlocked_a']) / aq) ** 3.5:.4f} +- 0.0038). Imposing "
            f"T_tidal,0/T_lt,0 = 0.2 on each run with q = {PRINTED['unlocked_q']} exactly would give a/M_0 = "
            + ", ".join(f"{x:.1f}" for x in a17))
    ck.val("Sec. 5.1: 'giving S0/L ~ 8.3' (mean of the four runs)",
           np.mean([S0L / float(ts.L_star(qq, aq, 1 + r["X0"])) for r in PU.values()]), PRINTED["S0_over_L"])
    for name, r in PU.items():
        ck.val(f"tab:runs unlocked S_c0/L_* ({name}, X0 = {r['X0']}, shared orbit)",
               r["X0"] / 0.08 / float(ts.L_star(qq, aq, 1 + r["X0"])), r["par"])
    for name, r in PU.items():
        if r["final"] is None:
            continue
        X0, cb0 = r["X0"], r["cosb0"]
        L1 = float(ts.L_star(qq, aq, 1 + X0))
        D, _ = ul.J_minus_L_unlocked(S0L, (1 if cb0 > 0 else -1) * X0 / 0.08, cb0, 1 / L1)
        thrX = lk.ThresholdCurve(LEAV, 2, 1, 1, alpha_range=(0.08, 0.08 * (1 + X0)), npts=129 if LEAV_FAST else 5)
        xf = float(lk.Xf_root(float(D), 0.08, X0, 1, thrX))
        ck.val(f"tab:runs unlocked {name}: X_f of the alignment branch J - L_* (Leaver threshold)", xf, r["final"])

raise SystemExit(ck.summary())
