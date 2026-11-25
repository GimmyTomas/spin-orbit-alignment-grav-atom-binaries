#!/usr/bin/env python3
r"""Sec. 4.3 (sec:unlocked-final) -- the orbit-flip instability, eqn:T_flip.

The paper states, without derivation, that for ``L_* < S_c`` the anti-aligned
state of the ``J + L_*`` branch of eqn:branches is unstable to a tilt of the
cloud relative to the orbit, which "grows as exp(t/T_flip)" with

    T_flip = (S_c - L_*)/L_* T_abs                                   (eqn:T_flip)

This script derives the statement.  The gauge-free form of the master
equations (the Schroedinger equation in fixed axes with eqn:Vbar-L*, the
torques eqn:torques and eqn:tidal-torques, and eqn:dotS, eqn:dotSc, eqn:dotL)
is linearised with SymPy about the collinear states
(``orbit-flip-instability/linear_stability.py``; the derivation is written up
in ``orbit-flip-instability/orbit-flip-instability.tex``), and the result is
compared with

* the Jacobian of the right-hand side that ``gravatom.master`` integrates;
* eqn:T_flip, as the leading term of the growth rate of the cloud--orbit
  nutation mode in ``T_tidal/T_lt`` (with the first correction);
* eqn:Talign-unlocked and eqn:dotvarphi-unlocked, which are the real and
  imaginary parts of the *other* (slow) eigenvalue;
* the stability statements of Secs. 4.3 and 5.3 (``J + L_*`` branch always
  unstable; aligned state and ``L_* - J`` branch stable);
* two short direct integrations of the master equations (the long scans and
  the paper's own orbit-flip runs are in
  ``orbit-flip-instability/growth_rate_check.py``).

Notation: tilts are complex numbers ``v_x + i v_y`` of the unit vectors
``S_hat = z + s``, ``S_c_hat = z + sigma``, ``L_hat_* = eta z + lam``
(``eta = -1`` anti-aligned, ``+1`` aligned); ``u = sigma - s``,
``w = sigma - eta lam``; ``rho = S_c/S``, ``r = S_c/L_*``;
``Omega_T = (2l-1) C/T_tidal = sqrt(2/l) C_1/T_tidal``;
``atil = i (1/T_lt - gamma_dS S) - 1/T_abs``.

Run:  python symbolic/check_orbit_flip.py        (about 20 s)
"""
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
NOTE_DIR = os.path.join(REPO, "orbit-flip-instability")
sys.path.insert(0, HERE)                    # checklib
sys.path.insert(0, REPO)                    # gravatom
sys.path.insert(0, NOTE_DIR)                # linear_stability, growth_rate_check

import numpy as np
import sympy as sp

from checklib.verify import Checker
from checklib import qm
import linear_stability as ls

ck = Checker("Sec. 4.3 -- orbit-flip instability of the J + L_* branch (eqn:T_flip)")
I = sp.I
Y = ls.SYM
S, Sc, Ls, wlt, Ga, Gb, OmT, g, gam, p = Y.S, Y.Sc, Y.Ls, Y.wlt, Y.Ga, Y.Gb, Y.OmT, Y.g, Y.gam, Y.p
Tabs, Tlt, Ttid = Y.Tabs, Y.Tlt, Y.Ttid
rho, r = Sc / S, Sc / Ls
atil = sp.Symbol("atil")
wt = sp.Symbol("omegatilde", real=True)     # 1/T_lt - gamma_dS S
THR = {Ga: 0, Gb: -gam}                     # BH on the threshold of |a>; gamma = 1/T_abs (eqn:T_abs)


def SYM(label, cond, note=""):
    return ck.true(label, cond, kind="SYM ", note=note)


def NUM(label, cond, note=""):
    return ck.true(label, cond, kind="NUM ", note=note)


def zero(expr):
    if isinstance(expr, sp.MatrixBase):
        return all(zero(e) for e in expr)
    return sp.simplify(sp.expand(expr)) == 0


# =============================================================================
print("\n--- 0. Building blocks ---------------------------------------------------------")
# =============================================================================
th = sp.Symbol("theta", real=True)
for l in (1, 2):
    Lx, Ly, Lz = qm.L_matrices(l)
    d = qm.wigner_d(l, th)                              # exp(-i theta L_y), Wigner's formula (eqn:rotated-nlm)
    top = d[:, 0]                                       # the state |l> rotated by theta about y
    Lexp = [sp.simplify((top.T * Lk * top)[0, 0]) for Lk in (Lx, Ly, Lz)]
    SYM(f"l={l}: exp(-i theta L_y)|l> has <L> = l (sin theta, 0, cos theta) (rotation takes z to z + theta x)",
        zero(sp.Matrix(Lexp) - l * sp.Matrix([sp.sin(th), 0, sp.cos(th)])))
    om = sp.symbols(f"omega_0:{2 * l + 1}")
    D = sp.diag(*om)
    H_rot = d * D * d.T
    ck.sym(f"l={l}: H_0(S_hat) = U diag(omega_m) U^+ to first order in the tilt: D - i [(z x s).L, D]",
           sp.diff(H_rot, th).subs(th, 0).applyfunc(sp.simplify), (-I * (Ly * D - D * Ly)).applyfunc(sp.simplify),
           note="exact Wigner d-matrix differentiated at theta = 0; (z x s).L = theta L_y for s = theta x")
    # eqn:Vbar-L* with L_hat_* = (sin beta, 0, cos beta) against eqn:Vb1a-Vb2a (C_1 = C (2l-1) sqrt(l/2))
    be = sp.Symbol("beta", real=True)
    Cc = sp.Symbol("C", positive=True)
    Lzp = Lz * sp.cos(be) + Lx * sp.sin(be)
    Vb1a = sp.simplify((-(Cc / Ttid) * Lzp * Lzp)[1, 0])
    C1 = Cc * (2 * l - 1) * sp.sqrt(sp.Rational(l, 2))
    ck.sym(f"l={l}: eqn:Vbar-L* gives eqn:Vb1a-Vb2a, Vbar_b1a = -(C_1/T_tidal) sin(beta) cos(beta)",
           Vb1a, -(C1 / Ttid) * sp.sin(be) * sp.cos(be))
    ck.sym(f"l={l}: Omega_T = (2l-1) C/T_tidal = sqrt(2/l) C_1/T_tidal (tidal coupling per unit cloud-orbit tilt)",
           sp.sqrt(sp.Rational(2, l)) * C1 / Ttid, (2 * l - 1) * Cc / Ttid,
           note="near beta = pi: sqrt(2/l) Vbar_b1a = Omega_T (pi - beta)")

# =============================================================================
print("\n--- 1. Linearisation of the master equations about the collinear states --------")
# =============================================================================
lin_cache = {}
for l in (1, 2, 3):
    for eta in (-1, +1):
        lin = ls.operator_linearisation(l, eta)
        lin_cache[(l, eta)] = lin
        q = lin["symbols"]
        tag = f"l={l}, {'anti-aligned' if eta < 0 else 'aligned'}"
        SYM(f"{tag}: the tilt sector closes on (s, sigma, lambda); no complex conjugates (axisymmetry)",
            zero(lin["antiholo"]))
        if eta < 0:
            ck.sym(f"l={l}: cloud tilt sigma = (S_c,x + i S_c,y)/S_c = sqrt(2/l) c_b1/c_a (eqn:cloud-observables)",
                   lin["sigma_over_eps1"], sp.sqrt(sp.Rational(2, l)))
        # closed form with the dictionary  S_c = l N, 1/T_lt = E_l - E_{l-1}, Omega_T = (2l-1) C/T_tidal
        dic = {Sc: l * q["N"], wlt: q["E"][0] - q["E"][1], Ga: q["Gamma"][0], Gb: q["Gamma"][1],
               OmT: (2 * l - 1) * q["kT"], S: q["S"], Ls: q["Ls"], g: q["g"]}
        M_closed = ls.tilt_matrix(eta).subs(dic, simultaneous=True)
        ck.sym(f"{tag}: linearised eqn:dotS, eqn:dotL + Schroedinger equation = closed-form 3x3 tilt matrix",
               lin["M3"], M_closed, note="general E_m, Gamma_m; Gamma_a not assumed to vanish")
        SYM(f"{tag}: eqn:dotSc is reproduced by the linearised Schroedinger equation", zero(lin["dotSc_residual"]))
        used = set().union(*[e.free_symbols for e in lin["M3"]])
        extra = [x for x in q["E"][2:] + q["Gamma"][2:] if x in used]
        SYM(f"{tag}: only E_a - E_b1, Gamma_a, Gamma_b1 enter the tilt sector (no other level, no explicit l)",
            not extra and all((q["E"][0] - q["E"][1]).free_symbols <= set(q["E"][:2]) for _ in (0,))
            and zero(lin["M3"].subs({q["E"][0]: q["E"][1] + wlt}).diff(q["E"][1])))
        # internal amplitudes
        ok = all(zero(c) for c in lin["internal_coupling"])
        ok = ok and all(zero(sp.re(rate) - (q["Gamma"][k] - q["Gamma"][0])) for k, rate in
                        zip(range(2, 2 * l + 1), lin["internal"]))
        if l > 1 or eta < 0:
            SYM(f"{tag}: amplitudes c_bk/c_a, k >= 2, decouple and decay at Gamma_bk - Gamma_a", ok)
        # zeroth order, conservation, rigid tilt
        dS0, dSc0, dMc0 = lin["zeroth"]
        SYM(f"{tag}: zeroth order: dS/dt = -dS_c/dt = -2 Gamma_a S_c (eqn:master-Sdot); stationary iff Gamma_a = 0",
            zero(dS0 + 2 * q["Gamma"][0] * l * q["N"]) and zero(dS0 + dSc0))
        row = sp.Matrix([[q["S"], l * q["N"], q["Ls"]]])
        SYM(f"{tag}: transverse J conserved: (S, S_c, L_*) . M3 + (dS/dt, dS_c/dt, 0) = 0",
            zero(row * lin["M3"] + sp.Matrix([[dS0, dSc0, 0]])))
        M2, col_s, null = ls.reduce_tilt_matrix(lin["M3"], eta)
        SYM(f"{tag}: a rigid tilt (s, sigma, lambda) = (1, 1, eta) is a zero mode; (u, w) decouple from s",
            zero(null) and zero(col_s))
        ck.sym(f"{tag}: reduced 2x2 matrix for u = sigma - s, w = sigma - eta lambda",
               M2, ls.reduced_matrix(eta).subs(dic, simultaneous=True))

# mutation test of the comparison above (a wrong sign in the orbital back-reaction must be detected)
lin = lin_cache[(1, -1)]
q = lin["symbols"]
dic = {Sc: q["N"], wlt: q["E"][0] - q["E"][1], Ga: q["Gamma"][0], Gb: q["Gamma"][1], OmT: q["kT"], S: q["S"],
       Ls: q["Ls"], g: q["g"]}
bad = ls.tilt_matrix(-1).subs(dic, simultaneous=True)
bad[2, 1] = -bad[2, 1]
SYM("mutation test: flipping the sign of the tidal back-reaction on the orbit is detected", not zero(lin["M3"] - bad))

# =============================================================================
print("\n--- 2. Eigenvalues: eqn:T_flip, eqn:Talign-unlocked, eqn:dotvarphi-unlocked -----")
# =============================================================================
A_thr = ls.reduced_matrix(-1, strip_rotation=True).subs(THR)
at_expr = I * (wlt - g * S) - gam
P_exact = sp.expand((p * sp.eye(2) - A_thr).det())
P_paper_form = p**2 - ((1 + rho) * at_expr + I * OmT * (r - 1)) * p + I * OmT * at_expr * (r + rho * (r - 1))
ck.sym("characteristic polynomial (anti-aligned, threshold): p^2 - [(1+rho) atil + i Omega_T (r-1)] p "
       "+ i Omega_T atil [r + rho (r-1)]", P_exact, sp.expand(P_paper_form))
ck.sym("uniform rotation: the geodetic term adds i gamma_dS J_z to both eigenvalues and replaces 1/T_lt by "
       "1/T_lt - gamma_dS S", ls.reduced_matrix(-1) - ls.reduced_matrix(-1, strip_rotation=True),
       I * g * (S + Sc - Ls) * sp.eye(2))

pf, ps = ls.mode_series(3, -1)
Pa = ls.char_poly_atil(-1)
for name, ser in (("nutation (fast)", pf), ("slow", ps)):
    res = sp.expand(Pa.subs(p, ser))
    SYM(f"{name} eigenvalue: the series in atil solves the characteristic polynomial up to O(atil^4)",
        all(zero(res.coeff(atil, k)) for k in range(0, 4)))
c_f = [sp.expand(pf).coeff(atil, k) for k in range(4)]
c_s = [sp.expand(ps).coeff(atil, k) for k in range(4)]
ck.sym("nutation mode, order 0: frequency Omega_T (S_c - L_*)/L_*", c_f[0], I * OmT * (Sc - Ls) / Ls)
ck.sym("nutation mode, order 1: p_1 = -atil/(r - 1)", c_f[1], -1 / (r - 1))

# --- eqn:T_flip -------------------------------------------------------------------
rate_lead = sp.re(sp.expand(c_f[1] * (I * wt - 1 / Tabs)))
T_flip = ls.T_flip_paper(Sc, Ls, Tabs)                    # eqn:T_flip:  T_flip = (S_c - L_*)/L_* T_abs
ck.sym("eqn:T_flip: Re p_fast = 1/T_flip at leading order in atil/Omega_T (T_tidal << T_lt; any T_lt/T_abs, S/S_c)",
       rate_lead, 1 / T_flip,
       note="the growing quantity is the cloud-orbit nutation amplitude; first correction: next check")
# the implementation used by the figure and validation scripts, against the eigenvalue (not against the formula)
from gravatom import unlocked as _unlocked
_num = {Sc: sp.Rational(7, 3), Ls: sp.Rational(5, 4), Tabs: sp.Rational(11, 2)}
_extra = {x: sp.Rational(3, 7) for x in rate_lead.free_symbols if x not in _num}
ck.num("gravatom.unlocked.T_flip (used by the figures) = 1/(leading growth rate of the nutation mode), at "
       "S_c = 7/3, L_* = 5/4, T_abs = 11/2", _unlocked.T_flip(7 / 3, 5 / 4, 11 / 2),
       1 / sp.N(rate_lead.subs(_num).subs(_extra), 30), rtol=1e-13,
       note="free symbols of the rate: " + ", ".join(sorted(x.name for x in rate_lead.free_symbols)))
kappa_s = rho + r / (r - 1)
corr = sp.re(sp.expand(c_f[2] * (I * wt - gam) ** 2)) / (gam / (r - 1))
ck.sym("eqn:T_flip, first neglected correction: Re p_fast T_flip = 1 + 2 [rho + r/(r-1)] (1/T_lt - gamma_dS S)"
       "/(Omega_T (r-1)) + O(atil^2/Omega_T^2)", corr, 2 * kappa_s * wt / (OmT * (r - 1)))
ck.sym("... as coded in linear_stability.T_flip_correction",
       ls.T_flip_correction(S, Sc, Ls, Tlt, OmT, g), 2 * kappa_s * (1 / Tlt - g * S) / (OmT * (r - 1)))
SYM("mutation tests: eqn:T_flip with (S_c + L_*), or with the population rate 2/T_abs, is rejected",
    not zero(rate_lead - 1 / ((Sc + Ls) / Ls * Tabs)) and not zero(rate_lead - 2 / T_flip))
third = sp.simplify(sp.re(sp.expand(c_f[3] * (I * wt - gam) ** 3)).subs(gam, 0))
SYM("second-order remainder: the O(atil^3) term of Re p_fast vanishes with 1/T_abs (no conservative growth "
    "at any finite order away from S_c = L_*)", zero(third))

# --- slow mode = the single-state reduction ---------------------------------------
ck.sym("slow mode, order 1: p_slow = atil [rho + r/(r-1)]", c_s[1], kappa_s)
ck.sym("eqn:Talign-unlocked (sgn m' = -1): Re p_slow = -1/T_align at leading order",
       sp.re(sp.expand(c_s[1] * (I * wt - 1 / Tabs))), -1 / ls.T_align_paper(S, Sc, Ls, Tabs, -1))
Jz = S + Sc - Ls
ck.sym("eqn:dotvarphi-unlocked (m' < 0, J = S + S_c - L_*): Im p_slow = dvarphi/dt at leading order, geodetic "
       "term included", g * Jz + sp.im(sp.expand(c_s[1] * (I * (1 / Tlt - g * S) - 1 / Tabs))),
       ls.varphi_dot_paper(S, Sc, Ls, Jz, Tlt, g, -1))
# aligned state
pfa, psa = ls.mode_series(2, +1)
ca_f = [sp.expand(pfa).coeff(atil, k) for k in range(3)]
ca_s = [sp.expand(psa).coeff(atil, k) for k in range(3)]
ck.sym("aligned state: nutation mode p = -i Omega_T (1 + r) + atil/(1 + r): damped at L_*/((S_c + L_*) T_abs)",
       sp.re(sp.expand(ca_f[1] * (I * wt - 1 / Tabs))), -Ls / ((Sc + Ls) * Tabs))
ck.sym("aligned state: eqn:Talign-unlocked (sgn m' = +1): Re p_slow = -1/T_align",
       sp.re(sp.expand(ca_s[1] * (I * wt - 1 / Tabs))), -1 / ls.T_align_paper(S, Sc, Ls, Tabs, +1))
ck.sym("aligned state: eqn:dotvarphi-unlocked (m' > 0, J = S + S_c + L_*): Im p_slow = dvarphi/dt",
       g * (S + Sc + Ls) + sp.im(sp.expand(ca_s[1] * (I * (1 / Tlt - g * S) - 1 / Tabs))),
       ls.varphi_dot_paper(S, Sc, Ls, S + Sc + Ls, Tlt, g, +1))

# --- the argument of the text (Sec. 4.3) as first-order perturbation theory -------
M3 = ls.tilt_matrix(-1).subs(THR)
M_tide = M3.subs({wlt: 0, gam: 0, g: 0})                   # tidal interaction alone
v_tide = sp.Matrix([0, 1, -Sc / Ls])                       # cloud tilted by delta, BH fixed, S_c sigma + L_* lam = 0
ck.sym("tide alone: (s, sigma, lambda) = (0, 1, -S_c/L_*) is an eigenvector, eigenvalue i Omega_T (r - 1): "
       "the axis -L_hat_* tilts by (S_c/L_*) delta in the direction of the cloud (Sec. 4.3)",
       M_tide * v_tide, I * OmT * (r - 1) * v_tide)
lam_tide = I * OmT * (r - 1)
left = sp.Matrix([[0, 1, 1]])                              # w = sigma + lambda
SYM("tide alone: w = sigma + lambda is the corresponding left eigenvector (the tide rotates the cloud-orbit "
    "tilt rigidly)", zero(left * M_tide - lam_tide * left))
M_abs = M3.subs({wlt: 0, g: 0, OmT: 0})                    # horizon absorption alone
dp_abs = sp.simplify((left * M_abs * v_tide)[0, 0] / (left * v_tide)[0, 0])
ck.sym("argument of the text: absorption acting on the tidal eigenvector, dp = l.M_abs.v/(l.v) = 1/T_flip "
       "(same result as the full linear analysis at leading order)", dp_abs.subs(gam, 1 / Tabs), 1 / T_flip)
SYM("... the cloud lies between S_hat and -L_hat_* iff S_c > L_* (tilts delta and (S_c/L_*) delta of the same sign)",
    sp.simplify(-v_tide[2] / v_tide[1] - r) == 0)

# =============================================================================
print("\n--- 3. Stability of the collinear states ----------------------------------------")
# =============================================================================
y = sp.Symbol("y", real=True)
for eta, name in ((-1, "anti-aligned"), (+1, "aligned")):
    K = eta * r + rho * (1 + eta * r)
    Jz_eta = S + Sc + eta * Ls
    ck.sym(f"{name}: K = eta r + rho (1 + eta r) = eta S_c (S + S_c + eta L_*)/(S L_*)", K,
           eta * Sc * Jz_eta / (S * Ls))
    Piy = sp.expand(ls.char_poly_atil(eta).subs({p: I * y, atil: I * wt - gam}))
    re_, im_ = sp.re(Piy), sp.im(Piy)
    ystar = sp.solve(im_, y)
    ok = len(ystar) == 1
    val = sp.simplify(re_.subs(y, ystar[0])) if ok else None
    ck.sym(f"{name}: an eigenvalue can cross the imaginary axis only if K = 0: on Im P(iy) = 0, "
           "Re P(iy) = Omega_T^2 K/(1+rho)^2", val, OmT**2 * K / (1 + rho) ** 2,
           note="for 1/T_abs > 0, Omega_T > 0, any 1/T_lt - gamma_dS S; K = 0 only at L_* = S + S_c (eta = -1)")
    ck.sym(f"{name}: sum of the two growth rates = -(1 + S_c/S)/T_abs < 0 (at most one unstable tilt mode)",
           sp.re(sp.expand(-ls.char_poly_atil(eta).coeff(p, 1).subs(atil, I * wt - gam))), -(1 + rho) * gam)


def n_unstable(par, eta):
    md = ls.modes(par, eta)
    return int(md["p_fast"].real > 0) + int(md["p_slow"].real > 0)


rng = random.Random(20261124)
n_pts, bad_pts = 20000, 0
counts = {"J+L* branch": [0, 0], "L*-J branch": [0, 0], "aligned": [0, 0]}
for _ in range(n_pts):
    par = {"S": 10 ** rng.uniform(-1.5, 1.5), "Sc": 10 ** rng.uniform(-1.5, 1.5), "Ls": 10 ** rng.uniform(-1.5, 1.5),
           "wlt": rng.choice([-1, 1]) * 10 ** rng.uniform(-3, 1), "Ga": 0.0, "Gb": -(10 ** rng.uniform(-3, 1)),
           "OmT": 10 ** rng.uniform(-2, 2), "g": 0.0}
    par["r"], par["rho"] = par["Sc"] / par["Ls"], par["Sc"] / par["S"]
    for eta in (-1, 1):
        nu = n_unstable(par, eta)
        if eta > 0:
            key, expect = "aligned", 0
        elif par["Ls"] < par["S"] + par["Sc"]:
            key, expect = "J+L* branch", 1
        else:
            key, expect = "L*-J branch", 0
        counts[key][0] += 1
        counts[key][1] += int(nu != expect)
NUM("(d)+(a) exact eigenvalues at 20000 random parameter sets (both signs of 1/T_lt - gamma_dS S, any ordering "
    "of the rates): J + L_* branch has exactly one unstable tilt mode; L_* - J branch and aligned state none",
    all(v[1] == 0 for v in counts.values()),
    note="; ".join(f"{k}: {v[0]} points, {v[1]} exceptions" for k, v in counts.items()))

# (a) S_c < L_* < S + S_c: the unstable mode is the slow one
SYM("(a) S_c < L_* < S + S_c: nutation damped (T_flip < 0), slow mode grows at -1/T_align > 0 "
    "(the paper's geometric argument, eqn:JpL-geometry and negative T_align)",
    sp.simplify(1 / T_flip + Ls / ((Ls - Sc) * Tabs)) == 0
    and sp.simplify(-1 / ls.T_align_paper(S, Sc, Ls, Tabs, -1) - Sc * (S + Sc - Ls) / (S * (Ls - Sc) * Tabs)) == 0)

# (b) S_c -> L_*
P_r1 = sp.expand(ls.char_poly_atil(-1).subs(Ls, Sc))
ck.sym("(b) S_c = L_*: P = p^2 - (1 + rho) atil p + i Omega_T atil: finite roots, p^2 -> -i Omega_T atil for "
       "Omega_T >> |atil|", P_r1, p**2 - (1 + rho) * atil * p + I * OmT * atil)
yy = sp.Symbol("yy", real=True)
P_cons = sp.expand(ls.char_poly_atil(-1).subs({p: I * yy, atil: I * wt}))      # no absorption: real polynomial in y
disc = sp.discriminant(sp.expand(-P_cons), yy)
ck.sym("(b) without absorption the frequencies are complex iff [(1+rho) wt - Omega_T (r-1)]^2 < 4 Omega_T wt "
       "(wt = 1/T_lt - gamma_dS S): a band of dynamical instability around S_c = L_* when wt > 0",
       disc, ((1 + rho) * wt - OmT * (r - 1)) ** 2 - 4 * OmT * wt)
par_b = {"S": 0.5, "Sc": 0.2, "Ls": 0.2, "wlt": 1.0, "Ga": 0.0, "Gb": -1e-3, "OmT": 45.0, "g": 0.0, "r": 1.0, "rho": 0.4}
ck.num("(b) S_c = L_*, T_lt/T_tidal = 5, T_abs = 1000 T_lt: growth rate = sqrt(Omega_T/T_lt) (1 + O(sqrt(T_tidal/T_lt)))"
       " -- 6000 times 1/T_abs, where eqn:T_flip gives infinity", ls.growth_rate(par_b), math.sqrt(45.0), rtol=0.12)
band = ls.resonance_band(par_b)
NUM("(b) exact eigenvalues: growth rate >> 1/T_abs inside the band, ~ 1/T_abs outside (edges of resonance_band)",
    ls.growth_rate(dict(par_b, Ls=0.2 / (band[0] + 0.02), r=band[0] + 0.02)) > 300 * 1e-3
    and ls.growth_rate(dict(par_b, Ls=0.2 / (band[1] - 0.02), r=band[1] - 0.02)) > 300 * 1e-3
    and ls.growth_rate(dict(par_b, Ls=0.2 / (band[0] - 0.05), r=band[0] - 0.05)) < 20 * 1e-3
    and ls.growth_rate(dict(par_b, Ls=0.2 / (band[1] + 0.05), r=band[1] + 0.05)) < 20 * 1e-3,
    note=f"band {band[0]:.3f} < S_c/L_* < {band[1]:.3f} for these parameters")
rate_b = ls.growth_rate(par_b)
par_15 = dict(par_b, Ls=0.2 / 1.5, r=1.5)
ck.note("(b) eqn:T_flip = (S_c - L_*) T_abs/L_* vanishes, i.e. the printed rate diverges, as S_c -> L_*",
        "it is the leading term in T_tidal/T_lt, valid for (S_c/L_* - 1)^2 >> 2 [r + rho (r-1)] |1/T_lt - gamma_dS S| "
        "/ Omega_T; closer to S_c = L_* the rate is finite, and for 1/T_lt > gamma_dS S it is a conservative resonance "
        "of the nutation with the Lense-Thirring precession: with T_lt/T_tidal = 5, T_abs = 1000 T_lt, S_c/S = 0.4 the "
        f"exact rate is {rate_b * 1000:.0f}/T_abs at S_c = L_* (band {band[0]:.2f} < S_c/L_* < {band[1]:.2f}) and "
        f"{ls.growth_rate(par_15) * 1000:.2f}/T_abs at S_c/L_* = 1.5, against T_abs/T_flip = 2.00")

# (c) general l
SYM("(c) general l = m_a: the closed form was verified for l = 1, 2, 3 with no l-dependent factor; l enters only "
    "through S_c = l M_c/mu and Omega_T = sqrt(2/l) C_1/T_tidal; the rate is 1/T_abs = |Gamma_b1| (amplitude rate)",
    all((l, e) in lin_cache for l in (1, 2, 3) for e in (-1, 1)))

# series versus exact eigenvalues (convergence of the expansion)
errs = []
for scale in (1.0, 0.5, 0.25):
    par = {"S": 0.5, "Sc": 0.2, "Ls": 0.08, "wlt": 0.3 * scale, "Ga": 0.0, "Gb": -0.1 * scale, "OmT": 20.0, "g": 0.0}
    par["r"], par["rho"] = par["Sc"] / par["Ls"], par["Sc"] / par["S"]
    exact = ls.modes(par)["p_fast"]
    sub = {S: par["S"], Sc: par["Sc"], Ls: par["Ls"], OmT: par["OmT"], atil: 1j * par["wlt"] + par["Gb"]}
    errs.append(abs(complex(pf.subs(sub)) - exact))
NUM("exact nutation eigenvalue vs its series through O(atil^3): the error scales as atil^4",
    15.0 < errs[0] / errs[1] < 17.0 and 15.0 < errs[1] / errs[2] < 17.0,
    note=f"errors {errs[0]:.2e}, {errs[1]:.2e}, {errs[2]:.2e} for atil, atil/2, atil/4")

# =============================================================================
print("\n--- 4. The integrator's own equations: Jacobian of gravatom.master ----------------")
# =============================================================================
from gravatom.master import HAVE_NUMBA, MasterSystem   # noqa: E402
from gravatom.spectrum import Detweiler                 # noqa: E402

jac_cases = [
    ("|211>, Detweiler, geodetic on", dict(alpha0=0.2, X0=0.05, r=2.0, ratio=5.0, geodetic=True, nl=(2, 1))),
    ("|211>, Detweiler, S_c < L_*", dict(alpha0=0.1, X0=0.02, r=0.6, ratio=20.0, geodetic=False, nl=(2, 1))),
    ("|322>, Detweiler", dict(alpha0=0.3, X0=0.04, r=2.5, ratio=10.0, geodetic=True, nl=(3, 2))),
]
for name, c in jac_cases:
    n, l = c["nl"]
    sy = MasterSystem.from_ratios(c["alpha0"], c["X0"], -1.0, c["ratio"], Sc0_over_Lstar=c["r"], spectrum=Detweiler(),
                                  basis=[(n, l, m) for m in qm.ms(l)], dominant=(n, l, l), geodetic=c["geodetic"])
    out = ls.master_spectrum(sy)
    par = out["par"]
    for mode, z, zp in zip(("nutation", "slow"), out["tilt"], out["predicted"]):
        ck.num(f"Jacobian of MasterSystem.rhs('inertial') at the anti-aligned state, {name}: {mode} eigenvalue "
               "= closed form (|difference|/|p|)", abs(z - zp) / abs(zp), 0.0, atol=1e-7)
    others = out["other"]
    scale = abs(par["Gb"])
    tol0 = 1e-10 * max(abs(z) for z in out["tilt"] + others)        # round-off floor of the eigenvalue solver
    zeros = [z for z in others if abs(z) < tol0]
    neg_real = [z for z in others if abs(z) >= tol0 and abs(z.imag) < tol0]
    internal = [z for z in others if abs(z.imag) >= tol0]
    G_all = [float(sy.spectrum.Gamma(n, l, m, sy.alpha0, sy.atilde0)) for m in qm.ms(l)]
    int_ok = np.allclose(sorted(z.real / scale for z in internal),
                         sorted((G_all[k] - G_all[0]) / scale for k in range(2, 2 * l + 1) for _ in (0, 1)),
                         rtol=1e-6, atol=10 * tol0 / scale)
    NUM(f"... {name}: the rest of the spectrum is 6 zero modes (global phase, |L_*|, M + M_c, J), one real "
        "negative eigenvalue and the internal modes Gamma_bk - Gamma_a (k >= 2)",
        len(zeros) == 6 and len(neg_real) == 1 and neg_real[0].real < 0 and int_ok and out["residual"] < 1e-9,
        note=f"{len(others) + 4} eigenvalues; equilibrium residual {out['residual']:.1e}/T_lt; "
             f"|zero modes| < {max(abs(z) for z in zeros) / scale:.0e}/T_abs")
    # the real mode is the standard saturation of superradiance: a spin excess is converted into cloud mass
    hh = 1e-5
    G = lambda al, at: float(sy.spectrum.Gamma(n, l, l, al, at))
    dGda = (G(sy.alpha0 * (1 + hh), sy.atilde0) - G(sy.alpha0 * (1 - hh), sy.atilde0)) / (2 * hh * sy.alpha0)
    dGdat = (G(sy.alpha0, sy.atilde0 + hh) - G(sy.alpha0, sy.atilde0 - hh)) / (2 * hh)
    p_thr = -2 * sy.X0 * (sy.alpha0 * dGda + (l / sy.alpha0 - 2 * sy.atilde0) * dGdat)
    if len(neg_real) == 1:
        ck.num(f"... {name}: that eigenvalue is the threshold-restoring mode, "
               "-2 X [alpha d/dalpha + (l/alpha - 2 atilde) d/datilde] (M Gamma_a) / M", neg_real[0].real, p_thr,
               rtol=1e-5, note="axisymmetric sector: Gamma_a relaxes to zero through eqn:master-Mdot, eqn:master-Sdot")
    if l == 1 and c["r"] > 1:
        ck.num(f"... {name}: nutation growth rate x T_flip (eqn:T_flip) = 1 + delta up to O(delta^2), "
               f"delta = {ls.T_flip_correction(par['S'], par['Sc'], par['Ls'], par['T_lt'], par['OmT'], par['g']):+.3f}",
               out["tilt"][0].real * ls.T_flip_paper(par["Sc"], par["Ls"], par["T_abs"]),
               1 + ls.T_flip_correction(par["S"], par["Sc"], par["Ls"], par["T_lt"], par["OmT"], par["g"]), rtol=0.08)

# =============================================================================
print("\n--- 5. Direct integration of the master equations -------------------------------")
# =============================================================================
if HAVE_NUMBA:
    import growth_rate_check as grc

    # (i) T_tidal/T_lt = 1/80: eqn:T_flip itself must hold to better than 1%
    r1 = grc.seeded_run(dict(alpha0=0.2, X0=0.05, r=2.0, ratio=80.0, geodetic=False, spectrum="detweiler"))
    ck.num("direct integration, S_c/L_* = 2, T_tidal/T_lt = 1/80, alpha = 0.2: measured growth rate of the "
           "cloud-orbit nutation x T_flip (eqn:T_flip) = 1", r1["fast_meas"][0] / r1["T_flip_rate"], 1.0, rtol=0.01,
           note=f"first correction delta = {r1['delta']:+.4f}; {r1['n_steps']} steps")
    ck.num("... the same run: measured rate = eigenvalue of the 2x2 matrix", r1["fast_meas"][0], r1["fast_lin"][0],
           rtol=1e-3)
    ck.num("... the same run: nutation frequency = Im p_fast", r1["fast_meas"][1], r1["fast_lin"][1], rtol=1e-4)
    ck.num("... the same run: the slow mode decays at 1/T_align (eqn:Talign-unlocked, sgn m' = -1), up to "
           "O(T_tidal/T_lt)", r1["slow_meas"][0], r1["T_align_rate"], rtol=0.02)
    # (ii) the paper's ratio T_tidal/T_lt = 0.2, with geodetic precession, on both sides of S_c = L_*
    r2 = grc.seeded_run(dict(alpha0=0.2, X0=0.05, r=3.0, ratio=5.0, geodetic=True, spectrum="detweiler"))
    ck.num("direct integration, S_c/L_* = 3, T_tidal/T_lt = 0.2, geodetic on: measured growth rate = linear "
           "eigenvalue", r2["fast_meas"][0], r2["fast_lin"][0], rtol=1e-3)
    ck.note("eqn:T_flip (leading order in T_tidal/T_lt) at T_tidal/T_lt = 0.2, the value of the paper's runs "
            "(S_c/L_* = 3, alpha = 0.2, geodetic precession on)",
            f"measured rate x T_flip = {r2['fast_meas'][0] / r2['T_flip_rate']:.4f}; first correction predicts "
            f"1 + delta = {1 + r2['delta']:.4f} (gamma_dS S T_lt = {1 - r2['wtilde_over_wlt']:.2f} in this run)")
    r3 = grc.seeded_run(dict(alpha0=0.2, X0=0.05, r=0.5, ratio=5.0, geodetic=False, spectrum="detweiler"))
    NUM("direct integration, S_c/L_* = 0.5 (S_c < L_* < S + S_c): the nutation is damped and the slow mode grows; "
        "both rates = linear eigenvalues",
        r3["fast_meas"][0] < 0 < r3["slow_meas"][0] and abs(r3["fast_meas"][0] / r3["fast_lin"][0] - 1) < 1e-3
        and abs(r3["slow_meas"][0] / r3["slow_lin"][0] - 1) < 1e-3,
        note=f"Re p_fast T_abs = {r3['fast_meas'][0]:.4f} (T_abs/T_flip = {r3['T_flip_rate']:.4f}), "
             f"Re p_slow T_abs = {r3['slow_meas'][0]:.4f} (-T_abs/T_align = {r3['T_align_rate']:.4f})")
else:
    ck.note("direct-integration checks skipped", "numba is not available; the pure-Python integrator would need "
            "~10 minutes for these three runs (run orbit-flip-instability/growth_rate_check.py instead)")

# --- the paper's own orbit-flip runs (stored results of growth_rate_check.py) ------------
res_path = os.path.join(NOTE_DIR, "results.json")
if os.path.exists(res_path):
    with open(res_path) as fh:
        stored = json.load(fh)
    for name, e in stored.get("E", {}).items():
        ck.num(f"paper's {e['label']} (Table 1; stored results of growth_rate_check.py): e-folds of the nutation "
               f"amplitude up to t = {e['t_lin']:.1f} T_abs,0 = int dt/T_flip with the instantaneous S_c, T_abs",
               e["lnW_growth"], e["I_paper"], rtol=0.02,
               note=f"amplitude {e['W0']:.1e} -> {e['W_lin']:.1e} rad; S_c/L_* {e['r_range'][0]:.2f} -> "
                    f"{e['r_range'][1]:.2f}; orbit flips at {e['t_flip']:.1f} T_abs,0")
        lc = e.get("local") or {}
        if lc:
            ck.num(f"... {e['label']}, near anti-alignment: local growth rate / Re p_fast of the 2x2 matrix "
                   "(largest deviation from 1)", max(abs(lc["meas_over_linear"][0] - 1), abs(lc["meas_over_linear"][1] - 1)),
                   0.0, atol=5e-3)
            ck.note(f"eqn:T_flip in the paper's {e['label']}",
                    f"near anti-alignment the measured rate is {lc['meas_over_paper'][0]:.4f}-{lc['meas_over_paper'][1]:.4f}"
                    f" x 1/T_flip (first correction: 1 + delta = {1 + lc['delta'][0]:.4f}-{1 + lc['delta'][1]:.4f}; "
                    f"small because gamma_dS S T_lt = {e['gdS_S_Tlt']:.2f} nearly cancels the Lense-Thirring term)")
else:
    ck.note("paper's orbit-flip runs", "orbit-flip-instability/results.json not found: run growth_rate_check.py")

ck.note("what grows as exp(t/T_flip) (\"the cloud-orbit tilt\")",
        "the amplitude of the cloud-orbit nutation, a mode oscillating at Omega_T (S_c - L_*)/L_*; the slowly varying "
        "cloud-orbit offset of the single-state solution decays instead (as sin beta)"
        + (f"; e.g. at S_c/L_* = 2, T_tidal/T_lt = 1/80, alpha = 0.2 the nutation turns at "
           f"{abs(r1['fast_meas'][1]):.3g}/T_abs and grows at {r1['fast_meas'][0]:.3f}/T_abs = "
           f"{r1['fast_meas'][0] / r1['T_flip_rate']:.3f}/T_flip"
           if HAVE_NUMBA else ""))

raise SystemExit(ck.summary())
