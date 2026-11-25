#!/usr/bin/env python3
"""Secs. 2.7-2.8 (sec:gauge, sec:azimuth) -- angular velocities of the frames, obliquity, azimuth.

Everything is derived from explicit, time-dependent rotation matrices:

* eqn:spin-axis-kinematics and eqn:Omega (Omega_x, Omega_y from the motion of S_hat);
* eqn:orbit-axis-dynamics (from eqn:dotL) and eqn:orbit-axis-kinematics (both lines);
* eqn:Omega-z, obtained by *solving* the y component (all three terms, signs included);
* tau_*.x' = -tau_{*,z}/sin(beta) and eqn:obliquity-kinematics (solving the x' projection);
* Omega' = Omega + betadot y and eqn:Omega-x-prime, eqn:Omega-y-prime, eqn:Omega-z-prime,
  also re-derived directly from the requirement that z' follows L_hat_*;
* eqn:azimuth-rate (from the definition of the azimuth) and its reduction to
  eqn:azimuth-rate-explicit, with general S_c and tau; plus an independent
  derivation of eqn:azimuth-rate-explicit from Euler-angle kinematics that does
  not use eqn:azimuth-rate at all.

Mutations of every sign of eqn:Omega-z, eqn:obliquity-kinematics and
eqn:azimuth-rate-explicit are shown to be detected.

Run:  python symbolic/check_frame_kinematics.py
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import sympy as sp

from checklib.verify import Checker
import frames_common as fc

_T0 = time.time()


def section(title):
    print(f"\n-- {title} " + "-" * max(3, 74 - len(title)) + f" [t = {time.time() - _T0:.1f} s]")


def zero(expr):
    """Exact zero test for small expressions with trigonometric denominators."""
    if isinstance(expr, sp.MatrixBase):
        return all(zero(e) for e in expr)
    return sp.simplify(sp.together(sp.sympify(expr))) == 0


ck = Checker("Secs. 2.7-2.8 -- frame angular velocities, obliquity and azimuth "
             "(eqn:spin-axis-kinematics ... eqn:azimuth-rate-explicit)")

# ---------------------------------------------------------------- symbols
S, Ls, gam = sp.symbols("S L_* gamma_dS", positive=True)
beta = sp.Symbol("beta", positive=True)                       # 0 < beta < pi
dbeta = sp.Symbol("betadot", real=True)
tx, ty, tz = sp.symbols("tau_x tau_y tau_z", real=True)
sx, sy, sz = sp.symbols("tau_*x tau_*y tau_*z", real=True)
Scx, Scy, Scz = sp.symbols("S_cx S_cy S_cz", real=True)
Ox, Oy, Oz = sp.symbols("Omega_x Omega_y Omega_z", real=True)
tau = sp.Matrix([tx, ty, tz])                                 # torque on the BH, eqn:torques (BH axes)
taus = sp.Matrix([sx, sy, sz])                                # tidal torque, eqn:tidal-torques (BH axes)
Sc = sp.Matrix([Scx, Scy, Scz])                               # cloud spin (BH axes)
Omega = sp.Matrix([Ox, Oy, Oz])                               # angular velocity of xyz w.r.t. the ff frame
sb, cb = sp.sin(beta), sp.cos(beta)
ex, ey, ez = sp.Matrix([1, 0, 0]), sp.Matrix([0, 1, 0]), sp.Matrix([0, 0, 1])
# eqn:axes, components along the BH axes
zp = sb * ex + cb * ez            # z' = L_hat_*
xp = cb * ex - sb * ez            # x'
yp = ey                           # y' = y
Svec = S * ez                     # BH spin
Lvec = Ls * zp                    # orbital angular momentum
perp = {sx: -sz * cb / sb}        # tau_*.L_hat_* = 0  (Sec. 2.6; check_backreaction.py)

# explicit rotating axes: Q(t) = Rz(phi) Ry(theta) Rz(chi), columns = BH axes in the freely falling frame
ph, th, ch = sp.symbols("phi theta chi", real=True)
dph, dth, dch = sp.symbols("phidot thetadot chidot", real=True)
EUL = dict(half_angles=[th], angles=[ph, ch])
Q = fc.euler_Q(ph, th, ch)
Qdot = Q.diff(ph) * dph + Q.diff(th) * dth + Q.diff(ch) * dch
Om_b = sp.Matrix([-dph * sp.sin(th) * sp.cos(ch) + dth * sp.sin(ch),
                  dph * sp.sin(th) * sp.sin(ch) + dth * sp.cos(ch),
                  dph * sp.cos(th) + dch])
Om_of_rates = dict(zip(Omega, Om_b))

# ===========================================================================
section("0. kinematics of a rotating triad")
ck.true("angular velocity of the explicit axes Q(t), along the axes themselves: vee(Q^T dQ/dt)",
        fc.is_zero_trig(fc.vee(Q.T * Qdot) - Om_b, **EUL))
A = sp.Matrix(sp.symbols("A_x A_y A_z", real=True))
dA = sp.Matrix(sp.symbols("Adot_x Adot_y Adot_z", real=True))
# a vector with components A(t) along the rotating axes is Q A in the ff frame
lhs = Qdot * A + Q * dA                       # d(Q A)/dt
rhs = Q * (dA + fc.cross(Om_b, A))            # Q [ dA/dt + Omega x A ]
ck.true("transport theorem: (dA/dt|_ff) along the rotating axes = dA/dt + Omega x A", fc.is_zero_trig(lhs - rhs, **EUL))


def ff_rate(comp, comp_dot):
    """(d/dt|_ff of a vector) on the BH axes, from its BH-frame components and their rates."""
    return comp_dot + fc.cross(Omega, comp)


# ===========================================================================
section("1. eqn:spin-axis-kinematics, eqn:Omega")
# dynamics: dS/dt|_ff = tau (eqn:torques); S_hat = S/|S|
Sgen = sp.Matrix(sp.symbols("s_1 s_2 s_3", real=True))
Shat_gen = Sgen / sp.sqrt(fc.dot(Sgen, Sgen))
dShat = sp.Matrix([sum(sp.diff(Shat_gen[i], Sgen[j]) * tau[j] for j in range(3)) for i in range(3)])
dShat = dShat.subs({Sgen[0]: 0, Sgen[1]: 0, Sgen[2]: S})
# eqn:spin-axis-kinematics (first equality): dS_hat/dt|_ff = (tau_x x + tau_y y)/S
ck.sym("eqn:spin-axis-kinematics: d(S_hat)/dt|_ff = (tau_x x + tau_y y)/S from dS/dt|_ff = tau",
       dShat, (tx * ex + ty * ey) / S)
# kinematics: S_hat = z is an axis of the rotating frame
kin = ff_rate(ez, sp.zeros(3, 1))
ck.true("eqn:spin-axis-kinematics: d(S_hat)/dt|_ff = Omega x z [= (Omega_y, -Omega_x, 0) on the BH axes], from the "
        "explicit axes: d(Q z)/dt = Q (Omega x z)", fc.is_zero_trig(Qdot * ez - Q * fc.cross(Om_b, ez), **EUL))
sol = sp.solve(list((kin - dShat)[:2]), [Ox, Oy], dict=True)[0]
# eqn:Omega: Omega_x = -tau_y/S, Omega_y = tau_x/S
ck.sym("eqn:Omega: Omega_x = -tau_y/S", sol[Ox], -ty / S)
ck.sym("eqn:Omega: Omega_y = +tau_x/S", sol[Oy], tx / S)
ck.true("eqn:Omega: Omega_z is left undetermined (the equation does not contain it)",
        Oz not in (kin - dShat).free_symbols)
Om_xy = {Ox: -ty / S, Oy: tx / S}             # eqn:Omega

# ===========================================================================
section("2. eqn:orbit-axis-dynamics")
# eqn:dotL (external frame):  dL_*/dt = -tau_* + gamma_dS (S + S_c) x L_*
dL_ext = -taus + gam * fc.cross(Svec + Sc, Lvec)
# the ff frame precesses at Omega_dS = gamma_dS L_* w.r.t. external axes: dA/dt = dA/dt|_ff + Omega_dS x A
dL_ff = dL_ext - fc.cross(gam * Lvec, Lvec)          # (the shift vanishes identically: L_* x L_* = 0)
Lgen = sp.Matrix(sp.symbols("l_1 l_2 l_3", real=True))
Lhat_gen = Lgen / sp.sqrt(fc.dot(Lgen, Lgen))
dLhat_dyn = sp.Matrix([sum(sp.diff(Lhat_gen[i], Lgen[j]) * dL_ff[j] for j in range(3)) for i in range(3)])
dLhat_dyn = dLhat_dyn.subs(dict(zip(Lgen, Lvec)))
# eqn:orbit-axis-dynamics: dL_hat_*/dt|_ff = -tau_*/L_* + gamma_dS (S + S_c) x L_hat_*
paper_dyn = -taus / Ls + gam * fc.cross(Svec + Sc, zp)
ck.true("eqn:orbit-axis-dynamics: d(L_hat_*)/dt|_ff = -tau_*/L_* + gamma_dS (S + S_c) x L_hat_*  "
        "(uses tau_*.L_hat_* = 0, i.e. constant L_*)", zero((dLhat_dyn - paper_dyn).subs(perp)))
ck.true("   without tau_*.L_hat_* = 0 the two differ by the component of tau_* along L_hat_*",
        zero(dLhat_dyn - paper_dyn - zp * fc.dot(taus, zp) / Ls) and not zero(dLhat_dyn - paper_dyn))

# ===========================================================================
section("3. eqn:orbit-axis-kinematics")
kin_L = ff_rate(zp, zp.diff(beta) * dbeta)          # d(L_hat_*)/dt|_ff on the BH axes
# eqn:orbit-axis-kinematics, first line:
#   betadot cos(beta) x + sin(beta) d(x)/dt - betadot sin(beta) z + cos(beta) d(z)/dt,  d(x)/dt = Omega x x, ...
line1 = dbeta * cb * ex + sb * fc.cross(Omega, ex) - dbeta * sb * ez + cb * fc.cross(Omega, ez)
# second line:  Omega x L_hat_* + betadot x'
line2 = fc.cross(Omega, zp) + dbeta * xp
ck.sym("eqn:orbit-axis-kinematics (first line)", kin_L, line1)
ck.sym("eqn:orbit-axis-kinematics (second line): Omega x L_hat_* + betadot x'", kin_L, line2)
bet_t = sp.Symbol("beta_t", real=True)               # beta as an independent real symbol for the explicit check
n_exp = sp.Matrix([sp.sin(bet_t), 0, sp.cos(bet_t)])
explicit = Qdot * n_exp + Q * n_exp.diff(bet_t) * dbeta
ck.true("   same from the explicit axes: d[Q(t) L_hat_*(beta(t))]/dt = Q [Omega x L_hat_* + betadot x']",
        fc.is_zero_trig(explicit - Q * (line2.subs(Om_of_rates).subs(beta, bet_t)),
                        half_angles=[th, bet_t], angles=[ph, ch]))
ck.true("   control: Omega x L_hat_* - betadot x' is rejected", not zero(kin_L - (fc.cross(Omega, zp) - dbeta * xp)))

# ===========================================================================
section("4. eqn:Omega-z, eqn:obliquity-kinematics")
eqs = (line2 - paper_dyn)                            # kinematics = dynamics, on the BH axes
eq_y = eqs[1].subs(Om_xy)
sol_Oz = sp.solve(eq_y, Oz)
ck.true("the y component involves Omega_z but not betadot, and determines Omega_z uniquely",
        len(sol_Oz) == 1 and dbeta not in eq_y.free_symbols)
Oz_derived = sol_Oz[0]


def Omega_z_paper(s1=-1, s2=-1, s3=+1, s4=+1, s5=-1):
    # eqn:Omega-z:
    #   Omega_z = - cot(beta) tau_y / S - tau_{*,y}/(L_* sin(beta)) + gamma_dS ( S + S_cz - cot(beta) S_cx )
    return (s1 * (cb / sb) * ty / S + s2 * sy / (Ls * sb) + s3 * gam * (S + s4 * Scz + s5 * (cb / sb) * Scx))


Oz_paper = Omega_z_paper()
ck.sym("eqn:Omega-z: Omega_z = -cot(beta) tau_y/S - tau_*y/(L_* sin(beta)) + gamma_dS (S + S_cz - cot(beta) S_cx)",
       Oz_derived, Oz_paper)
names = ["first term (-cot(beta) tau_y/S)", "second term (-tau_*y/(L_* sin(beta)))", "geodetic term (overall)",
         "S_cz inside the geodetic term", "cot(beta) S_cx inside the geodetic term"]
for i, nm in enumerate(names):
    signs = [-1, -1, +1, +1, -1]
    signs[i] *= -1
    ck.true(f"   control: flipping the sign of the {nm} is detected", not zero(Oz_derived - Omega_z_paper(*signs)))
# the three terms one by one
ck.sym("eqn:Omega-z, first term alone if L_hat_* is held fixed in the ff frame (no torque on the orbit)",
       sp.solve((line2)[1].subs(Om_xy), Oz)[0], -(cb / sb) * ty / S)
ck.sym("eqn:Omega-z, second term = -(tidal backreaction on the orbit).y / sin(beta)",
       sp.solve((line2 - (-taus / Ls))[1].subs(Om_xy), Oz)[0] - (-(cb / sb) * ty / S), -sy / (Ls * sb))
ck.sym("eqn:Omega-z, third term = [gamma_dS (S + S_c) x L_hat_*].y / sin(beta)",
       (gam * fc.cross(Svec + Sc, zp))[1] / sb, gam * (S + Scz - (cb / sb) * Scx))

# identity used for the x' projection
ck.sym("text above eqn:obliquity-kinematics: tau_*.x' = -tau_{*,z}/sin(beta) when tau_*.L_hat_* = 0",
       fc.dot(taus, xp).subs(perp), -sz / sb)
eq_xp = fc.dot(eqs, xp).subs(Om_xy).subs(perp)
sol_db = sp.solve(eq_xp, dbeta)
ck.true("the x' projection involves betadot but not Omega_z, and determines betadot uniquely",
        len(sol_db) == 1 and Oz not in eq_xp.free_symbols)
db_derived = sol_db[0]


def betadot_paper(s1=-1, s2=+1, s3=+1):
    # eqn:obliquity-kinematics (= eqn:master-beta):
    #   betadot = - tau_x/S + tau_{*,z}/(L_* sin(beta)) + gamma_dS S_cy
    return s1 * tx / S + s2 * sz / (Ls * sb) + s3 * gam * Scy


db_paper = betadot_paper()
ck.sym("eqn:obliquity-kinematics: betadot = -tau_x/S + tau_*z/(L_* sin(beta)) + gamma_dS S_cy", db_derived, db_paper)
for i, nm in enumerate(["-tau_x/S", "+tau_*z/(L_* sin(beta))", "+gamma_dS S_cy"]):
    signs = [-1, +1, +1]
    signs[i] *= -1
    ck.true(f"   control: flipping the sign of {nm} is detected", not zero(db_derived - betadot_paper(*signs)))
ck.sym("[(S + S_c) x L_hat_*].x' = S_cy  (origin of the geodetic term of eqn:obliquity-kinematics)",
       fc.dot(fc.cross(Svec + Sc, zp), xp), Scy)
# all three components at once
full = eqs.subs(Om_xy).subs({Oz: Oz_paper, dbeta: db_paper})
ck.true("with eqn:Omega, eqn:Omega-z and eqn:obliquity-kinematics as printed, eqn:orbit-axis-kinematics = "
        "eqn:orbit-axis-dynamics holds for all three components (given tau_*.L_hat_* = 0)", zero(full.subs(perp)))
ck.true("   the z' projection is the constraint itself: residual = tau_*.L_hat_*/L_* if it is not imposed",
        zero(fc.dot(full, zp) - fc.dot(taus, zp) / Ls))

# ===========================================================================
section("5. Omega' = Omega + betadot y; eqn:Omega-x-prime, eqn:Omega-y-prime, eqn:Omega-z-prime")
Ryb = fc.Ry(bet_t)
Qp = Q * Ryb                                            # orbit-frame axes (columns) in the ff frame
Qp_dot = Qdot * Ryb + Q * Ryb.diff(bet_t) * dbeta
Om_p_explicit = fc.vee(Qp.T * Qp_dot)                   # its angular velocity along x', y', z'
Om_tot = Omega + dbeta * ey                             # Omega' = Omega + betadot y (BH axes)
proj = sp.Matrix([fc.dot(Om_tot, xp), fc.dot(Om_tot, yp), fc.dot(Om_tot, zp)])
ck.true("the columns of Q Ry(beta) are the axes x', y', z' of eqn:axes",
        Ryb.subs(bet_t, beta) == sp.Matrix.hstack(xp, yp, zp))
ck.true("Omega' = Omega + betadot y: angular velocity of the explicit orbit-frame axes Q(t) Ry(beta(t)), "
        "projected on x', y', z'",
        fc.is_zero_trig(Om_p_explicit - proj.subs(Om_of_rates).subs(beta, bet_t),
                        half_angles=[th, bet_t], angles=[ph, ch]))
ck.true("   control: Omega' = Omega - betadot y is rejected",
        not fc.is_zero_trig(Om_p_explicit - proj.subs(dbeta, -dbeta).subs(Om_of_rates).subs(beta, bet_t),
                            half_angles=[th, bet_t], angles=[ph, ch]))
proj_tau = proj.subs(Om_xy)
# eqn:Omega-x-prime:  Omega'_x' = -(tau_y/S) cos(beta) - Omega_z sin(beta)
# eqn:Omega-y-prime:  Omega'_y' =  tau_x/S + betadot
# eqn:Omega-z-prime:  Omega'_z' = -(tau_y/S) sin(beta) + Omega_z cos(beta)
Opx_paper = -(ty / S) * cb - Oz * sb
Opy_paper = tx / S + dbeta
Opz_paper = -(ty / S) * sb + Oz * cb
ck.sym("eqn:Omega-x-prime: Omega'_x' = -(tau_y/S) cos(beta) - Omega_z sin(beta)", proj_tau[0], Opx_paper)
ck.sym("eqn:Omega-y-prime: Omega'_y' = tau_x/S + betadot", proj_tau[1], Opy_paper)
ck.sym("eqn:Omega-z-prime: Omega'_z' = -(tau_y/S) sin(beta) + Omega_z cos(beta)", proj_tau[2], Opz_paper)
ck.true("   control: sign flips of the Omega_z terms are detected",
        not zero(proj_tau[0] - (-(ty / S) * cb + Oz * sb)) and not zero(proj_tau[2] - (-(ty / S) * sb - Oz * cb)))
# independent route: z' = L_hat_* is an axis of the orbit frame, d(z')/dt|_ff = Omega' x z' = Omega'_y' x' - Omega'_x' y'
dyn_p = sp.Matrix([fc.dot(paper_dyn, xp), fc.dot(paper_dyn, yp), fc.dot(paper_dyn, zp)]).subs(perp)
ck.sym("direct check of eqn:Omega-y-prime: Omega'_y' = [d(L_hat_*)/dt|_ff].x'  (with eqn:obliquity-kinematics)",
       Opy_paper.subs(dbeta, db_paper), dyn_p[0])
ck.sym("direct check of eqn:Omega-x-prime: Omega'_x' = -[d(L_hat_*)/dt|_ff].y'  (with eqn:Omega-z)",
       Opx_paper.subs(Oz, Oz_paper), -dyn_p[1])

# ===========================================================================
section("6. eqn:azimuth-rate")
# external frame with z_ext = J_hat:  S_hat = (sin T cos F, sin T sin F, cos T), F = azimuth of S_hat about J
T_, F_, dT_, dF_ = sp.symbols("Theta varphi Thetadot varphidot", real=True)
Sh = sp.Matrix([sp.sin(T_) * sp.cos(F_), sp.sin(T_) * sp.sin(F_), sp.cos(T_)])
dSh = Sh.diff(T_) * dT_ + Sh.diff(F_) * dF_
Jh = ez
# eqn:azimuth-rate: varphidot = J_hat.(S_hat x dS_hat/dt) / (1 - (J_hat.S_hat)^2)
az = fc.dot(Jh, fc.cross(Sh, dSh)) / (1 - fc.dot(Jh, Sh) ** 2)
ck.sym("eqn:azimuth-rate: J_hat.(S_hat x dS_hat/dt)/(1 - (J_hat.S_hat)^2) is the rate of the azimuth of S_hat "
       "about J_hat (counter-clockwise), for any polar motion", az, dF_)
# the decomposition written above eqn:azimuth-rate
ck.sym("text above eqn:azimuth-rate: dS_hat - (J_hat x S_hat) dvarphi is orthogonal to J_hat x S_hat",
       fc.dot(dSh - fc.cross(Jh, Sh) * dF_, fc.cross(Jh, Sh)), 0)

# ===========================================================================
section("7. eqn:azimuth-rate-explicit")
# eqn:dotS (external frame): dS/dt = tau + gamma_dS L_* x S
dS_ext = tau + gam * fc.cross(Lvec, Svec)
dShat_ext = (dS_ext - ez * fc.dot(ez, dS_ext)) / S            # S_hat = z, |S| = S
Jvec = Svec + Sc + Lvec                                       # J = S + S_c + L_* on the BH axes
Jmag = sp.sqrt(fc.dot(Jvec, Jvec))
Jhat = Jvec / Jmag
az_derived = fc.dot(Jhat, fc.cross(ez, dShat_ext)) / (1 - fc.dot(Jhat, ez) ** 2)     # eqn:azimuth-rate
Jsym = sp.Symbol("J", positive=True)


def varphidot_paper(J, s1=+1, s2=+1, s3=-1, pref=None):
    # eqn:azimuth-rate-explicit (= eqn:master-varphi):
    #   varphidot = (J/S) [ S_cy tau_x + (L_* sin(beta) + S_cx)(gamma_dS L_* S sin(beta) - tau_y) ]
    #                     / [ (L_* sin(beta) + S_cx)^2 + S_cy^2 ]
    pref = J / S if pref is None else pref
    return pref * (s1 * Scy * tx + (Ls * sb + Scx) * (s2 * gam * Ls * S * sb + s3 * ty)) / ((Ls * sb + Scx) ** 2 + Scy ** 2)


# both sides are proportional to J = |J|: compare them divided by J (no square root left, exact rational identity)
ck.true("eqn:azimuth-rate-explicit from eqn:azimuth-rate, eqn:dotS and J = S + S_c + L_* (general S_c, tau)",
        zero(az_derived / Jmag - varphidot_paper(Jmag) / Jmag))
for nm, kw in (("S_cy tau_x", dict(s1=-1)), ("gamma_dS L_* S sin(beta)", dict(s2=-1)), ("tau_y", dict(s3=+1)),
               ("prefactor J/S (replaced by 1/S)", dict(pref=1 / S)), ("prefactor J/S (replaced by S/J)", dict(pref=S / Jmag))):
    ck.true(f"   control: a wrong {nm} is detected", not zero(az_derived / Jmag - varphidot_paper(Jmag, **kw) / Jmag))
ck.true("eqn:azimuth-rate-explicit does not contain Omega_z, tau_z or tau_*",
        not ({Oz, tz, sx, sy, sz} & varphidot_paper(Jsym).free_symbols))

# independent derivation from Euler-angle kinematics (does not use eqn:azimuth-rate):
# external frame with z_ext = J_hat; BH axes Q = Rz(varphi) Ry(Theta) Rz(chi), so that S_hat = Q z has azimuth varphi.
Qe = fc.euler_Q(F_, T_, ch)
ck.sym("Euler angles: S_hat = Q z has polar angle Theta and azimuth varphi about z_ext = J_hat", Qe * ez, Sh)
J_on_bh = (Qe.T * (Jsym * ez)).applyfunc(sp.simplify)         # J on the BH axes
dQe = Qe.diff(F_) * dF_ + Qe.diff(T_) * dT_ + Qe.diff(ch) * dch
w_body = fc.vee((Qe.T * dQe).applyfunc(sp.simplify)).applyfunc(sp.simplify)   # angular velocity w.r.t. external axes
# the BH axes rotate at Omega w.r.t. the ff frame, which precesses at gamma_dS L_* w.r.t. external axes (eqn:geodetic)
w_phys = (Omega + gam * Lvec).subs(Om_xy)
rates = sp.solve(list(w_body - w_phys), [dF_, dT_, dch], dict=True)[0]
phidot_euler = rates[dF_]
# J on the BH axes is also (L_* sin(beta) + S_cx, S_cy, S + S_cz + L_* cos(beta)); eliminate (Theta, chi)
Jx, Jy = sp.symbols("J_x J_y", real=True)
paper_in_J = (Jsym / S) * (Jy * tx + Jx * (gam * Ls * S * sb - ty)) / (Jx ** 2 + Jy ** 2)
ck.true("eqn:azimuth-rate-explicit written with J_x = L_* sin(beta) + S_cx, J_y = S_cy (BH axes)",
        zero(paper_in_J.subs({Jx: Jvec[0], Jy: Jvec[1]}) - varphidot_paper(Jsym)))
ck.true("independent derivation: Euler kinematics of the BH axes about a fixed J (rotating at Omega + gamma_dS L_*) "
        "gives eqn:azimuth-rate-explicit",
        zero(phidot_euler - paper_in_J.subs({Jx: J_on_bh[0], Jy: J_on_bh[1]})))
ck.true("   ... and the result does not depend on Omega_z", Oz not in phidot_euler.free_symbols)

raise SystemExit(ck.summary())
