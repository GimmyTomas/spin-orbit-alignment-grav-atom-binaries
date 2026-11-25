#!/usr/bin/env python3
"""Validation of the direct integrator of the master equations.

    python validation/validate_master.py [--spectrum detweiler|leaver|both] [--fast]

Sections
--------
A. ``gravatom.algebra``: angular-momentum matrices, Wigner matrices, radial
   integrals and the first-principles tidal matrix against the paper's
   shortcut eqn:Vbar-L*, eqn:Vb1a-Vb2a, eqn:tidal-coefficients; parity
   selection rule of Sec. 5.1.
B. The Runge--Kutta tableau and stepper.
C. Compiled/loop kernels against the literal numpy transcription.
D. Instantaneous identities at random states: conservation of
   ``S + S_c + L_*``, and every printed master equation (eqn:Omega,
   eqn:Omega-z, eqn:master-ca, eqn:master-cprime, eqn:master-Mdot,
   eqn:master-Sdot, eqn:master-beta, eqn:master-varphi) against the rates
   measured in the gauge-free inertial formulation; mutation tests.
E. Initial conditions of Sec. 5.1 and the parameter derivation of Table 1.
F. Integrated runs: agreement of the three formulations on frame-independent
   slow observables in both regimes, with and without geodetic precession;
   conservation laws monitored at every step; parity selection rule; passage
   through the coordinate singularity; orbit flip; alternative integrators.
G. Convergence table in ``rtol``.

Exit code 0 iff every check passes.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "symbolic"))

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm
from scipy.special import genlaguerre

from checklib.verify import Checker
from gravatom import _master_kernels as _k
from gravatom import algebra as al
from gravatom import timescales as tsc
from gravatom.master import HAVE_NUMBA, TABLE_RUNS, UNLOCKED_ORBIT, MasterSystem, Solution, table_system, time_grid
from gravatom.spectrum import Detweiler

# ----------------------------------------------------------------------------
# Numbers of the paper that section E compares against (strings keep the
# printed digits).  Table 1 (tab:runs), locked
# and unlocked rows, and the text of Sec. 5.1.  Update here when the paper is
# revised.
# ----------------------------------------------------------------------------
PRINTED = {
    "locked_q_a": {0.08: ("1.02", "1144"), 0.1: ("1.08", "1176")},         # X_0 -> (q, a/M_0)
    "B0": "0.04",
    "Tlt_over_Ttidal": "0.02",
    "unlocked_Sc0_over_L": {0.0128: "4.2", 0.0018: "0.60", 0.01: "3.3", 0.006: "2.0"},   # X_0 -> S_c,0/L_*
    "unlocked_q": "0.0017",
    "unlocked_a": "459",
    "S0_over_L": "8.3",
    "a_over_rc_locked": "46",
    "a_over_rc_unlocked": "3",
}
#: What the recipes of the runs give with the Leaver spectrum, rounded as in the
#: table, for the entries that differ from the printed ones in the last digits
#: (verified in section E through a second implementation of the recipes and a
#: second solver for the hyperfine splitting; the [NOTE]s give both numbers).
RECOMPUTED = {"locked_q_a": {0.08: ("1.01", "1148"), 0.1: ("1.08", "1180")}, "unlocked_a": "460"}


# ============================================================================
# helpers
# ============================================================================
def random_rotation(rng):
    return (al.rotation_matrix("z", rng.uniform(0, 2 * np.pi)) @ al.rotation_matrix("y", rng.uniform(0.2, 2.9))
            @ al.rotation_matrix("z", rng.uniform(0, 2 * np.pi)))


def random_state(rng, N):
    c = rng.normal(size=N) + 1j * rng.normal(size=N)
    return c / np.linalg.norm(c)


def relmax(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def inertial_rates(sy, yi):
    """Rates of frame-independent quantities measured in the inertial formulation.

    Nothing here uses Omega_z, eqn:master-beta or eqn:master-varphi: the
    obliquity rate is d/dt arccos(S_hat . L_hat_*), the azimuth rate is
    eqn:azimuth-rate, and the angular velocity of the node-locked BH triad of
    eqn:axes is obtained by differentiating its definition.
    """
    N = sy.N
    psi = yi[:N] + 1j * yi[N:2 * N]
    M, Sv, Lv = yi[2 * N], yi[2 * N + 1:2 * N + 4], yi[2 * N + 4:2 * N + 7]
    Q = sy.inertial_quantities(psi, M, Sv, Lv)
    S, L = np.linalg.norm(Sv), np.linalg.norm(Lv)
    sh, u = Sv / S, Lv / L
    dsh = (Q["dS"] - sh * (sh @ Q["dS"])) / S
    du = (Q["dL"] - u * (u @ Q["dL"])) / L
    cosb = sh @ u
    sinb = np.linalg.norm(np.cross(sh, u))
    f = sy.Mc0 / sy.mu
    # dS_c/dt and dM_c/dt straight from the Schroedinger equation
    Sc_dot = f * np.array([2.0 * np.real(np.vdot(Q["dpsi"], Li @ psi)) for Li in sy.basis.L])
    Mc_dot = sy.Mc0 * 2.0 * np.real(np.vdot(Q["dpsi"], psi))
    Jv = Sv + Lv + Q["Sc"]
    J = np.linalg.norm(Jv)
    jh = Jv / J
    # node-locked triad z = S_hat, y = S_hat x L_hat / sin(beta), x = y x z and its time derivative
    n = np.cross(sh, u)
    nn = np.linalg.norm(n)
    yh = n / nn
    xh = np.cross(yh, sh)
    dn = np.cross(dsh, u) + np.cross(sh, du)
    dyh = (dn - yh * (yh @ dn)) / nn
    dxh = np.cross(dyh, sh) + np.cross(yh, dsh)
    w_ext = np.array([sh @ dyh, xh @ dsh, yh @ dxh])        # angular velocity w.r.t. fixed axes, on (x, y, z)
    Omega = w_ext - sy.gamma_dS * L * np.array([sinb, 0.0, cosb])   # ... w.r.t. the freely falling frame
    return {
        "beta_dot": -(dsh @ u + sh @ du) / sinb,
        "varphi_dot": jh @ np.cross(sh, dsh) / (1.0 - (jh @ sh) ** 2),      # eqn:azimuth-rate
        "S_dot": sh @ Q["dS"], "M_dot": Q["dM"], "Lmag_dot": u @ Q["dL"],
        "J_dot": Q["dS"] + Q["dL"] + Sc_dot, "Sc_dot": Sc_dot, "Mc_dot": Mc_dot,
        "Omega": Omega, "Q": Q, "sinb": sinb, "cosb": cosb, "L": L, "S": S,
    }


def amplitude_rates_from_inertial(sy, yi):
    """d/dt of the BH-frame and orbit-frame amplitudes obtained by transporting
    the inertial state along its flow and re-projecting on the moving triad."""
    N = sy.N
    dyi = sy.rhs("inertial", yi, gauge=False)
    eps = 1e-5 / np.abs(dyi[:2 * N]).max()

    def proj(yv):
        u = sy.unpack("inertial", yv)
        return u["c_bh"], u["c_orb"]

    (bp, op), (bm, om) = proj(yi + eps * dyi), proj(yi - eps * dyi)
    return (bp - bm) / (2 * eps), (op - om) / (2 * eps)


def compare_solutions(a, b):
    """Maximum differences of frame-independent observables of two runs on the same time grid."""
    n = min(len(a.t), len(b.t))
    same = a.t[:n] == b.t[:n]
    n = n if same.all() else int(np.argmin(same))      # common prefix (a run may have stopped early)
    assert n >= 2
    sl = slice(0, n)
    return {
        "M": float(np.max(np.abs(a.M[sl] - b.M[sl]))),
        "S": float(np.max(np.abs(a.S[sl] - b.S[sl]))),
        "X": float(np.max(np.abs(a.X[sl] - b.X[sl])) / a.X[0]),
        "cos_beta_mean": float(np.max(np.abs(a.cos_beta_mean[sl] - b.cos_beta_mean[sl]))),
        "varphi": float(np.max(np.abs(a.varphi[sl] - b.varphi[sl]) / (1.0 + np.abs(a.varphi[sl])))),
        "cos_beta": float(np.max(np.abs(a.cos_beta[sl] - b.cos_beta[sl]))),
        "Sc_norm": float(np.max(np.abs(a.Sc_norm[sl] - b.Sc_norm[sl])) / a.Sc_norm[0]),
        "pop_bh": float(np.max(np.abs(a.pop_bh[sl] - b.pop_bh[sl]))),
        "pop_orb": float(np.max(np.abs(a.pop_orb[sl] - b.pop_orb[sl]))),
    }


SLOW = ("M", "S", "X", "cos_beta_mean", "varphi")          # slow / secular / beat-averaged observables
FAST = ("cos_beta", "Sc_norm", "pop_bh", "pop_orb")        # pointwise values that contain fast phases


def worst(d, keys):
    k = max(keys, key=lambda q: d[q])
    return d[k], k


def is_leaver(spectrum):
    return "leaver" in str(getattr(spectrum, "name", type(spectrum).__name__)).lower()


# ============================================================================
# A. algebra
# ============================================================================
def check_algebra():
    ck = Checker("A. gravatom.algebra -- operators and tidal matrix (Sec. 2.1-2.3)")
    rng = np.random.default_rng(11)

    # -- angular momentum: matrices of eqn:Lz/Lxy against the differential operators on Y_lm
    err = 0.0
    for l in (1, 2, 3):
        th, ph, w = al._sphere_rule(2 * l + 2)
        Lx, Ly, Lz = al.L_matrices_l(l)
        Lp_mat = Lx + 1j * Ly
        h = 1e-5
        Y = {m: al.Ylm(l, m, th, ph) for m in al.ms(l)}
        dY = {m: (al.Ylm(l, m, th + h, ph) - al.Ylm(l, m, th - h, ph)) / (2 * h) for m in al.ms(l)}
        for ib, mb in enumerate(al.ms(l)):
            # L_+ = e^{i phi} (d/dtheta + i cot(theta) d/dphi),  L_z = -i d/dphi
            LpY = np.exp(1j * ph) * (dY[mb] + 1j / np.tan(th) * (1j * mb) * Y[mb])
            LzY = mb * Y[mb]
            for ia, ma in enumerate(al.ms(l)):
                err = max(err, abs(np.sum(w * np.conj(Y[ma]) * LpY) - Lp_mat[ia, ib]))
                err = max(err, abs(np.sum(w * np.conj(Y[ma]) * LzY) - Lz[ia, ib]))
    ck.num("eqn:Lz-matrix-elements, eqn:Lxy-matrix-elements: matrices = <Y_lm'| L |Y_lm> with the "
           "differential operators, l = 1,2,3 (max abs deviation)", err, 0.0, atol=1e-8)
    b3 = al.Basis(3)
    comm = max(np.abs(b3.Lx @ b3.Ly - b3.Ly @ b3.Lx - 1j * b3.Lz).max(),
               np.abs(b3.Ly @ b3.Lz - b3.Lz @ b3.Ly - 1j * b3.Lx).max(),
               np.abs(b3.Lz @ b3.Lx - b3.Lx @ b3.Lz - 1j * b3.Ly).max())
    L2 = b3.Lx @ b3.Lx + b3.Ly @ b3.Ly + b3.Lz @ b3.Lz
    l_of = np.array([l for (_, l, _) in b3.states], dtype=float)
    ck.num("[L_i, L_j] = i eps_ijk L_k and L^2 = l(l+1) on the n <= 3 basis", max(comm, np.abs(L2 - np.diag(l_of * (l_of + 1))).max()),
           0.0, atol=1e-13)

    # -- Wigner d
    err = 0.0
    err_def = 0.0
    for l in (1, 2, 3):
        for beta in (0.3, 1.1, 2.6):
            d = al.wigner_d_l(l, beta)
            err = max(err, np.abs(d - expm(-1j * beta * al.L_matrices_l(l)[1])).max())
            # definition, eqn:rotated-nlm: |l m'> = sum_m d_mm' |l m>, i.e. Y_lm'(R^-1 r) = sum_m d_mm' Y_lm(r)
            R = al.rotation_matrix("y", beta)
            r = rng.normal(size=(3, 7))
            r /= np.linalg.norm(r, axis=0)
            rr = R.T @ r
            ang = lambda v: (np.arccos(v[2]), np.arctan2(v[1], v[0]))
            for j, mp in enumerate(al.ms(l)):
                lhs = al.Ylm(l, mp, *ang(rr))
                rhs = sum(d[i, j] * al.Ylm(l, m, *ang(r)) for i, m in enumerate(al.ms(l)))
                err_def = max(err_def, np.abs(lhs - rhs).max())
    ck.num("eqn:rotated-nlm: Wigner formula = exp(-i beta L_y), l = 1,2,3", err, 0.0, atol=1e-13)
    ck.num("eqn:rotated-nlm: sum_m d_mm'(beta) Y_lm(r) = Y_lm'(R_y(beta)^-1 r) at random points", err_def, 0.0, atol=1e-12)
    R = random_rotation(rng)
    U = b3.rotation_operator(R)
    errU = max(np.abs(U.conj().T @ b3.L[i] @ U - sum(R[i, j] * b3.L[j] for j in range(3))).max() for i in range(3))
    ck.num("rotation operator: U^+ L_i U = R_ij L_j and U unitary (random rotation)",
           max(errU, np.abs(U.conj().T @ U - np.eye(b3.N)).max()), 0.0, atol=1e-13)

    # -- radial integrals
    def R_nl(n, l, r):
        nrm = math.sqrt((2.0 / n) ** 3 * math.factorial(n - l - 1) / (2.0 * n * math.factorial(n + l)))
        x = 2.0 * r / n
        return nrm * np.exp(-r / n) * x**l * genlaguerre(n - l - 1, 2 * l + 1)(x)

    err = 0.0
    pairs = [(1, 0, 1, 0), (2, 0, 2, 0), (2, 1, 2, 1), (3, 2, 3, 2), (2, 1, 3, 1), (3, 2, 1, 0), (3, 2, 2, 0),
             (3, 0, 3, 2), (4, 3, 4, 3), (4, 3, 2, 1)]
    for (n1, l1, n2, l2) in pairs:
        num = quad(lambda r: R_nl(n1, l1, r) * R_nl(n2, l2, r) * r**4, 0, np.inf, epsabs=1e-13, epsrel=1e-13)[0]
        err = max(err, abs(num - al.radial_moment(n1, l1, n2, l2, 2)) / max(1.0, abs(num)))
    ck.num("<n'l'|r^2|nl>/r_c^2: exact rational evaluation = adaptive quadrature of R_n'l' R_nl r^4 (10 pairs)",
           err, 0.0, atol=1e-10)
    ortho = max(abs(al.radial_moment(n1, l, n2, l, 0) - (n1 == n2)) for l in range(3) for n1 in range(l + 1, 5)
                for n2 in range(l + 1, 5))
    ck.num("radial functions orthonormal: <n'l|nl> = delta_nn' (n, n' <= 4)", ortho, 0.0, atol=1e-13)
    diag = max(abs(al.radial_moment(n, l, n, l, 2) - 0.5 * n * n * (5 * n * n + 1 - 3 * l * (l + 1)))
               for n in range(1, 5) for l in range(n))
    ck.num("<nl|r^2|nl> = (n^2/2)[5n^2 + 1 - 3l(l+1)] r_c^2 (textbook closed form, n <= 4)", diag, 0.0, atol=1e-10)
    ck.num("cloud size <211|r^2|211> = 30 r_c^2, <322|r^2|322> = 126 r_c^2",
           abs(al.radial_moment(2, 1, 2, 1) - 30) + abs(al.radial_moment(3, 2, 3, 2) - 126), 0.0, atol=1e-11)

    # -- tidal matrix against the Wigner-Eckart shortcut eqn:Vbar-L*
    paperC = {(2, 1): 9.0, (3, 2): 9.0}
    for (n, l), C in paperC.items():
        b = al.Basis([(n, l, m) for m in al.ms(l)])
        err = 0.0
        for beta in (0.0, 0.4, 1.3, 2.2, 3.0):
            Vt = b.tidal_matrix_bh(beta)                       # T_tidal * Vbar, first principles
            Lzp = b.Lz * math.cos(beta) + b.Lx * math.sin(beta)
            Res = Vt + C * (Lzp @ Lzp)                         # eqn:Vbar-L*: must be A * identity
            A = np.trace(Res).real / b.N
            err = max(err, np.abs(Res - A * np.eye(b.N)).max())
        ck.num(f"eqn:Vbar-L*: T_tidal Vbar + C L_z'^2 = A*1 on the ({n},{l}) multiplet with C = 9 "
               "(first-principles quadrupole, 5 obliquities)", err, 0.0, atol=1e-12)
    for (n, l) in ((2, 1), (3, 2)):
        C, C1, C2 = al.tidal_coefficients(n, l)
        la = l
        C1_paper = 9.0 * (2 * la - 1) * math.sqrt(la / 2.0)             # C_1 = C (2 l_a - 1) sqrt(l_a/2)
        C2_paper = 9.0 * math.sqrt((2 * la - 1) * la) / 2.0             # C_2 = C sqrt((2 l_a - 1) l_a)/2
        tab = {(2, 1): (9 / math.sqrt(2), 9 / 2, 9), (3, 2): (27, 27 / math.sqrt(6), 9)}[(n, l)]
        ck.num(f"eqn:tidal-coefficients |{n}{l}{l}>: C from the matrix", C, tab[2], rtol=1e-12)
        ck.num(f"eqn:Vb1a-Vb2a / eqn:tidal-coefficients |{n}{l}{l}>: C_1", C1, tab[0], rtol=1e-12)
        ck.num(f"eqn:Vb1a-Vb2a / eqn:tidal-coefficients |{n}{l}{l}>: C_2", C2, tab[1], rtol=1e-12)
        ck.num(f"C_1 = C(2l_a-1)sqrt(l_a/2), C_2 = C sqrt((2l_a-1)l_a)/2 consistent with the table, |{n}{l}{l}>",
               abs(C1_paper - tab[0]) + abs(C2_paper - tab[1]), 0.0, atol=1e-12)
        b = al.Basis([(n, l, m) for m in al.ms(l)])
        err = 0.0
        for beta in (0.3, 1.0, 1.9, 2.8):
            V = b.tidal_matrix_bh(beta)
            err = max(err, abs(V[1, 0] + tab[0] * math.sin(beta) * math.cos(beta)),      # eqn:Vb1a-Vb2a
                      abs(V[2, 0] + tab[1] * math.sin(beta) ** 2))
        ck.num(f"eqn:Vb1a-Vb2a: beta dependence -C_1 sin(b)cos(b), -C_2 sin^2(b) for |{n}{l}{l}>", err, 0.0, atol=1e-12)
    # states b_i with i >= 3 do not couple to |a>
    worst_c = 0.0
    smallest_kept = np.inf
    for (n, l) in ((3, 2), (4, 3)):
        b = al.Basis([(n, l, m) for m in al.ms(l)])
        for beta in (0.5, 1.4, 2.5):
            V = (0.25 * np.einsum("i,j,ijab->ab", *(2 * [np.array([math.sin(beta), 0, math.cos(beta)])]), b.Q_raw))
            worst_c = max(worst_c, np.abs(V[3:, 0]).max())
            smallest_kept = min(smallest_kept, np.abs(V[1:3, 0]).min())
    ck.num("|b_i>, i >= 3, do not couple to |a> through Vbar: |322> (b_3, b_4) and |433> (b_3..b_6), "
           "raw quadrature", worst_c, 0.0, atol=1e-12, note=f"while |Vbar_b1a|, |Vbar_b2a| >= {smallest_kept:.2f}/T_tidal")

    # -- arbitrary direction of L_hat_*
    err_cov = 0.0
    err_axi = 0.0
    for _ in range(5):
        R = random_rotation(rng)
        u = R @ np.array([0.0, 0.0, 1.0])
        U = b3.rotation_operator(R)
        V = b3.tidal_matrix(u)
        err_cov = max(err_cov, np.abs(V - U @ b3.tidal_matrix([0, 0, 1]) @ U.conj().T).max())
        Lu = b3.L_dot(u)
        err_axi = max(err_axi, np.abs(V @ Lu - Lu @ V).max())
    ck.num("eqn:Vbar-quad for arbitrary L_hat_*: Vbar(R z) = U(R) Vbar(z) U(R)^+ (n <= 3 basis)", err_cov, 0.0, atol=1e-11)
    ck.num("[Vbar, L_hat_* . L] = 0 (axisymmetry behind eqn:Lcons), arbitrary direction", err_axi, 0.0, atol=1e-11)
    # explicit angular dependence quoted below eqn:Vbar-quad
    th, ph, w = al._sphere_rule(8)
    beta = 0.77
    lhs = (math.cos(beta) * np.cos(th) + math.sin(beta) * np.sin(th) * np.cos(ph))
    Y = np.array([al.Ylm(l, m, th, ph) for (_, l, m) in al.Basis(2).states])
    Vang = np.einsum("ap,p,bp,p->ab", Y.conj(), 3 * lhs**2 - 1, Y, w)
    b2 = al.Basis(2)
    Rad = np.array([[al.radial_moment(na, la, nb, lb) for (nb, lb, _) in b2.states] for (na, la, _) in b2.states])
    ck.num("BH-frame matrix from r.L_* = cos(b)cos(th) + sin(b)sin(th)cos(ph) (text below eqn:Vbar-quad)",
           np.abs(0.25 * Vang * Rad - b2.tidal_matrix_bh(beta)).max(), 0.0, atol=1e-12)

    # -- parity selection rule (Sec. 5.1) at the level of the matrix elements
    Qraw = b2.Q_raw
    l0 = [i for i, (_, l, _) in enumerate(b2.states) if l == 0]
    l1 = [i for i, (_, l, _) in enumerate(b2.states) if l == 1]
    cross = max(np.abs(Qraw[:, :, l0][:, :, :, l1]).max(), np.abs(Qraw[:, :, l0][:, :, :, l0]).max())
    ck.num("parity/triangle selection rules: <n00|Vbar|21m> = <n00|Vbar|n'00> = 0 for |100>, |200> "
           "(raw quadrature, all 9 tensor components)", cross, 0.0, atol=1e-13)
    nz = np.abs(b3.Q_raw)
    tol = 1e-10 * nz.max()          # the relative threshold used by Basis (round-off depends on the BLAS in use)
    ck.true("clean separation between vanishing and non-vanishing quadrupole elements (n <= 3): "
            f"largest suppressed {nz[nz < tol].max():.1e}, smallest kept {nz[nz >= tol].min():.2f}",
            nz[nz < tol].max() < 1e-11 and nz[nz >= tol].min() > 1e-3
            and np.count_nonzero(np.abs(b3.Q)) == np.count_nonzero(nz >= tol), kind="NUM ")
    ck.true("coupling graph: from the |21m> triplet only the triplet is reachable in the n <= 2 basis",
            b2.coupled_set([b2.index(2, 1, 1)]) == [b2.index(2, 1, m) for m in (1, 0, -1)], kind="NUM ")

    # -- time dependence through M (M_* fixed): T_tidal(M) Vbar(M) is constant
    sy = MasterSystem(0.2, 0.08, 0.7, 300.0, beta0=0.9, ecc=0.4)
    V1 = sy.Vbar_bh(0.9, 1.0) * sy.T_tidal(1.0)
    V2 = sy.Vbar_bh(0.9, 1.07) * sy.T_tidal(1.07)
    ck.num("eqn:T_tidal: T_tidal(M) Vbar(M) independent of M at fixed M_*, a, e  (Vbar ~ M^-2)",
           np.abs(V1 - V2).max(), 0.0, atol=1e-12)
    ck.num("eqn:T_tidal with M_* = q(1+X)M: both printed forms agree at the initial state",
           sy.T_tidal(1.0), sy.alpha0**3 * sy.a_orb**3 * (1 - sy.ecc**2) ** 1.5 / (sy.q * (1 + sy.X0)), rtol=1e-13)
    return ck.summary()


# ============================================================================
# B. tableau and stepper
# ============================================================================
def check_stepper():
    ck = Checker("B. Dormand-Prince 8(5,3) tableau and stepper")
    C, A, B, E3, E5 = _k.tableau()
    ck.num("row sums of A equal the nodes c_i", np.abs(A.sum(axis=1) - C).max(), 0.0, atol=1e-14)
    errq = max(abs(B @ C**k - 1.0 / (k + 1)) for k in range(8))
    ck.num("quadrature order conditions sum_i b_i c_i^k = 1/(k+1), k = 0..7", errq, 0.0, atol=1e-14)
    ck.num("error estimators annihilate constants: sum E3 = sum E5 = 0", abs(E3.sum()) + abs(E5.sum()), 0.0, atol=1e-13)
    # empirical order of the propagator on a nonlinear problem (one step, halving h)
    f = lambda y: np.array([y[1], -math.sin(y[0]) - 0.1 * y[1] * y[0]])

    def one_step(y, h):
        K = np.zeros((12, 2))
        K[0] = f(y)
        for s in range(1, 12):
            K[s] = f(y + h * (A[s, :s] @ K[:s]))
        return y + h * (B @ K)

    y0 = np.array([1.0, 0.3])
    ref = solve_ivp(lambda t, y: f(y), (0, 0.8), y0, rtol=1e-13, atol=1e-15, method="DOP853", dense_output=True).sol
    e1 = np.abs(one_step(y0, 0.8) - ref(0.8)).max()
    e2 = np.abs(one_step(y0, 0.4) - ref(0.4)).max()
    order = math.log2(e1 / e2) - 1.0
    ck.true(f"local error scales as h^9 (measured global order {order:.2f} from one step at h and h/2)",
            7.5 < order < 9.5, kind="NUM ")
    return ck.summary()


# ============================================================================
# C. kernels vs literal transcription
# ============================================================================
def check_kernels(spectrum):
    ck = Checker(f"C. loop kernels ({'numba' if HAVE_NUMBA else 'pure Python'}) vs literal numpy right-hand sides")
    rng = np.random.default_rng(5)
    worst_all = {}
    for basis in (2, 3):
        for geo in (True, False):
            sy = MasterSystem(0.2, 0.08, 0.3, 200.0, beta0=0.7, ecc=0.3, basis=basis, geodetic=geo, spectrum=spectrum)
            for gauge in (True, False):
                for frame in ("bh", "orbit", "inertial"):
                    e = 0.0
                    for _ in range(3):
                        c = random_state(rng, sy.N)
                        y = sy.pack(frame, c, 1.0 + 0.004 * rng.uniform(), sy.S0 * rng.uniform(0.985, 1.0),
                                    rng.uniform(0.2, 2.9), 0.3, rotation=random_rotation(rng))
                        a, b = sy.rhs(frame, y, gauge), sy.rhs_fast(frame, y, gauge)
                        N = sy.N
                        e = max(e, np.abs(a[:2 * N] - b[:2 * N]).max() / np.abs(a[:2 * N]).max(),
                                np.max(np.abs(a[2 * N:] - b[2 * N:]) / (np.abs(a[2 * N:]) + 1e-3 * np.abs(a[2 * N:]).max())))
                    key = (basis, frame)
                    worst_all[key] = max(worst_all.get(key, 0.0), e)
    for (basis, frame), e in worst_all.items():
        ck.num(f"frame={frame:8s} n <= {basis}: kernel = literal equations (random states, geodetic on/off, "
               "both phase gauges; max rel. deviation)", e, 0.0, atol=1e-9 if basis == 3 else 1e-11)
    # the polynomial representation of H0(S_hat) used by the kernel is an independent construction
    sy = MasterSystem(0.2, 0.08, 0.3, 200.0, beta0=0.7, basis=3, spectrum=spectrum)
    E, G = sy.frequencies(sy.alpha0, sy.atilde0)
    s = np.array([0.3, -0.5, 0.81])
    s /= np.linalg.norm(s)
    H_poly = np.zeros((sy.N, sy.N), dtype=complex)
    sL = sy.basis.L_dot(s)
    for (n, l, k) in sy.basis.multiplets:
        sl = slice(k, k + 2 * l + 1)
        w = (E + 1j * G)[sl]
        p = sy._vinv[l, :2 * l + 1, :2 * l + 1] @ w
        H_poly[sl, sl] = sum(p[j] * np.linalg.matrix_power(sL[sl, sl], j) for j in range(2 * l + 1))
    U = sy.basis.rotation_operator(euler=(math.atan2(s[1], s[0]), math.acos(s[2]), 0.0))
    H_rot = (U * (E + 1j * G)[None, :]) @ U.conj().T
    ck.num("H0(S_hat): interpolating polynomial in S_hat.L = U diag(E + i Gamma) U^+ (n <= 3)",
           np.abs(H_poly - H_rot).max() / np.abs(H_rot).max(), 0.0, atol=1e-10)
    # surrogate accuracy
    sy = MasterSystem(0.2, 0.08, 0.3, 200.0, beta0=0.7, spectrum=spectrum)
    err = 0.0
    for _ in range(20):
        al_, at_ = sy.alpha0 * (1 + 0.03 * rng.uniform()), sy.atilde0 + 0.04 * rng.uniform(-1, 0.2)
        e1, g1 = sy.frequencies(al_, at_)
        e2, g2 = sy.frequencies(al_, at_, exact=True)
        tri = sy.basis.multiplet_slice(2, 1)
        err = max(err, np.abs(e1 - e2)[tri].max() / np.abs(e2[tri]).max(), np.abs(g1 - g2)[tri].max() / np.abs(g2[tri]).max())
    tol = 1e-10 if isinstance(spectrum, Detweiler) else 1e-6
    ck.num(f"Chebyshev spectrum surrogate vs direct calls of {sy.spectrum.name} on the |21m> triplet "
           "(20 random points, rel. to the largest |dE|, |Gamma|)", err, 0.0, atol=tol)
    return ck.summary()


# ============================================================================
# D. instantaneous identities
# ============================================================================
def check_identities(spectrum):
    ck = Checker("D. instantaneous identities at random states (Secs. 2.4-2.8)")
    rng = np.random.default_rng(2024)
    acc = {}

    def upd(key, val):
        acc[key] = max(acc.get(key, 0.0), float(val))

    mut = {"Omega_z: sign of the tau_y term": np.inf, "Omega_z: sign of the tau_*y term": np.inf,
           "Omega_z: sign of the geodetic term": np.inf, "Omega_z: cot(beta) S_cx -> + cot(beta) S_cx": np.inf,
           "master-beta: sign of tau_*z term": np.inf, "master-beta: sign of gamma_dS S_cy": np.inf,
           "master-varphi: sign of tau_y": np.inf, "master-varphi: sign of gamma_dS term": np.inf,
           "master-ca: sign of i m Omega_z": np.inf, "master-ca: tau_y L_x - tau_x L_y -> opposite sign": np.inf,
           "inertial: H_dS not applied to the cloud (J no longer conserved)": np.inf}
    ntrial = 12
    for trial in range(ntrial):
        geo = trial % 3 != 2
        basis = 3 if trial % 2 == 0 else 2
        sy = MasterSystem(0.2, 0.08, [0.3, 0.02, 1.5][trial % 3], [200.0, 60.0, 500.0][trial % 3], beta0=0.7,
                          ecc=[0.0, 0.3, 0.6][trial % 3], basis=basis, geodetic=geo, spectrum=spectrum)
        N = sy.N
        b = sy.basis
        c = random_state(rng, N)
        M, S, beta = 1.0 + 0.004 * rng.uniform(), sy.S0 * rng.uniform(0.985, 1.0), rng.uniform(0.25, 2.9)
        R = random_rotation(rng)
        yi = sy.pack("inertial", c, M, S, beta, rotation=R)
        r = inertial_rates(sy, yi)
        Q = sy.bh_quantities(c, M, S, beta)
        tau, ts, Sc = Q["tau"], Q["tau_star"], Q["Sc"]
        tscale = np.abs(tau).max() + np.abs(ts).max() + sy.gamma_dS * sy.L_star * (S + np.abs(Sc).max())
        # --- conservation laws from the right-hand sides
        upd("J", np.abs(r["J_dot"]).max() / tscale)
        upd("Sc", np.abs(r["Sc_dot"] - (-r["Q"]["tau"] + r["Q"]["tau_star"]
                                        + sy.gamma_dS * np.cross(yi[2 * N + 4:2 * N + 7], r["Q"]["Sc"]))).max() / tscale)
        upd("L", abs(r["Lmag_dot"]) / tscale)
        upd("tauL", abs(ts @ np.array([math.sin(beta), 0, math.cos(beta)])) / np.abs(ts).max())
        upd("M", abs(r["M_dot"] + r["Mc_dot"]) / abs(r["M_dot"]))
        # --- vectors agree between formulations
        upd("tau", max(relmax(r["Q"]["tau"], R @ tau), relmax(r["Q"]["tau_star"], R @ ts), relmax(r["Q"]["Sc"], R @ Sc)))
        # --- master equations vs measured rates
        upd("Mdot", abs(Q["M_dot"] / r["M_dot"] - 1))
        upd("Sdot", abs(Q["S_dot"] - r["S_dot"]) / np.abs(tau).max())
        rate = abs(Q["beta_dot"]) + abs(Q["varphi_dot"]) + np.abs(tau).max() / S
        upd("beta", abs(Q["beta_dot"] - r["beta_dot"]) / rate)
        upd("varphi", abs(Q["varphi_dot"] - r["varphi_dot"]) / rate)
        Om_paper = np.array([-tau[1] / S, tau[0] / S, Q["Omega_z"]])        # eqn:Omega, eqn:Omega-z
        oscale = np.abs(r["Omega"]).max()
        upd("Omega_xy", np.abs(r["Omega"][:2] - Om_paper[:2]).max() / oscale)
        upd("Omega_z", abs(r["Omega"][2] - Om_paper[2]) / oscale)
        dc_num, dco_num = amplitude_rates_from_inertial(sy, yi)
        yb = sy.pack("bh", c, M, S, beta)
        dyb = sy.rhs("bh", yb, gauge=False)
        dc_b = dyb[:N] + 1j * dyb[N:2 * N]
        dyo = sy.rhs("orbit", sy.pack("orbit", c, M, S, beta), gauge=False)
        dc_o = dyo[:N] + 1j * dyo[N:2 * N]
        # subtract the common diagonal (reference-energy) rotation scale: compare relative to the frame terms
        fscale = max(np.abs(dc_b - (-1j * Q["E"] + Q["Gamma"]) * c).max(), 1e-300)
        upd("ca", np.abs(dc_num - dc_b).max() / fscale)
        upd("cprime", np.abs(dco_num - dc_o).max() / fscale)
        # --- |J| and K from the BH-frame equations alone
        Scd = (sy.Mc0 / sy.mu) * np.array([2 * np.real(np.vdot(dc_b, Li @ c)) for Li in b.L])
        sb, cb = math.sin(beta), math.cos(beta)
        Jv = Q["J_vec"]
        Jd = np.array([sy.L_star * cb * Q["beta_dot"] + Scd[0], Scd[1], Q["S_dot"] + Scd[2] - sy.L_star * sb * Q["beta_dot"]])
        upd("J_bh", abs(Jv @ Jd) / (Q["J"] * tscale))
        # --- phase gauge
        dg = sy.rhs("bh", yb, gauge=True)
        dcg = dg[:N] + 1j * dg[N:2 * N]
        upd("gauge", max(abs(np.vdot(c, dcg).imag), np.abs(dg[2 * N:] - dyb[2 * N:]).max() / np.abs(dyb[2 * N:]).max(),
                         np.abs(np.outer(dcg, c.conj()) + np.outer(c, dcg.conj())
                                - np.outer(dc_b, c.conj()) - np.outer(c, dc_b.conj())).max() / np.abs(dc_b).max()))
        # --- mutation tests: deliberately wrong variants must disagree with the measured rates
        cot = cb / sb
        g, Ls = sy.gamma_dS, sy.L_star
        Oz_terms = [-cot * tau[1] / S, -ts[1] / (Ls * sb), g * (S + Sc[2] - cot * Sc[0])]

        def mis(val, ref, scale):
            return abs(val - ref) / scale

        mut["Omega_z: sign of the tau_y term"] = min(mut["Omega_z: sign of the tau_y term"],
                                                     mis(-Oz_terms[0] + Oz_terms[1] + Oz_terms[2], r["Omega"][2], abs(Oz_terms[0])))
        mut["Omega_z: sign of the tau_*y term"] = min(mut["Omega_z: sign of the tau_*y term"],
                                                      mis(Oz_terms[0] - Oz_terms[1] + Oz_terms[2], r["Omega"][2], abs(Oz_terms[1])))
        if geo:
            psi = yi[:N] + 1j * yi[N:2 * N]
            dpsi_bad = r["Q"]["dpsi"] + 1j * (r["Q"]["HdS"] @ psi)          # Schroedinger equation without H_dS
            Scd_bad = (sy.Mc0 / sy.mu) * np.array([2 * np.real(np.vdot(dpsi_bad, Li @ psi)) for Li in b.L])
            Jd_bad = r["Q"]["dS"] + r["Q"]["dL"] + Scd_bad
            key = "inertial: H_dS not applied to the cloud (J no longer conserved)"
            mut[key] = min(mut[key], np.abs(Jd_bad).max() / np.abs(g * np.cross(yi[2 * N + 4:2 * N + 7], r["Q"]["Sc"])).max())
            mut["Omega_z: sign of the geodetic term"] = min(mut["Omega_z: sign of the geodetic term"],
                                                            mis(Oz_terms[0] + Oz_terms[1] - Oz_terms[2], r["Omega"][2], abs(Oz_terms[2])))
            alt = Oz_terms[0] + Oz_terms[1] + g * (S + Sc[2] + cot * Sc[0])
            mut["Omega_z: cot(beta) S_cx -> + cot(beta) S_cx"] = min(mut["Omega_z: cot(beta) S_cx -> + cot(beta) S_cx"],
                                                                     mis(alt, r["Omega"][2], abs(g * cot * Sc[0])))
            mut["master-beta: sign of gamma_dS S_cy"] = min(mut["master-beta: sign of gamma_dS S_cy"],
                                                            mis(-tau[0] / S + ts[2] / (Ls * sb) - g * Sc[1], r["beta_dot"], abs(g * Sc[1])))
            num = Sc[1] * tau[0] + (Ls * sb + Sc[0]) * (-g * Ls * S * sb - tau[1])
            vd = (Q["J"] / S) * num / ((Ls * sb + Sc[0]) ** 2 + Sc[1] ** 2)
            mut["master-varphi: sign of gamma_dS term"] = min(mut["master-varphi: sign of gamma_dS term"],
                                                              mis(vd, r["varphi_dot"], abs(vd - Q["varphi_dot"]) / 2))
        mut["master-beta: sign of tau_*z term"] = min(mut["master-beta: sign of tau_*z term"],
                                                      mis(-tau[0] / S - ts[2] / (Ls * sb) + g * Sc[1], r["beta_dot"], abs(ts[2] / (Ls * sb))))
        num = Sc[1] * tau[0] + (Ls * sb + Sc[0]) * (g * Ls * S * sb + tau[1])
        vd = (Q["J"] / S) * num / ((Ls * sb + Sc[0]) ** 2 + Sc[1] ** 2)
        mut["master-varphi: sign of tau_y"] = min(mut["master-varphi: sign of tau_y"],
                                                  mis(vd, r["varphi_dot"], abs(vd - Q["varphi_dot"]) / 2))
        V = Q["Vbar"]
        dca = (-1j * Q["E"] + Q["Gamma"] - 1j * b.mz * Q["Omega_z"]) * c - 1j * ((V + (tau[1] * b.Lx - tau[0] * b.Ly) / S) @ c)
        mut["master-ca: sign of i m Omega_z"] = min(mut["master-ca: sign of i m Omega_z"],
                                                    np.abs(dca - dc_num).max() / np.abs(dca - dc_b).max())
        dca = (-1j * Q["E"] + Q["Gamma"] + 1j * b.mz * Q["Omega_z"]) * c - 1j * ((V - (tau[1] * b.Lx - tau[0] * b.Ly) / S) @ c)
        mut["master-ca: tau_y L_x - tau_x L_y -> opposite sign"] = min(
            mut["master-ca: tau_y L_x - tau_x L_y -> opposite sign"], np.abs(dca - dc_num).max() / np.abs(dca - dc_b).max())

    lab = f"({ntrial} random states/orientations/parameter sets, n <= 2 and n <= 3, e = 0..0.6; max rel. residual)"
    ck.num(f"d/dt (S + S_c + L_*) = 0 from eqn:dotS, eqn:dotL and the Schroedinger equation {lab}", acc["J"], 0.0, atol=1e-11)
    ck.num("eqn:dotSc: dS_c/dt = -tau + tau_* + gamma_dS L_* x S_c from d<psi|L|psi>/dt", acc["Sc"], 0.0, atol=1e-11)
    ck.num("eqn:Lcons: d|L_*|/dt = 0 and tau_* . L_hat_* = 0", max(acc["L"], acc["tauL"]), 0.0, atol=1e-11)
    ck.num("mass conservation: dM/dt + dM_c/dt = 0 with dM_c/dt from the Schroedinger equation (eqn:dotM)", acc["M"], 0.0, atol=1e-11)
    ck.num("eqn:torques, eqn:tidal-torques, eqn:cloud-observables (printed double sums) = operator form "
           "eqn:cloud-spin-fluxes evaluated in rotated fixed axes", acc["tau"], 0.0, atol=1e-10)
    ck.num("eqn:master-Mdot = dM/dt of the inertial formulation", acc["Mdot"], 0.0, atol=1e-10)
    ck.num("eqn:master-Sdot = d|S|/dt of the inertial formulation", acc["Sdot"], 0.0, atol=1e-10)
    ck.num("eqn:master-beta = d/dt arccos(S_hat . L_hat_*) of the inertial formulation", acc["beta"], 0.0, atol=1e-10)
    ck.num("eqn:master-varphi = eqn:azimuth-rate evaluated with the inertial dS_hat/dt", acc["varphi"], 0.0, atol=1e-10)
    ck.num("eqn:Omega (Omega_x, Omega_y) = angular velocity of the node-locked triad minus Omega_dS", acc["Omega_xy"], 0.0, atol=1e-10)
    ck.num("eqn:Omega-z = z-component of the same angular velocity", acc["Omega_z"], 0.0, atol=1e-10)
    ck.num("eqn:master-ca = d/dt [U(R(t))^+ psi(t)] along the inertial flow (finite-difference transport; "
           "relative to the non-diagonal terms)", acc["ca"], 0.0, atol=1e-6)
    ck.num("eqn:master-cprime (with eqn:Omega-x-prime..z-prime) = d/dt of the orbit-frame projection", acc["cprime"], 0.0, atol=1e-6)
    ck.num("BH-frame equations alone: d|J|^2/dt = 0, hence dK/dt = 0 (eqn:Scons)", acc["J_bh"], 0.0, atol=1e-11)
    ck.num("parallel-transport phase gauge: Im<c|dc/dt> = 0 and no bilinear rate or slow variable is changed", acc["gauge"], 0.0, atol=1e-12)
    for name, val in mut.items():
        ck.true(f"mutation test, {name}: detected (misfit {val:.2f} of the mutated term)", val > 0.5, kind="NUM ")
    return ck.summary()


# ============================================================================
# E. initial conditions and Table-1 parameters
# ============================================================================
def check_initial(spectrum):
    ck = Checker("E. initial conditions of Sec. 5.1 and parameters of Table 1")
    sy = MasterSystem.from_ratios(0.2, 0.08, 0.85, 0.02, B0=0.04, spectrum=spectrum)
    b = sy.basis
    n, l, m = sy.dominant
    # independent evaluation of the requested ratios from the definitions
    T_lt = 1.0 / (spectrum.E(n, l, m, sy.alpha0, sy.atilde0) - spectrum.E(n, l, m - 1, sy.alpha0, sy.atilde0))
    T_tid = sy.alpha0**3 * sy.a_orb**3 / (sy.q * (1 + sy.X0))                       # eqn:T_tidal, e = 0, M_0 = 1
    Lst = math.sqrt(sy.q**2 * (1 + sy.X0) ** 3 * sy.a_orb / (1 + sy.q))             # eqn:orbital-definitions
    ck.num("from_ratios: T_lt,0/T_tidal,0 = 0.02 (eqn:T_lt definition with plain E differences, eqn:T_tidal)",
           T_lt / T_tid, 0.02, rtol=1e-8 if isinstance(spectrum, Detweiler) else 1e-3)
    ck.num("from_ratios: B_0 = (S_0 + S_c0)/L_* = 0.04 (eqn:backreaction-parameter)",
           (sy.atilde0 + sy.X0 / sy.alpha0) / Lst, 0.04, rtol=1e-12)
    ck.num("initial BH spin on the |211> threshold: Gamma_211(alpha_0, atilde_0) = 0 (relative to |Gamma_210|)",
           spectrum.Gamma(2, 1, 1, sy.alpha0, sy.atilde0) / abs(spectrum.Gamma(2, 1, 0, sy.alpha0, sy.atilde0)), 0.0,
           atol=1e-9 if isinstance(spectrum, Detweiler) else 1e-5)
    # locked state
    c, info = sy.locked_initial_state(full_output=True)
    Q = sy.bh_quantities(c, 1.0, sy.S0, sy.beta0)
    ia = sy.ia
    tau = Q["tau"]
    calV = Q["Vbar"] + (tau[1] * b.Lx - tau[0] * b.Ly) / sy.S0                       # eqn:mathcal-V
    err = 0.0
    for ib in range(b.N):
        if ib == ia:
            continue
        den = Q["E"][ia] - Q["E"][ib] - (b.mz[ia] - b.mz[ib]) * Q["Omega_z"] - 1j * Q["Gamma"][ib]
        err = max(err, abs(c[ib] - calV[ib, ia] / den * c[ia]))                       # eqn:adiabatic-elimination
    ck.num("locked initial state satisfies eqn:adiabatic-elimination self-consistently (all b != a)", err, 0.0, atol=1e-12)
    ck.num("locked initial state: unit norm", np.linalg.norm(c), 1.0, rtol=1e-14)
    ck.true("locked initial state: |100>, |200> exactly empty", c[0] == 0 and c[1] == 0, kind="NUM ")
    bare = info["bare"]
    ck.true("self-consistency matters: |c_b1| changes by "
            f"{abs(abs(c[ia + 1]) / abs(bare[ia + 1]) - 1) * 100:.0f}% w.r.t. the bare formula (V -> Vbar, Omega_z -> 0); "
            f"1/(1+S_c/S) = {1 / (1 + (sy.X0 / sy.alpha0) / sy.S0):.3f}, ratio found {abs(c[ia + 1]) / abs(bare[ia + 1]):.3f}",
            abs(abs(c[ia + 1]) / abs(bare[ia + 1]) - 1 / (1 + (sy.X0 / sy.alpha0) / sy.S0)) < 0.05, kind="NUM ")
    ce = sy.locked_initial_state(mode="eigenstate")
    dy = sy.rhs("bh", sy.pack("bh", ce), gauge=True)
    N = sy.N
    stat = np.abs(dy[:2 * N]).max() * sy.timescales()["T_lt"]
    dy0 = sy.rhs("bh", sy.pack("bh", c), gauge=True)
    stat0 = np.abs(dy0[:2 * N]).max() * sy.timescales()["T_lt"]
    ck.true(f"mode='eigenstate' is quasi-stationary: T_lt |dc/dt| = {stat:.1e} (adiabatic formula: {stat0:.1e})",
            stat < 1e-3 and stat < stat0, kind="NUM ")
    # unlocked state
    for cb0 in (0.75, -0.6):
        sy = MasterSystem.from_ratios(0.08, 0.01, cb0, 5.0, q=0.0017, spectrum=spectrum)
        c = sy.unlocked_initial_state()
        Q = sy.bh_quantities(c, 1.0, sy.S0, sy.beta0)
        u = np.array([math.sin(sy.beta0), 0.0, math.cos(sy.beta0)])
        mp = 1.0 if cb0 > 0 else -1.0
        ck.num(f"unlocked initial state (cos beta_0 = {cb0}): S_c = m'_0 X_0 M_0^2/alpha_0 L_hat_*, m'_0 = sgn(cos beta_0)",
               np.abs(Q["Sc"] - mp * sy.X0 / sy.alpha0 * u).max(), 0.0, atol=1e-14)
        ck.num(f"unlocked initial state (cos beta_0 = {cb0}): eigenstate of Vbar, tidal torque vanishes "
               "(relative to M_c0/(mu T_tidal))", np.abs(Q["tau_star"]).max() * sy.T_tidal() / (sy.Mc0 / sy.mu), 0.0, atol=1e-12)
    T_lt = 1.0 / spectrum.dE(2, 1, 1, 0, sy.alpha0, sy.atilde0)
    ck.num("from_ratios(q=...): T_tidal,0/T_lt,0 = 0.2", sy.T_tidal() / T_lt, 0.2, rtol=1e-12)

    # --- leading-order adiabatic populations, eqn:locked-populations (Sec. 3.2), against the exact solution
    sy = MasterSystem.from_ratios(0.2, 0.08, 0.85, 0.002, B0=0.04, spectrum=spectrum)
    c = sy.locked_initial_state()
    ts = sy.timescales()
    Q = sy.bh_quantities(c, 1.0, sy.S0, sy.beta0)
    ia = sy.ia
    sb, cb = math.sin(sy.beta0), math.cos(sy.beta0)
    C1, C2 = 9 / math.sqrt(2), 9 / 2
    ScS = (sy.X0 / sy.alpha0) / sy.S0
    r = ts["T_lt"] / ts["T_tidal"]
    cb1 = -r * C1 * sb * cb / (1 + ScS - Q["Omega_z"] * ts["T_lt"]) * c[ia]          # eqn:locked-populations
    cb2 = -r / 2 * C2 * sb**2 / (1 - Q["Omega_z"] * ts["T_lt"]) * c[ia]
    ck.num("eqn:locked-populations c_b1 = leading order of the self-consistent eqn:adiabatic-elimination "
           "(T_lt/T_tidal = 0.002; neglected: O(T_lt/T_tidal), O(T_lt/T_abs))", (c[ia + 1] / cb1).real, 1.0, rtol=5e-3)
    # eqn:locked-populations uses H_lt = L_z/T_lt, i.e. E_a - E_b2 = 2/T_lt: exact for eqn:E_nlm, not for Leaver
    nonlin = (Q["E"][ia] - Q["E"][ia + 2]) * ts["T_lt"] / 2.0 - 1.0
    ck.num("eqn:locked-populations c_b2, same limit, times 2/[(E_a - E_b2) T_lt] (the formula assumes a splitting "
           f"linear in m; here (E_a - E_b2) T_lt/2 - 1 = {nonlin * 100:.2f}% at alpha = 0.2, so that the printed c_b2 is "
           f"off by {abs((c[ia + 2] / cb2).real - 1) * 100:.1f}%)", (c[ia + 2] / cb2).real * (1.0 + nonlin), 1.0, rtol=5e-3)

    # --- the explicit form of eqn:adiabatic-elimination (the initial state of the paper's locked runs)
    sy = MasterSystem.from_ratios(0.2, 0.08, 0.85, 0.02, B0=0.04, spectrum=spectrum)
    b, ia = sy.basis, sy.ia
    cx = sy.locked_initial_state(mode="explicit")
    tsx = sy.timescales()
    sb, cb = math.sin(sy.beta0), math.cos(sy.beta0)
    C1, C2 = 9 / math.sqrt(2), 9 / 2
    S, Sc = sy.S0, sy.X0 / sy.alpha0
    Oz = -math.sqrt(2.0) * C1 * Sc * cb / (tsx["T_tidal"] * sy.L_star) + sy.gamma_dS * (S + Sc)      # eqn:Omega-z-locked
    E, G = sy.frequencies(sy.alpha0, sy.atilde0, 1.0, exact=True)
    r1 = -C1 * sb * cb / tsx["T_tidal"] / ((E[ia] - E[ia + 1]) * (1 + Sc / S) - Oz - 1j * G[ia + 1])  # eqn:Vb1a-Vb2a,
    r2 = -C2 * sb * sb / tsx["T_tidal"] / (E[ia] - E[ia + 2] - 2 * Oz - 1j * G[ia + 2])               # eqn:locked-feedback
    ck.num("locked initial state, mode='explicit': c_b1/c_a and c_b2/c_a = eqn:adiabatic-elimination with "
           "eqn:locked-feedback, eqn:Vb1a-Vb2a and eqn:Omega-z-locked written out (widths kept)",
           max(abs(cx[ia + 1] / cx[ia] / r1 - 1), abs(cx[ia + 2] / cx[ia] / r2 - 1)), 0.0, atol=1e-9)
    ck.num("mode='explicit': unit norm", np.linalg.norm(cx), 1.0, rtol=1e-14)
    ck.true("mode='explicit': |100>, |200> exactly empty", cx[0] == 0 and cx[1] == 0, kind="NUM ")
    c_sc = sy.locked_initial_state()
    d1 = [abs(abs(cx[ia + k] / c_sc[ia + k]) - 1) for k in (1, 2)]
    sy2 = MasterSystem.from_ratios(0.2, 0.08, 0.85, 0.002, B0=0.04, spectrum=spectrum)
    cx2, cs2 = sy2.locked_initial_state(mode="explicit"), sy2.locked_initial_state()
    d2 = [abs(abs(cx2[ia + k] / cs2[ia + k]) - 1) for k in (1, 2)]
    ck.true("mode='explicit' vs the self-consistent solution of eqn:adiabatic-elimination: |c_b1|, |c_b2| differ by "
            f"{d1[0] * 100:.1f}%, {d1[1] * 100:.1f}% at T_lt/T_tidal = 0.02 and by {d2[0] * 100:.2f}%, {d2[1] * 100:.2f}% "
            "at 0.002 (the difference is O(T_lt/T_tidal))", max(d1) < 0.08 and max(d2) < 0.25 * max(d1), kind="NUM ")
    sys_ = MasterSystem.from_ratios(0.2, 0.08, 0.85, 0.02, B0=0.04, seed="explicit", spectrum=spectrum)
    Sc_seed = sys_.cloud_spin(sys_.locked_initial_state(mode="explicit"))
    ck.num("from_ratios(B0=0.04, seed='explicit'): B_0 = (S_0 + |S_c,0|)/L_* with |S_c,0| of the initial state itself "
           "(self-consistent)", (sys_.S0 + Sc_seed) / sys_.L_star, 0.04, rtol=1e-12,
           note=f"|S_c,0| = {Sc_seed:.6f} (pure |211>: {sys_.X0 / sys_.alpha0:.6f}); q = {sys_.q:.6f} (pure: {sy.q:.6f})")
    ck.num("... and system.Sc0_B0 records that |S_c,0|", sys_.Sc0_B0, Sc_seed, rtol=1e-12)

    # --- the Table-1 helper: the runs are built from the recipes that define them
    err = 0.0
    for name, par in TABLE_RUNS.items():
        syt, ct = table_system(name, spectrum=spectrum)
        tst = syt.timescales()
        err = max(err, abs(np.linalg.norm(ct) - 1.0), abs(math.cos(syt.beta0) - par["cos_beta0"]))
        if par["regime"] == "locked":         # B_0 with |S_c,0| of the (explicit) initial state, and the ratio of timescales
            err = max(err, abs(tst["T_lt"] / tst["T_tidal"] / par["Tlt_over_Ttidal"] - 1.0),
                      abs((syt.S0 + syt.cloud_spin(ct)) / syt.L_star / par["B0"] - 1.0),
                      np.abs(ct - syt.locked_initial_state(mode="explicit")).max())
        syp, _ = table_system(name, spectrum=spectrum, printed=True)
        err = max(err, abs(syp.q - par["printed"][0]), abs(syp.a_orb - par["printed"][1]))
    ck.num("table_system: the locked runs of tab:runs are built with B_0 = 0.04 (|S_c,0| of the explicit initial state), "
           "T_lt,0/T_tidal,0 = 0.02 and cos beta_0 (and all runs with the printed q, a for printed=True)", err, 0.0, atol=1e-9)
    unl = [n for n, par in TABLE_RUNS.items() if par["regime"] == "unlocked"]
    orbits = {(table_system(n, spectrum=spectrum)[0].q, table_system(n, spectrum=spectrum)[0].a_orb) for n in unl}
    ref = [table_system(n, spectrum=spectrum)[0] for n in unl if TABLE_RUNS[n]["X0"] == UNLOCKED_ORBIT["X0_ref"]][0]
    tsr = ref.timescales()
    ck.num("table_system: the unlocked runs share one orbit, fixed at X_0 = 0.006 by S_c,0 = 2 L_* and "
           "T_tidal,0 = 0.2 T_lt,0", max(len(orbits) - 1.0, abs(tsr["Sc0"] / ref.L_star / UNLOCKED_ORBIT["Sc0_over_Lstar"] - 1),
                                         abs(tsr["T_tidal"] / tsr["T_lt"] / UNLOCKED_ORBIT["Ttidal_over_Tlt"] - 1)), 0.0,
           atol=1e-9, note=f"(q, a/M_0) = ({ref.q:.8f}, {ref.a_orb:.3f}) with this spectrum")
    sy2_ = MasterSystem.from_ratios(0.08, UNLOCKED_ORBIT["X0_ref"], -0.6, 1.0 / UNLOCKED_ORBIT["Ttidal_over_Tlt"],
                                    Sc0_over_Lstar=UNLOCKED_ORBIT["Sc0_over_Lstar"], spectrum=spectrum)
    ck.num("... the same orbit from MasterSystem.from_ratios at X_0 = 0.006 (second implementation: table_system uses "
           "gravatom.timescales.solve_shared_unlocked_orbit)", max(abs(sy2_.q / ref.q - 1), abs(sy2_.a_orb / ref.a_orb - 1)),
           0.0, atol=1e-9)
    sy_o, _ = table_system("unlocked-flip-1", spectrum=spectrum, q=None, Sc0_over_Lstar=3.3)
    ck.num("table_system overrides: q=None, Sc0_over_Lstar=3.3 derives the orbit for that run alone "
           "(T_lt,0/T_tidal,0 = 5 for the run itself)",
           max(abs(sy_o.timescales()["Sc0"] / sy_o.L_star / 3.3 - 1), abs(sy_o.timescales()["T_lt"] / sy_o.T_tidal() / 5.0 - 1)),
           0.0, atol=1e-9)

    # --- Table 1 / Sec. 5.1: internal consistency of the printed parameters
    a_l = [float(a) for (_, a) in PRINTED["locked_q_a"].values()]
    ck.val(f"Sec. 5.1: a = {a_l[0]:.0f} M_0 in units of r_c,0 = M_0/alpha_0^2 (locked runs, 'a ~ 46 r_c,0')",
           a_l[0] * 0.2**2, PRINTED["a_over_rc_locked"])
    a_u = float(PRINTED["unlocked_a"])
    ck.val(f"Sec. 5.1: a = {a_u:.0f} M_0 in units of r_c,0 (unlocked runs, 'a ~ 3 r_c,0')", a_u * 0.08**2,
           PRINTED["a_over_rc_unlocked"])
    # unlocked rows: S_c0/L_* with L_* from eqn:orbital-definitions, S_c0 = X_0 M_0^2/alpha_0, a = 459 as printed
    rows = PRINTED["unlocked_Sc0_over_L"]

    def ratio(X0, q, a=a_u):
        return (X0 / 0.08) / math.sqrt(q**2 * (1 + X0) ** 3 * a / (1 + q))

    def q_interval(X0, quoted):
        dec = len(quoted.split(".")[1])
        half = 0.5 * 10.0 ** (-dec)
        from scipy.optimize import brentq as _b
        f = lambda target: _b(lambda q: ratio(X0, q) - target, 1e-4, 1e-2)
        return f(float(quoted) + half), f(float(quoted) - half)       # ratio decreases with q

    lo = max(q_interval(X0, quo)[0] for X0, quo in rows.items())
    hi = min(q_interval(X0, quo)[1] for X0, quo in rows.items())
    q_p = float(PRINTED["unlocked_q"])
    got = ", ".join(f"{ratio(X0, q_p):.3g} (quoted {quo})" for X0, quo in rows.items())
    ck.true(f"Table 1 (unlocked): the four S_c0/L_* entries are reproduced by one mass ratio, {lo:.6f} < q < {hi:.6f}, "
            f"which overlaps the quoted 'q ~ {PRINTED['unlocked_q']}' only for q > {lo:.5f}  [with q = {q_p} exactly: {got}]",
            lo < hi and lo < 0.00175 and hi > 0.00165, kind="NUM ")
    from scipy.optimize import brentq as _b2
    q_rec = _b2(lambda q: ratio(UNLOCKED_ORBIT["X0_ref"], q) - UNLOCKED_ORBIT["Sc0_over_Lstar"], 1e-4, 1e-2)
    ck.true(f"Table 1 (unlocked): that interval contains the L_* of the recipe, S_c,0 = 2 L_* at X_0 = 0.006 "
            f"(q = {q_rec:.6f} at a = {a_u:.0f}), whatever the spectrum", lo < q_rec < hi, kind="NUM ")
    S0 = spectrum.threshold(2, 1, 1, 0.08)
    ck.val(f"Sec. 5.1: 'S_0/L_* ~ 8.3' with that L_* (X_0 = 0.006) and S_0 on the {spectrum.name} threshold",
           S0 / (0.006 / 0.08 / 2.0), PRINTED["S0_over_L"])
    for X0, (q_s, a_s) in PRINTED["locked_q_a"].items():
        ck.val(f"Table 1 (locked): B_0 from the printed q = {q_s}, a = {a_s}, X_0 = {X0} (eqn:orbital-definitions)",
               (spectrum.threshold(2, 1, 1, 0.2) + X0 / 0.2)
               / math.sqrt(float(q_s) ** 2 * (1 + X0) ** 3 * float(a_s) / (1 + float(q_s))), PRINTED["B0"])
    (X1, (q1, a1)), (X2, (q2_, a2_)) = PRINTED["locked_q_a"].items()
    T1 = 0.02 * 0.2**3 * float(a1) ** 3 / (float(q1) * (1 + X1))       # T_lt,0 implied by eqn:T_tidal and the printed row
    T2 = 0.02 * 0.2**3 * float(a2_) ** 3 / (float(q2_) * (1 + X2))
    ck.num("Table 1 (locked): the two printed (q, a) pairs imply the same T_lt,0(alpha_0 = 0.2) "
           f"= {T1:.4g} M_0 (to the rounding of q)", T1, T2, rtol=1e-2)
    T_det = 1.0 / Detweiler().dE(2, 1, 1, 0, 0.2, Detweiler().threshold(2, 1, 1, 0.2))
    T_this = 1.0 / spectrum.dE(2, 1, 1, 0, 0.2, spectrum.threshold(2, 1, 1, 0.2))
    if is_leaver(spectrum):
        # the table was generated with a Leaver spectrum: q and a follow from the recipes
        txt = []
        for name in ("locked-alignment", "locked-anti-alignment"):
            par = TABLE_RUNS[name]
            X0 = par["X0"]
            syl, cl = table_system(name, spectrum=spectrum)
            qq, aa = tsc.solve_locked_orbit(0.2, X0, 0.04, 0.02, spectrum=spectrum, Sc0=syl.cloud_spin(cl))
            ck.num(f"Table 1 (locked, X_0 = {X0}): (q, a) of table_system = gravatom.timescales.solve_locked_orbit with "
                   "|S_c,0| of the initial state (second implementation of the recipe)",
                   max(abs(qq / syl.q - 1), abs(aa / syl.a_orb - 1)), 0.0, atol=1e-9)
            q_r, a_r = RECOMPUTED["locked_q_a"][X0]
            ck.val(f"Table 1 (locked, X_0 = {X0}): q from B_0 = 0.04, T_lt,0/T_tidal,0 = 0.02, rounded as in the table",
                   syl.q, q_r, source="expected")
            ck.val(f"Table 1 (locked, X_0 = {X0}): a/M_0, rounded as in the table", syl.a_orb, a_r, source="expected")
            txt.append(f"X_0 = {X0}: printed ({PRINTED['locked_q_a'][X0][0]}, {PRINTED['locked_q_a'][X0][1]}), recomputed "
                       f"({syl.q:.4f}, {syl.a_orb:.1f})")
        # the one spectral input of the recipe, through a solver that shares no code with the table
        from gravatom.leaver import solve_omega
        at = float(spectrum.threshold(2, 1, 1, 0.2))
        w1, w0 = (solve_omega(2, 1, m, 0.2, at, digits=13, method="direct") for m in (1, 0))
        ck.num("T_lt,0(alpha_0 = 0.2) = 1/(E_211 - E_210) of the Leaver table = direct-integration solver "
               "(no continued fraction)", T_this, 1.0 / float((w1 - w0).real), rtol=1e-9)
        ck.note("tab:runs, (q, a/M_0) of the locked runs (Table 1)",
                "; ".join(txt) + f". The printed rows imply T_lt,0 = {0.5 * (T1 + T2):.6g} M_0 (eqn:T_tidal with the printed q, "
                f"a and T_lt,0/T_tidal,0 = 0.02), {T_this / (0.5 * (T1 + T2)) - 1:.1%} below the Leaver value {T_this:.6g} M_0 "
                "verified above, i.e. a hyperfine splitting E_211 - E_210 larger by that amount")
        a_rec = ref.a_orb
        ck.val("Table 1 (unlocked): a/M_0 of the shared orbit, rounded as in the table", a_rec, RECOMPUTED["unlocked_a"], source="expected")
        ck.val("Table 1 (unlocked) / Sec. 5.1: q of the shared orbit", ref.q, PRINTED["unlocked_q"])
        a_each = [MasterSystem.from_ratios(0.08, X0, 0.5, 5.0, q=q_p, spectrum=spectrum).a_orb for X0 in rows]
        ck.note("tab:runs, a/M_0 of the unlocked runs (Table 1)",
                f"printed {PRINTED['unlocked_a']}, recomputed {a_rec:.2f} with q = {ref.q:.7f} (one orbit, fixed at X_0 = 0.006 "
                f"by S_c,0 = 2 L_* and T_tidal,0 = 0.2 T_lt,0; a ~ T_lt,0^(2/7) at fixed L_*). Imposing T_tidal,0/T_lt,0 = 0.2 "
                f"on each run separately with q = {q_p} would give " + ", ".join(f"{a:.1f}" for a in a_each))
    else:
        ck.true(f"[info] Table 1 was generated with Leaver frequencies: the printed locked rows imply T_lt,0 = {T1:.4g} M_0 "
                f"= {T1 / T_det:.2f} x the Detweiler value eqn:T_lt ({T_det:.4g}); q and a are therefore not reproduced "
                "with this spectrum (run with --spectrum leaver)", abs(T1 / T_det - 0.8) < 0.05, kind="NUM ")
    return ck.summary()


# ============================================================================
# F. integrated runs
# ============================================================================
def run_sets(spectrum, fast):
    """Parameter sets: (name, system, initial state, duration in units of T_lt,0, regime).

    Durations of the unlocked sets are fixed fractions of T_abs,0, so that no
    run reaches a stopping condition whatever the spectrum.
    """
    s = 0.3 if fast else 1.0
    sets = []

    def absorb(sy, x):          # x T_abs,0 in units of T_lt,0
        ts = sy.timescales()
        return x * ts["T_abs"] / ts["T_lt"]

    sy = MasterSystem.from_ratios(0.2, 0.08, 0.85, 0.02, B0=0.04, spectrum=spectrum)
    sets.append(("L1 locked, weak backreaction, geodetic", sy, sy.locked_initial_state(), 4000 * s, "locked"))
    sy = MasterSystem.from_ratios(0.2, 0.05, -0.3, 0.05, B0=2.0, spectrum=spectrum, geodetic=False)
    sets.append(("L2 locked, strong backreaction B0 = 2, no geodetic", sy, sy.locked_initial_state(), 4000 * s, "locked"))
    sy = MasterSystem.from_ratios(0.2, 0.08, 0.5, 0.03, B0=0.5, ecc=0.5, spectrum=spectrum)
    sets.append(("L3 locked, e = 0.5, bare initial state, geodetic", sy, sy.locked_initial_state(mode="bare"), 3000 * s, "locked"))
    sy = MasterSystem.from_ratios(0.2, 0.03, 0.6, 5.0, q=0.05, spectrum=spectrum)
    sets.append(("U1 unlocked, S_c < L_*, geodetic", sy, sy.unlocked_initial_state(), absorb(sy, 1.2) * s, "unlocked"))
    sy = MasterSystem.from_ratios(0.2, 0.03, -0.7, 5.0, q=0.01, spectrum=spectrum, geodetic=False)
    sets.append(("U2 unlocked, S_c > L_*, no geodetic", sy, sy.unlocked_initial_state(), absorb(sy, 0.45) * s, "unlocked"))
    sy = MasterSystem.from_ratios(0.2, 0.03, -0.7, 5.0, q=0.01, spectrum=spectrum)
    sets.append(("U3 unlocked, S_c > L_*, geodetic", sy, sy.unlocked_initial_state(), absorb(sy, 0.45) * s, "unlocked"))
    sy = MasterSystem.from_ratios(0.2, 0.06, 0.4, 1.0, q=0.3, spectrum=spectrum)
    rng = np.random.default_rng(8)
    c = np.zeros(5, dtype=complex)
    c[2:] = random_state(rng, 3)
    sets.append(("I1 intermediate T_lt = T_tidal, random triplet state, geodetic", sy, c, absorb(sy, 1.2) * s, "mixed"))
    return sets


def check_runs(spectrum, fast):
    ck = Checker(f"F. integrated runs ({spectrum.name}; {'numba' if HAVE_NUMBA else 'SciPy fallback'})")
    rtol = 1e-11 if HAVE_NUMBA else 1e-9
    slow_tol, fast_tol, cons_tol = (1e-8, 1e-5, 1e-9) if HAVE_NUMBA else (1e-6, 1e-3, 1e-7)
    sols = {}
    for (name, sy, c0, dur, regime) in run_sets(spectrum, fast or not HAVE_NUMBA):
        ts = sy.timescales()
        T = dur * ts["T_lt"] * (0.05 if not HAVE_NUMBA else 1.0)
        tev = time_grid(T, 40, kind="both")
        run = {}
        t0 = time.time()
        for frame in ("bh", "orbit", "inertial"):
            run[frame] = sy.integrate(c0, frame=frame, t_eval=tev, rtol=rtol, sin_stop=1e-4)
        wall = time.time() - t0
        sols[name] = (sy, c0, run, T)
        ok = all(r.info["status"] == 0 for r in run.values())
        steps = "/".join(str(r.info["n_steps"]) for r in run.values())
        info = (f"T_lt/T_tidal = {ts['T_lt'] / ts['T_tidal']:.3g}, S_c0/L_* = {ts['Sc0'] / ts['L_star']:.3g}, "
                f"gamma_dS L_* T_lt = {sy.gamma_dS * sy.L_star * ts['T_lt']:.2g}, t = {T / ts['T_lt']:.0f} T_lt, "
                f"steps {steps}, {wall:.1f} s")
        ck.true(f"{name}: three formulations completed  [{info}]", ok, kind="NUM ")
        d1 = compare_solutions(run["bh"], run["orbit"])
        d2 = compare_solutions(run["bh"], run["inertial"])
        dd = {k: max(d1[k], d2[k]) for k in d1}
        w, k = worst(dd, SLOW)
        ck.num(f"{name}: bh = orbit = inertial on slow observables M, S, X, <cos beta>, varphi "
               f"(worst: {k})", w, 0.0, atol=slow_tol)
        w, k = worst(dd, FAST)
        ck.num(f"{name}: ... and pointwise on cos beta, |S_c|, populations in both bases "
               f"(contain fast phases; worst: {k})", w, 0.0, atol=fast_tol)
        cons = {}
        for fr, r in run.items():
            for q, v in r.conservation.items():
                if v is not None:
                    cons[q] = max(cons.get(q, 0.0), v)
        w = max(cons.values())
        kq = max(cons, key=cons.get)
        ck.num(f"{name}: M+M_c, |J|, J vector, L_*, K conserved at every accepted step, all frames "
               f"(worst: {kq})", w, 0.0, atol=cons_tol)
        delta = float(np.abs(run["bh"].X[-1] - run["bh"].X[0]) / run["bh"].X[0])
        ck.true(f"{name}: non-trivial evolution (X changed by {delta * 100:.2g}%, cos beta by "
                f"{abs(run['bh'].cos_beta_mean[-1] - run['bh'].cos_beta[0]):.2g}, varphi by {abs(run['bh'].varphi[-1]):.3g} rad)",
                abs(run["bh"].varphi[-1]) > 1e-3, kind="NUM ")

    # --- geodetic precession is not a spectator: U2 (off) vs U3 (on)
    a = sols["U2 unlocked, S_c > L_*, no geodetic"][2]["inertial"]
    b = sols["U3 unlocked, S_c > L_*, geodetic"][2]["inertial"]
    ck.true(f"geodetic precession changes the solution (U3 vs U2: varphi differs by {abs(a.varphi[-1] - b.varphi[-1]):.3g} rad)",
            abs(a.varphi[-1] - b.varphi[-1]) > 1e-2, kind="NUM ")

    # --- orientation of the fixed axes and phase gauge are immaterial
    name = "U1 unlocked, S_c < L_*, geodetic"
    sy, c0, run, T = sols[name]
    rng = np.random.default_rng(77)
    tev = run["inertial"].t[1:]
    r2 = sy.integrate(c0, frame="inertial", t_eval=tev, rtol=rtol, rotation=random_rotation(rng))
    dd = compare_solutions(run["inertial"], r2)
    ck.num("inertial formulation: randomly rotated fixed axes give the same observables (U1; slow)", worst(dd, SLOW)[0], 0.0, atol=slow_tol)
    ck.num("inertial formulation: ... pointwise", worst(dd, FAST)[0], 0.0, atol=fast_tol)
    for frame in ("bh", "inertial"):
        r3 = sy.integrate(c0, frame=frame, t_eval=tev, rtol=rtol, phase_gauge="fixed")
        dd = compare_solutions(run[frame], r3)
        ck.num(f"phase_gauge='fixed' vs 'parallel' ({frame} frame, U1): same slow observables", worst(dd, SLOW)[0], 0.0, atol=slow_tol)

    # --- parity selection rule: all five states integrated, |100> and |200> stay exactly empty
    name = "L1 locked, weak backreaction, geodetic"
    sy, c0, run, T = sols[name]
    Tp = 0.02 * T
    tev = time_grid(Tp, 10, kind="lin")
    full = sy.integrate(c0, frame="bh", t_eval=tev, rtol=rtol, prune=False)
    pr = sy.integrate(c0, frame="bh", t_eval=tev, rtol=rtol, prune=True)
    ck.true("Sec. 5.1 parity selection rule: with all five n <= 2 states integrated (prune=False), "
            f"|100> and |200> remain exactly empty ({full.info['n_steps']} steps; pruned run {pr.info['n_steps']} steps)",
            np.all(full.c_bh[:, :2] == 0) and np.all(full.c_orb[:, :2] == 0) and full.info.get("pruned_states") is None, kind="NUM ")
    dd = compare_solutions(full, pr)
    ck.num("five-state run = pruned three-state run (slow observables)", worst(dd, SLOW)[0], 0.0, atol=slow_tol)
    # reverse direction: a cloud in |100>, |200> never populates the triplet, and decays at its own rate
    cs = np.zeros(5, dtype=complex)
    cs[0], cs[1] = math.sqrt(0.5), math.sqrt(0.5) * np.exp(0.3j)
    E, G = sy.frequencies(sy.alpha0, sy.atilde0, exact=True)
    Tb = (6.0 if HAVE_NUMBA else 0.5) / abs(E[0])
    rs = sy.integrate(cs, frame="inertial", t_eval=np.linspace(0, Tb, 201)[1:], rtol=rtol, prune=False)
    G100 = np.array([sy.frequencies(sy.mu * M_, a_, M_, exact=True)[1][0] for M_, a_ in zip(rs.M, rs.atilde)])
    hh = rs.t[1] - rs.t[0]
    simpson = hh / 3 * (G100[0] + G100[-1] + 4 * G100[1:-1:2].sum() + 2 * G100[2:-1:2].sum())
    decay = rs.pop_bh[-1, 0] / rs.pop_bh[0, 0]
    ck.true("... and conversely a cloud in |100>, |200> leaves the |21m> triplet exactly empty "
            f"(while |c_100|^2 decays by {(1 - decay) * 100:.0f}% and M grows by {(rs.M[-1] - 1) * 100:.1f}%; "
            f"{rs.info['n_steps']} steps resolving the Bohr frequency)", np.all(rs.c_bh[:, 2:] == 0) and decay < 1.0, kind="NUM ")
    ck.num("... each decoupled state decays at its own rate: ln |c_100|^2 = 2 int Gamma_100(alpha(t), atilde(t)) dt",
           math.log(decay), 2 * simpson, rtol=1e-7 if HAVE_NUMBA else 1e-5)

    # --- save / load
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "sol.npz")
        full.save(path)
        back = Solution.load(path)
        same = all(np.array_equal(getattr(back, k), getattr(full, k), equal_nan=True) for k in full.keys())
        ck.true("Solution.save / Solution.load round trip (all arrays and info)", same and back.info == full.info, kind="NUM ")

    # --- alternative integrators on the literal equations
    name = "L1 locked, weak backreaction, geodetic"
    sy, c0, run, T = sols[name]
    Ts = (60 if HAVE_NUMBA else 20) * sy.timescales()["T_lt"]
    tev = time_grid(Ts, 6, kind="lin")
    ref = sy.integrate(c0, frame="bh", t_eval=tev, rtol=1e-11)
    lit = sy.integrate(c0, frame="bh", t_eval=tev, rtol=1e-10, method="DOP853", kernel="numpy")
    dd = compare_solutions(ref, lit)
    ck.num(f"SciPy DOP853 on the literal numpy transcription of eqn:master-ca.. = built-in stepper "
           f"({lit.info['n_steps']} steps, {lit.info['wall_time']:.1f} s)", max(worst(dd, SLOW)[0], worst(dd, FAST)[0]), 0.0, atol=1e-7)
    for frame in ("orbit", "inertial"):
        lit = sy.integrate(c0, frame=frame, t_eval=tev[:2], rtol=1e-10, method="DOP853", kernel="numpy")
        dd = compare_solutions(ref, lit)
        ck.num(f"... same for the literal {frame} formulation", max(worst(dd, SLOW)[0], worst(dd, FAST)[0]), 0.0, atol=1e-7)
    ce = sy.locked_initial_state(mode="eigenstate")
    Tr = 2000 * sy.timescales()["T_lt"] * (1.0 if HAVE_NUMBA else 0.1)
    tev = time_grid(Tr, 8, kind="lin")
    ref = sy.integrate(ce, frame="bh", t_eval=tev, rtol=1e-11)
    rad = sy.integrate(ce, frame="bh", t_eval=tev, rtol=1e-9, method="Radau")
    dd = compare_solutions(ref, rad)
    ck.num(f"implicit Radau (SciPy) on a quasi-stationary locked state: slow observables "
           f"({rad.info['n_steps']} steps vs {ref.info['n_steps']} explicit)", worst(dd, SLOW)[0], 0.0, atol=1e-6)
    return ck, sols


def check_singularity(ck, spectrum, fast):
    """Orbit flip: the inertial run passes through sin(beta) -> 0 where the others must stop."""
    if not HAVE_NUMBA:
        print("[skip] orbit-flip run: needs ~1e6 steps, too slow for the SciPy fallback without numba")
        return
    sy = MasterSystem.from_ratios(0.2, 0.03, -0.7, 5.0, q=0.01, spectrum=spectrum, geodetic=False)
    ts = sy.timescales()
    c0 = sy.unlocked_initial_state()
    T = (25 if not fast else 25) * ts["T_abs"]
    tev = time_grid(T, 400, kind="both")
    rtol = 1e-10
    t0 = time.time()
    ine = sy.integrate(c0, frame="inertial", t_eval=tev, rtol=rtol, align_stop=1e-7)
    wall = time.time() - t0
    i_min = int(np.argmin(ine.cos_beta_min))
    reached_anti = ine.cos_beta_min.min()
    flipped = ine.cos_beta[-1] > 0.999
    ck.true(f"orbit flip (S_c0/L_* = {ts['Sc0'] / ts['L_star']:.2f} > 1, cos beta_0 = -0.7, unlocked): the inertial run "
            f"first approaches anti-alignment (min cos beta = {reached_anti:.6f} at t = {ine.t[i_min] / ts['T_abs']:.1f} T_abs), "
            f"then flips to cos beta = {ine.cos_beta[-1]:.6f}, X_f = {ine.X[-1]:.4g}  [{ine.info['message']}, "
            f"{ine.info['n_steps']} steps, {wall:.0f} s]", reached_anti < -0.99 and flipped, kind="NUM ")
    cons = max(v for v in ine.conservation.values() if v is not None)
    ck.num("orbit flip: conservation of M+M_c, J (vector), L_*, K through the passage", cons, 0.0, atol=1e-7)
    # the node-locked formulations stop at the coordinate singularity; before that they agree
    sin_stop = 3e-3
    stops = {}
    for frame in ("bh", "orbit"):
        r = sy.integrate(c0, frame=frame, t_eval=tev, rtol=rtol, sin_stop=sin_stop)
        stops[frame] = r
    r = stops["bh"]
    ck.true(f"bh/orbit formulations stop at sin(beta) < {sin_stop} (t = {r.t[-1] / ts['T_abs']:.2f}, "
            f"{stops['orbit'].t[-1] / ts['T_abs']:.2f} T_abs: '{r.info['message']}') while the inertial one continues "
            f"to t = {ine.t[-1] / ts['T_abs']:.1f} T_abs",
            r.info["status"] == _k.SINSTOP and stops["orbit"].info["status"] == _k.SINSTOP and ine.t[-1] > 1.5 * r.t[-1], kind="NUM ")
    n = min(len(r.t), len(stops["orbit"].t)) - 1
    for frame in ("bh", "orbit"):
        rr = stops[frame]
        d = {"X": np.max(np.abs(rr.X[:n] - ine.X[:n])) / ine.X[0], "S": np.max(np.abs(rr.S[:n] - ine.S[:n])),
             "cos_beta_mean": np.max(np.abs(rr.cos_beta_mean[:n] - ine.cos_beta_mean[:n])),
             "pop_orb": np.max(np.abs(rr.pop_orb[:n] - ine.pop_orb[:n]))}
        w, k = worst(d, list(d))
        ck.num(f"orbit flip: {frame} = inertial up to the stop on X, S, <cos beta>, orbit-basis populations (worst: {k})",
               w, 0.0, atol=1e-6)
    return ine


# ============================================================================
# G. convergence in rtol
# ============================================================================
def check_convergence(spectrum, sols, fast):
    ck = Checker("G. convergence in rtol (built-in DOP853; reference: rtol = 1e-13)")
    if not HAVE_NUMBA:
        print("[skip] convergence table: requires the compiled stepper (numba)")
        return ck.summary()
    cases = [("L1 locked, weak backreaction, geodetic", "bh"), ("U1 unlocked, S_c < L_*, geodetic", "orbit"),
             ("U3 unlocked, S_c > L_*, geodetic", "inertial")]
    rtols = [1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12]
    for name, frame in cases:
        sy, c0, run, T = sols[name]
        tev = time_grid(T, 30, kind="both")
        ref = sy.integrate(c0, frame=frame, t_eval=tev, rtol=1e-13)
        print(f"\n  {name}  [frame = {frame}, t = {T / sy.timescales()['T_lt']:.0f} T_lt]")
        print("    rtol     steps   rejected  wall[s]   err(X)/X0   err(atilde)  err(<cos b>)  err(varphi)  err(cos b)   "
              "cons(M+Mc)  cons(J)     cons(K)")
        rows = []
        for rt in rtols:
            t0 = time.time()
            s = sy.integrate(c0, frame=frame, t_eval=tev, rtol=rt)
            w = time.time() - t0
            e = {"X": np.max(np.abs(s.X - ref.X)) / ref.X[0], "atilde": np.max(np.abs(s.atilde - ref.atilde)),
                 "cbm": np.max(np.abs(s.cos_beta_mean - ref.cos_beta_mean)),
                 "phi": np.max(np.abs(s.varphi - ref.varphi) / (1 + np.abs(ref.varphi))),
                 "cb": np.max(np.abs(s.cos_beta - ref.cos_beta))}
            rows.append((rt, e, s))
            c = s.conservation
            print(f"    {rt:.0e}  {s.info['n_steps']:8d}  {s.info['n_rejected']:7d}  {w:7.2f}   {e['X']:.2e}    {e['atilde']:.2e}     "
                  f"{e['cbm']:.2e}      {e['phi']:.2e}     {e['cb']:.2e}     {c['M_tot']:.1e}     {c['J']:.1e}     {c['K']:.1e}")
        slow = lambda e: max(e["X"], e["atilde"], e["cbm"], e["phi"])
        e6, e8, e10, e12 = (slow(rows[i][1]) for i in (0, 2, 4, 6))
        floor = 3e-12            # round-off level of the comparison with the reference run
        f6, f8, f10, f12 = (max(e, floor) for e in (e6, e8, e10, e12))
        ck.true(f"{name} [{frame}]: slow-observable error decreases with rtol down to round-off "
                f"(1e-6: {e6:.1e}, 1e-8: {e8:.1e}, 1e-10: {e10:.1e}, 1e-12: {e12:.1e})",
                f12 <= f10 <= f8 <= f6 and e6 > 10 * e10 and e12 < 1e-9, kind="NUM ")
        ck.num(f"{name} [{frame}]: at rtol = 1e-10 slow observables are converged to", e10, 0.0, atol=1e-7)
    return ck.summary()


# ============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spectrum", choices=["detweiler", "leaver", "both"], default="detweiler")
    ap.add_argument("--fast", action="store_true", help="shorter integrated runs")
    args = ap.parse_args()
    t0 = time.time()
    print(f"numba kernels: {'yes' if HAVE_NUMBA else 'no (SciPy fallback; integrated runs are shortened)'}")
    spectra = []
    if args.spectrum in ("detweiler", "both"):
        spectra.append(Detweiler())
    if args.spectrum in ("leaver", "both"):
        from gravatom.leaver import LeaverTable
        spectra.append(LeaverTable.load())
    status = check_algebra()
    status |= check_stepper()
    for spec in spectra:
        print(f"\n##### spectrum: {spec.name} #####")
        status |= check_kernels(spec)
        status |= check_identities(spec)
        status |= check_initial(spec)
        ck, sols = check_runs(spec, args.fast)
        check_singularity(ck, spec, args.fast)
        status |= ck.summary()
        status |= check_convergence(spec, sols, args.fast)
    print(f"\nvalidate_master: {'ALL PASS' if status == 0 else 'FAILURES'}   (total {time.time() - t0:.0f} s)")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
