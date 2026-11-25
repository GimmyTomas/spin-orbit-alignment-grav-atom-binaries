#!/usr/bin/env python3
r"""Analytical reductions of Secs. 3-4 against direct integration of the master equations.

    python validation/validate_dynamics.py [--fast] [--spectrum leaver|detweiler]
                                           [--jobs N] [--only A,C,...] [--cache DIR]

The symbolic scripts verify the reduced equations of the paper against each
other; ``validate_master.py`` and ``validate_reduced.py`` validate the two
codes separately; the figure scripts reproduce the seven runs of Table 1.
This script closes the remaining gap: every statement that the paper derives
about the *dynamics* in the locked (Sec. 3) and unlocked (Sec. 4) regimes is
compared with what the master equations eqn:master-ca ... eqn:master-varphi
actually do, on runs that are not those of the paper.  Where the paper's
statement is a leading-order approximation, the *scaling* of the residual
with the small parameter is measured (two or more values of the parameter,
and the Richardson-extrapolated limit), not just its smallness.

Sections (``--only`` takes their letters)
-----------------------------------------
A  locked: quasi-steady populations, phases and torques (Secs. 3.1-3.2)
B  locked: threshold drift, its lag and its validity condition (Secs. 3.3, 3.6)
C  locked: the reduced flow and the conserved K; endpoints (Secs. 3.4-3.5)
D  locked: depletion, alignment and precession timescales (Secs. 3.4, 3.6)
E  locked: retrograde orbits with a < a_Omega (vanishing denominators)
F  unlocked: orbit-frame frequencies and widths by direct diagonalisation (Sec. 4.1)
G  unlocked: single orbit-aligned state and the single-state flow (Secs. 4.1-4.2); the sequence in
   T_tidal/T_lt uses the analytic spectrum and gamma_dS = 0 (so that it is the only small parameter); the Leaver
   spectrum and the geodetic term are then switched on separately
H  unlocked: alignment, depletion and precession timescales (Sec. 4.4)
I  unlocked: "no saturation" (around eqn:dotS-on-dotM=0)
J  Sec. 5.1: higher-n states and the parity selection rule
K  mutation tests (the checks above fail when the paper's formulae are altered)

Conventions.  ``eps = T_lt/T_tidal`` (locked) and ``r = T_tidal/T_lt``
(unlocked) are the expansion parameters; ``S_c = m_a M_c/mu`` is the paper's
cloud spin of Sec. 3; ``T_lt = 1/(E_a - E_b1)`` and ``T_tidal`` are evaluated
at the instantaneous state of the master run, ``T_abs = 1/|Gamma_b1|`` on the
threshold at the instantaneous ``alpha``.  Fast phases and instantaneous
populations are never compared between different runs: only slow observables,
cycle averages, rates and endpoints.

The independent integrations are distributed over ``--jobs`` processes (default
5).  Nothing is written to disk unless ``--cache DIR`` is given (development
aid: results of the integrations are then pickled there and reused).

Exit code 0 iff no check fails.  ``[NOTE]`` lines are quantified caveats on
statements of the paper that hold only at leading order or conditionally: the
behaviour that the master equations actually show is gated by the regular
checks next to them.  One statement holds only conditionally in a way worth
singling out (section I, Sec. 4.2: "the growth of an unlocked cloud must be
followed by a decay on the same timescale"): a retrograde cloud with
``S_c < L_* < S + S_c`` does grow and then decay, but a cloud that grows on a
prograde orbit aligns and saturates on the |211> threshold instead; both
behaviours are gated, against the single-state flow of Sec. 4.2 as well.

Cost with numba: about 7 CPU-minutes (2-3 minutes of wall time on 5 processes)
for the default run, 8 CPU-minutes with ``--spectrum detweiler``, 2-3 CPU-minutes
with ``--fast``.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import pickle
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "symbolic"))

import numpy as np
from scipy.optimize import brentq

from checklib.verify import Checker
from gravatom import algebra as al
from gravatom.master import HAVE_NUMBA, MasterSystem, time_grid
from gravatom.spectrum import Detweiler
from gravatom.locked import Locked, Xf_root
from gravatom.unlocked import Unlocked

SQ2 = math.sqrt(2.0)

# ============================================================================
# spectra
# ============================================================================
_SPECTRA = {}


def get_spectrum(name):
    """``"leaver"`` (tabulated continued-fraction spectrum) or ``"detweiler"`` (eqn:E_nlm, eqn:Gamma_nlm)."""
    if name not in _SPECTRA:
        if name == "leaver":
            from gravatom.leaver import LeaverTable
            _SPECTRA[name] = LeaverTable.load()
        elif name == "leaver32":
            from gravatom.leaver import LeaverTable
            _SPECTRA[name] = LeaverTable.load((2, 1), (3, 2))
        elif name == "detweiler":
            _SPECTRA[name] = Detweiler()
        else:
            raise ValueError(name)
    return _SPECTRA[name]


def kappa_exact(sp, n, l, m, alpha, h=2e-4):
    r"""Left-hand side of eqn:kappa, ``(1 - (mu/m) dS/dM|_{Gamma_a=0})^{-1}``, for any spectrum.

    With ``S = atilde_thr(alpha) M^2`` and ``alpha = mu M``:
    ``mu dS/dM = alpha (2 atilde_thr + alpha atilde_thr')``.
    """
    f = lambda a: sp.threshold(n, l, m, a)
    d = (f(alpha * (1 + h)) - f(alpha * (1 - h))) / (2 * h * alpha)
    return 1.0 / (1.0 - (alpha / m) * (2.0 * f(alpha) + alpha * d))


def kappa_printed(alpha, m=1):
    """eqn:kappa, right-hand side: ``(m^2 + 4 alpha^2)^2 / (m^2 (m^2 - 4 alpha^2))``."""
    return (m * m + 4 * alpha**2) ** 2 / (m * m * (m * m - 4 * alpha**2))


# ============================================================================
# the integrations (run in worker processes)
# ============================================================================
KEEP = ("t", "M", "S", "atilde", "alpha", "Mc", "X", "beta", "cos_beta", "varphi", "Omega_z", "beta_dot",
        "varphi_dot", "M_dot", "S_dot", "J", "K", "c_bh", "c_orb", "Sc", "Sc_orb", "Sc_norm", "tau", "tau_star",
        "cos_beta_min", "cos_beta_max", "cos_beta_mean")


def build_system(spec, sp):
    kw = dict(spectrum=sp, geodetic=spec.get("geodetic", True), basis=spec.get("basis", 2),
              dominant=tuple(spec.get("dominant", (2, 1, 1))))
    if spec.get("atilde0") is not None:
        kw["atilde0"] = spec["atilde0"]
    orb = spec["orbit"]
    if orb[0] == "ratios":          # ("ratios", T_lt/T_tidal, key, value) with key in B0 | Sc0_over_Lstar | q
        return MasterSystem.from_ratios(spec["alpha0"], spec["X0"], spec["cos_beta0"], orb[1], **{orb[2]: orb[3]}, **kw)
    if orb[0] == "direct":          # ("direct", q, a/M_0)
        return MasterSystem(spec["alpha0"], spec["X0"], orb[1], orb[2], cos_beta0=spec["cos_beta0"], **kw)
    raise ValueError(orb)


def initial_state(sy, spec):
    init = spec.get("init", "adiabatic")
    if init in ("adiabatic", "eigenstate", "bare"):
        return sy.locked_initial_state(mode=init)       # Sec. 5.1 (locked runs)
    if init == "pure":                                  # the bare |a>
        c = np.zeros(sy.N, dtype=complex)
        c[sy.ia] = 1.0
        return c
    if init == "unlocked":                              # Sec. 5.1 (unlocked runs): |n l m'_0>
        return sy.unlocked_initial_state(mprime=spec.get("mprime"))
    raise ValueError(init)


def time_unit(sy, sp, spec, ts):
    u = spec.get("t_unit", "T_abs")
    if u == "M":
        return 1.0
    if u in ("T_lt", "T_abs", "T_tidal"):
        return ts[u]
    n, l, _ = sy.dominant
    cb0 = math.cos(sy.beta0)
    if u in ("T_align_L", "T_depl_L"):
        lk = Locked(sy.alpha0, sy.X0, cb0, sy.q, sy.a_orb, n=n, l=l, spectrum=sp, geodetic=sy.geodetic)
        br = 1 if cb0 >= 0 else -1
        return abs(float(lk.T_align(branch=br) if u == "T_align_L" else lk.T_depl(branch=br)))
    if u == "T_align_U":
        un = Unlocked(sy.alpha0, sy.X0, cb0, sy.q, sy.a_orb, n=n, l=l, spectrum=sp, geodetic=sy.geodetic,
                      atilde0=sy.atilde0)
        return abs(float(un.T_align()))
    raise ValueError(u)


def spectrum_along(sy, sol, sp):
    """Frequencies of the dominant multiplet along the run (units 1/M_0) and threshold data."""
    n, l, ma = sy.dominant
    ms = list(range(l, -l - 1, -1))
    nt = len(sol.t)
    dE = np.zeros((nt, len(ms)))          # E_a - E_m at the actual (alpha, atilde)
    G = np.zeros((nt, len(ms)))           # Gamma_m at the actual (alpha, atilde)
    athr = np.zeros(nt)                   # threshold spin of |a> at the actual alpha
    dEt = np.zeros((nt, len(ms)))         # the same on the threshold
    Gt = np.zeros((nt, len(ms)))
    gthr = np.zeros(nt)                   # d Gamma_a / d atilde on the threshold
    kap = np.zeros(nt)                    # exact left-hand side of eqn:kappa
    h = 1e-5
    for i in range(nt):
        a_, s_, M = float(sol.alpha[i]), float(sol.atilde[i]), float(sol.M[i])
        try:
            th = float(sp.threshold(n, l, ma, a_))
        except Exception:
            th = np.nan
        athr[i] = th
        for j, m in enumerate(ms):
            dE[i, j] = float(sp.dE(n, l, ma, m, a_, s_)) / M
            G[i, j] = float(sp.Gamma(n, l, m, a_, s_)) / M
            if np.isfinite(th):
                dEt[i, j] = float(sp.dE(n, l, ma, m, a_, th)) / M
                Gt[i, j] = float(sp.Gamma(n, l, m, a_, th)) / M
        if np.isfinite(th):
            gthr[i] = (float(sp.Gamma(n, l, ma, a_, th + h)) - float(sp.Gamma(n, l, ma, a_, th - h))) / (2 * h) / M
            kap[i] = kappa_exact(sp, n, l, ma, a_)
    return {"ms": np.array(ms), "dE": dE, "G": G, "athr": athr, "dE_thr": dEt, "G_thr": Gt, "g_thr": gthr,
            "kappa": kap, "T_tidal": np.array([sy.T_tidal(float(M)) for M in sol.M])}


def run_job(spec):
    """Integrate one system; returns a picklable dictionary (called in worker processes)."""
    warnings.simplefilter("ignore")
    sp = get_spectrum(spec["spectrum"])
    sy = build_system(spec, sp)
    c0 = initial_state(sy, spec)
    ts = sy.timescales()
    unit = time_unit(sy, sp, spec, ts)
    g = spec["grid"]
    t_first = g.get("t_first")
    t_eval = time_grid(g["t_max"] * unit, g.get("n", 400), kind=g.get("kind", "lin"),
                       t_first=None if t_first is None else t_first * unit)
    kw = dict(frame=spec.get("frame", "bh"), rtol=spec.get("rtol", 1e-10), prune=spec.get("prune", True),
              max_wall=spec.get("max_wall", 900.0))
    if "X_floor" in spec:
        kw["X_floor"] = spec["X_floor"] * sy.X0
    if kw["frame"] == "inertial":
        kw["align_stop"] = spec.get("align_stop", 1e-6)
    else:
        kw["sin_stop"] = spec.get("sin_stop", 1e-6)
    if "method" in spec:
        kw["method"] = spec["method"]
    sol = sy.integrate(c0, t_eval=t_eval, **kw)
    data = {k: np.asarray(getattr(sol, k)) for k in KEEP}
    par = {"q": sy.q, "a_orb": sy.a_orb, "L_star": sy.L_star, "gamma_dS": sy.gamma_dS, "mu": sy.mu, "S0": sy.S0,
           "atilde0": sy.atilde0, "beta0": sy.beta0, "alpha0": sy.alpha0, "X0": sy.X0, "Mc0": sy.Mc0,
           "unit": unit, "states": [tuple(s) for s in sy.basis.states], "dominant": tuple(sy.dominant),
           "fallback": [tuple(s) for s in sy.spectrum_fallback_states]}
    return {"name": spec["name"], "spec": spec, "data": data, "info": sol.info, "ts": ts, "par": par,
            "extra": spectrum_along(sy, sol, sp)}


def _key(spec):
    return hashlib.sha1(pickle.dumps(sorted((k, repr(v)) for k, v in spec.items()))).hexdigest()[:20]


def run_jobs(specs, nproc, cache=None, verbose=True):
    """Run all integrations (longest first) on ``nproc`` processes; returns ``{name: Run}``."""
    out, todo = {}, []
    for s in specs:
        path = None if cache is None else os.path.join(cache, _key(s) + ".pkl")
        if path is not None and os.path.exists(path):
            with open(path, "rb") as f:
                out[s["name"]] = pickle.load(f)
        else:
            todo.append((s, path))
    todo.sort(key=lambda sp_: -sp_[0].get("cost", 1.0))
    t0 = time.time()
    if todo:
        if nproc > 1:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(max_workers=nproc) as ex:
                futs = {ex.submit(run_job, s): (s, path) for s, path in todo}
                for k, fut in enumerate(as_completed(futs)):
                    s, path = futs[fut]
                    res = fut.result()
                    out[s["name"]] = res
                    if path is not None:
                        with open(path, "wb") as f:
                            pickle.dump(res, f)
                    if verbose:
                        i = res["info"]
                        print(f"   [{k + 1:3d}/{len(todo)}] {s['name']:<28s} {i['n_steps']:>9d} steps {i['cpu_time']:6.1f} s  "
                              f"{i['message']}", flush=True)
        else:
            for k, (s, path) in enumerate(todo):
                res = run_job(s)
                out[s["name"]] = res
                if path is not None:
                    with open(path, "wb") as f:
                        pickle.dump(res, f)
                if verbose:
                    i = res["info"]
                    print(f"   [{k + 1:3d}/{len(todo)}] {s['name']:<28s} {i['n_steps']:>9d} steps {i['cpu_time']:6.1f} s  "
                          f"{i['message']}", flush=True)
    cpu = sum(r["info"]["cpu_time"] for r in out.values())
    if verbose:
        print(f"   {len(specs)} integrations ({len(specs) - len(todo)} from cache): {cpu:.0f} CPU-s of integration, "
              f"{time.time() - t0:.0f} s wall")
    return {k: Run(v) for k, v in out.items()}


# ============================================================================
# a master run, with the quantities of Sec. 3 evaluated on its instantaneous state
# ============================================================================
class Run:
    def __init__(self, res):
        self.name = res["name"]
        self.spec = res["spec"]
        self.info = res["info"]
        self.ts = res["ts"]
        self.par = res["par"]
        self.ex = res["extra"]
        for k, v in res["data"].items():
            setattr(self, k, v)
        p = self.par
        self.n, self.l, self.ma = p["dominant"]
        self.L, self.gdS, self.mu = p["L_star"], p["gamma_dS"], p["mu"]
        st = p["states"]
        self.ia = st.index((self.n, self.l, self.ma))
        self.ib1 = st.index((self.n, self.l, self.ma - 1))
        self.ib2 = st.index((self.n, self.l, self.ma - 2)) if self.ma - 2 >= -self.l else None
        self.C, self.C1, self.C2 = TIDAL[(self.n, self.l)]
        # instantaneous scales
        self.T_lt = 1.0 / self.ex["dE"][:, 1]                 # eqn:T_lt (definition) at the actual state
        self.T_tidal = self.ex["T_tidal"]                     # eqn:T_tidal
        self.eps = self.T_lt / self.T_tidal
        self.T_abs = 1.0 / np.abs(self.ex["G_thr"][:, 1])     # eqn:T_abs at the actual alpha
        self.Sc_vec = self.Sc                                 # eqn:cloud-observables on the BH-frame axes (x, y, z)
        self.Sc = self.ma * self.Mc / self.mu                 # S_c = m_a M_c/mu  (Sec. 3.1)
        self.sigma = self.Sc / self.S
        self.sb = np.sin(self.beta)
        self.cb = self.cos_beta

    # -- ratios of amplitudes --------------------------------------------
    @property
    def r1(self):
        return self.c_bh[:, self.ib1] / self.c_bh[:, self.ia]

    @property
    def r2(self):
        return self.c_bh[:, self.ib2] / self.c_bh[:, self.ia]

    def at(self, t):
        """Index of the stored sample closest to time ``t`` (units of M_0)."""
        return int(np.argmin(np.abs(self.t - t)))

    # -- formulae of Sec. 3, transcribed, on the instantaneous master state --
    def Omega_z_locked(self, cb=None):
        """eqn:Omega-z-locked: -sqrt(2/m_a) C_1/T_tidal (S_c/L_*) cos(beta) + gamma_dS (S + S_c)."""
        cb = self.cb if cb is None else cb
        return (-math.sqrt(2.0 / self.ma) * self.C1 / self.T_tidal * self.Sc / self.L * cb
                + self.gdS * (self.S + self.Sc))

    def pop_printed(self, Oz=None, hf=False):
        """eqn:locked-populations: (c_b1/c_a, c_b2/c_a).

        ``hf=True`` replaces ``1`` by ``(E_a - E_b2) T_lt/2`` in the second denominator (the
        actual, not m-linear, hyperfine splitting; identical for the analytic spectrum)."""
        OT = (self.Omega_z_locked() if Oz is None else Oz) * self.T_lt
        p1 = -self.eps * self.C1 * self.sb * self.cb / (1.0 + self.sigma - OT)
        one = self.ex["dE"][:, 2] * self.T_lt / 2.0 if hf else 1.0
        p2 = -self.eps / 2.0 * self.C2 * self.sb**2 / (one - OT)
        return p1, p2

    def tau_y_simple(self):
        """eqn:tau_y_simple."""
        OT = self.Omega_z_locked() * self.T_lt
        return (self.C1 * math.sqrt(2.0 / self.ma) * self.Sc / self.T_tidal * self.sb * self.cb
                / (1.0 + self.sigma - OT))

    def bracket(self, hf=False):
        """Square bracket of eqn:dotX-reduced and eqn:dotbeta-reduced (rates on the threshold)."""
        OT = self.Omega_z_locked() * self.T_lt
        Gb1, Gb2 = self.ex["G_thr"][:, 1], self.ex["G_thr"][:, 2]
        one = self.ex["dE"][:, 2] * self.T_lt / 2.0 if hf else 1.0
        return (self.C1**2 * Gb1 * self.sb**2 * self.cb**2 / (1.0 + self.sigma - OT) ** 2
                + self.C2**2 * Gb2 * self.sb**4 / (2.0 * (one - OT) ** 2))

    def dlnX_reduced(self, kappa="printed", hf=False):
        """eqn:dotX-reduced divided by X."""
        m = self.ma
        k = kappa_printed(self.alpha, m) if kappa == "printed" else self.ex["kappa"]
        return 2.0 * (1.0 + self.X) * k / m * self.eps**2 * self.bracket(hf)

    def betadot_reduced(self, hf=False):
        """eqn:dotbeta-reduced, second line."""
        geo = self.cb / self.sb / (1.0 + self.S / self.Sc) + self.Sc / (self.L * self.sb)
        return 2.0 / self.ma * self.eps**2 * geo * self.bracket(hf)

    def phidot_locked(self):
        """eqn:dotphi-locked, third line: J [gamma_dS - sqrt(2/m_a) C_1/T_tidal cos(beta)/((1+S/S_c) L_*)]."""
        return self.J * (self.gdS - math.sqrt(2.0 / self.ma) * self.C1 / self.T_tidal * self.cb
                         / ((1.0 + self.S / self.Sc) * self.L))

    def T_depl_locked(self, branch=+1, omega_z=True):
        """eqn:T_align, first: m_a/(2 C_1^2) (1 + S_c/S - Omega_z T_lt)^2 T_abs (T_tidal/T_lt)^2."""
        OT = self.Omega_z_locked(cb=float(branch)) * self.T_lt if omega_z else 0.0
        return self.ma / (2.0 * self.C1**2) * (1.0 + self.sigma - OT) ** 2 * self.T_abs / self.eps**2

    def T_align_locked(self, branch=+1, omega_z=True, B=True):
        """eqn:T_align, second: (1 + S/S_c)/(1 + B) T_depl (B -> -B near anti-alignment)."""
        Bp = (self.S + self.Sc) / self.L if B else 0.0
        return (1.0 + self.S / self.Sc) / (1.0 + branch * Bp) * self.T_depl_locked(branch, omega_z)

    def T_prec_locked(self):
        """T_prec = (1 + S/S_c)/(1 + B) T_tidal/(sqrt(2/m_a) C_1)  (below eqn:T-align-explicit)."""
        Bp = (self.S + self.Sc) / self.L
        return (1.0 + self.S / self.Sc) / (1.0 + Bp) * self.T_tidal / (math.sqrt(2.0 / self.ma) * self.C1)

    def Gamma_a_drift(self, measured=True):
        r"""Width of |a> required by threshold drift.

        Eliminating ``dot M`` between eqn:dotM-adiabatic and eqn:dotM-threshold (i.e. imposing
        ``dot S = (dS/dM)|_thr dot M`` on eqn:dotM-adiabatic, eqn:dotS-adiabatic):

            Gamma_a = (kappa/m_a) (Gamma_b1 |r_1|^2 + 2 Gamma_b2 |r_2|^2) - Gamma_b1 |r_1|^2 - Gamma_b2 |r_2|^2 ,

        with ``kappa`` the exact left-hand side of eqn:kappa and ``r_i = c_bi/c_a`` (measured in
        the run, or from eqn:locked-populations).  Not printed in the paper."""
        if measured:
            a1, a2 = np.abs(self.r1) ** 2, np.abs(self.r2) ** 2
        else:
            p1, p2 = self.pop_printed()
            a1, a2 = p1**2, p2**2
        Gb1, Gb2 = self.ex["G_thr"][:, 1], self.ex["G_thr"][:, 2]
        k = self.ex["kappa"]
        return k / self.ma * (Gb1 * a1 + 2.0 * Gb2 * a2) - Gb1 * a1 - Gb2 * a2


#: (C, C_1, C_2) of eqn:Vbar-L*, eqn:Vb1a-Vb2a from the first-principles tidal matrix (not from the paper's table)
TIDAL = {(2, 1): al.tidal_coefficients(2, 1), (3, 2): al.tidal_coefficients(3, 2)}


# ============================================================================
# small numerical helpers
# ============================================================================
def slope(x, y):
    """Least-squares exponent p of |y| ~ x^p."""
    x, y = np.asarray(x, float), np.abs(np.asarray(y, float))
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def richardson(y_eps, y_half):
    """Limit eps -> 0 of a quantity with an O(eps) error, from its values at eps and eps/2."""
    return 2.0 * y_half - y_eps


def fit_rate(t, y, i0, i1):
    """Slope of ``y`` against ``t`` on the samples ``i0:i1``."""
    return float(np.polyfit(t[i0:i1], y[i0:i1], 1)[0])


def interp_x(x, y, x0):
    """``y`` at the first crossing of ``x`` through ``x0`` (linear interpolation)."""
    s = np.sign(x - x0)
    k = np.nonzero(s[1:] * s[:-1] <= 0)[0]
    if k.size == 0:
        return np.nan
    k = k[0]
    w = (x0 - x[k]) / (x[k + 1] - x[k]) if x[k + 1] != x[k] else 0.0
    return y[k] + w * (y[k + 1] - y[k])


class Table:
    """Compact table of results printed at the end."""

    def __init__(self):
        self.rows = []

    def add(self, quantity, regime, measured, predicted, note=""):
        self.rows.append((quantity, regime, measured, predicted, note))

    def show(self):
        print("=" * 150)
        print(f"{'quantity':<52s} {'regime':<40s} {'measured':>12s} {'predicted':>12s} {'ratio':>8s}  note")
        print("-" * 150)
        for q, r, m, p, note in self.rows:
            ratio = "" if (p is None or p == 0 or not np.isfinite(p)) else f"{m / p:8.4f}"
            ps = "" if p is None else f"{p:12.5g}"
            print(f"{q:<52s} {r:<40s} {m:12.5g} {ps:>12s} {ratio:>8s}  {note}")
        print("=" * 150)


class LockedHF(Locked):
    """The reduced flow of Sec. 3.4 with the actual splitting ``E_a - E_b2`` in the |b_2> denominator:
    ``gravatom.locked.Locked(splitting="spectrum")``.

    eqn:locked-populations writes ``E_a - E_b2 = 2/T_lt`` (hyperfine splitting linear in m).  Here
    ``1 - Omega_z T_lt -> (E_a - E_b2) T_lt/2 - Omega_z T_lt``; nothing else changes.  For the
    analytic spectrum eqn:E_nlm the two coincide."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("splitting", "spectrum")
        super().__init__(*args, **kwargs)


def reduced_locked(run, sp, cls=Locked, **kw):
    """The reduced flow for the parameters of a master run, sampled at the same times."""
    p = run.par
    lk = cls(p["alpha0"], p["X0"], math.cos(p["beta0"]), p["q"], p["a_orb"], spectrum=sp,
             geodetic=run.spec.get("geodetic", True), **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        red = lk.integrate(t_eval=run.t, t_max=run.t[-1] * (1 + 1e-12), sin_stop=1e-9, X_stop=1e-13)
    return lk, red


# ============================================================================
# definition of the integrations
# ============================================================================
def a_Omega_exact(sp, alpha0, X0, q, n=2, l=1):
    r"""``a_Omega`` from its definition (Sec. 3.6): the first term of eqn:Omegaz-Tlt-expanded equals
    ``1 + S_c/S`` at ``cos(beta) = 1``, i.e. (e = 0, M = M_0 = 1, BH on the threshold)

        a_Omega^{7/2} = sqrt(2/m_a) C_1 T_lt (1+X) S_c sqrt(1+q) / (alpha^3 (1+X)^{3/2} (1 + S_c/S)) .
    """
    m = l
    _, C1, _ = TIDAL[(n, l)]
    at = sp.threshold(n, l, m, alpha0)
    T_lt = 1.0 / float(sp.dE(n, l, m, m - 1, alpha0, at))
    Sc, S = m * X0 / alpha0, at
    return (math.sqrt(2.0 / m) * C1 * T_lt * (1 + X0) * Sc * math.sqrt(1 + q)
            / (alpha0**3 * (1 + X0) ** 1.5 * (1 + Sc / S))) ** (2.0 / 7.0)


def orbit_at_fraction_of_a_Omega(sp, alpha0, X0, frac, eps, n=2, l=1):
    """``(q, a)`` with ``a = frac * a_Omega`` and ``T_lt,0/T_tidal,0 = eps`` (fixed point in q)."""
    at = sp.threshold(n, l, l, alpha0)
    T_lt = 1.0 / float(sp.dE(n, l, l, l - 1, alpha0, at))
    q = 0.0
    for _ in range(50):
        a = frac * a_Omega_exact(sp, alpha0, X0, q, n, l)
        q = eps * alpha0**3 * a**3 / (T_lt * (1 + X0))        # eqn:T_tidal solved for q
    return q, a


def mbar_threshold(sp, alpha, cosb, mprime, n=2, l=1):
    """Spin at which ``Gamma'_{n l m'} = 0`` (eqn:unlocked-widths): the "effective" threshold
    ``mbar Omega_+ = E`` of Sec. 4.2."""
    j = list(range(l, -l - 1, -1)).index(mprime)
    d2 = al.wigner_d_l(l, math.acos(cosb))[:, j] ** 2

    def f(at):
        return sum(d2[i] * float(sp.Gamma(n, l, m, alpha, at)) for i, m in enumerate(range(l, -l - 1, -1)))
    return brentq(f, 0.05, 0.995, xtol=1e-13)


CASES_FLOW = {"A": 0.8, "E": 0.5, "N": -0.9}          # alignment, exhaustion, anti-alignment (X0 = 0.09, B0 = 0.2)


def make_specs(args, sp):
    fast, spn = args.fast, args.spectrum
    specs = []

    def add(name, cost=1.0, **kw):
        d = dict(name=name, spectrum=spn, cost=cost)
        d.update(kw)
        specs.append(d)

    sec = set(args.only)
    # ---- A: quasi-steady populations (reservoir limit, no geodetic term) ----------------
    cfg = {}
    cfg["A_eps"] = [0.02, 0.01] if fast else [0.02, 0.01, 0.005]
    cfg["A_alpha"] = [0.1, 0.3]
    cfg["A_eps_alpha"] = [0.004, 0.002]
    if "A" in sec or "K" in sec:
        for e in cfg["A_eps"]:
            add(f"pop-{e}", alpha0=0.2, X0=0.08, cos_beta0=0.85, orbit=("ratios", e, "B0", 1e-4), geodetic=False,
                grid=dict(kind="lin", t_max=12, n=12), t_unit="T_abs")
        for a0 in cfg["A_alpha"]:
            for e in cfg["A_eps_alpha"]:
                add(f"popa-{a0}-{e}", alpha0=a0, X0=0.08, cos_beta0=0.85, orbit=("ratios", e, "B0", 1e-4),
                    geodetic=False, grid=dict(kind="lin", t_max=12, n=12), t_unit="T_abs")
    # ---- B: threshold drift from the start, for smaller and smaller clouds ---------------
    cfg["B_X0"] = [0.09, 0.01, 1e-3, 1e-4]
    if "B" in sec:
        for X0 in cfg["B_X0"]:
            add(f"drift-{X0}", alpha0=0.2, X0=X0, cos_beta0=0.5, orbit=("ratios", 0.02, "q", 0.2),
                grid=dict(kind="lin", t_max=6, n=120), t_unit="T_depl_L", X_floor=1e-12)
    # ---- C (and B): the reduced flow, three outcomes, sequence in eps -------------------
    cfg["C_eps"] = [0.04, 0.02] if fast else [0.04, 0.02, 0.01, 0.005]
    cfg["C_cases"] = ["A", "E"] if fast else ["A", "E", "N"]
    if sec & {"B", "C", "K"}:
        for case in cfg["C_cases"]:
            for e in cfg["C_eps"]:
                if case == "N" and e < 0.01:
                    continue
                add(f"flow-{case}-{e}", cost=(0.02 / e) ** 2 * (0.3 if case == "E" else 1.5) * (2.5 if spn != "leaver" else 1),
                    alpha0=0.2, X0=0.09, cos_beta0=CASES_FLOW[case], orbit=("ratios", e, "B0", 0.2),
                    grid=dict(kind="both", t_max=40, n=400, t_first=2e-4), t_unit="T_align_L", sin_stop=1e-4)
        add("flow-A-pure", alpha0=0.2, X0=0.09, cos_beta0=0.8, orbit=("ratios", 0.02, "B0", 0.2), init="pure",
            grid=dict(kind="both", t_max=40, n=200, t_first=2e-4), t_unit="T_align_L", sin_stop=1e-4)
    # ---- D: timescales near (anti-)alignment --------------------------------------------
    b0 = 0.05
    e2 = [0.02, 0.01] if fast else [0.01, 0.005]
    e4 = [0.008, 0.004] if fast else [0.004, 0.002]
    cfg["D"] = {"weak": (+1, 0.02, True, e2), "mid": (+1, 0.5, True, e2), "mid-nogeo": (+1, 0.5, False, e2),
                "anti": (-1, 0.4, True, e2), "strong": (+1, 10.0, True, e4)}
    cfg["D_sat"] = {"sat-q0.005": (0.2, 0.08, 0.005, 60.0), "sat-q0.0005": (0.2, 0.08, 0.0005, 60.0)}
    if not fast:
        cfg["D_sat"]["sat-out"] = (0.1, 0.06, 0.003, 500.0)
    if sec & {"D", "K"}:
        for tag, (br, B0, geo, el) in cfg["D"].items():
            for e in el:
                add(f"ts-{tag}-{e}", cost=(0.01 / e) ** 2, alpha0=0.2, X0=0.08, cos_beta0=br * math.cos(b0),
                    orbit=("ratios", e, "B0", B0), geodetic=geo, grid=dict(kind="lin", t_max=3, n=300),
                    t_unit="T_align_L", sin_stop=1e-9)
        for tag, (a0, X0, q, a) in cfg["D_sat"].items():
            add(f"ts-{tag}", cost=8.0 if a0 < 0.2 else 2.0, alpha0=a0, X0=X0, cos_beta0=math.cos(b0),
                orbit=("direct", q, a), grid=dict(kind="lin", t_max=4, n=300), t_unit="T_align_L", sin_stop=1e-9)
    # ---- E: retrograde system with a = 0.8 a_Omega ------------------------------------------
    cfg["E_eps"] = [0.02, 0.01, 0.005] if fast else [0.02, 0.01, 0.005, 0.0025]
    cfg["E_frac"] = 0.8
    if "E" in sec:
        for e in cfg["E_eps"]:
            q, a = orbit_at_fraction_of_a_Omega(sp, 0.2, 0.08, cfg["E_frac"], e)
            add(f"retro-{e}", alpha0=0.2, X0=0.08, cos_beta0=-0.8, orbit=("direct", q, a),
                grid=dict(kind="lin", t_max=30, n=3000), t_unit="T_abs", sin_stop=1e-6)
    # ---- G: unlocked single-state flow, sequence in r = T_tidal/T_lt -----------------------
    # The sequence uses the analytic spectrum (hyperfine splitting linear in m, as assumed in Sec. 4.1) and no
    # geodetic term, so that T_tidal/T_lt is the only small parameter; the Leaver spectrum and gamma_dS are then
    # switched on separately at the smallest ratios.
    cfg["G_r"] = [0.4, 0.2] if fast else [0.4, 0.2, 0.1, 0.05]
    #        name: (X0, cos beta0, key, value)
    cfg["G_cases"] = {"W": (0.08, 0.85, "q", 1.0),                 # weak backreaction, a > n^2 r_c
                      "S": (0.08, 0.7, "Sc0_over_Lstar", 3.0),     # strong backreaction
                      "E": (0.015, 0.5, "Sc0_over_Lstar", 0.4)}    # cloud exhaustion
    # short runs across the obliquity at which |n l m'> and |n l,-m'> are degenerate in the co-precessing frame
    cfg["G_cross"] = {0.08: [0.9, 0.75, 0.65, 0.6, 0.55, 0.45, 0.3, 0.15, 0.0], 0.03: [0.6, 0.45, 0.3, 0.2, 0.1, 0.0]}
    cfg["G_cross_r"] = 0.1
    cfg["G_variants"] = [("", "detweiler", False), ("g", "detweiler", True)] + ([("L", "leaver", False)] if spn == "leaver" else [])
    if sec & {"G", "K"}:
        for case, (X0, cb, key, val) in cfg["G_cases"].items():
            for var, spec_name, geo in cfg["G_variants"]:
                for r in (cfg["G_r"] if var == "" else cfg["G_r"][-2:]):
                    if var == "g" and case != "S":
                        continue
                    add(f"unl-{case}{var}-{r}", cost=(1.3 if spec_name == "detweiler" else 0.5) / r * (2 if geo else 1), alpha0=0.2, X0=X0,
                        cos_beta0=cb, orbit=("ratios", 1 / r, key, val), geodetic=geo, init="unlocked", frame="inertial",
                        t_unit="T_abs", grid=dict(kind="both", t_max=60, n=400, t_first=0.01))
                    specs[-1]["spectrum"] = spec_name
        for X0, cbs in cfg["G_cross"].items():
            for cb in cbs:
                add(f"cross-{X0}-{cb}", cost=0.05, alpha0=0.2, X0=X0, cos_beta0=cb, orbit=("ratios", 1 / cfg["G_cross_r"], "q", 1.0),
                    geodetic=False, init="unlocked", mprime=1, frame="inertial", t_unit="T_abs", grid=dict(kind="lin", t_max=0.1, n=200))
                specs[-1]["spectrum"] = "detweiler"
    # ---- H: unlocked timescales near (anti-)alignment ----------------------------------------
    cfg["H_r"] = [0.2, 0.1] if fast else [0.1, 0.05]
    #        tag: (sign, beta0 offset, key, value, t_max/T_align, fit window)
    cfg["H_cases"] = {"a": (+1, 0.1, "q", 1.0, 6.0, (0.1, 0.5)),                 # m' = +1, S_c << L_*
                      "b": (+1, 0.1, "Sc0_over_Lstar", 5.0, 3.0, (0.2, 0.9)),    # m' = +1, S_c >> L_*
                      "c": (-1, 0.1, "q", 1.0, 3.0, (0.2, 0.9)),                 # m' = -1, L_* > S + S_c
                      "d": (-1, 0.01, "Sc0_over_Lstar", 0.6, 2.5, (0.3, 0.8)),   # m' = -1, S_c < L_* < S + S_c
                      "e": (-1, 0.1, "Sc0_over_Lstar", 3.0, 2.0, (0.1, 0.6))}    # m' = -1, L_* < S_c
    if sec & {"H", "K"}:
        for tag, (sg, b, key, val, nT, win) in cfg["H_cases"].items():
            for r in cfg["H_r"]:
                add(f"ut-{tag}-{r}", cost=0.3 / r, alpha0=0.2, X0=0.05, cos_beta0=sg * math.cos(b),
                    orbit=("ratios", 1 / r, key, val), geodetic=False, init="unlocked", frame="inertial",
                    align_stop=1e-9, t_unit="T_align_U", grid=dict(kind="lin", t_max=nT, n=800))
        r = cfg["H_r"][-1]
        for tag in ("a", "b", "d", "e"):        # geodetic term switched on
            sg, b, key, val, nT, win = cfg["H_cases"][tag]
            add(f"ut-{tag}g-{r}", cost=0.6 / r, alpha0=0.2, X0=0.05, cos_beta0=sg * math.cos(b),
                orbit=("ratios", 1 / r, key, val), geodetic=True, init="unlocked", frame="inertial",
                align_stop=1e-9, t_unit="T_align_U", grid=dict(kind="lin", t_max=nT, n=800))
        # time-integrated depletion from the threshold to alignment (symbolic/check_unlocked_timescales.py)
        for r in cfg["H_r"]:
            add(f"ut-depl-{r}", cost=1.0 / r, alpha0=0.2, X0=0.05, cos_beta0=math.cos(0.1), orbit=("ratios", 1 / r, "q", 1.0),
                geodetic=False, init="unlocked", frame="inertial", align_stop=1e-12, t_unit="T_abs",
                grid=dict(kind="lin", t_max=40, n=1600))
        r = cfg["H_r"][-1]
        if not fast:    # the paper's unlocked exhaustion run (alpha_0 = 0.08, X_0 = 0.0018, the orbit shared by the unlocked
            #                 runs of Table 1, from its recipe with this spectrum), but started near beta = pi
            from gravatom.master import table_orbit
            cfg["H_paper_orbit"] = q_p, a_p = table_orbit("unlocked-exhaustion", sp)
            for geo in (False, True):
                add(f"ut-paper-{'g' if geo else 'n'}", cost=6.0, alpha0=0.08, X0=0.0018, cos_beta0=-math.cos(0.01),
                    orbit=("direct", q_p, a_p), geodetic=geo, init="unlocked", frame="inertial",
                    align_stop=1e-9, t_unit="T_align_U", grid=dict(kind="lin", t_max=2.5, n=800))
    # ---- I: growth from above the effective threshold ----------------------------------------
    cfg["I_r"] = 0.2
    cfg["I_dat"] = 0.1
    if "I" in sec:
        r, da = cfg["I_r"], cfg["I_dat"]
        thr = mbar_threshold(sp, 0.2, 0.95, +1)
        at0 = thr + da
        g0 = 2.0 * sum(al.wigner_d_l(1, math.acos(0.95))[i, 0] ** 2 * float(sp.Gamma(2, 1, m, 0.2, at0))
                       for i, m in enumerate((1, 0, -1)))                 # initial growth rate of X, eqn:dotX-unlocked
        cfg["I_g0"], cfg["I_thr"], cfg["I_at0"] = g0, thr, at0
        X0 = 1e-6        # retrograde, S_0/L_* = 5  (S_c < L_* < S + S_c)
        add("grow-retro", cost=4.0, alpha0=0.2, X0=X0, cos_beta0=-0.95, atilde0=at0,
            orbit=("ratios", 1 / r, "Sc0_over_Lstar", (X0 / 0.2) * 5.0 / at0), geodetic=False, init="unlocked",
            frame="inertial", t_unit="M", grid=dict(kind="lin", t_max=19.0 / g0, n=950), X_floor=1e-3)
        X0 = 1e-4        # prograde, q = 1  (S_c << L_*)
        add("grow-pro", cost=6.0, alpha0=0.2, X0=X0, cos_beta0=0.95, atilde0=at0, orbit=("ratios", 1 / r, "q", 1.0),
            geodetic=False, init="unlocked", frame="inertial", align_stop=1e-12, t_unit="M",
            grid=dict(kind="lin", t_max=30.0 / g0, n=600), X_floor=1e-3)
    # ---- J: higher-n states; parity ------------------------------------------------------------
    if "J" in sec:
        sp_ = sp
        syL = MasterSystem.from_ratios(0.2, 0.08, 0.85, 0.04, B0=0.04, spectrum=sp_)
        cfg["J_tL"] = 2500.0 if fast else 6000.0
        for nmax in (2, 3):
            add(f"n{nmax}-locked", cost=10.0 if nmax == 3 else 0.2, alpha0=0.2, X0=0.08, cos_beta0=0.85,
                orbit=("direct", syL.q, syL.a_orb), basis=nmax, t_unit="T_lt",
                grid=dict(kind="lin", t_max=cfg["J_tL"], n=100))
        # unlocked: analytic spectrum for all states (there is no Leaver table for |3 1 m>; mixing the two models would
        # shift the |311> threshold relative to the |211> one)
        spd = get_spectrum("detweiler")
        syU = MasterSystem.from_ratios(0.2, 0.08, 0.85, 1 / 0.2, q=1.0, spectrum=spd)
        cfg["J_tU"] = 6.0 if fast else 30.0
        for nmax in (2, 3):
            add(f"n{nmax}-unlocked", cost=10.0 if nmax == 3 else 1.0, alpha0=0.2, X0=0.08, cos_beta0=0.85,
                orbit=("direct", syU.q, syU.a_orb), basis=nmax, init="unlocked", frame="inertial", t_unit="T_abs",
                grid=dict(kind="lin", t_max=cfg["J_tU"], n=120))
            specs[-1]["spectrum"] = "detweiler"
        add("parity-locked", alpha0=0.2, X0=0.08, cos_beta0=0.85, orbit=("direct", syL.q, syL.a_orb), prune=False,
            t_unit="T_lt", grid=dict(kind="lin", t_max=500.0, n=20))
        add("parity-unlocked", alpha0=0.2, X0=0.08, cos_beta0=0.85, orbit=("direct", syU.q, syU.a_orb), prune=False,
            init="unlocked", frame="inertial", t_unit="T_lt", grid=dict(kind="lin", t_max=200.0, n=20))
    return specs, cfg


# ============================================================================
# A. locked regime: quasi-steady populations, phases, torques (Secs. 3.1-3.2)
# ============================================================================
def section_A(ck, R, sp, args, cfg, tab):
    print("\n--- A. locked: quasi-steady state of the adiabatically eliminated levels (reservoir limit, gamma_dS = 0) ---")
    eps = cfg["A_eps"]
    k = 10                                   # sample at t = 10 T_abs (transient of the Sec. 5.1 initial state gone)
    runs = [R[f"pop-{e}"] for e in eps]
    rho1, rho2, rho2hf, rty, corr, txy, txr, ph = [], [], [], [], [], [], [], []
    for r in runs:
        p1, p2 = r.pop_printed()
        _, p2hf = r.pop_printed(hf=True)
        rho1.append((r.r1[k] / p1[k]).real - 1.0)
        rho2.append((r.r2[k] / p2[k]).real - 1.0)
        rho2hf.append((r.r2[k] / p2hf[k]).real - 1.0)
        rty.append(r.tau[k, 1] / r.tau_y_simple()[k] - 1.0)
        s, cb, sb = r.sigma[k], r.cb[k], r.sb[k]
        # first O(eps) correction of c_b1 (triplet, fixed orbit; derived in symbolic/check_locked_elimination.py)
        corr.append(r.eps[k] * r.C * (4 * cb**2 + (3 * s - 1) * (1 + s) * sb**2) / (4 * (1 + s) ** 2))
        txy.append(r.tau[k, 0] / r.tau[k, 1])
        txr.append(r.tau[k, 0] / (-r.S[k] * r.betadot_reduced(hf=True)[k]))   # reservoir: dot beta = -tau_x/S
        OT = r.Omega_z[k] * r.T_lt[k]
        ph.append(np.angle(-r.r1[k]) / (r.ex["G_thr"][k, 1] * r.T_lt[k] * (1 + s) / (1 + s - OT)))
    rho1, rho2, rho2hf, rty, corr = map(np.array, (rho1, rho2, rho2hf, rty, corr))
    e_ = np.array([r.eps[k] for r in runs])
    q2 = (eps[-1] / 0.005) ** 2            # Richardson remainders are O(eps^2)
    for e, a, b, c in zip(eps, rho1, corr, rho2):
        print(f"   eps = {e:<6g}: c_b1/c_a: master/printed - 1 = {a:+.5f} (first correction {b:+.5f});  c_b2/c_a: {c:+.5f}")
    # eqn:locked-populations, b_1
    p = slope(e_, rho1)
    ck.true(f"eqn:locked-populations (c_b1): residual of the printed leading order scales as eps^{p:.2f} (O(T_lt/T_tidal) claimed)",
            0.85 < p < 1.15, kind="NUM ", note=f"master/printed - 1 = {rho1[-1]:+.4f} at eps = {eps[-1]}")
    lim = richardson(rho1[-2], rho1[-1])
    ck.num("eqn:locked-populations (c_b1): limit eps -> 0 of master/printed (Richardson from the two smallest eps)",
           1.0 + lim, 1.0, rtol=2.5e-3 * q2, note="neglected: O(eps^2), O((T_lt/T_abs)^2)")
    res = rho1 - corr
    p2_ = slope(e_, res)
    ck.true(f"c_b1: after the first O(eps) correction, eps C [4cos^2 b + (3s-1)(1+s) sin^2 b]/[4(1+s)^2] (s = S_c/S), "
            f"the residual scales as eps^{p2_:.2f}", abs(res[-1]) < 0.03 * abs(corr[-1]) and (len(eps) < 3 or 1.6 < p2_ < 2.4), kind="NUM ",
            note=f"residual {res[-1]:+.2e} = {abs(res[-1] / rho1[-1]) * 100:.1f}% of the correction at eps = {eps[-1]}")
    tab.add("c_b1/c_a: master/eqn:locked-populations - 1", f"locked, eps={eps[-1]}", rho1[-1], corr[-1], "predicted = O(eps) term")
    # b_2
    lim2 = richardson(rho2[-2], rho2[-1])
    nonlin = 2.0 / (runs[-1].ex["dE"][k, 2] * runs[-1].T_lt[k]) - 1.0        # 2/((E_a - E_b2) T_lt) - 1
    ck.num("eqn:locked-populations (c_b2): limit eps -> 0 of master/printed - 1 equals 2/((E_a-E_b2) T_lt) - 1 "
           "(hyperfine spacing not linear in m)", lim2, nonlin, rtol=0.0, atol=3e-3 * q2,
           note="zero for eqn:E_nlm; the Leaver energies give a finite offset")
    p = slope(e_, rho2hf)
    ck.true(f"eqn:locked-populations (c_b2) with the actual splitting E_a - E_b2: residual scales as eps^{p:.2f}",
            0.8 < p < 1.2, kind="NUM ", note=f"{rho2hf[-1]:+.4f} at eps = {eps[-1]}")
    if abs(nonlin) > 1e-3:
        ck.note("eqn:locked-populations (c_b2) with Leaver energies",
                f"E_a - E_b2 = 2/T_lt overestimates |c_b2| by {-nonlin * 100:.1f}% and Gamma_b2 |c_b2|^2 by "
                f"{((1 + nonlin) ** -2 - 1) * 100:.0f}% at alpha = 0.2, independently of eps (see section C)")
    tab.add("c_b2/c_a: master/printed - 1, eps -> 0", f"locked, {args.spectrum}", lim2, nonlin, "non-linear hyperfine spacing")
    # tau_y
    p = slope(e_, rty)
    lim = richardson(rty[-2], rty[-1])
    ck.true(f"eqn:tau_y_simple: residual scales as eps^{p:.2f}", 0.85 < p < 1.15, kind="NUM ",
            note=f"master/printed - 1 = {rty[-1]:+.4f} at eps = {eps[-1]}")
    ck.num("eqn:tau_y_simple: limit eps -> 0 of master/printed", 1.0 + lim, 1.0, rtol=2.5e-3 * q2)
    tab.add("tau_y: master/eqn:tau_y_simple", f"locked, eps={eps[-1]}", 1 + rty[-1], 1.0)
    # phase of c_a^* c_b1 and tau_x
    ck.num("phase of c_b1/c_a: arg = Gamma_b1 T_lt (1+S_c/S)/(1+S_c/S-Omega_z T_lt), i.e. 'c_a^* c_b1 real' up to O(T_lt/T_abs)",
           ph[-1], 1.0, rtol=6 * eps[-1] + 0.005, note=f"neglected O(eps); arg(-c_b1/c_a) = {np.angle(-runs[-1].r1[k]):+.3e}, T_lt/T_abs = "
           f"{runs[-1].T_lt[k] / runs[-1].T_abs[k]:.3e}")
    p = slope(e_, txy)
    ck.true(f"'tau_x = 0' (below eqn:locked-populations): tau_x/tau_y = {txy[-1]:+.2e} at eps = {eps[-1]}, scaling as eps^{p:.2f}",
            abs(txy[-1]) < 1e-3 and 0.85 < p < 1.15, kind="NUM ", note="tau_x is O(eps^2 S_c/T_abs): it is the alignment torque")
    lim = richardson(txr[-2], txr[-1])
    ck.num("tau_x of the master run = -S x eqn:dotbeta-reduced (fixed orbit: dot beta = -tau_x/S), limit eps -> 0", lim, 1.0,
           rtol=0.02 * q2 ** 0.5, note=f"ratio {txr[-1]:.4f} at eps = {eps[-1]}")
    tab.add("tau_x / (-S dotbeta_reduced)", f"locked, eps={eps[-1]}", txr[-1], 1.0, "second-order torque")
    # dependence on T_lt/T_abs: three values of alpha
    print("   dependence on T_lt/T_abs (alpha_0 = 0.1, 0.2, 0.3):")
    rows = []
    for a0 in cfg["A_alpha"]:
        e1, e2 = cfg["A_eps_alpha"]
        ra, rb = R[f"popa-{a0}-{e1}"], R[f"popa-{a0}-{e2}"]
        out = []
        for r in (ra, rb):
            p1, _ = r.pop_printed()
            s = r.sigma[k]
            OT = r.Omega_z[k] * r.T_lt[k]
            out.append(((np.abs(r.r1[k]) / np.abs(p1[k])) - 1.0, np.angle(-r.r1[k]),
                        r.ex["G_thr"][k, 1] * r.T_lt[k] * (1 + s) / (1 + s - OT), r.T_lt[k] / r.T_abs[k], s, OT))
        mod0 = richardson(out[0][0], out[1][0])
        x = out[1][3]
        pred_mod = -0.5 * (out[1][2]) ** 2
        rows.append((a0, x, out[1][1], out[1][2], mod0, pred_mod))
        print(f"   alpha_0 = {a0}: T_lt/T_abs = {x:.3e}; arg(-c_b1/c_a) = {out[1][1]:+.4e} (predicted {out[1][2]:+.4e}); "
              f"|c_b1/c_a|/printed - 1 at eps -> 0: {mod0:+.2e} (predicted -(arg)^2/2 = {pred_mod:+.2e})")
    for a0, x, phm, php, mod0, pm in rows:
        ck.num(f"phase of c_a^* c_b1 at alpha_0 = {a0} (T_lt/T_abs = {x:.2e}): O(T_lt/T_abs), as stated below eqn:tau_y_simple",
               phm, php, rtol=0.02)
    a0, x, phm, php, mod0, pm = max(rows, key=lambda t: t[1])
    if abs(pm) > 2e-4:
        ck.num(f"modulus of c_b1 at alpha_0 = {a0}: the correction at eps -> 0 is second order, -(Gamma_b1 T_lt)^2/2 = {pm:+.2e}",
               mod0, pm, rtol=0.3, atol=5e-5)
    else:
        ck.true(f"modulus of c_b1 at alpha_0 = {a0}: no first-order correction in T_lt/T_abs (limit eps -> 0: {mod0:+.1e})",
                abs(mod0) < 3e-4, kind="NUM ")
    tab.add("arg(c_a^* c_b1)", f"locked, alpha0={a0}", phm, php, "= Gamma_b1 T_lt (1+s)/(1+s-Omega_z T_lt)")


# ============================================================================
# B. locked regime: threshold drift (Secs. 3.3 and 3.6)
# ============================================================================
def section_B(ck, R, sp, args, cfg, tab):
    print("\n--- B. locked: threshold drift ---")
    eps = cfg["C_eps"]
    runs = [R[f"flow-E-{e}"] for e in eps]             # the run that ends with cloud exhaustion
    lagmax, track_mid, track_end, lag_end, lagq_end, ratio_lag_mid, Rend = [], [], [], [], [], [], []
    for e, r in zip(eps, runs):
        lag = r.ex["athr"] - r.atilde                          # distance below the threshold
        Ga = r.ex["G"][:, 0]
        Gq = r.Gamma_a_drift(measured=True)
        lag_q = -Gq / r.ex["g_thr"]                            # linearised: Gamma_a = g (atilde - atilde_thr)
        x = r.X / r.par["X0"]
        im = int(np.argmin(np.abs(x - 0.1)))
        ie = np.nonzero(x < 1e-3)[0]
        ie = ie[len(ie) // 2] if ie.size else len(x) - 1
        Rr = r.T_depl_locked() / (r.T_abs / r.sigma)           # T_depl / ((S/S_c) T_abs)
        lagmax.append(lag.max())
        track_mid.append(Ga[im] / Gq[im] - 1.0)
        track_end.append(Ga[ie] / Gq[ie] - 1.0)
        lag_end.append(lag[-1])
        lagq_end.append(lag_q[-1])
        ratio_lag_mid.append(lag[im] / lag_q[im])
        Rend.append((Rr[im], Rr[ie], x[ie]))
        print(f"   eps = {e:<6g}: max lag in atilde = {lag.max():.3e}; Gamma_a/Gamma_a(drift) - 1 = {track_mid[-1]:+.4f} at X/X0 = 0.1 "
              f"[T_depl/((S/S_c)T_abs) = {Rr[im]:.1f}], {track_end[-1]:+.4f} at X/X0 = {x[ie]:.1e} [{Rr[ie]:.1e}]; final lag {lag[-1]:.3e}")
    p = slope(eps[-3:], lagmax[-3:])
    ck.true(f"threshold lag: max(atilde_thr - atilde) scales as eps^{p:.2f} (eps <= {eps[-3:][0]})", 1.4 < p < 2.3, kind="NUM ",
            note=f"{lagmax[eps.index(0.02)]:.4f} at eps = 0.02 (Sec. 5.2: 'of order O(0.01)')")
    ck.num("lag in atilde = Gamma_a(drift)/(d Gamma_a/d atilde): Gamma_a fixed by dot S = (dS/dM)_thr dot M "
           "(eqn:dotM-adiabatic, eqn:dotS-adiabatic)", ratio_lag_mid[-1], 1.0, rtol=0.03 * (eps[-1] / 0.005) ** 2 + 0.01,
           note=f"eps = {eps[-1]}, X/X0 = 0.1; neglected: O(eps^2) tracking error, curvature of Gamma_a(atilde)")
    p = slope(eps, track_end)
    ck.true(f"tracking error Gamma_a/Gamma_a(drift) - 1 scales as eps^{p:.2f} (the drift is followed adiabatically)",
            1.6 < p < 2.4, kind="NUM ", note=f"{track_end[-1]:+.4f} at eps = {eps[-1]}")
    worst = max(abs(b) / max(abs(a), 1e-4) for a, b in zip(track_mid, track_end))
    ck.true("near exhaustion (X/X0 < 1e-3) the drift relation is as accurate as at X/X0 = 0.1: the required offset "
            "Gamma_a(drift) does not depend on the cloud mass", all(abs(b) < 1.3 * abs(a) + 2e-3 for a, b in zip(track_mid, track_end)),
            kind="NUM ", note=f"error ratio (X/X0 < 1e-3 over X/X0 = 0.1) <= {worst:.2f} although T_depl/((S/S_c)T_abs) drops from "
            f"{Rend[-1][0]:.0f} to {Rend[-1][1]:.0e}")
    ck.note("Sec. 3.6 'The approximation, however, fails near cloud exhaustion' (and Sec. 3.3)",
            f"not observed: for clouds that start with T_depl >> (S/S_c) T_abs the offset below the threshold stays within "
            f"{abs(track_end[eps.index(0.02)]) * 100:.0f}% (eps = 0.02) / {abs(track_end[-1]) * 100:.1f}% (eps = {eps[-1]}) of the value "
            f"required by the drift down to X/X_0 = {Rend[-1][2]:.0e}; the reduced depletion rate stays valid; the BH simply ends "
            f"{lag_end[eps.index(0.02)]:.4f} below the threshold (eps = 0.02), an O(eps^2) offset")
    p = slope(eps, lag_end)
    ck.true(f"frozen offset at exhaustion, atilde_thr - atilde_f, scales as eps^{p:.2f}", 1.6 < p < 2.5, kind="NUM ",
            note=f"{lag_end[-1]:.2e} at eps = {eps[-1]}; it equals the drift value to {abs(lag_end[-1] / lagq_end[-1] - 1) * 100:.1f}%")
    tab.add("max threshold lag (atilde)", "locked exhaustion, eps=0.02", lagmax[eps.index(0.02)], None, "scales as eps^2")
    tab.add("Gamma_a / Gamma_a(drift), X/X0<1e-3", f"locked exhaustion, eps={eps[-1]}", 1 + track_end[-1], 1.0)
    # --- the validity condition at the start: smaller and smaller clouds, BH initially on the threshold
    print("   start of the drift for smaller clouds (eps = 0.02, BH initially on the threshold):")
    rows = []
    for X0 in cfg["B_X0"]:
        r = R[f"drift-{X0}"]
        i = r.at(4.0 * r.par["unit"])
        dlnX = np.gradient(np.log(r.X), r.t)
        a1, a2 = np.abs(r.r1) ** 2, np.abs(r.r2) ** 2
        Gb1, Gb2 = r.ex["G_thr"][:, 1], r.ex["G_thr"][:, 2]
        # eqn:dotM-threshold (threshold drift) and eqn:dotM-adiabatic with Gamma_a = 0 (no drift), measured populations
        drift = 2.0 * (1.0 + r.X) * r.ex["kappa"] / r.ma * (Gb1 * a1 + 2.0 * Gb2 * a2)
        bare = 2.0 * (1.0 + r.X) * (Gb1 * a1 + Gb2 * a2)
        R0 = (r.T_depl_locked() / (r.T_abs / r.sigma))[0]
        frac = r.ex["G"][i, 0] / r.Gamma_a_drift()[i]
        rows.append((X0, R0, dlnX[i] / drift[i], dlnX[i] / bare[i], frac))
        print(f"   X_0 = {X0:<7g}: T_depl/((S/S_c)T_abs) = {R0:8.3f}; at t = 4 T_depl: Gamma_a/Gamma_a(drift) = {frac:.3f}, "
              f"(dX/dt)/(eqn:dotM-threshold) = {rows[-1][2]:.3f}, (dX/dt)/(no drift) = {rows[-1][3]:.3f}")
        tab.add("(dX/dt)/(drift rate, eqn:dotM-threshold)", f"locked, X0={X0}, T_depl/((S/Sc)Tabs)={R0:.2g}", dlnX[i], drift[i],
                "measured |c_b/c_a|^2")
    big, small = rows[0], rows[-1]
    ck.num(f"threshold drift established when T_depl >> (S/S_c) T_abs (ratio {big[1]:.0f}): depletion rate = eqn:dotM-threshold "
           "(kappa-enhanced, measured |c_b/c_a|^2)", big[2], 1.0, rtol=0.06,
           note=f"neglected: the O(eps^2) tracking error ({(big[4] - 1) * 100:.0f}% of Gamma_a at eps = 0.02)")
    ck.num(f"no threshold drift when T_depl << (S/S_c) T_abs (ratio {small[1]:.3f}): depletion rate = bare absorption of |b_1>, |b_2> "
           "(eqn:dotM-adiabatic with Gamma_a = 0)", small[3], 1.0, rtol=0.05,
           note=f"eqn:dotM-threshold (hence eqn:dotX-reduced) overestimates the rate by a factor {1 / small[2]:.2f} there")
    ck.true("the fraction of the drift offset that is established decreases monotonically with T_depl/((S/S_c) T_abs)",
            all(rows[i][4] > rows[i + 1][4] for i in range(len(rows) - 1)), kind="NUM ",
            note="; ".join(f"{r_[1]:.2g}: {r_[4]:.2f}" for r_ in rows))


# ============================================================================
# C. locked regime: the reduced flow, the invariant K, endpoints (Secs. 3.4-3.5)
# ============================================================================
def section_C(ck, R, sp, args, cfg, tab):
    print("\n--- C. locked: reduced flow of Sec. 3.4 against the master equations ---")
    eps_all = cfg["C_eps"]
    leaver = args.spectrum == "leaver"
    variants = [("printed", Locked, {}), ("actual E_b2", LockedHF, {}), ("actual E_b2 + S_c,x", LockedHF, dict(transverse_spin=True)),
                ("actual E_b2 + S_c,x + exact kappa", LockedHF, dict(transverse_spin=True, kappa="numeric"))]
    for case in cfg["C_cases"]:
        eps = [e for e in eps_all if f"flow-{case}-{e}" in R]
        dev = {v[0]: [] for v in variants}
        dmap = {"printed": [], "S_c,x": []}
        endp = {"printed": [], "S_c,x": [], "master": []}
        floor = []
        for e in eps:
            r = R[f"flow-{case}-{e}"]
            X0 = r.par["X0"]
            reds = {}
            for name, cls, kw in variants:
                lk, red = reduced_locked(r, sp, cls, **kw)
                n = len(red.t)
                dev[name].append((np.max(np.abs(r.X[:n] - red.X)) / X0, np.max(np.abs(r.cb[:n] - red.cosbeta))))
                reds[name] = (lk, red, n)
            n = min(reds["printed"][2], reds["actual E_b2"][2])
            floor.append(np.max(np.abs(reds["printed"][1].X[:n] - reds["actual E_b2"][1].X[:n])) / X0)
            # trajectory in the (X, cos beta) plane: eqn:cosbeta-reduced evaluated at the X of the master run
            sel = r.X > 0.3 * r.X[-1] + 1e-3 * X0 if case != "E" else r.X > 1e-2 * X0
            lk0, lk1 = reds["printed"][0], reds["actual E_b2 + S_c,x"][0]
            dmap["printed"].append(np.max(np.abs(lk0.cosbeta(r.X[sel]) - r.cb[sel])))
            dmap["S_c,x"].append(np.max(np.abs(lk1.cosbeta(r.X[sel]) - r.cb[sel])))
            f0, f1 = lk0.final_state(), lk1.final_state()
            key = "cosbeta_f" if case == "E" else "X_f"
            endp["printed"].append(getattr(f0, key))
            endp["S_c,x"].append(getattr(f1, key))
            endp["master"].append(r.cb[-1] if case == "E" else r.X[-1])
        print(f"   case {case} (cos beta_0 = {CASES_FLOW[case]}):")
        for i, e in enumerate(eps):
            print(f"     eps = {e:<6g}: max|X - X_red|/X_0 = " + ", ".join(f"{dev[v[0]][i][0]:.4f}" for v in variants)
                  + f"   [printed, actual E_b2, + S_c,x, + exact kappa];  endpoint: master {endp['master'][i]:.5f}, "
                  f"printed {endp['printed'][i]:.5f}, with S_c,x(0) {endp['S_c,x'][i]:.5f}")
        # the right-hand sides themselves, at mid-depletion
        rb, rx = [], []
        for e in eps:
            r = R[f"flow-{case}-{e}"]
            i = int(np.argmin(np.abs(r.X - 0.5 * (r.X[0] + r.X[-1]))))
            rb.append(r.beta_dot[i] / r.betadot_reduced(hf=True)[i])
            rx.append(np.gradient(np.log(r.X), r.t)[i] / r.dlnX_reduced(kappa="exact", hf=True)[i])
        print("     at mid-depletion: (d beta/dt)/(eqn:dotbeta-reduced) = " + ", ".join(f"{x:.4f}" for x in rb)
              + "; (dX/dt)/(eqn:dotX-reduced) = " + ", ".join(f"{x:.4f}" for x in rx))
        tol_rhs = 0.02 + 60.0 * eps[-1] ** 2
        ck.num(f"case {case}: eqn:dotbeta-reduced (second line, with orbital backreaction) against d beta/dt of the master run at "
               "mid-depletion, limit eps -> 0", richardson(rb[-2], rb[-1]), 1.0, rtol=tol_rhs, note=f"{rb[-1]:.4f} at eps = {eps[-1]}")
        ck.num(f"case {case}: eqn:dotX-reduced (exact kappa, actual E_a - E_b2) against dX/dt of the master run at mid-depletion, "
               "limit eps -> 0", richardson(rx[-2], rx[-1]), 1.0, rtol=0.02 + 400.0 * eps[-1] ** 2, note=f"{rx[-1]:.4f} at eps = {eps[-1]}")
        if case == "A":      # the tidal torque and the frame rotation behind the denominators of eqn:locked-populations
            rt, dO, dOp = [], [], []
            for e in eps:
                r = R[f"flow-{case}-{e}"]
                i = int(np.argmin(np.abs(r.X - 0.5 * (r.X[0] + r.X[-1]))))
                rt.append(r.tau_star[i, 1] / (math.sqrt(2.0 / r.ma) * r.C1 * r.Sc[i] / r.T_tidal[i] * r.sb[i] * r.cb[i]))
                dO.append((r.Omega_z[i] - r.Omega_z_locked()[i]) * r.T_lt[i])
                dOp.append(-r.cb[i] / r.sb[i] * r.tau_y_simple()[i] / r.S[i] * r.T_lt[i])     # the term of eqn:Omega-z dropped in Sec. 3.2
            ck.num("eqn:locked-tidal-torque: tau_*,y of the master run over the printed one, limit eps -> 0", richardson(rt[-2], rt[-1]), 1.0,
                   rtol=0.005 + 30.0 * eps[-1] ** 2, note=f"{rt[-1]:.4f} at eps = {eps[-1]}")
            pO = slope(eps, dO)
            ck.true(f"eqn:Omega-z-locked: (Omega_z - printed) T_lt = {dO[-1]:+.4f} at eps = {eps[-1]}, scaling as eps^{pO:.2f}: the "
                    "discarded -cot(beta) tau_y/S changes the denominators at relative O(T_lt/T_tidal), as stated below eqn:tau_y_simple",
                    0.8 < pO < 1.25 and abs(dO[-1] / dOp[-1] - 1) < 0.15 + 5 * eps[-1], kind="NUM ",
                    note=f"-cot(beta) tau_y T_lt/S = {dOp[-1]:+.4f}")
        dX_hf = [d[0] for d in dev["actual E_b2"]]
        dX_pr = [d[0] for d in dev["printed"]]
        p = slope(eps[-3:], dX_hf[-3:]) if len(eps) >= 3 else slope(eps, dX_hf)
        ck.true(f"case {case}: reduced flow (eqn:dotX-reduced, eqn:cosbeta-reduced; actual E_a - E_b2) -> master: "
                f"max_t |X - X_red|/X_0 scales as eps^{p:.2f}", 0.75 < p < 1.6, kind="NUM ",
                note=f"{dX_hf[-1]:.4f} at eps = {eps[-1]}, {dX_hf[eps.index(0.02)]:.4f} at eps = 0.02")
        tab.add("max_t |X - X_red|/X0 (actual E_b2)", f"locked case {case}, eps=0.02", dX_hf[eps.index(0.02)], None, "O(eps)")
        if leaver and case == "E" and len(eps) >= 3:
            ck.true(f"case {case}: with eqn:locked-populations as printed (E_a - E_b2 = 2/T_lt) and Leaver rates the deviation "
                    f"does not converge: {dX_pr[-2]:.4f} -> {dX_pr[-1]:.4f} for eps = {eps[-2]} -> {eps[-1]}",
                    dX_pr[-1] > 0.8 * dX_pr[-2] and dX_pr[-1] > 3 * dX_hf[-1], kind="NUM ",
                    note=f"floor = |X_red(printed) - X_red(actual E_b2)|/X_0 = {floor[-1]:.4f}")
        if leaver:
            ck.note(f"case {case}: Sec. 5.1 reduced flow with Leaver rates but m-linear hyperfine spacing",
                    f"eps-independent error max_t |Delta X|/X_0 = {floor[-1]:.4f} at alpha_0 = 0.2 (smaller than the O(eps) error "
                    f"{dX_hf[eps.index(0.02)]:.3f} at the paper's eps = 0.02)")
        # the (X, cos beta) trajectory and K
        p0 = slope(eps, dmap["printed"])
        p1 = slope(eps, dmap["S_c,x"])
        if case != "E":
            ck.true(f"case {case}: eqn:cosbeta-reduced along the master trajectory: max |Delta cos beta| scales as eps^{p0:.2f} as "
                    f"printed and as eps^{p1:.2f} with the equatorial cloud spin S_c,x = -T_lt tau_y in K",
                    0.75 < p0 < 1.3 and p1 > 1.5, kind="NUM ",
                    note=f"eps = 0.02: {dmap['printed'][eps.index(0.02)]:.4f} (printed), {dmap['S_c,x'][eps.index(0.02)]:.4f} (with S_c,x)")
        # endpoints
        m, pr, tr = (np.array(endp[k_]) for k_ in ("master", "printed", "S_c,x"))
        i2 = eps.index(0.02)
        if case != "E":
            p0, p1 = slope(eps, m - pr), slope(eps, m - tr)
            ck.true(f"case {case}: X_f(master) - X_f(eqn:Xf-locked with eqn:J-locked-initial) scales as eps^{p0:.2f}; with the "
                    f"S_c,x of the Sec. 5.1 initial state in J it scales as eps^{p1:.2f}", 0.85 < p0 < 1.15 and p1 > 1.6, kind="NUM ",
                    note=f"eps = 0.02: master {m[i2]:.5f}, printed {pr[i2]:.5f} ({(pr[i2] / m[i2] - 1) * 100:+.0f}%), with S_c,x {tr[i2]:.5f}")
            tab.add("X_f", f"locked case {case}, eps=0.02 (printed J)", m[i2], pr[i2], "O(eps): S_c,x(0) not in eqn:J-locked-initial")
            tab.add("X_f", f"locked case {case}, eps=0.02 (J with S_c,x)", m[i2], tr[i2], "O(eps^2)")
        else:
            p1 = slope(eps, m - tr)
            ck.true(f"case {case}: cos beta_f(master) - cos beta_f(eqn:betaf-locked, K with S_c,x) scales as eps^{p1:.2f} "
                    "(BH frozen below the threshold, section B)", p1 > 1.6, kind="NUM ",
                    note=f"eps = 0.02: master {m[i2]:.4f}, printed {pr[i2]:.4f}, with S_c,x {tr[i2]:.4f}")
            tab.add("cos beta_f", "locked case E, eps=0.02 (printed K)", m[i2], pr[i2])
            tab.add("cos beta_f", "locked case E, eps=0.02 (K with S_c,x)", m[i2], tr[i2], "O(eps^2): frozen lag")
        if case == "A":
            lkA, redA = reduced_locked(R[f"flow-A-{eps[-1]}"], sp, LockedHF)
            lkB, redB = reduced_locked(R[f"flow-A-{eps[-1]}"], sp, LockedHF, kappa="numeric")
            n = min(len(redA.t), len(redB.t))
            dk = np.max(np.abs(redA.X[:n] - redB.X[:n])) / lkA.X0
            ck.true("eqn:kappa (analytic) against the exact threshold slope in the reduced flow (choice of Sec. 5.1): "
                    f"max_t |Delta X|/X_0 = {dk:.1e}", dk < 3e-3, kind="NUM ",
                    note=f"kappa_exact/kappa_printed = {kappa_exact(sp, 2, 1, 1, 0.2) / kappa_printed(0.2):.4f} at alpha = 0.2")
    # --- K of eqn:Scons in its locked form, for the Sec. 5.1 initial state
    eps = [e for e in eps_all if f"flow-A-{e}" in R]
    dK, dKp = [], []
    for e in eps:
        r = R[f"flow-A-{e}"]
        Sig = r.S + r.Sc
        K_locked = Sig * r.cb + Sig**2 / (2 * r.L)                    # Sec. 3.4, above eqn:cosbeta-reduced
        dK.append((K_locked[0] - r.K[0]) / r.K[0])
        Scx = -r.T_lt[0] * r.tau_y_simple()[0]                        # S_c,x = -T_lt tau_y (below eqn:S+Sc-decreases)
        dKp.append(-(Scx * r.sb[0]) / r.K[0])
    p = slope(eps, dK)
    ck.true(f"eqn:Scons: the locked form K = (S+S_c) cos b + (S+S_c)^2/(2L_*) differs from the conserved K of the Sec. 5.1 "
            f"initial state by a relative amount scaling as eps^{p:.2f}", 0.85 < p < 1.15, kind="NUM ",
            note=f"{dK[eps.index(0.02)] * 100:+.2f}% at eps = 0.02")
    ck.num("that difference is -S_c,x sin(beta) with S_c,x = -T_lt tau_y (eqn:tau_y_simple), limit eps -> 0 of the ratio",
           richardson(dK[-2] / dKp[-2], dK[-1] / dKp[-1]), 1.0, rtol=0.02)
    tab.add("(K_locked - K)/K at t = 0", "locked case A, eps=0.02", dK[eps.index(0.02)], dKp[eps.index(0.02)], "equatorial cloud spin")
    # --- endpoints from the conservation laws with the true J; pure-state initial condition
    r = R["flow-A-0.02"]
    lk = Locked(0.2, 0.09, 0.8, r.par["q"], r.par["a_orb"], spectrum=sp)
    Xf_true = float(Xf_root(abs(r.J[0] - r.L), 0.2, 0.09, 1, lk.thr))
    ck.num("eqn:Xf-locked logic (S_f + S_c,f = |J - L_*| on the threshold) with the true J of the run: X_f", r.X[-1], Xf_true,
           rtol=2e-5, note="exact conservation statement; the run is stopped at sin(beta) = 1e-4")
    rp = R["flow-A-pure"]
    ck.num("pure |211> initial state (S_c,x(0) = 0): X_f of the master run = eqn:Xf-locked with eqn:J-locked-initial as printed",
           rp.X[-1], lk.final_state().X_f, rtol=2e-5,
           note=f"the same run started from eqn:adiabatic-elimination ends at {r.X[-1]:.5f}")
    tab.add("X_f, pure |211> initial state", "locked case A, eps=0.02", rp.X[-1], lk.final_state().X_f, "printed J exact")


# ============================================================================
# D. locked regime: depletion, alignment and precession timescales (Secs. 3.4, 3.6)
# ============================================================================
def near_alignment_rates(r, branch, win=(1.0 / 3.0, 1.0)):
    """Measured rates of a run that starts close to (anti-)alignment, and the paper's timescales at
    the state in the middle of the fit window."""
    n = len(r.t)
    i0, i1 = int(win[0] * n), int(win[1] * n)
    im = (i0 + i1) // 2
    out = {"im": im}
    out["rate_beta"] = fit_rate(r.t, np.log(r.sb), i0, i1)                       # d ln sin(beta)/dt
    dlnX = np.gradient(np.log(r.X), r.t)
    out["rate_X"] = float(np.mean((dlnX / r.sb**2)[i0:i1]))                      # (d ln X/dt)/sin^2(beta)
    out["phidot"] = fit_rate(r.t, r.varphi, i0, i1)                              # d varphi/dt
    out["T_align"] = r.T_align_locked(branch)[im]
    out["T_align_noOz"] = r.T_align_locked(branch, omega_z=False)[im]
    out["T_align_small"] = r.T_align_locked(branch, omega_z=False, B=False)[im]  # eqn:T_align-small
    out["T_depl"] = r.T_depl_locked(branch)[im]
    out["T_prec"] = r.T_prec_locked()[im]
    out["phidot_locked"] = r.phidot_locked()[im]
    out["kappa1X"] = r.ex["kappa"][im] * (1.0 + r.X[im])
    return out


def section_D(ck, R, sp, args, cfg, tab):
    print("\n--- D. locked: e-folding rates near (anti-)alignment against eqn:T_align; precession against eqn:dotphi-locked ---")
    tol = 0.015 if args.fast else 0.007
    M = {}
    label = {"weak": "B = 0.02, beta -> 0", "mid": "B = 0.5, beta -> 0", "mid-nogeo": "B = 0.5, beta -> 0, gamma_dS = 0",
             "anti": "B = 0.4, beta -> pi", "strong": "B = 10, a = 2.5 a_Omega, beta -> 0"}
    for tag, (br, B0, geo, el) in cfg["D"].items():
        m = [near_alignment_rates(R[f"ts-{tag}-{e}"], br) for e in el]
        M[tag] = m
        ya = [-x["rate_beta"] * x["T_align"] for x in m]
        yd = [-x["rate_X"] * x["T_depl"] / x["kappa1X"] for x in m]
        yp = [x["phidot"] / x["phidot_locked"] for x in m]
        r1 = R[f"ts-{tag}-{el[-1]}"]
        im = m[-1]["im"]
        print(f"   {label[tag]:<34s} (a = {r1.par['a_orb'] / r1.ts['r_c0']:.1f} r_c, q = {r1.par['q']:.3g}): "
              f"T_align(measured)/T_align = " + ", ".join(f"{1 / y:.4f}" for y in ya) + f" at eps = {el}; "
              f"Omega_z T_lt = {r1.Omega_z_locked(float(br))[im] * r1.T_lt[im]:+.3f}")
        ck.num(f"eqn:T_align, T_align [{label[tag]}]: limit eps -> 0 of the measured e-folding rate of sin(beta) times T_align",
               richardson(*ya), 1.0, rtol=tol, note=f"{ya[-1]:.4f} at eps = {el[-1]}; neglected O(eps), O(beta^2)")
        ck.num(f"eqn:T_align, T_depl [{label[tag]}]: limit eps -> 0 of -(dX/dt)/(X sin^2 b) T_depl/(kappa (1+X))",
               richardson(*yd), 1.0, rtol=1.5 * tol, note=f"{yd[-1]:.4f} at eps = {el[-1]}")
        ck.num(f"eqn:dotphi-locked [{label[tag]}]: limit eps -> 0 of the measured azimuth rate over the printed one",
               richardson(*yp), 1.0, rtol=tol, note=f"{yp[-1]:.4f} at eps = {el[-1]}")
        tab.add("T_align (e-folding of sin beta)", f"locked, {label[tag]}, eps={el[-1]}", -1 / m[-1]["rate_beta"], m[-1]["T_align"])
        tab.add("d varphi/dt", f"locked, {label[tag]}, eps={el[-1]}", m[-1]["phidot"], m[-1]["phidot_locked"])
    # individual ingredients
    w, s_, mid, anti, nog = (M[k][-1] for k in ("weak", "strong", "mid", "anti", "mid-nogeo"))
    ck.num("eqn:T_align-small (B << 1: no Omega_z T_lt, no 1/(1+B)) at B = 0.02", -1 / w["rate_beta"], w["T_align_small"],
           rtol=0.02 + 4 * cfg["D"]["weak"][3][-1],
           note="first neglected: B = 0.02 and O(eps)")
    ck.true("the Omega_z T_lt term of eqn:T_align is needed at strong backreaction: without it the alignment rate is off by "
            f"{(s_['T_align_noOz'] / s_['T_align'] - 1) * 100:+.1f}%, with it by {(-s_['rate_beta'] * s_['T_align'] - 1) * 100:+.1f}%",
            abs(-s_["rate_beta"] * s_["T_align"] - 1) < 0.25 * abs(s_["T_align_noOz"] / s_["T_align"] - 1), kind="NUM ")
    kap = w["kappa1X"]
    ck.note("Sec. 3.6 '(at small alpha) dot X = -X sin^2(beta)/T_depl'",
            f"the measured depletion rate is kappa (1+X)/T_depl with kappa of eqn:kappa: a factor {kap:.2f} at alpha = 0.2 "
            f"(1.13 at alpha = 0.1); T_align is not affected")
    tab.add("-(dX/dt)/(X sin^2 b) x T_depl", "locked, B = 0.02, beta -> 0", -w["rate_X"] * w["T_depl"], kap, "= kappa(1+X)")
    # eqn:T_align-strong as printed
    rs = R[f"ts-strong-{cfg['D']['strong'][3][-1]}"]
    im = s_["im"]
    C3 = (math.sqrt(2 * rs.ma) * rs.C1 * rs.alpha[im] ** 7 * rs.T_lt[im] / rs.M[im]) ** (2.0 / 7.0)     # below eqn:T_align-small
    aO = rs.M[im] * C3 * (rs.X[im] / (1 + rs.sigma[im])) ** (2.0 / 7.0) * rs.alpha[im] ** (-22.0 / 7.0)
    ScL = rs.Sc[im] / rs.L
    Td_strong = ScL**2 * (1 + (rs.par["a_orb"] / aO) ** 3.5) ** 2 * rs.T_abs[im]                         # eqn:T_align-strong
    ck.num("eqn:T_align-strong (B >> 1, a > a_Omega): T_align = (L_*/S_c) T_depl, T_depl = (S_c/L_*)^2 [1+(a/a_Omega)^{7/2}]^2 T_abs",
           -1 / s_["rate_beta"], Td_strong / ScL, rtol=0.2,
           note=f"B = {(rs.S[im] + rs.Sc[im]) / rs.L:.1f}: neglected 1/B, gamma_dS and the factor [(1+q)/(1+X)]^(1/7) of a_Omega")
    tab.add("T_align", "locked, B = 10 (eqn:T_align-strong)", -1 / s_["rate_beta"], Td_strong / ScL)
    # geodetic term of eqn:dotphi-locked, and T_prec
    rm = R[f"ts-mid-{cfg['D']['mid'][3][-1]}"]
    geo = rm.gdS * rm.J[mid["im"]]
    ck.num("eqn:dotphi-locked, geodetic term: (d varphi/dt with gamma_dS) - (without) = gamma_dS J", mid["phidot"] - nog["phidot"],
           geo, rtol=0.02, note=f"gamma_dS J T_prec = {geo * mid['T_prec']:.3f}")
    yp = [abs(x["phidot"]) * x["T_prec"] for x in M["mid-nogeo"]]
    ck.num("T_prec (below eqn:T-align-explicit): |d varphi/dt| T_prec for gamma_dS = 0, limit eps -> 0 and beta -> 0",
           richardson(*yp), 1.0, rtol=tol, note=f"{yp[-1]:.4f} at eps = {cfg['D']['mid-nogeo'][3][-1]}; d varphi/dt < 0")
    tab.add("|d varphi/dt| T_prec", "locked, B = 0.5, gamma_dS = 0", yp[-1], 1.0)
    rw = R[f"ts-weak-{cfg['D']['weak'][3][-1]}"]
    ck.note("T_prec 'ignoring the inevitable geodetic precession'",
            f"gamma_dS J T_prec = {rw.gdS * rw.J[w['im']] * w['T_prec']:.2f} for B = 0.02 (q = {rw.par['q']:.2f}, a = "
            f"{rw.par['a_orb'] / rw.ts['r_c0']:.0f} r_c) and {geo * mid['T_prec']:.2f} for B = 0.5: the geodetic term is a "
            "sizeable part of d varphi/dt at weak backreaction")
    # --- a << a_Omega: saturation, and the footnote of Sec. 3.6
    print("   strong backreaction with a < a_Omega:")
    sat = {}
    for tag, (a0, X0, q, a) in cfg["D_sat"].items():
        r = R[f"ts-{tag}"]
        m = near_alignment_rates(r, +1)
        im = m["im"]
        p1, _ = r.pop_printed()
        ScL = r.Sc[im] / r.L
        aO = a_Omega_exact(sp, r.alpha[im], r.X[im], q) * r.M[im]
        sat[tag] = dict(m=m, ScL=ScL, eps=r.eps[im], pop=abs(r.r1[im]) / abs(p1[im]), small=abs(r.r1[im]) / r.sb[im],
                        ya=-m["rate_beta"] * m["T_align"], ysat=(-1 / m["rate_beta"]) / (ScL * r.T_abs[im]), a_aO=a / aO,
                        arc=a / r.ts["r_c0"], OT=r.Omega_z_locked(1.0)[im] * r.T_lt[im])
        s = sat[tag]
        print(f"   alpha_0 = {a0}, a = {s['arc']:.1f} r_c = {s['a_aO']:.2f} a_Omega, q = {q}: T_lt/T_tidal = {s['eps']:.3f}, S_c/L_* = {ScL:.1f}, "
              f"Omega_z T_lt = {s['OT']:.1f}; |c_b1/c_a|/sin(beta) = {s['small']:.4f} (master/printed {s['pop']:.4f}); "
              f"T_align/eqn:T_align = {1 / s['ya']:.3f}; T_align/((S_c/L_*) T_abs) = {s['ysat']:.3f}")
        tab.add("T_align / ((S_c/L_*) T_abs)", f"locked, a={s['a_aO']:.2f} a_Omega, S_c/L_*={ScL:.0f}, eps={s['eps']:.2g}", s["ysat"], 1.0,
                "saturation of eqn:T_align-strong")
    A, B_ = sat["sat-q0.005"], sat["sat-q0.0005"]
    ck.num(f"footnote of Sec. 3.6: with T_lt/T_tidal = {A['eps']:.2f} but S_c/L_* = {A['ScL']:.1f} (a = {A['a_aO']:.2f} a_Omega) "
           "eqn:locked-populations still holds: |c_b1/c_a| master/printed", A["pop"], 1.0, rtol=0.03,
           note=f"|c_b1/c_a| = {A['small']:.3f} sin(beta) = (L_*/S_c)/sqrt(2) sin(beta)")
    ck.true(f"in that regime the error of eqn:T_align is controlled by L_*/S_c, not by T_lt/T_tidal: "
            f"{abs(A['ya'] - 1) * 100:.1f}% at S_c/L_* = {A['ScL']:.0f}, {abs(B_['ya'] - 1) * 100:.1f}% at {B_['ScL']:.0f}",
            abs(B_["ya"] - 1) < 0.03 and 4 < abs(A["ya"] - 1) / abs(B_["ya"] - 1) < 25, kind="NUM ")
    ck.true("eqn:T_align-strong, a << a_Omega: T_align saturates to (S_c/L_*) T_abs 'independent of the strength of the tide': "
            f"T_align/((S_c/L_*)T_abs) = {A['ysat']:.3f}, {B_['ysat']:.3f} for T_tidal differing by a factor 10",
            abs(A["ysat"] - 1) < 0.2 and abs(B_["ysat"] - 1) < 0.1, kind="NUM ",
            note=f"expected [1+(a/a_Omega)^3.5]^2 = {(1 + A['a_aO'] ** 3.5) ** 2:.3f} at gamma_dS = 0; a = {A['arc']:.1f} r_c lies inside the cloud")
    if "sat-out" in sat:
        O = sat["sat-out"]
        ck.true(f"the same with the companion outside the cloud (alpha_0 = 0.1, a = {O['arc']:.0f} r_c > n^2 r_c, S_c/L_* = {O['ScL']:.1f}, "
                f"T_lt/T_tidal = {O['eps']:.2f}): |c_b1/c_a| master/printed = {O['pop']:.3f}, T_align/((S_c/L_*)T_abs) = {O['ysat']:.3f}",
                abs(O["pop"] - 1) < 0.04 and abs(O["ysat"] - 1) < 0.3, kind="NUM ")
    return M


# ============================================================================
# E. locked regime, retrograde orbit with a < a_Omega: the denominators of eqn:locked-populations vanish
# ============================================================================
def reduced_flow_in_beta(lk, beta0, beta1, n=4001):
    r"""The reduced flow of Sec. 3.4 with the obliquity as independent variable.

    eqn:dotX-reduced and eqn:dotbeta-reduced (first line) give the regular equation

        dX/dbeta = kappa X (1+X) / [cot(beta)/(1+S/S_c) + S_c/(L_* sin(beta))] ,

    and ``t(beta) = int dbeta / (dbeta/dt)`` with eqn:dotbeta-reduced (second line), whose
    integrand vanishes where the denominators of eqn:locked-populations do.  The poles of the
    flow in time are integrable, ``t - t_* ~ (beta - beta_*)^3``."""
    from scipy.integrate import solve_ivp

    def dX(b, y):
        X = y[0]
        S, Sc = float(lk.S(X)), float(lk.S_c(X))
        G = math.cos(b) / math.sin(b) / (1 + S / Sc) + Sc * lk.invL / math.sin(b)
        return [float(lk.kappa(X)) * X * (1 + X) / G]
    bg = np.linspace(beta0, beta1, n)
    s = solve_ivp(dX, (beta0, beta1), [lk.X0], t_eval=bg, rtol=1e-10, atol=1e-14, method="DOP853")
    X = s.y[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / np.array([float(lk.betadot(x, "printed", math.cos(b))) for x, b in zip(X, bg)])
    inv[~np.isfinite(inv)] = 0.0
    t = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(bg))])
    return bg, X, t


def section_E(ck, R, sp, args, cfg, tab):
    print("\n--- E. locked, retrograde orbit with a = 0.8 a_Omega: crossing the zeros of the denominators ---")
    eps = cfg["E_eps"]
    rows = []
    for e in eps:
        r = R[f"retro-{e}"]
        Tabs = r.ts["T_abs"]
        OT = r.Omega_z_locked() * r.T_lt
        D1, D2 = 1 + r.sigma - OT, r.ex["dE"][:, 2] * r.T_lt / 2 - OT
        a1 = np.abs(r.r1)
        k1 = int(np.argmax(D1 > 0))                         # first sample after the zero of 1 + S_c/S - Omega_z T_lt
        k2 = int(np.argmax(D2 > 0))
        ta, tb = interp_x(r.cb, r.t, -0.6), interp_x(r.cb, r.t, 0.0)
        Xa, Xb = interp_x(r.cb, r.X, -0.6), interp_x(r.cb, r.X, 0.2)
        # predicted zeros for the initial state (with and without the geodetic term)
        A_ = math.sqrt(2.0 / r.ma) * r.C1 * r.eps[0] * r.Sc[0] / r.L
        geo = r.gdS * (r.S[0] + r.Sc[0]) * r.T_lt[0]
        c1, c2 = -(1 + r.sigma[0] - geo) / A_, -(1 - geo) / A_
        # the reduced flow
        lk = LockedHF(0.2, 0.08, -0.8, r.par["q"], r.par["a_orb"], spectrum=sp)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            red = lk.integrate(t_eval=r.t, t_max=r.t[-1])
        bg, Xb_, tb_ = reduced_flow_in_beta(lk, r.par["beta0"], 0.02)
        i_end = len(r.t) - 1
        beta_red = np.interp(r.t[i_end], tb_, bg)
        X_red = np.interp(r.t[i_end], tb_, Xb_)
        t_cross_red = np.interp(math.acos(0.0), bg[::-1], tb_[::-1])           # time at which the reduced flow reaches beta = pi/2
        rows.append(dict(eps=e, r=r, max1=a1.max(), cb_max=r.cb[int(np.argmax(a1))], t1=r.t[k1] / Tabs, cb1=r.cb[k1], t2=r.t[k2] / Tabs,
                         crossed=bool(D1[0] < 0 and D2[0] < 0 and D1[-1] > 0 and D2[-1] > 0),
                         dur=(tb - ta) / Tabs, dX=(Xa - Xb) / Xa, c1=c1, c2=c2, red_end=red.t_end / r.t[-1], red_cb=red.cosbeta[-1],
                         red_status=red.status,
                         cb_end=r.cb[-1], cb_red=math.cos(beta_red), X_end=r.X[-1], X_red=X_red, t_half=tb / Tabs,
                         t_half_red=t_cross_red / Tabs, Ta=abs(float(lk.T_align())) / Tabs, ScL=r.Sc[0] / r.L,
                         nogeo=-(r.par["a_orb"] / a_Omega_exact(sp, 0.2, 0.08, r.par["q"])) ** 3.5))
        w = rows[-1]
        print(f"   eps = {e:<7g} (S_c/L_* = {w['ScL']:.0f}, a = {r.par['a_orb'] / r.ts['r_c0']:.1f} r_c): zeros predicted at cos(beta) = {c1:.3f}, {c2:.3f} "
              f"[-(a/a_Omega)^3.5 = {w['nogeo']:.3f} without gamma_dS]; master crosses them at t = {w['t1']:.2f}, {w['t2']:.2f} T_abs; "
              f"max|c_b1/c_a| = {w['max1']:.3f}; cos(beta): -0.6 -> 0 in {w['dur']:.3f} T_abs (T_align = {w['Ta']:.0f} T_abs); "
              f"Delta X/X = {w['dX']:.4f}; end: cos(beta) = {w['cb_end']:.4f} (reduced, through the poles: {w['cb_red']:.4f}); "
              f"Locked.integrate stops at {w['red_end'] * 100:.0f}% of the run")
    w0 = rows[0]
    ck.num("zero of 1 + S_c/S - Omega_z T_lt for gamma_dS = 0 is at cos(beta) = -(a/a_Omega)^{7/2} (a_Omega from its definition)",
           w0["nogeo"], -cfg["E_frac"] ** 3.5, rtol=1e-9, note="identity; with gamma_dS the zeros move to the values printed above")
    ck.true("the master equations pass through both zeros: the retrograde system ends prograde, on its way to alignment",
            all(w["cb_end"] > 0.5 and w["crossed"] for w in rows), kind="NUM ",
            note="; ".join(f"eps={w['eps']}: cos(beta_end) = {w['cb_end']:.3f}" for w in rows))
    p = slope(eps, [w["max1"] for w in rows])
    ck.true(f"at the crossing |c_b1/c_a| stays finite: max = {rows[-1]['max1']:.3f} at eps = {eps[-1]}, scaling as eps^{p:.2f} "
            "(eqn:locked-populations diverges; an eps^(1/2) enhancement was predicted symbolically)", 0.4 < p < 0.75, kind="NUM ",
            note="max/sqrt(eps) = " + ", ".join(f"{w['max1'] / math.sqrt(w['eps']):.2f}" for w in rows))
    ck.true("the crossing is fast and costs little cloud: cos(beta) from -0.6 to 0 within "
            f"{max(w['dur'] / w['Ta'] for w in rows) * 100:.1f}% of T_align, Delta X/X <= {max(w['dX'] for w in rows) * 100:.1f}%",
            all(w["dur"] < 0.05 * w["Ta"] and w["dX"] < 0.03 for w in rows), kind="NUM ")
    ck.true("eqn:dotX-reduced integrated in time stops at the first pole (the reduced flow as an ODE in t is singular there), "
            "and Locked.integrate reports it as 'aborted'",
            all(w["red_end"] < 0.6 and w["red_status"] == "aborted" for w in rows), kind="NUM ",
            note="; ".join(f"eps={w['eps']}: stops at cos(beta) = {w['red_cb']:.3f} (status '{w['red_status']}')" for w in rows))
    err = [abs(w["cb_end"] - w["cb_red"]) for w in rows]
    ck.true("but the poles are integrable: eqn:dotX-reduced/eqn:dotbeta-reduced integrated with beta as independent variable "
            f"reproduce the master run after the crossing: |Delta cos(beta)| <= {max(err):.4f}, |Delta X|/X <= "
            f"{max(abs(w['X_end'] / w['X_red'] - 1) for w in rows):.1e} at t = 30 T_abs", max(err) < 0.012, kind="NUM ")
    late = [w["t_half_red"] / w["t_half"] - 1 for w in rows]
    pl = slope(eps, late)
    ck.true("time at which cos(beta) changes sign: the reduced flow is late by "
            + ", ".join(f"{x * 100:.0f}%" for x in late) + f" for eps = {eps} (scaling as eps^{pl:.2f})",
            all(x > 0 for x in late) and 0.4 < pl < 1.3, kind="NUM ",
            note="the corrections to eqn:cosbeta-reduced are O(|c_b1/c_a|^2 (S+S_c)/L_*) = O(eps) with a large coefficient, since "
            "S_c,z = (M_c0/mu) sum m|c_m|^2 < m_a M_c/mu and (S+S_c)/L_* ~ 1/eps here")
    ck.note("eqn:locked-populations, eqn:dotX-reduced, eqn:dotbeta-reduced, eqn:T_align for retrograde orbits with a < a_Omega",
            f"the denominators vanish at cos(beta) = {w0['c1']:.2f} and {w0['c2']:.2f} (a = 0.8 a_Omega). The master equations do not "
            f"diverge: |c_b1/c_a| peaks at ~{np.mean([w['max1'] / math.sqrt(w['eps']) for w in rows]):.1f} sqrt(T_lt/T_tidal), the system "
            f"sweeps through in <~ {max(w['dur'] for w in rows):.1f} T_abs losing <~ {max(w['dX'] for w in rows) * 100:.0f}% of the cloud, and "
            "rejoins the reduced flow (which must be integrated through its integrable poles)")
    for w in rows[::max(1, len(rows) - 1)]:
        tab.add("max |c_b1/c_a| at the retrograde crossing", f"locked, a=0.8 a_Omega, eps={w['eps']}", w["max1"], math.sqrt(w["eps"]),
                "predicted ~ eps^(1/2)")
    tab.add("cos(beta) at t = 30 T_abs", f"locked retrograde, eps={eps[-1]}", rows[-1]["cb_end"], rows[-1]["cb_red"], "reduced flow through the poles")


# ============================================================================
# F. unlocked regime: orbit-frame frequencies and widths by direct diagonalisation (Sec. 4.1)
# ============================================================================
def orbit_frame_matrix(sy, idx, alpha, atilde, beta):
    """``H' + Vbar'`` of eqn:schrodinger-cprime restricted to the dominant multiplet (units 1/M_0, M = 1),
    relative to the energy of |n l l>:  ``d^T [diag(E_m + i Gamma_m) + Vbar] d``."""
    E, G = sy.frequencies(alpha, atilde, 1.0, exact=True)
    d = al.wigner_d_l(sy.dominant[1], beta)
    H = np.diag(E[idx] + 1j * G[idx]) + sy.Vbar_bh(beta, 1.0)[np.ix_(idx, idx)]
    return d.T @ H @ d, E[idx], G[idx], d


def diagonalisation_study(sp, alpha0, rs, C):
    """Eigenvalues/eigenvectors of ``H' + Vbar'`` (dominant triplet, BH on the |211> threshold) for ``r = T_tidal/T_lt`` in ``rs``."""
    at = sp.threshold(2, 1, 1, alpha0)
    betas = np.concatenate([np.linspace(0.15, math.acos(0.15), 60), np.linspace(math.acos(-0.15), math.pi - 0.15, 60)])
    out = dict(resE=[], resE1=[], resG=[], dom=[], widths=[])
    for r in rs:
        sy = MasterSystem.from_ratios(alpha0, 0.08, 0.6, 1.0 / r, q=1.0, spectrum=sp)       # only its Hamiltonian is used
        idx = [sy.basis.index(2, 1, m) for m in (1, 0, -1)]
        Tt = sy.T_tidal(1.0)
        mE = mE1 = mG = 0.0
        ok = True
        for b in betas:
            Hp, E, G, d = orbit_frame_matrix(sy, idx, alpha0, at, b)
            T_lt = 1.0 / (E[0] - E[1])
            lam, vec = np.linalg.eig(Hp)
            order = [int(np.argmax(np.abs(vec[j, :]))) for j in range(3)]       # eigenvector closest to |m' = 1, 0, -1>
            if len(set(order)) < 3:
                ok = False
                continue
            l1, l0, lm = (lam[k] for k in order)
            d2 = d**2
            Gp = d2.T @ G                                                       # eqn:unlocked-widths
            E1 = d2.T @ E                                                       # exact first order: sum_m d^2 E_m
            cb = math.cos(b)
            for lm_, mp, j in ((l1, 1, 0), (lm, -1, 2)):
                pred = -C / Tt + mp * cb / T_lt                                 # eqn:unlocked-frequencies, relative to m' = 0
                mE = max(mE, abs((lm_ - l0).real - pred) * T_lt)
                mE1 = max(mE1, abs((lm_ - l0).real - (-C / Tt + E1[j] - E1[1])) * T_lt)
            for lm_, j in ((l1, 0), (l0, 1), (lm, 2)):
                mG = max(mG, abs(lm_.imag - Gp[j]) / abs(G[1]))
            kd = int(np.argmax(lam.imag))                                       # the state that survives (largest width)
            want = 0 if cb > 0 else 2
            ok = ok and abs(vec[want, kd]) ** 2 / np.sum(np.abs(vec[:, kd]) ** 2) > 0.95
        out["resE"].append(mE); out["resE1"].append(mE1); out["resG"].append(mG); out["dom"].append(ok)
        # the sliver around beta = pi/2
        cg = np.linspace(-0.4, 0.4, 3201)
        mix, mix2 = [], []
        for c_ in cg:
            Hp, E, G, d = orbit_frame_matrix(sy, idx, alpha0, at, math.acos(c_))
            lam, vec = np.linalg.eig(Hp)
            kd = int(np.argmax(lam.imag))
            v = np.abs(vec[:, kd]) ** 2
            mix.append(max(v[0], v[2]) / v.sum())
            # two-level model: |+1'>, |-1'> coupled directly and through |0'>
            W = Hp[0, 2] + Hp[0, 1] * Hp[1, 2] / (0.5 * (Hp[0, 0] + Hp[2, 2]) - Hp[1, 1])
            l2, v2 = np.linalg.eig(np.array([[Hp[0, 0], W], [W, Hp[2, 2]]]))
            u = np.abs(v2[:, int(np.argmax(l2.imag))]) ** 2
            mix2.append(max(u) / u.sum())
        mix, mix2 = np.array(mix), np.array(mix2)
        w, w2 = cg[mix < 0.9], cg[mix2 < 0.9]
        Hp, E, G, d = orbit_frame_matrix(sy, idx, alpha0, at, math.pi / 2)
        T_lt = 1.0 / (E[0] - E[1])
        out["widths"].append((r, (w.max() - w.min()) if w.size else 0.0, (w2.max() - w2.min()) if w2.size else 0.0,
                              abs(Hp[0, 1] * Hp[1, 2] / (0.5 * (Hp[0, 0] + Hp[2, 2]) - Hp[1, 1])) * T_lt,
                              (E[0] + E[2] - 2 * E[1]) * T_lt / 4, (G[0] + G[2] - 2 * G[1]) * T_lt / 4))
    return out


def section_F(ck, R, sp, args, cfg, tab):
    print("\n--- F. unlocked: eigenvalues of H + Vbar in the orbit basis against eqn:unlocked-frequencies, eqn:unlocked-widths ---")
    rs = [0.4, 0.2, 0.1, 0.05]
    C = TIDAL[(2, 1)][0]
    studies = [("detweiler", 0.2), ("leaver", 0.2), ("leaver", 0.08)]
    res = {}
    for spn, a0 in studies:
        try:
            res[(spn, a0)] = diagonalisation_study(get_spectrum(spn), a0, rs, C)
        except Exception as exc:      # Leaver table not available
            print(f"   ({spn} spectrum not available: {exc!r})")
            continue
        o = res[(spn, a0)]
        print(f"   {spn}, alpha = {a0}, BH on the |211> threshold; r = T_tidal/T_lt = {rs}:")
        print("     max_beta |Re(omega'_(+-1) - omega'_0) - printed| T_lt        = " + ", ".join(f"{x:.5f}" for x in o["resE"]))
        print("     the same with <m'|Re H|m'> = sum_m d^2 E_m                   = " + ", ".join(f"{x:.5f}" for x in o["resE1"]))
        print("     max_(beta,m') |Im omega'_m' - Gamma'_m'| / |Gamma_210|       = " + ", ".join(f"{x:.5f}" for x in o["resG"]))
        print("     sliver: range of cos(beta) with dominant state < 90% pure    = " + ", ".join(f"{w[1]:.4f}" for w in o["widths"])
              + "   (two-level model: " + ", ".join(f"{w[2]:.4f}" for w in o["widths"]) + ")")
    o = res[("detweiler", 0.2)]
    p0, pG = slope(rs, o["resE"]), slope(rs, o["resG"])
    ck.true(f"eqn:unlocked-frequencies (hyperfine splitting of eqn:E_nlm): Re(omega'_(+-1) - omega'_0) = -C/T_tidal +- cos(beta)/T_lt up to a "
            f"residual scaling as r^{p0:.2f}", 0.8 < p0 < 1.2, kind="NUM ",
            note=f"max over beta: {o['resE'][-1]:.4f}/T_lt at r = {rs[-1]}; first neglected: second order in H_lt, r sin^2(beta)/(2C T_lt) "
            f"= {rs[-1] / (2 * C):.4f}/T_lt")
    ck.true(f"eqn:unlocked-widths: Im(omega'_m') = sum_m d^2 Gamma_m up to a residual scaling as r^{pG:.2f}", 0.8 < pG < 1.25, kind="NUM ",
            note=f"max over beta and m': {o['resG'][-1]:.4f} |Gamma_210| at r = {rs[-1]}, {o['resG'][1]:.4f} at r = {rs[1]}")
    ck.true("the state with the largest width is |n l, m' = l sgn(cos beta)> for |cos(beta)| > 0.15 (overlap > 95%)", all(o["dom"]), kind="NUM ")
    for key in res:
        ok = all(abs(w[1] - w[2]) < 0.15 * w[1] + 3e-3 for w in res[key]["widths"])
        ck.true(f"footnote of Sec. 4.1 [{key[0]}, alpha = {key[1]}]: the sliver around beta = pi/2 is that of the two-level system "
                "{|+1'>, |-1'>} with coupling W = <+1'|H|-1'> + <+1'|H|0'><0'|H|-1'>/(omega'_1 - omega'_0)", ok, kind="NUM ",
                note="range of cos(beta): " + "; ".join(f"r={w[0]}: {w[1]:.4f} vs {w[2]:.4f}" for w in res[key]["widths"]))
    w = o["widths"]
    ck.note("footnote of Sec. 4.1 (sliver around beta = pi/2), spectrum of eqn:E_nlm/eqn:Gamma_nlm at alpha = 0.2",
            f"the dominant eigenstate is less than 90% pure for |cos(beta)| < {w[1][1] / 2:.4f} at T_tidal/T_lt = {w[1][0]} and < {w[-1][1] / 2:.4f} "
            f"at {w[-1][0]}; couplings in units of 1/T_lt: 'dissipative' (Gamma_1 + Gamma_-1 - 2 Gamma_0)/4 = {w[1][5]:+.4f}, 'higher-order "
            f"hyperfine' r sin^2(beta)/(2C) = {w[1][3]:.4f}; inside, the eigenstates are (|+1'> +- |-1'>)/sqrt(2) with no net spin")
    tab.add("max |Re omega' residual| x T_lt", f"unlocked, r={rs[-1]} (diagonalisation, eqn:E_nlm)", o["resE"][-1], rs[-1] / (2 * C),
            "second-order hyperfine")
    tab.add("max |Im omega' - Gamma'| / |Gamma_210|", f"unlocked, r={rs[-1]} (diagonalisation, eqn:E_nlm)", o["resG"][-1], None, "O(r)")
    tab.add("sliver: range of cos(beta)", f"unlocked, r={w[1][0]}, eqn:E_nlm, alpha=0.2", w[1][1], w[1][2], "two-level model")
    if ("leaver", 0.2) in res:
        oL, oS = res[("leaver", 0.2)], res[("leaver", 0.08)]
        ck.true("with the Leaver energies the residuals of eqn:unlocked-frequencies and eqn:unlocked-widths no longer vanish with r at "
                f"alpha = 0.2 ({oL['resE'][-1]:.3f}/T_lt, {oL['resG'][-1]:.2f} |Gamma_210| at r = {rs[-1]}), and are small at alpha = 0.08 "
                f"({oS['resE'][-1]:.4f}/T_lt, {oS['resG'][-1]:.3f} |Gamma_210|)", oL["resE"][-1] > 5 * o["resE"][-1]
                and oS["resG"][-1] < 0.25 * oL["resG"][-1], kind="NUM ")
        wL, wS = oL["widths"], oS["widths"]
        ck.note("eqn:unlocked-frequencies, eqn:unlocked-widths and the sliver with Leaver energies",
                f"the hyperfine spacing is not linear in m: (E_1 + E_-1 - 2 E_0) T_lt/4 = {wL[0][4]:+.4f} at alpha = 0.2 ({wS[0][4]:+.4f} at 0.08) "
                f"couples |+1'> and |-1'> directly, independently of T_tidal/T_lt. At alpha = 0.2 the sliver widens to |cos(beta)| < "
                f"{wL[-1][1] / 2:.3f} and Gamma' is off by up to {oL['resG'][-1] * 100:.0f}% of |Gamma_210| for |cos(beta)| > 0.15; at the "
                f"alpha = 0.08 of the paper's unlocked runs: |cos(beta)| < {wS[-1][1] / 2:.3f} and {oS['resG'][-1] * 100:.1f}%")
        tab.add("sliver: range of cos(beta)", f"unlocked, r={wL[-1][0]}, Leaver, alpha=0.2", wL[-1][1], wL[-1][2], "non-linear hyperfine spacing")
        tab.add("sliver: range of cos(beta)", f"unlocked, r={wS[-1][0]}, Leaver, alpha=0.08", wS[-1][1], wS[-1][2])


# ============================================================================
# G. unlocked regime: single orbit-aligned state and the single-state flow (Secs. 4.1-4.2)
# ============================================================================
def unlocked_formulae(r, mp):
    """eqn:dotX-unlocked, eqn:dotS-unlocked, eqn:dotbeta-unlocked, eqn:dotvarphi-unlocked and the timescales of
    Sec. 4.4 on the instantaneous state of a master run (``beta`` from the cycle-averaged ``cos beta``)."""
    l = r.l
    ms = np.arange(l, -l - 1, -1)
    j = list(ms).index(mp)
    cb = np.clip(r.cos_beta_mean, -1.0, 1.0)
    beta = np.arccos(cb)
    sb = np.sin(beta)
    d2 = np.array([al.wigner_d_l(l, b)[:, j] ** 2 for b in beta])           # [d^(l)_{m m'}(beta)]^2
    G = r.ex["G"]                                                           # Gamma_{nlm} at the actual (alpha, atilde)
    Gp = np.sum(d2 * G, axis=1)                                             # eqn:unlocked-widths
    Xdot = 2 * r.X * (1 + r.X) * Gp                                         # eqn:dotX-unlocked
    Sdot = -2 * r.X * r.M**2 / r.alpha * np.sum(ms * G * d2, axis=1)        # eqn:dotS-unlocked
    s = mp * r.X * r.M**2 / r.alpha                                         # m' X M^2/alpha
    Lam = r.L + s
    with np.errstate(divide="ignore", invalid="ignore"):
        bdot = (Sdot * (r.S + Lam * cb) + (mp * r.M**2 / r.alpha) * Xdot / (1 + r.X) * (Lam + r.S * cb)) / (r.S * Lam * sb)  # eqn:dotbeta-unlocked
    T_lt = r.T_lt
    phidot = r.J / Lam * (r.gdS * r.L + s / (r.S * T_lt))                   # eqn:dotvarphi-unlocked
    sg = 1 if mp > 0 else -1
    Sc = np.abs(s)
    T_align = r.T_abs / (Sc / r.S + sg * Sc / (r.L + sg * Sc))              # eqn:Talign-unlocked
    return dict(beta=beta, Gp=Gp, Xdot=Xdot, Sdot=Sdot, bdot=bdot, phidot=phidot, T_align=T_align,
                T_depl=r.T_abs / abs(mp), T_prec=T_align / r.T_abs * T_lt)   # eqn:Tdepl-unlocked, eqn:Tprec-unlocked


def reduced_unlocked(run, sp):
    """Single-state flow of Sec. 4.2 for the parameters of a master run, at the same times.  ``red.cos_mean`` is
    the average of cos(beta) over each interval between samples (Simpson), to be compared with the cycle-averaged
    ``cos_beta_mean`` of the master run."""
    p = run.par
    un = Unlocked(p["alpha0"], p["X0"], math.cos(p["beta0"]), p["q"], p["a_orb"], spectrum=sp, atilde0=p["atilde0"],
                  geodetic=run.spec.get("geodetic", True))
    kw = dict(t_max=run.t[-1] * (1 + 1e-12), sin_stop=1e-12, rate_stop=1e-14, X_stop=1e-13)
    red = un.integrate(t_eval=run.t, **kw)
    n = len(red.t)
    tm = 0.5 * (run.t[1:n] + run.t[:n - 1])
    mid = un.integrate(t_eval=tm, **kw)
    k = min(len(mid.t), n - 1)
    cm = red.cosbeta.copy()
    cm[1:k + 1] = (red.cosbeta[:k] + 4.0 * mid.cosbeta[:k] + red.cosbeta[1:k + 1]) / 6.0
    red.cos_mean = cm
    return un, red


def analyse_unlocked_run(run, spr, X0, mp, C):
    """Deviations from the single-state flow, final state, populations outside |m'_0>, measured d<cos beta>/dt."""
    un, red = reduced_unlocked(run, spr)
    n = len(red.t)
    out = dict(dX=np.max(np.abs(run.X[:n] - red.X)) / X0, dc=np.max(np.abs(run.cos_beta_mean[:n] - red.cos_mean)),
               dS=np.max(np.abs(run.S[:n] - red.S)) / run.par["S0"])
    exh = run.X[-1] < 1e-6 * X0
    out["exh"] = exh
    out["fin"] = (run.cos_beta_mean[-1] if exh else run.X[-1], red.cosbeta[-1] if exh else red.X[-1])
    # populations in the orbit basis after the initial transient
    st = run.par["states"]
    io = [st.index((2, 1, m)) for m in (1, 0, -1)]
    po = np.abs(run.c_orb[:, io]) ** 2
    tot = po.sum(axis=1)
    sbm = np.sqrt(np.clip(1 - run.cos_beta_mean**2, 0, 1))
    sel = (run.t > 3.0 * run.ts["T_abs"]) & (sbm > 0.15) & (run.X > 1e-3 * X0)
    out["nsel"] = int(sel.sum())
    rr = run.T_tidal / run.T_lt
    pred0 = (rr * sbm / (SQ2 * C)) ** 2                 # first-order admixture of |m' = 0> by H_lt (S_c << L_*; not in the paper)
    if sel.sum() >= 5:
        out["p0"], out["p0_pred"] = np.mean(po[sel, 1] / tot[sel]), np.mean(pred0[sel])
        out["pm"] = np.mean(po[sel, 2 if mp > 0 else 0] / tot[sel])
    else:
        out["p0"] = out["p0_pred"] = out["pm"] = np.nan
    i = run.at(0.3 * run.ts["T_abs"])
    out["p_early"] = float(np.max(1 - po[: i + 1, 0 if mp > 0 else 2] / tot[: i + 1]))
    # measured rate of the cycle-averaged cos(beta) against eqn:dotbeta-unlocked (two adjacent windows)
    f = unlocked_formulae(run, mp)
    Tabs = run.ts["T_abs"]
    i0, i1, i2 = run.at(0.15 * Tabs), run.at(0.3 * Tabs), run.at(0.45 * Tabs)
    dt = np.diff(run.t)
    F = np.concatenate([[0.0], np.cumsum(run.cos_beta_mean[1:] * dt)])    # int cos(beta) dt (exact, from the run)
    mA, mB = (F[i1] - F[i0]) / (run.t[i1] - run.t[i0]), (F[i2] - F[i1]) / (run.t[i2] - run.t[i1])
    with np.errstate(invalid="ignore"):
        rho = -np.sin(f["beta"]) * f["bdot"]                              # d cos(beta)/dt from eqn:dotbeta-unlocked
    rho[~np.isfinite(rho)] = 0.0
    tm = np.concatenate([[0.0], 0.5 * (run.t[1:] + run.t[:-1])])          # the averaged beta refers to interval midpoints
    wgt = np.where(tm < run.t[i1], (tm - run.t[i0]) / (run.t[i1] - run.t[i0]), (run.t[i2] - tm) / (run.t[i2] - run.t[i1]))
    wgt = np.clip(wgt, 0.0, None) * ((tm >= run.t[i0]) & (tm <= run.t[i2]))
    out["rate"] = (mB - mA) / np.sum((wgt * rho)[1:] * dt)
    return out


def section_G(ck, R, sp, args, cfg, tab):
    print("\n--- G. unlocked: the cloud stays in |n l m'_0>; single-state flow of Sec. 4.2 against the master equations ---")
    print("   (sequence in r = T_tidal/T_lt with the spectrum of eqn:E_nlm/eqn:Gamma_nlm and gamma_dS = 0)")
    rs = cfg["G_r"]
    C = TIDAL[(2, 1)][0]
    spd = get_spectrum("detweiler")
    names = {"W": "weak backreaction (q = 1)", "S": "strong backreaction (S_c0/L_* = 3)", "E": "exhaustion (S_c0/L_* = 0.4)"}
    keep = {}
    for case, (X0, cb0, key, val) in cfg["G_cases"].items():
        mp = 1 if cb0 > 0 else -1
        A = [analyse_unlocked_run(R[f"unl-{case}-{r_}"], spd, X0, mp, C) for r_ in rs]
        keep[case] = A
        print(f"   {names[case]}  [X_0 = {X0}, cos beta_0 = {cb0}; a/r_c = "
              + ", ".join(f"{R[f'unl-{case}-{r_}'].ts['a_over_rc']:.1f}" for r_ in rs) + "]")
        for a, r_ in zip(A, rs):
            print(f"     r = {r_:<5g}: max |X-X_red|/X_0 = {a['dX']:.4f}, |<cos b> - cos b_red| = {a['dc']:.4f}, |S-S_red|/S_0 = {a['dS']:.4f}; "
                  f"final {'cos b' if a['exh'] else 'X'}: {a['fin'][0]:.5f} (reduced {a['fin'][1]:.5f}); outside |m'_0>: <= {a['p_early']:.1e} "
                  f"(transient); later |0'>: {a['p0']:.2e} (first order {a['p0_pred']:.2e}), |-m'_0>: {a['pm']:.2e}; "
                  f"d<cos b>/dt over eqn:dotbeta-unlocked: {a['rate']:.4f}")
        sub = slice(-3, None) if len(rs) >= 3 else slice(None)
        pX, pS, pc = (slope(rs[sub], [a[k_] for a in A][sub]) for k_ in ("dX", "dS", "dc"))
        i2 = rs.index(0.2)
        ck.true(f"{names[case]}: single-state flow (eqn:dotX-unlocked, eqn:dotS-unlocked, eqn:unlocked-beta-X) -> master: max deviations "
                f"of X, S, <cos beta> scale as r^{pX:.2f}, r^{pS:.2f}, r^{pc:.2f}", min(pX, pS, pc) > 0.6, kind="NUM ",
                note=f"r = {rs[-1]}: {A[-1]['dX']:.4f} X_0, {A[-1]['dS']:.4f} S_0, {A[-1]['dc']:.4f}; r = 0.2: {A[i2]['dX']:.4f} X_0, "
                f"{A[i2]['dS']:.4f} S_0, {A[i2]['dc']:.4f}")
        fe = [abs(a["fin"][0] - a["fin"][1]) for a in A]
        pf = slope(rs[sub], fe[sub])
        what = "cos(beta_f)" if A[-1]["exh"] else "X_f"
        ck.true(f"{names[case]}: final {what} of the master run -> single-state flow, difference {fe[-1]:.1e} scaling as r^{pf:.2f}",
                pf > 0.6 or fe[-1] < 2e-6, kind="NUM ",
                note=f"r = {rs[-1]}: {A[-1]['fin'][0]:.5f} vs {A[-1]['fin'][1]:.5f}; r = 0.2: {A[i2]['fin'][0]:.5f}")
        pe = slope(rs[sub], [a["p_early"] for a in A][sub])
        ck.true(f"{names[case]}: population outside |n l m'_0> during the initial transient (t < 0.3 T_abs) scales as r^{pe:.2f}",
                1.3 < pe < 2.5, kind="NUM ", note=f"max {A[-1]['p_early']:.1e} at r = {rs[-1]}, {A[i2]['p_early']:.1e} at r = 0.2; expected "
                "r^2 (free nutation of amplitude ~ r), plus an r-independent remainder <~ 1e-5 from the dissipative couplings")
        if np.isfinite(A[-1]["p0"]):
            pp = slope(rs[sub], [a["p0"] for a in A][sub])
            ck.true(f"{names[case]}: population of |n l, m' = 0> after the transient scales as r^{pp:.2f}", 1.6 < pp < 2.4, kind="NUM ",
                    note=f"{A[-1]['p0']:.2e} at r = {rs[-1]}")
            ck.num(f"{names[case]}: ... and equals [r sin(beta)/(sqrt(2) C)]^2 (first order in H_lt = L_z/T_lt), r = {rs[-1]}", A[-1]["p0"],
                   A[-1]["p0_pred"], rtol=0.25, note="perturbative estimate, not printed in the paper")
            tab.add("population of |m'=0>", f"unlocked, {names[case]}, r={rs[-1]}", A[-1]["p0"], A[-1]["p0_pred"], "scales as r^2")
        ck.num(f"{names[case]}: eqn:dotbeta-unlocked against the measured d<cos beta>/dt (0.15-0.45 T_abs), limit r -> 0",
               richardson(A[-2]["rate"], A[-1]["rate"]), 1.0, rtol=0.03, note=f"{A[-1]['rate']:.4f} at r = {rs[-1]}")
        tab.add("max_t |X - X_red|/X0", f"unlocked, {names[case]}, r=0.2", A[i2]["dX"], None, "O(r)")
        tab.add("final cos(beta)" if A[-1]["exh"] else "X_f", f"unlocked, {names[case]}, r={rs[-1]}", A[-1]["fin"][0], A[-1]["fin"][1])
    # --- where do |n l m'> and |n l,-m'> mix?  Scan of the initial obliquity (short runs, weak backreaction)
    print(f"   admixture of |n l,-m'_0> within 0.1 T_abs as a function of the initial obliquity (q = 1, r = {cfg['G_cross_r']}):")
    for X0, cbs in cfg["G_cross"].items():
        pk = []
        for cb in cbs:
            run = R[f"cross-{X0}-{cb}"]
            st = run.par["states"]
            io = [st.index((2, 1, m)) for m in (1, 0, -1)]
            po = np.abs(run.c_orb[:, io]) ** 2
            pk.append(float(np.max(po[:, 2] / po.sum(axis=1))))
        run = R[f"cross-{X0}-{cbs[0]}"]
        star = (run.Sc[0] / run.S[0]) * (1 + run.Sc[0] / run.L)
        ibest = int(np.argmax(pk))
        print(f"     X_0 = {X0}: " + ", ".join(f"cos b_0 = {c_}: {p_:.1e}" for c_, p_ in zip(cbs, pk))
              + f";  (S_c/S)(1 + S_c/L_*) = {star:.3f}")
        ck.true(f"the admixture of |n l,-m'_0> is largest for cos(beta_0) = {cbs[ibest]}, just below S_c/S = {run.Sc[0] / run.S[0]:.3f} "
                f"[(S_c/S)(1 + S_c/L_*) = {star:.3f}] (X_0 = {X0}; beta decreases during the run), not at beta = pi/2",
                star - 0.12 < cbs[ibest] <= star and pk[cbs.index(0.0)] < 0.2 * pk[ibest],
                kind="NUM ", note=f"max population {pk[ibest]:.1e} against {pk[cbs.index(0.0)]:.1e} for cos(beta_0) = 0")
        tab.add("cos(beta_0) of maximal |n l,-m'> admixture", f"unlocked, q=1, X0={X0}", cbs[ibest], star,
                "predicted: (S_c/S)(1+S_c/L_*); coarse grid of beta_0, see text")
    ck.note("footnote of Sec. 4.1 ('in a narrow band around beta = pi/2 ...') in the dynamics",
            "eqn:master-cprime contains -Omega'.L: in the node-locked orbit frame, which follows the precession of the BH spin about L_*, "
            "the splitting of |n l,+-m'> is 2m'[cos(beta)/T_lt - Omega'_z']. For a rigidly precessing pair (rate of eqn:dotvarphi-unlocked, "
            "gamma_dS = 0) Omega'_z' = (s/(S T_lt)) (1 + S cos(beta)/(L_* + s)), s = m' X M^2/alpha, so that it vanishes at "
            "cos(beta) = (s/S)(1 + s/L_*) and not at beta = pi/2. The scan above confirms the displacement for S_c << L_* "
            "(cos(beta) ~ S_c/S = 0.58 and 0.22); the factor (1 + s/L_*) is not tested")
    # --- Leaver spectrum: the non-linear hyperfine spacing mixes |+1'> and |-1'>
    if any(v[0] == "L" for v in cfg["G_variants"]):
        print("   the same with the Leaver spectrum (alpha_0 = 0.2):")
        notes = []
        for case, (X0, cb0, key, val) in cfg["G_cases"].items():
            mp = 1 if cb0 > 0 else -1
            A = [analyse_unlocked_run(R[f"unl-{case}L-{r_}"], sp, X0, mp, C) for r_ in rs[-2:]]
            for a, r_ in zip(A, rs[-2:]):
                print(f"     {names[case]:<36s} r = {r_:<5g}: max |X-X_red|/X_0 = {a['dX']:.4f}, |<cos b> - cos b_red| = {a['dc']:.4f}; final "
                      f"{'cos b' if a['exh'] else 'X'}: {a['fin'][0]:.5f} (reduced {a['fin'][1]:.5f}); |-m'_0>: {a['pm']:.2e}; "
                      f"d<cos b>/dt over eqn:dotbeta-unlocked: {a['rate']:.4f}")
            notes.append((case, A, keep[case]))
        case, A, D = notes[-1]            # exhaustion case: largest sin(beta)
        ck.true("exhaustion case with Leaver energies: the deviation from the single-state flow does not decrease with r "
                f"(max |X-X_red|/X_0 = {A[0]['dX']:.4f}, {A[1]['dX']:.4f} for r = {rs[-2]}, {rs[-1]}; {D[-2]['dX']:.4f}, {D[-1]['dX']:.4f} with eqn:E_nlm)",
                A[1]["dX"] > 1.5 * D[-1]["dX"] and (rs[-1] > 0.05 or A[1]["dX"] > 0.8 * A[0]["dX"]), kind="NUM ")
        ck.note("Sec. 4.2 single-state flow with Leaver energies at alpha_0 = 0.2",
                "the surviving eigenstate contains |n l,-m'_0> with amplitude ~ (E_1+E_-1-2E_0) T_lt sin^2(beta)/(8 cos(beta)) (section F), "
                "independently of T_tidal/T_lt: " + "; ".join(
                    f"{names[c_].split(' (')[0]}: |Delta X|/X_0 = {a_[1]['dX']:.3f}, d<cos b>/dt off by {(a_[1]['rate'] - 1) * 100:+.0f}%, final "
                    f"{'cos(beta)' if a_[1]['exh'] else 'X'} {a_[1]['fin'][0]:.4f} vs {a_[1]['fin'][1]:.4f}" for c_, a_, d_ in notes)
                + ". At the alpha_0 = 0.08 of the paper's unlocked runs the coupling is 10 times smaller")
        tab.add("final cos(beta), Leaver", f"unlocked, exhaustion, alpha0=0.2, r={rs[-1]}", A[1]["fin"][0], A[1]["fin"][1],
                "non-linear hyperfine spacing")
    # --- geodetic term: a cloud-orbit misalignment that does not scale with r
    rows = []
    for r_ in rs[-2:]:
        run, ref = R[f"unl-Sg-{r_}"], R[f"unl-S-{r_}"]
        a = analyse_unlocked_run(run, spd, 0.08, 1, C)
        i = run.at(0.1 * run.ts["T_abs"])
        i0 = run.at(0.05 * run.ts["T_abs"])
        band = 0.5 * float(np.mean(run.cos_beta_max[i0:i + 1] - run.cos_beta_min[i0:i + 1]))
        band0 = 0.5 * float(np.mean(ref.cos_beta_max[i0:i + 1] - ref.cos_beta_min[i0:i + 1]))
        tilt = float(np.mean(np.hypot(run.Sc_orb[i0:i + 1, 0], run.Sc_orb[i0:i + 1, 1]) / run.Sc_norm[i0:i + 1]))
        tilt0 = float(np.mean(np.hypot(ref.Sc_orb[i0:i + 1, 0], ref.Sc_orb[i0:i + 1, 1]) / ref.Sc_norm[i0:i + 1]))
        est = run.gdS * run.S[i] * run.T_tidal[i] * math.sqrt(1 - run.cos_beta_mean[i] ** 2) / (C * (1 + run.Sc[i] / run.L))
        rows.append((r_, a["dX"], a["dc"], band, band0, tilt, tilt0, est, a["rate"]))
        print(f"   strong backreaction with gamma_dS, r = {r_}: max |X-X_red|/X_0 = {a['dX']:.4f}, |<cos b> - cos b_red| = {a['dc']:.4f}; "
              f"nutation half-band of cos(beta) at 0.05-0.1 T_abs: {band:.4f} (without gamma_dS {band0:.5f}); cloud-orbit tilt {tilt:.4f} rad "
              f"(without: {tilt0:.4f}; estimate gamma_dS S T_tidal sin(b)/(C(1+S_c/L_*)) = {est:.4f})")
    a, b = rows[0], rows[-1]
    ck.true("with the geodetic term the cloud-orbit misalignment does not vanish as r -> 0: tilt "
            f"{a[5]:.4f} -> {b[5]:.4f} rad for r = {a[0]} -> {b[0]} (without gamma_dS: {a[6]:.4f} -> {b[6]:.4f})",
            b[5] > 0.7 * a[5] and b[6] < 0.75 * a[6], kind="NUM ")
    D = keep["S"]
    ck.note("Sec. 4.2 (eqn:unlocked-J: S_c exactly along L_*) with the geodetic precession of the orbit about S + S_c",
            f"cloud-orbit tilt ~ gamma_dS S T_tidal sin(beta)/(C (1 + S_c/L_*)) = (2+3q/2) alpha^3 atilde sin(beta)/(C q (1+X)(1+S_c/L_*)), "
            f"independent of T_tidal/T_lt: {b[5]:.3f} rad (estimate {b[7]:.3f}) for q = {R[f'unl-Sg-{b[0]}'].par['q']:.3f}; "
            f"|<cos b> - cos b_red| = {b[2]:.4f} instead of {D[-1]['dc']:.4f}, |Delta X|/X_0 = {b[1]:.4f} instead of {D[-1]['dX']:.4f} at r = {b[0]}")
    tab.add("cloud-orbit tilt [rad], gamma_dS on", f"unlocked, S_c0/L_*=3, r={b[0]}", b[5], b[7], "independent of r")


# ============================================================================
# H. unlocked regime: timescales near (anti-)alignment (Sec. 4.4)
# ============================================================================
def unlocked_rates(r, mp, win):
    n = len(r.t)
    s2 = np.clip(1.0 - r.cos_beta_mean**2, 1e-300, None)
    tm = 0.5 * (r.t[1:] + r.t[:-1])
    y = 0.5 * np.log(s2[1:])                                        # ln sin(beta), cycle-averaged
    i0, i1 = int(win[0] * (n - 1)), int(win[1] * (n - 1))
    im = (i0 + i1) // 2
    f = unlocked_formulae(r, mp)
    return dict(rate=fit_rate(tm, y, i0, i1), phidot=fit_rate(r.t, r.varphi, i0, i1), im=im, T_align=f["T_align"][im],
                T_prec=f["T_prec"][im], phidot_f=f["phidot"][im], s2=s2, f=f)


def section_H(ck, R, sp, args, cfg, tab):
    print("\n--- H. unlocked: e-folding of sin(beta), depletion and precession against Sec. 4.4 ---")
    rs = cfg["H_r"]
    tol = 0.03 if args.fast else 0.015
    desc = {"a": "m' = +1, S_c << L_*", "b": "m' = +1, S_c = 5 L_*", "c": "m' = -1, L_* > S + S_c",
            "d": "m' = -1, S_c < L_* < S + S_c", "e": "m' = -1, L_* < S_c"}
    out = {}
    for tag, (sg, b0, key, val, nT, win) in cfg["H_cases"].items():
        m = [unlocked_rates(R[f"ut-{tag}-{r_}"], sg, win) for r_ in rs]
        out[tag] = m
        ya = [-x["rate"] * x["T_align"] for x in m]
        yp = [x["phidot"] / x["phidot_f"] for x in m]
        yT = [x["phidot"] * x["T_prec"] for x in m]
        run = R[f"ut-{tag}-{rs[-1]}"]
        im = m[-1]["im"]
        print(f"   ({tag}) {desc[tag]:<30s} S_c/L_* = {run.Sc[im] / run.L:6.3f}, a = {run.ts['a_over_rc']:.1f} r_c: T_align/T_abs = "
              f"{m[-1]['T_align'] / run.T_abs[im]:+.3f}; measured rate x T_align = " + ", ".join(f"{y:.4f}" for y in ya)
              + f" at r = {rs}; (d varphi/dt) T_prec = " + ", ".join(f"{y:+.4f}" for y in yT))
        what = "growth rate away from anti-alignment" if m[-1]["T_align"] < 0 else "e-folding rate of sin(beta)"
        tol_a = {"d": 0.09 if args.fast else 0.025}.get(tag, tol)       # case (d): large O(r) and O(r^2) coefficients
        ck.num(f"eqn:Talign-unlocked [{desc[tag]}; gamma_dS = 0]: limit r -> 0 of the measured {what} times |T_align|",
               richardson(*ya), 1.0, rtol=tol_a, note=f"{ya[-1]:.4f} at r = {rs[-1]}")
        ck.num(f"eqn:dotvarphi-unlocked [{desc[tag]}; gamma_dS = 0]: limit r -> 0 of measured/printed azimuth rate", richardson(*yp), 1.0,
               rtol=tol, note=f"{yp[-1]:.4f} at r = {rs[-1]}")
        tgt = -1.0 if tag == "c" else 1.0
        ck.num(f"eqn:Tprec-unlocked [{desc[tag]}]: limit r -> 0 of (d varphi/dt) T_prec"
               + (" (= -1: the pair precesses backwards for m' < 0, L_* > S + S_c)" if tag == "c" else ""),
               richardson(*yT), tgt, rtol=2 * tol, note="gamma_dS = 0 and sin(beta) -> 0")
        tab.add("T_align (unlocked)", f"{desc[tag]}, r={rs[-1]}", -1 / m[-1]["rate"], m[-1]["T_align"])
        tab.add("d varphi/dt (unlocked)", f"{desc[tag]}, r={rs[-1]}", m[-1]["phidot"], m[-1]["phidot_f"])
    ck.true("eqn:Talign-unlocked, sign: for S_c < L_* < S + S_c (m' < 0) the obliquity moves away from anti-alignment",
            out["d"][-1]["rate"] > 0 and out["d"][-1]["T_align"] < 0 and all(out[t][-1]["rate"] < 0 for t in "abce"), kind="NUM ")
    # --- geodetic term
    r_ = rs[-1]
    print("   with the geodetic term:")
    geo = {}
    for tag in ("a", "b", "d", "e"):
        sg, b0, key, val, nT, win = cfg["H_cases"][tag]
        run = R[f"ut-{tag}g-{r_}"]
        m = unlocked_rates(run, sg, win)
        ref = out[tag][-1]
        geo[tag] = (-m["rate"] * m["T_align"], -ref["rate"] * ref["T_align"], m["phidot"] / m["phidot_f"], m["phidot"] * m["T_prec"],
                    run.par["q"], run.ts["a_over_rc"])
        g = geo[tag]
        print(f"   ({tag}) q = {g[4]:.4f}, a = {g[5]:.1f} r_c: rate x T_align = {g[0]:.4f} (gamma_dS = 0: {g[1]:.4f}); "
              f"measured/printed d varphi/dt = {g[2]:.4f}; (d varphi/dt) T_prec = {g[3]:+.3f}")
    ck.num("eqn:dotvarphi-unlocked with the geodetic term [m' = +1, S_c << L_*, q = 1]: measured/printed azimuth rate", geo["a"][2], 1.0,
           rtol=0.01, note=f"(d varphi/dt) T_prec = {geo['a'][3]:.1f}: the geodetic term dominates the precession there")
    ck.true("eqn:Talign-unlocked is insensitive to gamma_dS when S_c << L_* or S_c >> L_* (m' = +1): "
            f"rate x T_align = {geo['a'][0]:.4f}, {geo['b'][0]:.4f}", abs(geo["a"][0] - geo["a"][1]) < 0.01 and abs(geo["b"][0] - geo["b"][1]) < 0.04,
            kind="NUM ")
    ck.note("eqn:Talign-unlocked with the geodetic term, m' < 0",
            f"S_c < L_* < S+S_c (S_c/L_* = 0.6): rate x |T_align| = {geo['d'][0]:.3f} instead of {geo['d'][1]:.3f}; L_* < S_c (S_c/L_* = 3): "
            f"{geo['e'][0]:.3f} instead of {geo['e'][1]:.3f} (r = {r_}; the shift does not scale with r, cf. section G): the "
            "cloud-orbit tilt induced by gamma_dS is enhanced by 1/|1 - S_c/L_*| when the cloud spin is opposite to L_*")
    tab.add("growth rate x |T_align|, gamma_dS on", f"unlocked, m'=-1, S_c/L_*=0.6, r={r_}", geo["d"][0], 1.0, "geodetic-induced tilt")
    if "ut-paper-g" in R:
        res = []
        for tag in ("ut-paper-n", "ut-paper-g"):
            run = R[tag]
            m = unlocked_rates(run, -1, (0.3, 0.8))
            res.append((-m["rate"] * m["T_align"], run.Sc[m["im"]] / run.L, m["T_align"] / run.T_abs[m["im"]]))
        q_p, a_p = cfg["H_paper_orbit"]
        ck.note(f"the same at the parameters of the paper's unlocked exhaustion run (alpha_0 = 0.08, X_0 = 0.0018, q = {q_p:.6f}, "
                f"a = {a_p:.1f} M_0, i.e. T_tidal/T_lt = 0.2; beta_0 -> pi)",
                f"S_c/L_* = {res[0][1]:.2f}, T_align = {res[0][2]:+.2f} T_abs: measured growth rate x |T_align| = {res[0][0]:.3f} "
                f"without and {res[1][0]:.3f} with gamma_dS")
        tab.add("growth rate x |T_align|", "unlocked, paper parameters, gamma_dS off", res[0][0], 1.0, "r = 0.2")
        tab.add("growth rate x |T_align|", "unlocked, paper parameters, gamma_dS on", res[1][0], 1.0, "r = 0.2")
    # --- time-integrated depletion from the threshold to alignment
    ratios = []
    for r__ in rs:
        run = R[f"ut-depl-{r__}"]
        s2 = np.clip(1.0 - run.cos_beta_mean**2, 0, None)
        dt = np.diff(run.t)
        I = np.sum((s2 / run.T_abs)[1:] * dt)                     # int sin^2(beta) dt / T_abs
        dln = math.log(run.X[-1] / run.X[0])
        ratios.append(-dln / I)
        lag = np.abs(run.ex["athr"] - run.atilde)
    kap = run.ex["kappa"][0] * (1 + run.X[0])
    ck.true("depletion run: the system ends aligned and back on the threshold", s2[-1] < 1e-8 * s2[1] and lag[-1] < 1e-2 * lag.max(),
            kind="NUM ", note=f"sin^2(beta) reduced by {s2[-1] / s2[1]:.1e}, residual lag {lag[-1] / lag.max():.1e} of its maximum")
    ck.num("depletion near alignment (|211>), time-integrated: -Delta ln X / int sin^2(beta) dt/T_abs = kappa (1+X), limit r -> 0 "
           "(prediction of the symbolic check of eqn:Tdepl-unlocked)", richardson(*ratios), kap, rtol=0.02,
           note=f"{ratios[-1]:.4f} at r = {rs[-1]}; eqn:Tdepl-unlocked as printed gives |m'| = 1")
    ck.note("eqn:Tdepl-unlocked, T_depl = T_abs/|m'| (Sec. 4.4)",
            f"the master equations give a time-integrated depletion kappa(1+X) = {kap:.2f} times larger at alpha = 0.2 (|211>): absorbing "
            "|b_1> pushes the BH below the |211> threshold and |a> decays with it, as in threshold drift; the '(at small alpha)' of "
            "Sec. 3.6 applies here too. For |322> the predicted factor kappa(1+X)/|m'| ~ 1/2 was not tested (T_abs/T_tidal too large)")
    tab.add("-Delta ln X / int sin^2 dt/T_abs", f"unlocked, m'=+1, r={rs[-1]}", ratios[-1], kap, "= kappa(1+X); printed: 1")
    return out


# ============================================================================
# I. unlocked regime: "no saturation" (Sec. 4.2, around eqn:dotS-on-dotM=0)
# ============================================================================
def section_I(ck, R, sp, args, cfg, tab):
    print("\n--- I. unlocked: a cloud growing from above the effective threshold mbar Omega_+ = E ---")
    g0 = cfg["I_g0"]
    r = R["grow-retro"]
    ip = int(np.argmax(r.X))
    gr = np.gradient(np.log(r.X), r.t)
    half = np.nonzero(r.X > 0.5 * r.X[ip])[0]
    fwhm = (r.t[half[-1]] - r.t[half[0]]) * g0
    un, red = reduced_unlocked(r, sp)
    ipr = int(np.argmax(red.X))
    # dot S at dot M = 0 against eqn:dotS-on-dotM=0 (A_m = Gamma_m/(m Omega_+ - mu), common E = mu)
    k = int(np.argmax(r.M_dot[1:] > 0)) + 1
    w = -r.M_dot[k - 1] / (r.M_dot[k] - r.M_dot[k - 1])
    Sd = r.S_dot[k - 1] + w * (r.S_dot[k] - r.S_dot[k - 1])

    def printed(i):
        at, a_, M = r.atilde[i], r.alpha[i], r.M[i]
        rp = 1 + math.sqrt(1 - at * at)
        Om = at / (2 * rp)
        ms = np.array([1.0, 0.0, -1.0])
        d2 = al.wigner_d_l(1, math.acos(np.clip(r.cos_beta_mean[i], -1, 1)))[:, 2] ** 2      # column m' = -1
        A = r.ex["G"][i] * M / (ms * Om - a_)                                             # A_nlm, units of M
        mbar = np.sum(ms * d2 * A) / np.sum(d2 * A)
        return -2 * r.Mc[i] * (Om / M) / r.mu * np.sum(A / M * d2 * (ms - mbar) ** 2), mbar
    f0, mb0 = printed(k - 1)
    f1, mb1 = printed(k)
    Sd_pr = f0 + w * (f1 - f0)
    print(f"   retrograde, S_0/L_* = 5 (a = {r.ts['a_over_rc']:.1f} r_c, r = {cfg['I_r']}): atilde_0 = {cfg['I_at0']:.4f} = threshold + {cfg['I_dat']}; "
          f"X: {r.X[0]:.1e} -> {r.X[ip]:.3e} (reduced {red.X[ipr]:.3e}) -> {r.X[-1]:.1e}; growth rate {gr[3] / g0:.3f} g_0, decay rate "
          f"{gr[-3] / g0:.3f} g_0; FWHM = {fwhm:.2f}/g_0; cos(beta): {r.cos_beta_mean[1]:.4f} -> {r.cos_beta_mean[-1]:.4f}; "
          f"atilde -> {r.atilde[-1]:.4f}; mbar = {mb1:.3f}")
    ck.true("retrograde cloud with S_c < L_* < S + S_c started above mbar Omega_+ = E: it grows and then decays "
            f"(X_max/X_0 = {r.X[ip] / r.X[0]:.0f}, X_end/X_max = {r.X[-1] / r.X[ip]:.1e})", r.X[ip] > 50 * r.X[0] and r.X[-1] < 1e-3 * r.X[ip],
            kind="NUM ")
    ck.true(f"... 'on the same timescale' (Sec. 4.2): decay rate/growth rate = {-gr[-3] / gr[3]:.2f}, FWHM of X(t) = {fwhm:.2f}/g_0",
            0.5 < -gr[-3] / gr[3] < 3.0 and 1.5 < fwhm < 6.0, kind="NUM ", note="a symmetric pulse X ~ sech^2(g_0 t/2) has FWHM 3.53/g_0")
    ck.num("eqn:dotS-on-dotM=0: dot S of the master run at the instant dot M = 0", Sd, Sd_pr, rtol=0.08,
           note=f"negative, as stated; first neglected: admixtures O(r), r = {cfg['I_r']}; and E_nlm = mu in the widths")
    ck.num("peak of X(t): master against the single-state flow", r.X[ip], red.X[ipr], rtol=0.15, note=f"r = {cfg['I_r']}")
    tab.add("dot S at dot M = 0", "unlocked, retrograde growth", Sd, Sd_pr, "eqn:dotS-on-dotM=0")
    tab.add("decay rate / growth rate", "unlocked, retrograde growth", -gr[-3] / gr[3], 1.0, "same timescale")
    # prograde
    r = R["grow-pro"]
    ip = int(np.argmax(r.X))
    thr_end = r.ex["athr"][-1]
    sin_end = math.sqrt(max(1 - r.cos_beta_mean[-1] ** 2, 0.0))
    un, red = reduced_unlocked(r, sp)
    print(f"   prograde, q = 1 (a = {r.ts['a_over_rc']:.1f} r_c): X: {r.X[0]:.1e} -> max {r.X[ip]:.4e} -> end {r.X[-1]:.4e} (reduced: {red.X[-1]:.4e}); "
          f"sin(beta): {math.sin(r.par['beta0']):.3f} -> {sin_end:.1e}; atilde: {r.atilde[0]:.4f} -> {r.atilde[-1]:.4f} (|211> threshold {thr_end:.4f})")
    stays = r.X[-1] > 0.99 * r.X[ip] and sin_end < 1e-2 and abs(r.atilde[-1] - thr_end) < 3e-3
    ck.num("prograde cloud started above mbar Omega_+ = E: final X of the master run = single-state flow of Sec. 4.2", r.X[-1], red.X[-1],
           rtol=0.02)
    ck.true("prograde cloud started above mbar Omega_+ = E: it grows, aligns and saturates on the |211> threshold (no decay)",
            stays and r.X[ip] > 50 * r.X[0], kind="NUM ",
            note=f"X_max/X_0 = {r.X[ip] / r.X[0]:.0f}, X_end/X_max = {r.X[-1] / r.X[ip]:.4f}, sin(beta) -> {sin_end:.0e}, "
                 f"atilde - threshold = {r.atilde[-1] - thr_end:+.1e}")
    ck.true("... and so does the single-state flow of Sec. 4.2 for the same parameters", red.X[-1] > 0.99 * np.max(red.X),
            kind="NUM ", note=f"reduced flow: X_end/X_max = {red.X[-1] / np.max(red.X):.4f}")
    rr = R["grow-retro"]
    ck.note("Sec. 4.2 'the growth of an unlocked cloud must be followed by a decay on the same timescale'",
            f"holds for the retrograde cloud with S_c < L_* < S + S_c above (X_max/X_0 = {np.max(rr.X) / rr.X[0]:.0f}, then "
            f"X_end/X_max = {rr.X[-1] / np.max(rr.X):.0e}; decay rate/growth rate = {-gr[-3] / gr[3]:.2f}), not in general: the "
            f"prograde cloud (q = 1, beta_0 = {math.degrees(r.par['beta0']):.0f} deg, atilde_0 = {cfg['I_dat']} above the "
            f"effective threshold mbar Omega_+ = E) "
            f"grows by a factor {r.X[ip] / r.X[0]:.0f}, aligns and saturates on the |211> threshold, X_end/X_max = "
            f"{r.X[-1] / r.X[ip]:.4f}, in the master equations and in the single-state flow of Sec. 4.2 alike. "
            "eqn:dotS-on-dotM=0 excludes a stationary state at beta different from 0 and pi; a decay follows only when beta "
            "moves away from (anti-)alignment (m' < 0, S_c < L_* < S + S_c). The obliquity changes faster than the spin "
            "(d ln beta/d ln S ~ 1/sin^2 beta), so 'the change in beta' (Sec. 4.2) cannot be neglected")
    tab.add("X_end / X_max", "unlocked, prograde growth", r.X[-1] / r.X[ip], None, "no decay: alignment + saturation")


# ============================================================================
# J. Sec. 5.1: higher-n states; parity selection rule
# ============================================================================
def section_J(ck, R, sp, args, cfg, tab):
    print("\n--- J. Sec. 5.1: states with n = 3; parity ---")
    for kind, tmax, unit in (("locked", cfg["J_tL"], "T_lt"), ("unlocked", cfg["J_tU"], "T_abs")):
        a, b = R[f"n2-{kind}"], R[f"n3-{kind}"]
        n = min(len(a.t), len(b.t))
        dXa, dXb = a.X[0] - a.X[n - 1], b.X[0] - b.X[n - 1]
        cba, cbb = (a.cos_beta_mean[1:n], b.cos_beta_mean[1:n]) if kind == "unlocked" else (a.cb[:n], b.cb[:n])
        st = b.par["states"]
        i3 = [i for i, s_ in enumerate(st) if s_[0] == 3]
        pop3 = np.max(np.sum(np.abs(b.c_bh[:, i3]) ** 2, axis=1) / np.sum(np.abs(b.c_bh) ** 2, axis=1))
        which = sorted({s_[:2] for i, s_ in enumerate(st) if s_[0] == 3 and np.max(np.abs(b.c_bh[:, i])) > 0})
        dS = np.max(np.abs(a.S[:n] - b.S[:n])) / a.par["S0"]
        print(f"   {kind}: {tmax:g} {unit}; Delta X = {dXa:.6e} (n <= 2), {dXb:.6e} (n <= 3): relative change {dXb / dXa - 1:+.2e}; "
              f"max |Delta cos beta| = {np.max(np.abs(cba - cbb)):.1e}; max |Delta S|/S_0 = {dS:.1e}; populated n = 3 multiplets {which}, "
              f"max population {pop3:.1e}; steps {a.info['n_steps']} -> {b.info['n_steps']}"
              + (f"; frequencies of {sorted({s_[:2] for s_ in b.par['fallback']})} from eqn:E_nlm, eqn:Gamma_nlm" if b.par["fallback"] else ""))
        ck.true(f"Sec. 5.1 'the inclusion of higher-n states does not appreciably change the results' ({kind} run): Delta X changes by "
                f"{(dXb / dXa - 1) * 100:+.3f}%, cos(beta) by <= {np.max(np.abs(cba - cbb)):.1e}", abs(dXb / dXa - 1) < 5e-3
                and np.max(np.abs(cba - cbb)) < 2e-3, kind="NUM ", note=f"population of n = 3 states <= {pop3:.1e}")
        ck.true(f"Sec. 5.1 '... but it massively slows down the integration' ({kind} run): {b.info['n_steps'] / a.info['n_steps']:.0f} times more steps",
                b.info["n_steps"] > 3 * a.info["n_steps"], kind="NUM ")
        ck.true(f"only |3 1 m> is coupled to the |2 1 m> triplet by the quadrupole ({kind} run)", which == [(3, 1)], kind="NUM ")
        tab.add("Delta X (n<=3) / Delta X (n<=2)", f"{kind}, {tmax:g} {unit}", dXb, dXa, "Sec. 5.1")
        if pop3 > 1e-2:
            ck.note(f"Sec. 5.1, higher-n states in the {kind} run (alpha_0 = 0.2, a = {b.ts['a_over_rc']:.1f} r_c)",
                    f"the |3 1 m> admixture reaches {pop3 * 100:.1f}% of the cloud (tidal coupling/Bohr splitting ~ alpha^4 T_lt/T_tidal is "
                    f"not small at alpha = 0.2), yet X, S and cos(beta) change by only {abs(dXb / dXa - 1):.0e}, {dS:.0e}, "
                    f"{np.max(np.abs(cba - cbb)):.0e}: the dressed state has nearly the same widths")
    for kind in ("locked", "unlocked"):
        r = R[f"parity-{kind}"]
        st = r.par["states"]
        i0 = [st.index((1, 0, 0)), st.index((2, 0, 0))]
        mx = float(np.max(np.abs(r.c_bh[:, i0])))
        ck.true(f"Sec. 5.1 parity selection rule ({kind} run, all five n <= 2 states integrated): |100>, |200> stay exactly empty",
                mx == 0.0, kind="NUM ", note=f"max |c| = {mx:.1e} over {r.info['n_steps']} steps")
    bs = al.Basis(2)
    rng = np.random.default_rng(1)
    mx = 0.0
    for _ in range(5):
        u = rng.normal(size=3)
        V = bs.tidal_matrix(u / np.linalg.norm(u))
        l0 = [i for i, s_ in enumerate(bs.states) if s_[1] == 0]
        l1 = [i for i, s_ in enumerate(bs.states) if s_[1] == 1]
        mx = max(mx, float(np.max(np.abs(V[np.ix_(l0, l1)]))))
    ck.true("the quadrupole eqn:Vbar-quad has no matrix element between l = 0 and l = 1 states (any orbital axis)", mx < 1e-14, kind="NUM ",
            note=f"max |element| = {mx:.1e}")


# ============================================================================
# K. mutation tests: the comparisons above reject altered formulae
# ============================================================================
def section_K(ck, R, sp, args, cfg, tab):
    print("\n--- K. mutation tests (altered formulae must be rejected by the tolerances used above) ---")
    tolD = 0.015 if args.fast else 0.007
    k = 10
    eps = cfg["A_eps"]
    ra, rb = R[f"pop-{eps[-2]}"], R[f"pop-{eps[-1]}"]

    def lim_pop(mut):
        out = []
        for r in (ra, rb):
            p1 = -r.eps * r.C1 * r.sb * r.cb / (1.0 + mut(r))
            out.append((r.r1[k] / p1[k]).real)
        return richardson(*out)
    v = lim_pop(lambda r: 0.0 * r.sigma)
    ck.true(f"eqn:locked-populations without the S_c/S term: limit eps -> 0 of master/printed = {v:.3f}", abs(v - 1) > 10 * 2.5e-3, kind="NUM ")
    v = lim_pop(lambda r: 1.0 / r.sigma)
    ck.true(f"eqn:locked-populations with S/S_c in place of S_c/S: limit = {v:.3f}", abs(v - 1) > 10 * 2.5e-3, kind="NUM ")
    out = [r.tau[k, 1] / (r.tau_y_simple()[k] / SQ2) for r in (ra, rb)]
    ck.true(f"eqn:tau_y_simple with C_1 -> C_1/sqrt(2): limit = {richardson(*out):.3f}", abs(richardson(*out) - 1) > 10 * 2.5e-3, kind="NUM ")
    # timescales
    tag = "mid"
    br, B0, geo, el = cfg["D"][tag]
    runs = [R[f"ts-{tag}-{e}"] for e in el]
    m = [near_alignment_rates(r, br) for r in runs]

    def lim_T(fun):
        return richardson(*[-x["rate_beta"] * fun(r, x["im"]) for r, x in zip(runs, m)])
    v = lim_T(lambda r, i: r.T_align_locked(-1)[i])
    ck.true(f"eqn:T_align with B -> -B at B = 0.5: limit of rate x T_align = {v:.3f}", abs(v - 1) > 10 * tolD, kind="NUM ")
    v = lim_T(lambda r, i: r.T_depl_locked(+1)[i])
    ck.true(f"eqn:T_align without the factor (1 + S/S_c)/(1 + B): limit = {v:.3f}", abs(v - 1) > 10 * tolD, kind="NUM ")
    v = lim_T(lambda r, i: 2.0 * r.T_align_locked(+1)[i])
    ck.true(f"eqn:T_align with m_a/(2 C_1^2) -> m_a/C_1^2: limit = {v:.3f}", abs(v - 1) > 10 * tolD, kind="NUM ")
    v = richardson(*[x["phidot"] / (r.J[x["im"]] * (r.gdS - SQ2 * r.C1 / r.T_tidal[x["im"]] * r.cb[x["im"]]
                                                   / ((1.0 + r.sigma[x["im"]]) * r.L))) for r, x in zip(runs, m)])
    ck.true(f"eqn:dotphi-locked with (1 + S_c/S) in place of (1 + S/S_c): limit of measured/printed = {v:.3f}", abs(v - 1) > 10 * tolD, kind="NUM ")
    v = richardson(*[-x["rate_X"] * x["T_depl"] for x in m])
    ck.true(f"depletion near alignment without kappa (1+X): limit of -(dX/dt) T_depl/(X sin^2 b) = {v:.3f}", abs(v - 1) > 10 * 1.5 * tolD,
            kind="NUM ")
    # unlocked
    tolH = 0.03 if args.fast else 0.015
    rs = cfg["H_r"]
    sg, b0, key, val, nT, win = cfg["H_cases"]["d"]
    runs = [R[f"ut-d-{r_}"] for r_ in rs]
    m = [unlocked_rates(r, sg, win) for r in runs]

    def Ta_wrong(r, i, sgn):
        Sc = r.Sc[i]
        return r.T_abs[i] / (Sc / r.S[i] + sgn * Sc / (r.L + sgn * Sc))
    v = richardson(*[-x["rate"] * Ta_wrong(r, x["im"], +1) for r, x in zip(runs, m)])
    ck.true(f"eqn:Talign-unlocked with sgn(m') = +1 for an m' = -1 cloud: limit of rate x T_align = {v:.3f}", abs(v - 1) > 10 * tolH, kind="NUM ")
    sg, b0, key, val, nT, win = cfg["H_cases"]["b"]
    runs = [R[f"ut-b-{r_}"] for r_ in rs]
    m = [unlocked_rates(r, sg, win) for r in runs]
    v = richardson(*[-x["rate"] * r.T_abs[x["im"]] / (r.Sc[x["im"]] / r.S[x["im"]]) for r, x in zip(runs, m)])
    ck.true(f"eqn:Talign-unlocked without the orbital term S_c/(L_* + S_c) at S_c = 5 L_*: limit = {v:.3f}", abs(v - 1) > 10 * tolH, kind="NUM ")
    # reduced flow without the threshold-drift factor kappa
    e = min(cfg["C_eps"])
    if f"flow-A-{e}" in R:
        r = R[f"flow-A-{e}"]

        class NoKappa(LockedHF):
            def kappa(self, X):
                return 1.0 + 0.0 * np.asarray(X, dtype=float)
        lk, red = reduced_locked(r, sp, LockedHF)
        lk2, red2 = reduced_locked(r, sp, NoKappa)
        n1, n2 = len(red.t), len(red2.t)
        d1 = np.max(np.abs(r.X[:n1] - red.X)) / lk.X0
        d2 = np.max(np.abs(r.X[:n2] - red2.X)) / lk.X0
        ck.true(f"reduced flow without the factor of eqn:kappa in eqn:dotX-reduced: max |X - X_red|/X_0 = {d2:.3f} at eps = {e} "
                f"against {d1:.3f}", d2 > 2.0 * d1, kind="NUM ")


# ============================================================================
# main
# ============================================================================
SECTIONS = {}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fast", action="store_true", help="smoke subset (about a minute on 5 processes): fewer and cheaper integrations")
    ap.add_argument("--spectrum", choices=("leaver", "detweiler"), default="leaver")
    ap.add_argument("--jobs", type=int, default=5, help="number of worker processes (default 5)")
    ap.add_argument("--only", default="ABCDEFGHIJK", help="sections to run, e.g. --only ACD")
    ap.add_argument("--cache", default=None, help="directory in which the integrations are cached (development aid)")
    args = ap.parse_args(argv)
    args.only = [c for c in args.only.upper() if c in "ABCDEFGHIJK"]
    if args.cache is not None:
        os.makedirs(args.cache, exist_ok=True)
    t0 = time.time()
    sp = get_spectrum(args.spectrum)
    ck = Checker(f"Dynamics of Secs. 3-4 against the master equations  [spectrum: {args.spectrum}"
                 f"{', fast subset' if args.fast else ''}; numba: {HAVE_NUMBA}]")
    if not HAVE_NUMBA:
        print("WARNING: numba is not available; the integrations of this script are impractically slow without it.")
    specs, cfg = make_specs(args, sp)
    print(f"running {len(specs)} integrations of the master equations on {args.jobs} processes ...", flush=True)
    R = run_jobs(specs, max(1, args.jobs), args.cache)
    if R:
        bad = [r.name for r in R.values() if r.info["status"] not in (0, 2, 3)]
        ck.true("all integrations ended normally (t_max, alignment or exhaustion)", not bad, kind="NUM ", note=", ".join(bad))
        consM = max(r.info["conservation"]["M_tot"] for r in R.values())
        consJ = max(r.info["conservation"]["J"] for r in R.values())
        ck.true(f"conservation over all runs, monitored at every step: |d(M+M_c)|/(M+M_c) <= {consM:.1e}, |dJ|/J <= {consJ:.1e}",
                consM < 1e-7 and consJ < 1e-6, kind="NUM ")
    tab = Table()
    for c in args.only:
        if c in SECTIONS:
            SECTIONS[c](ck, R, sp, args, cfg, tab)
    print()
    tab.show()
    print(f"total wall time {time.time() - t0:.0f} s; CPU time of the integrations "
          f"{sum(r.info['cpu_time'] for r in R.values()):.0f} s")
    return ck.summary()


SECTIONS.update({"A": section_A, "B": section_B, "C": section_C, "D": section_D, "E": section_E, "F": section_F,
                 "G": section_G, "H": section_H, "I": section_I, "J": section_J, "K": section_K})

if __name__ == "__main__":
    raise SystemExit(main())
