#!/usr/bin/env python3
r"""Numerical verification of the orbit-flip growth rate, eqn:T_flip.

The linear analysis of ``linear_stability.py`` is compared with *direct
integrations of the master equations* (``gravatom.master``, gauge-free
``frame="inertial"`` formulation), in five parts:

A. **Seeded runs near the anti-aligned equilibrium** (``S_hat = -L_hat_*``,
   cloud ``|n l l>``, BH on its threshold).  The orbit is tilted by a small
   angle; the complex relative tilts ``u`` (cloud--BH) and ``w`` (cloud--orbit)
   are measured in fixed axes, the two eigenmodes are separated with a
   two-channel linear fit (no input from the theory), and their growth rates
   and frequencies are compared with the eigenvalues of the 2x2 matrix and
   with eqn:T_flip, over a scan in ``S_c/L_*`` (both sides of 1), ``alpha``,
   ``T_tidal/T_lt``, ``S/S_c``, with and without geodetic precession, with
   the analytic and the Leaver spectrum, and for ``|322>``.
B. **The neighbourhood of ``S_c = L_*``**, where eqn:T_flip diverges: the true
   rate is finite, and for ``1/T_lt > gamma_dS S`` it is a conservative
   resonance much faster than absorption.
C. **The other collinear states**: the aligned state and the ``L_* - J``
   anti-aligned branch are stable.
D. **Away from anti-alignment**: on the single-state solution at obliquity
   ``beta`` the nutation grows at ``[Gamma'_{-l} - Gamma'_{-l+1}](beta)
   L_*/(S_c - L_*)`` to leading order in ``T_tidal/T_lt``; the scaling of the
   remainder is measured.
E. **The paper's two orbit-flip runs** (Table 1, Fig. 5): the amplitude of
   the cloud--orbit nutation is extracted along the runs and its growth is
   compared with ``exp(int dt/T_flip)`` evaluated with the instantaneous
   ``S_c`` and ``T_abs``.

Usage::

    python growth_rate_check.py              # everything (A-D: ~2 min; E: cached, else ~6 min)
    python growth_rate_check.py --fast       # reduced scan, no paper runs (~30 s)
    python growth_rate_check.py --parts AE   # selected parts
    python growth_rate_check.py --recompute  # ignore the cache of part E
    python growth_rate_check.py -j 4         # worker processes (default 3, at most 4)

A complete run writes ``results.json``, the tables of the note
(``results_tables.tex``) and the figure ``flip_runs.pdf``/``.png`` to
``output/`` (partial runs write ``output/results_partial.json``); the raw
runs of part E are cached there too.  With ``--update-note`` a complete run
refreshes instead the copies next to this file, from which the note is built.
Exit code 0 iff every comparison is within its stated tolerance.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, os.path.join(REPO, "symbolic"), REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import linear_stability as ls  # noqa: E402
from gravatom.algebra import ms  # noqa: E402
from gravatom.master import HAVE_NUMBA, MasterSystem, table_system, time_grid  # noqa: E402
from gravatom.spectrum import Detweiler  # noqa: E402

OUT = os.path.join(HERE, "output")


# =============================================================================
# observables
# =============================================================================
def cloud_spin(sol, system):
    """``S_c = (M_c0/mu) <psi|L|psi>`` on the fixed axes (eqn:cloud-observables)."""
    f = system.Mc0 / system.mu
    psi = sol.psi
    return f * np.real(np.einsum("ta,iab,tb->ti", psi.conj(), system.basis.L, psi))


def _unit(v):
    return v / np.linalg.norm(v, axis=1)[:, None]


def tilt_signals(sol, system, eta=-1):
    """Complex tilts on the fixed axes of an inertial run started from the BH frame.

    ``s, sigma, lam`` are ``v_x + i v_y`` of the unit vectors ``S_hat``,
    ``S_c_hat``, ``L_hat_*`` (the fixed ``z`` axis is the initial spin);
    ``u = sigma - s``, ``w = sigma - eta lam``.
    """
    Sc = cloud_spin(sol, system)
    c = lambda v: _unit(v)[:, 0] + 1j * _unit(v)[:, 1]
    s, sig, lam = c(sol.S_vec), c(Sc), c(sol.L_vec)
    return {"s": s, "sigma": sig, "lam": lam, "u": sig - s, "w": sig - eta * lam}


# =============================================================================
# A.  seeded runs: two-channel modal fit
# =============================================================================
def modal_fit(t, U, W, burst_len):
    """Separate the two eigenmodes of a two-channel linear signal.

    The samples come in bursts of ``burst_len`` uniformly spaced times.  A
    single 2x2 propagator ``Phi`` with ``X(t + dt) = Phi X(t)``,
    ``X = (u, w)``, is fitted by least squares to all consecutive pairs inside
    the bursts; its eigenvalues give the frequencies, its left eigenvectors
    project every sample on the two modes, and the growth rates follow from a
    linear fit of ``ln|A_j(t)|`` over the whole run (long baseline).

    Returns a list of two dicts (``p`` complex eigenvalue, ``rate_dmd``,
    ``scatter`` rms residual of ``ln|A|`` about the straight line, ``amp0``).
    """
    X = np.vstack([U, W])
    n = X.shape[1]
    idx = np.arange(n)
    pair = (idx % burst_len) != burst_len - 1
    pair[-1] = False
    i0 = idx[pair]
    dt = t[i0[0] + 1] - t[i0[0]]
    X0, X1 = X[:, i0], X[:, i0 + 1]
    Phi = (X1 @ X0.conj().T) @ np.linalg.inv(X0 @ X0.conj().T)
    z, V = np.linalg.eig(Phi)
    Linv = np.linalg.inv(V)                 # rows: left eigenvectors
    A = Linv @ X                            # modal amplitudes at all samples
    out = []
    for j in range(2):
        lnA = np.log(np.abs(A[j]))
        co = np.polyfit(t, lnA, 1)
        out.append({"p": complex(co[0], np.angle(z[j]) / dt), "rate_dmd": math.log(abs(z[j])) / dt,
                    "scatter": float(np.sqrt(np.mean((lnA - np.polyval(co, t)) ** 2))),
                    "amp0": float(np.exp(co[1])), "efolds": float(co[0] * (t[-1] - t[0]))})
    return out


def build_system(alpha0, X0, r, Tlt_over_Ttidal, spectrum=None, geodetic=True, nl=(2, 1), eta=-1, theta0=0.0):
    """System with ``S_c/L_* = r`` and ``T_lt/T_tidal`` given, tilted by ``theta0`` from the collinear state."""
    n, l = nl
    spectrum = Detweiler() if spectrum is None else spectrum
    basis = [(n, l, m) for m in ms(l)]
    sy0 = MasterSystem.from_ratios(alpha0, X0, float(eta), Tlt_over_Ttidal, Sc0_over_Lstar=r, spectrum=spectrum,
                                   basis=basis, dominant=(n, l, l), geodetic=geodetic)
    beta0 = (math.pi - theta0) if eta < 0 else theta0
    return MasterSystem(alpha0, X0, sy0.q, sy0.a_orb, beta0=beta0, spectrum=spectrum, basis=basis,
                        dominant=(n, l, l), atilde0=sy0.atilde0, geodetic=geodetic)


def seeded_run(case):
    """One seeded run (a dict of parameters; see :func:`scan_cases`).  Returns a result dict."""
    spectrum = _spectrum(case.get("spectrum", "detweiler"), case.get("nl", (2, 1)))
    eta = case.get("eta", -1)
    theta0 = case.get("theta0", 1e-3)
    sy = build_system(case["alpha0"], case["X0"], case["r"], case["ratio"], spectrum, case.get("geodetic", True),
                      case.get("nl", (2, 1)), eta, theta0)
    par = ls.parameters(sy, 1.0, sy.S0, sy.X0)
    md = ls.modes(par, eta)
    pf, ps = md["p_fast"], md["p_slow"]
    # sampling: bursts resolving the fastest frequency, spread over the slowest e-folding time
    w_max = max(abs(pf.imag), abs(ps.imag))
    rate_max = max(abs(pf.real), abs(ps.real))
    T_meas = case.get("efolds", 1.5) / rate_max
    B, K = 48, case.get("bursts", 40)
    dt = 2 * math.pi / (8.0 * w_max)
    if K * B * dt > T_meas:                 # fast instabilities / slow frequencies: one contiguous record
        B = max(96, int(math.ceil(T_meas / dt)))
        dt = T_meas / B
        K = 1
    starts = np.linspace(0.0, T_meas - B * dt, K)
    t_eval = (starts[:, None] + dt * (1 + np.arange(B))[None, :]).ravel()
    c0 = np.zeros(sy.N, dtype=complex)
    c0[sy.ia] = 1.0                         # cloud along the BH spin; the orbit is tilted by theta0
    t0 = time.time()
    sol = sy.integrate(c0, t_eval[-1], frame="inertial", t_eval=t_eval, rtol=case.get("rtol", 1e-11))
    sig = tilt_signals(sol, sy, eta)
    sl = slice(1, None)                     # drop t = 0 (not part of a burst)
    fit = modal_fit(sol.t[sl], sig["u"][sl], sig["w"][sl], B)
    # match the fitted modes to the predicted ones by frequency
    j_f = int(np.argmin([abs(m["p"].imag - pf.imag) for m in fit]))
    mf, msl = fit[j_f], fit[1 - j_f]
    T_abs = par["T_abs"]
    res = dict(case)
    res.update({
        "q": sy.q, "a_orb": sy.a_orb, "S_over_Sc": 1.0 / par["rho"], "r": par["r"], "T_abs": T_abs,
        "Tlt_over_Tabs": par["T_lt"] / T_abs, "wtilde_over_wlt": 1.0 - par["g"] * par["S"] * par["T_lt"],
        "fast_meas": [mf["p"].real * T_abs, mf["p"].imag * T_abs],
        "fast_lin": [pf.real * T_abs, pf.imag * T_abs],
        "slow_meas": [msl["p"].real * T_abs, msl["p"].imag * T_abs],
        "slow_lin": [ps.real * T_abs, ps.imag * T_abs],
        "T_flip_rate": T_abs / ls.T_flip_paper(par["Sc"], par["Ls"], T_abs) if eta < 0 else float("nan"),
        "delta": ls.T_flip_correction(par["S"], par["Sc"], par["Ls"], par["T_lt"], par["OmT"], par["g"])
        if eta < 0 else float("nan"),
        "T_align_rate": -T_abs / ls.T_align_paper(par["S"], par["Sc"], par["Ls"], T_abs, eta),
        "band": ls.resonance_band(par) if eta < 0 else None,
        "scatter": [mf["scatter"], msl["scatter"]], "efolds": [mf["efolds"], msl["efolds"]],
        "n_steps": int(sol.info["n_steps"]), "wall": time.time() - t0,
        "conservation_J": sol.conservation["J"], "status": sol.info["message"],
    })
    res.pop("spectrum_obj", None)
    return res


_SPEC_CACHE = {}


class WidthScaledDetweiler(Detweiler):
    """eqn:E_nlm and eqn:Gamma_nlm with all widths multiplied by a constant factor.

    A controlled model spectrum (same threshold and splittings): it shortens
    ``T_abs/T_lt`` -- about ``10^6`` for ``|322>`` at ``alpha = 0.3`` -- so that
    an e-folding time can be integrated; the linear analysis holds for any
    spectrum.
    """

    def __init__(self, factor):
        super().__init__()
        self.factor = float(factor)
        self.name = f"Detweiler, widths x {factor:g}"

    def Gamma(self, n, l, m, alpha, atilde):
        return self.factor * super().Gamma(n, l, m, alpha, atilde)


def _spectrum(name, nl=(2, 1)):
    if name == "detweiler":
        return Detweiler()
    if name.startswith("detweiler-x"):
        return WidthScaledDetweiler(float(name[len("detweiler-x"):]))
    key = (name, tuple(nl))
    if key not in _SPEC_CACHE:
        from gravatom.leaver import LeaverTable

        _SPEC_CACHE[key] = LeaverTable.load(tuple(nl))
    return _SPEC_CACHE[key]


def scan_cases(fast=False):
    """Parameter sets of part A (anti-aligned, ``L_* < S + S_c``)."""
    base = dict(alpha0=0.2, X0=0.05, ratio=5.0, geodetic=False, spectrum="detweiler")
    cases = []
    # (i) S_c/L_* on both sides of 1 (reference: no geodetic term)
    for r in ((0.5, 0.65, 1.5, 2.0, 3.0, 6.0) if not fast else (0.5, 2.0, 3.0)):
        cases.append(dict(base, r=r, label="S_c/L_*"))
    # (ii) T_tidal/T_lt
    for ratio in ((20.0, 80.0) if not fast else (20.0,)):
        cases.append(dict(base, r=2.0, ratio=ratio, label="T_tidal/T_lt"))
    # (iii) S/S_c (through X_0)
    for X0 in ((0.01, 0.15) if not fast else (0.01,)):
        cases.append(dict(base, r=2.0, X0=X0, label="S/S_c"))
    # (iv) alpha (T_lt/T_abs = alpha^3/4)
    for alpha0 in ((0.1, 0.3) if not fast else (0.3,)):
        cases.append(dict(base, r=2.0, alpha0=alpha0, X0=0.25 * alpha0, label="alpha"))
    # (v) geodetic precession on
    for r in ((2.0, 4.0) if not fast else (2.0,)):
        cases.append(dict(base, r=r, geodetic=True, label="geodetic"))
    if not fast:
        cases.append(dict(base, r=2.0, ratio=20.0, geodetic=True, label="geodetic"))
        # (vi) l = 2: |322> (widths x 2000, see WidthScaledDetweiler: T_abs/T_lt = 6e2 instead of 1.2e6)
        cases.append(dict(alpha0=0.3, X0=0.04, r=2.0, ratio=5.0, geodetic=False, spectrum="detweiler-x2000",
                          nl=(3, 2), label="|322>"))
        cases.append(dict(alpha0=0.3, X0=0.04, r=0.6, ratio=5.0, geodetic=True, spectrum="detweiler-x2000",
                          nl=(3, 2), label="|322>"))
        # (vii) Leaver spectrum; the paper's unlocked parameters (alpha_0 = 0.08, T_tidal/T_lt = 0.2, geodetic on)
        cases.append(dict(alpha0=0.2, X0=0.05, r=2.0, ratio=5.0, geodetic=False, spectrum="leaver", label="Leaver"))
        cases.append(dict(alpha0=0.08, X0=0.0094, r=3.2, ratio=5.0, geodetic=True, spectrum="leaver",
                          label="paper-like", efolds=0.6, bursts=30))
        cases.append(dict(alpha0=0.08, X0=0.0049, r=1.68, ratio=5.0, geodetic=True, spectrum="leaver",
                          label="paper-like", efolds=0.6, bursts=30))
    return cases


def band_cases(fast=False):
    """Part B: around ``S_c = L_*`` (anti-aligned)."""
    base = dict(alpha0=0.2, X0=0.05, ratio=5.0, spectrum="detweiler", label="S_c ~ L_*", efolds=3.0, theta0=2e-4)
    rs = (0.70, 0.75, 0.9, 1.0, 1.05, 1.2, 1.3, 1.36) if not fast else (1.0,)
    return [dict(base, r=r, geodetic=False) for r in rs] + ([dict(base, r=1.0, geodetic=True, efolds=1.5)]
                                                            if not fast else [])


def stable_cases(fast=False):
    """Part C: aligned state and the ``L_* - J`` branch (``L_* > S + S_c``)."""
    base = dict(alpha0=0.2, X0=0.05, ratio=5.0, geodetic=False, spectrum="detweiler")
    cases = [dict(base, r=2.0, eta=+1, label="aligned"), dict(base, r=0.15, label="L_*-J branch")]
    if not fast:
        cases += [dict(base, r=0.5, eta=+1, label="aligned"), dict(base, r=0.15, geodetic=True, label="L_*-J branch"),
                  dict(base, r=2.0, eta=+1, geodetic=True, label="aligned")]
    return cases


# =============================================================================
# D/E.  nutation amplitude along a run far from the equilibrium
# =============================================================================
def nutation_fit(t, w, deg=3):
    """Fit ``w(t) = poly_deg(t) + W_f e^{i Om t} + W_- e^{-i Om t}`` on a short window.

    The polynomial carries the slowly varying cloud--orbit offset of the
    single-state solution, ``W_f`` the nutation.  ``Om`` is found by a
    one-dimensional search started from the peak of the periodogram.
    Returns ``(|W_f|, Om, |poly(centre)|, rms residual, |W_-|)``.
    """
    x = t - t.mean()
    xs = x / x[-1]
    P = np.column_stack([xs**k for k in range(deg + 1)])

    def solve(Om):
        A = np.column_stack([P, np.exp(1j * Om * x), np.exp(-1j * Om * x)])
        co, *_ = np.linalg.lstsq(A, w, rcond=None)
        return co, float(np.linalg.norm(w - A @ co) / math.sqrt(len(x)))

    co0, *_ = np.linalg.lstsq(P, w, rcond=None)
    dt = x[1] - x[0]
    nfft = 16 * len(x)
    spec = np.abs(np.fft.fft((w - P @ co0) * np.hanning(len(x)), nfft))
    Om0 = 2 * np.pi * np.fft.fftfreq(nfft, dt)[int(np.argmax(spec))]
    dOm = 2 * np.pi / (len(x) * dt)
    best = minimize_scalar(lambda Om: solve(Om)[1], bounds=(Om0 - 0.5 * dOm, Om0 + 0.5 * dOm), method="bounded",
                           options={"xatol": 1e-10 * dOm})
    co, rms = solve(best.x)
    return abs(co[deg + 1]), float(best.x), abs(co[0]), rms, abs(co[deg + 2])


def window_grid(P0, t_starts, nper=12, nsamp=16):
    """Sampling windows of ``nper`` nutation periods ``P0`` (``nsamp`` samples per period) starting at ``t_starts``."""
    n = nper * nsamp
    return (np.asarray(t_starts, dtype=float)[:, None] + (P0 / nsamp) * (1 + np.arange(n))[None, :]), n


def locate_windows(t, tw):
    """Indices in ``t`` of the samples of each window of ``tw`` (windows not fully stored are dropped)."""
    rows = []
    for row in tw:
        idx = np.searchsorted(t, row * (1 - 1e-13))
        if idx[-1] < len(t) and np.allclose(t[idx], row, rtol=1e-10, atol=0.0):
            rows.append(idx)
    return np.array(rows)


def analyse_windows(data, system_params, spectrum, l=1):
    """Nutation amplitude and predicted instantaneous rates in every sampling window of a run.

    ``data`` holds ``t, psi, S_vec, L_vec, M, S, X`` (fixed axes) and
    ``windows`` (one row of sample indices per window).  Returns a dict of arrays, one entry
    per window: time, ``|W_f|``, nutation frequency, slow offset, residual,
    ``cos beta``, ``S_c/L_*``, distance from the threshold, and the rates

    ``rate_paper``  ``1/T_flip`` of eqn:T_flip with the instantaneous ``S_c``
                    and ``T_abs = 1/|Gamma_b1|`` on the threshold at the
                    instantaneous ``alpha`` (eqn:T_abs);
    ``rate_beta``   leading order at obliquity ``beta`` with the actual
                    widths, ``linear_stability.flip_rate_general_beta``;
    ``delta``       first relative correction (``T_flip_correction``);
    ``rate_lin``, ``Omega_lin``  real and imaginary part of the nutation
                    eigenvalue of the 2x2 matrix (``linear_stability.modes``)
                    for the instantaneous ``S, S_c``, widths and splittings.
    """
    from gravatom.algebra import Basis, tidal_coefficients

    mu, Mc0, Ls, g = (system_params[k] for k in ("mu", "Mc0", "L_star", "gamma_dS"))
    n_dom = system_params.get("n", 2)
    basis = Basis([tuple(s) for s in system_params["states"]])
    C = tidal_coefficients(n_dom, l)[0]
    psi = data["psi"]
    Sc = (Mc0 / mu) * np.real(np.einsum("ta,iab,tb->ti", psi.conj(), basis.L, psi))
    Scn = np.linalg.norm(Sc, axis=1)
    sc, lh, sh = _unit(Sc), _unit(data["L_vec"]), _unit(data["S_vec"])
    rows = []
    for sel in data["windows"]:
        tt = data["t"][sel]
        cosb = float(np.mean(np.sum(sh[sel] * lh[sel], axis=1)))
        eta = -1.0 if cosb < 0 else 1.0
        # the cloud is nearly along eta L_hat_*: mean axis, and two fixed axes orthogonal to it
        nbar = (sc[sel] + eta * lh[sel]).mean(axis=0)
        nbar /= np.linalg.norm(nbar)
        e1 = np.cross(nbar, [0.3, 0.5, 0.8])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(nbar, e1)
        d = sc[sel] - eta * lh[sel]            # S_c_hat - eta L_hat_*: the cloud--orbit tilt vector
        w = d @ e1 + 1j * (d @ e2)
        Wf, Om, Ws, rms, Wm = nutation_fit(tt, w)
        M, S, X = (float(np.mean(data[k][sel])) for k in ("M", "S", "X"))
        al, at = mu * M, S / M**2
        Gam = [float(spectrum.Gamma(n_dom, l, m, al, at)) / M for m in ms(l)]
        Scm = float(Scn[sel].mean())
        ath = spectrum.threshold(n_dom, l, l, al)
        T_abs_th = M / abs(float(spectrum.Gamma(n_dom, l, l - 1, al, ath)))          # eqn:T_abs
        wlt = float(spectrum.dE(n_dom, l, l, l - 1, al, at)) / M
        Ttid = al**3 * system_params["a_orb"] ** 3 / (system_params["M_star"] * M)   # eqn:T_tidal (e = 0)
        OmT = (2 * l - 1) * C / Ttid
        # eigenvalue of the 2x2 matrix of the linear analysis at the instantaneous state (valid at sin(beta) -> 0)
        par = {"S": S, "Sc": Scm, "Ls": Ls, "g": g, "wlt": wlt, "Ga": Gam[0], "Gb": Gam[1], "OmT": OmT,
               "r": Scm / Ls, "rho": Scm / S}
        p_lin = ls.modes(par, int(eta))["p_fast"]
        if eta < 0:
            rate_beta = ls.flip_rate_general_beta(l, math.acos(cosb), Gam, Scm, Ls)
            rate_paper = 1.0 / ls.T_flip_paper(Scm, Ls, T_abs_th)
            delta = ls.T_flip_correction(S, Scm, Ls, 1.0 / wlt, OmT, g)
        else:   # aligned side: the nutation is damped at (Gamma'_l - Gamma'_{l-1}) L_*/(S_c + L_*)
            Gp = ls.unlocked_widths(l, math.acos(cosb), Gam)
            rate_beta = -(Gp[0] - Gp[1]) * Ls / (Scm + Ls)
            rate_paper = float("nan")
            delta = 0.0
        rows.append((tt.mean(), Wf, Om, Ws, rms, Wm, cosb, Scm / Ls, at - ath, rate_paper, rate_beta, delta, X,
                     T_abs_th, abs(p_lin.imag), Scm / S, p_lin.real))
    R = np.array(rows)
    keys = ("t", "W_f", "Omega", "W_slow", "rms", "W_minus", "cos_beta", "r", "atilde_minus_threshold",
            "rate_paper", "rate_beta", "delta", "X", "T_abs", "Omega_lin", "rho", "rate_lin")
    return {k: R[:, i] for i, k in enumerate(keys)}


def _cumtrapz(y, x):
    return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])


# ---- E: the paper's runs -------------------------------------------------------------
PAPER_RUNS = {
    # name: (label, window starts up to [T_abs,0], number of windows, end of the linear stage [T_abs,0])
    "unlocked-flip-1": ("orbit flip #1", 19.0, 120, 13.3),
    "unlocked-flip-2": ("orbit flip #2", 5.0, 100, 3.0),
}


def paper_run(name, rtol=1e-10, recompute=False, verbose=True):
    """Integrate (or load) a paper's orbit-flip run with dense sampling windows.

    The runs of Table 1: ``alpha_0 = 0.08`` and the orbit shared by the unlocked
    runs, fixed by ``S_c,0 = 2 L_*`` and ``T_tidal,0 = 0.2 T_lt,0`` at ``X_0 =
    0.006`` (``table_system(name)``: ``q = 0.001735``, ``a/M_0 = 459.66``, which
    the table prints as 0.0017 and 460), Leaver spectrum, initial state
    ``|2 1 m'_0 = -1>`` (Sec. 5.1).
    """
    from gravatom.leaver import LeaverTable

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}_rtol{rtol:g}.npz")
    spec = LeaverTable.load()
    sy, c0 = table_system(name, spectrum=spec)
    ts = sy.timescales()
    Tabs0 = ts["T_abs"]
    r0 = ts["Sc0"] / ts["L_star"]
    P0 = 2 * math.pi * ts["T_tidal"] / (9.0 * (r0 - 1.0))        # initial nutation period 2 pi/(Omega_T (r-1))
    _, t_end, n_win, _ = PAPER_RUNS[name]
    starts = np.concatenate([[0.0], np.linspace(0.0, t_end * Tabs0, n_win + 1)[1:]])
    tw, nw = window_grid(P0, starts)
    t_eval = np.unique(np.concatenate([tw.ravel(), time_grid(100 * Tabs0, 400)]))
    params = {"mu": sy.mu, "Mc0": sy.Mc0, "L_star": sy.L_star, "gamma_dS": sy.gamma_dS, "a_orb": sy.a_orb,
              "M_star": sy.M_star, "q": sy.q, "states": [list(s) for s in sy.basis.states], "n": 2,
              "T_abs0": Tabs0, "T_lt0": ts["T_lt"], "T_tidal0": ts["T_tidal"], "S0": sy.S0, "Sc0": ts["Sc0"],
              "P0": P0, "alpha0": sy.alpha0, "X0": sy.X0, "cos_beta0": math.cos(sy.beta0)}
    if os.path.exists(path) and not recompute:
        with np.load(path, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files if k != "info"}
            info = json.loads(str(f["info"]))
    else:
        if not HAVE_NUMBA:
            raise RuntimeError("the orbit-flip runs need ~10^7-10^8 steps: numba is required (see gravatom.master)")
        if verbose:
            print(f"   integrating {name} (rtol = {rtol:g}; a few minutes) ...", flush=True)
        sol = sy.integrate(c0, 100 * Tabs0, frame="inertial", t_eval=t_eval, rtol=rtol, align_stop=1e-6)
        info = {"n_steps": int(sol.info["n_steps"]), "message": sol.info["message"], "cpu_time": sol.info["cpu_time"],
                "conservation": sol.conservation, "X_f": float(sol.X[-1]), "cos_beta_f": float(sol.cos_beta[-1])}
        data = {k: getattr(sol, k) for k in ("t", "psi", "S_vec", "L_vec", "M", "S", "X", "cos_beta", "cos_beta_min",
                                             "cos_beta_max")}
        np.savez_compressed(path, info=np.array(json.dumps(info)), **data)
    data["windows"] = locate_windows(data["t"], tw)
    return sy, params, data, info, spec


def analyse_paper_run(name, recompute=False):
    label, _, _, t_lin = PAPER_RUNS[name]
    sy, params, data, info, spec = paper_run(name, recompute=recompute)
    A = analyse_windows(data, params, spec)
    T0 = params["T_abs0"]
    t = A["t"] / T0
    lnW = np.log(A["W_f"])
    pre = A["cos_beta"] < 0
    k_flip = int(np.argmax(~pre)) if (~pre).any() else len(t)
    sl = slice(0, k_flip)
    I_paper = _cumtrapz(A["rate_paper"][sl], A["t"][sl])
    I_beta = _cumtrapz(A["rate_beta"][sl], A["t"][sl])
    I_corr = _cumtrapz((A["rate_beta"] * (1 + A["delta"]))[sl], A["t"][sl])
    k_lin = int(np.searchsorted(t[sl], t_lin, side="right")) - 1
    # local (finite-difference) rate near anti-alignment: where cos(beta) < -0.999 and the fit is clean
    near = np.nonzero((A["cos_beta"][sl] < -0.999) & (A["rms"][sl] < 1e-3 * A["W_f"][sl]))[0]
    near = near[(near > 0) & (near < k_flip - 1)]
    loc = {}
    if near.size:
        fd = (lnW[near + 1] - lnW[near - 1]) / (A["t"][near + 1] - A["t"][near - 1])
        loc = {"n": int(near.size), "t_range": [float(t[near[0]]), float(t[near[-1]])],
               "meas_over_paper": [float(np.min(fd / A["rate_paper"][near])), float(np.max(fd / A["rate_paper"][near]))],
               "meas_over_linear": [float(np.min(fd / A["rate_lin"][near])), float(np.max(fd / A["rate_lin"][near]))],
               "delta": [float(A["delta"][near].min()), float(A["delta"][near].max())],
               "omega_meas_over_lin": [float(np.min(A["Omega"][near] / A["Omega_lin"][near])),
                                       float(np.max(A["Omega"][near] / A["Omega_lin"][near]))]}
    res = {
        "name": name, "label": label, "q": params["q"], "a_orb": params["a_orb"], "X0": params["X0"],
        "cos_beta0": params["cos_beta0"], "Sc0_over_Lstar": params["Sc0"] / params["L_star"],
        "S0_over_Lstar": params["S0"] / params["L_star"], "Ttidal0_over_Tlt0": params["T_tidal0"] / params["T_lt0"],
        "gdS_S_Tlt": params["gamma_dS"] * params["S0"] * params["T_lt0"], "n_windows": int(len(t)),
        "band": ls.resonance_band(ls.parameters(sy, 1.0, sy.S0, sy.X0)), "r_at_flip": float(A["r"][max(k_flip - 1, 0)]),
        "t_lin": float(t[k_lin]), "W0": float(A["W_f"][0]), "W_lin": float(A["W_f"][k_lin]),
        "lnW_growth": float(lnW[k_lin] - lnW[0]), "I_paper": float(I_paper[k_lin]), "I_beta": float(I_beta[k_lin]),
        "I_corrected": float(I_corr[k_lin]), "r_range": [float(A["r"][0]), float(A["r"][k_lin])],
        "T_abs_range": [float(A["T_abs"][0] / T0), float(A["T_abs"][k_lin] / T0)],
        "t_flip": float(t[k_flip]) if k_flip < len(t) else None, "local": loc, "run": info,
    }
    series = {"t": t, "W_f": A["W_f"], "W_slow": A["W_slow"], "cos_beta": A["cos_beta"], "r": A["r"],
              "rate_paper": A["rate_paper"] * T0, "rate_beta": A["rate_beta"] * T0, "delta": A["delta"],
              "I_paper": I_paper, "I_beta": I_beta, "I_corr": I_corr, "k_flip": k_flip, "k_lin": k_lin, "lnW": lnW,
              "rms": A["rms"], "full_t": data["t"] / T0, "full_cos_beta": data["cos_beta"], "full_X": data["X"]}
    return res, series


# ---- D: scaling of the remainder away from anti-alignment ------------------------------
def generic_beta_case(case):
    """Initial growth rate of the nutation on the single-state solution at ``cos beta_0``.

    The run starts from the orbit-aligned state ``|n l,-l'>`` (as in Sec. 5.1)
    and is sampled in windows over a short time ``t_span`` (in ``T_abs``).
    """
    spectrum = _spectrum(case.get("spectrum", "detweiler"))
    sy0 = MasterSystem.from_ratios(case["alpha0"], case["X0"], case["cos_beta0"], case["ratio"],
                                   Sc0_over_Lstar=case["r"], spectrum=spectrum, basis=[(2, 1, 1), (2, 1, 0), (2, 1, -1)],
                                   geodetic=case.get("geodetic", False))
    sy = sy0
    c0 = sy.unlocked_initial_state()         # |2 1, m' = -1> along the orbit (Sec. 5.1)
    ts = sy.timescales()
    P0 = 2 * math.pi * ts["T_tidal"] / (9.0 * (case["r"] - 1.0))
    starts = np.linspace(0.0, case.get("t_span", 0.3) * ts["T_abs"], case.get("n_win", 13))
    tw, nw = window_grid(P0, starts)
    t0 = time.time()
    sol = sy.integrate(c0, tw[-1, -1], frame="inertial", t_eval=tw.ravel(), rtol=case.get("rtol", 1e-10))
    data = {k: getattr(sol, k) for k in ("t", "psi", "S_vec", "L_vec", "M", "S", "X")}
    data["windows"] = locate_windows(data["t"], tw)
    params = {"mu": sy.mu, "Mc0": sy.Mc0, "L_star": sy.L_star, "gamma_dS": sy.gamma_dS, "a_orb": sy.a_orb,
              "M_star": sy.M_star, "states": [list(s) for s in sy.basis.states], "n": 2}
    A = analyse_windows(data, params, spectrum)
    growth = float(np.log(A["W_f"][-1] / A["W_f"][0]))
    res = dict(case)
    res.update({"growth_meas": growth, "I_beta": float(_cumtrapz(A["rate_beta"], A["t"])[-1]),
                "I_paper": float(_cumtrapz(A["rate_paper"], A["t"])[-1]),
                "I_corr": float(_cumtrapz(A["rate_beta"] * (1 + A["delta"]), A["t"])[-1]),
                "cos_beta_range": [float(A["cos_beta"][0]), float(A["cos_beta"][-1])],
                "Ttidal_over_Tlt": 1.0 / case["ratio"], "rms_over_W": float(np.max(A["rms"] / A["W_f"])),
                "wall": time.time() - t0, "n_steps": int(sol.info["n_steps"])})
    return res


def generic_beta_cases(fast=False):
    base = dict(alpha0=0.2, X0=0.05, r=2.0, geodetic=False, spectrum="detweiler")
    ratios = (5.0, 20.0, 80.0) if not fast else (5.0, 20.0)
    cbs = (-0.6, -0.9) if not fast else (-0.6,)
    return [dict(base, ratio=ra, cos_beta0=cb) for cb in cbs for ra in ratios]


# =============================================================================
# figure (part E)
# =============================================================================
def make_figure(series_by_name, results, path_base):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # categorical slots 1-3 of the validated reference palette (fixed order); identity is also
    # carried by marker / line style and by the legend
    BLUE, ORANGE, AQUA, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.linewidth": 0.6, "font.family": "serif",
                         "mathtext.fontset": "cm"})
    names = list(series_by_name)
    fig, axes = plt.subplots(2, len(names), figsize=(3.6 * len(names), 5.0), sharex="col",
                             gridspec_kw={"height_ratios": [1.5, 1.0], "hspace": 0.08, "wspace": 0.28})
    axes = np.atleast_2d(axes).reshape(2, len(names))
    for j, name in enumerate(names):
        s, res = series_by_name[name], results[name]
        kf, kl = s["k_flip"], s["k_lin"]
        t = s["t"]
        ax = axes[0, j]
        pre = slice(0, kf)
        ax.semilogy(t[pre], s["W_f"][pre], "o", ms=2.6, color=BLUE, mec="none",
                    label="nutation amplitude (master equations)")
        ax.semilogy(t[pre], s["W_f"][0] * np.exp(s["I_paper"]), "-", lw=1.4, color=ORANGE,
                    label=r"$|W_f(0)|\,\exp\int_0^t\mathrm{d}t'/T_{\rm flip}(t')$")
        ax.semilogy(t[pre], s["W_slow"][pre], "--", lw=1.0, color=AQUA, label="offset of the slow solution")
        ax.axvline(t[kl], color=MUTED, lw=0.5, ls=":")
        ax.set_ylim(1e-9 if name.endswith("1") else 1e-7, 6.0)
        ax.set_title(f"{res['label']}:  $S_{{\\rm c,0}}/L_*={res['Sc0_over_Lstar']:.2f}$", fontsize=9, color=INK)
        ax.grid(True, which="major", color="#e4e3df", lw=0.4)
        if j == 0:
            ax.set_ylabel("cloud-orbit tilt [rad]")
            ax.legend(loc="upper left", fontsize=6.5, frameon=False, handlelength=2.4)
        ax2 = axes[1, j]
        fd = np.gradient(s["lnW"], t)
        ok = (np.arange(len(t)) < kf - 1) & (s["rms"] < 0.03 * s["W_f"])
        ax2.plot(t[ok], fd[ok], "o", ms=2.6, color=BLUE, mec="none", label=r"measured $\mathrm{d}\ln|W_f|/\mathrm{d}t$")
        ax2.plot(t[pre], s["rate_paper"][pre], "-", lw=1.4, color=ORANGE, label=r"$1/T_{\rm flip}$")
        lo = 0.8 * np.nanmin(s["rate_paper"][pre][: max(kl, 2)])
        hi = 1.25 * np.nanmax(s["rate_paper"][pre][: max(kl, 2)])
        ax2.set_ylim(lo, hi)
        ax2.axvline(t[kl], color=MUTED, lw=0.5, ls=":")
        ax2.grid(True, which="major", color="#e4e3df", lw=0.4)
        ax2.set_xlabel(r"$t/T_{\rm abs,0}$")
        ax2.set_xlim(0, t[min(kf + 3, len(t) - 1)])
        if j == 0:
            ax2.set_ylabel(r"growth rate $\times\,T_{\rm abs,0}$")
            ax2.legend(loc="lower center", fontsize=6.5, frameon=False, handlelength=2.4)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_base}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# LaTeX tables of the note
# =============================================================================
def write_tex(results, path):
    """Write the tables and numbers quoted in ``orbit-flip-instability.tex`` (``results_tables.tex``)."""
    L = ["% generated by growth_rate_check.py from results.json -- do not edit"]

    def macro(name, value):
        L.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    def spec_name(c):
        return {"detweiler": "D", "leaver": "L"}.get(c.get("spectrum", "detweiler"), "D$^\\ast$")

    def _sci(x):
        e = int(math.floor(math.log10(x)))
        return f"{x / 10**e:.0f}\\times10^{{{e}}}"

    # --- Table: scan (part A)
    AA = results.get("A", [])
    dev_f = max([abs(c["fast_meas"][0] / c["fast_lin"][0] - 1) for c in AA], default=1.0)
    dev_s = max([abs(c["slow_meas"][0] / c["slow_lin"][0] - 1) for c in AA], default=1.0)
    dev_w = max([abs(c["fast_meas"][1] / c["fast_lin"][1] - 1) for c in AA], default=1.0)
    rows = []
    for c in results.get("A", []):
        nl = c.get("nl", (2, 1))
        rows.append(
            f"$|{nl[0]}{nl[1]}{nl[1]}\\rangle$ {spec_name(c)} & {c['alpha0']:g} & {c['r']:.2f} & {c['S_over_Sc']:.2f} & "
            f"{1 / c['ratio']:.4g} & {1 - c['wtilde_over_wlt']:.2f} & {c['fast_meas'][0]:.4f} & {c['fast_lin'][0]:.4f} & "
            f"{c['T_flip_rate']:.4f} & {c['T_flip_rate'] * (1 + c['delta']):.4f} & {c['slow_meas'][0]:.4f} & "
            f"{c['T_align_rate']:.4f}\\\\")
    macro("TableScan", "\n".join([
        "\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{lccccc|cccc|cc}", "\\toprule",
        " & & & & & & \\multicolumn{4}{c|}{nutation: $\\operatorname{Re}p_{\\rm nut}\\,\\Tabs$} & "
        "\\multicolumn{2}{c}{slow: $\\operatorname{Re}p_{\\rm slow}\\,\\Tabs$}\\\\",
        "state & $\\alpha$ & $\\frac{\\Sc}{\\Ls}$ & $\\frac{S}{\\Sc}$ & $\\frac{\\Ttid}{\\Tlt}$ & $\\gdS S\\Tlt$ & "
        "measured & Eq.~\\eqref{eq:A} & $\\frac{\\Tabs}{\\Tflip}$ & $(1{+}\\delta)\\frac{\\Tabs}{\\Tflip}$ & measured & "
        "$-\\frac{\\Tabs}{\\Talign}$\\\\", "\\midrule"] + rows + [
        "\\bottomrule", "\\end{tabular}",
        "\\caption{Seeded runs near the anti-aligned state ($\\Ls<S+\\Sc$): growth rates measured in direct "
        "integrations of the master equations, eigenvalues of \\eqref{eq:A}, and the paper's \\lab{eqn:T\\_flip} and "
        "\\lab{eqn:Talign-unlocked}. D: analytic spectrum \\lab{eqn:E\\_nlm}, \\lab{eqn:Gamma\\_nlm}; L: Leaver; "
        "D$^\\ast$: analytic spectrum with all widths multiplied by 2000 (a model spectrum that makes $\\Tabs/\\Tlt$ "
        "of $\\ket{322}$ tractable). Largest relative difference between measured and linear values over the table: "
        f"${_sci(dev_f)}$ ($\\operatorname{{Re}}p_{{\\rm nut}}$), ${_sci(dev_s)}$ ($\\operatorname{{Re}}p_{{\\rm slow}}$), "
        f"${_sci(dev_w)}$ ($\\operatorname{{Im}}p_{{\\rm nut}}$).}}",
        "\\label{tab:scan}", "\\end{table}"]))

    # --- band (part B)
    B = results.get("B", [])
    if B:
        off = [c for c in B if not c["geodetic"]]
        on = [c for c in B if c["geodetic"]]
        g = lambda c: max(c["fast_meas"][0], c["slow_meas"][0])
        gl = lambda c: max(c["fast_lin"][0], c["slow_lin"][0])
        band = off[0]["band"]
        items = ", ".join(f"{g(c):.4g} ({gl(c):.4g}) at $r={c['r']:g}$" for c in off)
        txt = (f"For $\\alpha=0.2$, $\\Tlt/\\Ttid=5$, $S/\\Sc={off[0]['S_over_Sc']:.2f}$ and no geodetic term, the band of "
               f"Sec.~\\ref{{sec:resonance}} is ${band[0]:.3f}<r<{band[1]:.3f}$ and "
               f"$\\sqrt{{\\OmT\\wt}}\\,\\Tabs={band[2] * off[0]['T_abs']:.0f}$. The measured growth rates, in units of "
               f"$1/\\Tabs$ (in brackets the exact eigenvalue of \\eqref{{eq:A}}), are {items}: three orders of magnitude "
               "above $1/\\Tabs$ inside the band, of order $1/\\Tabs$ just outside it, and finite at $\\Sc=\\Ls$.")
        if on:
            c = on[0]
            txt += (f" With the geodetic term and $\\gdS S\\Tlt={1 - c['wtilde_over_wlt']:.2f}>1$ there is no band, and the "
                    f"rate at $r=1$ is {g(c):.3f} ({gl(c):.3f}).")
        macro("TextBand", txt)

    # --- stable states (part C)
    Cc = results.get("C", [])
    if Cc:
        names = {"aligned": "aligned", "L_*-J branch": "$\\Ls-J$ branch"}
        items = "; ".join(
            f"{names[c['label']]}, $r={c['r']:g}$, geodetic {'on' if c['geodetic'] else 'off'}: "
            f"${c['fast_meas'][0]:.4f}$ (${c['fast_lin'][0]:.4f}$) and ${c['slow_meas'][0]:.4f}$ (${c['slow_lin'][0]:.4f}$)"
            for c in Cc)
        macro("TextStable", "Measured rates of the nutation and of the slow mode in units of $1/\\Tabs$, with the "
                            f"eigenvalues of \\eqref{{eq:A}} in brackets ($\\alpha=0.2$, $\\Tlt/\\Ttid=5$): {items}. "
                            "All are negative.")

    # --- oblique (part D)
    D = results.get("D", [])
    if D:
        rows = [f"${c['cos_beta_range'][0]:.3f}\\to{c['cos_beta_range'][1]:.3f}$ & {c['Ttidal_over_Tlt']:.4g} & "
                f"{c['growth_meas']:.4f} & {c['I_beta']:.4f} & ${c['I_beta'] / c['growth_meas'] - 1:+.3f}$ & "
                f"{c['I_paper']:.4f}\\\\" for c in D]
        macro("TableOblique", "\n".join([
            "\\begin{table}[t]\\centering\\small", "\\begin{tabular}{cccccc}", "\\toprule",
            "$\\cos\\beta$ & $\\Ttid/\\Tlt$ & $\\ln\\frac{|W_f(t_1)|}{|W_f(0)|}$ measured & $\\int$\\eqref{eq:oblique}$\\,\\dd t$ & "
            "ratio${}-1$ & $\\int\\dd t/\\Tflip$\\\\", "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}",
            "\\caption{Growth of the nutation along the single-state solution started at $\\cos\\beta_0=-0.6$ and "
            "$-0.9$ from the state $\\ket{21,m'\\!=\\!-1}$, over $t_1=0.3\\,\\Tabs$ ($\\alpha_0=0.2$, $X_0=0.05$, "
            "$\\Sc/\\Ls=2$, analytic spectrum, no geodetic term). The remainder of \\eqref{eq:oblique} vanishes "
            "linearly with $\\Ttid/\\Tlt$. The last column is \\lab{eqn:T\\_flip} with the instantaneous $\\Sc$ and "
            "threshold $\\Tabs$: away from $\\beta=\\pi$ and from the threshold it is not the leading-order rate.}",
            "\\label{tab:oblique}", "\\end{table}"]))
        macro("TextOblique", "Table~\\ref{tab:oblique} tests \\eqref{eq:oblique} on runs that start, as in "
                             "Sec.~5.1 of the paper, from the orbit-aligned state at a finite obliquity.")

    # --- the paper's runs (part E)
    E = results.get("E", {})
    if E:
        rows = []
        for e in E.values():
            lc = e["local"]
            lab = e["label"].replace("#", "\\#")
            rows.append(
                f"{lab} & {e['X0']:g} & ${e['cos_beta0']:.1f}$ & ${e['r_range'][0]:.2f}\\to{e['r_range'][1]:.2f}$ & "
                f"{e['t_lin']:.1f} & ${e['W0']:.1e}\\to{e['W_lin']:.2f}$ & {e['lnW_growth']:.3f} & {e['I_paper']:.3f} & "
                f"${100 * (e['I_paper'] / e['lnW_growth'] - 1):+.2f}\\%$ & "
                f"{lc['meas_over_paper'][0]:.3f}--{lc['meas_over_paper'][1]:.3f} & "
                f"{lc['meas_over_linear'][0]:.3f}--{lc['meas_over_linear'][1]:.3f} & {e['t_flip']:.1f}\\\\")
        rows = [r.replace("e-04", "{\\times}10^{-4}").replace("e-03", "{\\times}10^{-3}") for r in rows]
        macro("TableRuns", "\n".join([
            "\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}",
            "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{lccccc|ccc|cc|c}", "\\toprule",
            " & & & & & & \\multicolumn{3}{c|}{$e$-folds of $|W_f|$ in $[0,t_1]$} & "
            "\\multicolumn{2}{c|}{local rate, $\\cos\\beta<-0.999$} & \\\\",
            "run & $X_0$ & $\\cos\\beta_0$ & $\\Sc/\\Ls$ & $\\frac{t_1}{T_{\\rm abs,0}}$ & $|W_f|$ [rad] & measured & "
            "$\\int\\!\\frac{\\dd t}{\\Tflip}$ & diff. & $\\times\\Tflip$ & $/\\operatorname{Re}p_{\\rm nut}$ & "
            "$\\frac{t_{\\rm flip}}{T_{\\rm abs,0}}$\\\\", "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}}",
            "\\caption{The orbit-flip runs of the paper (Table~1 there). $|W_f|$ is the nutation amplitude at $t=0$ and "
            "at $t_1$, the end of the linear stage; $t_{\\rm flip}$ is the time at which $\\cos\\beta$ changes sign. "
            "The last-but-one columns give the local growth rate $\\dd\\ln|W_f|/\\dd t$ near anti-alignment in units of "
            "$1/\\Tflip$ and of the eigenvalue of \\eqref{eq:A} evaluated with the instantaneous $S$, $\\Sc$, widths and "
            "splittings.}", "\\label{tab:runs}", "\\end{table}"]))
        es = list(E.values())
        macro("TextEfolds", " and ".join(f"{math.log(e['W_lin'] / e['W0']):.1f}" for e in es))
        b = es[0]["band"]
        macro("TextPaperBand", (f"${b[0]:.2f}<r<{b[1]:.2f}$" if b else "absent"))
        macro("TextPaperGeo", f"{es[0]['gdS_S_Tlt']:.2f}")
        macro("TextPaperOmT", f"{9.0 / es[0]['Ttidal0_over_Tlt0']:.0f}")
        macro("TextPaperRmin", f"{min(e['r_range'][1] for e in es):.2f}")
        dl = [100 * e["local"]["delta"][1] for e in es]
        A = results.get("A", [])
        ref = [c for c in A if c.get("label") == "S_c/L_*" and abs(c["r"] - 2.0) < 1e-9]
        txt = (f"it is {dl[0]:.1f}\\% and {dl[1]:.1f}\\% in the two runs of the paper, where the geodetic term cancels "
               f"{100 * es[0]['gdS_S_Tlt']:.0f}\\% of the Lense--Thirring one (the companion is at $a\\simeq3r_{{\\rm c}}$)")
        if ref:
            txt += (f", but ${100 * ref[0]['delta']:+.0f}\\%$ for $\\Sc/\\Ls=2$, $\\Ttid/\\Tlt=0.2$ without that "
                    f"cancellation (measured: ${100 * (ref[0]['fast_meas'][0] / ref[0]['T_flip_rate'] - 1):+.0f}\\%$)")
        macro("TextDelta", txt + ".")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


# =============================================================================
# driver
# =============================================================================
def _map(func, cases, jobs):
    if jobs <= 1 or len(cases) <= 1:
        return [func(c) for c in cases]
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(min(jobs, len(cases))) as pool:
        return pool.map(func, cases)


class Gate:
    """Collects pass/fail comparisons with their tolerances."""

    def __init__(self):
        self.n, self.bad = 0, []

    def check(self, label, ok, detail=""):
        self.n += 1
        if not ok:
            self.bad.append(label)
        print(f"   [{'ok' if ok else 'FAIL'}] {label}" + (f"   ({detail})" if detail else ""), flush=True)
        return ok


def _fmt_case(c):
    nl = c.get("nl", (2, 1))
    spec = {"detweiler": "Det", "leaver": "Lea"}.get(c.get("spectrum", "detweiler"), "Det*")
    return (f"|{nl[0]}{nl[1]}{nl[1]}> a0={c['alpha0']:<5g} {spec:4s} "
            f"gdS={'on ' if c.get('geodetic', True) else 'off'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="reduced scan, no paper runs")
    ap.add_argument("--parts", default=None, help="subset of ABCDE (default: all; ABCD with --fast)")
    ap.add_argument("--recompute", action="store_true", help="re-integrate the paper's runs (part E)")
    ap.add_argument("-j", "--jobs", type=int, default=3, help="worker processes (at most 4)")
    ap.add_argument("--tex-only", action="store_true", help="only regenerate results_tables.tex from results.json")
    ap.add_argument("--update-note", action="store_true",
                    help="write results.json, results_tables.tex and flip_runs next to this file (the inputs of the "
                         "note) instead of output/")
    args = ap.parse_args(argv)
    DEST = HERE if args.update_note else OUT          # where a complete run writes its results
    if args.tex_only:
        with open(os.path.join(HERE, "results.json")) as fh:
            write_tex(json.load(fh), os.path.join(HERE, "results_tables.tex"))
        return 0
    jobs = max(1, min(args.jobs, 4))
    parts = (args.parts or ("ABCD" if args.fast else "ABCDE")).upper()
    gate = Gate()
    results = {"numba": bool(HAVE_NUMBA)}
    t_start = time.time()
    if not HAVE_NUMBA:
        print("numba not available: only a minimal subset is practical (pure-Python integrator).")
        parts = "A" if "A" in parts else ""

    # ------------------------------------------------------------------ A
    if "A" in parts:
        print("=" * 118)
        print("A. Seeded runs near the anti-aligned state: measured eigenvalues vs linear analysis vs eqn:T_flip")
        print("   (rates in units of 1/T_abs; 'lin' = eigenvalue of the 2x2 matrix; delta = first correction to eqn:T_flip)")
        print("=" * 118)
        cases = scan_cases(args.fast) if HAVE_NUMBA else scan_cases(True)[:1]
        res = _map(seeded_run, cases, jobs)
        results["A"] = res
        print(f"{'case':30s} {'S_c/L_*':>7s} {'S/S_c':>6s} {'Ttid/Tlt':>8s} | {'Re p_f meas':>11s} {'lin':>10s} "
              f"{'1/T_flip':>9s} {'(1+delta)/T_flip':>16s} | {'Re p_s meas':>11s} {'lin':>10s} {'-1/T_align':>10s} |"
              f" {'Im p_f err':>10s}")
        for r in res:
            print(f"{_fmt_case(r):30s} {r['r']:7.3f} {r['S_over_Sc']:6.2f} {1 / r['ratio']:8.4f} | "
                  f"{r['fast_meas'][0]:11.5f} {r['fast_lin'][0]:10.5f} {r['T_flip_rate']:9.5f} "
                  f"{r['T_flip_rate'] * (1 + r['delta']):16.5f} | {r['slow_meas'][0]:11.5f} {r['slow_lin'][0]:10.5f} "
                  f"{r['T_align_rate']:10.5f} | {r['fast_meas'][1] / r['fast_lin'][1] - 1:10.1e}")
        for r in res:
            tag = f"{_fmt_case(r)} r={r['r']:.3g} Ttid/Tlt={1 / r['ratio']:.3g}"
            e_f = abs(r["fast_meas"][0] / r["fast_lin"][0] - 1)
            e_s = abs(r["slow_meas"][0] / r["slow_lin"][0] - 1)
            e_w = abs(r["fast_meas"][1] / r["fast_lin"][1] - 1)
            gate.check(f"A: measured = linear eigenvalues, {tag}", e_f < 2e-3 and e_s < 2e-3 and e_w < 1e-4,
                       f"rel. dev. Re p_f {e_f:.1e}, Re p_s {e_s:.1e}, Im p_f {e_w:.1e}")
            sign_ok = (r["fast_meas"][0] > 0) == (r["r"] > 1) and (r["slow_meas"][0] > 0) == (r["r"] < 1)
            gate.check(f"A: unstable mode is the nutation for S_c > L_*, the slow one for S_c < L_*, {tag}", sign_ok)
            # eqn:T_flip is the leading order in T_tidal/T_lt: the first correction delta accounts for the difference
            dev0 = r["fast_meas"][0] / r["T_flip_rate"] - 1
            r["dev_T_flip"] = dev0
            if abs(r["delta"]) < 0.15:
                gate.check(f"A: eqn:T_flip at leading order, deviation = delta [1 + O(delta)], {tag}",
                           abs(dev0 - r["delta"]) < max(0.3 * abs(r["delta"]), 2e-3),
                           f"meas/(1/T_flip) - 1 = {dev0:+.4f}, delta = {r['delta']:+.4f}")
            else:
                print(f"   [info] eqn:T_flip is off by {dev0:+.1%} for {tag} (delta = {r['delta']:+.3f}: expansion "
                      "parameter not small)")
        seq = sorted((r for r in res if r["label"] in ("S_c/L_*", "T_tidal/T_lt") and abs(r["r"] - 2.0) < 1e-9
                      and r["alpha0"] == 0.2 and r["X0"] == 0.05), key=lambda r: r["ratio"])
        if len(seq) >= 2:
            devs = [r["dev_T_flip"] for r in seq]
            gate.check("A: the deviation from eqn:T_flip is proportional to T_tidal/T_lt (S_c/L_* = 2, no geodetic term)",
                       all(abs(d1 / d0 * (r1["ratio"] / r0["ratio"]) - 1) < 0.15
                           for d0, d1, r0, r1 in zip(devs[:-1], devs[1:], seq[:-1], seq[1:])),
                       ", ".join(f"T_tidal/T_lt = {1 / r['ratio']:.4g}: {d:+.4f}" for r, d in zip(seq, devs)))

    # ------------------------------------------------------------------ B
    if "B" in parts and HAVE_NUMBA:
        print("=" * 118)
        print("B. S_c ~ L_*: eqn:T_flip diverges, the true rate is finite (rates in 1/T_abs)")
        print("=" * 118)
        res = _map(seeded_run, band_cases(args.fast), jobs)
        results["B"] = res
        for r in res:
            growth_meas = max(r["fast_meas"][0], r["slow_meas"][0])
            growth_lin = max(r["fast_lin"][0], r["slow_lin"][0])
            band = r["band"]
            btxt = (f"band {band[0]:.3f} < S_c/L_* < {band[1]:.3f}, sqrt(Omega_T wtilde) T_abs = {band[2] * r['T_abs']:.0f}"
                    if band else "no band (1/T_lt < gamma_dS S)")
            print(f"   {_fmt_case(r)} S_c/L_*={r['r']:.3f}: growth meas {growth_meas:10.3f}, linear {growth_lin:10.3f}, "
                  f"eqn:T_flip {r['T_flip_rate']:10.3g};  {btxt}")
            gate.check(f"B: finite rate at S_c/L_*={r['r']:.3g} (geodetic {'on' if r['geodetic'] else 'off'})",
                       abs(growth_meas / growth_lin - 1) < 5e-3, f"meas/linear - 1 = {growth_meas / growth_lin - 1:+.1e}")

    # ------------------------------------------------------------------ C
    if "C" in parts and HAVE_NUMBA:
        print("=" * 118)
        print("C. Aligned state and L_*-J branch: both tilt modes decay (rates in 1/T_abs)")
        print("=" * 118)
        res = _map(seeded_run, stable_cases(args.fast), jobs)
        results["C"] = res
        for r in res:
            print(f"   {r['label']:13s} {_fmt_case(r)} S_c/L_*={r['r']:.3f}: Re p_f meas {r['fast_meas'][0]:9.5f} "
                  f"lin {r['fast_lin'][0]:9.5f};  Re p_s meas {r['slow_meas'][0]:9.5f} lin {r['slow_lin'][0]:9.5f} "
                  f"(-1/T_align {r['T_align_rate']:9.5f})")
            ok = (r["fast_meas"][0] < 0 and r["slow_meas"][0] < 0
                  and abs(r["fast_meas"][0] / r["fast_lin"][0] - 1) < 2e-3
                  and abs(r["slow_meas"][0] / r["slow_lin"][0] - 1) < 2e-3)
            gate.check(f"C: {r['label']} stable, rates = linear analysis (S_c/L_*={r['r']:.3g}, geodetic "
                       f"{'on' if r['geodetic'] else 'off'})", ok)

    # ------------------------------------------------------------------ D
    if "D" in parts and HAVE_NUMBA:
        print("=" * 118)
        print("D. Away from anti-alignment: nutation growth on the single-state solution (rates in 1/T_abs)")
        print("=" * 118)
        res = _map(generic_beta_case, generic_beta_cases(args.fast), jobs)
        results["D"] = res
        print(f"   {'cos beta: start -> end':>24s} {'Ttid/Tlt':>8s} {'ln(W1/W0) meas':>14s} {'int leading(beta)':>17s} "
              f"{'int 1/T_flip':>12s} {'leading/meas-1':>14s} {'/(Ttid/Tlt)':>11s}")
        for r in res:
            dev = r["I_beta"] / r["growth_meas"] - 1
            r["dev"] = dev
            print(f"   {r['cos_beta_range'][0]:11.4f} -> {r['cos_beta_range'][1]:8.4f} {r['Ttidal_over_Tlt']:8.4f} "
                  f"{r['growth_meas']:14.5f} {r['I_beta']:17.5f} {r['I_paper']:12.5f} {dev:+14.4f} "
                  f"{dev / r['Ttidal_over_Tlt']:11.3f}")
        for cb in sorted({c["cos_beta0"] for c in res}):
            sub = sorted((c for c in res if c["cos_beta0"] == cb), key=lambda c: c["ratio"])
            devs = [c["dev"] for c in sub]
            # remainder proportional to T_tidal/T_lt: it shrinks by ~4 for each factor 4 in the ratio, with a
            # coefficient of order one
            ok = (all(abs(d1 / d0) < 0.45 for d0, d1 in zip(devs[:-1], devs[1:]))
                  and all(abs(c["dev"]) < 1.6 * c["Ttidal_over_Tlt"] for c in sub))
            gate.check(f"D: remainder of the leading-order rate from cos(beta_0)={cb} vanishes as T_tidal/T_lt",
                       ok, "leading/meas - 1 = " + ", ".join(f"{d:+.4f}" for d in devs))

    # ------------------------------------------------------------------ E
    if "E" in parts and HAVE_NUMBA:
        print("=" * 118)
        print("E. The paper's orbit-flip runs (Table 1; alpha_0 = 0.08, q = 0.001735, a = 459.66 M_0, Leaver spectrum)")
        print("=" * 118)
        out = _map(_analyse_paper_run_star, [(n, args.recompute) for n in PAPER_RUNS], min(jobs, 2))
        results["E"], series = {}, {}
        for res, ser in out:
            name = res["name"]
            results["E"][name] = res
            series[name] = ser
            lc = res["local"]
            print(f"\n   {res['label']}: X_0 = {res['X0']}, cos(beta_0) = {res['cos_beta0']:.2f}, "
                  f"S_c0/L_* = {res['Sc0_over_Lstar']:.3f}, S_0/L_* = {res['S0_over_Lstar']:.2f}, "
                  f"T_tidal,0/T_lt,0 = {res['Ttidal0_over_Tlt0']:.4f}, gamma_dS S_0 T_lt,0 = {res['gdS_S_Tlt']:.3f}")
            print(f"   run: {res['run']['n_steps']:.3g} steps, {res['run']['message']}, X_f = {res['run']['X_f']:.5f}, "
                  f"cos(beta_f) = {res['run']['cos_beta_f']:.6f}, |dJ|/J <= {res['run']['conservation']['J']:.1e}")
            print(f"   orbit flips (cos beta changes sign) at t = {res['t_flip']:.2f} T_abs,0")
            print(f"   nutation amplitude: {res['W0']:.3e} rad at t = 0  ->  {res['W_lin']:.3e} rad at t = "
                  f"{res['t_lin']:.2f} T_abs,0   (S_c/L_*: {res['r_range'][0]:.3f} -> {res['r_range'][1]:.3f}; "
                  f"T_abs/T_abs,0: {res['T_abs_range'][0]:.4f} -> {res['T_abs_range'][1]:.4f})")
            print(f"      ln(amplitude ratio), measured            : {res['lnW_growth']:.4f}")
            print(f"      int dt / T_flip   (eqn:T_flip)           : {res['I_paper']:.4f}   "
                  f"({res['I_paper'] / res['lnW_growth'] - 1:+.2%})")
            print(f"      leading order at obliquity beta          : {res['I_beta']:.4f}   "
                  f"({res['I_beta'] / res['lnW_growth'] - 1:+.2%})")
            print(f"      ... times (1 + delta)                    : {res['I_corrected']:.4f}   "
                  f"({res['I_corrected'] / res['lnW_growth'] - 1:+.2%})")
            if lc:
                print(f"   near anti-alignment (cos beta < -0.999, {lc['n']} windows, t = {lc['t_range'][0]:.1f}-"
                      f"{lc['t_range'][1]:.1f} T_abs,0):")
                print(f"      local growth rate / (1/T_flip)               = {lc['meas_over_paper'][0]:.4f} - "
                      f"{lc['meas_over_paper'][1]:.4f}    (1 + delta = {1 + lc['delta'][0]:.4f} - {1 + lc['delta'][1]:.4f})")
                print(f"      local growth rate / Re p_fast (2x2 matrix)   = {lc['meas_over_linear'][0]:.4f} - "
                      f"{lc['meas_over_linear'][1]:.4f}")
                print(f"      nutation frequency / Im p_fast (2x2 matrix)  = {lc['omega_meas_over_lin'][0]:.5f} - "
                      f"{lc['omega_meas_over_lin'][1]:.5f}")
            gate.check(f"E: {res['label']}: growth of the nutation = exp(int dt/T_flip) within 2%",
                       abs(res["I_paper"] / res["lnW_growth"] - 1) < 0.02,
                       f"{res['lnW_growth']:.3f} e-folds measured, {res['I_paper']:.3f} from eqn:T_flip")
            if lc:
                gate.check(f"E: {res['label']}: local rate near anti-alignment = linear eigenvalue within 0.5%",
                           max(abs(lc["meas_over_linear"][0] - 1), abs(lc["meas_over_linear"][1] - 1)) < 5e-3)
                gate.check(f"E: {res['label']}: nutation frequency near anti-alignment = linear eigenvalue within 0.1%",
                           max(abs(lc["omega_meas_over_lin"][0] - 1), abs(lc["omega_meas_over_lin"][1] - 1)) < 1e-3)
        os.makedirs(OUT, exist_ok=True)
        make_figure(series, results["E"], os.path.join(DEST if not args.fast and args.parts is None else OUT, "flip_runs"))
        print(f"\n   figure written to {os.path.join(DEST if not args.fast and args.parts is None else OUT, 'flip_runs.pdf')}")

    # ------------------------------------------------------------------ summary
    full = not args.fast and args.parts is None and HAVE_NUMBA
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(DEST, "results.json") if full else os.path.join(OUT, "results_partial.json"), "w") as fh:
        json.dump(results, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    if full:
        with open(os.path.join(DEST, "results.json")) as fh:
            write_tex(json.load(fh), os.path.join(DEST, "results_tables.tex"))
    print("-" * 118)
    print(f"growth_rate_check: {gate.n} comparisons, {len(gate.bad)} failed   ({time.time() - t_start:.0f} s)")
    for b in gate.bad:
        print("   -> FAILED:", b)
    print("RESULT:", "ALL PASS" if not gate.bad else f"{len(gate.bad)} FAILED")
    return 0 if not gate.bad else 1


def _analyse_paper_run_star(arg):
    return analyse_paper_run(*arg)


if __name__ == "__main__":
    raise SystemExit(main())
