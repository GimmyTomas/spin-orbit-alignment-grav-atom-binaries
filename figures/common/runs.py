"""The seven master-equation runs of Sec. 5 (tab:runs, Figs. 4-5).

This module only *organises* the runs; all the physics is in ``gravatom``:

* :data:`RUNS`            the seven runs: regime, label, colour and the inputs
                          ``alpha_0, X_0, cos(beta_0)`` of Table 1;
* :func:`orbit`           the orbital parameters ``(q, a/M_0)`` that are
                          integrated, under one of two documented conventions;
* :func:`system`          ``gravatom.master.MasterSystem`` + initial amplitudes
                          of Sec. 5.1 for a run;
* :func:`T_ref`           the time unit of the figures: ``T_align,0`` (eqn:T_align
                          at the initial state) for the locked runs, ``T_abs,0``
                          (eqn:T_abs) for the unlocked ones;
* :func:`settings`        frame, tolerance and output grid of every run;
* :func:`get`             run cache + parallel execution: returns
                          ``{name: gravatom.master.Solution}``;
* :func:`reduced_locked`, :func:`reduced_unlocked`
                          the reduced equations of Secs. 3.4 and 4.2 for the same
                          parameters, evaluated as in Sec. 5;
* :func:`add_arguments`   the command-line options shared by the scripts
                          (``--recompute --fast --jobs --cache --convention --force``).

How the runs are defined (``convention=``)
------------------------------------------
``"paper"`` (default)
    The recipes that define the runs of the paper, evaluated with the Leaver
    spectrum of this repository (``gravatom.master.table_orbit``):

    * locked runs: ``T_lt,0/T_tidal,0 = 0.02`` and ``B_0 = 0.04``, with
      eqn:T_lt (``T_lt,0 = 1/(E_211 - E_210)`` on the |211> threshold),
      eqn:T_tidal, eqn:orbital-definitions and ``e = 0``.  The backreaction
      parameter ``B_0 = (S_0 + |S_c,0|)/L_*`` is built with the magnitude of
      the cloud spin of the normalised initial state (0.3999, 0.3995, 0.49995
      instead of ``X_0/alpha_0 = 0.4, 0.4, 0.5``), which itself depends weakly
      on the orbit; the two are iterated to self-consistency.  This is why
      the alignment and exhaustion runs, which share ``alpha_0``, ``X_0``,
      ``B_0`` and the ratio of timescales, have slightly different ``(q, a)``.
    * unlocked runs: one orbit for the four runs, fixed by ``S_c,0 = 2 L_*``
      and ``T_tidal,0 = 0.2 T_lt,0`` for the run with ``X_0 = 0.006`` (orbit
      flip #2).  The other three runs then have ``S_c,0/L_* = 4.22, 0.604,
      3.31`` and ``T_lt,0/T_tidal,0 = 5.03, 4.98, 5.02``.

    The resulting ``(q, a/M_0)`` are (1.01384, 1148.40), (1.01346, 1148.26),
    (1.07989, 1180.01) and (0.00173497, 459.66), which Table 1 prints
    rounded; ``figures/table1_runs.py`` compares them, and every other column
    of Table 1, with the printed table.
``"printed"``
    ``q`` and ``a/M_0`` as printed in Table 1 (two to four digits):
    (1.01, 1148), (1.08, 1180) and (0.0017, 460).  An alternative that needs
    no input beyond the table, used to quantify what the rounding does.

Both conventions use the same initial states (Sec. 5.1): for the locked runs
``|211>`` dressed with eqn:adiabatic-elimination in its explicit form
(``MasterSystem.locked_initial_state(mode="explicit")``); for the unlocked
runs the orbit-aligned eigenstate ``|2 1 m'_0>``.

How the reduced curves and the predicted endpoints are computed
----------------------------------------------------------------
Locked runs (dashed curves and stars of Fig. 4, final states of Table 1):
eqn:dotX-reduced with eqn:cosbeta-reduced, Leaver decay rates and threshold,
the analytic eqn:kappa (Sec. 5.1), and two conventions of the paper's runs
that are options of ``gravatom.locked.Locked``:

* ``initial_K="seeded"``: the conserved ``J`` (the ``K`` of eqn:Scons) is that
  of the actual initial state, which carries the equatorial cloud spin
  ``S_c,x ~ -T_lt tau_y``, instead of eqn:J-locked-initial (``J="printed"``);
* ``splitting="spectrum"``: the Leaver ``E_a - E_b2`` in the denominator of
  ``c_b2`` instead of ``2/T_lt`` (``splitting="linear"``: eqn:locked-populations
  as printed).

Unlocked runs: the single-state reduction of Sec. 4.2 with the Leaver widths.

Cache
-----
One compressed ``.npz`` per run (``Solution.save``) in ``figures/output/runs/``
(``--cache DIR`` or the environment variable ``GRAVATOM_RUN_CACHE``), named
``<run>__<convention>__<hash>.npz``.  The hash covers every physical parameter
and every numerical setting, including the output times and the identity of
the Leaver table; a hash of the integrator's code (docstrings and comments
excluded) is stored in the file and a note is printed when it differs from the
current one.

The runs are executed in separate processes (at most ``jobs``, default 6).
The unlocked runs need 10^7-10^8 steps and are practical only with the
numba kernels of ``gravatom`` (:func:`require_numba`).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.path.dirname(_HERE)
REPO = os.path.dirname(FIGURES)
for _p in (os.path.join(REPO, "symbolic"), FIGURES, REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

__all__ = [
    "RUNS", "LOCKED", "UNLOCKED", "ALL", "CONVENTIONS", "COLORS", "spectrum", "orbit", "system", "T_ref",
    "T_align0", "settings", "get", "reduced_locked", "reduced_unlocked", "seeded_cos_beta0", "require_numba",
    "add_arguments", "cache_dir", "summary_line", "final_state", "conservation", "predicted_final_state",
    "is_cached", "locked_model", "unlocked_model", "initial_columns", "LOCKED_SEED",
]

CACHE_VERSION = 4

#: Line colours (``Mathematica1..4`` of the paper's preamble; same as ``common.style``).
COLORS = {
    "blue": (0.368417, 0.506779, 0.709798),
    "orange": (0.880722, 0.611041, 0.142051),
    "green": (0.560181, 0.691569, 0.194885),
    "red": (0.922526, 0.385626, 0.209179),
}

# ---------------------------------------------------------------------------
# The seven runs of Table 1 (tab:runs): what identifies them and their inputs
# (first three columns of the table; strings keep the printed digits).  The
# numbers themselves live in ``gravatom.master.TABLE_RUNS``, which this table
# is checked against at import; ``final`` is the kind of final state that the
# table quotes for the run.
# ---------------------------------------------------------------------------
RUNS = {
    "locked-alignment": dict(regime="locked", label="alignment", color="blue",
                             alpha0="0.2", X0="0.08", cos_beta0="0.85", final="X_f"),
    "locked-exhaustion": dict(regime="locked", label="exhaustion", color="orange",
                              alpha0="0.2", X0="0.08", cos_beta0="0.65", final="cos_beta_f"),
    "locked-anti-alignment": dict(regime="locked", label="anti-alignment", color="green",
                                  alpha0="0.2", X0="0.1", cos_beta0="-0.92", final="X_f"),
    "unlocked-alignment": dict(regime="unlocked", label="alignment", color="blue",
                               alpha0="0.08", X0="0.0128", cos_beta0="0.75", final="X_f"),
    "unlocked-exhaustion": dict(regime="unlocked", label="exhaustion", color="orange",
                                alpha0="0.08", X0="0.0018", cos_beta0="-0.9", final="cos_beta_f"),
    "unlocked-flip-1": dict(regime="unlocked", label="orbit flip #1", color="green",
                            alpha0="0.08", X0="0.01", cos_beta0="-0.9", final="X_f"),
    "unlocked-flip-2": dict(regime="unlocked", label="orbit flip #2", color="red",
                            alpha0="0.08", X0="0.006", cos_beta0="-0.6", final="cos_beta_f"),
}
LOCKED = tuple(k for k, v in RUNS.items() if v["regime"] == "locked")
UNLOCKED = tuple(k for k, v in RUNS.items() if v["regime"] == "unlocked")
ALL = LOCKED + UNLOCKED
CONVENTIONS = ("paper", "printed")

#: Initial state of the locked runs: ``MasterSystem.locked_initial_state(mode=LOCKED_SEED)``.
LOCKED_SEED = "explicit"


def _f(name, key):
    return float(RUNS[name][key])


def _check_against_gravatom():
    from gravatom.master import TABLE_RUNS
    for name, r in RUNS.items():
        t = TABLE_RUNS[name]
        assert (t["regime"], t["alpha0"], t["X0"], t["cos_beta0"], t["final"][0]) == (
            r["regime"], _f(name, "alpha0"), _f(name, "X0"), _f(name, "cos_beta0"), r["final"]), name


_check_against_gravatom()


# ---------------------------------------------------------------------------
# spectrum and systems
# ---------------------------------------------------------------------------
_SPECTRUM = None
_ORBITS = {}


def spectrum():
    """The spectrum prescribed by Sec. 5.1: Leaver's method (shipped (2,1) table)."""
    global _SPECTRUM
    if _SPECTRUM is None:
        from gravatom.leaver import LeaverTable
        _SPECTRUM = LeaverTable.load()
    return _SPECTRUM


def _spectrum_id():
    """Name and content hash of the Leaver table (part of the cache key)."""
    from gravatom.leaver import LeaverTable
    path = LeaverTable.path(2, 1)
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read())
    return f"{spectrum().name}:{h.hexdigest()[:16]}"


def orbit(name, convention="paper"):
    """``(q, a/M_0)`` of a run under ``convention`` (see the module docstring)."""
    if convention not in CONVENTIONS:
        raise ValueError(f"convention must be one of {CONVENTIONS}")
    key = (name, convention)
    if key not in _ORBITS:
        from gravatom.master import TABLE_RUNS, table_orbit
        if convention == "printed":
            _ORBITS[key] = tuple(float(x) for x in TABLE_RUNS[name]["printed"])
        else:
            _ORBITS[key] = tuple(float(x) for x in table_orbit(name, spectrum(), seed=LOCKED_SEED))
    return _ORBITS[key]


def system(name, convention="paper", q=None, a=None, seed=None, **kwargs):
    """``(MasterSystem, c0)`` of a run: Leaver spectrum, the five states with
    ``n <= 2``, BH on the |211> threshold, and the initial state of Sec. 5.1
    (eqn:adiabatic-elimination in its explicit form for the locked runs --
    ``seed`` selects another mode of ``MasterSystem.locked_initial_state`` --
    and the orbit-aligned eigenstate ``|2 1 m'_0>`` for the unlocked ones).
    ``q``/``a`` override the convention (used by the sensitivity scans)."""
    from gravatom.master import MasterSystem
    q0, a0 = orbit(name, convention)
    q = q0 if q is None else q
    a = a0 if a is None else a
    sy = MasterSystem(_f(name, "alpha0"), _f(name, "X0"), q, a, cos_beta0=_f(name, "cos_beta0"),
                      spectrum=spectrum(), basis=2, **kwargs)
    if RUNS[name]["regime"] == "locked":
        c0 = sy.locked_initial_state(mode=LOCKED_SEED if seed is None else seed)
    else:
        c0 = sy.unlocked_initial_state()
    return sy, c0


_BASIS = None


def _basis():
    """The five hydrogenic states with ``n <= 2`` (Sec. 5.1)."""
    global _BASIS
    if _BASIS is None:
        from gravatom.algebra import Basis
        _BASIS = Basis(2)
    return _BASIS


def initial_columns(name, q, a, c0=None):
    """The parameter columns of Table 1 for the orbit ``(q, a)``, from their definitions.

    Independent of ``gravatom.timescales`` and of the recipes: the Leaver
    threshold, ``E_211 - E_210`` and ``Gamma_210`` are read directly from the
    spectrum; ``L_*`` is eqn:orbital-definitions and ``T_tidal`` eqn:T_tidal,
    with ``e = 0`` and ``M_0 = 1``.  ``Sc0`` is the cloud spin of the pure
    state, ``X_0 M_0^2/alpha_0``; ``Sc0_state`` is ``|S_c,0|`` of the initial
    amplitudes ``c0`` (eqn:cloud-observables; default: those of
    :func:`system`), and ``B0`` is built with it.
    """
    sp = spectrum()
    al, X0 = _f(name, "alpha0"), _f(name, "X0")
    at0 = float(sp.threshold(2, 1, 1, al))                       # Gamma_211 = 0
    S0, Sc0 = at0, X0 / al                                       # M_0 = 1; eqn:cloud-observables with m = 1
    L = math.sqrt(q * q * (1.0 + X0) ** 3 * a / (1.0 + q))       # eqn:orbital-definitions, e = 0
    T_lt = 1.0 / float(sp.dE(2, 1, 1, 0, al, at0))               # eqn:T_lt (definition)
    T_tidal = al**3 * a**3 / (q * (1.0 + X0))                    # eqn:T_tidal, M_0 = 1, e = 0
    T_abs = 1.0 / abs(float(sp.Gamma(2, 1, 0, al, at0)))         # eqn:T_abs
    if c0 is None:
        c0 = system(name, q=q, a=a)[1]
    Sc_state = float(np.linalg.norm([np.real(np.conj(c0) @ (Li @ c0)) for Li in _basis().L])) * X0 / al
    gamma_dS = (2.0 + 1.5 * q) / a**3                            # eqn:geodetic, e = 0
    return dict(q=q, a=a, c0=c0, atilde0=at0, S0=S0, Sc0=Sc0, Sc0_state=Sc_state, L=L, B0=(S0 + Sc_state) / L,
                B0_pure=(S0 + Sc0) / L, Sc0_over_L=Sc0 / L, S0_over_L=S0 / L, ratio=T_lt / T_tidal, T_lt=T_lt,
                T_tidal=T_tidal, T_abs=T_abs, a_over_rc=a * al**2, gamma_dS=gamma_dS,
                geodetic_ratio=gamma_dS * S0 * T_lt)


def locked_model(name, convention="paper", q=None, a=None, J="printed", splitting="linear", **kwargs):
    """``gravatom.locked.Locked`` for a locked run: Leaver decay rates and
    threshold and the analytic eqn:kappa (the choices stated in Sec. 5.1).

    ``J="printed"`` and ``splitting="linear"`` (the defaults of this function)
    are the equations of Sec. 3 as printed; the reduced curves and endpoints
    of the paper's figures use ``J="seeded"`` and ``splitting="spectrum"``
    (see the module docstring and :func:`reduced_locked`)."""
    from gravatom.locked import Locked
    if J not in ("seeded", "printed"):
        raise ValueError("J must be 'seeded' or 'printed'")
    q0, a0 = orbit(name, convention)
    kw = dict(spectrum=spectrum(), kappa="analytic", splitting=splitting,
              initial_K="seeded" if J == "seeded" else None)
    kw.update(kwargs)
    return Locked(_f(name, "alpha0"), _f(name, "X0"), _f(name, "cos_beta0"), q0 if q is None else q,
                  a0 if a is None else a, **kw)


def unlocked_model(name, convention="paper", q=None, a=None, **kwargs):
    """``gravatom.unlocked.Unlocked`` for an unlocked run (Leaver spectrum)."""
    from gravatom.unlocked import Unlocked
    q0, a0 = orbit(name, convention)
    return Unlocked(_f(name, "alpha0"), _f(name, "X0"), _f(name, "cos_beta0"), q0 if q is None else q,
                    a0 if a is None else a, spectrum=spectrum(), **kwargs)


def T_align0(name, convention="paper", q=None, a=None):
    """``T_align,0``, the unit of the time axis of Fig. 4: eqn:T_align evaluated
    at the initial state of a locked run,

        T_depl  = m_a/(2 C_1^2) (1 + S_c/S - Omega_z T_lt)^2 T_abs (T_tidal/T_lt)^2 ,
        T_align = (1 + S/S_c)/(1 +- B) T_depl ,

    with every ingredient taken at ``t = 0``:

    * ``T_abs,0 = 1/|Gamma_210|`` and ``T_lt,0 = 1/(E_211 - E_210)`` from the
      Leaver spectrum on the |211> threshold at ``alpha_0`` (not the analytic
      eqn:T_lt and eqn:T-abs-explicit), ``T_tidal,0`` from eqn:T_tidal;
    * ``S = S_0`` on the threshold and ``S_c = X_0 M_0^2/alpha_0`` (the pure
      state ``|211>``); ``B = (S + S_c)/L_*``; ``C_1 = 9/sqrt(2)``, ``m_a = 1``;
    * ``Omega_z`` from eqn:Omega-z-locked at ``cos(beta) = +1`` and the upper
      sign for the runs that start with ``cos(beta_0) > 0``; at
      ``cos(beta) = -1`` and the lower sign (``B -> -B``, Sec. 3.6) for the
      run that starts with ``cos(beta_0) < 0``.
    """
    lk = locked_model(name, convention, q, a)
    branch = 1 if lk.cosbeta0 > 0 else -1
    return float(lk.T_align(lk.X0, branch))


def T_ref(name, convention="paper", q=None, a=None):
    """Time unit of the figures, in units of ``M_0``: ``T_align,0`` (locked runs,
    :func:`T_align0`) or ``T_abs,0`` (unlocked runs, eqn:T_abs on the |211>
    threshold at ``alpha_0`` with the Leaver spectrum)."""
    if RUNS[name]["regime"] == "locked":
        return T_align0(name, convention, q, a)
    from gravatom import timescales as ts
    return float(ts.T_abs(_f(name, "alpha0"), 2, 1, None, 1.0, spectrum()))


# ---------------------------------------------------------------------------
# numerical settings
# ---------------------------------------------------------------------------
def settings(name, fast=False, **overrides):
    """Integration settings of a run (everything that enters the cache key).

    Locked runs: BH frame (eqn:master-ca), ``rtol = 1e-10``, output on a
    logarithmic grid in ``t/T_align,0``; initial state ``init`` = mode of
    ``MasterSystem.locked_initial_state``.  Unlocked runs: the gauge-free
    inertial formulation (it passes through ``beta = 0, pi``, which every
    unlocked run reaches), ``rtol = 1e-10``, output on a logarithmic grid in
    ``t/T_abs,0`` refined by a uniform grid that resolves the orbit flips; the
    run stops when the system is aligned (``sin(beta) < 1e-6`` with
    ``cos(beta) > 0``) or the cloud is exhausted (``X < 1e-8 X_0``).

    Optional keys, used by the variants of the robustness and sensitivity
    studies (absent from the default settings): ``rotation`` (orientation of
    the fixed axes of an inertial run), ``seed_tilt`` (extra cloud-orbit tilt
    of the initial state), ``geodetic=False`` (``gamma_dS = 0``).

    ``fast=True`` is a smoke test (looser tolerance, coarser output): its
    results are labelled as such and are not the published-quality runs.
    The unlocked runs stay at ``rtol = 1e-9`` (about 6 CPU minutes instead of
    7.5): the orbit flips are an instability seeded by a small physical
    nutation, which a looser tolerance damps numerically.
    """
    if RUNS[name]["regime"] == "locked":
        s = dict(frame="bh", rtol=1e-10, t_max=25.0, t_first=1e-5, n_log=700, lin_dt=None, lin_max=None,
                 sin_stop=1e-6, align_stop=None, X_floor_rel=1e-8, phase_gauge="parallel", c_rel=1e-3,
                 init=LOCKED_SEED)
        if fast:
            s.update(rtol=1e-8, n_log=250)
    else:
        s = dict(frame="inertial", rtol=1e-10, t_max=130.0, t_first=1e-5, n_log=700, lin_dt=0.02, lin_max=60.0,
                 sin_stop=1e-6, align_stop=1e-6, X_floor_rel=1e-8, phase_gauge="parallel", c_rel=1e-3,
                 init="eigenstate-orbit")
        if fast:
            # NOT looser than 1e-9: at rtol = 1e-7 the explicit integrator damps the cloud-orbit nutation that
            # seeds the orbit flips, and orbit flip #1 does not happen at all (figures/fig5 --robustness)
            s.update(rtol=1e-9, n_log=250, lin_dt=0.1)
    s["fast"] = bool(fast)
    s.update(overrides)
    return s


def time_grid(s):
    """Output times in units of the reference time, from the settings ``s``."""
    t = np.geomspace(s["t_first"], s["t_max"], int(s["n_log"]))
    if s.get("lin_dt"):
        lin = np.arange(1, int(round(min(s["lin_max"], s["t_max"]) / s["lin_dt"])) + 1) * s["lin_dt"]
        t = np.unique(np.concatenate([t, lin]))
    return t[t <= s["t_max"]]


# ---------------------------------------------------------------------------
# cache
# ---------------------------------------------------------------------------
def cache_dir(path=None):
    if path is None:
        path = os.environ.get("GRAVATOM_RUN_CACHE") or os.path.join(FIGURES, "output", "runs")
    os.makedirs(path, exist_ok=True)
    return path


def _source_hash():
    """Hash of the integrator sources *as code* (stored in the cache file; not part of the key):
    the syntax trees of the modules with the docstrings removed, so that comments, docstrings and
    formatting do not enter."""
    import ast
    h = hashlib.sha1()
    for fn in ("master.py", "_master_kernels.py", "_master_dop853.py", "algebra.py", "leaver.py"):
        with open(os.path.join(REPO, "gravatom", fn), "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and body
                    and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                body[0].value.value = ""
        h.update(ast.dump(tree).encode())
    return h.hexdigest()[:16]


def _spec(name, convention, s, q=None, a=None, tag=None):
    """Complete, JSON-serialisable description of one integration (hashed into the cache key)."""
    q0, a0 = orbit(name, convention)
    q = q0 if q is None else float(q)
    a = a0 if a is None else float(a)
    tref = T_ref(name, convention, q, a)
    tu = time_grid(s)
    spec = dict(
        name=name, convention=convention if tag is None else tag, regime=RUNS[name]["regime"],
        alpha0=_f(name, "alpha0"), X0=_f(name, "X0"), cos_beta0=_f(name, "cos_beta0"), q=q, a_orb=a, ecc=0.0,
        basis=2, spectrum=_spectrum_id(), T_ref=tref, settings=dict(s),
        t_eval_sha1=hashlib.sha1(np.ascontiguousarray(tu * tref).tobytes()).hexdigest()[:16],
        cache_version=CACHE_VERSION)
    key = hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]
    spec["key"] = key
    return spec


def _path(spec, cdir):
    return os.path.join(cdir, f"{spec['name']}__{spec['convention']}__{spec['key']}.npz")


def _execute(job):
    """Worker: integrate one run and write it to the cache.  Returns a summary dict."""
    spec, path = job
    from gravatom.master import MasterSystem
    name, s = spec["name"], spec["settings"]
    sy = MasterSystem(spec["alpha0"], spec["X0"], spec["q"], spec["a_orb"], cos_beta0=spec["cos_beta0"],
                      spectrum=spectrum(), basis=spec["basis"], geodetic=bool(s.get("geodetic", True)))
    locked = spec["regime"] == "locked"
    c0 = sy.locked_initial_state(mode=s["init"]) if locked else sy.unlocked_initial_state()
    t_eval = time_grid(s) * spec["T_ref"]
    rotation = None
    if s.get("rotation"):            # orientation of the fixed axes of an inertial run: Euler angles (z, y, z)
        from gravatom.algebra import rotation_matrix
        e1, e2, e3 = s["rotation"]
        rotation = rotation_matrix("z", e1) @ rotation_matrix("y", e2) @ rotation_matrix("z", e3)
    if s.get("seed_tilt"):           # extra cloud-orbit tilt (rad) about the node line, added to the initial state
        c0 = sy.basis.rotation_operator(euler=(0.0, float(s["seed_tilt"]), 0.0)) @ c0
        c0 = c0 / np.linalg.norm(c0)
    t0 = time.process_time()
    sol = sy.integrate(c0, t_eval=t_eval, frame=s["frame"], rtol=s["rtol"], c_rel=s["c_rel"],
                       X_floor=s["X_floor_rel"] * spec["X0"], sin_stop=s["sin_stop"], align_stop=s["align_stop"],
                       phase_gauge=s["phase_gauge"], rotation=rotation)
    cpu = time.process_time() - t0
    sol.info["run"] = dict(spec)
    sol.info["source_hash"] = _source_hash()
    sol.info["cpu_seconds"] = cpu
    tmp = path + ".tmp.npz"
    sol.save(tmp)
    os.replace(tmp, path)
    return dict(name=name, path=path, cpu=cpu, steps=sol.info["n_steps"], message=sol.info["message"])


def require_numba(names, force=False):
    """Stop with a clear message if an unlocked run would be integrated without numba."""
    from gravatom.master import HAVE_NUMBA
    if HAVE_NUMBA or force or not any(RUNS[n]["regime"] == "unlocked" for n in names):
        return
    raise SystemExit(
        "\nERROR: the unlocked runs of Table 1 take 2e6-6e7 integration steps and are practical only\n"
        "with the numba kernels of gravatom (a few CPU minutes each; the pure-Python fallback would\n"
        "need hours to days).  numba is not available (or GRAVATOM_NO_NUMBA is set).\n"
        "Install numba (pip install numba), or pass --force to run anyway.\n")


def get(names=ALL, convention="paper", fast=False, recompute=False, jobs=6, cache=None, force=False,
        verbose=True, variants=None, overrides=None):
    """Master-equation solutions of the runs ``names``: ``{name: Solution}``.

    Cached runs are loaded; missing ones are integrated in parallel processes
    (at most ``jobs``) and written to the cache.  ``variants`` is an optional
    list of extra integrations ``dict(name=, tag=, q=, a=, **settings)`` (used
    by the sensitivity and robustness studies); their solutions are returned
    under the key ``(name, tag)``.  ``overrides`` are settings applied to all
    the runs of ``names``.
    """
    from gravatom.master import Solution
    cdir = cache_dir(cache)
    todo, where = [], {}
    for name in names:
        spec = _spec(name, convention, settings(name, fast, **(overrides or {})))
        where[name] = (spec, _path(spec, cdir))
    for v in variants or []:
        v = dict(v)
        name, tag = v.pop("name"), v.pop("tag")
        q, a = v.pop("q", None), v.pop("a", None)
        conv = v.pop("convention", convention)
        spec = _spec(name, conv, settings(name, fast, **v), q, a, tag=tag)
        where[(name, tag)] = (spec, _path(spec, cdir))
    for key, (spec, path) in where.items():
        if recompute or not os.path.exists(path):
            todo.append((spec, path))
    if todo:
        require_numba([spec["name"] for spec, _ in todo], force)
        n_proc = max(1, min(int(jobs), len(todo), os.cpu_count() or 1))
        if verbose:
            mode = "FAST (smoke test)" if fast else "full accuracy"
            print(f"integrating {len(todo)} run(s) in {n_proc} process(es) [{mode}] -> {cdir}", flush=True)
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ.setdefault(var, "1")
        t0 = time.time()
        # the longest runs first
        todo.sort(key=lambda j: (j[0]["regime"] == "unlocked", "flip-1" in j[0]["name"], "flip" in j[0]["name"]),
                  reverse=True)
        if n_proc == 1:
            results = [_execute(j) for j in todo]
        else:
            import concurrent.futures as cf
            import multiprocessing as mp
            results = []
            with cf.ProcessPoolExecutor(max_workers=n_proc, mp_context=mp.get_context("spawn")) as ex:
                futs = [ex.submit(_execute, j) for j in todo]
                for fu in cf.as_completed(futs):
                    r = fu.result()
                    results.append(r)
                    if verbose:
                        print(f"   done {os.path.basename(r['path']):58s} {r['steps']:>10d} steps "
                              f"{r['cpu']:7.1f} s CPU   [{r['message']}]", flush=True)
        if verbose:
            print(f"   total {sum(r['cpu'] for r in results):.1f} s CPU, {time.time() - t0:.1f} s wall", flush=True)
    out = {}
    src = _source_hash()
    for key, (spec, path) in where.items():
        sol = Solution.load(path)
        if verbose and sol.info.get("source_hash") != src:
            print(f"   note: {os.path.basename(path)} was computed with a different version of the gravatom "
                  "sources (use --recompute to refresh)")
        out[key] = sol
    return out


# ---------------------------------------------------------------------------
# reduced equations
# ---------------------------------------------------------------------------
def seeded_cos_beta0(name, convention="paper", q=None, a=None):
    """Left end of the reduced curve of a locked run, and the angular momentum
    of its initial state.

    The locked runs start from eqn:adiabatic-elimination, whose cloud carries
    the equatorial spin ``S_c,x ~ -T_lt tau_y`` (Sec. 3.4).  The conserved
    total angular momentum of the run is therefore not eqn:J-locked-initial
    (which assumes ``S_c`` parallel to ``S``) but that of the seeded state.
    Inserted in eqn:cosbeta-reduced as printed, its invariant ``K`` (eqn:Scons)
    gives at ``X = X_0``

        cos(beta) = [K_seeded - (S_0 + S_c0)^2/(2 L_*)] / (S_0 + S_c0) ,

    which is returned together with a dictionary of the ingredients:
    ``K_seeded, J_seeded, Sc`` from the literal eqn:cloud-observables on the
    initial amplitudes of the master run, ``K_model`` from the three-state
    formula of ``gravatom.locked.Locked.seed_state`` (two independent
    evaluations), ``J_printed`` from eqn:J-locked-initial, and
    ``Sx_formula = -T_lt tau_y`` with eqn:tau_y_simple.
    """
    sy, c0 = system(name, convention, q, a)
    Q = sy.bh_quantities(c0, 1.0, sy.S0, sy.beta0, exact_spectrum=True)
    lk = locked_model(name, convention, q, a, J="seeded")
    Sig0 = lk.Sigma0
    c_eff = (Q["K"] - 0.5 * Sig0**2 / sy.L_star) / Sig0
    J_printed = math.sqrt(sy.L_star**2 + Sig0**2 + 2 * sy.L_star * Sig0 * math.cos(sy.beta0))   # eqn:J-locked-initial
    return float(c_eff), dict(K_seeded=float(Q["K"]), J_seeded=float(Q["J"]), J_printed=J_printed,
                              K_model=float(lk.K), cos_beta_start_model=float(lk.cosbeta_start),
                              Sc=np.array(Q["Sc"]), Sigma0=Sig0, L_star=sy.L_star,
                              Sx_formula=float(lk.S_perp(lk.X0, lk.cosbeta0)))


def reduced_locked(name, convention="paper", J="seeded", splitting="spectrum", q=None, a=None, t_max=None,
                   n_out=600, **kwargs):
    """Reduced locked flow of Sec. 3.4 (eqn:dotX-reduced with eqn:cosbeta-reduced),
    evaluated as in Sec. 5.1: Leaver decay rates and threshold, analytic eqn:kappa,
    ``T_lt = 1/(E_211 - E_210)`` from the Leaver spectrum.

    ``J="seeded"``  (default; what Fig. 4 shows): the conserved ``J`` is that of
                    the seeded initial state of the master run
                    (``Locked(initial_K="seeded")``);
    ``J="printed"`` eqn:J-locked-initial as printed (``S_c`` parallel to ``S``).

    ``splitting="spectrum"`` (default; what Fig. 4 shows) the amplitude of
                    ``|b_2>`` uses the Leaver value of ``E_a - E_b2``;
    ``splitting="linear"``  eqn:locked-populations as printed (``E_a - E_b2 = 2/T_lt``).

    Returns the ``SimpleNamespace`` of ``Locked.integrate`` (``t, X, cosbeta,
    atilde, M, ...``, ``final``) with ``model`` (the ``Locked`` object),
    ``T_align0`` and ``cos_beta0_eff`` (the left end of the curve) added.
    """
    lk = locked_model(name, convention, q, a, J=J, splitting=splitting, **kwargs)
    tref = T_align0(name, convention, q, a)
    t_max = 25.0 * tref if t_max is None else t_max
    t_eval = np.concatenate([[0.0], np.geomspace(1e-5 * tref, t_max, n_out)])
    red = lk.integrate(t_max=t_max, t_eval=t_eval)
    red.model, red.T_align0, red.cos_beta0_eff = lk, tref, float(lk.cosbeta_start)
    return red


def reduced_unlocked(name, convention="paper", q=None, a=None, t_max=None, n_out=600, **kwargs):
    """Single-state reduction of Sec. 4.2 (eqn:dotX-unlocked, eqn:dotS-unlocked,
    eqn:unlocked-beta-X) with the Leaver widths.  Returns the namespace of
    ``Unlocked.integrate`` with ``model`` and ``T_abs0`` added."""
    un = unlocked_model(name, convention, q, a, **kwargs)
    tref = T_ref(name, convention, q, a)
    t_max = 130.0 * tref if t_max is None else t_max
    t_eval = np.concatenate([[0.0], np.geomspace(1e-5 * tref, t_max, n_out)])
    red = un.integrate(t_max=t_max, t_eval=t_eval)
    red.model, red.T_abs0 = un, tref
    return red


# ---------------------------------------------------------------------------
# predicted final states (Secs. 3.5 and 4.3)
# ---------------------------------------------------------------------------
def predicted_final_state(name, convention="paper", J="seeded", q=None, a=None, reduced=None):
    """Final state predicted for a run: ``dict(X_f, cos_beta_f, M_f, atilde_f, outcome, how)``.

    Locked runs (Sec. 3.5): eqn:Xf-locked / eqn:betaf-locked on the Leaver
    threshold, with the ``J`` of the seeded initial state (``J="seeded"``,
    the stars of Fig. 4) or with the explicit eqn:J-locked-initial
    (``J="printed"``).

    Unlocked runs (Sec. 4.3; the stars of Fig. 5):
    alignment      eqn:Xf-locked with eqn:J-unlocked on the ``J - L_*`` branch of eqn:branches;
    exhaustion     endpoint of the reduced equations of Sec. 4.2
                   (eqn:unlocked-exhausted-endpoint needs the integrated ``S_f``);
    orbit flip #1  ``J - L_*`` branch, *conditional on the system reaching alignment*
                   (the initial state is in the undetermined region of Sec. 4.3);
    orbit flip #2  the endpoint arguments give cloud exhaustion; with the
                   ``J + L_*`` branch unstable the system must align:
                   ``X_f = 0``, ``cos(beta_f) = 1``, ``S_f = J - L_*``.
    """
    from gravatom.locked import OUTCOME_NAMES
    if RUNS[name]["regime"] == "locked":
        lk = locked_model(name, convention, q, a, J=J)
        fs = lk.final_state()
        Mf = (1.0 + lk.X0) / (1.0 + fs.X_f)
        return dict(X_f=float(fs.X_f), cos_beta_f=float(fs.cosbeta_f), M_f=Mf, atilde_f=float(lk.thr(lk.alpha0 * Mf)),
                    outcome=OUTCOME_NAMES[int(fs.outcome)],
                    how="Sec. 3.5, J of the seeded state" if J == "seeded" else "Sec. 3.5, eqn:J-locked-initial")
    un = unlocked_model(name, convention, q, a)
    fs = un.final_state()
    L = un.L_phys
    Jtot = un.J_over_L * L                                    # eqn:J-unlocked
    Mtot = 1.0 + un.X0
    label = RUNS[name]["label"]
    cls = OUTCOME_NAMES[int(fs.outcome)]
    if label in ("alignment", "orbit flip #1"):
        Xf = float(fs.X_f_align)                              # eqn:Xf-locked on the J - L_* branch
        Mf = Mtot / (1.0 + Xf)
        from gravatom.locked import ThresholdCurve
        thr = ThresholdCurve(spectrum(), 2, 1, 1, alpha_range=(un.alpha0 * 0.999, un.alpha0 * Mtot * 1.001))
        return dict(X_f=Xf, cos_beta_f=1.0, M_f=Mf, atilde_f=float(thr(un.alpha0 * Mf)), outcome=cls,
                    how="J - L_* branch" + (" (conditional on alignment)" if label != "alignment" else ""))
    if label == "exhaustion":
        red = reduced_unlocked(name, convention, q, a) if reduced is None else reduced
        return dict(X_f=0.0, cos_beta_f=float(red.cosbeta[-1]), M_f=Mtot, atilde_f=float(red.atilde[-1]), outcome=cls,
                    how="endpoint of the reduced equations of Sec. 4.2")
    return dict(X_f=0.0, cos_beta_f=1.0, M_f=Mtot, atilde_f=float((Jtot - L) / Mtot**2), outcome=cls,
                how="exhausted and aligned (S_f = J - L_*)")


def is_cached(names, convention="paper", fast=False, cache=None):
    """True if every run of ``names`` is in the cache under ``convention``."""
    cdir = cache_dir(cache)
    return all(os.path.exists(_path(_spec(n, convention, settings(n, fast)), cdir)) for n in names)


# ---------------------------------------------------------------------------
# small helpers shared by the scripts
# ---------------------------------------------------------------------------
def final_state(sol):
    """Final state of a master run: ``dict(X_f, cos_beta_f, atilde_f, M_f, t_end, status)``.
    ``cos_beta_f`` is the nutation average over the last stored interval."""
    return dict(X_f=float(sol.X[-1]), cos_beta_f=float(sol.cos_beta_mean[-1]), atilde_f=float(sol.atilde[-1]),
                M_f=float(sol.M[-1]), t_end=float(sol.t[-1]), status=sol.info["message"])


def conservation(sol):
    """Maximum relative deviations of ``M + M_c``, ``|J|`` and ``K`` over all accepted steps."""
    c = sol.info["conservation"]
    return dict(M_tot=c["M_tot"], J=c["J"], K=c["K"])


def summary_line(name, sol):
    i, c = sol.info, sol.info["conservation"]
    f = final_state(sol)
    return (f"{name:22s} {i['frame']:8s} rtol={i['rtol']:.0e} steps={i['n_steps']:>9d} "
            f"cpu={i.get('cpu_seconds', i.get('cpu_time', float('nan'))):6.1f}s  "
            f"X_f={f['X_f']:.6f} cos_b_f={f['cos_beta_f']:+.5f}  "
            f"dM={c['M_tot']:.1e} dJ={c['J']:.1e} dK={c['K']:.1e}  [{i['message']}]")


def add_arguments(ap):
    """Command-line options shared by the Table 1 / Fig. 4 / Fig. 5 scripts."""
    ap.add_argument("--out", default=os.path.join(FIGURES, "output"), help="output directory (default figures/output/)")
    ap.add_argument("--cache", default=None, help="run cache directory (default figures/output/runs/)")
    ap.add_argument("--recompute", action="store_true", help="ignore the cache and integrate again")
    ap.add_argument("--fast", action="store_true",
                    help="smoke test: looser tolerance and coarser output (NOT the published-quality runs)")
    ap.add_argument("--jobs", type=int, default=6, help="maximum number of parallel processes (default 6)")
    ap.add_argument("--convention", choices=CONVENTIONS, default="paper",
                    help="how (q, a) are fixed: 'paper' (default) = the recipes that define the runs, evaluated with "
                         "the Leaver spectrum; 'printed' = the rounded (q, a) of Table 1")
    ap.add_argument("--force", action="store_true", help="run the unlocked integrations even without numba")
    return ap


# ---------------------------------------------------------------------------
# plotting helpers shared by Figs. 4 and 5 (four panels: X(t), cos beta(t),
# the (M/M_0, atilde) plane and the (X, cos beta) plane)
# ---------------------------------------------------------------------------
GRID_COLOR = (0.75, 0.75, 0.75)
LW_MASTER, LW_REDUCED, LW_THRESHOLD, LW_BOUNDARY = 1.2, 0.45, 0.8, 0.6


def four_panel_figure(page_pt, boxes_pt):
    """Figure with the geometry of the published Figs. 4-5.

    ``page_pt = (width, height)`` of the published PDF and ``boxes_pt`` maps
    ``"TL", "TR", "BL", "BR"`` to the axes frame ``(x0, x1, y_top, y_bottom)``
    in PDF points measured from the top-left corner of the page.
    """
    import matplotlib.pyplot as plt
    W, H = page_pt
    fig = plt.figure(figsize=(W / 72.0, H / 72.0))
    axes = {}
    for key, (x0, x1, yt, yb) in boxes_pt.items():
        ax = fig.add_axes([x0 / W, 1.0 - yb / H, (x1 - x0) / W, (yb - yt) / H])
        ax.set_axisbelow(True)
        ax.grid(True, which="major", color=GRID_COLOR, linewidth=0.3, linestyle=(0, (7, 5)))
        if key.endswith("R"):                         # right-hand panels: cos(beta) axis on the right
            ax.yaxis.tick_right()
            ax.yaxis.set_label_position("right")
        ax.tick_params(which="both", top=False, right=key.endswith("R"), left=key.endswith("L"))
        axes[key] = ax
    return fig, axes


def log_time_axis(ax, lo, hi, hide=()):
    """Logarithmic time axis with tick labels ``10^{-2}, 10^{-1}, 1, 10, 10^2`` (``hide``: decades without label)."""
    import matplotlib.ticker as mt
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(mt.LogLocator(base=10, numticks=12))
    ax.xaxis.set_minor_locator(mt.LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
    ax.xaxis.set_minor_formatter(mt.NullFormatter())

    def fmt(v, pos=None):
        e = int(round(math.log10(v)))
        if any(abs(v - h) < 1e-9 * h for h in hide):
            return ""
        return {0: r"$1$", 1: r"$10$"}.get(e, rf"$10^{{{e}}}$")
    ax.xaxis.set_major_formatter(mt.FuncFormatter(fmt))


def plain_ticks(axis, ticks, fmt="{:g}"):
    """Fixed ticks with plain mathtext labels (``0`` for zero, proper minus signs)."""
    import matplotlib.ticker as mt
    axis.set_major_locator(mt.FixedLocator(list(ticks)))
    axis.set_major_formatter(mt.FuncFormatter(
        lambda v, pos=None: r"$0$" if abs(v) < 1e-12 else "$" + fmt.format(v).replace("-", r"{-}") + "$"))


def draw_initial(ax, x, y, color="black", zorder=8):
    """Open circle: initial state."""
    return ax.plot([x], [y], marker="o", ms=4.2, mfc="white", mec=color, mew=0.6, ls="none", zorder=zorder,
                   clip_on=False)[0]


def draw_star(ax, x, y, color, zorder=9):
    """Filled star with a thin black edge: predicted endpoint."""
    return ax.plot([x], [y], marker="*", ms=8.2, mfc=color, mec="black", mew=0.35, ls="none", zorder=zorder,
                   clip_on=False)[0]


def crossing(x, y, level, which=0):
    """Abscissa of the ``which``-th crossing of ``y(x)`` through ``level`` (linear interpolation; NaN if none)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    s = np.sign(y - level)
    idx = np.where(s[:-1] * s[1:] < 0)[0]
    if len(idx) <= which:
        return float("nan")
    i = idx[which]
    return float(x[i] + (level - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
