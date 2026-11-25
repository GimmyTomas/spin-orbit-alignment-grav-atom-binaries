r"""Direct integration of the master equations (Sec. 2.9 of the paper).

The closed system eqn:master-ca ... eqn:master-varphi for the cloud amplitudes,
the BH mass and spin, the obliquity and the azimuth is integrated in three
independent formulations, selected with ``frame=``:

``"bh"``
    eqn:master-ca for the BH-frame amplitudes ``c_a``, with eqn:master-Mdot,
    eqn:master-Sdot, eqn:master-beta, eqn:master-varphi, the torques
    eqn:torques and eqn:tidal-torques, and ``Omega_z`` from eqn:Omega-z,
    exactly as printed.

``"orbit"``
    eqn:master-cprime for the orbit-frame amplitudes ``c_a'``, with
    ``H' = d^+ H d``, ``Vbar' = d^+ Vbar d`` and ``Omega'`` from
    eqn:Omega-x-prime ... eqn:Omega-z-prime, exactly as printed.

``"inertial"``
    A gauge-free formulation in fixed external axes, derived below.  It has no
    ``1/sin(beta)`` coordinate singularity and therefore passes through
    ``beta = 0`` and ``pi``; it does not use ``Omega_z``, eqn:master-beta or
    eqn:master-varphi at all, so its agreement with the other two is an
    independent test of the frame bookkeeping of Secs. 2.7--2.8.

Units and variables
-------------------
``G = c = hbar = 1`` and ``M_0 = 1``: ``mu = alpha_0``, ``alpha(t) = mu M(t)``,
``atilde = S/M^2``.  The amplitudes are unit-normalised at ``t = 0``:
``M_c = M_c0 sum|c_a|^2`` with ``M_c0 = X_0``, ``S_c = (M_c0/mu) <c|L|c>``
(eqn:cloud-observables).  ``M_* = q (M + M_c)``, the semi-major axis, the
eccentricity and hence ``L_*`` (eqn:orbital-definitions) and ``gamma_dS``
(eqn:geodetic) are constants.  The tidal matrix eqn:Vbar-quad depends on time
through ``M``: its prefactor is ``M_* mu r_c^2 / (4 a^3 (1-e^2)^{3/2})`` with
``r_c = M/alpha^2 = 1/(mu^2 M)``, i.e. it scales as ``M^-2``.

Only energy *differences* matter.  The common fast phase is removed by
subtracting the energy ``E_ref(alpha, atilde)`` of the dominant state from all
diagonal entries; splittings inside a multiplet are taken from
``spectrum.dE`` (no cancellation).  On top of this, the default
``phase_gauge="parallel"`` removes the residual global phase rotation,
``dc/dt -> dc/dt - i Im(<c|dc/dt>)/<c|c> c``, which changes no observable
(everything on the right-hand side is bilinear in ``c^*, c``) but makes the
amplitudes of a quasi-stationary cloud quasi-static.

Derivation of the inertial formulation
--------------------------------------
Let ``e_1, e_2, e_3`` be fixed external axes and ``|psi>`` the wavefunction
expanded on hydrogenic states quantised along ``e_3``.  Sec. 2.4 gives the
Schroedinger equation in the freely falling frame,
``d|psi>/dt = -i (H_ff + Vbar_ff) |psi>``; that frame precesses with respect
to the external axes with the geodetic angular velocity
``Omega_dS = gamma_dS L_*`` (eqn:geodetic), which Sec. 2.5 describes with the
spin-orbit Hamiltonian ``H_dS = gamma_dS L_* . (S + S_c)``.  Its action on the
cloud is the rotation generator ``gamma_dS L_* . L``, so that in the external
axes

    d|psi>/dt = -i [ H_0(S_hat) + Vbar(L_hat_*) + gamma_dS L_* . L ] |psi> ,

where

* ``H_0(S_hat) = U diag(E_a - E_ref + i Gamma_a) U^+`` is the isolated-BH
  Hamiltonian, diagonal in the basis quantised along the instantaneous spin:
  ``U`` is any rotation operator taking ``e_3`` to ``S_hat`` (the choice of
  the third Euler angle drops out).  The frequencies are evaluated at the
  instantaneous ``alpha = mu M`` and ``atilde = |S|/M^2``;
* ``Vbar(L_hat_*)`` is eqn:Vbar-quad for the instantaneous orbital axis.

The classical vectors follow eqn:dotS and eqn:dotL,

    dS/dt   =  tau   + gamma_dS L_* x S ,
    dL_*/dt = -tau_* + gamma_dS (S + S_c) x L_* ,
    dM/dt   = -2 M_c0 <psi| Im H_0 |psi>                          (eqn:dotM)

with the operator form of the torques, eqn:cloud-spin-fluxes,

    tau   = -(M_c0/mu) [ i <psi|[Re H_0, L]|psi> + <psi|{Im H_0, L}|psi> ] ,
    tau_* =  (M_c0/mu)   i <psi|[Vbar, L]|psi> ,

where ``L`` are the standard matrices in the fixed basis.  Then
``d(S + S_c + L_*)/dt = 0`` identically, ``|L_*|`` is conserved because
``[Vbar, L_hat_* . L] = 0``, and ``M + M_c`` is conserved.  No frame angular
velocity appears; the obliquity is ``cos(beta) = S_hat . L_hat_*`` and the
azimuth ``varphi`` is the accumulated rotation of the projection of ``S_hat``
on the plane orthogonal to the constant ``J``.  BH-frame amplitudes are
recovered a posteriori as ``c = U(R)^+ psi`` with ``R = [x y z]`` the
node-locked triad of eqn:axes.

Integrator
----------
The system is oscillatory rather than dissipative: the fast eigenfrequencies
(hyperfine splitting ``1/T_lt`` in the BH frame, tidal splitting
``C/T_tidal`` and the cloud--orbit nutation ``~ C (1 + S_c/L_*)/T_tidal`` in
the unlocked regime) are imaginary and are damped only on the much longer
absorption time.  Implicit (L-stable) methods damp under-resolved fast modes
artificially -- and with them the seed of the orbit-flip instability of
Sec. 5.3 -- so the default is an explicit embedded Runge--Kutta pair of order
8(5,3) (``DOP853``) in variables in which a quasi-stationary cloud is
quasi-static: reference energy removed, parallel-transport phase gauge, and a
frame adapted to the regime (``bh`` for locked runs; ``orbit`` or
``inertial`` for unlocked runs; ``inertial`` when ``beta`` reaches 0 or pi).
The step is then limited by stability, ``h ~ 5/omega_fast``, when the fast
modes are not excited, and by accuracy, ``h ~ 1/omega_fast``, when they are.
Interaction-picture variables would not help: they turn the quasi-static
admixtures into oscillating ones.  The local error is controlled relative to
the modulus of each complex amplitude and of each vector (never of an
oscillating Cartesian component).  The loop, including the conservation
monitors evaluated at *every accepted step*, is compiled with numba when
available (``gravatom._master_kernels``, ~0.3 microseconds per right-hand
side); without numba the same equations are integrated through
``scipy.integrate.solve_ivp`` with the literal numpy right-hand side of this
module (~100 microseconds per right-hand side).  ``method="Radau"`` (SciPy)
is offered for locked runs, where the solution is smooth once the initial
transient has decayed; it must not be used for the unlocked/orbit-flip runs.

Global errors grow with the number of steps (phase errors of the fast modes
first).  Slow observables (``M, S, X``, the time-averaged ``cos beta``,
``varphi``, populations in the adapted basis) converge as ``~ rtol`` -- see
the table printed by ``validation/validate_master.py`` -- while pointwise
values of rapidly oscillating quantities should not be compared between runs
at late times.

The complex frequencies are supplied by a spectrum object with the interface
of :mod:`gravatom.spectrum`.  Inside the integrator they are evaluated on
local Chebyshev patches in ``(alpha, atilde)`` (:class:`SpectrumSurrogate`),
rebuilt as the BH moves; the interpolation error is recorded in
``Solution.info``.  States that are neither populated nor coupled to
populated states (``|100>``, ``|200>`` in the basis of Sec. 5.1) are dropped
from the integration by default (``prune=True``) and reported as empty.

Typical use
-----------
>>> from gravatom.master import MasterSystem, table_system
>>> from gravatom.leaver import LeaverTable
>>> sy, c0 = table_system("locked-alignment", spectrum=LeaverTable.load())   # a run of Table 1
>>> sol = sy.integrate(c0, t_max=3e10, frame="bh")       # Solution object
>>> sol.X[-1], sol.cos_beta[-1], sol.conservation

>>> sy = MasterSystem.from_ratios(0.08, 0.01, -0.9, 5.0, q=0.0017)
>>> sol = sy.integrate(sy.unlocked_initial_state(), 100 * sy.timescales()["T_abs"],
...                    frame="inertial", rtol=1e-11, align_stop=1e-6)
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root

from . import _master_kernels as _k
from .algebra import Basis, T_tidal, ms
from .spectrum import Detweiler

__all__ = ["MasterSystem", "Solution", "SpectrumSurrogate", "time_grid", "table_system", "table_orbit",
           "TABLE_RUNS", "UNLOCKED_ORBIT", "HAVE_NUMBA", "FRAMES"]

HAVE_NUMBA = _k.HAVE_NUMBA
FRAMES = {"bh": 0, "orbit": 1, "inertial": 2}


# ============================================================================
# the runs of Table 1
# ============================================================================
#: The orbit shared by the four unlocked runs of Table 1: it is fixed at the
#: run with ``X_0 = X0_ref`` ("orbit flip #2") by ``S_c,0 = Sc0_over_Lstar L_*``
#: and ``T_tidal,0 = Ttidal_over_Tlt T_lt,0``, and used unchanged for the other
#: three runs (``gravatom.timescales.solve_shared_unlocked_orbit``).
UNLOCKED_ORBIT = dict(X0_ref=0.006, Sc0_over_Lstar=2.0, Ttidal_over_Tlt=0.2)

#: The runs of Table 1 (tab:runs).  ``alpha0, X0, cos_beta0`` are the inputs;
#: ``e = 0`` and the BH starts on the |211> threshold.  Locked runs are
#: specified by ``B0`` and ``T_lt,0/T_tidal,0`` (``Tlt_over_Ttidal``), with
#: ``B_0`` built from the cloud spin of the initial state (see
#: :func:`table_system`); the unlocked runs share the orbit
#: :data:`UNLOCKED_ORBIT` (their ``q`` and ``Tlt_over_Ttidal`` entries are the
#: rounded values printed in the table and in Sec. 5.1, kept for reference).
#: ``printed`` are the rounded ``(q, a/M_0)`` of the table and ``final`` is the
#: final state quoted there.
TABLE_RUNS = {
    "locked-alignment": dict(regime="locked", alpha0=0.2, X0=0.08, cos_beta0=0.85, B0=0.04,
                             Tlt_over_Ttidal=0.02, printed=(1.01, 1148.0), final=("X_f", 0.024)),
    "locked-exhaustion": dict(regime="locked", alpha0=0.2, X0=0.08, cos_beta0=0.65, B0=0.04,
                              Tlt_over_Ttidal=0.02, printed=(1.01, 1148.0), final=("cos_beta_f", 0.83)),
    "locked-anti-alignment": dict(regime="locked", alpha0=0.2, X0=0.1, cos_beta0=-0.92, B0=0.04,
                                  Tlt_over_Ttidal=0.02, printed=(1.08, 1180.0), final=("X_f", 0.063)),
    "unlocked-alignment": dict(regime="unlocked", alpha0=0.08, X0=0.0128, cos_beta0=0.75, q=0.0017,
                               Tlt_over_Ttidal=5.0, printed=(0.0017, 460.0), final=("X_f", 0.010)),
    "unlocked-exhaustion": dict(regime="unlocked", alpha0=0.08, X0=0.0018, cos_beta0=-0.9, q=0.0017,
                                Tlt_over_Ttidal=5.0, printed=(0.0017, 460.0), final=("cos_beta_f", -0.28)),
    "unlocked-flip-1": dict(regime="unlocked", alpha0=0.08, X0=0.01, cos_beta0=-0.9, q=0.0017,
                            Tlt_over_Ttidal=5.0, printed=(0.0017, 460.0), final=("X_f", 0.0029)),
    "unlocked-flip-2": dict(regime="unlocked", alpha0=0.08, X0=0.006, cos_beta0=-0.6, q=0.0017,
                            Tlt_over_Ttidal=5.0, printed=(0.0017, 460.0), final=("cos_beta_f", 1.0)),
}

_ORBIT_KEYS = ("B0", "Sc0_over_Lstar", "q", "a_orb", "Tlt_over_Ttidal")


def table_orbit(name, spectrum=None, seed="explicit", **kwargs):
    """``(q, a/M_0)`` of a run of Table 1 from the recipe that defines it,
    evaluated with the frequencies of ``spectrum`` (default: Detweiler).

    Locked runs: ``T_lt,0/T_tidal,0 = 0.02`` and ``B_0 = 0.04``, where
    ``B_0 = (S_0 + |S_c,0|)/L_*`` is built with the magnitude of the cloud spin
    of the normalised initial state ``locked_initial_state(mode=seed)``
    (:meth:`MasterSystem.from_ratios` with ``seed=``).  Unlocked runs: the
    shared orbit :data:`UNLOCKED_ORBIT`.  ``kwargs`` are passed on to
    :class:`MasterSystem` (they matter only for the locked seed).
    """
    par = TABLE_RUNS[name]
    if par["regime"] == "locked":
        sy = MasterSystem.from_ratios(par["alpha0"], par["X0"], par["cos_beta0"], par["Tlt_over_Ttidal"],
                                      B0=par["B0"], seed=seed, spectrum=spectrum, **kwargs)
        return sy.q, sy.a_orb
    from .timescales import solve_shared_unlocked_orbit
    o = UNLOCKED_ORBIT
    q, a = solve_shared_unlocked_orbit(par["alpha0"], o["X0_ref"], o["Sc0_over_Lstar"], o["Ttidal_over_Tlt"],
                                       spectrum=spectrum)
    return float(q), float(a)


def table_system(name, spectrum=None, printed=False, seed="explicit", **overrides):
    """System and initial amplitudes of a run of Table 1.

    Returns ``(system, c0)`` with the initial state of Sec. 5.1:
    ``locked_initial_state(mode=seed)`` for the locked runs (default
    ``seed="explicit"``, the adiabatically eliminated state from which the
    runs of the paper start), the orbit-aligned eigenstate ``|2 1 m'_0>`` for
    the unlocked ones.

    By default ``q`` and ``a`` follow from the recipes that define the runs
    (:func:`table_orbit`), evaluated with the frequencies of ``spectrum``:

    * locked runs: ``B_0 = 0.04`` and ``T_lt,0/T_tidal,0 = 0.02``, with
      ``B_0`` built from ``|S_c,0|`` of the initial state itself;
    * unlocked runs: one orbit, fixed by ``S_c,0 = 2 L_*`` and
      ``T_tidal,0 = 0.2 T_lt,0`` at ``X_0 = 0.006`` (:data:`UNLOCKED_ORBIT`).

    With ``printed=True`` the rounded ``(q, a/M_0)`` printed in the table are
    used instead.  ``overrides`` either replace the orbit -- ``q=, a_orb=``
    (used as they are), or one of ``B0=``, ``Sc0_over_Lstar=``, ``q=`` together
    with the run's own ``Tlt_over_Ttidal`` (the orbit is then derived for this
    run alone with :meth:`MasterSystem.from_ratios`; e.g. ``q=None,
    Sc0_over_Lstar=4.2``) -- or are passed on to :class:`MasterSystem`
    (``geodetic``, ``basis``, ...).
    """
    par = dict(TABLE_RUNS[name])
    custom = any(k in overrides for k in _ORBIT_KEYS)
    par.update(overrides)
    regime = par.pop("regime")
    par.pop("final", None)
    q_a = par.pop("printed")
    alpha0, X0, cos_beta0 = par.pop("alpha0"), par.pop("X0"), par.pop("cos_beta0")
    orbit = {k: par.pop(k) for k in _ORBIT_KEYS if k in par}

    def state(sy):
        return sy.locked_initial_state(mode=seed) if regime == "locked" else sy.unlocked_initial_state()

    if printed or (custom and orbit.get("q") is not None and orbit.get("a_orb") is not None):
        q, a = q_a if printed else (orbit["q"], orbit["a_orb"])
        sy = MasterSystem(alpha0, X0, q, a, cos_beta0=cos_beta0, spectrum=spectrum, **par)
    elif custom:
        ratio = orbit.pop("Tlt_over_Ttidal")
        orbit.pop("a_orb", None)
        one = {k: v for k, v in orbit.items() if v is not None}
        if regime == "locked" and "B0" in one:
            one["seed"] = seed
        sy = MasterSystem.from_ratios(alpha0, X0, cos_beta0, ratio, spectrum=spectrum, **one, **par)
    elif regime == "locked":
        sy = MasterSystem.from_ratios(alpha0, X0, cos_beta0, orbit["Tlt_over_Ttidal"], B0=orbit["B0"], seed=seed,
                                      spectrum=spectrum, **par)
    else:
        q, a = table_orbit(name, spectrum)
        sy = MasterSystem(alpha0, X0, q, a, cos_beta0=cos_beta0, spectrum=spectrum, **par)
    return sy, state(sy)


# ============================================================================
# time grids
# ============================================================================
def time_grid(t_max, n=400, t_first=None, kind="log", dense=()):
    """Output times in ``(0, t_max]``.

    ``kind="log"`` (logarithmic from ``t_first``, default ``1e-4 t_max``),
    ``"lin"`` or ``"both"``; ``dense`` is a list of ``(t0, t1, n)`` windows of
    additional uniform sampling.
    """
    t_first = 1e-4 * t_max if t_first is None else t_first
    parts = []
    if kind in ("log", "both"):
        parts.append(np.geomspace(t_first, t_max, n))
    if kind in ("lin", "both"):
        parts.append(np.linspace(0.0, t_max, n + 1)[1:])
    for (a, b, m) in dense:
        parts.append(np.linspace(a, b, int(m)))
    t = np.unique(np.concatenate(parts))
    return t[(t > 0.0) & (t <= t_max)]


# ============================================================================
# spectrum surrogate
# ============================================================================
class _Patch:
    """Tensor Chebyshev interpolant on a box in the ``(alpha, atilde)`` plane."""

    def __init__(self, func, lo, hi, deg, n_test=6, seed=0):
        self.ac = 0.5 * (lo[0] + hi[0])
        self.ah = 0.5 * (hi[0] - lo[0])
        self.sc = 0.5 * (lo[1] + hi[1])
        self.sh = 0.5 * (hi[1] - lo[1])
        nd = deg + 1
        k = np.arange(nd)
        xk = np.cos(np.pi * (k + 0.5) / nd)
        F = np.array([[func(self.ac + self.ah * x, self.sc + self.sh * z) for z in xk] for x in xk])
        Tm = np.cos(np.pi * np.outer(k, k + 0.5) / nd) * (2.0 / nd)
        Tm[0] *= 0.5
        self.coef = np.ascontiguousarray(np.einsum("ik,jl,klf->fij", Tm, Tm, F))
        self.nd = nd
        # interpolation error at random interior points, relative to the scale of each function
        rng = np.random.default_rng(seed)
        scale = np.maximum(np.abs(F).max(axis=(0, 1)), 1e-300)
        err = 0.0
        for _ in range(n_test):
            a = self.ac + self.ah * rng.uniform(-0.85, 0.85)
            s = self.sc + self.sh * rng.uniform(-0.85, 0.85)
            err = max(err, float(np.max(np.abs(self.eval(a, s) - func(a, s)) / scale)))
        self.err = err

    def eval(self, alpha, atilde):
        x = (alpha - self.ac) / self.ah
        z = (atilde - self.sc) / self.sh
        Tx = np.cos(np.arange(self.nd) * math.acos(min(1.0, max(-1.0, x)))) if abs(x) <= 1 else self._cheb(x)
        Tz = np.cos(np.arange(self.nd) * math.acos(min(1.0, max(-1.0, z)))) if abs(z) <= 1 else self._cheb(z)
        return self.coef @ Tz @ Tx

    def _cheb(self, x):
        T = np.empty(self.nd)
        T[0] = 1.0
        if self.nd > 1:
            T[1] = x
        for k in range(2, self.nd):
            T[k] = 2.0 * x * T[k - 1] - T[k - 2]
        return T

    def contains(self, alpha, atilde, frac=1.0):
        return abs(alpha - self.ac) <= frac * self.ah and abs(atilde - self.sc) <= frac * self.sh

    @property
    def box(self):
        return (self.ac, self.ah, self.sc, self.sh)


class SpectrumSurrogate:
    """Local polynomial model of a vector function of ``(alpha, atilde)``.

    The plane is covered by a fixed lattice of overlapping boxes of half-width
    ``0.8 * cell`` centred on ``alpha_ref (1 + i cell[0])``,
    ``atilde_ref + j cell[1]``; each box carries a tensor Chebyshev
    interpolant of degree ``deg``.  Patches are built on demand and cached, so
    that every formulation of the master equations sees the same smooth
    function.  ``max_err`` is the largest interpolation error (relative to the
    scale of each component on its patch) measured at build time.
    """

    PFRAC = 0.85     # a trajectory leaves a patch at this fraction of its half-width

    def __init__(self, func, alpha_ref, atilde_ref, deg=7, cell=(0.01, 0.01)):
        self.func = func
        self.alpha_ref = float(alpha_ref)
        self.atilde_ref = float(atilde_ref)
        self.deg = int(deg)
        self.cell = (float(cell[0]), float(cell[1]))
        self._cache = {}
        self.max_err = 0.0

    def patch(self, alpha, atilde):
        da = self.cell[0] * self.alpha_ref
        ds = self.cell[1]
        i = int(round((alpha - self.alpha_ref) / da))
        j = int(round((atilde - self.atilde_ref) / ds))
        p = self._cache.get((i, j))
        if p is None:
            ac = self.alpha_ref + i * da
            sc = self.atilde_ref + j * ds
            lo = (ac - 0.8 * da, max(sc - 0.8 * ds, 1e-9))
            hi = (ac + 0.8 * da, min(sc + 0.8 * ds, 1.0 - 1e-9))
            p = _Patch(self.func, lo, hi, self.deg, seed=abs(hash((i, j))) % (2**31))
            self._cache[(i, j)] = p
            self.max_err = max(self.max_err, p.err)
        if not p.contains(alpha, atilde, self.PFRAC):
            # only possible where the lattice box was clipped at atilde -> 0 or 1
            w = min(0.8 * ds, 0.5 * atilde, 0.5 * (1.0 - atilde))
            p = _Patch(self.func, (alpha - 0.8 * da, atilde - w), (alpha + 0.8 * da, atilde + w), self.deg)
            self.max_err = max(self.max_err, p.err)
        return p


# ============================================================================
# the solution object
# ============================================================================
class Solution:
    """Time series of a master-equation run.

    Array attributes (first axis = time):

    ``t, M, atilde, S, alpha, Mc, X, beta, cos_beta, varphi``
        slow variables; ``varphi`` is the azimuth of ``S_hat`` about ``J``.
    ``c_bh, c_orb``  (n_t, N) complex
        amplitudes on the states quantised along ``S_hat`` and along
        ``L_hat_*`` (eqn:rotated-nlm); ``pop_bh``, ``pop_orb`` their moduli
        squared.  Phases are in the gauge of the run (see ``info``).
    ``Sc`` (n_t, 3), ``Sc_orb`` (n_t, 3), ``Sc_norm``
        cloud spin on the BH-frame axes ``x, y, z`` and on the orbit-frame
        axes ``x', y', z'`` (eqn:cloud-observables).
    ``tau, tau_star`` (n_t, 3)
        eqn:torques and eqn:tidal-torques on the BH-frame axes.
    ``Omega_z, beta_dot, varphi_dot, M_dot, S_dot``
        eqn:Omega-z and the right-hand sides of eqn:master-beta,
        eqn:master-varphi, eqn:master-Mdot, eqn:master-Sdot.
    ``M_tot, J, K, L_star``
        ``M + M_c``, ``|S + S_c + L_*|``, the invariant of eqn:Scons, ``|L_*|``.
    ``cos_beta_min, cos_beta_max, cos_beta_mean``
        extrema over all accepted steps, and time average, of ``cos(beta)``
        since the previous stored sample (the nutation band of Fig. 5).  The
        extrema are sampled at the steps of the integrator (a few per
        nutation period, so they can underestimate the envelope slightly);
        the average is exact to the accuracy of the run: it comes from the
        quadrature ``int cos(beta) dt`` that is integrated together with the
        equations (last entry of ``y``).
    ``y``
        raw state vectors of the run.  For ``frame="inertial"`` also
        ``psi, S_vec, L_vec, J_vec`` (fixed-axes components).

    ``info`` holds the parameters, the status/message of the run, step
    counters, wall and CPU time and ``info["conservation"]``: the maximum over *all
    accepted steps* of the relative deviations of ``M + M_c``, ``|J|``, the
    vector ``J`` (inertial runs), ``L_*`` and ``K``.
    """

    def __init__(self, data, info):
        self._data = dict(data)
        self.info = dict(info)

    def __getattr__(self, name):
        d = self.__dict__.get("_data", {})
        if name in d:
            return d[name]
        raise AttributeError(name)

    def keys(self):
        return list(self._data.keys())

    @property
    def states(self):
        return [tuple(s) for s in self.info["states"]]

    @property
    def pop_bh(self):
        return np.abs(self._data["c_bh"]) ** 2

    @property
    def pop_orb(self):
        return np.abs(self._data["c_orb"]) ** 2

    @property
    def conservation(self):
        return self.info["conservation"]

    def index(self, n, l, m):
        return self.states.index((n, l, m))

    def final(self):
        """Dictionary of the last stored values of the scalar time series."""
        return {k: v[-1] for k, v in self._data.items() if v.ndim == 1}

    def save(self, path):
        """Write the solution to a compressed ``.npz`` file."""
        np.savez_compressed(path, __info__=np.array(json.dumps(self.info)), **self._data)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            info = json.loads(str(f["__info__"]))
            data = {k: f[k] for k in f.files if k != "__info__"}
        return cls(data, info)

    def __repr__(self):
        i = self.info
        return (f"<Solution frame={i.get('frame')} n_t={len(self.t)} t_end={self.t[-1]:.6g} "
                f"status={i.get('message')!r} steps={i.get('n_steps')}>")


# ============================================================================
# the system
# ============================================================================
class MasterSystem:
    """Gravitational atom + companion: parameters, right-hand sides, integration.

    Parameters
    ----------
    alpha0, X0 : float
        Initial ``alpha = mu M_0`` and cloud mass fraction ``X_0 = M_c0/M_0``
        (``M_0 = 1``).
    q, a_orb : float
        Mass ratio ``q = M_*/(M + M_c)`` and semi-major axis in units of ``M_0``.
    beta0 : float, optional
        Initial obliquity (or give ``cos_beta0=``).
    ecc : float
        Orbital eccentricity.
    spectrum : object with the interface of :mod:`gravatom.spectrum`
        Default :class:`gravatom.spectrum.Detweiler`.
    basis : int, list of (n, l, m) or :class:`gravatom.algebra.Basis`
        ``nmax`` or explicit complete multiplets.  Default ``2``: the five
        states of Sec. 5.1.
    dominant : (n, l, m)
        The state ``|a>``: reference energy, default threshold, default
        initial conditions.
    atilde0 : float, optional
        Initial BH spin.  Default: on the superradiant threshold of the
        dominant state, ``spectrum.threshold(n, l, m, alpha0)``.
    geodetic : bool
        Include the geodetic precession eqn:geodetic (``gamma_dS``).
    spec_deg, spec_cell
        Degree and lattice spacing (relative in alpha, absolute in atilde) of
        the :class:`SpectrumSurrogate`.
    """

    def __init__(self, alpha0, X0, q, a_orb, beta0=None, *, cos_beta0=None, ecc=0.0, spectrum=None,
                 basis=2, dominant=(2, 1, 1), atilde0=None, geodetic=True, spec_deg=7,
                 spec_cell=(0.01, 0.01)):
        if beta0 is None:
            if cos_beta0 is None:
                raise ValueError("give beta0 or cos_beta0")
            beta0 = math.acos(cos_beta0)
        self.alpha0 = float(alpha0)
        self.X0 = float(X0)
        self.q = float(q)
        self.a_orb = float(a_orb)
        self.ecc = float(ecc)
        self.beta0 = float(beta0)
        self.geodetic = bool(geodetic)
        self.spectrum = Detweiler() if spectrum is None else spectrum
        self.basis = basis if isinstance(basis, Basis) else Basis(basis)
        self.N = self.basis.N
        self.dominant = tuple(int(x) for x in dominant)
        if self.dominant not in self.basis.states:
            raise ValueError(f"dominant state {self.dominant} is not in the basis")
        self.ia = self.basis.index(*self.dominant)
        # units: M_0 = 1
        self.mu = self.alpha0                                   # mu = alpha_0 / M_0
        self.Mc0 = self.X0                                      # M_c0 = X_0 M_0
        self.M_tot = 1.0 + self.X0
        self.M_star = self.q * self.M_tot                       # M_* = q (M + M_c), constant
        one_e2 = 1.0 - self.ecc**2
        # eqn:orbital-definitions
        self.L_star = math.sqrt(self.q**2 * self.M_tot**3 * self.a_orb * one_e2 / (1.0 + self.q))
        # eqn:geodetic
        self.gamma_dS = (2.0 + 1.5 * self.q) / (self.a_orb**3 * one_e2**1.5) if self.geodetic else 0.0
        if atilde0 is None:
            atilde0 = self.spectrum.threshold(*self.dominant, self.alpha0)
        self.atilde0 = float(atilde0)
        self.S0 = self.atilde0                                  # S = atilde M^2
        # prefactor of eqn:Vbar-quad times r_c^2, at M = 1 (scales as M^-2)
        self.v0 = self.M_star / (4.0 * self.mu**3 * self.a_orb**3 * one_e2**1.5)
        self.spec_deg = int(spec_deg)
        self.spec_cell = tuple(spec_cell)
        self.spectrum_notes = []
        self._spec_objs = self._resolve_spectrum()
        self._surrogate = SpectrumSurrogate(self._spec_vector, self.alpha0, self.atilde0,
                                            deg=self.spec_deg, cell=self.spec_cell)
        self._patch = self._surrogate.patch(self.alpha0, self.atilde0)
        self._subsystems = {}
        # inverse Vandermonde matrices: polynomial in s.L interpolating a function of m
        lmax = max(l for (_, l, _) in self.basis.multiplets)
        self._vinv = np.zeros((lmax + 1, 2 * lmax + 1, 2 * lmax + 1))
        for l in range(lmax + 1):
            mm = np.array(ms(l), dtype=float)
            V = mm[:, None] ** np.arange(2 * l + 1)[None, :]
            self._vinv[l, :2 * l + 1, :2 * l + 1] = np.linalg.inv(V)
        self._mstart = np.array([k for (_, _, k) in self.basis.multiplets] + [self.N], dtype=np.int64)
        Q = self.basis.Q
        self._Qr = np.ascontiguousarray(np.array([Q[0, 0].real, Q[1, 1].real, Q[2, 2].real, Q[0, 2].real]))
        self._Qi = np.ascontiguousarray(np.array([Q[0, 1].imag, Q[1, 2].imag]))
        for (i, j) in ((0, 0), (1, 1), (2, 2), (0, 2)):
            assert np.abs(Q[i, j].imag).max() == 0.0
        for (i, j) in ((0, 1), (1, 2)):
            assert np.abs(Q[i, j].real).max() == 0.0

    # ------------------------------------------------------------------
    # construction from the dimensionless ratios of Table 1
    # ------------------------------------------------------------------
    @classmethod
    def from_ratios(cls, alpha0, X0, cos_beta0, Tlt_over_Ttidal, *, B0=None, Sc0_over_Lstar=None,
                    q=None, ecc=0.0, spectrum=None, dominant=(2, 1, 1), atilde0=None, Sc0=None, seed=None,
                    **kwargs):
        """Build a system from ``T_lt,0/T_tidal,0`` and one measure of ``L_*``.

        ``T_lt,0 = 1/(E_{n l m} - E_{n l, m-1})`` (eqn:T_lt) and ``T_tidal,0``
        (eqn:T_tidal) are evaluated at the initial state.  Exactly one of
        ``B0 = (S_0 + S_c0)/L_*`` (eqn:backreaction-parameter),
        ``Sc0_over_Lstar`` or ``q`` must be given; ``q`` and ``a`` then follow
        from eqn:orbital-definitions and eqn:T_tidal, as described in Sec. 5.1.

        The cloud spin ``S_c0`` that enters ``B0`` and ``Sc0_over_Lstar`` is

        * by default that of the pure dominant state, ``|m_a| X_0 M_0^2/alpha_0``;
        * ``Sc0=`` a given magnitude;
        * ``seed="explicit"`` (or ``"adiabatic"``, ``"eigenstate"``, ``"bare"``;
          only with ``B0``): the magnitude ``|S_c,0|`` of the cloud spin
          (eqn:cloud-observables, all three components) of the normalised
          state ``locked_initial_state(mode=seed)``.  That state depends on
          the orbit, so ``(q, a)`` and ``|S_c,0|`` are iterated to
          self-consistency (the iteration converges in a few steps: at fixed
          ``T_lt,0/T_tidal,0`` the state depends on the orbit only through
          ``Omega_z``).  This is how the locked runs of Table 1 are defined;
          the value found is stored in ``system.Sc0_B0``.
        """
        if sum(x is not None for x in (B0, Sc0_over_Lstar, q)) != 1:
            raise ValueError("give exactly one of B0, Sc0_over_Lstar, q")
        if seed is not None and (B0 is None or Sc0 is not None):
            raise ValueError("seed= needs B0 (and excludes Sc0=)")
        spectrum = Detweiler() if spectrum is None else spectrum
        n, l, m = dominant
        if atilde0 is None:
            atilde0 = spectrum.threshold(n, l, m, alpha0)
        T_lt0 = 1.0 / float(spectrum.dE(n, l, m, m - 1, alpha0, atilde0))       # eqn:T_lt, M_0 = 1
        T_tidal0 = T_lt0 / Tlt_over_Ttidal
        one_e2 = 1.0 - ecc**2

        def a_of_q(qq):   # eqn:T_tidal solved for a
            return (T_tidal0 * qq * (1.0 + X0) / alpha0**3) ** (1.0 / 3.0) / math.sqrt(one_e2)

        def L_of_q(qq):   # eqn:orbital-definitions
            return math.sqrt(qq**2 * (1.0 + X0) ** 3 * a_of_q(qq) * one_e2 / (1.0 + qq))

        def build(Sc):
            qq = q
            if qq is None:
                L_target = (atilde0 + Sc) / B0 if B0 is not None else Sc / Sc0_over_Lstar
                qq = math.exp(brentq(lambda lq: math.log(L_of_q(math.exp(lq)) / L_target), math.log(1e-14),
                                     math.log(1e8), xtol=1e-15, rtol=1e-15))
            return cls(alpha0, X0, qq, a_of_q(qq), cos_beta0=cos_beta0, ecc=ecc, spectrum=spectrum,
                       dominant=dominant, atilde0=atilde0, **kwargs)

        Sc = abs(m) * X0 / alpha0 if Sc0 is None else float(Sc0)
        sy = build(Sc)
        if seed is not None:
            for _ in range(60):
                Sc_new = sy.cloud_spin(sy.locked_initial_state(mode=seed))
                done = abs(Sc_new - Sc) <= 1e-14 * Sc
                Sc = Sc_new
                sy = build(Sc)
                if done:
                    break
            else:
                raise RuntimeError("from_ratios(seed=...): |S_c,0| did not converge")
        sy.Sc0_B0 = Sc
        return sy

    def cloud_spin(self, c, components=False):
        """Magnitude (or, with ``components=True``, the BH-frame components) of
        the cloud spin ``S_c = (M_c0/mu) <c|L|c>`` (eqn:cloud-observables)."""
        c = np.asarray(c, dtype=complex)
        Sc = (self.Mc0 / self.mu) * np.array([np.real(np.conj(c) @ (Li @ c)) for Li in self.basis.L])
        return Sc if components else float(np.linalg.norm(Sc))

    # ------------------------------------------------------------------
    # spectrum
    # ------------------------------------------------------------------
    def _resolve_spectrum(self):
        """One spectrum object per state (falls back to Detweiler where the
        given model has no data, e.g. l = 0 states of a Leaver table)."""
        objs = []
        fallback = None
        for (n, l, m) in self.basis.states:
            ok = True
            try:
                vals = (float(self.spectrum.E(n, l, m, self.alpha0, self.atilde0)),
                        float(self.spectrum.Gamma(n, l, m, self.alpha0, self.atilde0)),
                        float(self.spectrum.dE(n, l, m, l, self.alpha0, self.atilde0)))
                ok = all(math.isfinite(v) for v in vals)
            except Exception:
                ok = False
            if ok:
                objs.append(self.spectrum)
            else:
                if fallback is None:
                    fallback = Detweiler()
                objs.append(fallback)
                self.spectrum_notes.append(
                    f"|{n}{l}{m}>: not available in {getattr(self.spectrum, 'name', self.spectrum)}; "
                    "analytic Detweiler frequencies used")
        return objs

    @property
    def spectrum_fallback_states(self):
        return [s for s, o in zip(self.basis.states, self._spec_objs) if o is not self.spectrum]

    def _spec_vector(self, alpha, atilde):
        """``[M (E_a - E_ref)]_a`` followed by ``[M Gamma_a]_a`` from the spectrum object."""
        nr, lr, mr = self.dominant
        N = self.N
        out = np.empty(2 * N)
        E_ref = None
        for i, (n, l, m) in enumerate(self.basis.states):
            sp = self._spec_objs[i]
            if (n, l) == (nr, lr):
                out[i] = float(sp.dE(n, l, m, mr, alpha, atilde))
            else:
                if E_ref is None:
                    E_ref = float(self._spec_objs[self.ia].E(nr, lr, mr, alpha, atilde))
                out[i] = (float(sp.E(n, l, l, alpha, atilde)) - E_ref) + float(sp.dE(n, l, m, l, alpha, atilde))
            out[N + i] = float(sp.Gamma(n, l, m, alpha, atilde))
        return out

    def frequencies(self, alpha, atilde, M=1.0, exact=False):
        """``(E_a - E_ref, Gamma_a)`` in units of ``1/M_0`` at BH mass ``M``.

        By default from the Chebyshev surrogate (the function the integrator
        uses); ``exact=True`` calls the spectrum object directly.
        """
        if exact:
            v = self._spec_vector(alpha, atilde)
        else:
            if not self._patch.contains(alpha, atilde, 1.0):
                self._patch = self._surrogate.patch(alpha, atilde)
            v = self._patch.eval(alpha, atilde)
        return v[:self.N] / M, v[self.N:] / M

    # ------------------------------------------------------------------
    # tidal matrix
    # ------------------------------------------------------------------
    def Vbar(self, u, M):
        """Matrix of eqn:Vbar-quad for the orbital axis ``u`` at BH mass ``M``."""
        return self.basis.Vbar(u, self.mu * M, M, self.M_star, self.a_orb, self.ecc)

    def Vbar_bh(self, beta, M):
        """eqn:Vbar-quad in the BH frame, ``L_hat_* = (sin beta, 0, cos beta)``."""
        return self.Vbar([math.sin(beta), 0.0, math.cos(beta)], M)

    def T_tidal(self, M=1.0):
        """eqn:T_tidal at BH mass ``M`` (``M_*`` fixed)."""
        return T_tidal(self.mu * M, M, self.M_star, self.a_orb, self.ecc)

    def timescales(self):
        """Basic scales of the initial state (definitions of Sec. 2.3)."""
        n, l, m = self.dominant
        E, G = self.frequencies(self.alpha0, self.atilde0, 1.0, exact=True)
        out = {"T_tidal": self.T_tidal(1.0), "S0": self.S0, "Sc0": abs(m) * self.X0 / self.alpha0,
               "L_star": self.L_star, "gamma_dS": self.gamma_dS, "r_c0": 1.0 / self.alpha0**2}
        if l >= 1 and m - 1 >= -l:
            ib1 = self.basis.index(n, l, m - 1)
            out["T_lt"] = 1.0 / (E[self.ia] - E[ib1])            # eqn:T_lt (definition)
            out["T_abs"] = 1.0 / abs(G[ib1])                     # eqn:T_abs
        out["B0"] = (out["S0"] + out["Sc0"]) / self.L_star       # eqn:backreaction-parameter
        out["a_over_rc"] = self.a_orb / out["r_c0"]
        return out

    # ------------------------------------------------------------------
    # literal right-hand sides (numpy)
    # ------------------------------------------------------------------
    def bh_quantities(self, c, M, S, beta, exact_spectrum=False):
        """Everything that enters the master equations, from BH-frame amplitudes.

        Literal transcription of eqn:cloud-observables, eqn:torques,
        eqn:tidal-torques, eqn:Omega-z, eqn:master-Mdot, eqn:master-Sdot,
        eqn:master-beta, eqn:master-varphi and eqn:Scons.  Vectors are given
        on the BH-frame axes ``(x, y, z)``.
        """
        b = self.basis
        c = np.asarray(c, dtype=complex)
        mu = self.mu
        f = self.Mc0 / mu
        Ls = self.L_star
        g = self.gamma_dS
        sb, cb = math.sin(beta), math.cos(beta)
        E, G = self.frequencies(mu * M, S / M**2, M, exact=exact_spectrum)
        V = self.Vbar_bh(beta, M)
        cc = np.conj(c)
        pop = np.abs(c) ** 2
        # eqn:cloud-observables
        Mc = self.Mc0 * pop.sum()
        Sc = f * np.array([np.real(cc @ (Li @ c)) for Li in b.L])
        # eqn:torques:  tau = -(M_c0/mu) sum_ab [i(E_a - E_b) + (Gamma_a + Gamma_b)] L_ab c_a^* c_b
        Kab = 1j * (E[:, None] - E[None, :]) + (G[:, None] + G[None, :])
        tau = -f * np.array([np.real(cc @ ((Kab * Li) @ c)) for Li in b.L])
        # eqn:tidal-torques:  tau_* = (i M_c0/mu) sum (V_ai L_ib - L_ai V_ib) c_a^* c_b
        tau_star = f * np.array([np.real(1j * (cc @ ((V @ Li - Li @ V) @ c))) for Li in b.L])
        with np.errstate(divide="ignore", invalid="ignore"):
            cot = np.float64(cb) / np.float64(sb)
            # eqn:Omega-z
            Omega_z = -cot * tau[1] / S - tau_star[1] / (Ls * sb) + g * (S + Sc[2] - cot * Sc[0])
            # eqn:master-beta
            beta_dot = -tau[0] / S + tau_star[2] / (Ls * np.float64(sb)) + g * Sc[1]
            Jvec = np.array([Ls * sb + Sc[0], Sc[1], S + Sc[2] + Ls * cb])
            J = float(np.linalg.norm(Jvec))
            # eqn:master-varphi
            varphi_dot = (J / S) * (Sc[1] * tau[0] + (Ls * sb + Sc[0]) * (g * Ls * S * sb - tau[1])) / (
                (Ls * sb + Sc[0]) ** 2 + Sc[1] ** 2)
        M_dot = -2.0 * self.Mc0 * np.sum(G * pop)                      # eqn:master-Mdot
        S_dot = -(2.0 * self.Mc0 / mu) * np.sum(b.mz * G * pop)        # eqn:master-Sdot
        K = (J * J - Ls * Ls) / (2.0 * Ls)                              # eqn:Scons
        return {"E": E, "Gamma": G, "Vbar": V, "Mc": Mc, "Sc": Sc, "tau": tau, "tau_star": tau_star,
                "Omega_z": float(Omega_z), "beta_dot": float(beta_dot), "varphi_dot": float(varphi_dot),
                "M_dot": float(M_dot), "S_dot": float(S_dot), "J_vec": Jvec, "J": J, "K": K}

    @staticmethod
    def _apply_gauge(c, dc, gauge):
        if gauge:
            n2 = np.vdot(c, c).real
            if n2 > 0.0:
                dc = dc - 1j * (np.vdot(c, dc).imag / n2) * c
        return dc

    def rhs_bh(self, y, gauge=True, exact_spectrum=False):
        """eqn:master-ca, eqn:master-Mdot, eqn:master-Sdot, eqn:master-beta, eqn:master-varphi."""
        N = self.N
        b = self.basis
        c = y[:N] + 1j * y[N:2 * N]
        M, S, beta = y[2 * N], y[2 * N + 1], y[2 * N + 2]
        Q = self.bh_quantities(c, M, S, beta, exact_spectrum)
        E, G, V, tau = Q["E"], Q["Gamma"], Q["Vbar"], Q["tau"]
        # eqn:master-ca
        dc = (-1j * E + G + 1j * b.mz * Q["Omega_z"]) * c - 1j * ((V + (tau[1] * b.Lx - tau[0] * b.Ly) / S) @ c)
        dc = self._apply_gauge(c, dc, gauge)
        return np.concatenate([dc.real, dc.imag, [Q["M_dot"], Q["S_dot"], Q["beta_dot"], Q["varphi_dot"],
                                                  math.cos(beta)]])

    def rhs_orbit(self, y, gauge=True, exact_spectrum=False):
        """eqn:master-cprime with eqn:Omega-x-prime ... eqn:Omega-z-prime (+ slow variables)."""
        N = self.N
        b = self.basis
        cp = y[:N] + 1j * y[N:2 * N]
        M, S, beta = y[2 * N], y[2 * N + 1], y[2 * N + 2]
        d = b.wigner_d(beta)
        c = d @ cp                                               # eqn:rotated-nlm
        Q = self.bh_quantities(c, M, S, beta, exact_spectrum)
        tau = Q["tau"]
        sb, cb = math.sin(beta), math.cos(beta)
        Hp = d.T @ np.diag(Q["E"] + 1j * Q["Gamma"]) @ d         # H' = d^+ H d
        Vp = d.T @ Q["Vbar"] @ d                                 # Vbar' = d^+ Vbar d
        Opx = -tau[1] / S * cb - Q["Omega_z"] * sb               # eqn:Omega-x-prime
        Opy = tau[0] / S + Q["beta_dot"]                         # eqn:Omega-y-prime
        Opz = -tau[1] / S * sb + Q["Omega_z"] * cb               # eqn:Omega-z-prime
        # eqn:master-cprime
        dcp = -1j * ((Hp + Vp - (Opx * b.Lx + Opy * b.Ly + Opz * b.Lz)) @ cp)
        dcp = self._apply_gauge(cp, dcp, gauge)
        return np.concatenate([dcp.real, dcp.imag, [Q["M_dot"], Q["S_dot"], Q["beta_dot"], Q["varphi_dot"],
                                                    math.cos(beta)]])

    def inertial_quantities(self, psi, M, Sv, Lv, exact_spectrum=False):
        """Hamiltonians, torques and rates of the inertial formulation (module docstring)."""
        b = self.basis
        psi = np.asarray(psi, dtype=complex)
        Sv = np.asarray(Sv, dtype=float)
        Lv = np.asarray(Lv, dtype=float)
        S = float(np.linalg.norm(Sv))
        s = Sv / S
        E, G = self.frequencies(self.mu * M, S / M**2, M, exact=exact_spectrum)
        th = math.acos(min(1.0, max(-1.0, s[2])))
        ph = math.atan2(s[1], s[0])
        U = b.rotation_operator(euler=(ph, th, 0.0))             # takes e_3 to S_hat
        HR = (U * E[None, :]) @ U.conj().T                       # Re H_0(S_hat)
        HI = (U * G[None, :]) @ U.conj().T                       # Im H_0(S_hat)
        V = self.Vbar(Lv, M)                                     # eqn:Vbar-quad
        HdS = self.gamma_dS * b.L_dot(Lv)                        # gamma_dS L_* . L
        f = self.Mc0 / self.mu
        pc = np.conj(psi)
        Sc = f * np.array([np.real(pc @ (Li @ psi)) for Li in b.L])
        # eqn:cloud-spin-fluxes
        tau = -f * np.array([np.real(1j * (pc @ ((HR @ Li - Li @ HR) @ psi)))
                             + np.real(pc @ ((HI @ Li + Li @ HI) @ psi)) for Li in b.L])
        tau_star = f * np.array([np.real(1j * (pc @ ((V @ Li - Li @ V) @ psi))) for Li in b.L])
        dpsi = -1j * ((HR + 1j * HI + V + HdS) @ psi)
        dS = tau + self.gamma_dS * np.cross(Lv, Sv)                   # eqn:dotS
        dL = -tau_star + self.gamma_dS * np.cross(Sv + Sc, Lv)        # eqn:dotL
        dM = -2.0 * self.Mc0 * np.real(pc @ (HI @ psi))               # eqn:dotM
        return {"dpsi": dpsi, "dS": dS, "dL": dL, "dM": float(dM), "Sc": Sc, "tau": tau,
                "tau_star": tau_star, "HR": HR, "HI": HI, "V": V, "HdS": HdS}

    def rhs_inertial(self, y, gauge=True, exact_spectrum=False):
        """Gauge-free formulation in fixed axes (see the module docstring)."""
        N = self.N
        psi = y[:N] + 1j * y[N:2 * N]
        Q = self.inertial_quantities(psi, y[2 * N], y[2 * N + 1:2 * N + 4], y[2 * N + 4:2 * N + 7],
                                     exact_spectrum)
        dpsi = self._apply_gauge(psi, Q["dpsi"], gauge)
        Sv, Lv = y[2 * N + 1:2 * N + 4], y[2 * N + 4:2 * N + 7]
        cosb = float(Sv @ Lv / (np.linalg.norm(Sv) * np.linalg.norm(Lv)))
        return np.concatenate([dpsi.real, dpsi.imag, [Q["dM"]], Q["dS"], Q["dL"], [cosb]])

    def rhs(self, frame, y, gauge=True, exact_spectrum=False):
        """Literal numpy right-hand side in the given formulation."""
        fid = FRAMES[frame] if isinstance(frame, str) else frame
        return (self.rhs_bh, self.rhs_orbit, self.rhs_inertial)[fid](np.asarray(y, dtype=float), gauge,
                                                                     exact_spectrum)

    def rhs_fast(self, frame, y, gauge=True):
        """Right-hand side from the loop kernel (compiled when numba is available)."""
        fid = FRAMES[frame] if isinstance(frame, str) else frame
        y = np.ascontiguousarray(y, dtype=float)
        M = y[2 * self.N]
        S = np.linalg.norm(y[2 * self.N + 1:2 * self.N + 4]) if fid == 2 else y[2 * self.N + 1]
        if not self._patch.contains(self.mu * M, S / M**2, 1.0):
            self._patch = self._surrogate.patch(self.mu * M, S / M**2)
        ipar, fpar = self._kernel_pars(fid, gauge)
        dy = np.zeros_like(y)
        wc = np.zeros((_k.NWC, self.N), dtype=np.complex128)
        wr = np.zeros(2 * self._patch.nd + 2)
        _k.rhs(y, dy, ipar, fpar, self.basis.mz, self.basis.lp, self._mstart, self._vinv, self._Qr, self._Qi,
               self._patch.coef, wc, wr)
        return dy

    def _kernel_pars(self, fid, gauge):
        ipar = np.array([self.N, fid, 1 if gauge else 0, len(self.basis.multiplets)], dtype=np.int64)
        fpar = np.array([self.mu, self.Mc0, self.L_star, self.gamma_dS, self.v0, *self._patch.box])
        return ipar, fpar

    # ------------------------------------------------------------------
    # state vectors and conversions between formulations
    # ------------------------------------------------------------------
    def pack(self, frame, c, M=1.0, S=None, beta=None, varphi=0.0, rotation=None):
        """State vector of formulation ``frame`` from BH-frame amplitudes ``c``.

        For ``frame="inertial"`` the fixed axes are the BH-frame axes of this
        state rotated by the 3x3 matrix ``rotation`` (default: identity).
        """
        fid = FRAMES[frame] if isinstance(frame, str) else frame
        S = self.S0 if S is None else S
        beta = self.beta0 if beta is None else beta
        c = np.asarray(c, dtype=complex)
        if fid == 0:
            return np.concatenate([c.real, c.imag, [M, S, beta, varphi, 0.0]])
        if fid == 1:
            cp = self.basis.wigner_d(beta).T @ c                  # c' = d^T c  (eqn:rotated-nlm)
            return np.concatenate([cp.real, cp.imag, [M, S, beta, varphi, 0.0]])
        R = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
        psi = self.basis.rotation_operator(R) @ c
        Sv = R @ np.array([0.0, 0.0, S])
        Lv = R @ (self.L_star * np.array([math.sin(beta), 0.0, math.cos(beta)]))
        return np.concatenate([psi.real, psi.imag, [M], Sv, Lv, [0.0]])

    @staticmethod
    def triad(Sv, Lv, y_hint=None):
        """Node-locked BH-frame axes ``R = [x y z]`` (columns) of eqn:axes."""
        z = np.asarray(Sv, dtype=float) / np.linalg.norm(Sv)
        u = np.asarray(Lv, dtype=float) / np.linalg.norm(Lv)
        n = np.cross(z, u)
        nn = np.linalg.norm(n)
        if nn < 1e-14:                 # beta = 0 or pi: the node is undefined
            if y_hint is None:
                y_hint = np.cross(z, [1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.cross(z, [0.0, 1.0, 0.0])
            n = y_hint - z * (z @ y_hint)
            nn = np.linalg.norm(n)
        yv = n / nn
        xv = np.cross(yv, z)
        return np.column_stack([xv, yv, z])

    def unpack(self, frame, y, y_hint=None):
        """Frame-independent content of a state vector.

        Returns a dict with ``c_bh, c_orb, M, S, beta, cos_beta`` (and
        ``varphi`` for the BH/orbit formulations; ``psi, S_vec, L_vec, R`` for
        the inertial one).
        """
        fid = FRAMES[frame] if isinstance(frame, str) else frame
        N = self.N
        a = y[:N] + 1j * y[N:2 * N]
        M = float(y[2 * N])
        if fid < 2:
            S, beta, varphi = float(y[2 * N + 1]), float(y[2 * N + 2]), float(y[2 * N + 3])
            d = self.basis.wigner_d(beta)
            c_bh, c_orb = (a, d.T @ a) if fid == 0 else (d @ a, a)
            return {"c_bh": c_bh, "c_orb": c_orb, "M": M, "S": S, "beta": beta, "cos_beta": math.cos(beta),
                    "varphi": varphi}
        Sv = np.array(y[2 * N + 1:2 * N + 4])
        Lv = np.array(y[2 * N + 4:2 * N + 7])
        S = float(np.linalg.norm(Sv))
        cosb = float(Sv @ Lv / (S * np.linalg.norm(Lv)))
        sinb = float(np.linalg.norm(np.cross(Sv, Lv)) / (S * np.linalg.norm(Lv)))
        beta = math.atan2(sinb, cosb)
        R = self.triad(Sv, Lv, y_hint)
        c_bh = self.basis.rotation_operator(R).conj().T @ a
        c_orb = self.basis.wigner_d(beta).T @ c_bh
        return {"c_bh": c_bh, "c_orb": c_orb, "M": M, "S": S, "beta": beta, "cos_beta": cosb,
                "psi": a, "S_vec": Sv, "L_vec": Lv, "R": R}

    # ------------------------------------------------------------------
    # initial conditions of Sec. 5.1
    # ------------------------------------------------------------------
    def unlocked_initial_state(self, mprime=None, nl=None):
        """Orbit-aligned eigenstate ``|n l m'_0>`` in the BH-frame basis.

        Sec. 5.1: ``m'_0 = sgn(cos beta_0)`` (times ``l`` for the stretched
        state), rotated with eqn:rotated-nlm, ``c_{nlm} = d^{(l)}_{m m'_0}(beta_0)``.
        """
        n, l = (self.dominant[0], self.dominant[1]) if nl is None else nl
        if mprime is None:
            mprime = l if math.cos(self.beta0) >= 0 else -l
        cp = np.zeros(self.N, dtype=complex)
        cp[self.basis.index(n, l, mprime)] = 1.0
        return self.basis.wigner_d(self.beta0) @ cp

    def locked_initial_state(self, mode="adiabatic", full_output=False):
        """BH-aligned ``|a>`` dressed with the adiabatically eliminated states.

        ``mode="explicit"`` (the initial state of the locked runs of the
        paper, Sec. 5.1; used by :func:`table_system`): eqn:adiabatic-elimination
        made explicit with the results of Sec. 3.2, evaluated once on the pure
        state ``|a> = |n l l>``, with the widths kept:

            c_b1 = Vbar_b1a / [(E_a - E_b1)(1 + S_c/S) - Omega_z - i Gamma_b1],
            c_b  = Vbar_ba  / [E_a - E_b - (m_a - m_b) Omega_z - i Gamma_b]      (any other b),

        with ``c_a = 1`` and the state then normalised to ``sum |c|^2 = 1``.
        The first line is eqn:adiabatic-elimination with eqn:locked-feedback
        solved for ``c_b1`` (the torque feedback of eqn:mathcal-V turns
        ``E_a - E_b1`` into ``(E_a - E_b1)(1 + S_c/S)``); for every other
        state ``V_ba = Vbar_ba`` (eqn:mathcal-V: the torque terms connect only
        ``|a>`` and ``|b_1>``).  ``S_c = m_a X_0 M_0^2/alpha_0`` and ``Omega_z``
        are those of the pure state ``|a>``, for which eqn:Omega-z reduces
        exactly to eqn:Omega-z-locked.  At leading order this is
        eqn:locked-populations; the energy differences are those of the
        spectrum (``E_a - E_b2`` is not replaced by ``2/T_lt``).

        ``mode="adiabatic"``: every state ``b != a`` is set to
        eqn:adiabatic-elimination,

            c_b = V_ba c_a / (E_a - E_b - (m_a - m_b) Omega_z - i Gamma_b),
            V_ba = Vbar_ba + (tau_y L_x - tau_x L_y)_ba / S       (eqn:mathcal-V).

        The relation is implicit, because ``tau`` and ``Omega_z`` depend on
        the amplitudes.  It is solved self-consistently: the unknowns are the
        complex ``c_b`` of all states ``b != a``, with ``c_a`` real, positive
        and fixed by the normalisation ``sum |c|^2 = 1``; ``tau_x``, ``tau_y``
        (eqn:torques), ``tau_*`` (eqn:tidal-torques) and ``Omega_z``
        (eqn:Omega-z) are evaluated with their exact expressions on the
        complete trial state at ``(M_0, S_0, beta_0)``; the resulting
        nonlinear system is solved with MINPACK's hybrid Newton method
        starting from the bare solution (``V_ba -> Vbar_ba``, ``Omega_z -> 0``).
        It differs from the explicit state at relative order
        ``T_lt/T_tidal`` and ``T_lt/T_abs`` (a few per cent in ``c_b1``,
        ``c_b2`` for the runs of Table 1).

        ``mode="bare"`` returns that starting point.  ``mode="eigenstate"``
        solves instead the exact quasi-stationarity condition of
        eqn:master-ca, ``dc_b/dt = (dc_a/dt / c_a) c_b`` for all ``b``, which
        also includes the couplings among the subdominant states and the
        diagonal tidal shifts that eqn:adiabatic-elimination neglects.
        """
        b = self.basis
        N, ia = self.N, self.ia
        M, S, beta = 1.0, self.S0, self.beta0
        if mode not in ("adiabatic", "explicit", "bare", "eigenstate"):
            raise ValueError("mode must be 'adiabatic', 'explicit', 'bare' or 'eigenstate'")
        # states that are not coupled to |a> (e.g. |100>, |200>) stay exactly empty
        others = np.array([i for i in b.coupled_set([ia]) if i != ia])
        no = others.size
        E, G = self.frequencies(self.alpha0, self.atilde0, M)
        V = self.Vbar_bh(beta, M)

        if mode == "explicit":
            na, la, ma = self.dominant
            if ma != la:
                raise ValueError("mode='explicit' is defined for the dominant state |n l l> (Sec. 3)")
            c = np.zeros(N, dtype=complex)
            c[ia] = 1.0
            if abs(math.sin(beta)) > 1e-14:      # at beta = 0, pi the tide does not mix |a> with any state
                Q = self.bh_quantities(c, M, S, beta)       # pure |a>: tau_x = tau_y = 0, Omega_z of eqn:Omega-z-locked
                Sc, Oz = Q["Sc"][2], Q["Omega_z"]
                ib1 = b.index(na, la, ma - 1)
                for i in others:
                    dE = E[ia] - E[i]
                    if i == ib1:
                        den = dE * (1.0 + Sc / S) - Oz - 1j * G[i]      # eqn:locked-feedback in eqn:adiabatic-elimination
                    else:
                        den = dE - (b.mz[ia] - b.mz[i]) * Oz - 1j * G[i]
                    c[i] = V[i, ia] / den
                c = c / np.linalg.norm(c)
            return (c, {"mode": mode}) if full_output else c

        den0 = E[ia] - E[others] - 1j * G[others]
        scale = np.max(np.abs(E[ia] - E[b.multiplet_slice(self.dominant[0], self.dominant[1])]))
        scale = scale if scale > 0 else 1.0

        def assemble(x):
            cb = x[:no] + 1j * x[no:]
            c = np.zeros(N, dtype=complex)
            c[others] = cb
            c[ia] = math.sqrt(max(1.0 - np.sum(np.abs(cb) ** 2), 1e-300))
            return c

        cb0 = V[others, ia] / den0
        cb0 = cb0 / math.sqrt(1.0 + np.sum(np.abs(cb0) ** 2))
        x0 = np.concatenate([cb0.real, cb0.imag])
        if mode == "bare":
            c = assemble(x0)
            return (c, {"mode": mode}) if full_output else c

        def resid(x):
            c = assemble(x)
            if mode == "adiabatic":
                Q = self.bh_quantities(c, M, S, beta)
                tau = Q["tau"]
                calV = V + (tau[1] * b.Lx - tau[0] * b.Ly) / S                    # eqn:mathcal-V
                den = E[ia] - E[others] - (b.mz[ia] - b.mz[others]) * Q["Omega_z"] - 1j * G[others]
                R = c[others] * den - calV[others, ia] * c[ia]                    # eqn:adiabatic-elimination
            else:
                dy = self.rhs_bh(self.pack("bh", c, M, S, beta), gauge=False)
                dc = dy[:N] + 1j * dy[N:2 * N]
                R = 1j * (dc[others] - dc[ia] / c[ia] * c[others])
            R = R / scale
            return np.concatenate([R.real, R.imag])

        sol = root(resid, x0, method="hybr", tol=1e-14)
        res = float(np.max(np.abs(resid(sol.x))))
        if res > 1e-9:
            raise RuntimeError(f"self-consistent {mode} initial state did not converge (residual {res:.2e})")
        c = assemble(sol.x)
        if full_output:
            return c, {"mode": mode, "residual": res, "nfev": int(sol.nfev), "bare": assemble(x0)}
        return c

    # ------------------------------------------------------------------
    # integration
    # ------------------------------------------------------------------
    def _subsystem(self, states):
        key = tuple(states)
        if key not in self._subsystems:
            self._subsystems[key] = MasterSystem(
                self.alpha0, self.X0, self.q, self.a_orb, self.beta0, ecc=self.ecc, spectrum=self.spectrum,
                basis=list(states), dominant=self.dominant, atilde0=self.atilde0, geodetic=self.geodetic,
                spec_deg=self.spec_deg, spec_cell=self.spec_cell)
        return self._subsystems[key]

    def integrate(self, c0, t_max=None, frame="bh", *, t_eval=None, n_out=400, rtol=1e-10, c_rel=1e-3,
                  c_floor=1e-12, X_floor=None, sin_stop=1e-6, align_stop=None, phase_gauge="parallel", method="auto",
                  kernel="auto", prune=True, rotation=None, max_steps=None, max_wall=None, verbose=False):
        """Integrate the master equations from the BH-frame amplitudes ``c0``.

        Parameters
        ----------
        c0 : (N,) complex
            Initial amplitudes on the BH-frame basis ``|n l m>`` (use
            :meth:`locked_initial_state` / :meth:`unlocked_initial_state`).
            The initial BH mass, spin and obliquity are ``M_0 = 1``,
            ``atilde0`` and ``beta0`` of the system.
        t_max : float
            Final time in units of ``M_0`` (or give ``t_eval``).
        frame : "bh", "orbit" or "inertial"
        t_eval : array, optional
            Times at which the state is stored (the integrator lands on them
            exactly; ``t = 0`` is always stored).  Default
            ``time_grid(t_max, n_out)``, logarithmic.
        rtol : float
            Relative tolerance per step, applied to the modulus of each
            complex amplitude, to ``M``, ``S``, and to the norms of the
            vectors of the inertial run.
        c_rel, c_floor : float
            An amplitude smaller than ``c_rel`` times the norm of the state is
            controlled to the absolute accuracy ``rtol * c_rel * ||c||``
            (plus ``rtol * c_floor``): its contribution to every observable is
            then accurate to ``rtol * c_rel`` relative to the dominant state.
            ``c_rel = 0`` enforces a relative accuracy on every amplitude
            (several times more steps when small admixtures oscillate).
        X_floor : float
            Stop when ``X = M_c/M`` falls below it (default ``1e-8 X_0``).
        sin_stop : float
            ``bh``/``orbit`` frames only: stop when ``sin(beta)`` falls below
            it (coordinate singularity of the node-locked frames).
        align_stop : float, optional
            ``inertial`` frame only: stop when the system has reached
            alignment, ``sin(beta) < align_stop`` with ``cos(beta) > 0``
            (default: never; the inertial run passes freely through
            ``beta = 0, pi``).
        phase_gauge : "parallel" or "fixed"
            Global phase convention (see the module docstring).
        method : "auto", "dop853", or a SciPy method name
            ``"dop853"`` is the built-in stepper (default when numba is
            available); ``"DOP853"``, ``"Radau"``, ``"BDF"``, ``"LSODA"``, ...
            go through ``scipy.integrate.solve_ivp``.
        kernel : "auto", "fast" or "numpy"
            Right-hand side used by the SciPy path: the loop kernel (compiled
            if numba is present) or the literal numpy transcription.
        prune : bool
            Drop the states that are neither populated initially nor coupled
            to populated ones (e.g. ``|100>, |200>``, Sec. 5.1); they are
            reported as exactly empty.
        rotation : 3x3 array, optional
            ``frame="inertial"`` only: orientation of the fixed axes relative
            to the initial BH frame (default identity).
        max_steps, max_wall : optional limits on accepted+rejected steps and
            on wall-clock seconds.
        """
        c0 = np.asarray(c0, dtype=complex)
        if c0.shape != (self.N,):
            raise ValueError(f"c0 must have shape ({self.N},)")
        if abs(np.vdot(c0, c0).real - 1.0) > 1e-10:
            raise ValueError("the initial amplitudes must be unit-normalised (M_c0 = X0 M_0 carries the mass)")
        if prune:
            active = self.basis.coupled_set(np.nonzero(c0)[0])
            sub_states = self.basis.subbasis(active).states
            if len(sub_states) < self.N:
                sub = self._subsystem(sub_states)
                idx = [self.basis.index(*s) for s in sub_states]
                sol = sub.integrate(c0[idx], t_max, frame, t_eval=t_eval, n_out=n_out, rtol=rtol,
                                    c_rel=c_rel, c_floor=c_floor, X_floor=X_floor, sin_stop=sin_stop,
                                    align_stop=align_stop, phase_gauge=phase_gauge, method=method,
                                    kernel=kernel, prune=False, rotation=rotation, max_steps=max_steps,
                                    max_wall=max_wall, verbose=verbose)
                return self._embed(sol, idx)
        return self._integrate(c0, t_max, frame, t_eval, n_out, rtol, c_rel, c_floor, X_floor, sin_stop, align_stop,
                               phase_gauge, method, kernel, rotation, max_steps, max_wall, verbose)

    def _embed(self, sol, idx):
        """Pad a solution of a pruned sub-basis with the (empty) inert states."""
        data = dict(sol._data)
        for key in ("c_bh", "c_orb", "psi"):
            if key in data:
                full = np.zeros((data[key].shape[0], self.N), dtype=complex)
                full[:, idx] = data[key]
                data[key] = full
        info = dict(sol.info)
        info["integrated_states"] = info["states"]
        info["states"] = [list(s) for s in self.basis.states]
        info["pruned_states"] = [list(s) for i, s in enumerate(self.basis.states) if i not in idx]
        return Solution(data, info)

    def _groups(self, fid, rtol, c_floor):
        """Error-control groups: each complex amplitude, each vector, each scalar."""
        N = self.N
        ny = 2 * N + (8 if fid == 2 else 5)
        gid = np.zeros(ny, dtype=np.int64)
        gid[:N] = np.arange(N)
        gid[N:2 * N] = np.arange(N)
        gatol = [rtol * c_floor] * N
        if fid == 2:
            gid[2 * N] = N                      # M
            gid[2 * N + 1:2 * N + 4] = N + 1    # S vector
            gid[2 * N + 4:2 * N + 7] = N + 2    # L_* vector
            gid[2 * N + 7] = N + 3              # int cos(beta) dt: not error-controlled
            gatol += [0.0, 0.0, 0.0, 1e300]
        else:
            gid[2 * N:2 * N + 5] = N + np.arange(5)     # M, S, beta, varphi, int cos(beta) dt
            gatol += [0.0, 0.0, rtol * 1e-3, rtol, 1e300]
        return gid, np.array(gatol)

    def _integrate(self, c0, t_max, frame, t_eval, n_out, rtol, c_rel, c_floor, X_floor, sin_stop, align_stop,
                   phase_gauge, method, kernel, rotation, max_steps, max_wall, verbose):
        fid = FRAMES[frame]
        if phase_gauge not in ("parallel", "fixed"):
            raise ValueError("phase_gauge must be 'parallel' or 'fixed'")
        gauge = phase_gauge == "parallel"
        if t_eval is None:
            if t_max is None:
                raise ValueError("give t_max or t_eval")
            t_eval = time_grid(t_max, n_out)
        t_eval = np.unique(np.asarray(t_eval, dtype=float))
        t_eval = np.ascontiguousarray(t_eval[t_eval > 0.0])
        if t_max is not None:
            t_eval = np.ascontiguousarray(t_eval[t_eval <= t_max])
        X_floor = 1e-8 * self.X0 if X_floor is None else float(X_floor)
        align_stop = 0.0 if align_stop is None else float(align_stop)
        if method == "auto":
            method = "dop853" if (HAVE_NUMBA and kernel != "numpy") else "DOP853"
        N = self.N
        y = np.ascontiguousarray(self.pack(fid, c0, 1.0, self.S0, self.beta0, 0.0, rotation))
        ny = y.size
        gid, gatol = self._groups(fid, rtol, c_floor)
        self._patch = self._surrogate.patch(self.alpha0, self.atilde0)
        ipar, fpar = self._kernel_pars(fid, gauge)
        b = self.basis
        wc = np.zeros((_k.NWC, N), dtype=np.complex128)
        mon = np.zeros(_k.NMON)
        _k.monitor(y, ipar, fpar, b.mz, b.lp, wc, mon)
        cons0 = np.array([mon[0], mon[1], mon[2], mon[3], mon[4], mon[5], mon[6],
                          max(abs(mon[6]), self.S0 + self.Mc0 / self.mu)])
        cons = np.zeros(5)
        st = np.zeros(9)
        _k.update_diagnostics(True, mon, 0.0, fid, cons0, cons, st)
        n_eval = t_eval.size
        out_y = np.zeros((n_eval, ny))
        out_aux = np.zeros((n_eval, 4))
        counters = np.zeros(3, dtype=np.int64)
        y_init = y.copy()
        aux_init = np.array([mon[7], mon[7], mon[7], 0.0])
        self._domain_error = None
        t0_wall = time.time()
        t0_cpu = time.process_time()
        args = dict(y=y, t_eval=t_eval, rtol=rtol, gid=gid, gatol=gatol, X_floor=X_floor, sin_stop=sin_stop,
                    align_stop=align_stop, c_rel=c_rel, fid=fid, gauge=gauge, out_y=out_y, out_aux=out_aux,
                    cons0=cons0, cons=cons, st=st,
                    counters=counters, max_steps=max_steps, max_wall=max_wall, verbose=verbose,
                    t0_wall=t0_wall)
        if method == "dop853":
            status, t, k = self._run_builtin(**args)
            kernel_used = "numba" if HAVE_NUMBA else "python-loops"
        else:
            status, t, k, kernel_used = self._run_scipy(method=method, kernel=kernel, **args)
        wall = time.time() - t0_wall
        cpu = time.process_time() - t0_cpu
        # assemble the stored samples (initial state, landed outputs, final state if stopped early)
        ts = [0.0] + list(t_eval[:k])
        Y = [y_init] + [out_y[i] for i in range(k)]
        AUX = [aux_init] + [out_aux[i] for i in range(k)]
        if status != _k.DONE and t > ts[-1]:
            _k.monitor(y, ipar, fpar, b.mz, b.lp, wc, mon)
            ts.append(t)
            Y.append(y.copy())
            mean = st[2] / st[3] if st[3] > 0 else mon[7]
            AUX.append(np.array([st[0], st[1], mean, st[5]]))
        info = {
            "frame": frame, "method": method, "kernel": kernel_used, "rtol": rtol, "c_rel": c_rel,
            "c_floor": c_floor,
            "phase_gauge": phase_gauge, "status": int(status),
            "message": _k.STATUS_TEXT[int(status)] + (f" ({self._domain_error})" if self._domain_error else ""),
            "t_end": float(t), "n_steps": int(counters[0]), "n_rejected": int(counters[1]),
            "n_rhs": int(counters[2]), "wall_time": wall, "cpu_time": cpu,
            "states": [list(s) for s in b.states], "dominant": list(self.dominant),
            "params": {"alpha0": self.alpha0, "X0": self.X0, "q": self.q, "a_orb": self.a_orb,
                       "ecc": self.ecc, "beta0": self.beta0, "cos_beta0": math.cos(self.beta0),
                       "atilde0": self.atilde0, "geodetic": self.geodetic, "L_star": self.L_star,
                       "gamma_dS": self.gamma_dS, "M_star": self.M_star, "mu": self.mu, "Mc0": self.Mc0,
                       "X_floor": X_floor, "sin_stop": sin_stop, "align_stop": align_stop},
            "spectrum": str(getattr(self.spectrum, "name", type(self.spectrum).__name__)),
            "spectrum_notes": list(self.spectrum_notes),
            "spectrum_surrogate_error": float(self._surrogate.max_err),
            "spectrum_patches": len(self._surrogate._cache),
            "conservation": {"M_tot": float(cons[0]), "J": float(cons[1]),
                             "J_vec": float(cons[2]) if fid == 2 else None,
                             "L_star": float(cons[3]), "K": float(cons[4])},
            "timescales": {k_: float(v) for k_, v in self.timescales().items()},
        }
        return self._build_solution(fid, np.array(ts), np.array(Y), np.array(AUX), info)

    # -- built-in stepper ------------------------------------------------
    def _run_builtin(self, y, t_eval, rtol, gid, gatol, X_floor, sin_stop, align_stop, c_rel, fid, gauge, out_y,
                     out_aux, cons0, cons, st, counters, max_steps, max_wall, verbose, t0_wall):
        b = self.basis
        N = self.N
        tabC, tabA, tabB, tabE3, tabE5 = _k.tableau()
        ipar, fpar = self._kernel_pars(fid, gauge)
        # initial step from the scales of the solution and of its derivative
        f0 = self.rhs_fast(fid, y, gauge)
        gn = np.zeros(gatol.size)
        gf = np.zeros(gatol.size)
        np.add.at(gn, gid, y**2)
        np.add.at(gf, gid, f0**2)
        ok = (gf > 0) & (gatol < 1e200)
        h = 0.01 * float(np.min(np.sqrt(gn[ok] + (gatol[ok] / rtol) ** 2) / np.sqrt(gf[ok]))) if ok.any() else 1.0
        h = min(h, t_eval[-1])
        t = 0.0
        k = 0
        chunk = 200_000 if HAVE_NUMBA else 500        # steps per kernel call (limits are checked in between)
        ctrl = np.array([X_floor, sin_stop, float(chunk), SpectrumSurrogate.PFRAC, align_stop, c_rel])
        total = 0
        status = _k.MAXSTEPS
        t_report = time.time()
        while True:
            if max_steps is not None:
                if total >= max_steps:
                    break
                ctrl[2] = float(min(chunk, max_steps - total))
            if max_wall is not None and time.time() - t0_wall > max_wall:
                break
            M = y[2 * N]
            S = np.linalg.norm(y[2 * N + 1:2 * N + 4]) if fid == 2 else y[2 * N + 1]
            try:
                self._patch = self._surrogate.patch(self.mu * M, S / M**2)
            except Exception as exc:      # outside the table / validity range of the spectrum
                self._domain_error = f"alpha = {self.mu * M:.6g}, atilde = {S / M**2:.6g}: {exc!r}"
                status = _k.DOMAIN
                break
            fpar[5:9] = self._patch.box
            before = counters[0] + counters[1]
            status, t, h, k = _k.dop853_run(y, t, h, t_eval, k, rtol, gid, gatol, ctrl, ipar, fpar, b.mz, b.lp,
                                            self._mstart, self._vinv, self._Qr, self._Qi, self._patch.coef,
                                            out_y, out_aux, cons0, cons, st, counters, tabC, tabA, tabB,
                                            tabE3, tabE5)
            total += counters[0] + counters[1] - before
            if verbose and time.time() - t_report > 5.0:
                t_report = time.time()
                print(f"   t = {t:.4e} ({k}/{t_eval.size} outputs), {total} steps, h = {h:.3e}, "
                      f"{time.time() - t0_wall:.0f} s", flush=True)
            if status in (_k.PATCH, _k.MAXSTEPS):
                status = _k.MAXSTEPS
                continue
            break
        return status, t, k

    # -- SciPy path ------------------------------------------------------
    def _run_scipy(self, method, kernel, y, t_eval, rtol, gid, gatol, X_floor, sin_stop, align_stop, c_rel, fid,
                   gauge, out_y, out_aux, cons0, cons, st, counters, max_steps, max_wall, verbose, t0_wall):
        b = self.basis
        N = self.N
        use_fast = (kernel == "fast") or (kernel == "auto" and HAVE_NUMBA)
        ipar, fpar = self._kernel_pars(fid, gauge)
        wc = np.zeros((_k.NWC, N), dtype=np.complex128)
        wr = np.zeros(2 * self._patch.nd + 2)
        mon = np.zeros(_k.NMON)
        dy = np.zeros_like(y)
        nfev = [0]

        if use_fast:
            def fun(t, yy):
                nfev[0] += 1
                _k.rhs(np.ascontiguousarray(yy), dy, ipar, fpar, b.mz, b.lp, self._mstart, self._vinv, self._Qr,
                       self._Qi, self._patch.coef, wc, wr)
                return dy.copy()
        else:
            lit = (self.rhs_bh, self.rhs_orbit, self.rhs_inertial)[fid]

            def fun(t, yy):
                nfev[0] += 1
                return lit(yy, gauge)

        def mon_of(yy):
            _k.monitor(np.ascontiguousarray(yy), ipar, fpar, b.mz, b.lp, wc, mon)
            return mon

        pf = SpectrumSurrogate.PFRAC

        def ev_patch(t, yy):
            m = mon_of(yy)
            p = self._patch
            return min(pf * p.ah - abs(m[10] - p.ac), pf * p.sh - abs(m[11] - p.sc))

        def ev_X(t, yy):
            return mon_of(yy)[9] - X_floor

        def ev_sin(t, yy):
            m = mon_of(yy)
            if fid == 2:          # alignment only (cos beta > 0)
                return m[8] - align_stop if m[7] > 0.0 else 1.0
            return m[8] - sin_stop

        def ev_spin(t, yy):
            a = mon_of(yy)[11]
            return min(a, 1.0 - a)

        events = [ev_patch, ev_X, ev_spin, ev_sin]
        for e in events:
            e.terminal = True
            e.direction = -1
        codes = [_k.PATCH, _k.XFLOOR, _k.SPIN, _k.SINSTOP]
        # componentwise absolute tolerances mirroring the group scales of the built-in stepper
        atol = np.empty(y.size)
        atol[:2 * N] = rtol * max(c_rel, 1e-6)
        if fid == 2:
            atol[2 * N] = 0.0
            atol[2 * N + 1:2 * N + 4] = rtol * 1e-2 * self.S0
            atol[2 * N + 4:2 * N + 7] = rtol * 1e-2 * self.L_star
            atol[2 * N + 7] = t_eval[-1]          # int cos(beta) dt: effectively not error-controlled
        else:
            atol[2 * N:] = [0.0, 0.0, rtol * 1e-3, rtol, t_eval[-1]]
        atol = np.maximum(atol, 1e-300)
        t = 0.0
        k = 0
        h = None
        status = _k.DONE
        total = 0
        t_report = time.time()
        while k < t_eval.size:
            M = y[2 * N]
            S = np.linalg.norm(y[2 * N + 1:2 * N + 4]) if fid == 2 else y[2 * N + 1]
            try:
                self._patch = self._surrogate.patch(self.mu * M, S / M**2)
            except Exception as exc:      # outside the table / validity range of the spectrum
                self._domain_error = f"alpha = {self.mu * M:.6g}, atilde = {S / M**2:.6g}: {exc!r}"
                status = _k.DOMAIN
                break
            fpar[5:9] = self._patch.box
            if X_floor > 0 and mon_of(y)[9] < X_floor:
                status = _k.XFLOOR
                break
            if t_eval[k] - t <= 0.0:
                out_y[k] = y
                out_aux[k] = [st[0], st[1], mon_of(y)[7], st[5]]
                k += 1
                continue
            kw = {} if h is None else {"first_step": min(h, t_eval[k] - t)}
            sol = solve_ivp(fun, (t, t_eval[k]), y, method=method, rtol=rtol, atol=atol, events=events, **kw)
            if sol.status < 0:
                status = _k.FAILED
                break
            for j in range(1, sol.t.size):
                m = mon_of(sol.y[:, j])
                _k.update_diagnostics(False, m, sol.t[j] - sol.t[j - 1], fid, cons0, cons, st)
            counters[0] += sol.t.size - 1
            total += sol.t.size - 1
            if sol.t.size > 2:
                h = float(np.max(np.diff(sol.t)[:-1]))
            elif sol.t.size == 2 and h is None:
                h = float(sol.t[1] - sol.t[0])
            y[:] = sol.y[:, -1]
            t = float(sol.t[-1])
            if sol.status == 1:
                which = [i for i, te in enumerate(sol.t_events) if te.size > 0]
                code = codes[which[0]] if which else _k.FAILED
                if code == _k.PATCH:
                    continue
                status = code
                break
            t = float(t_eval[k])
            m = mon_of(y)
            out_y[k] = y
            out_aux[k] = [st[0], st[1], st[2] / st[3] if st[3] > 0 else m[7], st[5]]
            st[0] = st[1] = m[7]
            st[2] = st[3] = 0.0
            k += 1
            if verbose and time.time() - t_report > 5.0:
                t_report = time.time()
                print(f"   t = {t:.4e} ({k}/{t_eval.size} outputs), {total} steps, "
                      f"{time.time() - t0_wall:.0f} s", flush=True)
            if max_steps is not None and total >= max_steps:
                status = _k.MAXSTEPS
                break
            if max_wall is not None and time.time() - t0_wall > max_wall:
                status = _k.MAXSTEPS
                break
        counters[2] += nfev[0]
        return status, t, k, ("fast-" + ("numba" if HAVE_NUMBA else "python-loops")) if use_fast else "numpy"

    # -- post-processing -------------------------------------------------
    def _build_solution(self, fid, t, Y, AUX, info):
        N = self.N
        nt = t.size
        keys1 = ["M", "S", "beta", "cos_beta", "varphi", "Omega_z", "beta_dot", "varphi_dot", "M_dot",
                 "S_dot", "J", "K", "Mc"]
        out = {k: np.zeros(nt) for k in keys1}
        c_bh = np.zeros((nt, N), dtype=complex)
        c_orb = np.zeros((nt, N), dtype=complex)
        Sc = np.zeros((nt, 3))
        Sc_orb = np.zeros((nt, 3))
        tau = np.zeros((nt, 3))
        tau_star = np.zeros((nt, 3))
        extra = {}
        if fid == 2:
            extra = {"psi": np.zeros((nt, N), dtype=complex), "S_vec": np.zeros((nt, 3)),
                     "L_vec": np.zeros((nt, 3)), "J_vec": np.zeros((nt, 3))}
        y_hint = None
        patch_saved = self._patch
        with np.errstate(divide="ignore", invalid="ignore"):
            for i in range(nt):
                u = self.unpack(fid, Y[i], y_hint)
                M, S, beta = u["M"], u["S"], u["beta"]
                Q = self.bh_quantities(u["c_bh"], M, S, beta)
                c_bh[i] = u["c_bh"]
                c_orb[i] = u["c_orb"]
                Sc[i] = Q["Sc"]
                sb, cb = math.sin(beta), math.cos(beta)
                Sc_orb[i] = [cb * Q["Sc"][0] - sb * Q["Sc"][2], Q["Sc"][1], sb * Q["Sc"][0] + cb * Q["Sc"][2]]
                tau[i] = Q["tau"]
                tau_star[i] = Q["tau_star"]
                out["M"][i] = M
                out["S"][i] = S
                out["beta"][i] = beta
                out["cos_beta"][i] = u["cos_beta"]
                out["varphi"][i] = u["varphi"] if fid < 2 else AUX[i, 3]
                for k in ("Omega_z", "beta_dot", "varphi_dot", "M_dot", "S_dot", "J", "K", "Mc"):
                    out[k][i] = Q[k]
                if fid == 2:
                    y_hint = u["R"][:, 1]
                    extra["psi"][i] = u["psi"]
                    extra["S_vec"][i] = u["S_vec"]
                    extra["L_vec"][i] = u["L_vec"]
                    extra["J_vec"][i] = u["S_vec"] + u["L_vec"] + u["R"] @ Q["Sc"]
        self._patch = patch_saved
        data = {"t": t, **out}
        data["atilde"] = out["S"] / out["M"] ** 2
        data["alpha"] = self.mu * out["M"]
        data["X"] = out["Mc"] / out["M"]
        data["M_tot"] = out["M"] + out["Mc"]
        data["L_star"] = (np.linalg.norm(extra["L_vec"], axis=1) if fid == 2 else np.full(nt, self.L_star))
        # time average of cos(beta) over (t_{i-1}, t_i] from the quadrature variable (last entry of y)
        Cint = Y[:, -1]
        mean = out["cos_beta"].copy()
        dt = np.diff(t)
        ok = dt > 0
        mean[1:][ok] = np.diff(Cint)[ok] / dt[ok]
        data.update({"c_bh": c_bh, "c_orb": c_orb, "Sc": Sc, "Sc_orb": Sc_orb,
                     "Sc_norm": np.linalg.norm(Sc, axis=1), "tau": tau, "tau_star": tau_star,
                     "cos_beta_min": AUX[:, 0], "cos_beta_max": AUX[:, 1], "cos_beta_mean": mean,
                     "y": Y})
        data.update(extra)
        return Solution(data, info)
