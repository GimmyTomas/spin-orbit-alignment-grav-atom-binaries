# `gravatom`

The numerical package of the repository: the spectrum of the gravitational atom, the master equations of
Sec. 2 in three formulations, the reduced flows and final states of Secs. 3 and 4, and the timescales of
Secs. 2.3, 3.6, 4.4 and 6. It is not installed: run Python from the repository root (every script of the
repository puts the root on `sys.path` itself). Units and notation are those of the top-level
[README](../README.md#conventions).

## Modules

| module | contents |
|---|---|
| `spectrum.py` | the interface of every spectrum object: `E`, `Gamma`, `dE` (splittings, free of cancellation errors), `omega`, `threshold`, all returning the dimensionless `M E`, `M Gamma` as functions of `alpha = mu M` and `atilde` (`M` the current BH mass); `Detweiler`, the small-`alpha` formulae `eqn:E_nlm`, `eqn:Gamma_nlm`; `threshold_analytic` (`eqn:threshold`) |
| `leaver.py` | the numerically exact spectrum: Leaver's continued fraction in arbitrary precision, and an independent direct solver (Frobenius series at the horizon, asymptotic series at infinity, analytic continuation, root of the Wronskian) with a spectral angular eigenvalue; branch tracking from the hydrogenic limit. `Leaver` solves any `(n, l, m)` on demand (a fraction of a second to a few seconds per point); `LeaverTable` interpolates the shipped tables (about 10 µs per multiplet), for use inside ODE right-hand sides; `solve_omega` returns full-precision `mpmath` frequencies |
| `data/` | `leaver_n2l1.npz`, `leaver_n3l2.npz`: the (2,1) and (3,2) multiplets on 48 × 40 Chebyshev nodes in `(alpha, arcsin atilde)`, `alpha` in [0.01, 0.45], `atilde` in [0, 0.998], with the raw frequencies and the build metadata (`LeaverTable.load().info()`: grid, build time, measured accuracy). Rebuilt and checked by `validation/build_leaver_tables.py` |
| `algebra.py` | `Basis`: angular-momentum matrices (`eqn:Lz-matrix-elements`, `eqn:Lxy-matrix-elements`), Wigner small-d matrices (`eqn:rotated-nlm`) and rotation operators, exact hydrogenic radial integrals, and the matrix of the orbit-averaged quadrupole `eqn:Vbar-quad` for any direction of `L_hat_*`, from angular quadrature and exact radial integrals (not from the shortcut `eqn:Vbar-L*`, which is checked against it); `tidal_coefficients` |
| `master.py` | `MasterSystem`: the master equations `eqn:master-ca` ... `eqn:master-varphi` in the BH frame (`frame="bh"`), in the orbit frame (`"orbit"`, `eqn:master-cprime`) and in a gauge-free formulation in fixed axes (`"inertial"`, derived in the module docstring), which passes through `beta = 0, pi`; the initial states of Sec. 5.1; `integrate` returns a `Solution` (time series, conservation diagnostics, `save`/`load` to `.npz`). `TABLE_RUNS`, `table_orbit` and `table_system` define the seven runs of Table 1 |
| `_master_kernels.py`, `_master_dop853.py` | loop-level right-hand sides of the three formulations and the adaptive Dormand-Prince 8(5,3) stepper, with the conservation of `M + M_c`, `J` and `K` (`eqn:Scons`) monitored at every accepted step; compiled with numba when it is available |
| `locked.py` | Sec. 3: `ThresholdCurve`; `Locked`, the reduced flow `eqn:dotX-reduced`, `eqn:cosbeta-reduced`, `eqn:dotphi-locked` along the threshold, its integration, the final state of Sec. 3.5 and the timescales of Sec. 3.6; `locked_final_state`, `locked_final_state_map` (vectorised endpoints, Fig. 2). Outcome codes `ALIGN, ANTI, EXHAUST, UNDETERMINED` and `OUTCOME_NAMES` |
| `unlocked.py` | Sec. 4: orbit-frame widths `eqn:unlocked-widths` and frequencies `eqn:unlocked-frequencies` for any `l`; `Unlocked`, the single-state flow of Sec. 4.2 with the timescales of Sec. 4.4 and `eqn:T_flip`; `unlocked_final_state`, `unlocked_final_state_map` (`eqn:J-unlocked`, `eqn:branches` and the classification of Fig. 3) |
| `timescales.py` | `L_*`, `gamma_dS`, the tidal coefficients `C, C_1, C_2` for any `(n, l)`, `T_tidal`, `T_lt`, `T_abs` (from their definitions through a spectrum object, and the explicit forms as printed), `eqn:timescales-ratio`, `eqn:a-hyperfine`, `eqn:T_merger`, `a_Omega`, `C_3`, and the inverse problems that fix the orbits of Table 1; `to_years` |
| `alignment_merger.py` | Sec. 6 and Fig. 6: the ratios `T_align/T_merger` in three modes (`"printed"`: the closed forms as printed; `"assembled"`: the same approximation built from the definitions of the timescales; `"full"`: the complete `eqn:T_align`, `eqn:Talign-unlocked`), and the boundary lines of Fig. 6 |
| `constants.py` | `G M_sun/c^3` and the Julian year |

Functions named `*_printed` or `*_explicit` transcribe a closed form as printed in the paper; the plain
names implement the definition. Every spectrum-dependent function takes a `spectrum=` argument; the
default is `Detweiler()` (with `E = mu` in the widths, the approximation under which the explicit
formulae of the paper are derived), and `LeaverTable.load()` is the numerically exact alternative used
for the runs of Sec. 5.

## Usage

The snippets below run as they are from the repository root; the comments give their output.

**Spectrum.**

```python
from gravatom.spectrum import Detweiler
from gravatom.leaver import Leaver, LeaverTable

tab = LeaverTable.load()                      # shipped (2,1) table; LeaverTable.load((2, 1), (3, 2)) adds (3,2)
alpha = 0.2
at = tab.threshold(2, 1, 1, alpha)            # spin at which Gamma_211 = 0: 0.68705
print(tab.dE(2, 1, 1, 0, alpha, at))          # M (E_211 - E_210) = 4.5185e-06 (always use dE for splittings)
print(tab.Gamma(2, 1, 0, alpha, at))          # M Gamma_210 = -2.4030e-08
print(Detweiler().Gamma(2, 1, 0, alpha, at))  # eqn:Gamma_nlm at the same point: -7.4034e-09
print(Leaver().omega(2, 1, 0, alpha, at))     # solved on demand (any n, l, m): 0.198953 - 2.4030e-08j
```

**Master equations: a run of Table 1** (the locked alignment run of Fig. 4; about 2 s with numba).

```python
from gravatom.leaver import LeaverTable
from gravatom.locked import Locked
from gravatom.master import table_system

spec = LeaverTable.load()
sy, c0 = table_system("locked-alignment", spectrum=spec)  # orbit from B_0 = 0.04, T_lt,0/T_tidal,0 = 0.02
print(sy.q, sy.a_orb)                                     # 1.01384 1148.40
T_align0 = Locked(sy.alpha0, sy.X0, 0.85, sy.q, sy.a_orb, spectrum=spec).T_align()  # eqn:T_align at t = 0
sol = sy.integrate(c0, t_max=10 * T_align0, frame="bh")  # rtol = 1e-10 by default
print(sol.X[-1], sol.cos_beta[-1])                        # 0.023671 0.9999996: aligned, X_f as in Table 1
print(sol.conservation)                                   # max. relative drifts of M + M_c, |J|, K: 1e-13 or less
```

`c0` is the initial state of Sec. 5.1 (`|211>` dressed by `eqn:adiabatic-elimination`); for the unlocked
runs `table_system` returns the orbit-aligned eigenstate `|2 1 m'_0>`, and those runs are integrated with
`frame="inertial", align_stop=1e-6` (see the `MasterSystem.integrate` docstring and `figures/common/runs.py`
for the settings of the paper's runs). `Solution` holds `t, M, atilde, X, beta, cos_beta, varphi`, the
amplitudes in both frames (`c_bh`, `c_orb`), the cloud spin, the torques, `J`, `K`, the nutation band
`cos_beta_min/max/mean`, and `info` (parameters, step counts, conservation).

**Reduced flows and predicted final states.**

```python
import numpy as np
from gravatom.leaver import LeaverTable
from gravatom.master import table_orbit
from gravatom.locked import Locked, locked_final_state, OUTCOME_NAMES
from gravatom.unlocked import Unlocked

spec = LeaverTable.load()

# locked co-precession (Sec. 3): the locked exhaustion run, evaluated as in Fig. 4
q, a = table_orbit("locked-exhaustion", spec)
lk = Locked(0.2, 0.08, 0.65, q, a, spectrum=spec, initial_K="seeded", splitting="spectrum")
fs = lk.final_state()                                 # Sec. 3.5, from the conservation laws
print(OUTCOME_NAMES[fs.outcome], fs.cosbeta_f)        # exhaustion 0.82511
red = lk.integrate()                                  # eqn:dotX-reduced along the threshold
print(red.status, red.cosbeta[-1])                    # exhausted 0.82511

# outcome map as in Fig. 2 (vectorised; the analytic threshold eqn:threshold by default)
X0, cb0 = np.meshgrid([0.01, 0.03, 0.05, 0.07], [-0.9, 0.0, 0.9])
print(locked_final_state(0.1, X0, cb0, B0=1.0).outcome)   # rows: [2 2 1 1], [2 2 2 2], [0 0 0 0]

# unlocked alignment (Sec. 4): the unlocked alignment run
q, a = table_orbit("unlocked-alignment", spec)
un = Unlocked(0.08, 0.0128, 0.75, q, a, spectrum=spec)
fs = un.final_state()                                 # eqn:J-unlocked, eqn:branches, logic of Fig. 3
print(OUTCOME_NAMES[fs.outcome], fs.X_f)              # alignment 0.010077
red = un.integrate()                                  # single-state flow of Sec. 4.2
print(red.status, red.X[-1])                          # aligned 0.010077
```

`initial_K="seeded"` and `splitting="spectrum"` are the two conventions of the reduced curves of Fig. 4
(see [`figures/README.md`](../figures/README.md)); the defaults of `Locked` are the equations of Sec. 3 as
printed.

**Timescales** (in units of `M_0`; `|211>` with the BH on its threshold, `e = 0`).

```python
from gravatom import timescales as ts
from gravatom.alignment_merger import ratio_locked_merger
from gravatom.leaver import LeaverTable
from gravatom.locked import Locked

spec = LeaverTable.load()
alpha, q, a, X = 0.2, 1.0, 1000.0, 0.01
print(ts.T_lt_threshold(alpha), ts.T_lt_threshold(alpha, spectrum=spec))  # eqn:T_lt: 2.71875e5 (Detweiler), 2.21313e5 (Leaver)
print(ts.T_abs(alpha), ts.T_abs(alpha, spectrum=spec))                    # eqn:T_abs: 1.35937e8, 4.16155e7
print(ts.T_tidal(alpha, q, a, X))                                         # eqn:T_tidal: 7.92079e6
print(ts.timescales_ratio(alpha, q, a, X))                                # T_lt/T_tidal = 0.0343242
print(ts.to_years(ts.T_abs(alpha), M_in_Msun=10))                         # 2.1217e-4 yr
lk = Locked(alpha, X, 0.9, q, a)                                          # Sec. 3.6 at this state
print(lk.T_depl(), lk.T_align(), lk.T_prec())                             # 1.6384e9 2.3473e10 1.2608e7
print(ratio_locked_merger(alpha, a, q, X))                                # eqn:ratio-locked-merger: 2.532
```

## numba

`numba` compiles the loop kernels of `master.py` (about 0.3 µs per right-hand side). Without it,
`MasterSystem.integrate` falls back to `scipy.integrate.solve_ivp` with the literal numpy right-hand side
(about 100 µs per right-hand side): a locked run of Table 1 takes 2-8 minutes instead of 1-2 seconds
(`method="Radau"` is offered for those runs), while the unlocked runs, which take 2e6 to 6e7 steps, become
impractical. Everything else in the package is plain NumPy/SciPy/mpmath. Setting the environment variable
`GRAVATOM_NO_NUMBA=1` disables numba even when it is installed.
