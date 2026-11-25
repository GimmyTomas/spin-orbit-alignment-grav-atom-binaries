# `validation/`: tests of the numerical code

The scripts in `symbolic/` check the analytical results of the paper; the figure scripts reproduce its
figures and tables. The scripts here test the numerical code in `gravatom/` itself: the spectrum computed
with Leaver's method and its shipped tables, the integrator of the master equations, the reduced flows,
and the agreement between the analytical reductions of Secs. 3-4 and direct integrations of the master
equations on runs other than those of the paper. They use the same tagged checks as the rest of the
repository (see the top-level [README](../README.md#how-the-repository-relates-to-the-printed-paper)) and
exit with code 0 iff no check fails.

## How to run

    python validation/validate_leaver.py                     # spectrum and tables (about 2 min on 10 cores)
    python validation/validate_master.py --spectrum both     # integrator (about 20 s)
    python validation/validate_reduced.py                    # reduced flows, endpoints, timescales (about 20 s)
    python validation/validate_dynamics.py                   # Secs. 3-4 against the master equations (about 2 min)

## Scripts

Times are approximate wall times on a 10-core laptop, with numba.

| script | what it does | time |
|---|---|---|
| `validate_leaver.py` | The Leaver spectrum (`gravatom.leaver`), sections A-G: convergence of the continued fraction in depth and in working precision, and the angular eigenvalue; agreement of the continued fraction, the independent direct solver and a brute-force SciPy integration of the radial equation that shares no code with either; the small-`alpha` limits `eqn:E_nlm` (through the `alpha^5` hyperfine term, with an `O(alpha^6)` remainder) and `eqn:Gamma_nlm`; `Gamma_211 = 0` exactly where `E_211 = Omega_+`; Table I of Dolan, Phys. Rev. D 76, 084001 (2007); accuracy, derivatives and speed of the shipped tables (also beyond `atilde = 0.998`); the numbers the paper uses on the \|211> threshold. Options `--jobs N` (default: all cores), `--points K` (random points of the table test) | 2 min |
| `validate_master.py` | The integrator (`gravatom.master`), sections A-G: the algebra against `eqn:Vbar-L*`, `eqn:Vb1a-Vb2a`, `eqn:tidal-coefficients` and the parity selection rule of Sec. 5.1; the Runge-Kutta tableau and stepper; the compiled kernels against the literal numpy transcription of the equations; every printed master equation (`eqn:Omega`, `eqn:Omega-z`, `eqn:master-ca`, `eqn:master-cprime`, `eqn:master-Mdot`, `eqn:master-Sdot`, `eqn:master-beta`, `eqn:master-varphi`) against the rates measured in the gauge-free inertial formulation at random states, with mutation tests; the initial states of Sec. 5.1 and the orbits of Table 1; agreement of the three formulations on slow observables in both regimes, with and without geodetic precession, conservation laws at every step, passage through `beta = 0`, an orbit flip; a convergence table in `rtol`. Options `--spectrum detweiler\|leaver\|both` (default `detweiler`), `--fast` | 20 s (`both`) |
| `validate_reduced.py` | `gravatom.timescales`, `locked`, `unlocked`, `alignment_merger` (Secs. 2.3, 3, 4, 5.1, 6). Every check compares two computations with independent content: an integrated reduced flow against the closed-form endpoint from the conservation laws, a printed formula against the same quantity assembled from the definitions, a rate against finite differences of the conserved geometry; the numbers quoted in the paper. No options | 20 s |
| `validate_dynamics.py` | Every statement of Secs. 3-4 about the dynamics against what the master equations do, on 101 integrations that are not runs of the paper. Sections A-E (locked: quasi-steady populations and torques, threshold drift and its lag, the reduced flow and its endpoints, the timescales, retrograde orbits with `a < a_Omega`), F-I (unlocked: orbit-frame frequencies and widths, the single-state flow, the timescales, the growth of an unlocked cloud), J (higher-`n` states and the parity rule of Sec. 5.1), K (mutation tests). For a leading-order statement the residual is measured at two or more values of the small parameter (`T_lt/T_tidal` or `T_tidal/T_lt`), and its scaling exponent and extrapolated limit are checked. Options `--fast` (fewer and cheaper integrations), `--spectrum leaver\|detweiler`, `--jobs N` (default 5), `--only ACD`, `--cache DIR` | 2 min (5 processes) |
| `build_leaver_tables.py` | Builds the shipped tables `gravatom/data/leaver_n2l1.npz` (default) and `--nl 3 2` (`leaver_n3l2.npz`), or checks them (`--check K`); see below | see below |
| `benchmark_master.py` | Integrates each run of Table 1 for the duration shown in Figs. 4-5 and prints wall time, number of steps, conservation diagnostics and final state. A performance summary, not a test. Options `--spectrum detweiler\|leaver` (default `detweiler`), `--runs name,name`, `--rtol`, `--frame`, `--tmax`, `--save DIR`, `--printed` (the rounded `(q, a)` of Table 1) | about 10 min on one core |

## Leaver tables

`gravatom/data/` ships the frequencies of the (2,1) triplet and of the (3,2) quintuplet on 48 × 40
Chebyshev nodes in `(alpha, arcsin atilde)`, `alpha` in [0.01, 0.45], `atilde` in [0, 0.998].
`gravatom.leaver.LeaverTable` interpolates them; the build metadata, including the measured accuracy,
are stored in the files (`LeaverTable.load().info()`). The nodes are solved with the direct solver, whose
cost does not depend on `alpha`, and every node where Leaver's continued fraction needs fewer than 30000
terms is re-solved with it (4116 of the 5760 (2,1) solutions; largest distance between the two roots
7e-17 of the width). Against fresh solutions at 40 random off-grid points the largest relative errors are,
for (2,1), 4e-9 (widths), 1e-11 (hyperfine splittings), 1e-11 (binding energies), and for (3,2), 3e-10,
3e-14, 3e-11.

    python validation/build_leaver_tables.py --check 40          # spot-check the (2,1) table at 40 random points
    python validation/build_leaver_tables.py --nl 3 2 --check 40
    python validation/build_leaver_tables.py                     # rebuild (2,1): about 8 min on 10 cores
    python validation/build_leaver_tables.py --nl 3 2            # rebuild (3,2): about 24 min on 8 cores

`--check K` solves `K` random points afresh (with the continued fraction where it needs fewer than
`--check-cf-depth` terms, the direct solver elsewhere) and compares them with the table (exit code 0 iff
the largest relative error is below `--tol`, default 1e-6). A build overwrites the shipped file unless
`--out FILE` is given, and ends with the same test at `--selftest` points (default 40), whose result it
records in the file (`--check K --record` stores the result of a later check in the same way, i.e. it
modifies the table file).

## How it works

- Tagged checks: `symbolic/checklib/verify.py` (`Checker`), as everywhere in the repository.
- The independent computations of `validate_leaver.py`, `validate_dynamics.py` and
  `build_leaver_tables.py` are distributed over worker processes (`--jobs`). Apart from temporary files,
  only `build_leaver_tables.py` (the table), `validate_dynamics.py --cache DIR` and
  `benchmark_master.py --save DIR` write to disk.
- `validate_master.py` and `validate_dynamics.py` need numba for their integrations. Without it,
  `validate_master.py` shortens the integrated runs and skips the orbit flip and the convergence table,
  while `validate_dynamics.py` prints a warning and becomes impractically slow.
