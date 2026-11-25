# `symbolic/`: the analytical results of the paper, re-derived

Each script re-derives the results of one or two (sub)sections of the paper from more primitive
ingredients (the Kerr metric, the hydrogenic wavefunctions, the Kepler problem, explicit rotation
matrices, the definitions of Sec. 2) and compares them with the expressions printed in the paper, which
it identifies by their LaTeX `\label` (`eqn:T_tidal`, ...). Identities are proved with SymPy where possible
and otherwise verified numerically at 40 significant digits; numbers quoted in the paper are recomputed
to their printed digits. Each check prints one tagged line (the tags are defined in the top-level
[README](../README.md#how-the-repository-relates-to-the-printed-paper)); a script exits with code 0 iff
none of its lines is `[FAIL]`. The 18 scripts make about 1200 checks.

## How to run

    python symbolic/run_all.py              # all scripts, one after the other (a few minutes)
    python symbolic/run_all.py -j 4         # four at a time (about 1 minute)
    python symbolic/run_all.py locked       # only the scripts whose name contains the word "locked"
    python symbolic/check_timescales.py     # a single script

`run_all.py` prints a table with the number of lines of each tag per script, then every `[NOTE]` grouped
by script, and exits with code 0 iff every script does; the full output of each script goes to
`symbolic/output/<script>.log`. `check_setup.py`, `check_tidal_perturbation.py` and `check_timescales.py`
accept `--mutate`, which perturbs some of the printed targets: every mutated check must then fail. Other
scripts run their mutation tests unconditionally (for example, `check_master_equations.py` flips every
sign of the printed master equations and shows that each flip is caught).

## Scripts

Times are approximate wall times on a 10-core laptop, measured with `-j 4`.

| script | verifies | time |
|---|---|---|
| `check_setup.py` | Sec. 2.1: `L_*` of `eqn:orbital-definitions` from the Newtonian two-body problem; the frames `eqn:axes`; `eqn:threshold` as the zero of `eqn:Gamma_nlm` with `E -> mu`; `eqn:Lz-matrix-elements`, `eqn:Lxy-matrix-elements` from the differential operators; `eqn:rotated-nlm` (the real Wigner matrix and its columns as harmonics quantised along `L_hat_*`); the spin of pure states, `eqn:cloud-observables` | 11 s |
| `check_tidal_perturbation.py` | Sec. 2.2: the multipole expansion `eqn:V` (monopole, cancellation of the dipole, no octupole inside a multiplet); the orbital period; the orbit average `eqn:Vbar-quad` over a Keplerian ellipse of arbitrary eccentricity and orientation; hydrogenic radial functions and the cloud size; `eqn:a-hyperfine` and its prefactor; the selection rules quoted in the text | 11 s |
| `check_timescales.py` | Sec. 2.3: `eqn:Vbar-L*` by explicit angular and radial integration in six multiplets (`C = 9` for (2,1) and (3,2), and `C(n, l)` in general); `eqn:T_tidal`; `eqn:Vb1a-Vb2a`, `eqn:tidal-coefficients`; frame dragging and the hyperfine term of `eqn:E_nlm` (`eqn:hyperfine`); `eqn:T_lt`, `eqn:timescales-ratio`, `eqn:T_abs`, `eqn:T-abs-explicit` with their numerical prefactors | 5 s |
| `check_noninertial_schrodinger.py` | Sec. 2.4: `eqn:rotation-identity` (components along the rotating axes, with the sign), `eqn:schrodinger-transformation`, `eqn:schrodinger-components`, `eqn:schrodinger-cprime`, the sign conventions of `eqn:rotated-nlm`; the orbit average and centre-of-mass algebra of `eqn:geodetic` (the 1PN spin-precession law itself is an input) | 14 s |
| `check_backreaction.py` | Secs. 2.5-2.6: `eqn:dotMc`, `eqn:dotM`, `eqn:cloud-spin-fluxes`, `eqn:torques`, `eqn:tidal-torques`; the geodetic terms of `eqn:dotS`, `eqn:dotSc`, `eqn:dotL` from `H_dS`; conservation of `J`; `eqn:Lcons`, `eqn:Scons`, `eqn:dotalpha-reduced` | 15 s |
| `check_frame_kinematics.py` | Secs. 2.7-2.8: `eqn:Omega`, `eqn:Omega-z` (solved, not checked), `eqn:obliquity-kinematics`, `eqn:Omega-x-prime` ... `eqn:Omega-z-prime`, `eqn:azimuth-rate` and `eqn:azimuth-rate-explicit` (two independent derivations), from explicit time-dependent rotation matrices; sign mutations | 7 s |
| `check_master_equations.py` | Sec. 2.9: the closed system `eqn:master-ca` ... `eqn:master-varphi`, coded as printed and evaluated on random states of the (2,1) and (3,2) multiplets in exact arithmetic: conservation of `M + M_c`, of the vector `J`, of `L_*` and `K`; equivalence with `eqn:master-cprime`; `eqn:master-varphi` as the azimuth of `S_hat` about `J`; every sign flipped and caught; an integration in time against an independent gauge-free integration in fixed axes | 30 s |
| `check_locked_elimination.py` | Secs. 3.1-3.2: `eqn:tildecb`, `eqn:mathcal-V`, `eqn:adiabatic-elimination`, `eqn:tau_x`, `eqn:tau_y`, `eqn:locked-populations`, `eqn:locked-tidal-torque`, `eqn:Omega-z-locked` and the size of the neglected terms, against the exact quasi-steady state of the multiplet expanded to the next order | 7 s |
| `check_locked_reduced.py` | Secs. 3.3-3.4: threshold drift (`eqn:dotM-adiabatic`, `eqn:dotS-adiabatic`, `eqn:dotM-threshold`, `eqn:kappa`); `eqn:dotX-reduced`, `eqn:cosbeta-reduced`, `eqn:dotbeta-reduced` (also directly from `eqn:master-beta` at second order, without conservation laws), `eqn:S+Sc-decreases`, `eqn:dotphi-locked` | 21 s |
| `check_locked_final_state.py` | Sec. 3.5: `eqn:J-locked-initial`, `eqn:critical-condition`, `eqn:spin-alignment`, `eqn:spin-anti-alignment`, `eqn:Xf-locked`, `eqn:betaf-locked`, `eq:X_0_max` (0.078, 0.107), `eqn:backreaction-parameter` and the statements about Fig. 2 | 3 s |
| `check_locked_timescales.py` | Sec. 3.6: `eqn:Omegaz-Tlt-expanded`, `eqn:T_align` and its limits, `eqn:T_align-small`, `a_Omega` and `C_3`, `eqn:T_align-strong`, `eqn:T-align-explicit`, `T_prec`, the consistency conditions of the regime | 2 s |
| `check_unlocked_spectrum.py` | Sec. 4.1: `eqn:hyperfine-primed`, the degenerate perturbation theory, `eqn:unlocked-frequencies`, `eqn:unlocked-widths` and the explicit widths of the (2,1) and (3,2) multiplets, the state with the largest width, the footnote on `beta = pi/2` | 29 s |
| `check_unlocked_evolution.py` | Sec. 4.2: `eqn:dotX-unlocked`, `eqn:dotS-unlocked`, `eqn:dotS-on-dotM=0`, `eqn:unlocked-J`, `eqn:unlocked-beta-X`, `eqn:dotbeta-unlocked` (three routes), `eqn:dotbeta-unlocked-reservoir`, `eqn:dotvarphi-unlocked` | 10 s |
| `check_unlocked_final_state.py` | Sec. 4.3: `eqn:J-unlocked`, `eqn:branches`, `eqn:SpSc-monotonic`, `eqn:JpL-geometry`, `eqn:unlocked-exhausted-endpoint`, the area-theorem bound | 1 s |
| `check_unlocked_timescales.py` | Sec. 4.4: `eqn:Tdepl-unlocked`, `eqn:Talign-unlocked`, `eqn:Tprec-unlocked` as the leading terms of the reduced equations near (anti-)alignment, with their first corrections; numerical integration of the flow | 5 s |
| `check_orbit_flip.py` | Sec. 4.3: `eqn:T_flip` from a SymPy linearisation of the master equations about the collinear states (`orbit-flip-instability/linear_stability.py`), against the Jacobian of `gravatom.master`; the slow mode as `eqn:Talign-unlocked` and `eqn:dotvarphi-unlocked`; the stability of the three branches; three short integrations (numba) and the growth rates measured in the orbit-flip runs (`orbit-flip-instability/results.json`) | 18 s |
| `check_merger_competition.py` | Sec. 6: `eqn:T_merger`, `eqn:ratio-locked-merger`, `eqn:ratio-unlocked-merger`, the crossover and `eqn:ratio-crossover-merger`, `eqn:ratio-strong-merger`, `a_Omega`, `C_3`, `eqn:ratio-strong-min`, the worked example, the lines in the caption of Fig. 6; each `\simeq` relation as an exact identity times the factor it drops | 4 s |
| `check_leaver_recurrence.py` | Secs. 2.1, 5.1: Leaver's radial and angular recurrences and the radial ODE of the direct solver, imported from `gravatom.leaver`, derived from the Klein-Gordon equation on Kerr; a 40-digit solution of the ODEs with the module's series; mutation tests | 8 s |

## How it works

- `checklib/verify.py`: the `Checker` class shared by every script of the repository: one method per tag
  (`sym`, `num`, `val`, `true`, `note`, `fail`), the summary printed at the end, and the exit code.
  `ck.sym` first tries several SymPy simplification strategies and falls back to a 40-digit evaluation at
  random points (`[NUM ]`), so that a weakness of `simplify` can neither pass nor hide an error.
- `checklib/qm.py`: exact angular-momentum matrices, Wigner matrices, hydrogenic radial functions and
  spherical harmonics in SymPy (Condon-Shortley phases, multiplets ordered `m = l, ..., -l`);
  `checklib/units.py`: conversion of times to years for `M = 10 M_sun`.
- `sphere_sec2.py` (Secs. 2.1-2.3): exact integrals on the sphere of polynomials in `sin(theta)`,
  `cos(theta)`, `exp(i phi)`, without calls to `sympy.integrate`.
- `frames_common.py` (Secs. 2.4-2.9): rotation matrices, harmonics as polynomials, exact sphere integrals,
  the angular matrix of `eqn:Vbar-quad`, an exact zero test for trigonometric polynomials.
- `locked_common.py` (Sec. 3): the Sec. 2 premises transcribed verbatim, and `QuasiSteady`, the exact
  quasi-steady state of a multiplet expanded in `T_lt/T_tidal`, built from the master equations only.
- `unlocked_helpers.py` (Sec. 4): the parametrisation `t = tan(beta/2)` that turns identities between
  Wigner matrices into identities between rational functions, the orbit-aligned states, the Kerr horizon
  area, and a NumPy integrator of the single-state flow.

The helpers contain definitions and the premises of Sec. 2 transcribed once, never the results under test; where a helper builds an object
(harmonics, radial functions, rotation matrices), the scripts first test it against an independent
construction.
