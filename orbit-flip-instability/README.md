# The orbit-flip instability: derivation and verification of `eqn:T_flip`

Section 4.3 of the paper states that for `L_* < S_c` the anti-aligned state of an unlocked cloud
(the `J + L_*` branch of `eqn:branches`) is unstable to a tilt of the cloud relative to the orbit,
and that a linear analysis, not reported there, shows that the cloud-orbit tilt grows as
`exp(t/T_flip)`, with

    T_flip = (S_c - L_*)/L_* · T_abs                                  (eqn:T_flip)

This directory supplies that analysis: a short self-contained note, the symbolic linearisation, and
its verification against direct integrations of the master equations.

| file | content |
|---|---|
| `orbit-flip-instability.tex` / `.pdf` | the note (8 pages): result, derivation, stability criterion, numerical verification |
| `linear_stability.py` | the linear analysis: SymPy linearisation of the master equations, closed-form matrices, eigenvalue series, the paper's expressions, numerical Jacobian of `gravatom.master` |
| `growth_rate_check.py` | growth rates measured in direct integrations (scans, and the paper's two orbit-flip runs) |
| `../symbolic/check_orbit_flip.py` | the tagged checks (124 checks, about 20 s), part of `symbolic/run_all.py` |
| `results.json`, `results_tables.tex`, `flip_runs.pdf/.png` | results of a complete run of `growth_rate_check.py` from which the note is built (a run writes its own copies to `output/`; `--update-note` refreshes these) |
| `output/` | cache of the two orbit-flip runs of part E (about 5 MB, written by the first run; partial runs also write `output/results_partial.json`) |

## What the note proves

Tilts about a collinear state (`S_hat = z`, cloud `|n l l>` along `z`, `L_hat_* = eta z`, BH on the
threshold) are described by complex numbers: `u` (cloud relative to BH) and `w` (cloud relative to
the orbital axis). With `rho = S_c/S`, `r = S_c/L_*`, `Omega_T = (2l-1) C/T_tidal = sqrt(2/l) C_1/T_tidal`
and `atil = i (1/T_lt - gamma_dS S) - 1/T_abs`, the linearised master equations are

    d/dt (u, w) = [ i gamma_dS J_z + A ] (u, w),     A = [[ (1+rho) atil,  -i Omega_T          ],
                                                          [  atil,         -i Omega_T (1+eta r) ]]

for any `l` and any complex spectrum of the multiplet. For the anti-aligned state (`eta = -1`) and
`Omega_T >> |atil|` (i.e. `T_tidal << T_lt`) the two eigenmodes are

* a **slow mode**, `p = atil [rho + r/(r-1)]`: the single-state reduction of Sec. 4.2. Its real and
  imaginary parts are exactly `-1/T_align` (`eqn:Talign-unlocked`) and `dvarphi/dt`
  (`eqn:dotvarphi-unlocked`, geodetic term included);
* a **cloud–orbit nutation**, `p = i Omega_T (r-1) - atil/(r-1) + ...`, which the single-state
  reduction does not contain. Its amplitude grows at

      Re p = (1/T_flip) [1 + delta + O(delta^2)],
      delta = 2 [rho + r/(r-1)] (1/T_lt - gamma_dS S) / (Omega_T (r-1)).

So `eqn:T_flip` is the growth rate at leading order in `T_tidal/T_lt`, with no condition on
`T_lt/T_abs` or `S/S_c`, no `l`-dependent factor, and `T_abs = 1/|Gamma_b1|` (amplitude rate, no
factor 2). The vector argument of the text (tide conserves `S_c + L_*`, absorption pulls the cloud
towards the BH) is first-order perturbation theory for this mode and gives the same rate.

Further results:

* **Exact stability criterion** (no expansion, both regimes): a collinear state is unstable iff
  `J · L_* < 0`, with exactly one unstable tilt mode. Hence the `J + L_*` branch is always unstable
  (the nutation for `S_c > L_*`; the slow mode, at `1/|T_align|`, for `S_c < L_* < S + S_c`), while
  the aligned state and the `L_* - J` branch are stable.
* **`S_c -> L_*`**: `eqn:T_flip` diverges but the true rate is finite. `eqn:T_flip` needs
  `(r-1)^2 >> 2 [r + rho (r-1)] |1/T_lt - gamma_dS S| / Omega_T`. For `1/T_lt > gamma_dS S` there
  is a band `|r - 1 - (1+rho) wt/Omega_T| < 2 sqrt(wt/Omega_T)` (`wt = 1/T_lt - gamma_dS S`) of
  *conservative* instability, as fast as `sqrt(Omega_T wt) >> 1/T_abs`.
* **Geodetic precession** only adds a uniform rotation `gamma_dS J` and replaces `1/T_lt` by the
  differential rate `1/T_lt - gamma_dS S`.
* **Off the threshold / at obliquity `beta`** the nutation grows, to leading order, at
  `[Gamma'_{-l}(beta) - Gamma'_{-l+1}(beta)] L_*/(S_c - L_*)` with the widths of `eqn:unlocked-widths`
  (argued in the note, verified numerically).

## How to run

    python orbit-flip-instability/linear_stability.py        # demonstration (2 s)
    python symbolic/check_orbit_flip.py                      # 124 tagged checks (20 s; exit 0 iff all pass)
    python orbit-flip-instability/growth_rate_check.py       # parts A-E: 4 min on a fresh clone, which integrates
                                                             # the two runs of part E (5.4e7 and 1.7e7 steps);
                                                             # 30 s with the runs cached in output/
    python orbit-flip-instability/growth_rate_check.py --fast          # reduced scan, no paper runs (10 s)
    python orbit-flip-instability/growth_rate_check.py --parts AE      # selected parts
    python orbit-flip-instability/growth_rate_check.py --recompute     # re-integrate the runs of part E
    cd orbit-flip-instability && latexmk -pdf orbit-flip-instability.tex

Times are approximate wall times on a 10-core laptop. `growth_rate_check.py` exits with code 0 iff every
comparison is within its stated tolerance (79 comparisons in a complete run); a complete run writes
`results.json`, `results_tables.tex` and `flip_runs.pdf/.png` to `output/` (with `--update-note`, to this
directory, replacing the copies from which the note is built). It uses at most 4 worker processes
(`-j`, default 3). The direct integrations need `numba` (as do all unlocked runs of `gravatom.master`):
without it `growth_rate_check.py` runs only a minimal subset of part A, and `check_orbit_flip.py` skips its
three short integrations and records this in a `[NOTE]`.

## Results

**A. Seeded runs near the anti-aligned state** (orbit tilted by 1e-3 rad; the two modes are
separated by a two-channel linear fit with no input from the theory). Rates in units of `1/T_abs`;
D = analytic spectrum, L = Leaver, D* = analytic with widths × 2000 (to make `|322>` tractable).

| state | alpha | S_c/L_* | S/S_c | T_tidal/T_lt | gamma_dS S T_lt | Re p_nut measured | 2×2 matrix | T_abs/T_flip | (1+delta) T_abs/T_flip | Re p_slow measured | −T_abs/T_align |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 211 D | 0.2 | 0.50 | 2.76 | 0.2 | 0 | −2.1378 | −2.1378 | −2.0000 | −2.1133 | 0.7753 | 0.6375 |
| 211 D | 0.2 | 0.65 | 2.76 | 0.2 | 0 | −3.8200 | −3.8201 | −2.8571 | −3.3994 | 2.4574 | 1.4946 |
| 211 D | 0.2 | 1.50 | 2.76 | 0.2 | 0 | 2.9554 | 2.9554 | 2.0000 | 2.5978 | −4.3180 | −3.3625 |
| 211 D | 0.2 | 2.00 | 2.76 | 0.2 | 0 | 1.1184 | 1.1184 | 1.0000 | 1.1050 | −2.4809 | −2.3625 |
| 211 D | 0.2 | 3.00 | 2.76 | 0.2 | 0 | 0.5215 | 0.5215 | 0.5000 | 0.5207 | −1.8840 | −1.8625 |
| 211 D | 0.2 | 6.00 | 2.76 | 0.2 | 0 | 0.2028 | 0.2028 | 0.2000 | 0.2028 | −1.5653 | −1.5625 |
| 211 D | 0.2 | 2.00 | 2.76 | 0.05 | 0 | 1.0270 | 1.0270 | 1.0000 | 1.0263 | −2.3895 | −2.3625 |
| 211 D | 0.2 | 2.00 | 2.76 | 0.0125 | 0 | 1.0066 | 1.0066 | 1.0000 | 1.0066 | −2.3691 | −2.3625 |
| 211 D | 0.2 | 2.00 | 13.79 | 0.2 | 0 | 1.1027 | 1.1027 | 1.0000 | 1.0921 | −2.1752 | −2.0725 |
| 211 D | 0.2 | 2.00 | 0.92 | 0.2 | 0 | 1.1591 | 1.1591 | 1.0000 | 1.1372 | −3.2466 | −3.0875 |
| 211 D | 0.1 | 2.00 | 1.54 | 0.2 | 0 | 1.1343 | 1.1343 | 1.0000 | 1.1178 | −2.7843 | −2.6500 |
| 211 D | 0.3 | 2.00 | 3.53 | 0.2 | 0 | 1.1141 | 1.1141 | 1.0000 | 1.1015 | −2.3974 | −2.2833 |
| 211 D | 0.2 | 2.00 | 2.76 | 0.2 | 3.19 | 0.8151 | 0.8151 | 1.0000 | 0.7705 | −2.1776 | −2.3625 |
| 211 D | 0.2 | 4.00 | 2.76 | 0.2 | 5.76 | 0.2973 | 0.2973 | 0.3333 | 0.2935 | −1.6598 | −1.6958 |
| 211 D | 0.2 | 2.00 | 2.76 | 0.05 | 10.47 | 0.8029 | 0.8029 | 1.0000 | 0.7515 | −2.1654 | −2.3625 |
| 322 D* | 0.3 | 2.00 | 2.06 | 0.2 | 0 | 1.0383 | 1.0383 | 1.0000 | 1.0368 | −2.5228 | −2.4844 |
| 322 D* | 0.3 | 0.60 | 2.06 | 0.2 | 2.68 | −2.3643 | −2.3642 | −2.5000 | −2.3422 | 0.8797 | 1.0156 |
| 211 L | 0.2 | 2.00 | 2.75 | 0.2 | 0 | 1.1185 | 1.1185 | 1.0000 | 1.1051 | −2.4824 | −2.3639 |
| 211 L | 0.08 | 3.20 | 2.65 | 0.2 | 0.93 | 0.4557 | 0.4557 | 0.4545 | 0.4557 | −1.8325 | −1.8314 |
| 211 L | 0.08 | 1.68 | 5.09 | 0.2 | 0.94 | 1.4868 | 1.4868 | 1.4706 | 1.4866 | −2.6832 | −2.6670 |

Measured and linear eigenvalues agree to 7e-5 or better (growth rates) and 3e-5 (nutation frequency)
over the whole table. The deviation from `eqn:T_flip` is `delta` (proportional to `T_tidal/T_lt`:
+11.8 %, +2.7 %, +0.66 % for `T_tidal/T_lt` = 0.2, 0.05, 0.0125 at `S_c/L_*` = 2), and grows towards
`S_c = L_*` (+48 % at `S_c/L_*` = 1.5, `T_tidal/T_lt` = 0.2). The last two rows are the conditions
of the paper's runs near anti-alignment, where `gamma_dS S T_lt` ≈ 0.93 suppresses `delta` to 0.3–1 %.

**B. `S_c ≈ L_*`** (alpha = 0.2, `T_lt/T_tidal` = 5, no geodetic term; band 0.732 < `S_c/L_*` < 1.328,
`sqrt(Omega_T wt) T_abs` = 3354): measured growth rates (× `T_abs`) 4.77, 1142, 3016, 3336, 3346,
2757, 1428, 8.02 at `S_c/L_*` = 0.70, 0.75, 0.90, 1.00, 1.05, 1.20, 1.30, 1.36, equal to the exact
eigenvalues to 1e-3 or better. With the geodetic term (`gamma_dS S T_lt` = 1.77, no band): 3.195 at
`S_c/L_*` = 1.

**C. Stable states**: aligned state and `L_* − J` branch, with and without geodetic term (5 runs):
both modes decay at the rates of the 2×2 matrix (agreement < 1e-4).

**D. Finite obliquity** (runs started from `|2 1, m' = −1>` at cos β₀ = −0.6, −0.9; growth of the
nutation over 0.3 `T_abs`): the leading-order rate at obliquity β is off by −28 %, −5.3 %, −1.1 %
(cos β₀ = −0.6) and −18 %, −3.6 %, −0.8 % (cos β₀ = −0.9) for `T_tidal/T_lt` = 0.2, 0.05, 0.0125:
the remainder vanishes linearly in `T_tidal/T_lt`.

**E. The paper's orbit-flip runs** (Table 1 of the paper: alpha₀ = 0.08, on the orbit shared by the
unlocked runs, `(q, a/M₀) = (0.001735, 459.66)`, which the table rounds to `(0.0017, 460)`: the default
`paper` convention of [`figures/`](../figures/README.md); Leaver spectrum, initial state `|2 1, m' = −1>`;
5.4e7 and 1.7e7 steps, `|ΔJ|/J` ≤ 1.1e-6):

| run | X₀ | cos β₀ | S_c/L_* | nutation amplitude [rad] | e-folds measured | ∫dt/T_flip | difference | local rate × T_flip near β = π | local rate / Re p_nut | flip at |
|---|---|---|---|---|---|---|---|---|---|---|
| orbit flip #1 | 0.01 | −0.9 | 3.31 → 3.09 | 3.5e-4 → 0.18 (t ≤ 13.1 T_abs,0) | 6.243 | 6.230 | −0.21 % | 1.001–1.003 | 0.999–1.000 | 15.5 T_abs,0 |
| orbit flip #2 | 0.006 | −0.6 | 2.00 → 1.61 | 1.5e-3 → 0.13 (t ≤ 3.0 T_abs,0) | 4.473 | 4.444 | −0.66 % | 1.012–1.013 | 0.999–1.000 | 3.5 T_abs,0 |

`T_flip` is evaluated with the instantaneous `S_c` and with `T_abs = 1/|Gamma_b1|` on the threshold
at the instantaneous alpha. The nutation is seeded by the initial condition (the pure orbit-aligned
state differs from the slow solution by an `O(T_tidal/T_lt) sin β` cloud–orbit offset) and grows at
`1/T_flip` while the slow solution converges to anti-alignment, until the orbit flips (`flip_runs.pdf`).
The band of conservative instability for these parameters is 0.92 < `S_c/L_*` < 1.09; the runs stay
outside it.

## Relation to Secs. 4.3 and 5.3

The statement of Sec. 4.3 that the `J + L_*` branch is never realised follows from the exact stability
criterion above, and the description of the two orbit-flip runs in Sec. 5.3 is confirmed quantitatively
by table E. What grows as `exp(t/T_flip)` is the amplitude of an oscillating mode, the cloud–orbit
nutation at frequency `Omega_T (S_c − L_*)/L_*`. The range of validity of `eqn:T_flip` near `S_c = L_*`
and the size of its first correction at the parameters of the runs are recorded, with numbers, in the
`[NOTE]`s of `symbolic/check_orbit_flip.py`.
