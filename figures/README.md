# `figures/`: the figures and Table 1 of the paper

One script per figure. Each draws the figure from the physics in `gravatom/` (pdf and png, plus an `.npz`
file with the plotted data and a description of its contents) and gates it with tagged checks: against
the equations printed in the paper, against independent computations of the same quantities, and against
landmarks read off the published figure. `table1_runs.py` recomputes every column of Table 1. A script
exits with code 0 iff none of its checks fails; its `[NOTE]` lines (see the top-level
[README](../README.md#how-the-repository-relates-to-the-printed-paper)) are repeated at the end of its
output. Outputs go to `figures/output/` (`--out DIR` to change it).

## How to run

    python figures/fig2_final_state_locked.py      # Fig. 2
    python figures/fig3_final_state_unlocked.py    # Fig. 3
    python figures/table1_runs.py                  # Table 1: integrates the seven runs of Sec. 5 (cached)
    python figures/fig4_numerics_locked.py         # Fig. 4 (the three locked runs)
    python figures/fig5_numerics_unlocked.py       # Fig. 5 (the four unlocked runs)
    python figures/fig6_alignment_merger.py        # Fig. 6
    cd figures/fig1_frames && pdflatex frames.tex  # Fig. 1 (needs the LaTeX package tikz-3dplot)

Every script has `--help`. `--fast` makes a smoke run with coarser grids or looser tolerances, which is not
the published-quality figure (Figs. 4-5 add the suffix `__fast` to their output files).

## Scripts

Times are approximate wall times on a 10-core laptop, with numba.

| script | what it does | time |
|---|---|---|
| `fig1_frames/frames.tex` | Fig. 1, the geometry and the two frames: the authors' standalone TikZ source | 2 s |
| `fig2_final_state_locked.py` | Fig. 2: final state of locked co-precession (Sec. 3.5) in the `(X_0, cos beta_0)` plane for `(alpha_0, B_0) = (0.1, 0), (0.1, 5), (0.1, 1), (0.2, 1)`, from `gravatom.locked.locked_final_state_map`. Gates: the outcome map equals the printed inequalities `eqn:spin-alignment`, `eqn:spin-anti-alignment`; the black curves are the zero sets of `eqn:Xf-locked` and `eqn:betaf-locked`; the `X_f` contours solve the conservation laws by bisection; the bounds 0.078 and 0.107 of the caption; landmarks of the published figure. `--spectrum leaver` uses the Leaver threshold instead of `eqn:threshold` | 5 s |
| `fig3_final_state_unlocked.py` | Fig. 3: final state of unlocked alignment (Sec. 4.3) for `(alpha_0, S_0/L_*) = (0.1, 0), (0.1, 0.5), (0.1, 2), (0.2, 2)`, from `gravatom.unlocked.unlocked_final_state_map` (`eqn:J-unlocked`, `eqn:branches`, `eqn:unlocked-exhausted-endpoint`, `eqn:unlocked-widths`, area theorem). Gates as for Fig. 2, plus an independent transcription of the argument that excludes exhaustion. Options `--color-by branch\|mprime0` (below), `--growing any\|initial` (exhaustion excluded if any orbit-aligned state grows, or only the initial one), `--spectrum detweiler\|leaver` | 45 s |
| `table1_runs.py` | Table 1: integrates the seven runs (or loads them from the cache) and recomputes every column from its definition (`B_0`, `S_c,0/L_*`, `T_lt,0/T_tidal,0` with the Leaver spectrum, `q` and `a/M_0` from the definitions of the runs below, the final states of the master equations, and the predictions of Secs. 3.5 and 4.3), printing the recomputed table next to the published one. `--latex` prints the rows in LaTeX; `--scan` integrates the unlocked exhaustion run on five orbits within 1% in `a` and reports how its final obliquity depends on the orbit | 4 min (integration), 5 s (cached) |
| `fig4_numerics_locked.py` | Fig. 4: the three locked runs; `X` and `cos beta` against time, the trajectories in the `(M/M_0, atilde)` and `(X, cos beta)` planes, the reduced flow of Sec. 3.4 (dashed), the predicted endpoints of Sec. 3.5 (stars), the outcome regions of Sec. 3.5 for `alpha_0 = 0.2`, `B_0 = 0.04` (background, analytic threshold as in Fig. 2). Options `--J`, `--splitting`, `--convention` (below) | 3 s (cached) |
| `fig5_numerics_unlocked.py` | Fig. 5: the four unlocked runs, same panels; the single-state reduction of Sec. 4.2 (dashed), the predicted endpoints of Sec. 4.3 (stars), the nutation bands of the orbit-flip runs, the outcome regions of Sec. 4.3 for `alpha_0 = 0.08`, `S_0/L_* = 8.3` (background, computed as a panel of Fig. 3). Gates include the e-folding time of the cloud-orbit tilt against `eqn:T_flip`. `--robustness` adds twelve integrations of the two flip runs (`rtol = 1e-7, 1e-9, 1e-11`, rotated fixed axes, orbit frame, an extra initial tilt; about 30 CPU minutes) showing that the flip time is converged and that the instability is seeded physically | 6 s (cached) |
| `fig6_alignment_merger.py` | Fig. 6: `T_align/T_merger` for `\|211>` and `X = 0.01` in the `(alpha, a/M)` plane, small backreaction (`q = 1`, `eqn:ratio-locked-merger` and `eqn:ratio-unlocked-merger` on either side of the crossover) and large backreaction (`eqn:ratio-strong-merger`), with the lines of the caption, from `gravatom.alignment_merger`. Gates: about 100 points read off the published figure, within 1.5 px at 600 dpi. Options `--mode printed\|assembled` (ratios as printed, default, or assembled from the timescale definitions), `--c3 alpha\|constant`, `--spectrum detweiler\|leaver` | 2 s |

## The runs of Sec. 5 (Table 1, Figs. 4-5)

All seven runs integrate the master equations `eqn:master-ca` ... `eqn:master-varphi`
(`gravatom.master`) with the five hydrogenic states with `n <= 2` and the Leaver spectrum (the shipped
(2,1) table; `|100>` and `|200>`, which the parity selection rule keeps empty, are dropped from the
integration), with `e = 0` and the BH initially on the `|211>` threshold. The inputs are the
`alpha_0`, `X_0`, `cos beta_0` of Table 1 and the ratios of Sec. 5.1 that fix the orbit; the runs are
defined as follows (`figures/common/runs.py` and `gravatom/master.py`: `TABLE_RUNS`, `table_orbit`,
`table_system`), and `table1_runs.py` recomputes every column of Table 1 from these definitions.

**Orbits** (`--convention paper`, the default).
- Locked runs: `T_lt,0/T_tidal,0 = 0.02` and `B_0 = (S_0 + |S_c,0|)/L_* = 0.04`, with
  `T_lt,0 = 1/(E_211 - E_210)` from the Leaver spectrum on the `|211>` threshold (`eqn:T_lt`),
  `eqn:T_tidal` and `eqn:orbital-definitions`. `|S_c,0|` is the magnitude of the cloud spin of the
  normalised initial state (0.39988, 0.39950, 0.49995 instead of `X_0/alpha_0 = 0.4, 0.4, 0.5`), which
  depends weakly on the orbit, so the two are iterated to self-consistency. This gives
  `(q, a/M_0) = (1.01384, 1148.40)`, `(1.01346, 1148.26)`, `(1.07989, 1180.01)` for the alignment,
  exhaustion and anti-alignment runs.
- Unlocked runs: one orbit for the four runs, fixed by `S_c,0 = 2 L_*` and `T_tidal,0 = 0.2 T_lt,0` for
  the run with `X_0 = 0.006` (orbit flip #2): `(q, a/M_0) = (0.00173497, 459.66)`. The other three runs then
  have `S_c,0/L_* = 4.22, 0.604, 3.31` and `T_lt,0/T_tidal,0 = 5.03, 4.98, 5.02`.

Table 1 prints these values rounded. `--convention printed` integrates instead the `(q, a/M_0)` as printed:
`(1.01, 1148)`, `(1.08, 1180)` and `(0.0017, 460)`. It quantifies what the rounding does (two digits of `q`
are not enough for the unlocked runs); the comparisons with the published landmarks that depend on the
orbit are then reported in a `[NOTE]` instead of being gated. The output files of this convention carry
the suffix `__printed`.

**Initial states.** Locked runs: `|211>` dressed with the other states of the multiplet by
`eqn:adiabatic-elimination` in its explicit form (`MasterSystem.locked_initial_state(mode="explicit")`).
Unlocked runs: the orbit-aligned eigenstate `|2 1 m'_0>`, `m'_0 = sgn(cos beta_0)`.

**Predicted endpoints** (stars, and the final states of Table 1 labelled "predicted").
- Locked runs: `eqn:Xf-locked` and `eqn:betaf-locked` on the Leaver threshold, with the total angular
  momentum `J` of the actual initial state of the run. That state carries the equatorial cloud spin
  `S_c,x ~ -T_lt tau_y` of `eqn:adiabatic-elimination`, so its `J` differs from `eqn:J-locked-initial`
  (which takes `S_c,0` parallel to `S_0`) at relative order `T_lt/T_tidal`. The same constant enters
  `eqn:cosbeta-reduced` for the dashed curves, which therefore start at `cos beta = 0.840, 0.634, -0.914`.
  `--J printed` (Fig. 4) uses `eqn:J-locked-initial` instead.
- Unlocked runs: alignment run, `eqn:Xf-locked` with `eqn:J-unlocked` on the `J - L_*` branch of
  `eqn:branches`; exhaustion run, the endpoint of the reduced equations of Sec. 4.2; orbit flip #1, the
  `J - L_*` branch, conditional on the system reaching alignment (the run starts in the region where the
  arguments of Sec. 4.3 do not decide); orbit flip #2, exhausted and aligned, `S_f = J - L_*`.

**Reduced equations** (dashed curves). Locked runs: `eqn:dotX-reduced` with `eqn:cosbeta-reduced`, with
the Leaver decay rates and threshold and the analytic `eqn:kappa` (as stated in Sec. 5.1), and with the
Leaver value of `E_a - E_b2` in the denominator of `c_b2` (`--splitting spectrum`, the default; at
`alpha = 0.2` it exceeds `2/T_lt` by 7%); `--splitting linear` uses `E_a - E_b2 = 2/T_lt`, as in
`eqn:locked-populations`. Unlocked runs: the single-state reduction of Sec. 4.2 with the Leaver widths.

**Time units.** Fig. 4: `T_align,0`, `eqn:T_align` at the initial state, with `T_abs,0 = 1/|Gamma_210|`
and `T_lt,0 = 1/(E_211 - E_210)` from the Leaver spectrum on the threshold at `alpha_0`,
`S_c = X_0 M_0^2/alpha_0`, `B = (S_0 + S_c)/L_*`, and `Omega_z` of `eqn:Omega-z-locked` at `cos beta = +1`
(upper sign) for the two runs that start with `cos beta_0 > 0`, at `cos beta = -1` with `B -> -B` for the
anti-alignment run. Fig. 5: `T_abs,0 = 1/|Gamma_210|` (`eqn:T_abs`) on the `|211>` threshold at
`alpha_0 = 0.08`, Leaver spectrum.

**Integration.** Relative tolerance `rtol = 1e-10` for all runs. Locked runs: BH frame (`eqn:master-ca`),
up to `25 T_align,0`; they stop when `sin beta < 1e-6` (alignment or anti-alignment, where the BH frame
becomes singular) or `X < 1e-8 X_0` (exhaustion).
Unlocked runs: the gauge-free inertial formulation (it passes through `beta = 0, pi`, which every unlocked
run reaches), up to `130 T_abs,0`, with a logarithmic output grid refined by a uniform one (spacing
`0.02 T_abs,0` up to `60 T_abs,0`) that resolves the orbit flips; they stop when aligned
(`sin beta < 1e-6` with `cos beta > 0`) or exhausted (`X < 1e-8 X_0`). Curves of runs that stop at alignment
are continued at their final values to the right edge of the plot. `--fast` loosens the locked runs to
`1e-8` but keeps the unlocked ones at `1e-9`: a looser tolerance damps numerically the cloud-orbit nutation
that seeds the orbit flips (at `1e-7`, orbit flip #1 does not happen).

**Nutation band** (Fig. 5). The solid lines of the unlocked runs are the time average of `cos beta`
between output samples, obtained exactly from the quadrature `int cos beta dt` integrated together with
the equations. The bands around the orbit-flip runs are the minimum and maximum of `cos beta` over all
accepted integrator steps since the previous output sample (`Solution.cos_beta_min/max`); the integrator
takes several steps per nutation period, so the band is the envelope of the oscillation whatever the
spacing of the output.

**Run cache.** The integrations are run in parallel processes (`--jobs`, default 6) and stored in
`figures/output/runs/<run>__<convention>__<hash>.npz` (`--cache DIR`, or the environment variable
`GRAVATOM_RUN_CACHE`). The hash covers every physical parameter, every numerical setting and the Leaver
table; `--recompute` integrates again. Besides the seven runs, `table1_runs.py` and
`fig5_numerics_unlocked.py` integrate the unlocked exhaustion run three more times (orbit frame,
`rtol = 1e-11`, and without geodetic precession) to verify its endpoint. The first of these scripts to
run integrates what it needs (about 4 minutes on 6 processes for everything, 7 CPU minutes, most of them
for orbit flip #1, which takes 5e7 steps); the others then take seconds. The unlocked runs need numba:
without it the scripts stop with an explanation (`--force` runs them anyway, with the pure-Python
integrator, which would take hours to days).

## Options that select a convention

Where a figure depends on a choice that the text does not spell out, the choice is an option, and the
script's checks and `[NOTE]`s quantify how the alternatives differ from each other and from the published
figure:

| option | default | alternative |
|---|---|---|
| `--convention` (Table 1, Figs. 4-5) | `paper`: the orbits defined above | `printed`: the `(q, a)` printed in Table 1 |
| `--J` (Fig. 4) | `seeded`: `J` of the initial state of the run | `printed`: `eqn:J-locked-initial` |
| `--splitting` (Fig. 4) | `spectrum`: Leaver `E_a - E_b2` | `linear`: `E_a - E_b2 = 2/T_lt` |
| `--color-by` (Fig. 3) | `branch`: colour by the branch of `eqn:branches` that has `X_f > 0` (as in the published figure) | `mprime0`: colour by the sign of `cos beta_0`, i.e. by the initial state; differs in one corner of one panel, where a retrograde start ends aligned |
| `--c3` (Fig. 6) | `alpha`: `C_3` evaluated at the actual `alpha` | `constant`: `C_3 = 2.564`, its small-`alpha` value |
| `--mode` (Fig. 6) | `printed`: the ratios as printed | `assembled`: from the timescale definitions |
| `--spectrum` (Figs. 2, 3, 6) | `detweiler`: `eqn:threshold`, `eqn:Gamma_nlm` | `leaver` |

When a choice changes the drawn figure, the landmarks read off the published figure are still compared
with a computation made with the choices of the published figure, and the offsets of the drawn lines are
recorded in a `[NOTE]`.

## How it works

- `common/runs.py`: the seven runs (`RUNS`, checked against `gravatom.master.TABLE_RUNS`), their orbits
  (`orbit`), systems and initial states (`system`), time units (`T_ref`, `T_align0`), settings
  (`settings`), cache and parallel execution (`get`), the reduced curves (`reduced_locked`,
  `reduced_unlocked`), the predicted endpoints (`predicted_final_state`), and the command-line options
  shared by `table1_runs.py`, `fig4_numerics_locked.py` and `fig5_numerics_unlocked.py`.
- `common/style.py`: matplotlib style (Computer-Modern-like text through mathtext, no LaTeX needed), the
  colours of the paper, the geometry of the published figures, contour labels placed along the contours,
  `save` (pdf + png) and `save_npz` (data + description).
- Tagged checks: `symbolic/checklib/verify.py`. The landmarks of the published figures are collected in
  each script (`PRINTED`, `LANDMARKS`), with their read-off accuracy.
