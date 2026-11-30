# Spin-orbit alignment of gravitational atoms in binaries

Companion code for the paper

> **Spin-Orbit Alignment of Gravitational Atoms in Binaries**
> Giovanni Maria Tomaselli and Roman R. Rafikov
> [arXiv:2611.35084](https://arxiv.org/abs/2611.35084)

The paper studies a superradiant boson cloud around a Kerr black hole (a "gravitational atom") whose binary
companion moves on an orbit inclined with respect to the BH spin. Under the static (orbit-averaged) part
of the tide, it derives master equations for the cloud, the BH mass and spin, and the orbit, including
their mutual backreaction and geodetic precession; reduces them in the regime where the cloud stays locked
to the BH spin (large separations) and in the one where it aligns with the orbit (small separations);
predicts the final states (spin-orbit alignment or anti-alignment, or cloud exhaustion, and an "orbit
flip" instability of anti-alignment); tests them by integrating the master equations numerically; and
compares the alignment time with the gravitational-wave inspiral. This repository lets you verify every
analytical result of the paper, run the numerical code, and reproduce every figure and table.

> **Note.** The contents of this repository were written by Claude (Anthropic), starting from the paper
> alone, as an independent check of its results, and were then compared with the authors' own code. The
> only exception is `figures/fig1_frames/frames.tex`, the authors' TikZ source of Fig. 1.

## Contents

| directory | contents |
|---|---|
| [`symbolic/`](symbolic/) | 18 SymPy scripts, one per (sub)section, that re-derive the analytical results from first principles and compare them with the printed expressions (about 1200 checks): the orbit-averaged quadrupole, its matrix elements and the timescales (Secs. 2.1-2.3); the Schrödinger equation in the rotating frames, the backreaction on the BH and the orbit with geodetic precession, the conservation laws, the frame kinematics and the closed master equations, with every sign mutated and caught (Secs. 2.4-2.9); adiabatic elimination, threshold drift, the reduced locked flow, its final states and timescales (Sec. 3); the orbit-frame spectrum, the single-state evolution, the final-state branches, the timescales and the orbit-flip rate of the unlocked regime (Sec. 4); the timescale ratios of Sec. 6; Leaver's recurrences from the Klein-Gordon equation on Kerr |
| [`gravatom/`](gravatom/) | The numerical package: the spectrum, analytic and numerically exact (Leaver's continued fraction and an independent direct solver, with shipped tables of the (2,1) and (3,2) multiplets); the master equations in the BH frame, the orbit frame and a gauge-free inertial formulation, integrated with an adaptive 8th-order Runge-Kutta method that monitors the conservation laws at every step; the reduced flows and final states of the locked and unlocked regimes; the timescales and the alignment-merger ratios |
| [`figures/`](figures/) | One script per figure: the final-state maps of Figs. 2-3, the direct integrations of Figs. 4-5 against the reduced flows, the timescale competition of Fig. 6, and `table1_runs.py`, which recomputes every column of Table 1. Each script gates its figure against the printed equations, independent computations and landmarks of the published figure. Fig. 1 is the authors' TikZ source |
| [`validation/`](validation/) | Tests of the numerical code itself: the Leaver spectrum (two solvers plus a brute-force integration, small-`alpha` limits, the literature, the accuracy of the tables); the integrator (three formulations, conservation, convergence); the reduced flows; and every statement of Secs. 3-4 about the dynamics against 101 direct integrations, with the scaling of the residuals measured. Also rebuilds and spot-checks the Leaver tables |
| [`orbit-flip-instability/`](orbit-flip-instability/) | A standalone note (tex + pdf) deriving the orbit-flip growth rate `eqn:T_flip`, which the paper quotes without derivation: linearisation of the master equations about the collinear states, the exact stability criterion, and verification against direct integrations, including the two orbit-flip runs of Table 1 |

## Quick start

```bash
pip install -r requirements.txt
python symbolic/run_all.py -j 4                       # every analytical result (1 min)
python validation/validate_leaver.py                  # Leaver spectrum and tables (2 min)
python validation/validate_master.py --spectrum both  # integrator of the master equations (20 s)
python validation/validate_reduced.py                 # reduced flows, endpoints, timescales (20 s)
python validation/validate_dynamics.py                # Secs. 3-4 against the master equations (2 min)
python figures/fig2_final_state_locked.py             # Fig. 2 (5 s)
python figures/fig3_final_state_unlocked.py           # Fig. 3 (45 s)
python figures/fig6_alignment_merger.py               # Fig. 6 (2 s)
python figures/table1_runs.py                         # Table 1: integrates the runs of Sec. 5 (4 min)
python figures/fig4_numerics_locked.py                # Fig. 4 (5 s with the runs cached)
python figures/fig5_numerics_unlocked.py              # Fig. 5 (5 s with the runs cached)
python orbit-flip-instability/growth_rate_check.py    # eqn:T_flip against direct integrations (4 min)
(cd figures/fig1_frames && pdflatex frames.tex)       # Fig. 1 (2 s; needs tikz-3dplot)
```

Commands run from the repository root; times are approximate wall times on a 10-core laptop. Every check
script exits with code 0 iff none of its checks fails. Figures go to `figures/output/`.

**Requirements.** Python 3.9 or later with NumPy, SciPy, SymPy, mpmath, Matplotlib and numba. The floors in
`requirements.txt` are the oldest versions on which the whole repository has been run (Python 3.9.18,
NumPy 1.26, SciPy 1.11, SymPy 1.12, mpmath 1.3, Matplotlib 3.8, numba 0.58); it has also been run from a
fresh clone with Python 3.12.1, NumPy 2.5.5, SciPy 1.18.1, SymPy 1.14.0, mpmath 1.3.0, Matplotlib 3.11.2,
numba 0.68.1. Fig. 1 and the orbit-flip note need LaTeX (`pdflatex` with `tikz-3dplot`, `latexmk`).

**numba** compiles the integrator of the master equations; `GRAVATOM_NO_NUMBA=1` disables it. Without it,
`validate_leaver.py`, `validate_reduced.py`, Figs. 2, 3, 6 and `symbolic/` run as above, except that
`check_orbit_flip.py` skips three short integrations and says so in a `[NOTE]`; `validate_master.py`
shortens its integrations and skips the orbit flip and the convergence table; Fig. 4 integrates its three
locked runs with SciPy (8 min instead of seconds). The unlocked runs (Table 1, Fig. 5, `validate_dynamics.py`,
`orbit-flip-instability/`) take 2e6 to 6e7 steps each and are impractical: the figure scripts stop with an
explanation unless given `--force`.

## Conventions

Units `G = c = hbar = 1`; in the code the initial BH mass is `M_0 = 1` (so `mu = alpha_0`,
`alpha(t) = mu M(t)`, and times are in units of `M_0`; `gravatom.timescales.to_years` converts them).
Notation as in the paper: `alpha = mu M`, `atilde = S/M^2`, `X = M_c/M`, `q = M_*/(M + M_c)`, the
semi-major axis `a`, the eccentricity `e`, the obliquity `beta` (`cos beta = S_hat . L_hat_*`). States
`|n l m>` are quantised along the BH spin (frame `xyz`, with `L_hat_*` in the `xz` plane), `|n l m'>` along
the orbital angular momentum (frame `x'y'z'`), related by `d(beta) = exp(-i beta L_y)` (Condon-Shortley
phases, multiplets ordered `m = l, ..., -l`); amplitudes are normalised to one at `t = 0`. Spectrum objects
return the dimensionless `M E_nlm`, `M Gamma_nlm` as functions of `alpha` and `atilde`. Every formula in the
code carries a comment naming the LaTeX `\label` of the equation it implements (`eqn:master-ca`, ...);
sections, figures and tables are numbered as in the paper.

## How the repository relates to the printed paper

Every check prints one line with a tag (`symbolic/checklib/verify.py`):

| tag | meaning |
|---|---|
| `[SYM ]` | exact symbolic identity: SymPy reduced `lhs - rhs` to zero |
| `[NUM ]` | identity verified numerically: at 40 significant digits at several random points (also the automatic fallback when SymPy cannot simplify), or a numerical comparison within a stated tolerance |
| `[VAL ]` | a rounded number quoted in the paper is reproduced to all its quoted significant figures |
| `[VAL~]` | the same, but only to within one unit of the last quoted digit (counted as a pass and listed in the summary) |
| `[NOTE]` | not a check: a quantitative record (see below) |
| `[FAIL]` | mismatch (never expected) |

A `[NOTE]` is neither a pass nor a failure. It records, with numbers, a place where a statement printed in
the paper is approximate, relies on a convention that the text does not state, or differs from what the
stated definitions give; the statement that does hold is gated by a regular check next to it. Where the
paper leaves a choice unstated, the code exposes it as an option (e.g. `--convention`, `--J`,
`--splitting` in [`figures/`](figures/README.md)) and the `[NOTE]`s quantify the alternatives.
`python symbolic/run_all.py` lists the `[NOTE]`s of all the symbolic scripts, grouped by script, after its
summary table; every figure and validation script repeats its own at the end of its output.

One default is worth knowing. `figures/table1_runs.py` recomputes Table 1 from the definitions of the runs
with the numerically exact spectrum, and reproduces every printed entry; the runs of Table 1 and Figs. 4-5
are integrated with the unrounded `(q, a)` that these definitions give, and `--convention printed`
integrates the rounded values of the table instead.

## Citation

If you use this code, please cite the paper ([INSPIRE record](https://inspirehep.net/literature/3234384)):

```bibtex
@article{Tomaselli:2026dep,
    author = "Tomaselli, Giovanni Maria and Rafikov, Roman R.",
    title = "{Spin-Orbit Alignment of Gravitational Atoms in Binaries}",
    eprint = "2611.35084",
    archivePrefix = "arXiv",
    primaryClass = "gr-qc",
    month = "11",
    year = "2026"
}
```
