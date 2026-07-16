# Reproduction: "Formation of dominant mode by evolution" (Furusawa & Kaneko, PRE 97, 042410, 2018)

## Goal

Reproduce Figure 6 of the paper: in an *evolved* catalytic-reaction-network cell model, the high-dimensional concentration changes caused by (a) environmental change, (b) genetic mutation, and (c) reaction noise all collapse onto the *same* one-dimensional dominant mode in PCA space.
The earlier attempt (PR #1) reproduced the environmental dominant mode (Fig 4/5) but not the mutation/noise part of Fig 6, and attributed the gap to its use of deterministic ODE fixed-point selection instead of the paper's stochastic division-time selection.
This round implements the paper's stochastic division-time selection and re-examines Fig 6.

## What was built

**Stochastic division-time selection, as a piecewise-deterministic Markov process (PDMP)** (`pdmp_engine.py`).
The paper selects cells on the inverse of their average division time from a discrete-molecule simulation.
The exact discrete-molecule tau-leap runs at ~5e3 cell-steps/s on the GPU and cannot batch enough cells for evolution.
The PDMP keeps the essential physics at ~2.8e5 cell-steps/s: deterministic mass-action ODE flow between divisions plus exact integer binomial molecule-partition noise at each division; fitness = realized inverse average division time over a fixed window.
float64 throughout (the mass-action scatter-add has a ~17x slower float32 GPU kernel here).

## What reproduces, and what does not

### Reproduces cleanly

- **Dimension reduction / the dominant mode (Fig 4).** After evolution, environmental changes across many `(E, eps)` collapse onto a clean 1-D curve; a random network is a scattered cloud.
- **Growth-rate axis (Fig 5).** The dominant mode is monotonically related to growth rate.
- **The mechanism (Fig 7/8).** The dominant mode *is* the slowest relaxation mode of the log-concentration Jacobian (|cos(slowest mode, env-PC1)| = 0.997).
- **Confinement of all three perturbations to the one dominant mode.** Environmental, mutation, and reaction-noise concentration changes are all confined to the single dominant mode: 98-99% of each cloud's variance lies along env-PC1. This is the paper's central structural claim (high-dimensional change reduced to one axis), and it holds for all three perturbation types.
- **The confinement emerges at a sharp evolutionary transition** (~gen 60-70): the growth rate jumps ~14x and, simultaneously, the dominant mode becomes the slowest relaxation mode and mutation/noise variance collapses onto it (`congruence_trend.png`). Before the transition, mutation/noise excite many modes; after it, they are confined to the dominant mode.

### Does NOT fully reproduce: the growth-proportional *overlap* of Fig 6a/6b

The stronger reading of Fig 6 - that environmental, mutation, and noise changes lie on the *same growth-parametrized curve* (the paper's Eq. 15, with a common sign) - does not hold here. All three ride the same axis, but the growth-rate correspondence **splits by perturbation type**:

| perturbation | corr(dominant-mode coord, growth rate) |
|---|---|
| environmental | **+0.92** |
| mutation (0.02% - 0.5%) | **-1.00** |
| reaction noise | **-1.00** |

So an environment that lowers growth moves the state to one end of the axis, while a mutation or a noise fluctuation that lowers growth moves it to the *other* end (`fig6_growth_axis.png`). Mutation and noise are mutually consistent (both internal perturbations at fixed environment); both are inverted relative to environmental change. The inversion is fundamental, not an amplitude or under-relaxation artifact (identical for 0.02%-0.5% mutations and at integration budgets from 24k to 320k time units).

Consequences seen in the Fig-6 PCA plot (`fig6.png`, `fig6a_geometry.png`):
- **Reaction noise (Fig 6b)** is small-amplitude and sits essentially *on* the environmental curve at the wild type - the noise panel reproduces well visually; only its internal growth-correlation carries the inverted sign.
- **Mutations (Fig 6a)** are large (0.5% replacement collapses growth for ~56% of mutants) and, being inverted, form a separate branch far along the axis (dominant-mode coord ~ +23 vs the wild type at +1.4 and the environmental range ending at +12). A large-amplitude nonlinear off-axis (PC3) bulge adds to the separation (it shrinks from -1.3 at 0.5% to -0.08 at 0.02%). So mutations are confined to the same mode but do **not** overlap the environmental curve.

**Interpretation.** The dominant mode is the growth-dilution direction of the normalized ODE. Environmental change sets growth through the *input* (nutrient supply co-varies with growth in the `+` direction); mutation and noise change growth through *internal* processing at fixed input (species accumulate as dilution weakens when growth drops), which couples to the same mode with the opposite sign. This growth-sign split is a property of the Sato-Kaneko ODE proxy used for the dynamics; whether the paper's exact discrete-molecule dynamics avoid it is untested here.

## Role of the stochastic selection, and the correction to PR #1

The confinement (and the transition that produces it) is reached under **both** ODE and stochastic division-time selection - it is a consequence of evolutionary *depth* (crossing the transition where the dominant mode becomes the slowest mode), which PR #1 never crossed/analyzed. So PR #1's diagnosis (that the ODE-vs-stochastic selection rule was the blocker) was not right. The stochastic division-time selection is nevertheless implemented faithfully here, reproduces the confinement with genuine division events, and drives the transition from a pre-transition seed in ~10 generations.

## Deviations from the paper

- **PDMP instead of exact discrete-molecule dynamics for selection** (large-N limit; keeps exact division-partition noise, drops subdominant within-cycle reaction shot noise). The discrete tau-leap engine remains as a Fig-6(b) cross-check.
- **Bootstrap from an ODE-evolved seed** (early-generation division cycles ~1e6 t.u. make from-scratch stochastic evolution prohibitive). The seed does not affect the confinement, a property of the deeply evolved network.
- **Deterministic env-PC1 EVR saturates near 100% vs the paper's 74%** - our ODE dynamics give a more perfectly 1-D environmental response than the paper's discrete model.
- **N_max (division threshold / noise amplitude) is a free parameter** (unpublished for k=1000).

## Resolution (issue #3): the split is a genuine model feature, not an ODE-assay artifact

The section above left one question open: *the growth-sign split "appears to be a property of the
Sato-Kaneko ODE proxy; whether the paper's exact discrete-molecule dynamics avoid it is untested."*
Issue #3 tests exactly that with a **fixed-network exact-KMC Fig-6 assay** (no evolution): the paper's
measurement done the paper's way -- exact discrete-molecule tau-leap with **per-condition
division-averaging** (every environment and every mutant grown to the same number of post-burn
divisions, so slow mutants are not under-sampled), realized growth from division intervals, and a
Jeffreys zero-count policy -- swept over the division threshold `N_max` from 3,000 to 100,000.

**The split persists under exact discrete-molecule dynamics, at every `N_max`.** The mutation
growth-sign is an unambiguous, CI-tight `-1.0` (opposite the environmental `+0.94`) at
`N_max = 3,000`, `10,000`, and `100,000` alike -- identical to the ODE proxy on the same conditions.
So it is **not** a large-N limit, a PCA-basis, or an ODE-assay artifact: exact finite-N reaction and
division noise do not remove it. This confirms the (high-confidence) prediction from the planning
Codex consult and refutes the (medium-confidence) alternative that small `N_max` would reverse it.

Quantitative summary (`figures/kmc_fig6/report.md`, bootstrap 95% CIs over conditions):

| N_max | env `corr(PC1,growth)` | mutation | reaction noise | env-PC1 EVR |
|---|---|---|---|---|
| 3,000   | +0.94 | **-1.00** | +0.12 | 21% |
| 10,000  | +0.94 | **-1.00** | +0.15 | 46% |
| 100,000 | +0.94 | **-1.00** | +0.18 | 90% |

Refinements this assay makes concrete:

- **Fig 6a is a superposition of a local overlap and a separate branch.** The mild mutants (growth
  within the environmental range) sit *on* the environmental curve near the wild type (curve residual
  ~0.01); the growth-collapsing mutants form a separate, inverted branch far along the axis (high PC1
  at low growth). The `-1.0` correlation is the branch; the "on the curve" reading holds only locally.
- **Reaction noise (Fig 6b) is small and weakly `+`, not `-`.** Under exact KMC the noise cloud sits
  at the wild type on the environmental curve; its growth-correlation is weakly positive (`+0.12..0.18`)
  and shrinks as noise vanishes at large `N_max` -- so noise does not share the mutation branch's
  inverted sign. (The PR #2 PDMP noise sign `-1.0` was an artifact of that engine's biased recording.)
- **The paper's 74% env-PC1 EVR is a finite-N calibration point.** Exact division noise pulls the
  env-PC1 EVR down monotonically as `N_max` shrinks (90% -> 46% -> 21%); it matches the paper's 74% at
  `N_max ~ 4.4e4`. Below `N_max ~ 1000` the growth-carrying transporter's molecule count random-walks
  to extinction and division nearly halts (finite-N viability breakdown), so the paper's regime is a
  moderate finite-N one -- well inside the range where the split is unchanged.

Guardrails (both pass): `dt = 1.0` vs `0.5` agree to <0.02% in mean growth and 0.99998 in env-PC1;
the sign is stable under Jeffreys pseudocounts 0.1 / 0.5 / 1.0. Engine and metrics are unit-tested
(`tests/test_kmc_assay.py`). New files: `kmc_assay.py`, `kmc_report.py`, `run_kmc_assay.py`,
`validate_kmc_dt.py`, `kmc_sweep_report.py`.

![KMC Fig-6 growth axis at N_max=100,000](figures/kmc_fig6/N100000/growth_axis.png)

## TLDR

The paper's **dominant-mode / dimension-reduction result reproduces**: evolution collapses environmental change onto a 1-D mode that is the growth axis and the slowest relaxation mode, and mutation and reaction-noise changes are confined to that same mode (98-99% of variance), emerging at a sharp transition. Implementing the paper's **stochastic division-time selection** (a PDMP with exact binomial partition noise and inverse-division-time fitness) reproduces this and corrects PR #1's diagnosis (the prerequisite is evolutionary depth, not the selection rule).
The **stronger Fig-6 claim - that all three changes lie on one growth-proportional curve - only partly holds**: the growth-rate correspondence splits by perturbation type (environmental `+`, mutation `-`), so reaction noise sits on the environmental curve near the wild type but growth-collapsing mutations form a separate, inverted branch. An **exact discrete-molecule KMC assay (issue #3) shows this split is a genuine model feature, not an artifact of the ODE proxy**: it is unchanged (mutation `-1.0` vs environmental `+0.94`) under exact finite-N dynamics across `N_max` from 3,000 to 100,000, the range in which the paper's 74% env-PC1 EVR is reproduced (at `N_max ~ 4.4e4`).
