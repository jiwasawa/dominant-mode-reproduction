# Reproducing "Formation of dominant mode by evolution" (Furusawa & Kaneko, PRE 97, 042410, 2018)

Target: **Figure 6** - in an *evolved* catalytic-reaction-network cell model, the
concentration changes caused by (a) environmental change, (b) mutation, and (c) reaction
noise all lie on the *same* one-dimensional curve in PCA space (the "dominant mode").

> **Status: dimension reduction reproduces in full; the growth-proportional overlap of Fig 6
> only partly.** Under the paper's **stochastic division-time selection** (implemented as a
> piecewise-deterministic Markov process), environmental, mutation, and reaction-noise changes
> are all confined to the single dominant mode (98-99% of each cloud's variance lies on env-PC1),
> and that mode **is** the slowest relaxation mode (|cos| = 0.997). This confinement emerges at a
> sharp evolutionary **transition** (~gen 60-70). However, the three changes do **not** lie on one
> *growth-parametrized* curve: the dominant-mode coordinate correlates with growth at **+0.92** for
> environmental change but **-1.00** for both mutation and noise (a growth-sign split between
> external and internal perturbations). So reaction noise sits on the environmental curve near the
> wild type, but mutations form a separate, inverted, larger-amplitude branch. This corrects PR #1
> (whose blocker was evolutionary depth, not the selection rule) and its overclaim. See
> [Results](#results).

## Model (constants taken directly from the paper)

`k=1000` chemical species, `m=10` nutrients (species `0..9`) + `10` transporters
(species `10..19`; transporter of nutrient `i` is `m+i`), `980` catalysts (`20..999`).
A genotype is a set of exactly `round(rho*k^2)=75000` reactions `(substrate j, product i,
catalyst l)` meaning `j + l -> i + l`, with `i!=j`, `l` a catalyst, `l not in {i,j}`, and
unique `j->i` pairs. Connectivity `rho=0.075`, transport constant `D=0.001`, all reaction
coefficients = 1.

**Dynamics.** Deterministic mass-action ODE (Sato-Kaneko 2020, Eqs. 8-9; `Sum_i x_i = 1`):
`dx_i/dt = R_i(x) + D s_i x_{m+i}[i<m] - mu(x) x_i`, with
`R_i = Sum_{(j->i,l)} x_j x_l - Sum_{(i->j,l)} x_i x_l` and `mu(x) = Sum_{j<m} D s_j x_{m+j}`.

## Selection: stochastic division time (the paper's rule)

The paper selects cells on the **inverse of their average division time**, measured from a
discrete-molecule simulation of growth through division. The exact discrete-molecule tau-leap
engine runs at only ~5e3 cell-steps/s on the GPU (Poisson over 75000 reactions per step) and
cannot batch enough cells for evolution. We therefore implement the selection as a
**piecewise-deterministic Markov process (PDMP)** (`pdmp_engine.py`, ~2.8e5 cell-steps/s):

- the composition follows the deterministic mass-action ODE between divisions;
- at each division the molecule counts are split with **exact binomial partition noise**
  (`c_i -> Binomial(c_i, 1/2)`, renormalize);
- fitness = realized inverse average division time (log-mass produced / window time).

This is the large-N limit of the paper's discrete model: it keeps the dominant, O(1/sqrt(N))
division-partition noise (the repeated reset that couples slow relaxation modes to growth-rate
fluctuations) and drops only the subdominant, expensive within-cycle reaction shot noise. The
discrete tau-leap engine (`kmc_engine.py`) is kept as an independent Fig-6(b) cross-check.

## Results

**Confinement to the dominant mode (reproduces).** On the deeply evolved network, all three
perturbation clouds are confined to the environmental dominant mode - the fraction of each cloud's
variance lying along env-PC1:

| perturbation | fraction of cloud variance on env-PC1 |
|---|---|
| environmental (defines the axis) | 100% |
| mutation (0.5% of reactions replaced) | **98%** |
| reaction noise (composition at each division) | **99%** |

This is the paper's central dimension-reduction claim: high-dimensional change reduced to one axis.

**Growth-proportional overlap (only partial).** The three changes ride the *same* axis but not the
same growth-parametrized curve. The dominant-mode coordinate correlates with growth rate at **+0.92**
for environmental change and **-1.00** for both mutation and noise. Reaction noise is small and sits
on the environmental curve at the wild type; mutations are large (0.5% replacement collapses growth
for ~56% of mutants) and, being inverted, form a separate branch far along the axis (past the
environmental range), plus a nonlinear off-axis bulge that shrinks with mutation size. The plot below
shows all three on the one axis with the growth-sign split; `figures/fig6.png` and
`figures/fig6a_geometry.png` show the same in PC space.

![All three on the dominant mode, with the growth-sign split](figures/fig6_growth_axis.png)

**Interpretation.** The dominant mode is the growth-dilution direction of the normalized ODE.
Environmental change sets growth via the input (nutrients co-vary `+` with growth); mutation and
noise change growth via internal processing at fixed input (species accumulate as dilution weakens),
coupling to the same mode with the opposite sign. This growth-sign split appears specific to the
Sato-Kaneko ODE proxy; whether the paper's exact discrete dynamics avoid it is untested here.

**Confinement emerges at a sharp transition.** It does not exist early in evolution; around
generation 55-70 the growth rate jumps ~14x and, *simultaneously*, the dominant mode becomes the
slowest relaxation mode (|cos(slowest mode, env-PC1)|: 0.01 -> 0.99) and mutation/noise variance
collapses onto it (the metric below is variance-on-axis, i.e. confinement, not curve overlap). This
is the paper's Fig 7/8 mechanism.

![Confinement emergence at the transition](figures/congruence_trend.png)

**Fig 4 - the dominant mode.** Evolved network: environmental changes collapse onto a clean 1-D
curve. Random network: a scattered cloud.

![Fig 4: dominant mode](figures/fig4.png)

**Fig 5 - growth rate vs PC1.** Tight, monotonic relationship: the dominant mode is the
growth-rate axis.

![Fig 5: growth vs PC1](figures/fig5.png)

**Correction to PR #1.** The earlier attempt reproduced Fig 4/5 but not the mutation/noise part of
Fig 6, and blamed its use of ODE fixed-point selection. That diagnosis was wrong: the prerequisite
for confining mutation/noise to the dominant mode is **evolutionary depth** - crossing the transition
at which the dominant mode becomes the slowest relaxation mode. Both selection rules reach it. The
deep ODE-selected network (gen 100) already confines mutation (98%) and noise (99%) to env-PC1;
continuing under the paper's stochastic division-time selection preserves this with genuine division
events, and (bonus) stochastic selection started from a pre-transition seed (gen 60) drives the
transition within ~10 generations. Two caveats remain versus the paper: (i) the growth-sign split
above (mutation/noise overlap the environmental curve only for noise, near the wild type); and
(ii) the deterministic env-PC1 EVR saturates near 100% here vs the paper's 74% (our Sato-Kaneko ODE
gives a cleaner 1-D response than the paper's discrete dynamics).

## Files

| file | role |
|---|---|
| `config.py` | all parameters |
| `network.py` | network generation, mutation, batched mutants |
| `ode_engine.py` | batched JAX ODE RHS, integrate-to-fixed-point, `mu` |
| `pdmp_engine.py` | **stochastic division-time engine (ODE + binomial division noise, inverse-division-time fitness)** |
| `evolution.py` | ODE fixed-point selection (fast bootstrap) |
| `stochastic_evolution.py` | **stochastic division-time selection driver** |
| `environment.py` | original + stressed nutrient vectors `(E, eps)` |
| `kmc_engine.py` | discrete tau-leap CTMC (independent Fig-6b cross-check) |
| `analysis.py` | steady-states over envs, PCA, projections |
| `stochastic_analysis.py` | **Fig 4/5/6 clouds + congruence metrics + relaxation spectrum + stochastic env cloud** |
| `jacobian_analysis.py` / `fdt_noise.py` | relaxation-time spectrum & fluctuation-dissipation noise |
| `plotting.py` | Fig 4/5/6 rendering |
| `congruence_trend.py` | congruence-vs-generation trend (the transition) |
| `run_evolution.py` / `run_stochastic_evolution.py` / `run_stochastic_analysis.py` | entrypoints |
| `tests/` | network, ODE, KMC, and PDMP unit tests (18 tests) |

## Run

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # GPU: pip install "jax[cuda12]"
pytest -q                                # 18 unit tests

# 1. fast ODE bootstrap to a deeply evolved seed (crosses the transition ~gen 60-70)
python run_evolution.py --n_parents 1000 --L 50 --n_gen 100 --outdir runs/ode_evo

# 2. stochastic division-time selection from the seed
python run_stochastic_evolution.py --seed_path runs/ode_evo/gen080.npz \
    --n_parents 200 --L 20 --n_gen 50 --N_max 10000 --window_steps 6000 \
    --outdir runs/stoch

# 3. Fig 4/5/6 + congruence metrics
python run_stochastic_analysis.py --net runs/stoch/gen050.npz \
    --random runs/ode_evo/gen000.npz --N_max 10000 --outdir figures_stoch/final
python congruence_trend.py --rundir runs/ode_evo --outdir figures_stoch
```
