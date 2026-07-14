# Reproducing "Formation of dominant mode by evolution" (Furusawa & Kaneko, PRE 97, 042410, 2018)

Target: **Figure 6** - in an *evolved* catalytic-reaction-network cell model, the
concentration changes caused by (a) environmental change, (b) mutation, and (c) reaction
noise all lie on the *same* one-dimensional curve in PCA space (the "dominant mode").

> **Status: full reproduction.** Under the paper's **stochastic division-time selection**
> (implemented here as a piecewise-deterministic Markov process), environmental, mutation,
> and reaction-noise changes all collapse onto the single dominant mode (mutation **98%** and
> noise **99%** of their variance on the environmental dominant mode), and that mode **is** the
> slowest relaxation mode of the dynamics (|cos| = 0.99). The congruence emerges through a sharp
> evolutionary **transition** (~gen 60-70) at which the growth rate jumps and the dominant mode
> becomes marginally stable. This supersedes the partial result of PR #1 and corrects its
> diagnosis (see [Results](#results)).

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

**Fig 6 - the target.** On the deeply evolved network, all three perturbation clouds concentrate
on the environmental dominant mode (env-PC1):

| perturbation | fraction of cloud variance on env-PC1 | angle to env-PC1 |
|---|---|---|
| environmental (defines the axis) | 100% | 0 deg |
| mutation (0.5% of reactions replaced) | **98%** | 6 deg |
| reaction noise (composition at each division) | **99%** | 6 deg |

![Fig 6: mutation & noise on the dominant-mode curve](figures/fig6.png)

**The congruence emerges at a sharp transition.** It does not exist early in evolution; around
generation 55-70 the growth rate jumps ~14x and, *simultaneously*, the dominant mode becomes the
slowest relaxation mode (|cos(slowest mode, env-PC1)|: 0.01 -> 0.99) and mutation/noise changes
collapse onto it. This is the paper's Fig 7/8 mechanism, shown here to be the *cause* of the
congruence.

![Congruence emergence at the transition](figures/congruence_trend.png)

**Fig 4 - the dominant mode.** Evolved network: environmental changes collapse onto a clean 1-D
curve. Random network: a scattered cloud.

![Fig 4: dominant mode](figures/fig4.png)

**Fig 5 - growth rate vs PC1.** Tight, monotonic relationship: the dominant mode is the
growth-rate axis.

![Fig 5: growth vs PC1](figures/fig5.png)

**Correction to PR #1.** The earlier attempt reproduced Fig 4/5 but not Fig 6, and blamed its use
of ODE fixed-point selection. That diagnosis was wrong: the true prerequisite for Fig 6 is
**evolutionary depth** - crossing the transition at which the dominant mode becomes the slowest
relaxation mode. Both selection rules reach it. The deep ODE-selected network (gen 100) already
shows mutation 98% / noise 99% on env-PC1; continuing under the paper's stochastic division-time
selection preserves the congruence with genuine division events, and (bonus) stochastic selection
started from a pre-transition seed (gen 60) drives the transition within a few generations. The
one number that differs from the paper is the deterministic env-PC1 EVR (~100% here vs the paper's
74%): our Sato-Kaneko ODE produces a more perfectly 1-D environmental response than the paper's
discrete dynamics; the congruence - the central Fig-6 claim - reproduces regardless.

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
