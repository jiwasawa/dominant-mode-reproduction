# Reproducing "Formation of dominant mode by evolution" (Furusawa & Kaneko, PRE 97, 042410, 2018)

Target: **Figure 6** — in an *evolved* catalytic-reaction-network cell model, concentration
changes caused by (a) mutations and (b) reaction noise both lie on the *same* one-dimensional
curve in PCA space that environmental changes trace out.

> **Status: partial reproduction.** The paper's central result and mechanism reproduce cleanly
> (the dominant mode of environmental changes, its correlation with growth rate, and the fact
> that it is the slowest relaxation mode). The specific **Fig 6 congruence** — that *mutation*
> and *noise* changes lie on the *same* curve as environmental changes — does **not** reproduce
> under the deterministic-ODE selection used here; it requires the paper's stochastic
> division-time selection. See [Deviations](#deviations-from-the-original-papers-method) and
> [Results](#results).

## Model (constants taken directly from the paper)

`k=1000` chemical species, `m=10` nutrients (species `0..9`) + `10` transporters
(species `10..19`; transporter of nutrient `i` is `m+i`), `980` catalysts (`20..999`).
A genotype is a set of exactly `round(rho*k^2)=75000` reactions `(substrate j, product i,
catalyst l)` meaning `j + l -> i + l`, with `i!=j`, `l` a catalyst, `l not in {i,j}`, and
unique `j->i` pairs. Connectivity `rho=0.075`, transport constant `D=0.001`, all reaction
coefficients = 1.

**Dynamics — hybrid engine:**
- *Deterministic ODE* (Sato-Kaneko 2020, Eqs. 8-9; `Sum_i x_i = 1`) for the evolution, Fig 4/5
  and Fig 6(a):
  `dx_i/dt = R_i(x) + D s_i x_{m+i}[i<m] - mu(x) x_i`,
  `R_i = Sum_{(j->i,l)} x_j x_l - Sum_{(i->j,l)} x_i x_l`,
  `mu(x) = Sum_{j<m} D s_j x_{m+j}`.
- *Stochastic discrete-molecule tau-leap CTMC* (mean drift matches the ODE) for the Fig 6(b)
  reaction-noise panel; plus an analytical fluctuation-dissipation cross-check.

## Deviations from the original paper's method

These are the ways this implementation differs from Furusawa & Kaneko (2018). They are ordered
by how much they matter for the result.

1. **Selection on the deterministic ODE fixed-point growth rate, not the stochastic
   inverse-division-time growth rate — the one consequential deviation.**
   The paper simulates each cell's *discrete-molecule* dynamics through cell divisions and
   selects on the inverse average division time. We instead integrate the ODE to its fixed
   point and select on `mu(x*)`. The two growth rates coincide at steady growth, so the
   *environmental* dominant mode still forms (Fig 4/5) — but this substitution is precisely why
   **Fig 6 does not fully reproduce**. Stochastic division-time selection penalizes relaxation
   modes slower than the division time (they cause growth-rate noise), which builds a *single
   shared* slow manifold onto which environmental, genetic, and noise perturbations all project.
   ODE selection lacks that pressure, so in our evolved network only environmental changes align
   with the dominant mode; mutations and reaction noise excite *different* orthogonal soft modes.
   (This was flagged as the main risk during planning.)

2. **The stochastic engine is tau-leaping, not the exact "pick a random pair of molecules" SSA
   the paper describes.** Its mean reproduces the ODE fixed point exactly (validated,
   cosine = 1.0000) and it is used only for Fig 6(b). Fig 6(b) is additionally cross-checked with
   the analytical stationary fluctuation-dissipation (Lyapunov) covariance; both agree.

3. **Division threshold `N_max` is a free parameter** (unpublished for `k=1000`; we use
   `N_max ~ 1e5`). This is *not* the cause of the Fig 6 gap — the fluctuation-dissipation
   analysis is `N_max`-independent and reaches the same conclusion.

4. **The evolved dominant mode reaches PC1 ~ 100%, stronger than the paper's 74%.**
   The deterministic ODE has no intrinsic noise floor, so evolution drives the mode to a nearly
   perfect 1-D curve. Our **generation-40** checkpoint passes through PC1/PC2/PC3 =
   72.7 / 7.2 / 4.5 %, matching the paper's reported **74 / 8 / 5 %**; by gen 60+ it saturates
   near 100 %. Figures use the fully-evolved gen-150 network (cleanest curve); the gen-40
   checkpoint is the one that matches the paper's exact numbers.

5. **PCA / environment-sampling details chosen here (the paper underspecifies them):** the
   number of sampled environments, the stress-intensity range (`eps in (0.02, 1.0)`), and a
   fixed-step warm-started integration for the environment sweep (rather than integrating each
   environment to a machine-precision steady state). The integration budget (~16000 time units)
   is of order the slowest relaxation time tau1 (~17000), so the dominant mode is only partially
   relaxed; this affects exact variance ratios and, more importantly, underpins the Fig 6(a)
   caveat below (the mutation cloud is at a comparable, but not identical, budget).

6. **Warm-start / step-count tuning for speed** (mutant and environment integrations use a tuned
   `dt` and a fixed step count; growth rate converged to ~1e-13 vs. long solves). A performance
   optimization, not a model change.

**Faithful to the paper:** all model constants (`k, m, rho, D`, coefficients = 1, transport term
`D s_i x_{m+i}`), mass-action dynamics, and the evolution scale and scheme (`n=1000` parents,
`L=50` mutants, 150 generations, random-replacement mutation of `m_mut*rho*k^2 = 75` reactions,
top-`n` selection).

## Results

Emergence of the dominant mode over generations (paper Fig 3c analogue). PC1 variance rises from
~0.23 to ~1.0, crossing the paper's 74 % at generation 40; mode alignment rises to ~0.97.

![Emergence over generations](figures/fig3c_emergence.png)

**Fig 4 — the dominant mode.** Evolved network: environmental changes collapse onto a clean 1-D
curve (PC1 = 100 %). Random network: a scattered cloud. This is the paper's Fig 4.

![Fig 4: dominant mode](figures/fig4_dominant_mode.png)

**Fig 5 — growth rate vs PC1.** Tight, monotonic relationship: the dominant mode is the
growth-rate axis (paper Fig 5).

![Fig 5: growth vs PC1](figures/fig5_growth_vs_pc1.png)

**Mechanism (Fig 7/8).** From the Jacobian of the log-concentration dynamics at the fixed point,
the environmental dominant mode **is** the slowest relaxation mode:
`|cos(slow-mode, env-PC1)| = 0.996` at gen 120/150, with `tau1 = 17328` dominating the spectrum.
This is the paper's central hypothesis, verified directly.

**Fig 6(a) — mutations (does NOT reproduce; weakest claim).** On the fully-evolved network,
mutation-induced changes cluster at PC1 ~ 0 and spread along PC3 — a *different* soft mode than the
environmental dominant mode (PC1). They do not lie on the dominant-mode curve. *Caveat:* this is
the least rigorously established result — the mutant and environment integration budgets
(~1.4x and ~1x tau1) are below full relaxation of the slow mode and differ from each other, and
there is no integration-free cross-check (as there is for 6(b)). A longer, equal-budget re-run
(>= 2-3 tau1) would confirm or overturn it.

![Fig 6a: mutations](figures/fig6a_mutations.png)

**Fig 6(b) — reaction noise (does NOT reproduce).** Reaction noise is isotropic and orthogonal
to the dominant mode. Confirmed by two independent methods: the direct discrete-molecule KMC
(noise-PC1 EVR = 0.002, angle = 89.6 deg) and the integration-free analytical
fluctuation-dissipation covariance (top noise eigenvector likewise near-orthogonal to env-PC1).
The panel below (from a paper-matching-variance checkpoint) shows the noise (and mutation) clouds
not confined to the environmental reference curve.

![Fig 6 gen40: noise not aligned](figures/fig6_gen040_noise_not_aligned.png)

See `EXPERIMENT_NOTES.md` for the full mechanistic explanation of why (a) and (b) do not
reproduce under ODE selection, and what the stochastic division-time selection would add.

> Note on filenames: the figures above are curated copies committed under `figures/`. The
> `make_figures.sh` pipeline emits `fig4.png`, `fig5.png`, `fig6.png`, `fig6a.png`,
> `fig3c_trend.png`, `history.png` into its output directory.
> `fig6_gen040_noise_not_aligned.png` is from a gen-40 (paper-matching-variance) checkpoint, which
> the default final-generation pipeline does not itself produce.

## Files

| file | role |
|---|---|
| `config.py` | all parameters (single source of truth) |
| `network.py` | network generation, exact `mutate`, batched mutants (`replace`/`swap`) |
| `ode_engine.py` | batched JAX ODE RHS, integrate-to-fixed-point, `mu` |
| `evolution.py` | generation driver: sub-batching, warm-start, top-n selection, checkpoints, resume |
| `environment.py` | original + stressed nutrient vectors `(E, eps)` |
| `kmc_engine.py` | stochastic tau-leap CTMC (Fig 6(b)); bounded firings conserve N |
| `analysis.py` | steady-states over envs, PCA, projections, subspace angles |
| `jacobian_analysis.py` / `fdt_noise.py` | relaxation-time spectrum & fluctuation-dissipation noise (Fig 7/8, 6b) |
| `plotting.py` | Fig 3c/4/5/6 + history |
| `run_evolution.py` / `run_analysis.py` / `trend.py` | entrypoints |
| `make_figures.sh` | one-shot: trend + Fig 3c/4/5/6 + history from a run dir |
| `tests/` | network constraints, ODE conservation/uniqueness, KMC conservation (12 tests) |

## Run

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # for GPU: pip install "jax[cuda12]"
pytest -q                                # 12 unit tests

# evolution (GPU): ~3 h for 150 generations on one A100-class GPU
python run_evolution.py --n_parents 1000 --L 50 --n_gen 150 --outdir runs/evo
# figures from the finished run
bash make_figures.sh runs/evo figures
```

## To fully reproduce Fig 6

Replace the ODE fixed-point selection in `evolution.py` with **stochastic division-time
selection**: measure each cell's growth rate by simulating the `kmc_engine` tau-leap through cell
divisions and selecting on the inverse division time. From-scratch this is computationally heavy
(early low-`mu` generations have very long division times), which is why the hybrid was chosen; a
stochastic *fine-tune* of the ODE-evolved network is a cheaper, though unproven, alternative.
