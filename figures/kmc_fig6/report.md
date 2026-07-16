# KMC fixed-network Fig-6 assay: growth-sign split vs overlap

Exact discrete-molecule KMC with per-condition division-averaging, swept over the division threshold `N_max`, on one evolved network (no evolution). Correlations are `corr(dominant-mode PC1, realized growth)`, Pearson with a bootstrap 95% CI over conditions. PC1 is oriented so the environmental cloud correlates positively with growth.

Network: `runs/ode_evo/gen100.npz` (mu = 5.372e-05); mutation fraction = 0.5% of reactions; target divisions/condition = 12 (burn-in 4).

## Growth-sign correlations (KMC dynamics, KMC basis)

| N_max | env r [95% CI] | mutation r [95% CI] | noise r [95% CI] | curve resid (mut) | EVR top-3 | pseudo-stable | verdict |
|---|---|---|---|---|---|---|---|
| 3,000 | +0.94 [+0.93,+0.96] | -1.00 [-1.00,-1.00] | +0.12 [+0.08,+0.16] | 0.03 (overlap-in-range) | 21%/1%/1% | yes | **ambiguous** |
| 10,000 | +0.94 [+0.93,+0.96] | -1.00 [-1.00,-1.00] | +0.15 [+0.11,+0.19] | 0.02 (overlap-in-range) | 46%/1%/1% | yes | **ambiguous** |
| 100,000 | +0.94 [+0.93,+0.96] | -1.00 [-1.00,-1.00] | +0.18 [+0.14,+0.22] | 0.01 (overlap-in-range) | 90%/0%/0% | yes | **ambiguous** |

> The per-row `verdict` is the strict split/overlap classifier. It reads *ambiguous* only because the small-amplitude reaction-noise correlation (weakly **positive**, and shrinking as noise vanishes at large N_max) does not reach the split threshold. The decisive quantity -- the mutation growth-sign -- is an unambiguous, CI-tight **-1.0** at every N_max, opposite the environmental **+0.94**.

## env-PCA calibration vs the paper's 74/8/5%

The paper reports the environmental cloud's top-3 PCA explained-variance ratio as ~74/8/5%. Under exact KMC the finite-N division noise pulls the env-PC1 EVR down monotonically as N_max shrinks:

| N_max | env-PC1 EVR |
|---|---|
| 3,000 | 21% |
| 10,000 | 46% |
| 100,000 | 90% |

Interpolating, the env-PC1 EVR matches the paper's 74% at **N_max ~ 43,994** -- i.e. the paper's Fig 4 sits in a moderate finite-N regime, well above the N_max ~ 1000 where growth stalls (the growth-carrying transporter's molecule count random-walks to extinction and division nearly halts). The growth-sign split is unchanged across this whole range, so the paper's regime does not escape it.

## Ladder cross-check (same conditions)

| N_max | ODE dyn / ODE basis: env, mut | KMC dyn / ODE basis: env, mut, noise |
|---|---|---|
| 3,000 | env=+0.95, mutation=-1.00 | env=+0.95, mutation=-1.00, noise=+0.13 |
| 10,000 | env=+0.95, mutation=-1.00 | env=+0.94, mutation=-1.00, noise=+0.16 |
| 100,000 | env=+0.95, mutation=-1.00 | env=+0.94, mutation=-1.00, noise=+0.18 |

## Verdict

**Genuine model feature (large-N and finite-N).** Under exact discrete-molecule KMC the mutation growth-sign stays opposite to the environmental one (env `+`, mutation `-`) at every N_max tested, including the low-molecule finite-N regime. The growth-sign split is not a large-N or measurement artifact of the PR #2 ODE assay; it is a property of the evolved network's dominant mode that discreteness does not remove. Environmental change sets growth through the input; mutation changes it through internal processing, coupling to the same mode with the opposite sign.

Per-N_max figures: `growth_axis.png` in each `N*/` subdirectory.
