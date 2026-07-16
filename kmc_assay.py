"""Exact-KMC fixed-network Fig-6 assay (issue #3).

The PDMP analysis (``stochastic_analysis``) found that environmental change
correlates with the dominant-mode coordinate at ``+0.92`` while mutation and
reaction noise correlate at ``-1.0`` -- a growth-sign *split* rather than the
paper's growth-proportional *overlap* (Fig 6 / Eq. 15). This module runs the
paper's measurement the way the paper actually does it -- exact discrete-molecule
KMC with per-condition division-averaging -- over a sweep of the division
threshold ``N_max``, to decide whether the split is a large-N / measurement
artifact or a real feature that survives finite-N discreteness.

Key differences from ``kmc_engine.run_stochastic`` (which biased per-condition
averages toward fast cells by stopping on a *global* record count):

  * **Per-condition division-averaging, no fast-cell over-weighting.** Every
    condition (each environment, each mutant) is a cell with its own network and
    its own environment. A condition accumulates *post-burn* divisions (the first
    ``burn_div`` are discarded as warm-start transient) and stops recording once
    it reaches ``target_div`` -- so a fast condition is capped there rather than
    contributing a flood of extra records. Each condition then yields exactly
    **one** equally-weighted averaged point, independent of its growth rate, which
    is what removes the fast-cell bias of the old global-record-count stop.
    Conditions that never reach ``target_div`` within the step budget (e.g.
    growth-collapsed mutants) contribute their achieved count instead; the caller
    drops those below a floor (``min_div_keep`` in the driver). Their growth is
    still measured without bias from the divisions they did complete; only the
    precision of their averaged composition is lower (more scatter, no bias),
    which the growth-collapsed mutants need so the low-growth end of the sign
    correlation is not truncated away.
  * **Realized growth from division intervals.** ``growth = n_div_post * ln2 /
    (sum of post-burn cycle times)`` -- the inverse average division time (with
    ``n_div_post = target_div`` for conditions that reach it), the same quantity
    the paper selects on.
  * **Jeffreys zero-count policy.** At small ``N_max`` many species have zero
    molecules at a division; a Jeffreys pseudocount ``x_i = (N_i + p)/(N_tot +
    p*k)`` (default ``p = 0.5``) replaces the ``x_floor = 1e-30`` log clip. The
    assay also stores pooled raw counts so the final sign calculation can be
    replayed at ``p in {0.1, 1.0}`` without re-simulating.

Only the exact discrete-molecule tau-leap primitives from ``kmc_engine`` are
used; this module adds the host-side condition state machine on top of them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from config import Config
from kmc_engine import tau_leap_chunk, divide

LN2 = float(np.log(2.0))


@dataclass
class AssayResult:
    """Per-condition summaries from one KMC division-averaging batch.

    All arrays are indexed by condition (row of the input batch).
    """
    comp_mean: np.ndarray        # (B,k) mean of per-division Jeffreys(0.5) comps
    pooled_counts: np.ndarray    # (B,k) sum of raw molecule counts over post-burn divisions
    pooled_total: np.ndarray     # (B,)  sum of N_tot over post-burn divisions
    growth: np.ndarray           # (B,)  n_div_post*ln2 / sum(post-burn cycle times)
    n_div_post: np.ndarray       # (B,)  post-burn divisions actually recorded
    n_div_total: np.ndarray      # (B,)  all divisions (incl. burn-in)
    steps: int                   # tau-leap steps simulated
    N_max: int
    dt: float
    div_records: list = field(default_factory=list)  # (comp, cycle_time) if collected

    def log_comp(self, floor: float = 1e-30) -> np.ndarray:
        """log of the per-division-averaged composition (primary measurement)."""
        return np.log(np.maximum(self.comp_mean, floor))

    def log_comp_pooled(self, pseudo: float) -> np.ndarray:
        """log composition from pooled counts with pseudocount ``pseudo`` per species.

        ``x_i = (sum_d N_i^d + pseudo) / (sum_d N_tot^d + pseudo*k)``. Cheap to
        evaluate for several ``pseudo`` values -- used for the sign-robustness
        guardrail without re-running the simulation.
        """
        k = self.pooled_counts.shape[1]
        x = (self.pooled_counts + pseudo) / (self.pooled_total[:, None] + pseudo * k)
        return np.log(x)


def _tile(a: np.ndarray, B: int) -> jnp.ndarray:
    return jnp.broadcast_to(jnp.asarray(a, jnp.int32)[None], (B, a.shape[0]))


def run_condition_assay(subs_b, prods_b, cats_b, s_b, x0_b, cfg: Config,
                        N_max: int, *, target_div: int = 25, burn_div: int = 5,
                        dt: float = 1.0, chunk: int = 50, mu_ref: float = 5.4e-5,
                        max_cycle_slack: float = 2.5, warm_frac: float = 0.5,
                        seed: int = 0, collect_divisions: bool = False,
                        compact_frac: float = 0.4, progress: bool = False
                        ) -> AssayResult:
    """Grow B conditions to ``target_div`` post-burn divisions each; average them.

    Parameters
    ----------
    subs_b, prods_b, cats_b : (B, R) int arrays -- one reaction network per condition
        (identical rows for an environment sweep; distinct rows for a mutant sweep).
    s_b : (B, m) float -- environment (nutrient) vector per condition.
    x0_b : (B, k) float -- warm-start composition per condition (rescaled to
        ``N_max*warm_frac`` molecules). Burn-in divisions relax it to each
        condition's own attractor.
    mu_ref : reference growth rate used only to size the step budget
        ``max_steps = (burn_div+target_div) * (ln2/mu_ref/dt) * max_cycle_slack``.
        Conditions still slower than that receive fewer than ``target_div``
        divisions (flagged by ``n_div_post``); ``max_cycle_slack`` buys headroom
        for viable-but-slow mutants without letting a dead (mu->0) mutant stall
        the batch indefinitely.

    A condition stops accumulating once it reaches ``target_div`` post-burn
    divisions (extra divisions are ignored), so each condition yields exactly one
    equally-weighted averaged point regardless of its growth rate -- the property
    that removes fast-cell over-weighting. Conditions too slow to reach
    ``target_div`` within the step budget contribute their achieved count (see
    ``n_div_post``); each such point is unbiased but averaged from fewer divisions.

    Because throughput is compute-bound in *total* cell-steps, finished
    conditions are dropped from the device batch (``compact_frac`` controls how
    aggressively): once that fraction of the live batch has reached
    ``target_div``, the batch is rebuilt from only the still-growing conditions,
    so slow mutants no longer pay for already-finished fast ones.
    """
    B = subs_b.shape[0]
    k, m, D = cfg.k, cfg.m, cfg.D
    # Device batch for the currently-active conditions; ``live`` maps device row -> condition id.
    live = np.arange(B)
    subs = jnp.asarray(subs_b, jnp.int32)
    prods = jnp.asarray(prods_b, jnp.int32)
    cats = jnp.asarray(cats_b, jnp.int32)
    s = jnp.asarray(s_b, jnp.float32)
    n = jnp.asarray(np.round(np.asarray(x0_b) * (N_max * warm_frac)).astype(np.int32))
    key = jax.random.PRNGKey(seed)

    last_div_t = np.zeros(B)               # host state, indexed by condition id
    n_div_total = np.zeros(B, dtype=np.int64)
    n_div_post = np.zeros(B, dtype=np.int64)
    comp_sum = np.zeros((B, k))            # sum of per-division Jeffreys(0.5) comps
    pooled_counts = np.zeros((B, k))       # sum of raw counts over recorded divisions
    pooled_total = np.zeros(B)             # sum of N_tot over recorded divisions
    time_post_sum = np.zeros(B)            # sum of post-burn cycle times
    div_records: list = []

    cycle_steps = LN2 / (mu_ref * dt)
    max_steps = int((burn_div + target_div) * cycle_steps * max_cycle_slack)
    step = 0
    while step < max_steps and live.size:
        key, kc, kd = jax.random.split(key, 3)
        n, _ = tau_leap_chunk(n, subs, prods, cats, s, m, D, dt, chunk, kc)
        step += chunk
        Ntot = np.asarray(n.sum(axis=1))                # (live,) host transfer only
        divide_mask = Ntot >= N_max
        if divide_mask.any():
            rows = np.where(divide_mask)[0]
            jrows = jnp.asarray(rows)
            counts = np.asarray(n[jrows]).astype(np.float64)   # (len(rows), k)
            Ntot_i = Ntot[rows].astype(np.float64)
            t_now = step * dt
            for r, row in enumerate(rows):
                ci = live[row]
                n_div_total[ci] += 1
                cyc = t_now - last_div_t[ci]
                last_div_t[ci] = t_now
                # post-burn = strictly after burn_div; cap at target_div for the unbiased average.
                if n_div_total[ci] > burn_div and n_div_post[ci] < target_div:
                    jeff = (counts[r] + 0.5) / (Ntot_i[r] + 0.5 * k)
                    comp_sum[ci] += jeff
                    pooled_counts[ci] += counts[r]
                    pooled_total[ci] += Ntot_i[r]
                    time_post_sum[ci] += cyc
                    n_div_post[ci] += 1
                    if collect_divisions:
                        div_records.append((int(ci), jeff.copy(), float(cyc)))
            split = divide(n[jrows], kd)
            n = n.at[jrows].set(split)
        # Drop finished conditions from the device batch to save compute.
        finished_live = n_div_post[live] >= target_div
        if finished_live.mean() >= compact_frac and finished_live.any():
            keep = ~finished_live
            live = live[keep]
            if live.size == 0:
                break
            jkeep = jnp.asarray(np.where(keep)[0])
            subs, prods, cats = subs[jkeep], prods[jkeep], cats[jkeep]
            s, n = s[jkeep], n[jkeep]
        if progress and (step // chunk) % 200 == 0:
            print(f"    step {step:>8d}  live={live.size:4d}  div_post min/med/max = "
                  f"{n_div_post.min()}/{int(np.median(n_div_post))}/{n_div_post.max()}",
                  flush=True)

    comp_mean = comp_sum / np.maximum(n_div_post[:, None], 1)
    # conditions with no recorded division fall back to the warm start (flagged by n_div_post==0)
    unrec = n_div_post == 0
    if unrec.any():
        x0 = np.asarray(x0_b)
        comp_mean[unrec] = x0[unrec] / x0[unrec].sum(axis=1, keepdims=True)
        pooled_counts[unrec] = np.round(comp_mean[unrec] * N_max)
        pooled_total[unrec] = pooled_counts[unrec].sum(axis=1)
    growth = np.where(time_post_sum > 0,
                      n_div_post * LN2 / np.maximum(time_post_sum, 1e-12), 0.0)
    return AssayResult(comp_mean=comp_mean, pooled_counts=pooled_counts,
                       pooled_total=pooled_total, growth=growth,
                       n_div_post=n_div_post, n_div_total=n_div_total,
                       steps=step, N_max=N_max, dt=dt, div_records=div_records)


def noise_cloud_kmc(net: dict, s_row: np.ndarray, cfg: Config, N_max: int, *,
                    n_cells: int = 200, target_div: int = 20, burn_div: int = 5,
                    dt: float = 1.0, chunk: int = 50, mu_ref: float = 5.4e-5,
                    seed: int = 1) -> tuple[np.ndarray, np.ndarray, dict]:
    """Reaction-noise cloud: individual division compositions of replicate WT cells.

    Unlike the env/mutant assay (which *averages* over divisions to get one point
    per condition), the noise cloud keeps each division as a separate sample of
    the wild-type reaction-noise distribution. Because every noise cell is the
    same network in the same environment, there is no fast-cell bias to correct.
    Returns (log-compositions, per-sample realized growth, cell ids, info). The
    cell ids label which cell each division came from, so a downstream correlation
    can cluster-bootstrap over cells (the divisions of one cell are correlated
    repeated measures, not independent samples).
    """
    subs = _tile(net["subs"], n_cells)
    prods = _tile(net["prods"], n_cells)
    cats = _tile(net["cats"], n_cells)
    s_b = np.broadcast_to(np.asarray(s_row, np.float32), (n_cells, cfg.m))
    x0_b = np.broadcast_to(net["x"], (n_cells, cfg.k))
    res = run_condition_assay(np.asarray(subs), np.asarray(prods), np.asarray(cats),
                              s_b, x0_b, cfg, N_max, target_div=target_div,
                              burn_div=burn_div, dt=dt, chunk=chunk, mu_ref=mu_ref,
                              seed=seed, collect_divisions=True)
    if not res.div_records:
        return (np.zeros((0, cfg.k)), np.zeros(0), np.zeros(0, int),
                dict(n_records=0, steps=res.steps))
    cell_ids = np.array([ci for ci, _, _ in res.div_records], dtype=int)
    comps = np.array([c for _, c, _ in res.div_records])
    # per-sample growth proxy: ln2 / cycle time of that division
    cycs = np.array([cy for _, _, cy in res.div_records])
    growth = np.where(cycs > 0, LN2 / cycs, 0.0)
    X = np.log(np.maximum(comps, cfg.x_floor))
    return X, growth, cell_ids, dict(n_records=len(comps), steps=res.steps,
                                     n_div_post=res.n_div_post.tolist())
