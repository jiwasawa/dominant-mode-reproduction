"""Quantitative Fig-6 metrics for the KMC assay (issue #3).

Given the division-averaged log-compositions and realized growth rates of the
environmental, mutation and noise clouds (all measured by ``kmc_assay``), this
module builds the paper-faithful Fig-4 PCA basis, orients it by growth, and
answers the decisive question with confidence intervals:

  * ``corr(PC1, growth)`` for each cloud (Pearson + Spearman, bootstrapped) --
    do env, mutation and noise share the growth *sign*?
  * curve-residual overlap test -- do mutation/noise samples lie *on* the
    environmental growth curve ``f_env(g)`` (paper Eq. 15), or on a separate
    branch?

The verdict per ``N_max`` is one of: paper-like *overlap*, growth-sign *split*,
or *ambiguous*.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.stats import pearsonr, spearmanr

import analysis as A


@dataclass
class Corr:
    pearson: float
    pearson_ci: tuple
    spearman: float
    spearman_ci: tuple
    n: int


def boot_corr(x: np.ndarray, y: np.ndarray, n_boot: int = 1000,
              seed: int = 0, groups: np.ndarray | None = None) -> Corr:
    """Pearson & Spearman correlation with bootstrap 95% CIs.

    If ``groups`` is given (one label per sample), the bootstrap resamples whole
    groups with replacement (a cluster bootstrap) rather than individual samples.
    Use this for the reaction-noise cloud, whose records are repeated divisions of
    a small number of cells: resampling individual divisions would treat those
    correlated observations as independent and make the CI spuriously narrow.
    """
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    g = np.asarray(groups)[ok] if groups is not None else None
    n = x.size
    if n < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        nan = (float("nan"), float("nan"))
        return Corr(float("nan"), nan, float("nan"), nan, n)
    pr = float(pearsonr(x, y)[0])
    sr = float(spearmanr(x, y)[0])
    rng = np.random.default_rng(seed)
    if g is not None:
        uniq = np.unique(g)
        members = {u: np.where(g == u)[0] for u in uniq}
    pb = np.empty(n_boot); sb = np.empty(n_boot)
    for b in range(n_boot):
        if g is not None:
            pick = rng.choice(uniq, size=uniq.size, replace=True)
            idx = np.concatenate([members[u] for u in pick])
        else:
            idx = rng.integers(0, n, n)
        xb, yb = x[idx], y[idx]
        if np.ptp(xb) == 0 or np.ptp(yb) == 0:
            pb[b] = sb[b] = np.nan
            continue
        pb[b] = pearsonr(xb, yb)[0]
        sb[b] = spearmanr(xb, yb)[0]
    pci = tuple(np.nanpercentile(pb, [2.5, 97.5]).tolist())
    sci = tuple(np.nanpercentile(sb, [2.5, 97.5]).tolist())
    return Corr(pr, pci, sr, sci, n)


def build_basis(env_logcomp: np.ndarray, env_growth: np.ndarray,
                n_comp: int = 10) -> tuple[A.PCA, int]:
    """Fig-4 PCA basis from KMC env division-averages, PC1 oriented by growth.

    PC1 sign is fixed so ``corr(env_PC1, env_growth) > 0`` (the paper draws the
    growth axis increasing with growth rate). Returns (pca, sign) where the
    returned pca already has the sign applied to its first component.
    """
    pca = A.pca_fit(env_logcomp, n_comp=n_comp)
    scores = pca.project(env_logcomp)
    r = pearsonr(scores[:, 0], env_growth)[0] if np.ptp(scores[:, 0]) > 0 else 1.0
    sign = -1 if r < 0 else 1
    pca.components[:, 0] = pca.components[:, 0] * sign
    return pca, sign


def _poly_fit_eval(g_fit, y_fit, g_eval, deg=3):
    """Fit y(g) by a degree-``deg`` polynomial on env samples; evaluate at g_eval."""
    deg = min(deg, max(1, len(np.unique(g_fit)) - 1))
    coef = np.polyfit(g_fit, y_fit, deg)
    return np.polyval(coef, g_eval)


@dataclass
class CurveResidual:
    n_eval: int
    frac_in_range: float
    median_resid: float
    frac_le_025: float
    verdict: str            # "overlap" | "separated" | "ambiguous"


def curve_residual(env_scores: np.ndarray, env_growth: np.ndarray,
                   other_scores: np.ndarray, other_growth: np.ndarray,
                   n_comp: int = 3, deg: int = 3) -> CurveResidual:
    """Do ``other`` samples lie on the env growth curve f_env(g)? (paper Eq. 15).

    Fits f_env: growth -> (PC1..PCn_comp) from env samples, evaluates the
    ``other`` samples whose growth falls in the env 5-95th percentile, and
    normalises the residual by the env PC1 5-95 spread. Overlap if median
    residual <= 0.15 and >=80% <= 0.25; separated branch if median >= 0.30.
    """
    lo, hi = np.percentile(env_growth, [5, 95])
    scale = np.ptp(np.percentile(env_scores[:, 0], [5, 95]))
    scale = scale if scale > 0 else 1.0
    in_range = (other_growth >= lo) & (other_growth <= hi)
    frac_in = float(in_range.mean()) if other_growth.size else 0.0
    if in_range.sum() < 3:
        return CurveResidual(int(in_range.sum()), frac_in, float("nan"),
                             float("nan"), "ambiguous")
    ge = other_growth[in_range]
    resid = np.zeros((in_range.sum(), n_comp))
    for c in range(n_comp):
        pred = _poly_fit_eval(env_growth, env_scores[:, c], ge, deg=deg)
        resid[:, c] = other_scores[in_range, c] - pred
    rn = np.linalg.norm(resid, axis=1) / scale
    med = float(np.median(rn)); frac025 = float((rn <= 0.25).mean())
    if med <= 0.15 and frac025 >= 0.80:
        # In-range samples overlap the env curve. But if a large fraction of the
        # cloud falls OUTSIDE the env growth range, those out-of-range samples
        # form a separate branch and a blanket "overlap" would be misleading.
        verdict = "overlap" if frac_in >= 0.70 else "overlap-in-range"
    elif med >= 0.30:
        verdict = "separated"
    else:
        verdict = "ambiguous"
    return CurveResidual(int(in_range.sum()), frac_in, med, frac025, verdict)


def sign_verdict(env_c: Corr, mut_c: Corr, noise_c: Corr) -> str:
    """Classify env/mut/noise growth-correlation signs.

    * split    : env >= +0.75, mutation <= -0.75, noise <= -0.60 (CIs exclude 0)
    * overlap  : env, mutation, noise all >= +0.5 with CIs > 0
    * ambiguous: anything else
    """
    def ci_excludes_zero(c, positive):
        lo, hi = c.pearson_ci
        return (lo > 0) if positive else (hi < 0)

    split = (env_c.pearson >= 0.75 and mut_c.pearson <= -0.75 and
             noise_c.pearson <= -0.60 and ci_excludes_zero(env_c, True) and
             ci_excludes_zero(mut_c, False) and ci_excludes_zero(noise_c, False))
    overlap = (env_c.pearson >= 0.5 and mut_c.pearson >= 0.5 and
               noise_c.pearson >= 0.5 and ci_excludes_zero(env_c, True) and
               ci_excludes_zero(mut_c, True) and ci_excludes_zero(noise_c, True))
    if split:
        return "split"
    if overlap:
        return "overlap"
    return "ambiguous"


def corr_dict(c: Corr) -> dict:
    return asdict(c)
