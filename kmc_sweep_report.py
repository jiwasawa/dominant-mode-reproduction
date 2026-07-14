"""Aggregate per-N_max KMC assay metrics into the Fig-6 report (issue #3).

Reads every ``metrics.json`` under a sweep directory and emits a single markdown
report: a per-``N_max`` table of the growth-sign correlations (with CIs), the
curve-residual overlap test, the env-PCA EVR vs the paper's 74/8/5%, and a
one-line verdict per ``N_max`` plus an overall conclusion:

  * the split is a **large-N / measurement artifact** (KMC overlaps but the ODE
    proxy split, or the ODE basis splits while the KMC basis overlaps),
  * a **finite-N effect** (split at large N_max, overlap only at small N_max --
    the paper regime), or
  * a **genuine model feature** (split at every N_max).
"""
from __future__ import annotations

import argparse
import glob
import json
import os


def _ci(c):
    if not c:
        return "n/a"
    lo, hi = c["pearson_ci"]
    return f"{c['pearson']:+.2f} [{lo:+.2f},{hi:+.2f}]"


def _row_verdict(m):
    return m.get("sign_verdict", "?")


def load(sweep_dir):
    metrics = []
    for f in sorted(glob.glob(os.path.join(sweep_dir, "N*", "metrics.json"))):
        with open(f) as fh:
            metrics.append(json.load(fh))
    metrics.sort(key=lambda m: m["N_max"])
    return metrics


def overall_verdict(metrics):
    if not metrics:
        return "no data"
    by_n = {m["N_max"]: _row_verdict(m) for m in metrics}
    verdicts = list(by_n.values())
    large = max(by_n)
    small = min(by_n)
    if all(v == "split" for v in verdicts):
        return ("**Genuine model feature.** The growth-sign split survives exact "
                "discrete-molecule KMC at every N_max tested, including the finite-N "
                "regime; it is not a large-N or measurement artifact.")
    if by_n[large] == "split" and by_n[small] == "overlap":
        return ("**Finite-N effect (paper regime).** The split holds at large N_max "
                "(the deterministic large-N regime) but reverses to the paper's "
                "growth-proportional overlap at small N_max, where discrete-count "
                "extinction and division statistics reshape the measured phenotype.")
    if all(v == "overlap" for v in verdicts):
        return ("**Large-N / assay artifact.** Exact KMC division-averaging yields the "
                "paper's overlap at every N_max; the split seen in PR #2 came from the "
                "ODE fixed-point assay, not the dynamics.")
    return ("**Mixed / inconclusive.** See per-N_max rows; consider more divisions, "
            "wider env sampling, or additional N_max points before a final call.")


def build_markdown(metrics, sweep_dir):
    lines = []
    lines.append("# KMC fixed-network Fig-6 assay: growth-sign split vs overlap\n")
    lines.append("Exact discrete-molecule KMC with per-condition division-averaging, "
                 "swept over the division threshold `N_max`, on one evolved network "
                 "(no evolution). Correlations are `corr(dominant-mode PC1, realized "
                 "growth)`, Pearson with a bootstrap 95% CI over conditions. PC1 is "
                 "oriented so the environmental cloud correlates positively with growth.\n")
    if metrics:
        m0 = metrics[0]
        lines.append(f"Network: `{m0['net']}` (mu = {m0['mu']:.3e}); "
                     f"mutation fraction = {m0['mut_frac']*100:.3g}% of reactions; "
                     f"target divisions/condition = {m0['target_div']} "
                     f"(burn-in {m0['burn_div']}).\n")

    lines.append("## Growth-sign correlations (KMC dynamics, KMC basis)\n")
    lines.append("| N_max | env r [95% CI] | mutation r [95% CI] | noise r [95% CI] | "
                 "curve resid (mut) | EVR top-3 | pseudo-stable | verdict |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for m in metrics:
        kb = m.get("kmc_basis", {})
        cr = m.get("curve_residual_mut") or {}
        evr = m.get("env_evr_top3", [])
        evr_s = "/".join(f"{v*100:.0f}%" for v in evr) if evr else "n/a"
        crs = (f"{cr.get('median_resid', float('nan')):.2f} ({cr.get('verdict', '?')})"
               if cr else "n/a")
        lines.append(
            f"| {m['N_max']:,} | {_ci(kb.get('env'))} | {_ci(kb.get('mutation'))} | "
            f"{_ci(kb.get('noise'))} | {crs} | {evr_s} | "
            f"{'yes' if m.get('pseudocount_sign_stable') else 'NO'} | "
            f"**{_row_verdict(m)}** |")

    lines.append("\n## Ladder cross-check (same conditions)\n")
    lines.append("| N_max | ODE dyn / ODE basis: env, mut | KMC dyn / ODE basis: env, mut, noise |")
    lines.append("|---|---|---|")
    for m in metrics:
        oo = m.get("ode_basis_ode_dyn", {}) or {}
        ko = m.get("ode_basis_kmc_dyn", {}) or {}
        def pair(d, keys):
            return ", ".join(f"{k}={d[k]['pearson']:+.2f}" if d.get(k) else f"{k}=n/a"
                             for k in keys)
        lines.append(f"| {m['N_max']:,} | {pair(oo, ['env', 'mutation'])} | "
                     f"{pair(ko, ['env', 'mutation', 'noise'])} |")

    lines.append("\n## Verdict\n")
    lines.append(overall_verdict(metrics) + "\n")
    lines.append("Per-N_max figures: `growth_axis.png` in each `N*/` subdirectory.\n")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep_dir", default="figures/kmc_fig6")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    metrics = load(args.sweep_dir)
    md = build_markdown(metrics, args.sweep_dir)
    out = args.out or os.path.join(args.sweep_dir, "report.md")
    with open(out, "w") as fh:
        fh.write(md)
    print(md)
    print(f"\n[report] wrote {out}  ({len(metrics)} N_max points)")


if __name__ == "__main__":
    main()
