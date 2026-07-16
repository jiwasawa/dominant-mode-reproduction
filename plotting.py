"""Figure rendering for Figs 4, 5, 6."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _scatter3d(ax, scores, color, label=None, s=6, alpha=0.6):
    ax.scatter(scores[:, 0], scores[:, 1], scores[:, 2], c=color, s=s,
               alpha=alpha, edgecolors="none", label=label)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")


def plot_fig4(evolved_scores, random_scores, evr_evolved, fname):
    fig = plt.figure(figsize=(11, 5))
    ax1 = fig.add_subplot(121, projection="3d")
    _scatter3d(ax1, evolved_scores, "crimson")
    ax1.set_title(f"(a) evolved  PC1={evr_evolved[0]*100:.0f}% "
                  f"PC2={evr_evolved[1]*100:.0f}% PC3={evr_evolved[2]*100:.0f}%")
    ax2 = fig.add_subplot(122, projection="3d")
    _scatter3d(ax2, random_scores, "steelblue")
    ax2.set_title("(b) random network")
    fig.suptitle("Fig 4: concentration changes in PCA space")
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def plot_fig5(pc1, mu, fname):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(pc1, mu, c="crimson", s=8, alpha=0.6, edgecolors="none")
    ax.set_xlabel("PC1"); ax.set_ylabel("growth rate  $\\mu$")
    ax.set_title("Fig 5: growth rate vs PC1")
    fig.tight_layout(); fig.savefig(fname, dpi=150); plt.close(fig)


def plot_fig6(mut_scores, noise_scores, ref_scores, fname):
    """Two panels: (a) mutation, (b) noise. Gray = environmental reference."""
    fig = plt.figure(figsize=(11, 5))
    ax1 = fig.add_subplot(121, projection="3d")
    _scatter3d(ax1, ref_scores, "0.7", label="environmental (ref)", s=5, alpha=0.4)
    _scatter3d(ax1, mut_scores, "crimson", label="mutation", s=6, alpha=0.7)
    ax1.set_title("(a) mutations"); ax1.legend(loc="upper right", fontsize=8)
    ax2 = fig.add_subplot(122, projection="3d")
    _scatter3d(ax2, ref_scores, "0.7", label="environmental (ref)", s=5, alpha=0.4)
    _scatter3d(ax2, noise_scores, "crimson", label="reaction noise", s=6, alpha=0.7)
    ax2.set_title("(b) noise in reaction dynamics")
    ax2.legend(loc="upper right", fontsize=8)
    fig.suptitle("Fig 6: mutation & noise changes vs the environmental "
                 "dominant-mode curve")
    fig.tight_layout(); fig.savefig(fname, dpi=150); plt.close(fig)


def plot_fig6a(mut_scores, ref_scores, fname):
    """Fig 6(a) alone: mutation-induced changes vs environmental reference."""
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection="3d")
    _scatter3d(ax, ref_scores, "0.7", label="environmental (ref)", s=5, alpha=0.4)
    _scatter3d(ax, mut_scores, "crimson", label="mutation", s=6, alpha=0.7)
    ax.set_title("Fig 6(a): mutation changes vs the dominant-mode curve")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout(); fig.savefig(fname, dpi=150); plt.close(fig)


def plot_trend(trend_npz, fname):
    """PC1 variance & cross-environment correlation vs generation (Fig 3c analogue)."""
    d = np.load(trend_npz)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(d["gen"], d["pc1"], "o-", label="PC1")
    ax1.plot(d["gen"], d["pc2"], "s-", label="PC2", alpha=0.6)
    ax1.axhline(0.74, ls=":", c="k", label="paper PC1=74%")
    ax1.set_xlabel("generation"); ax1.set_ylabel("explained variance ratio")
    ax1.legend(); ax1.set_title("Dominant-mode emergence")
    ck = "abscorr" if "abscorr" in d else "corr"
    ax2.plot(d["gen"], d[ck], "o-", c="crimson")
    ax2.set_xlabel("generation")
    ax2.set_ylabel("mode alignment  |corr|")
    ax2.set_title("Fig 3(c) analogue")
    fig.tight_layout(); fig.savefig(fname, dpi=150); plt.close(fig)


def plot_kmc_growth_axis(env_pc1, env_g, mut_pc1, mut_g, noise, N_max, fname):
    """Fig-6 growth axis: dominant-mode coordinate (PC1) vs realized growth rate.

    Overlap (paper Eq. 15) => env, mutation and noise share one increasing curve.
    A growth-sign split => mutation/noise form a branch inverted vs environment.
    ``noise`` is an optional (pc1, growth) tuple.
    """
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(env_g, env_pc1, s=16, c="#1f77b4", alpha=0.7, label="environment")
    ax.scatter(mut_g, mut_pc1, s=16, c="#d62728", alpha=0.7, label="mutation")
    if noise is not None:
        npc1, ng = noise
        ax.scatter(ng, npc1, s=10, c="#2ca02c", alpha=0.4, label="reaction noise")
    ax.set_xlabel("realized growth rate  $\\mu$")
    ax.set_ylabel("dominant-mode coordinate (env-PC1)")
    ax.set_title(f"KMC Fig-6 growth axis  (N_max = {N_max:,})")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(fname, dpi=150); plt.close(fig)


def plot_history(history, fname):
    h = np.asarray(history)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(h[:, 0], h[:, 1], label="mean $\\mu$")
    ax.plot(h[:, 0], h[:, 2], label="max $\\mu$", ls="--")
    ax.set_xlabel("generation"); ax.set_ylabel("growth rate $\\mu$")
    ax.legend(); ax.set_title("Evolution of growth rate")
    fig.tight_layout(); fig.savefig(fname, dpi=150); plt.close(fig)
