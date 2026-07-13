"""Environmental stress vectors for the analysis (Fig 2/3/4).

Original condition: s0 = (1/m, ..., 1/m). A stressed environment mixes in a
random nutrient vector E (Dirichlet on the simplex):

    s^(eps,E) = (1 - eps) * s0 + eps * E,   sum_j E_j = 1,   eps in (0, 1].
"""
from __future__ import annotations

import numpy as np

from config import Config


def original_s(cfg: Config) -> np.ndarray:
    return np.full(cfg.m, 1.0 / cfg.m)


def sample_stress(n_samples: int, cfg: Config, rng: np.random.Generator,
                  eps_min: float = 0.02, eps_max: float = 1.0
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Return (s, eps): s is (n_samples, m) stressed nutrient vectors, eps (n,)."""
    s0 = original_s(cfg)
    E = rng.dirichlet(np.ones(cfg.m), size=n_samples)          # (n, m)
    eps = rng.uniform(eps_min, eps_max, size=n_samples)        # (n,)
    s = (1.0 - eps)[:, None] * s0[None, :] + eps[:, None] * E
    return s, eps


def sample_grid(n_E: int, eps_values, cfg: Config, rng: np.random.Generator
                ) -> tuple[np.ndarray, np.ndarray]:
    """n_E random E vectors x a grid of eps values (matches 'various E and eps').

    Returns (s, eps) flattened over the n_E x len(eps_values) grid.
    """
    s0 = original_s(cfg)
    E = rng.dirichlet(np.ones(cfg.m), size=n_E)                # (n_E, m)
    eps_values = np.asarray(eps_values, dtype=float)
    s_list, eps_list = [], []
    for e in eps_values:
        s_list.append((1.0 - e) * s0[None, :] + e * E)
        eps_list.append(np.full(n_E, e))
    return np.concatenate(s_list), np.concatenate(eps_list)
