"""Central configuration for the Furusawa-Kaneko dominant-mode reproduction.

Single source of truth for all model and run parameters. All values that are
stated in the 2018 paper (k, m, rho, D, n, L, m_mut) are fixed here; the
stochastic division threshold N_max is a calibrated parameter (unpublished for
k=1000).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # --- Model constants (from PRE 97, 042410) ---
    k: int = 1000          # total number of chemical species
    m: int = 10            # number of nutrients (== number of transporters)
    rho: float = 0.075     # connection rate (reaction density)
    D: float = 0.001       # transport constant

    # --- Evolution (from the paper) ---
    n_parents: int = 1000  # parents selected each generation (n)
    L: int = 50            # mutants per parent
    m_mut: float = 1e-3    # mutation rate per reaction per generation
    n_gen: int = 150       # generations

    # --- Fig 6(a) mutation fraction ---
    fig6a_mut_frac: float = 0.005   # replace 0.5% of reaction paths

    # --- ODE integration ---
    dt: float = 1.0                 # Euler step (relaxation is slow; tuned in M1)
    max_steps: int = 200_000        # cap on integration steps
    conv_tol: float = 1e-9          # ||dx||_inf / dt threshold for "fixed point"
    conv_check_every: int = 2_000   # steps between convergence checks
    x_floor: float = 1e-30          # floor before taking logs / divisions

    # --- Stochastic (Fig 6(b)) ---
    N_max: int = 100_000            # division threshold (calibrated free parameter)

    # --- RNG ---
    seed: int = 0

    # --- Derived ---
    @property
    def n_reactions(self) -> int:
        return round(self.rho * self.k * self.k)      # exactly 75000

    @property
    def n_mut_evo(self) -> int:
        return round(self.m_mut * self.rho * self.k * self.k)  # 75

    @property
    def n_mut_fig6a(self) -> int:
        return round(self.fig6a_mut_frac * self.rho * self.k * self.k)  # 375

    @property
    def nutrient_idx(self) -> range:
        return range(0, self.m)                       # species 0..m-1

    @property
    def transporter_idx(self) -> range:
        return range(self.m, 2 * self.m)              # species m..2m-1

    @property
    def catalyst_lo(self) -> int:
        return 2 * self.m                             # first catalyst species

    @property
    def n_catalysts(self) -> int:
        return self.k - 2 * self.m                    # 980


DEFAULT = Config()
