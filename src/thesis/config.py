"""Central pipeline configuration dataclass with the headline-case defaults."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Config:
    """Pipeline configuration (the central case from the thesis manuscript).

    Holds every dial of the experimental setup: synthetic-instance shape,
    conversion-model parameters, budget and risk preferences, solver
    backends, and output directories. Defaults reproduce the headline
    numbers in Chapter 6.

    Attributes:
        n_channels: Number of synthetic Telegram channels.
        n_products: Number of banking products in the catalogue.
        horizon_months: Macro-path horizon (months).
        gamma_engagement: Exponent on engagement rate in the return function.
        alpha_0: Intercept of the topic-alignment ZIP logit.
        alpha_1: Slope of the topic-alignment ZIP logit.
        budget: Advertising budget cap (RUB).
        risk_aversion: Coefficient on CVaR in the risk-adjusted objective.
        cvar_alpha: CVaR confidence level (e.g. 0.95).
        n_macro_scenarios: Number of Monte Carlo macro paths.
        n_min_per_product: Optional per-product acquisition floors.
        monthly_discount_rate: CLTV discount rate (per month).
        seed: Master RNG seed; child seeds are derived via ``child_seeds``.
        solver: Preferred CVXPY solver name ("ECOS", "SCS", "CLARABEL", ...).
        solver_max_iters: Maximum iterations for the convex inner solver.
        relaxation_local_search_max_swaps: Cap on swap-search iterations.
        relaxation_overlap_iterations: Outer fixed-point iterations on omega.
        greedy_max_iterations: Maximum greedy iterations.
        greedy_min_marginal_value: Absolute stopping threshold in RUB for the
            marginal contribution to J in Phase 1 of the greedy and relaxation-
            repair solvers. Values below this are treated as numerical noise:
            they fall below the precision of the expected-return estimate from
            a finite macro-path Monte Carlo. Phase 1 stops adding placements
            once no candidate exceeds this threshold; the per-product target
            repair phase then operates on a channel universe that has not been
            over-saturated by Phase 1.
        greedy_phase2_max_j_loss: Cumulative upper bound in RUB on the total
            reduction of J that the target-repair phase is allowed to absorb.
            Phase 1 stops when no placement has positive marginal J above
            ``greedy_min_marginal_value``. The target-repair phase then adds
            placements with negative marginal J to satisfy per-product
            targets, but accumulates the J loss in a running sum. When the
            running sum would exceed this budget by adding the next
            placement, the phase stops and declares infeasibility. The
            default 2_000_000 (RUB) is calibrated to allow full target
            repair at the headline budget on the synthetic dataset, while
            preventing runaway spending at large budgets.
        results_dir: Output directory root.
        figures_subdir: Figure subdirectory inside ``results_dir``.
    """

    n_channels: int = 200
    n_products: int = 5
    horizon_months: int = 12

    gamma_engagement: float = 0.7
    alpha_0: float = 0.0
    alpha_1: float = 5.0

    budget: float = 5_000_000.0
    risk_aversion: float = 1.0
    cvar_alpha: float = 0.95
    n_macro_scenarios: int = 200

    n_min_per_product: dict[str, int] | None = None

    monthly_discount_rate: float = 0.015

    seed: int = 42

    solver: str = "ECOS"
    solver_max_iters: int = 10_000
    relaxation_local_search_max_swaps: int = 1_000
    relaxation_overlap_iterations: int = 2

    greedy_max_iterations: int = 50_000
    greedy_min_marginal_value: float = 1000.0
    greedy_phase2_max_j_loss: float = 2_000_000.0

    results_dir: str = "results"
    figures_subdir: str = "figures"

    def child_seeds(self, n: int) -> list[int]:
        """Spawn ``n`` independent integer seeds derived from ``self.seed``.

        Uses ``numpy.random.SeedSequence.spawn`` so the children are
        statistically independent of each other and of ``self.seed`` itself.

        Args:
            n: Number of child seeds to generate.

        Returns:
            List of ``n`` ``int`` seeds suitable for
            ``numpy.random.default_rng``.
        """
        import numpy as np

        ss = np.random.SeedSequence(self.seed)
        return [int(child.generate_state(1)[0]) for child in ss.spawn(n)]
