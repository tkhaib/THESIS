"""Uniform and subscriber-proportional baseline allocators used as solver benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import Config


@dataclass
class BaselineResult:
    """Container for baseline-solver outputs.

    Attributes:
        X: Integer placement matrix returned by the solver.
        objective_value: Risk-adjusted objective value (always 0 for baselines).
        expected_return: ``E[R(X)]`` (always 0 for baselines; computed downstream).
        cvar: CVaR (always 0 for baselines).
        solve_time_seconds: Wall time spent in the solver.
        feasible: Whether targets were satisfied.
        n_total_placements: ``X.sum()``.
        total_cost: Total spend implied by ``X`` (RUB).
        metadata: Free-form solver metadata.
    """

    X: np.ndarray
    objective_value: float = 0.0
    expected_return: float = 0.0
    cvar: float = 0.0
    solve_time_seconds: float = 0.0
    feasible: bool = True
    n_total_placements: int = 0
    total_cost: float = 0.0
    metadata: dict = field(default_factory=dict)


def _budget_feasible_round(
    weights: np.ndarray,
    cost_per_post: np.ndarray,
    budget: float,
    n_products: int,
) -> np.ndarray:
    """Project a per-channel weight vector to an integer, budget-feasible matrix.

    Allocates a continuous total post count proportional to ``weights``,
    rounds with largest-remainder so the integer totals match, distributes
    each channel's posts across products as evenly as possible, then trims
    or pads single placements until total spend lies within
    ``budget + 1e-6``.

    Args:
        weights: Non-negative per-channel weights.
        cost_per_post: Per-channel cost per post (RUB).
        budget: Total budget (RUB).
        n_products: Number of product columns in the output matrix.

    Returns:
        Integer placement matrix of shape ``(n_channels, n_products)``
        satisfying the budget constraint.
    """
    n = weights.shape[0]
    if weights.sum() <= 0:
        weights = np.ones(n, dtype=float)
    w = weights / weights.sum()

    avg_cost = float((w * cost_per_post).sum())
    if avg_cost <= 0:
        return np.zeros((n, n_products), dtype=int)
    total_posts_cont = budget / avg_cost
    x_i_cont = total_posts_cont * w

    floors = np.floor(x_i_cont).astype(int)
    remainder = x_i_cont - floors
    n_extra = round(total_posts_cont - floors.sum())
    if n_extra > 0:
        extra_idx = np.argsort(-remainder)[:n_extra]
        floors[extra_idx] += 1
    x_i = floors

    X = np.zeros((n, n_products), dtype=int)
    for i in range(n):
        per_prod = x_i[i] / n_products
        per_prod_floor = int(per_prod)
        rem = x_i[i] - per_prod_floor * n_products
        X[i, :] = per_prod_floor
        X[i, :rem] += 1

    cost_total = float((cost_per_post[:, None] * X).sum())
    while cost_total > budget + 1e-6:
        i_drop = int(np.argmax(cost_per_post * X.sum(axis=1)))
        p_drop = int(np.argmax(X[i_drop, :]))
        if X[i_drop, p_drop] == 0:
            break
        X[i_drop, p_drop] -= 1
        cost_total -= float(cost_per_post[i_drop])

    order = np.argsort(-w)
    while True:
        added = False
        for i in order:
            c_i = float(cost_per_post[i])
            if c_i <= 0 or cost_total + c_i > budget + 1e-6:
                continue
            p = int(np.argmin(X[i, :]))
            X[i, p] += 1
            cost_total += c_i
            added = True
        if not added:
            break
    return X


def solve_uniform(
    channels: pd.DataFrame,
    products: pd.DataFrame,
    config: Config,
) -> BaselineResult:
    """Spread the budget uniformly across all channels and products.

    Allocates equal weight to every channel, then projects to integer
    placements that respect the budget constraint.

    Args:
        channels: Channel table.
        products: Product catalogue.
        config: Pipeline configuration; uses ``budget``.

    Returns:
        :class:`BaselineResult` with the integer placement matrix.
    """
    n = len(channels)
    m = len(products)
    cost = channels["cost_per_post"].to_numpy().astype(float)
    weights = np.ones(n, dtype=float)
    X = _budget_feasible_round(weights, cost, config.budget, m)
    total_cost = float((cost[:, None] * X).sum())
    return BaselineResult(
        X=X,
        n_total_placements=int(X.sum()),
        total_cost=total_cost,
    )


def solve_proportional(
    channels: pd.DataFrame,
    products: pd.DataFrame,
    config: Config,
) -> BaselineResult:
    """Spread the budget in proportion to channel subscriber counts.

    Args:
        channels: Channel table; uses ``subscribers`` and ``cost_per_post``.
        products: Product catalogue.
        config: Pipeline configuration; uses ``budget``.

    Returns:
        :class:`BaselineResult` with the integer placement matrix.
    """
    m = len(products)
    cost = channels["cost_per_post"].to_numpy().astype(float)
    weights = channels["subscribers"].to_numpy().astype(float)
    X = _budget_feasible_round(weights, cost, config.budget, m)
    total_cost = float((cost[:, None] * X).sum())
    return BaselineResult(
        X=X,
        n_total_placements=int(X.sum()),
        total_cost=total_cost,
    )
