"""Strategy-evaluation metrics: expected return, CVaR, concentration, bootstrap CIs."""

from __future__ import annotations

from typing import TypedDict

import numpy as np
import pandas as pd

from ..config import Config
from ..model.return_function import (
    expected_acquisitions_total,
    per_path_returns,
)
from ..optimisation.saa import expected_return_and_cvar


class EvaluateStrategyResult(TypedDict):
    """Schema returned by :func:`evaluate_strategy`.

    Attributes:
        expected_return: Mean per-path return :math:`\\mathbb{E}[R(\\mathbf{X})]`
            (RUB).
        cvar: Conditional Value-at-Risk of losses at level
            ``config.cvar_alpha`` (RUB).
        var: Value-at-Risk of losses at level ``config.cvar_alpha`` (RUB).
        risk_adjusted_value: ``E[R] - risk_aversion * CVaR`` (RUB).
        total_cost: Total advertising spend implied by ``X`` (RUB).
        n_total_placements: Total number of placements ``sum(X)``.
        acquisitions_by_product: Map ``product_id -> expected acquisitions``.
        targets_met: Whether all per-product target floors are met.
        concentration_top1: Share of placements on the busiest channel.
        concentration_top10: Share of placements on the top-10 channels.
        herfindahl: Herfindahl index of per-channel placement shares.
    """

    expected_return: float
    cvar: float
    var: float
    risk_adjusted_value: float
    total_cost: float
    n_total_placements: int
    acquisitions_by_product: dict[str, float]
    targets_met: bool
    concentration_top1: float
    concentration_top10: float
    herfindahl: float


def bootstrap_ci(
    values: np.ndarray,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int | None = None,
) -> tuple[float, float]:
    """Compute a percentile bootstrap CI for the mean of ``values``.

    Args:
        values: One-dimensional array of sample values.
        n_resamples: Number of bootstrap resamples (default 1000).
        alpha: Two-sided significance level (default 0.05 -> 95% CI).
        seed: Optional RNG seed for reproducibility. When ``None``, uses a
            fresh default RNG.

    Returns:
        ``(ci_low, ci_high)`` covering :math:`1 - \\alpha` of the bootstrap
        distribution of the sample mean. Returns ``(nan, nan)`` if ``values``
        is empty.
    """
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(int(n_resamples), arr.size))
    means = arr[idx].mean(axis=1)
    low = float(np.quantile(means, alpha / 2.0))
    high = float(np.quantile(means, 1.0 - alpha / 2.0))
    return low, high


def evaluate_strategy(
    X: np.ndarray,
    channels: pd.DataFrame,
    products: pd.DataFrame,
    zip_params: pd.DataFrame,
    overlap_matrix: np.ndarray,
    cltv_montecarlo: np.ndarray,
    config: Config,
    targets: dict[str, int] | None = None,
) -> EvaluateStrategyResult:
    """Compute headline metrics for a placement strategy ``X``.

    See Section 3 of the thesis manuscript for the underlying objective and
    risk measure definitions.

    Args:
        X: Integer placement matrix with shape ``(n_channels, n_products)``.
        channels: Channel table with columns ``cost_per_post``,
            ``engagement_rate``, ``subscribers``, ``views_per_post``.
        products: Product catalogue with one row per product.
        zip_params: ZIP conversion parameters indexed by
            ``(channel_id, product_id)``.
        overlap_matrix: Square matrix of subscriber overlap shares.
        cltv_montecarlo: Per-product, per-macro-path CLTV draws.
        config: Pipeline configuration controlling ``cvar_alpha`` and
            ``risk_aversion``.
        targets: Optional ``product_id -> minimum acquisitions`` floors.

    Returns:
        Dict matching :class:`EvaluateStrategyResult`.
    """
    n_total = int(X.sum())
    cost = float((channels["cost_per_post"].to_numpy()[:, None] * X).sum())

    acq = expected_acquisitions_total(X, channels, products, zip_params, overlap_matrix, config)
    per_path = per_path_returns(
        X, channels, products, zip_params, overlap_matrix, cltv_montecarlo, config
    )
    er, cvar, var = expected_return_and_cvar(per_path, config.cvar_alpha)
    J = er - config.risk_aversion * cvar

    pids = list(products["product_id"])
    acq_dict = {pid: float(acq[i]) for i, pid in enumerate(pids)}

    if targets is not None:
        targets_met = all(
            acq_dict.get(pid, 0.0) >= float(targets.get(pid, 0)) - 1e-6 for pid in pids
        )
    else:
        targets_met = True

    chan_loads = X.sum(axis=1)
    if n_total > 0:
        shares = chan_loads / n_total
        sorted_shares = np.sort(shares)[::-1]
        top1 = float(sorted_shares[0])
        top10 = float(sorted_shares[: min(10, len(sorted_shares))].sum())
        herfindahl = float((shares**2).sum())
    else:
        top1 = 0.0
        top10 = 0.0
        herfindahl = 0.0

    return {
        "expected_return": float(er),
        "cvar": float(cvar),
        "var": float(var),
        "risk_adjusted_value": float(J),
        "total_cost": cost,
        "n_total_placements": n_total,
        "acquisitions_by_product": acq_dict,
        "targets_met": bool(targets_met),
        "concentration_top1": top1,
        "concentration_top10": top10,
        "herfindahl": herfindahl,
    }
