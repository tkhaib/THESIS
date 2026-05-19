"""Sample-average primitives for the CVaR risk measure used inside every solver."""

from __future__ import annotations

import numpy as np


def cvar_saa(losses: np.ndarray, alpha: float) -> tuple[float, float]:
    """Sample-average approximation of CVaR and VaR for a loss vector.

    Uses the upper sample quantile (``method='higher'``) for VaR and
    averages losses at or above VaR for CVaR. Falls back to ``cvar = var``
    when the tail set is empty (e.g., a degenerate constant vector).

    Args:
        losses: One-dimensional array of loss values.
        alpha: Tail confidence level in ``(0, 1)``.

    Returns:
        ``(cvar, var)`` tuple.

    Raises:
        ValueError: If ``losses`` is empty.
    """
    losses = np.asarray(losses, dtype=float).ravel()
    if losses.size == 0:
        raise ValueError("losses must be non-empty")
    var = float(np.quantile(losses, alpha, method="higher"))
    tail = losses[losses >= var]
    cvar = var if tail.size == 0 else float(tail.mean())
    return cvar, var


def cvar_from_returns(returns: np.ndarray, alpha: float) -> tuple[float, float]:
    """Compute CVaR/VaR from a return vector by negating to losses.

    Args:
        returns: Per-path return values.
        alpha: Tail confidence level.

    Returns:
        ``(cvar, var)`` of losses.
    """
    return cvar_saa(-np.asarray(returns, dtype=float), alpha)


def expected_return_and_cvar(
    returns: np.ndarray,
    alpha: float,
) -> tuple[float, float, float]:
    """Compute ``(mean_return, cvar, var)`` from a per-path return vector.

    Args:
        returns: Per-path return values.
        alpha: Tail confidence level.

    Returns:
        ``(mean_return, cvar, var)`` tuple.
    """
    mean_r = float(np.mean(returns))
    cvar, var = cvar_from_returns(returns, alpha)
    return mean_r, cvar, var
