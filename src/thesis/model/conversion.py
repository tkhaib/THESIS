"""ZIP-Poisson conversion-model primitives used by the return function and tests."""

from __future__ import annotations

from math import exp, lgamma, log

import numpy as np


def expected_acquisitions_per_post(
    channel: dict | object,
    product: dict | object,
    zeta: float,
    lambda_: float,
) -> float:
    """Expected acquisitions per post under the ZIP conversion model.

    Closed form ``(1 - zeta) * lambda`` for the zero-inflated Poisson
    distribution. The ``channel`` and ``product`` arguments are accepted
    for caller symmetry and are not used in the formula.

    Args:
        channel: Channel record (unused).
        product: Product record (unused).
        zeta: Structural-zero probability in ``[0, 1)``.
        lambda_: Poisson intensity, must be non-negative.

    Returns:
        Mean acquisitions per post.
    """
    return float((1.0 - float(zeta)) * float(lambda_))


def zip_pmf(k: int, zeta: float, lambda_: float) -> float:
    """Probability mass of a zero-inflated Poisson at ``k``.

    Args:
        k: Non-negative integer count.
        zeta: Structural-zero probability in ``[0, 1)``.
        lambda_: Poisson intensity, must be non-negative.

    Returns:
        ``P(K = k)`` under the ZIP distribution. Returns ``0`` for
        ``k < 0``.
    """
    if k < 0:
        return 0.0
    if k == 0:
        return float(zeta + (1.0 - zeta) * np.exp(-lambda_))
    log_p = log(1.0 - zeta) + k * log(lambda_) - lambda_ - lgamma(k + 1)
    return float(exp(log_p))


def zip_pmf_vec(k_max: int, zeta: float, lambda_: float) -> np.ndarray:
    """Tabulate the ZIP probability mass for ``k = 0, ..., k_max``.

    Args:
        k_max: Largest count to evaluate (inclusive).
        zeta: Structural-zero probability in ``[0, 1)``.
        lambda_: Poisson intensity, must be non-negative.

    Returns:
        Float array of length ``k_max + 1`` with entry ``i`` equal to
        :func:`zip_pmf` at ``k = i``.
    """
    out = np.zeros(k_max + 1, dtype=float)
    out[0] = zip_pmf(0, zeta, lambda_)
    for k in range(1, k_max + 1):
        out[k] = zip_pmf(k, zeta, lambda_)
    return out


def zip_variance(zeta: float, lambda_: float) -> float:
    """Variance of a zero-inflated Poisson distribution.

    Closed form ``(1 - zeta) * lambda * (1 + zeta * lambda)``.

    Args:
        zeta: Structural-zero probability in ``[0, 1)``.
        lambda_: Poisson intensity, must be non-negative.

    Returns:
        Variance of the ZIP distribution.
    """
    return float((1.0 - zeta) * lambda_ * (1.0 + zeta * lambda_))
