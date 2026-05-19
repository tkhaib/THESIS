"""AR(1) macro-state sampler producing the (key_rate, unemployment, house_price_index) bundle."""

from __future__ import annotations

import numpy as np

from .benchmarks import MACRO_INIT, MACRO_PHI, MACRO_SIGMA

VARIABLES = ("key_rate", "unemployment", "house_price_index")


def sample_macro_paths(
    n_paths: int,
    horizon: int,
    seed: int,
) -> np.ndarray:
    """Sample ``n_paths`` macro factor trajectories under an AR(1) model.

    Each variable follows ``x_{t+1} = mu + phi * (x_t - mu) + sigma * eps``
    with truncation floors (key rate >= 0.5, unemployment >= 0.5, HPI >= 30).
    Initial values are deterministic (``MACRO_INIT``).

    Args:
        n_paths: Number of independent paths to draw.
        horizon: Length of each path (months).
        seed: RNG seed.

    Returns:
        Array of shape ``(n_paths, horizon, 3)`` with the third axis
        ordered ``(key_rate, unemployment, house_price_index)``.
    """
    rng = np.random.default_rng(seed)

    paths = np.zeros((n_paths, horizon, 3), dtype=float)
    for k, var in enumerate(VARIABLES):
        mu = MACRO_INIT[var]
        phi = MACRO_PHI[var]
        sigma = MACRO_SIGMA[var]
        x = np.full(n_paths, mu, dtype=float)
        paths[:, 0, k] = x
        for t in range(1, horizon):
            innov = rng.normal(0.0, sigma, size=n_paths)
            x = mu + phi * (x - mu) + innov
            if var == "key_rate" or var == "unemployment":
                x = np.maximum(x, 0.5)
            elif var == "house_price_index":
                x = np.maximum(x, 30.0)
            paths[:, t, k] = x
    return paths
