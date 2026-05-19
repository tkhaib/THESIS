"""Return function R(X) plus per-path and expected variants used by every solver."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config


def effective_reach(x_i: float, eta_i: float, s_i: float) -> float:
    """Effective reach on a single channel after ``x_i`` posts.

    Implements ``s_i * (1 - (1 - eta_i) ** x_i)``, the geometric saturation
    formula from Section 3 of the thesis manuscript.

    Args:
        x_i: Number of posts on channel ``i`` (real-valued allowed).
        eta_i: Engagement rate of channel ``i`` in ``(0, 1]``.
        s_i: Subscriber count of channel ``i``.

    Returns:
        Expected number of unique subscribers reached. Zero when
        ``x_i <= 0``.
    """
    if x_i <= 0:
        return 0.0
    return float(s_i * (1.0 - (1.0 - eta_i) ** x_i))


def saturation_discount(x_i: float, eta_i: float) -> float:
    """Per-post saturation discount factor.

    Equal to ``(1 - (1 - eta_i)^x_i) / (x_i * eta_i)``. Approaches 1 for
    small ``x_i`` and decays as posts accumulate.

    Args:
        x_i: Number of posts on the channel.
        eta_i: Engagement rate.

    Returns:
        Saturation-discount factor in ``(0, 1]``.
    """
    if x_i <= 0:
        return 1.0
    if eta_i <= 0:
        return 0.0
    return float((1.0 - (1.0 - eta_i) ** x_i) / (x_i * eta_i))


def overlap_correction(
    x: np.ndarray,
    O: np.ndarray,
    eta: np.ndarray,
    s: np.ndarray,
) -> np.ndarray:
    """Overlap-deflation factors ``omega_j`` for each channel.

    Subtracts subscriber mass already reached via other channels (weighted
    by the off-diagonal overlap matrix) from each channel's available
    audience.

    Args:
        x: Per-channel total post counts, shape ``(n,)``.
        O: Square ``(n, n)`` overlap matrix; diagonals are ignored.
        eta: Per-channel engagement rates.
        s: Per-channel subscriber counts.

    Returns:
        Vector of ``omega`` values in ``[0, 1]``, shape ``(n,)``.
    """
    safe_eta = np.clip(eta, 1e-9, 1.0)
    E = s * (1.0 - np.power(np.clip(1.0 - safe_eta, 1e-12, 1.0), x))
    O_off = O.copy()
    np.fill_diagonal(O_off, 0.0)
    ext = O_off @ E
    omega = np.clip(1.0 - ext / np.maximum(s, 1.0), 0.0, 1.0)
    return omega


def expected_acquisitions_total(
    X: np.ndarray,
    channels: pd.DataFrame,
    products: pd.DataFrame,
    zip_params: pd.DataFrame,
    overlap_matrix: np.ndarray,
    config: Config,
) -> np.ndarray:
    """Expected acquisitions per product under strategy ``X``.

    Implements the deterministic conditional expectation of the ZIP-Poisson
    return function (Section 3.2). Returns one number per product.

    Args:
        X: Integer placement matrix, shape ``(n_channels, n_products)``.
        channels: Channel table.
        products: Product catalogue.
        zip_params: ZIP parameter table indexed by ``(channel_id, product_id)``.
        overlap_matrix: Overlap matrix.
        config: Pipeline configuration.

    Returns:
        Array of shape ``(n_products,)`` with expected acquisitions per
        product.
    """
    eta = channels["engagement_rate"].to_numpy()
    s = channels["subscribers"].to_numpy().astype(float)
    v = channels["views_per_post"].to_numpy().astype(float)

    pi = products["pi_baseline"].to_numpy().astype(float)
    pids = list(products["product_id"])

    zeta = _zeta_matrix(zip_params, channels, pids)

    x_i = X.sum(axis=1)
    omega = overlap_correction(x_i, overlap_matrix, eta, s)

    safe_eta = np.clip(eta, 1e-9, 1.0)
    psi = np.where(
        x_i > 0,
        (1.0 - np.power(np.clip(1.0 - safe_eta, 1e-12, 1.0), x_i)) / np.maximum(x_i * eta, 1e-9),
        1.0,
    )

    g_eta = np.power(eta, config.gamma_engagement)
    chan_factor = v * g_eta * psi * omega
    weighted = (1.0 - zeta) * X * chan_factor[:, None]
    expected_per_product = pi * weighted.sum(axis=0)
    return expected_per_product


def return_under_path(
    X: np.ndarray,
    channels: pd.DataFrame,
    products: pd.DataFrame,
    zip_params: pd.DataFrame,
    overlap_matrix: np.ndarray,
    cltv_per_path: np.ndarray,
    config: Config,
) -> float:
    """Profit on a single macro path: revenue ``q · CLTV(path) - cost``.

    Args:
        X: Integer placement matrix.
        channels: Channel table.
        products: Product catalogue.
        zip_params: ZIP parameter table.
        overlap_matrix: Overlap matrix.
        cltv_per_path: Per-product CLTV vector for one macro path.
        config: Pipeline configuration.

    Returns:
        Net profit (RUB) under the given path.
    """
    expected_acq = expected_acquisitions_total(
        X, channels, products, zip_params, overlap_matrix, config
    )
    cost = (channels["cost_per_post"].to_numpy()[:, None] * X).sum()
    revenue = float((expected_acq * cltv_per_path).sum())
    return revenue - float(cost)


def expected_return(
    X: np.ndarray,
    channels: pd.DataFrame,
    products: pd.DataFrame,
    zip_params: pd.DataFrame,
    overlap_matrix: np.ndarray,
    cltv_montecarlo: np.ndarray,
    config: Config,
) -> float:
    """Expected return ``E[R(X)]`` averaged over the macro path bundle.

    Args:
        X: Integer placement matrix.
        channels: Channel table.
        products: Product catalogue.
        zip_params: ZIP parameter table.
        overlap_matrix: Overlap matrix.
        cltv_montecarlo: Per-product, per-path CLTV array, shape
            ``(n_products, K)``.
        config: Pipeline configuration.

    Returns:
        Mean profit across the ``K`` macro paths (RUB).
    """
    expected_acq = expected_acquisitions_total(
        X, channels, products, zip_params, overlap_matrix, config
    )
    cost = (channels["cost_per_post"].to_numpy()[:, None] * X).sum()
    cltv_mean = cltv_montecarlo.mean(axis=1)
    revenue = float((expected_acq * cltv_mean).sum())
    return revenue - float(cost)


def per_path_returns(
    X: np.ndarray,
    channels: pd.DataFrame,
    products: pd.DataFrame,
    zip_params: pd.DataFrame,
    overlap_matrix: np.ndarray,
    cltv_montecarlo: np.ndarray,
    config: Config,
) -> np.ndarray:
    """Per-macro-path profit vector for SAA / CVaR computations.

    Args:
        X: Integer placement matrix.
        channels: Channel table.
        products: Product catalogue.
        zip_params: ZIP parameter table.
        overlap_matrix: Overlap matrix.
        cltv_montecarlo: ``(n_products, K)`` CLTV array.
        config: Pipeline configuration.

    Returns:
        Array of length ``K`` with per-path profits (RUB).
    """
    expected_acq = expected_acquisitions_total(
        X, channels, products, zip_params, overlap_matrix, config
    )
    cost = (channels["cost_per_post"].to_numpy()[:, None] * X).sum()
    revenues = expected_acq @ cltv_montecarlo
    return revenues - float(cost)


def _zeta_matrix(
    zip_params: pd.DataFrame,
    channels: pd.DataFrame,
    pids: list[str],
) -> np.ndarray:
    """Pivot the long-format ``zeta`` column to a ``(n_channels, n_products)`` matrix.

    Args:
        zip_params: ZIP parameter table indexed by
            ``(channel_id, product_id)``.
        channels: Channel table; ``channel_id`` order is preserved.
        pids: Ordered list of product ids.

    Returns:
        Matrix ``Z`` with ``Z[i, j]`` the structural-zero probability for
        channel ``channels.channel_id[i]`` on product ``pids[j]``.
    """
    cid_order = channels["channel_id"].to_numpy()
    n = len(cid_order)
    m = len(pids)
    Z = np.zeros((n, m), dtype=float)
    for j, pid in enumerate(pids):
        sub = zip_params.xs(pid, level="product_id")["zeta"]
        z = sub.reindex(cid_order).to_numpy()
        Z[:, j] = z
    return Z


def lambda_matrix(
    zip_params: pd.DataFrame,
    channels: pd.DataFrame,
    pids: list[str],
) -> np.ndarray:
    """Pivot the long-format ``lambda`` column to a ``(n_channels, n_products)`` matrix.

    Args:
        zip_params: ZIP parameter table indexed by
            ``(channel_id, product_id)``.
        channels: Channel table; ``channel_id`` order is preserved.
        pids: Ordered list of product ids.

    Returns:
        Matrix ``L`` with ``L[i, j]`` the Poisson intensity for channel
        ``channels.channel_id[i]`` on product ``pids[j]``.
    """
    cid_order = channels["channel_id"].to_numpy()
    n = len(cid_order)
    m = len(pids)
    L = np.zeros((n, m), dtype=float)
    for j, pid in enumerate(pids):
        sub = zip_params.xs(pid, level="product_id")["lambda"]
        L[:, j] = sub.reindex(cid_order).to_numpy()
    return L
