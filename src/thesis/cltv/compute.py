"""Monthly-discounted CLTV computation under macro Monte Carlo paths."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config


def _macro_margin_multiplier(
    product_id: str,
    macro_t: np.ndarray,
) -> float:
    """Product-specific multiplier on the monthly margin in macro state ``macro_t``.

    Implements the per-product sensitivities to the key rate (``kappa``),
    unemployment (``u``) and house-price index (``h``) listed in
    Section 3.3 of the thesis manuscript. Defaults to ``1.0`` for products
    with no calibrated sensitivity.

    Args:
        product_id: Identifier of the product (e.g. ``"deposit"``).
        macro_t: Length-3 macro state ``(kappa, u, h)`` at month ``t``.

    Returns:
        Scalar multiplier applied to the baseline monthly margin.
    """
    kappa, u, h = float(macro_t[0]), float(macro_t[1]), float(macro_t[2])

    if product_id in ("deposit", "debit"):
        return float(np.exp(0.02 * (kappa - 16.0)))
    if product_id in ("credit_card", "consumer_loan"):
        return float(np.exp(-0.10 * (u - 3.0)))
    if product_id == "mortgage":
        return float(np.exp(0.015 * (kappa - 16.0)) * (h / 100.0) ** 0.4)
    return 1.0


def _macro_retention_multiplier(
    product_id: str,
    macro_t: np.ndarray,
) -> float:
    """Product-specific multiplier on the monthly retention in state ``macro_t``.

    Captures the credit-cycle channel: consumer loans and credit cards
    have their monthly retention rate scaled down by unemployment.
    Defaults to ``1.0`` for other products.

    Args:
        product_id: Identifier of the product.
        macro_t: Length-3 macro state ``(kappa, u, h)`` at month ``t``.

    Returns:
        Scalar multiplier applied to the baseline monthly retention rate.
    """
    u = float(macro_t[1])

    if product_id == "consumer_loan":
        return float(np.exp(-0.05 * (u - 3.0)))
    if product_id == "credit_card":
        return float(np.exp(-0.03 * (u - 3.0)))
    return 1.0


def compute_cltv_path(
    product: pd.Series,
    macro_path: np.ndarray,
    config: Config,
) -> float:
    """Compute the CLTV of a single product along a single macro path.

    Discounted sum of monthly margins weighted by survival probability.
    Margins and retention are modulated by macro-state multipliers (see
    Section 3.3 of the thesis manuscript).

    Args:
        product: Row of the product catalogue with fields ``product_id``,
            ``monthly_margin_rub``, ``annual_retention``, ``horizon_months``.
        macro_path: Macro trajectory of shape ``(T, 3)``. Padded by repeating
            the last row when shorter than ``product.horizon_months``.
        config: Pipeline configuration; uses ``monthly_discount_rate``.

    Returns:
        Scalar CLTV in RUB.
    """
    pid = product["product_id"]
    m_b = float(product["monthly_margin_rub"])
    r_a = float(product["annual_retention"])
    Tp = int(product["horizon_months"])

    r_b = r_a ** (1.0 / 12.0)
    d = config.monthly_discount_rate

    if macro_path.shape[0] < Tp:
        last = macro_path[-1:, :]
        pad = np.repeat(last, Tp - macro_path.shape[0], axis=0)
        macro_full = np.vstack([macro_path, pad])
    else:
        macro_full = macro_path[:Tp, :]

    cum_log_disc = 0.0
    log_surv = 0.0
    cltv = 0.0
    for t in range(Tp):
        macro_t = macro_full[t, :]
        margin_mult = _macro_margin_multiplier(pid, macro_t)
        margin_t = m_b * margin_mult
        pv_factor = np.exp(-cum_log_disc)
        surv_factor = np.exp(log_surv)
        cltv += surv_factor * margin_t * pv_factor

        cum_log_disc += np.log(1.0 + d)
        ret_mult = _macro_retention_multiplier(pid, macro_t)
        r_t = min(max(r_b * ret_mult, 0.0), 1.0)
        log_surv += np.log(max(r_t, 1e-12))

    return float(cltv)


def compute_cltv_montecarlo(
    products: pd.DataFrame,
    macro_paths: np.ndarray,
    config: Config,
) -> np.ndarray:
    """Compute CLTV for every (product, macro path) pair.

    Args:
        products: Product catalogue.
        macro_paths: Bundle of macro paths from
            :func:`thesis.data.macro.sample_macro_paths`.
        config: Pipeline configuration.

    Returns:
        Array of shape ``(n_products, n_paths)`` with CLTV values in RUB.
    """
    n_p = len(products)
    K = macro_paths.shape[0]
    out = np.empty((n_p, K), dtype=float)

    for ip in range(n_p):
        prod = products.iloc[ip]
        for k in range(K):
            out[ip, k] = compute_cltv_path(prod, macro_paths[k], config)
    return out
