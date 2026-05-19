"""Synthetic-instance generator: channels, alignment, ZIP parameters, overlap, targets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from .benchmarks import (
    GROUND_TRUTH_ALIGNMENT,
    PRICING_A,
    PRICING_B,
    PRICING_NOISE_SIGMA,
    PRICING_NOISE_TRUNC,
    PRICING_VIEWS_EXPONENT,
    PRODUCT_CATALOGUE,
    PRODUCT_IDS,
    TOPICS,
)


def generate_channels(n: int, seed: int) -> pd.DataFrame:
    """Generate a synthetic table of ``n`` Telegram channels.

    Each channel gets a topic, subscriber count, engagement rate, derived
    views-per-post, and a noisy market price. See Section 5 of the thesis
    manuscript for the calibration of the size and pricing distributions.

    Args:
        n: Number of channels to generate.
        seed: RNG seed for reproducibility.

    Returns:
        DataFrame with one row per channel and columns
        ``channel_id, name, topic, subscribers, engagement_rate,
        views_per_post, cost_per_post, description``.
    """
    rng = np.random.default_rng(seed)

    base, rem = divmod(n, len(TOPICS))
    topic_counts = [base + (1 if i < rem else 0) for i in range(len(TOPICS))]
    topic_array = np.repeat(TOPICS, topic_counts)
    perm = rng.permutation(n)
    topic_array = topic_array[perm]

    log_subs = rng.normal(loc=10.5, scale=1.0, size=n)
    subscribers = np.clip(np.exp(log_subs), 5_000, 1_000_000).astype(int)

    eta_raw = rng.beta(2.0, 8.0, size=n)
    engagement_rate = np.clip(0.75 * eta_raw, 0.01, 0.5)

    views_per_post = (subscribers * engagement_rate).astype(int)

    eps = rng.normal(0.0, PRICING_NOISE_SIGMA, size=n)
    eps = np.clip(eps, -PRICING_NOISE_TRUNC, PRICING_NOISE_TRUNC)
    cost_per_post = PRICING_A + PRICING_B * np.power(views_per_post, PRICING_VIEWS_EXPONENT) * (
        1.0 + eps
    )
    cost_per_post = np.maximum(cost_per_post, PRICING_A)

    channel_id = np.arange(n, dtype=int)
    name = [f"synth_chan_{i:04d}" for i in range(n)]
    description = [_channel_description(name[i], str(topic_array[i])) for i in range(n)]

    return pd.DataFrame(
        {
            "channel_id": channel_id,
            "name": name,
            "topic": topic_array,
            "subscribers": subscribers,
            "engagement_rate": engagement_rate,
            "views_per_post": views_per_post,
            "cost_per_post": cost_per_post,
            "description": description,
        }
    )


def _channel_description(name: str, topic: str) -> str:
    """Return a short natural-language description for a synthetic channel.

    Used downstream to feed sentence-embedding-based alignment estimators
    with realistic text.

    Args:
        name: Channel name (used verbatim in the prefix).
        topic: One of the topics in :data:`TOPICS`.

    Returns:
        A two-sentence English description of the channel.
    """
    topic_blurbs = {
        "personal_finance": (
            "Practical advice on personal finance, household budgeting, "
            "savings strategies, and consumer banking products. Covers debit "
            "and credit cards, deposits, and how to manage debt."
        ),
        "business_news": (
            "Business and economic news, markets, corporate earnings, central "
            "bank policy, and macroeconomic commentary."
        ),
        "investing": (
            "Investing, brokerage accounts, equities, bonds, mutual funds, "
            "macroeconomic outlook, and long-term wealth management."
        ),
        "lifestyle": (
            "Lifestyle, travel, fashion, entertainment, and consumer "
            "recommendations. Light coverage of credit cards and rewards."
        ),
        "gaming": (
            "Video games, esports, hardware reviews, and gaming community "
            "news. Targeted at younger demographics."
        ),
    }
    return f"Channel {name} on the topic of {topic}. {topic_blurbs[topic]}"


def generate_products() -> pd.DataFrame:
    """Return the fixed product catalogue as a DataFrame.

    Returns:
        DataFrame with columns ``product_id, name, description, pi_baseline,
        monthly_margin_rub, annual_retention, horizon_months``.
    """
    return pd.DataFrame(PRODUCT_CATALOGUE)


def ground_truth_alignment() -> pd.DataFrame:
    """Return the ground-truth topic-product alignment matrix.

    Returns:
        DataFrame indexed by topic, columns are product ids, values in
        ``[-1, 1]`` capturing audience-product affinity.
    """
    rows = []
    for topic in TOPICS:
        rows.append({"topic": topic, **GROUND_TRUTH_ALIGNMENT[topic]})
    return pd.DataFrame(rows).set_index("topic")[PRODUCT_IDS]


def compute_zip_params(
    channels: pd.DataFrame,
    products: pd.DataFrame,
    alignment: pd.DataFrame,
    config: Config,
) -> pd.DataFrame:
    """Compute ZIP-conversion ``(zeta, lambda)`` parameters per (channel, product).

    Implements the conversion model of Section 3.2: ``zeta`` is the
    structural-zero probability driven by topic alignment via a logit, and
    ``lambda`` is the Poisson intensity scaled by views and engagement.

    Args:
        channels: Channel table from :func:`generate_channels`.
        products: Product catalogue.
        alignment: Topic-product alignment matrix.
        config: Pipeline configuration; ``alpha_0``, ``alpha_1`` and
            ``gamma_engagement`` enter the formula.

    Returns:
        DataFrame indexed by ``(channel_id, product_id)`` with columns
        ``zeta`` and ``lambda``.
    """
    eta = channels["engagement_rate"].to_numpy()
    v = channels["views_per_post"].to_numpy()
    topics = channels["topic"].to_numpy()
    chan_ids = channels["channel_id"].to_numpy()

    alpha_0 = config.alpha_0
    alpha_1 = config.alpha_1
    gamma = config.gamma_engagement

    rows = []
    g_eta = np.power(eta, gamma)

    for _, prod in products.iterrows():
        pid = prod["product_id"]
        pi_p = prod["pi_baseline"]
        a_vec = np.array([alignment.loc[t, pid] for t in topics], dtype=float)
        zeta = _sigmoid(alpha_0 - alpha_1 * a_vec)
        lam = pi_p * v * g_eta
        for cid, z, l in zip(chan_ids, zeta, lam, strict=False):
            rows.append(
                {
                    "channel_id": int(cid),
                    "product_id": pid,
                    "zeta": float(z),
                    "lambda": float(l),
                }
            )

    return pd.DataFrame(rows).set_index(["channel_id", "product_id"])


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Logistic sigmoid applied elementwise.

    Args:
        z: Input array.

    Returns:
        Array of the same shape with values in ``(0, 1)``.
    """
    return 1.0 / (1.0 + np.exp(-z))


def generate_overlap(channels: pd.DataFrame, seed: int) -> np.ndarray:
    """Generate a subscriber-overlap matrix consistent with channel sizes.

    Off-diagonals are drawn from topic-conditional Beta distributions, then
    rescaled so the absolute overlap mass is symmetric: ``O[i,j] * s_i ==
    O[j,i] * s_j``. Diagonals are set to 1.

    Args:
        channels: Channel table; uses ``topic`` and ``subscribers``.
        seed: RNG seed.

    Returns:
        Square ``(n, n)`` overlap matrix in ``[0, 1]``.
    """
    rng = np.random.default_rng(seed)
    n = len(channels)
    topics = channels["topic"].to_numpy()
    s = channels["subscribers"].to_numpy().astype(float)

    O = np.zeros((n, n), dtype=float)
    for i in range(n):
        O[i, i] = 1.0
        for j in range(i + 1, n):
            draw = rng.beta(2.0, 6.0) if topics[i] == topics[j] else rng.beta(1.0, 20.0)
            O[i, j] = draw

    for i in range(n):
        for j in range(i + 1, n):
            mass = O[i, j] * s[i]
            o_ji = mass / s[j]
            if o_ji > 1.0:
                o_ji = 1.0
                O[i, j] = o_ji * s[j] / s[i]
            O[j, i] = o_ji

    np.fill_diagonal(O, 1.0)
    O = np.clip(O, 0.0, 1.0)
    return O


def generate_instance(
    config: Config,
    targets: dict[str, int] | None = None,
) -> dict[str, object]:
    """Build a complete synthetic instance: channels, products, overlap, targets.

    Args:
        config: Pipeline configuration; ``n_channels``, ``budget`` and
            ``seed`` are honoured.
        targets: Optional pre-specified per-product target floors. If
            ``None``, defaults are scaled from
            :data:`benchmarks.DEFAULT_TARGETS` by ``budget /
            REFERENCE_BUDGET``.

    Returns:
        Dict with keys ``channels`` (DataFrame), ``products`` (DataFrame),
        ``alignment`` (DataFrame), ``zip_params`` (DataFrame),
        ``overlap`` (ndarray), ``targets`` (``dict[str, int]``).
    """
    seeds = config.child_seeds(3)
    channels = generate_channels(config.n_channels, seed=seeds[0])
    products = generate_products()
    alignment = ground_truth_alignment()
    zip_params = compute_zip_params(channels, products, alignment, config)
    overlap = generate_overlap(channels, seed=seeds[1])

    if targets is None:
        if config.n_min_per_product is not None:
            targets = dict(config.n_min_per_product)
        else:
            from .benchmarks import DEFAULT_TARGETS, REFERENCE_BUDGET

            scale = config.budget / REFERENCE_BUDGET
            targets = {k: max(0, round(v * scale)) for k, v in DEFAULT_TARGETS.items()}

    return {
        "channels": channels,
        "products": products,
        "alignment": alignment,
        "zip_params": zip_params,
        "overlap": overlap,
        "targets": targets,
    }
