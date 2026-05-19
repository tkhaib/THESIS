"""Property tests for the synthetic data generators."""

from __future__ import annotations

import numpy as np

from thesis.config import Config
from thesis.data.benchmarks import TOPICS
from thesis.data.synthetic import (
    compute_zip_params,
    generate_channels,
    generate_overlap,
    generate_products,
    ground_truth_alignment,
)


def test_channels_correct_size():
    """``generate_channels`` returns a frame with the expected length and columns."""
    df = generate_channels(50, seed=0)
    assert len(df) == 50
    assert set(df.columns) >= {
        "channel_id",
        "name",
        "topic",
        "subscribers",
        "engagement_rate",
        "views_per_post",
        "cost_per_post",
    }


def test_channels_cost_positive_and_reasonable():
    """All generated costs are positive and within a sensible range."""
    df = generate_channels(200, seed=42)
    assert (df["cost_per_post"] > 0).all()
    assert df["cost_per_post"].max() < 5_000_000
    assert df["cost_per_post"].min() >= 5000.0 * 0.5


def test_topic_counts_balanced():
    """Topic counts are balanced across the predefined topic set."""
    df = generate_channels(200, seed=0)
    counts = df["topic"].value_counts()
    assert sum(counts) == 200
    assert set(counts.index) == set(TOPICS)
    for t in TOPICS:
        assert counts[t] == 40


def test_overlap_audience_conserving():
    """The overlap matrix preserves absolute audience mass: ``O[i,j] s_i == O[j,i] s_j``."""
    df = generate_channels(30, seed=7)
    O = generate_overlap(df, seed=7)
    s = df["subscribers"].to_numpy().astype(float)
    assert O.shape == (30, 30)
    np.testing.assert_array_almost_equal(np.diag(O), 1.0)
    for i in range(30):
        for j in range(i + 1, 30):
            lhs = O[i, j] * s[i]
            rhs = O[j, i] * s[j]
            assert abs(lhs - rhs) <= 1e-6 * max(lhs, rhs, 1.0)


def test_overlap_in_range():
    """Every overlap entry lies in ``[0, 1]``."""
    df = generate_channels(20, seed=0)
    O = generate_overlap(df, seed=0)
    assert (O >= 0).all() and (O <= 1).all()


def test_products_table_shape():
    """``generate_products`` returns the expected five-row catalogue."""
    p = generate_products()
    assert len(p) == 5
    assert set(p.columns) >= {
        "product_id",
        "name",
        "description",
        "pi_baseline",
        "monthly_margin_rub",
        "annual_retention",
        "horizon_months",
    }


def test_zip_params_shapes_and_signs():
    """ZIP parameter dataframe has the expected shape and non-negative entries."""
    cfg = Config(n_channels=20)
    df = generate_channels(20, seed=0)
    p = generate_products()
    a = ground_truth_alignment()
    z = compute_zip_params(df, p, a, cfg)
    assert len(z) == 20 * 5
    assert (z["zeta"] >= 0).all() and (z["zeta"] <= 1).all()
    assert (z["lambda"] >= 0).all()
