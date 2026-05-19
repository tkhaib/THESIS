"""Property and Monte Carlo tests for the CLTV computation."""

from __future__ import annotations

import numpy as np

from thesis.cltv.compute import compute_cltv_montecarlo, compute_cltv_path
from thesis.config import Config
from thesis.data.macro import sample_macro_paths
from thesis.data.synthetic import generate_products


def test_cltv_positive():
    """CLTV is strictly positive for every product on a sample macro path."""
    cfg = Config()
    p = generate_products()
    macro = sample_macro_paths(1, 60, seed=1)[0]
    for _, prod in p.iterrows():
        v = compute_cltv_path(prod, macro, cfg)
        assert v > 0, f"CLTV is non-positive for {prod['product_id']}"


def test_cltv_decreases_with_discount_rate():
    """Raising the monthly discount rate strictly lowers CLTV."""
    p = generate_products().iloc[0]
    macro = sample_macro_paths(1, 60, seed=1)[0]
    v_low = compute_cltv_path(p, macro, Config(monthly_discount_rate=0.005))
    v_high = compute_cltv_path(p, macro, Config(monthly_discount_rate=0.05))
    assert v_low > v_high


def test_cltv_increases_with_retention():
    """Raising the annual retention rate strictly raises CLTV."""
    p = generate_products().iloc[0].copy()
    macro = sample_macro_paths(1, 60, seed=1)[0]
    cfg = Config()
    p_low = p.copy()
    p_low["annual_retention"] = 0.5
    p_high = p.copy()
    p_high["annual_retention"] = 0.95
    v_low = compute_cltv_path(p_low, macro, cfg)
    v_high = compute_cltv_path(p_high, macro, cfg)
    assert v_high > v_low


def test_montecarlo_converges_across_seeds():
    """Monte Carlo CLTV means stay within 20 % across three independent macro seeds."""
    p = generate_products()
    cfg = Config(n_macro_scenarios=200)
    means = []
    for seed in (1, 2, 3):
        macro = sample_macro_paths(200, 60, seed=seed)
        cltv = compute_cltv_montecarlo(p, macro, cfg)
        means.append(cltv.mean(axis=1))
    means = np.stack(means)
    rel_spread = (means.max(axis=0) - means.min(axis=0)) / means.mean(axis=0)
    assert (rel_spread < 0.20).all(), f"MC means spread too wide: {rel_spread}"


def test_compute_cltv_montecarlo_shape():
    """``compute_cltv_montecarlo`` returns the expected ``(n_products, n_paths)`` shape."""
    p = generate_products()
    cfg = Config(n_macro_scenarios=10)
    macro = sample_macro_paths(10, 60, seed=1)
    cltv = compute_cltv_montecarlo(p, macro, cfg)
    assert cltv.shape == (5, 10)
