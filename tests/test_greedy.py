"""Smoke and correctness tests for the greedy solver."""

from __future__ import annotations

import numpy as np

from thesis.config import Config
from thesis.optimisation.greedy import solve_greedy


def test_greedy_respects_budget(tiny_instance, tiny_macro_paths, tiny_cltv, tiny_config):
    """The greedy solver returns a non-negative integer matrix within budget."""
    res = solve_greedy(
        tiny_instance["channels"],
        tiny_instance["products"],
        tiny_instance["zip_params"],
        tiny_instance["overlap"],
        tiny_cltv,
        tiny_config,
        targets=tiny_instance["targets"],
    )
    assert res.total_cost <= tiny_config.budget + 1e-6
    assert (res.X >= 0).all()
    assert res.X.dtype.kind == "i"


def test_greedy_meets_targets_when_feasible(tiny_instance, tiny_cltv, tiny_config):
    """When the solver reports feasibility, every per-product target is met."""
    targets = {"debit": 1, "credit_card": 1, "consumer_loan": 0, "mortgage": 0, "deposit": 0}
    res = solve_greedy(
        tiny_instance["channels"],
        tiny_instance["products"],
        tiny_instance["zip_params"],
        tiny_instance["overlap"],
        tiny_cltv,
        tiny_config,
        targets=targets,
    )
    if res.feasible:
        from thesis.model.return_function import expected_acquisitions_total

        acq = expected_acquisitions_total(
            res.X,
            tiny_instance["channels"],
            tiny_instance["products"],
            tiny_instance["zip_params"],
            tiny_instance["overlap"],
            tiny_config,
        )
        for j, pid in enumerate(tiny_instance["products"]["product_id"]):
            assert acq[j] >= targets.get(pid, 0) - 1e-6


def test_greedy_known_optimum_single_product():
    """On a hand-crafted single-product instance the greedy picks the cheapest channel."""
    import pandas as pd

    cfg = Config(
        n_channels=3,
        n_products=1,
        n_macro_scenarios=1,
        budget=20_000.0,
        risk_aversion=0.0,
        gamma_engagement=1.0,
        alpha_0=0.0,
        alpha_1=0.0,
    )
    channels = pd.DataFrame(
        {
            "channel_id": [0, 1, 2],
            "name": ["a", "b", "c"],
            "topic": ["personal_finance", "personal_finance", "personal_finance"],
            "subscribers": [10_000, 10_000, 10_000],
            "engagement_rate": [0.1, 0.1, 0.1],
            "views_per_post": [1000, 1000, 1000],
            "cost_per_post": [5_000.0, 10_000.0, 15_000.0],
            "description": ["x"] * 3,
        }
    )
    products = pd.DataFrame(
        [
            {
                "product_id": "debit",
                "name": "Debit",
                "description": "x",
                "pi_baseline": 0.01,
                "monthly_margin_rub": 1000.0,
                "annual_retention": 0.9,
                "horizon_months": 12,
            }
        ]
    )
    zip_params = pd.DataFrame(
        [
            {"channel_id": 0, "product_id": "debit", "zeta": 0.5, "lambda": 1.0},
            {"channel_id": 1, "product_id": "debit", "zeta": 0.5, "lambda": 1.0},
            {"channel_id": 2, "product_id": "debit", "zeta": 0.5, "lambda": 1.0},
        ]
    ).set_index(["channel_id", "product_id"])
    overlap = np.eye(3)
    cltv = np.array([[100_000.0]])
    res = solve_greedy(channels, products, zip_params, overlap, cltv, cfg)
    assert res.X[0, 0] >= 1
    assert res.total_cost <= cfg.budget + 1e-6
