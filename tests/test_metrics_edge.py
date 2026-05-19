"""Edge-case tests for the evaluator and the bootstrap confidence-interval helper."""

from __future__ import annotations

import numpy as np

from thesis.cltv.compute import compute_cltv_montecarlo
from thesis.config import Config
from thesis.data.macro import sample_macro_paths
from thesis.data.synthetic import generate_instance
from thesis.evaluation.metrics import bootstrap_ci, evaluate_strategy


def _tiny_instance():
    """Return a minimal instance for the evaluator tests (cfg, instance, CLTV)."""
    cfg = Config(
        n_channels=10,
        n_macro_scenarios=8,
        budget=500_000.0,
        horizon_months=6,
        relaxation_overlap_iterations=1,
    )
    inst = generate_instance(cfg)
    paths = sample_macro_paths(cfg.n_macro_scenarios, 12, seed=1)
    cltv = compute_cltv_montecarlo(inst["products"], paths, cfg)
    return cfg, inst, cltv


def test_evaluate_all_zero_strategy():
    """The evaluator reports zero return, zero cost, and feasible targets on an empty X."""
    cfg, inst, cltv = _tiny_instance()
    n = len(inst["channels"])
    m = len(inst["products"])
    X = np.zeros((n, m), dtype=int)
    out = evaluate_strategy(
        X,
        inst["channels"],
        inst["products"],
        inst["zip_params"],
        inst["overlap"],
        cltv,
        cfg,
    )
    assert out["expected_return"] == 0.0
    assert out["total_cost"] == 0.0
    assert out["n_total_placements"] == 0
    assert out["concentration_top1"] == 0.0
    assert out["concentration_top10"] == 0.0
    assert out["herfindahl"] == 0.0
    # No targets given -> targets_met is True.
    assert out["targets_met"] is True


def test_evaluate_target_violation_flagged():
    """The evaluator reports ``targets_met = False`` when targets are unmet."""
    cfg, inst, cltv = _tiny_instance()
    n = len(inst["channels"])
    m = len(inst["products"])
    X = np.zeros((n, m), dtype=int)
    targets = dict.fromkeys(inst["products"]["product_id"], 999)
    out = evaluate_strategy(
        X,
        inst["channels"],
        inst["products"],
        inst["zip_params"],
        inst["overlap"],
        cltv,
        cfg,
        targets=targets,
    )
    assert out["targets_met"] is False


def test_evaluate_concentration_max_when_one_channel():
    """Concentration top1 and Herfindahl reach one when all placements land on one channel."""
    cfg, inst, cltv = _tiny_instance()
    n = len(inst["channels"])
    m = len(inst["products"])
    X = np.zeros((n, m), dtype=int)
    X[0, 0] = 5
    out = evaluate_strategy(
        X,
        inst["channels"],
        inst["products"],
        inst["zip_params"],
        inst["overlap"],
        cltv,
        cfg,
    )
    assert out["concentration_top1"] == 1.0
    assert out["herfindahl"] == 1.0


def test_bootstrap_ci_empty_returns_nan():
    """The bootstrap CI returns ``(nan, nan)`` for an empty input array."""
    low, high = bootstrap_ci(np.array([]))
    assert np.isnan(low) and np.isnan(high)


def test_bootstrap_ci_constant_collapses():
    """The bootstrap CI collapses to a point when the input is constant."""
    low, high = bootstrap_ci(np.full(10, 4.2), n_resamples=200, seed=0)
    assert abs(low - 4.2) < 1e-9
    assert abs(high - 4.2) < 1e-9


def test_bootstrap_ci_is_symmetric_around_mean_for_symmetric_data():
    """For symmetric data the bootstrap CI brackets the sample mean."""
    rng = np.random.default_rng(0)
    sample = rng.normal(0.0, 1.0, size=200)
    low, high = bootstrap_ci(sample, n_resamples=2000, alpha=0.05, seed=0)
    assert low < sample.mean() < high
    assert (high - low) > 0.0
