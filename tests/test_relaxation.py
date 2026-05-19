"""Smoke and quality tests for the convex relaxation solver."""

from __future__ import annotations

from thesis.cltv.compute import compute_cltv_montecarlo
from thesis.config import Config
from thesis.data.macro import sample_macro_paths
from thesis.data.synthetic import generate_instance
from thesis.optimisation.greedy import solve_greedy
from thesis.optimisation.relaxation import solve_relaxation


def test_relaxation_produces_feasible_integer_solution(tiny_instance, tiny_cltv, tiny_config):
    """The relaxation returns a non-negative integer matrix that respects the budget."""
    res = solve_relaxation(
        tiny_instance["channels"],
        tiny_instance["products"],
        tiny_instance["zip_params"],
        tiny_instance["overlap"],
        tiny_cltv,
        tiny_config,
        targets=tiny_instance["targets"],
    )
    assert res.X.dtype.kind == "i"
    assert (res.X >= 0).all()
    assert res.total_cost <= tiny_config.budget + 1e-6


def test_relaxation_at_least_as_good_as_greedy_on_majority():
    """The relaxation matches or beats greedy on at least half of ten random seeds."""
    seeds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    wins = 0
    for seed in seeds:
        cfg = Config(
            n_channels=30,
            n_macro_scenarios=10,
            budget=2_000_000.0,
            risk_aversion=0.0,
            seed=seed,
            relaxation_overlap_iterations=1,
        )
        inst = generate_instance(cfg)
        paths = sample_macro_paths(cfg.n_macro_scenarios, 60, seed=seed + 100)
        cltv = compute_cltv_montecarlo(inst["products"], paths, cfg)
        rG = solve_greedy(
            inst["channels"],
            inst["products"],
            inst["zip_params"],
            inst["overlap"],
            cltv,
            cfg,
            targets=None,
        )
        rR = solve_relaxation(
            inst["channels"],
            inst["products"],
            inst["zip_params"],
            inst["overlap"],
            cltv,
            cfg,
            targets=None,
        )
        if rR.objective_value >= rG.objective_value - 1e-3:
            wins += 1
    assert wins >= 5, f"Relaxation won {wins}/{len(seeds)} (target: >= 5)"
