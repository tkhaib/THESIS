"""Smoke tests for the multi-seed drivers on a shrunk synthetic instance."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from thesis.config import Config
from thesis.experiments.main_results import (
    run_budget_sweep_multi_seed,
    run_main_results_multi_seed,
)
from thesis.experiments.sensitivity import sensitivity_efficient_frontier_multi_seed


def _shrunk_config(tmp_path: Path) -> Config:
    """Return a minimal Config that writes results under ``tmp_path``."""
    return Config(
        n_channels=20,
        n_macro_scenarios=10,
        budget=2_000_000.0,
        horizon_months=12,
        risk_aversion=0.5,
        relaxation_overlap_iterations=1,
        results_dir=str(tmp_path / "results"),
    )


def test_multi_seed_headline_smoke(tmp_path):
    """Run the headline driver with three seeds and check CSV shape and CI ordering."""
    cfg = _shrunk_config(tmp_path)
    run_main_results_multi_seed(cfg, n_seeds=3)

    csv_path = Path(cfg.results_dir) / "main_results_with_ci.csv"
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    assert len(df) == 4
    assert set(df["solver"]) == {"uniform", "proportional", "greedy", "relaxation"}
    for metric in ["expected_return", "cvar", "risk_adjusted_value"]:
        assert (df[f"{metric}_ci_low"] <= df[f"{metric}_mean"] + 1e-9).all()
        assert (df[f"{metric}_mean"] <= df[f"{metric}_ci_high"] + 1e-9).all()


def test_budget_multi_seed_smoke(tmp_path):
    """Run the budget sweep with two budgets and three seeds and validate the output CSV."""
    cfg = _shrunk_config(tmp_path)
    run_budget_sweep_multi_seed(
        cfg,
        budgets=[5e6, 10e6],
        n_seeds=3,
    )

    csv_path = Path(cfg.results_dir) / "budget_sweep_with_ci.csv"
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    assert len(df) == 8  # 4 solvers x 2 budgets
    assert set(df["solver"]) == {"uniform", "proportional", "greedy", "relaxation"}
    for metric in ["expected_return", "cvar", "risk_adjusted_value"]:
        assert (df[f"{metric}_ci_low"] <= df[f"{metric}_mean"] + 1e-9).all()
        assert (df[f"{metric}_mean"] <= df[f"{metric}_ci_high"] + 1e-9).all()


def test_multi_seed_frontier_smoke(tmp_path):
    """Run the efficient-frontier sweep across two gammas and three seeds."""
    cfg = _shrunk_config(tmp_path)
    sensitivity_efficient_frontier_multi_seed(
        cfg,
        gammas=[0.0, 1.0],
        n_seeds=3,
    )

    csv_path = Path(cfg.results_dir) / "efficient_frontier_with_ci.csv"
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    assert len(df) == 4
    for metric in ["expected_return", "cvar"]:
        assert (df[f"{metric}_ci_low"] <= df[f"{metric}_mean"] + 1e-9).all()
        assert (df[f"{metric}_mean"] <= df[f"{metric}_ci_high"] + 1e-9).all()
