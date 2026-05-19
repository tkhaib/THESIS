"""Smoke tests that every plot routine writes the expected output files."""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from thesis.evaluation.plots import (
    plot_allocation_by_topic,
    plot_efficient_frontier,
    plot_efficient_frontier_with_ci,
    plot_return_curves,
    plot_return_curves_with_ci,
    plot_sensitivity_heatmaps,
)


def _toy_channels_products():
    """Return a four-channel two-product fixture for the plot smoke tests."""
    channels = pd.DataFrame(
        {
            "channel_id": [0, 1, 2, 3],
            "topic": ["A", "A", "B", "B"],
            "cost_per_post": [1000.0, 2000.0, 1500.0, 1800.0],
        }
    )
    products = pd.DataFrame(
        {
            "product_id": ["p1", "p2"],
            "name": ["Prod1", "Prod2"],
        }
    )
    return channels, products


def test_plot_allocation_by_topic_writes_files(tmp_path):
    """``plot_allocation_by_topic`` writes the fig01 PDF to the output directory."""
    channels, products = _toy_channels_products()
    X = np.array([[1, 0], [0, 2], [1, 1], [2, 0]])
    out = plot_allocation_by_topic(X, channels, products, tmp_path)
    assert out.exists()
    assert (tmp_path / "fig01_allocation.pdf").exists()


def test_plot_return_curves_writes_files(tmp_path):
    """``plot_return_curves`` writes its output file from a minimal budget-sweep frame."""
    df = pd.DataFrame(
        {
            "budget": [5e6, 10e6, 5e6, 10e6],
            "solver": ["uniform", "uniform", "relaxation", "relaxation"],
            "expected_return": [-1e6, -2e6, 1e5, 2e5],
        }
    )
    out = plot_return_curves(df, tmp_path)
    assert out.exists()


def test_plot_return_curves_with_ci_writes_files(tmp_path):
    """``plot_return_curves_with_ci`` writes its output from a minimal CI frame."""
    df = pd.DataFrame(
        {
            "budget": [5e6, 10e6, 5e6, 10e6],
            "solver": ["greedy", "greedy", "relaxation", "relaxation"],
            "expected_return_mean": [1e5, 2e5, 1.5e5, 2.5e5],
            "expected_return_ci_low": [0.5e5, 1e5, 1e5, 2e5],
            "expected_return_ci_high": [1.5e5, 3e5, 2e5, 3e5],
        }
    )
    out = plot_return_curves_with_ci(df, tmp_path)
    assert out.exists()


def test_plot_efficient_frontier_writes_files(tmp_path):
    """``plot_efficient_frontier`` writes its output from a minimal frontier frame."""
    df = pd.DataFrame(
        {
            "risk_aversion": [0.0, 1.0, 0.0, 1.0],
            "solver": ["greedy", "greedy", "relaxation", "relaxation"],
            "expected_return": [1e5, 0.8e5, 1.5e5, 1.2e5],
            "cvar": [5e5, 3e5, 2e5, 1e5],
        }
    )
    out = plot_efficient_frontier(df, tmp_path)
    assert out.exists()


def test_plot_efficient_frontier_with_ci_writes_files(tmp_path):
    """``plot_efficient_frontier_with_ci`` writes its output from a minimal CI frame."""
    df = pd.DataFrame(
        {
            "risk_aversion": [0.0, 1.0, 0.0, 1.0],
            "solver": ["greedy", "greedy", "relaxation", "relaxation"],
            "expected_return_mean": [1e5, 0.8e5, 1.5e5, 1.2e5],
            "expected_return_ci_low": [0.5e5, 0.5e5, 1e5, 0.9e5],
            "expected_return_ci_high": [1.5e5, 1.1e5, 2e5, 1.5e5],
            "cvar_mean": [5e5, 3e5, 2e5, 1e5],
            "cvar_ci_low": [4e5, 2e5, 1.5e5, 0.5e5],
            "cvar_ci_high": [6e5, 4e5, 2.5e5, 1.5e5],
        }
    )
    out = plot_efficient_frontier_with_ci(df, tmp_path)
    assert out.exists()


def test_plot_sensitivity_heatmaps_writes_files(tmp_path):
    """``plot_sensitivity_heatmaps`` writes its output from a three-grid dictionary."""
    grids = {
        "first": {
            "x_label": "x",
            "y_label": "y",
            "x_ticks": [0.5, 1.0, 1.5],
            "y_ticks": [0.0, 0.5, 1.0],
            "z": np.array([[0.0, 0.1, -0.05], [0.0, 0.0, 0.0], [-0.1, 0.05, 0.2]]),
        },
        "second": {
            "x_label": "x",
            "y_label": "y",
            "x_ticks": [1.0, 2.0],
            "y_ticks": [0.0, 1.0],
            "z": np.array([[0.0, 0.1], [-0.1, 0.0]]),
        },
        "third": {
            "x_label": "x",
            "y_label": "y",
            "x_ticks": [0.5, 1.0, 1.5],
            "y_ticks": [0.0, 1.0, 2.0],
            "z": np.zeros((3, 3)),
        },
    }
    out = plot_sensitivity_heatmaps(grids, tmp_path)
    assert out.exists()
