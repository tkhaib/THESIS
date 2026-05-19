"""Shared pytest fixtures providing a tiny instance, macro paths, and CLTV bundle."""

from __future__ import annotations

import warnings

import pytest

from thesis.cltv.compute import compute_cltv_montecarlo
from thesis.config import Config
from thesis.data.macro import sample_macro_paths
from thesis.data.synthetic import generate_instance

warnings.filterwarnings("ignore", category=UserWarning)


@pytest.fixture(scope="session")
def tiny_config():
    """Return a small Config suitable for fast solver tests."""
    return Config(
        n_channels=20,
        n_macro_scenarios=10,
        budget=2_000_000.0,
        horizon_months=12,
        risk_aversion=0.5,
        relaxation_overlap_iterations=1,
    )


@pytest.fixture(scope="session")
def tiny_instance(tiny_config):
    """Return a generated synthetic instance for ``tiny_config``."""
    return generate_instance(tiny_config)


@pytest.fixture(scope="session")
def tiny_macro_paths(tiny_config):
    """Return a fixed-seed macro-path bundle aligned with ``tiny_config``."""
    return sample_macro_paths(tiny_config.n_macro_scenarios, 60, seed=1)


@pytest.fixture(scope="session")
def tiny_cltv(tiny_config, tiny_instance, tiny_macro_paths):
    """Return the CLTV Monte Carlo array for the tiny fixture stack."""
    return compute_cltv_montecarlo(tiny_instance["products"], tiny_macro_paths, tiny_config)
