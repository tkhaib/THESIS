"""Edge-case tests for the return-function primitives and aggregate helpers."""

from __future__ import annotations

import numpy as np

from thesis.cltv.compute import compute_cltv_montecarlo
from thesis.config import Config
from thesis.data.macro import sample_macro_paths
from thesis.data.synthetic import generate_instance
from thesis.model.return_function import (
    effective_reach,
    expected_acquisitions_total,
    lambda_matrix,
    overlap_correction,
    per_path_returns,
    return_under_path,
    saturation_discount,
)


def test_effective_reach_zero_posts():
    """Effective reach is zero when the post count is non-positive."""
    assert effective_reach(0, 0.1, 1000.0) == 0.0
    assert effective_reach(-1, 0.1, 1000.0) == 0.0


def test_effective_reach_full_engagement():
    """Effective reach equals the subscriber count when engagement is one."""
    # eta=1 means everyone is reached on the first post.
    assert effective_reach(1, 1.0, 500.0) == 500.0
    assert effective_reach(5, 1.0, 500.0) == 500.0


def test_saturation_discount_zero_posts_is_one():
    """Saturation discount returns one for non-positive post counts."""
    assert saturation_discount(0, 0.1) == 1.0
    assert saturation_discount(-3, 0.1) == 1.0


def test_saturation_discount_zero_eta_is_zero():
    """Saturation discount short-circuits to zero for non-positive engagement."""
    # Mathematically the limit is 1, but the implementation guards against
    # division by zero by returning 0.
    assert saturation_discount(5, 0.0) == 0.0
    assert saturation_discount(5, -0.1) == 0.0


def test_overlap_correction_zero_overlap_yields_one():
    """When the off-diagonal overlap is zero, omega equals one on every channel."""
    n = 5
    O = np.eye(n)
    eta = np.full(n, 0.1)
    s = np.full(n, 1000.0)
    x = np.array([0, 1, 2, 5, 10], dtype=float)
    omega = overlap_correction(x, O, eta, s)
    assert np.allclose(omega, 1.0)


def test_overlap_correction_full_overlap_floor_at_zero():
    """With perfectly overlapping saturated channels, omega is driven near zero."""
    # All channels are perfect duplicates at high engagement; per-channel
    # available audience after deflation is clamped to zero.
    n = 4
    O = np.ones((n, n))
    eta = np.full(n, 0.5)
    s = np.full(n, 1000.0)
    x = np.full(n, 50, dtype=float)  # very saturated
    omega = overlap_correction(x, O, eta, s)
    assert (omega >= 0).all() and (omega <= 1).all()
    # With three near-fully-saturated overlapping channels, omega is small.
    assert omega.max() < 1e-3


def _single_channel_single_product_instance():
    """Return a minimal one-channel test fixture (cfg, instance, CLTV)."""
    cfg = Config(
        n_channels=1,
        n_macro_scenarios=2,
        budget=200_000.0,
        horizon_months=6,
        relaxation_overlap_iterations=1,
    )
    inst = generate_instance(cfg)
    paths = sample_macro_paths(cfg.n_macro_scenarios, 12, seed=1)
    cltv = compute_cltv_montecarlo(inst["products"], paths, cfg)
    return cfg, inst, cltv


def test_expected_acquisitions_single_channel_zero_X():
    """Expected acquisitions are zero when the placement matrix is all zeros."""
    cfg, inst, _ = _single_channel_single_product_instance()
    n = len(inst["channels"])
    m = len(inst["products"])
    X = np.zeros((n, m), dtype=int)
    acq = expected_acquisitions_total(
        X,
        inst["channels"],
        inst["products"],
        inst["zip_params"],
        inst["overlap"],
        cfg,
    )
    assert acq.shape == (m,)
    assert np.allclose(acq, 0.0)


def test_expected_acquisitions_single_channel_one_post_first_product():
    """A single post on the first product yields positive acquisitions for that product only."""
    cfg, inst, _ = _single_channel_single_product_instance()
    n = len(inst["channels"])
    m = len(inst["products"])
    X = np.zeros((n, m), dtype=int)
    X[0, 0] = 1
    acq = expected_acquisitions_total(
        X,
        inst["channels"],
        inst["products"],
        inst["zip_params"],
        inst["overlap"],
        cfg,
    )
    assert acq[0] > 0
    assert (acq[1:] == 0).all()


def test_return_under_path_matches_per_path_returns():
    """``return_under_path`` agrees with the first entry of ``per_path_returns``."""
    cfg, inst, cltv = _single_channel_single_product_instance()
    n = len(inst["channels"])
    m = len(inst["products"])
    X = np.zeros((n, m), dtype=int)
    X[0, 0] = 2
    per_path = per_path_returns(
        X,
        inst["channels"],
        inst["products"],
        inst["zip_params"],
        inst["overlap"],
        cltv,
        cfg,
    )
    r0 = return_under_path(
        X,
        inst["channels"],
        inst["products"],
        inst["zip_params"],
        inst["overlap"],
        cltv[:, 0],
        cfg,
    )
    assert per_path[0] == np.float64(r0) or abs(per_path[0] - r0) < 1e-6


def test_lambda_matrix_pivot_consistency():
    """The pivoted lambda matrix agrees with the long-form ZIP parameter table."""
    _, inst, _ = _single_channel_single_product_instance()
    pids = list(inst["products"]["product_id"])
    L = lambda_matrix(inst["zip_params"], inst["channels"], pids)
    assert L.shape == (len(inst["channels"]), len(pids))
    # Every value matches the long-form table.
    for i, cid in enumerate(inst["channels"]["channel_id"]):
        for j, pid in enumerate(pids):
            assert L[i, j] == inst["zip_params"].loc[(int(cid), pid), "lambda"]
