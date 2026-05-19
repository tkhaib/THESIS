"""Property tests for the return-function primitives: psi, omega, concavity in x."""

from __future__ import annotations

import numpy as np

from thesis.model.return_function import (
    expected_return,
    overlap_correction,
    saturation_discount,
)


def test_psi_at_one_equals_one():
    """Saturation discount evaluated at one post equals one for every engagement rate."""
    for eta in [0.05, 0.1, 0.3, 0.5]:
        assert abs(saturation_discount(1, eta) - 1.0) < 1e-9


def test_psi_monotonically_decreasing():
    """Saturation discount is non-increasing in the number of posts."""
    eta = 0.1
    xs = np.arange(1, 200, dtype=int)
    psis = np.array([saturation_discount(int(x), eta) for x in xs])
    diffs = np.diff(psis)
    assert (diffs <= 1e-12).all(), "psi must be non-increasing"


def test_overlap_correction_in_unit_interval():
    """Overlap-correction factors are always in [0, 1]."""
    rng = np.random.default_rng(0)
    n = 30
    s = rng.integers(1000, 200_000, size=n).astype(float)
    eta = rng.uniform(0.05, 0.4, size=n)
    O = rng.uniform(0, 0.3, size=(n, n))
    O = (O + O.T) / 2
    np.fill_diagonal(O, 1.0)
    x = rng.integers(0, 30, size=n).astype(float)
    omega = overlap_correction(x, O, eta, s)
    assert (omega >= 0).all() and (omega <= 1).all()


def test_R_concave_in_x_ip_numerical():
    """Expected return is numerically concave in the per-channel post count."""
    from thesis.cltv.compute import compute_cltv_montecarlo
    from thesis.config import Config
    from thesis.data.macro import sample_macro_paths
    from thesis.data.synthetic import generate_instance

    cfg = Config(n_channels=10, n_macro_scenarios=10)
    inst = generate_instance(cfg)
    paths = sample_macro_paths(cfg.n_macro_scenarios, 60, seed=1)
    cltv = compute_cltv_montecarlo(inst["products"], paths, cfg)

    X = np.zeros((10, 5), dtype=float)
    Rs = []
    for k in range(0, 50):
        X[0, 0] = k
        r = expected_return(
            X,
            inst["channels"],
            inst["products"],
            inst["zip_params"],
            inst["overlap"],
            cltv,
            cfg,
        )
        Rs.append(r)
    Rs = np.array(Rs)
    second_diff = Rs[2:] - 2 * Rs[1:-1] + Rs[:-2]
    pct_non_positive = (second_diff <= 1e-3).mean()
    assert pct_non_positive >= 0.95, f"Concavity violated in {1 - pct_non_positive:.2%} of points"
