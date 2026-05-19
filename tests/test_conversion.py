"""Property tests for the ZIP-Poisson conversion model primitives."""

from __future__ import annotations

import numpy as np

from thesis.model.conversion import (
    expected_acquisitions_per_post,
    zip_pmf,
    zip_pmf_vec,
    zip_variance,
)


def test_pmf_sums_to_one():
    """The ZIP PMF over a sufficiently long support sums to one."""
    pmf = zip_pmf_vec(50, zeta=0.3, lambda_=2.0)
    assert abs(pmf.sum() - 1.0) < 1e-6


def test_expected_matches_closed_form():
    """Expected acquisitions per post equals the closed-form ``(1 - zeta) * lambda``."""
    zeta, lam = 0.4, 3.5
    e = expected_acquisitions_per_post(None, None, zeta, lam)
    expected = (1 - zeta) * lam
    assert abs(e - expected) < 1e-9


def test_pmf_endpoint():
    """The ZIP PMF at zero equals ``zeta + (1 - zeta) * exp(-lambda)``."""
    zeta, lam = 0.2, 2.0
    p0 = zip_pmf(0, zeta, lam)
    expected = zeta + (1 - zeta) * np.exp(-lam)
    assert abs(p0 - expected) < 1e-9


def test_variance_formula():
    """The ZIP variance matches ``(1 - zeta) * lambda * (1 + zeta * lambda)``."""
    zeta, lam = 0.3, 1.5
    v = zip_variance(zeta, lam)
    expected = (1 - zeta) * lam * (1 + zeta * lam)
    assert abs(v - expected) < 1e-9
