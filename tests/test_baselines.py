"""Smoke tests for the uniform and subscriber-proportional baseline allocators."""

from __future__ import annotations

from thesis.optimisation.baselines import solve_proportional, solve_uniform


def test_uniform_respects_budget(tiny_instance, tiny_config):
    """The uniform allocator returns a non-negative integer matrix within budget."""
    res = solve_uniform(tiny_instance["channels"], tiny_instance["products"], tiny_config)
    assert res.total_cost <= tiny_config.budget + 1e-6
    assert res.X.dtype.kind == "i"
    assert (res.X >= 0).all()


def test_proportional_respects_budget(tiny_instance, tiny_config):
    """The proportional allocator returns a non-negative integer matrix within budget."""
    res = solve_proportional(tiny_instance["channels"], tiny_instance["products"], tiny_config)
    assert res.total_cost <= tiny_config.budget + 1e-6
    assert res.X.dtype.kind == "i"
    assert (res.X >= 0).all()


def test_proportional_weights_subscribers(tiny_instance, tiny_config):
    """Proportional placement counts correlate positively with subscriber counts."""
    res = solve_proportional(tiny_instance["channels"], tiny_instance["products"], tiny_config)
    chan_loads = res.X.sum(axis=1)
    subs = tiny_instance["channels"]["subscribers"].to_numpy()
    if (chan_loads > 0).sum() >= 5:
        from scipy.stats import spearmanr

        rho, _ = spearmanr(subs, chan_loads)
        assert rho > 0.0
