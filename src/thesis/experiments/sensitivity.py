"""Multi-seed sensitivity sweeps over risk aversion, beta, and the discount rate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..cltv.compute import compute_cltv_montecarlo
from ..config import Config
from ..data.macro import sample_macro_paths
from ..data.synthetic import compute_zip_params, generate_instance
from ..evaluation.metrics import bootstrap_ci, evaluate_strategy
from ..evaluation.plots import plot_efficient_frontier_with_ci
from ..optimisation.greedy import solve_greedy
from ..optimisation.relaxation import solve_relaxation


def _config_from(cfg: Config, **overrides: object) -> Config:
    """Return a copy of ``cfg`` with ``overrides`` applied.

    Args:
        cfg: Source configuration.
        **overrides: Field overrides forwarded to :class:`Config`.

    Returns:
        New :class:`Config` instance with the overrides in place.
    """
    fields = {**cfg.__dict__, **overrides}
    return Config(**fields)


def _solve_pair(
    inst: dict,
    cltv: np.ndarray,
    config: Config,
) -> tuple[object, object]:
    """Run the greedy and relaxation solvers on a single instance.

    Args:
        inst: Instance dict from :func:`generate_instance`.
        cltv: ``(n_products, K)`` CLTV array.
        config: Pipeline configuration.

    Returns:
        Tuple ``(greedy_result, relaxation_result)``.
    """
    rG = solve_greedy(
        inst["channels"],
        inst["products"],
        inst["zip_params"],
        inst["overlap"],
        cltv,
        config,
        targets=inst["targets"],
    )
    rR = solve_relaxation(
        inst["channels"],
        inst["products"],
        inst["zip_params"],
        inst["overlap"],
        cltv,
        config,
        targets=inst["targets"],
    )
    return rG, rR


def sensitivity_efficient_frontier_multi_seed(
    config: Config,
    gammas: list[float] | None = None,
    n_seeds: int = 15,
) -> pd.DataFrame:
    """Run the efficient frontier across ``n_seeds`` and aggregate CIs.

    Side effects:
        Writes ``efficient_frontier_multi_seed_raw.csv``,
        ``efficient_frontier_with_ci.csv`` and the associated plot.

    Args:
        config: Pipeline configuration.
        gammas: Risk-aversion grid.
        n_seeds: Number of independent seeds.

    Returns:
        Aggregated CI DataFrame with parametric CI for ``expected_return``
        and bootstrap (1000 resamples) CI for ``cvar``.
    """
    if gammas is None:
        gammas = [0.0, 0.25, 0.5, 1.0, 2.0, 5.0]

    raw_rows: list[dict] = []
    for seed in range(1, int(n_seeds) + 1):
        cfg_s = Config(**{**config.__dict__, "seed": int(seed)})
        seeds = cfg_s.child_seeds(2)
        inst = generate_instance(cfg_s)
        paths = sample_macro_paths(cfg_s.n_macro_scenarios, cfg_s.horizon_months, seed=seeds[1])
        cltv = compute_cltv_montecarlo(inst["products"], paths, cfg_s)

        for g in gammas:
            cfg_g = _config_from(cfg_s, risk_aversion=g)
            rG, rR = _solve_pair(inst, cltv, cfg_g)
            for name, res in [("greedy", rG), ("relaxation", rR)]:
                m = evaluate_strategy(
                    res.X,
                    inst["channels"],
                    inst["products"],
                    inst["zip_params"],
                    inst["overlap"],
                    cltv,
                    cfg_g,
                    targets=inst["targets"],
                )
                raw_rows.append(
                    {
                        "seed": int(seed),
                        "risk_aversion": float(g),
                        "solver": name,
                        "expected_return": float(m["expected_return"]),
                        "cvar": float(m["cvar"]),
                        "total_cost": float(m["total_cost"]),
                        "n_total_placements": int(m["n_total_placements"]),
                    }
                )

    raw_df = pd.DataFrame(raw_rows)

    out_dir = Path(config.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(out_dir / "efficient_frontier_multi_seed_raw.csv", index=False)

    n = int(n_seeds)
    z = 1.96

    summary_rows: list[dict] = []
    for g in gammas:
        for solver in ["greedy", "relaxation"]:
            sub = raw_df[(raw_df["risk_aversion"] == g) & (raw_df["solver"] == solver)]
            er_vals = sub["expected_return"].to_numpy(dtype=float)
            cvar_vals = sub["cvar"].to_numpy(dtype=float)

            er_mean = float(er_vals.mean()) if len(er_vals) > 0 else float("nan")
            er_std = float(er_vals.std(ddof=1)) if len(er_vals) > 1 else 0.0
            er_half = z * er_std / np.sqrt(n) if n > 0 else 0.0

            cvar_mean = float(cvar_vals.mean()) if len(cvar_vals) > 0 else float("nan")
            cvar_std = float(cvar_vals.std(ddof=1)) if len(cvar_vals) > 1 else 0.0

            cvar_ci_low, cvar_ci_high = bootstrap_ci(
                cvar_vals, n_resamples=1000, alpha=0.05, seed=20260428
            )

            summary_rows.append(
                {
                    "risk_aversion": float(g),
                    "solver": solver,
                    "expected_return_mean": er_mean,
                    "expected_return_std": er_std,
                    "expected_return_ci_low": er_mean - er_half,
                    "expected_return_ci_high": er_mean + er_half,
                    "cvar_mean": cvar_mean,
                    "cvar_std": cvar_std,
                    "cvar_ci_low": cvar_ci_low,
                    "cvar_ci_high": cvar_ci_high,
                    "n_seeds": n,
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "efficient_frontier_with_ci.csv", index=False)
    plot_efficient_frontier_with_ci(summary_df, out_dir / config.figures_subdir)
    return summary_df


def sensitivity_gamma_engagement_multi_seed(
    config: Config,
    betas: list[float] | None = None,
    n_seeds: int = 15,
) -> pd.DataFrame:
    """Run a paired sensitivity sweep over the engagement-concavity exponent.

    For every seed, the seed-specific synthetic instance (channels,
    products, alignment, overlap, macro paths) is generated once and shared
    across the ``betas`` grid; only the ZIP intensities ``lambda`` -- which
    depend on ``gamma_engagement`` through ``g(eta) = eta**beta`` -- are
    recomputed per beta. Both the synthetic conversion model and the
    return-function evaluator are invoked with a config whose
    ``gamma_engagement`` matches the current beta, keeping the two
    dependencies on ``gamma_engagement`` (in ``compute_zip_params`` and in
    ``expected_acquisitions_total``) consistent.

    Side effects:
        Writes ``gamma_engagement_multi_seed_raw.csv`` and
        ``gamma_engagement_with_ci.csv`` under ``config.results_dir``.

    Args:
        config: Pipeline configuration. Used as the base config; only the
            ``seed`` and ``gamma_engagement`` fields are overridden inside
            the sweep.
        betas: Grid of concavity exponents to sweep over. Defaults to
            ``[0.3, 0.5, 0.7, 0.9]``.
        n_seeds: Number of independent master seeds (seeds run from ``1`` to
            ``n_seeds`` inclusive).

    Returns:
        Aggregated CI DataFrame with parametric ``z=1.96`` CI for
        ``expected_return`` and bootstrap (1000 resamples, seed ``20260428``)
        CI for ``cvar``.
    """
    if betas is None:
        betas = [0.3, 0.5, 0.7, 0.9]

    raw_rows: list[dict] = []
    for seed in range(1, int(n_seeds) + 1):
        cfg_s = _config_from(config, seed=int(seed))
        inst = generate_instance(cfg_s)
        seeds = cfg_s.child_seeds(2)
        paths = sample_macro_paths(
            cfg_s.n_macro_scenarios, cfg_s.horizon_months, seed=seeds[1]
        )

        for beta in betas:
            cfg_beta = _config_from(cfg_s, gamma_engagement=float(beta))
            zip_beta = compute_zip_params(
                inst["channels"], inst["products"], inst["alignment"], cfg_beta
            )
            inst_beta = {**inst, "zip_params": zip_beta}
            cltv_beta = compute_cltv_montecarlo(inst["products"], paths, cfg_beta)

            rG, rR = _solve_pair(inst_beta, cltv_beta, cfg_beta)
            for name, res in [("greedy", rG), ("relaxation", rR)]:
                m = evaluate_strategy(
                    res.X,
                    inst_beta["channels"],
                    inst_beta["products"],
                    inst_beta["zip_params"],
                    inst_beta["overlap"],
                    cltv_beta,
                    cfg_beta,
                    targets=inst_beta["targets"],
                )
                raw_rows.append(
                    {
                        "seed": int(seed),
                        "beta": float(beta),
                        "solver": name,
                        "expected_return": float(m["expected_return"]),
                        "cvar": float(m["cvar"]),
                        "total_cost": float(m["total_cost"]),
                        "n_total_placements": int(m["n_total_placements"]),
                    }
                )

        print(f"[gamma_engagement sweep] finished seed {seed}/{int(n_seeds)}", flush=True)

    raw_df = pd.DataFrame(raw_rows)

    out_dir = Path(config.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(out_dir / "gamma_engagement_multi_seed_raw.csv", index=False)

    n = int(n_seeds)
    z = 1.96

    summary_rows: list[dict] = []
    for beta in betas:
        for solver in ["greedy", "relaxation"]:
            sub = raw_df[(raw_df["beta"] == float(beta)) & (raw_df["solver"] == solver)]
            er_vals = sub["expected_return"].to_numpy(dtype=float)
            cvar_vals = sub["cvar"].to_numpy(dtype=float)

            er_mean = float(er_vals.mean()) if len(er_vals) > 0 else float("nan")
            er_std = float(er_vals.std(ddof=1)) if len(er_vals) > 1 else 0.0
            er_half = z * er_std / np.sqrt(n) if n > 0 else 0.0

            cvar_mean = float(cvar_vals.mean()) if len(cvar_vals) > 0 else float("nan")
            cvar_std = float(cvar_vals.std(ddof=1)) if len(cvar_vals) > 1 else 0.0

            cvar_ci_low, cvar_ci_high = bootstrap_ci(
                cvar_vals, n_resamples=1000, alpha=0.05, seed=20260428
            )

            summary_rows.append(
                {
                    "beta": float(beta),
                    "solver": solver,
                    "expected_return_mean": er_mean,
                    "expected_return_std": er_std,
                    "expected_return_ci_low": er_mean - er_half,
                    "expected_return_ci_high": er_mean + er_half,
                    "cvar_mean": cvar_mean,
                    "cvar_std": cvar_std,
                    "cvar_ci_low": cvar_ci_low,
                    "cvar_ci_high": cvar_ci_high,
                    "n_seeds": n,
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "gamma_engagement_with_ci.csv", index=False)
    return summary_df


def sensitivity_discount_rate_multi_seed(
    config: Config,
    discount_rates: list[float] | None = None,
    n_seeds: int = 15,
) -> pd.DataFrame:
    """Run a paired sensitivity sweep over the CLTV monthly discount rate.

    The discount rate enters the pipeline only through
    :func:`compute_cltv_montecarlo`; channels, products, alignment, ZIP
    parameters, overlap, and macro paths are all discount-rate independent.
    For each seed the synthetic instance and macro paths are generated
    once, and CLTV is recomputed per ``monthly_discount_rate`` before the
    greedy and relaxation solvers are run.

    Side effects:
        Writes ``discount_rate_multi_seed_raw.csv`` and
        ``discount_rate_with_ci.csv`` under ``config.results_dir``.

    Args:
        config: Pipeline configuration. Used as the base config; only
            ``seed`` and ``monthly_discount_rate`` are overridden inside
            the sweep.
        discount_rates: Grid of monthly discount rates to sweep over.
            Defaults to ``[0.010, 0.015, 0.020]`` (roughly 12 %, 18 %,
            24 % annualised).
        n_seeds: Number of independent master seeds.

    Returns:
        Aggregated CI DataFrame with parametric ``z=1.96`` CI for
        ``expected_return`` and bootstrap (1000 resamples, seed
        ``20260428``) CI for ``cvar``.
    """
    if discount_rates is None:
        discount_rates = [0.010, 0.015, 0.020]

    raw_rows: list[dict] = []
    for seed in range(1, int(n_seeds) + 1):
        cfg_s = _config_from(config, seed=int(seed))
        inst = generate_instance(cfg_s)
        seeds = cfg_s.child_seeds(2)
        paths = sample_macro_paths(
            cfg_s.n_macro_scenarios, cfg_s.horizon_months, seed=seeds[1]
        )

        for d in discount_rates:
            cfg_d = _config_from(cfg_s, monthly_discount_rate=float(d))
            cltv = compute_cltv_montecarlo(inst["products"], paths, cfg_d)

            rG, rR = _solve_pair(inst, cltv, cfg_d)
            for name, res in [("greedy", rG), ("relaxation", rR)]:
                m = evaluate_strategy(
                    res.X,
                    inst["channels"],
                    inst["products"],
                    inst["zip_params"],
                    inst["overlap"],
                    cltv,
                    cfg_d,
                    targets=inst["targets"],
                )
                raw_rows.append(
                    {
                        "seed": int(seed),
                        "monthly_discount_rate": float(d),
                        "solver": name,
                        "expected_return": float(m["expected_return"]),
                        "cvar": float(m["cvar"]),
                        "total_cost": float(m["total_cost"]),
                        "n_total_placements": int(m["n_total_placements"]),
                    }
                )

        print(
            f"[discount_rate sweep] finished seed {seed}/{int(n_seeds)}",
            flush=True,
        )

    raw_df = pd.DataFrame(raw_rows)

    out_dir = Path(config.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(out_dir / "discount_rate_multi_seed_raw.csv", index=False)

    n = int(n_seeds)
    z = 1.96

    summary_rows: list[dict] = []
    for d in discount_rates:
        for solver in ["greedy", "relaxation"]:
            sub = raw_df[
                (raw_df["monthly_discount_rate"] == float(d))
                & (raw_df["solver"] == solver)
            ]
            er_vals = sub["expected_return"].to_numpy(dtype=float)
            cvar_vals = sub["cvar"].to_numpy(dtype=float)

            er_mean = float(er_vals.mean()) if len(er_vals) > 0 else float("nan")
            er_std = float(er_vals.std(ddof=1)) if len(er_vals) > 1 else 0.0
            er_half = z * er_std / np.sqrt(n) if n > 0 else 0.0

            cvar_mean = float(cvar_vals.mean()) if len(cvar_vals) > 0 else float("nan")
            cvar_std = float(cvar_vals.std(ddof=1)) if len(cvar_vals) > 1 else 0.0

            cvar_ci_low, cvar_ci_high = bootstrap_ci(
                cvar_vals, n_resamples=1000, alpha=0.05, seed=20260428
            )

            summary_rows.append(
                {
                    "monthly_discount_rate": float(d),
                    "solver": solver,
                    "expected_return_mean": er_mean,
                    "expected_return_std": er_std,
                    "expected_return_ci_low": er_mean - er_half,
                    "expected_return_ci_high": er_mean + er_half,
                    "cvar_mean": cvar_mean,
                    "cvar_std": cvar_std,
                    "cvar_ci_low": cvar_ci_low,
                    "cvar_ci_high": cvar_ci_high,
                    "n_seeds": n,
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "discount_rate_with_ci.csv", index=False)
    return summary_df
