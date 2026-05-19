"""Multi-seed drivers for the headline run, the budget sweep, and the target-scale sweep."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..cltv.compute import compute_cltv_montecarlo
from ..config import Config
from ..data.macro import sample_macro_paths
from ..data.synthetic import generate_instance
from ..evaluation.metrics import bootstrap_ci, evaluate_strategy
from ..evaluation.plots import plot_return_curves_with_ci
from ..optimisation.baselines import solve_proportional, solve_uniform
from ..optimisation.greedy import solve_greedy
from ..optimisation.relaxation import solve_relaxation

SOLVER_NAMES = ["uniform", "proportional", "greedy", "relaxation"]


def _run_one_solver(
    name: str,
    inst: dict,
    cltv: np.ndarray,
    config: Config,
) -> object:
    """Dispatch to one of the four solvers by name on a prepared instance.

    Args:
        name: One of ``"uniform"``, ``"proportional"``, ``"greedy"``,
            ``"relaxation"``.
        inst: Instance dict from :func:`generate_instance`.
        cltv: ``(n_products, K)`` CLTV array.
        config: Pipeline configuration.

    Returns:
        Solver-specific result object (one of :class:`BaselineResult`,
        :class:`GreedyResult`, :class:`RelaxationResult`).

    Raises:
        ValueError: If ``name`` is not a recognised solver.
    """
    if name == "uniform":
        return solve_uniform(inst["channels"], inst["products"], config)
    if name == "proportional":
        return solve_proportional(inst["channels"], inst["products"], config)
    if name == "greedy":
        return solve_greedy(
            inst["channels"],
            inst["products"],
            inst["zip_params"],
            inst["overlap"],
            cltv,
            config,
            targets=inst["targets"],
        )
    if name == "relaxation":
        return solve_relaxation(
            inst["channels"],
            inst["products"],
            inst["zip_params"],
            inst["overlap"],
            cltv,
            config,
            targets=inst["targets"],
        )
    raise ValueError(f"Unknown solver: {name}")


def run_main_results_multi_seed(
    config: Config,
    n_seeds: int = 15,
) -> pd.DataFrame:
    """Run the headline experiment across ``n_seeds`` resamples with CIs.

    For each seed in ``1..n_seeds``, regenerates the synthetic instance and
    macro paths, runs all solvers, and aggregates 95% confidence intervals.
    Parametric (z=1.96) CIs are used for ``expected_return`` and
    ``risk_adjusted_value``; a 1000-resample percentile bootstrap is used for
    ``cvar`` because its sampling distribution is skewed.

    Side effects:
        Writes ``main_results_multi_seed_raw.csv`` and
        ``main_results_with_ci.csv`` under ``config.results_dir``.

    Args:
        config: Pipeline configuration.
        n_seeds: Number of independent seeds.

    Returns:
        Aggregated CI DataFrame (one row per solver).
    """
    raw_rows: list[dict] = []
    for seed in range(1, int(n_seeds) + 1):
        cfg_s = Config(**{**config.__dict__, "seed": int(seed)})
        seeds = cfg_s.child_seeds(2)
        inst = generate_instance(cfg_s)
        paths = sample_macro_paths(cfg_s.n_macro_scenarios, cfg_s.horizon_months, seed=seeds[1])
        cltv = compute_cltv_montecarlo(inst["products"], paths, cfg_s)

        for name in SOLVER_NAMES:
            res = _run_one_solver(name, inst, cltv, cfg_s)
            m = evaluate_strategy(
                res.X,
                inst["channels"],
                inst["products"],
                inst["zip_params"],
                inst["overlap"],
                cltv,
                cfg_s,
                targets=inst["targets"],
            )
            solve_time = float(getattr(res, "solve_time_seconds", 0.0) or 0.0)
            feasible_solver = bool(getattr(res, "feasible", True))

            row = {
                "seed": int(seed),
                "solver": name,
                "expected_return": float(m["expected_return"]),
                "cvar": float(m["cvar"]),
                "var": float(m["var"]),
                "risk_adjusted_value": float(m["risk_adjusted_value"]),
                "total_cost": float(m["total_cost"]),
                "n_total_placements": int(m["n_total_placements"]),
                "targets_met": bool(m["targets_met"] and feasible_solver),
                "solve_time_seconds": solve_time,
            }
            for pid, v in m["acquisitions_by_product"].items():
                row[f"acq_{pid}"] = float(v)
            raw_rows.append(row)

    raw_df = pd.DataFrame(raw_rows)

    out_dir = Path(config.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(out_dir / "main_results_multi_seed_raw.csv", index=False)

    n = int(n_seeds)
    z = 1.96
    parametric_metrics = ["expected_return", "risk_adjusted_value"]
    summary_rows: list[dict] = []
    for solver in SOLVER_NAMES:
        sub = raw_df[raw_df["solver"] == solver]
        row: dict = {"solver": solver}
        for metric in parametric_metrics:
            vals = sub[metric].to_numpy(dtype=float)
            mean = float(vals.mean()) if len(vals) > 0 else float("nan")
            std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            half_width = z * std / np.sqrt(n) if n > 0 else 0.0
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_ci_low"] = mean - half_width
            row[f"{metric}_ci_high"] = mean + half_width

        cvar_vals = sub["cvar"].to_numpy(dtype=float)
        cvar_mean = float(cvar_vals.mean()) if len(cvar_vals) > 0 else float("nan")
        cvar_std = float(cvar_vals.std(ddof=1)) if len(cvar_vals) > 1 else 0.0
        cvar_low, cvar_high = bootstrap_ci(cvar_vals, n_resamples=1000, alpha=0.05, seed=20260510)
        row["cvar_mean"] = cvar_mean
        row["cvar_std"] = cvar_std
        row["cvar_ci_low"] = cvar_low
        row["cvar_ci_high"] = cvar_high

        row["n_seeds"] = n
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "main_results_with_ci.csv", index=False)
    return summary_df


def run_budget_sweep_multi_seed(
    config: Config,
    budgets: list[float] | None = None,
    n_seeds: int = 15,
) -> pd.DataFrame:
    """Run the budget sweep across ``n_seeds`` resamples with CIs.

    Computes the budget sweep on independent draws of the synthetic instance
    and macro Monte Carlo (one draw per seed in ``1..n_seeds``), then
    aggregates per-(budget, solver) summaries with 95% confidence intervals.
    Parametric (z=1.96) CIs are used for ``expected_return`` and
    ``risk_adjusted_value``; a 1000-resample percentile bootstrap is used for
    ``cvar`` because its sampling distribution is skewed.

    Side effects:
        Writes ``budget_sweep_multi_seed_raw.csv`` (per-seed rows) and
        ``budget_sweep_with_ci.csv`` (aggregated CI rows) under
        ``config.results_dir``.

    Args:
        config: Pipeline configuration. Per-seed runs override
            ``config.seed``.
        budgets: List of budget values (RUB). Defaults to
            ``[5e6, 10e6, 15e6, 20e6, 30e6, 50e6, 75e6]``.
        n_seeds: Number of independent seeds.

    Returns:
        Aggregated CI DataFrame (one row per ``budget x solver``).
    """
    if budgets is None:
        budgets = [5e6, 10e6, 15e6, 20e6, 30e6, 50e6, 75e6]

    from ..data.benchmarks import DEFAULT_TARGETS, REFERENCE_BUDGET

    raw_rows: list[dict] = []
    for seed in range(1, int(n_seeds) + 1):
        cfg_s = Config(**{**config.__dict__, "seed": int(seed)})
        seeds = cfg_s.child_seeds(2)
        inst = generate_instance(cfg_s)
        paths = sample_macro_paths(cfg_s.n_macro_scenarios, cfg_s.horizon_months, seed=seeds[1])
        cltv = compute_cltv_montecarlo(inst["products"], paths, cfg_s)

        for budget in budgets:
            cfg_b = Config(**{**cfg_s.__dict__, "budget": float(budget)})
            scale = budget / REFERENCE_BUDGET
            targets = {k: max(0, round(v * scale)) for k, v in DEFAULT_TARGETS.items()}
            inst_b = {**inst, "targets": targets}
            for name in SOLVER_NAMES:
                res = _run_one_solver(name, inst_b, cltv, cfg_b)
                m = evaluate_strategy(
                    res.X,
                    inst_b["channels"],
                    inst_b["products"],
                    inst_b["zip_params"],
                    inst_b["overlap"],
                    cltv,
                    cfg_b,
                    targets=inst_b["targets"],
                )
                feasible_solver = bool(getattr(res, "feasible", True))
                raw_rows.append(
                    {
                        "seed": int(seed),
                        "budget": float(budget),
                        "solver": name,
                        "expected_return": float(m["expected_return"]),
                        "cvar": float(m["cvar"]),
                        "risk_adjusted_value": float(m["risk_adjusted_value"]),
                        "total_cost": float(m["total_cost"]),
                        "n_total_placements": int(m["n_total_placements"]),
                        "targets_met": bool(m["targets_met"] and feasible_solver),
                    }
                )

    raw_df = pd.DataFrame(raw_rows)

    out_dir = Path(config.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(out_dir / "budget_sweep_multi_seed_raw.csv", index=False)

    n = int(n_seeds)
    z = 1.96
    parametric_metrics = ["expected_return", "risk_adjusted_value"]
    summary_rows: list[dict] = []
    for budget in budgets:
        for solver in SOLVER_NAMES:
            sub = raw_df[(raw_df["budget"] == float(budget)) & (raw_df["solver"] == solver)]
            row: dict = {"budget": float(budget), "solver": solver}
            for metric in parametric_metrics:
                vals = sub[metric].to_numpy(dtype=float)
                mean = float(vals.mean()) if len(vals) > 0 else float("nan")
                std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                half_width = z * std / np.sqrt(n) if n > 0 else 0.0
                row[f"{metric}_mean"] = mean
                row[f"{metric}_std"] = std
                row[f"{metric}_ci_low"] = mean - half_width
                row[f"{metric}_ci_high"] = mean + half_width

            cvar_vals = sub["cvar"].to_numpy(dtype=float)
            cvar_mean = float(cvar_vals.mean()) if len(cvar_vals) > 0 else float("nan")
            cvar_std = float(cvar_vals.std(ddof=1)) if len(cvar_vals) > 1 else 0.0
            cvar_low, cvar_high = bootstrap_ci(
                cvar_vals, n_resamples=1000, alpha=0.05, seed=20260510
            )
            row["cvar_mean"] = cvar_mean
            row["cvar_std"] = cvar_std
            row["cvar_ci_low"] = cvar_low
            row["cvar_ci_high"] = cvar_high

            row["n_seeds"] = n
            summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "budget_sweep_with_ci.csv", index=False)
    plot_return_curves_with_ci(summary_df, out_dir / config.figures_subdir)
    return summary_df


def targets_sensitivity_multi_seed(
    config: Config,
    scale_factors: list[float] | None = None,
    n_seeds: int = 15,
) -> pd.DataFrame:
    """Run a paired sensitivity sweep over the per-product target scale.

    For each seed, the targets-independent parts of the instance (channels,
    products, alignment, ZIP parameters, overlap, macro paths, CLTV) are
    generated once and shared across the ``scale_factors`` grid; only the
    per-product floor dict ``targets`` is rescaled from
    :data:`DEFAULT_TARGETS` via ``round(v * scale_factor)`` and clamped at
    zero. All four solvers in :data:`SOLVER_NAMES` are run for each
    ``(seed, scale_factor)`` pair, allowing the headline solver ranking and
    feasibility to be inspected as the per-product floors tighten or relax.

    Side effects:
        Writes ``targets_sensitivity_multi_seed_raw.csv`` (per-seed rows)
        and ``targets_sensitivity_with_ci.csv`` (aggregated CI rows plus a
        ``feasibility_rate`` column) under ``config.results_dir``.

    Args:
        config: Pipeline configuration. Per-seed runs override
            ``config.seed``; all other fields, including ``budget``, are
            inherited so the budget cap stays at the headline value while
            targets vary.
        scale_factors: Multipliers applied to :data:`DEFAULT_TARGETS`.
            Defaults to ``[0.5, 1.0, 2.0]``.
        n_seeds: Number of independent seeds.

    Returns:
        Aggregated CI DataFrame (one row per ``scale_factor x solver``)
        with parametric ``z=1.96`` CIs for ``expected_return`` and
        ``risk_adjusted_value``, a 1000-resample percentile bootstrap CI
        for ``cvar`` (seed ``20260428``), and a ``feasibility_rate`` column
        giving the share of seeds in which ``targets_met`` is ``True``.
    """
    if scale_factors is None:
        scale_factors = [0.5, 1.0, 2.0]

    from ..data.benchmarks import DEFAULT_TARGETS

    raw_rows: list[dict] = []
    for seed in range(1, int(n_seeds) + 1):
        cfg_s = Config(**{**config.__dict__, "seed": int(seed)})
        seeds = cfg_s.child_seeds(2)
        inst = generate_instance(cfg_s)
        paths = sample_macro_paths(cfg_s.n_macro_scenarios, cfg_s.horizon_months, seed=seeds[1])
        cltv = compute_cltv_montecarlo(inst["products"], paths, cfg_s)

        for f in scale_factors:
            targets = {k: max(0, round(v * float(f))) for k, v in DEFAULT_TARGETS.items()}
            total_targets = int(sum(targets.values()))
            inst_f = {**inst, "targets": targets}
            for name in SOLVER_NAMES:
                res = _run_one_solver(name, inst_f, cltv, cfg_s)
                m = evaluate_strategy(
                    res.X,
                    inst_f["channels"],
                    inst_f["products"],
                    inst_f["zip_params"],
                    inst_f["overlap"],
                    cltv,
                    cfg_s,
                    targets=inst_f["targets"],
                )
                feasible_solver = bool(getattr(res, "feasible", True))
                raw_rows.append(
                    {
                        "seed": int(seed),
                        "scale_factor": float(f),
                        "total_targets": total_targets,
                        "solver": name,
                        "expected_return": float(m["expected_return"]),
                        "cvar": float(m["cvar"]),
                        "risk_adjusted_value": float(m["risk_adjusted_value"]),
                        "total_cost": float(m["total_cost"]),
                        "n_total_placements": int(m["n_total_placements"]),
                        "targets_met": bool(m["targets_met"] and feasible_solver),
                    }
                )

        print(
            f"[targets sensitivity sweep] finished seed {seed}/{int(n_seeds)}",
            flush=True,
        )

    raw_df = pd.DataFrame(raw_rows)

    out_dir = Path(config.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(out_dir / "targets_sensitivity_multi_seed_raw.csv", index=False)

    n = int(n_seeds)
    z = 1.96
    parametric_metrics = ["expected_return", "risk_adjusted_value"]
    summary_rows: list[dict] = []
    for f in scale_factors:
        total_targets = int(
            sum(max(0, round(v * float(f))) for v in DEFAULT_TARGETS.values())
        )
        for solver in SOLVER_NAMES:
            sub = raw_df[
                (raw_df["scale_factor"] == float(f)) & (raw_df["solver"] == solver)
            ]
            row: dict = {
                "scale_factor": float(f),
                "total_targets": total_targets,
                "solver": solver,
            }
            for metric in parametric_metrics:
                vals = sub[metric].to_numpy(dtype=float)
                mean = float(vals.mean()) if len(vals) > 0 else float("nan")
                std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                half_width = z * std / np.sqrt(n) if n > 0 else 0.0
                row[f"{metric}_mean"] = mean
                row[f"{metric}_std"] = std
                row[f"{metric}_ci_low"] = mean - half_width
                row[f"{metric}_ci_high"] = mean + half_width

            cvar_vals = sub["cvar"].to_numpy(dtype=float)
            cvar_mean = float(cvar_vals.mean()) if len(cvar_vals) > 0 else float("nan")
            cvar_std = float(cvar_vals.std(ddof=1)) if len(cvar_vals) > 1 else 0.0
            cvar_low, cvar_high = bootstrap_ci(
                cvar_vals, n_resamples=1000, alpha=0.05, seed=20260428
            )
            row["cvar_mean"] = cvar_mean
            row["cvar_std"] = cvar_std
            row["cvar_ci_low"] = cvar_low
            row["cvar_ci_high"] = cvar_high

            feas_vals = sub["targets_met"].to_numpy(dtype=bool)
            row["feasibility_rate"] = (
                float(feas_vals.mean()) if len(feas_vals) > 0 else float("nan")
            )
            row["n_seeds"] = n
            summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "targets_sensitivity_with_ci.csv", index=False)
    return summary_df
