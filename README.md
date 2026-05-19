# thesis-telegram-budget

Advertising-budget allocation across Telegram channels for a retail bank, with a
fair-value objective penalised by CVaR. Companion code to the accompanying thesis.

## Requirements

- Python 3.11+
- See `requirements.txt` for dependencies

## Installation

```
pip install -r requirements.txt
pip install -e .
```

## Reproducing experiments

| command                                | writes (under `results/`)                                                          |
| ---                                    | ---                                                                                |
| `thesis main-multi --n-seeds 15`       | `main_results_multi_seed_raw.csv`, `main_results_with_ci.csv`                      |
| `thesis budget-multi --n-seeds 15`     | `budget_sweep_*.csv` + `figures/fig02b_return_curves_with_ci.{pdf,png}`            |
| `thesis frontier-multi --n-seeds 15`   | `efficient_frontier_*.csv` + `figures/fig03b_efficient_frontier_with_ci.{pdf,png}` |

The three remaining sweeps are not on the CLI; invoke them from Python:

```
python3 -c "
from thesis.config import Config
from thesis.experiments.sensitivity import (
    sensitivity_gamma_engagement_multi_seed,
    sensitivity_discount_rate_multi_seed,
)
from thesis.experiments.main_results import targets_sensitivity_multi_seed

cfg = Config()
sensitivity_gamma_engagement_multi_seed(cfg)   # results/gamma_engagement_*.csv
targets_sensitivity_multi_seed(cfg)            # results/targets_sensitivity_*.csv
sensitivity_discount_rate_multi_seed(cfg)      # results/discount_rate_*.csv
"
```

Default per-sweep wall-clock at `n_seeds = 15` on a recent laptop: main 8 min,
budget 60 min, frontier 35 min, beta 30 min, targets 25 min, discount 25 min.

## Repository structure

```
src/thesis/
  config.py              Pipeline configuration dataclass (the central case)
  cltv/compute.py        Monthly-discounted CLTV under macro Monte Carlo
  data/
    benchmarks.py        Product catalogue, default targets, macro priors
    macro.py             AR(1) macro-state sampler
    synthetic.py         Channels, alignment, ZIP parameters, overlap, targets
  evaluation/
    metrics.py           evaluate_strategy, bootstrap_ci
    plots.py             Figure-generation routines
    plot_style.py        Shared matplotlib settings
  experiments/
    main_results.py      Headline run, budget sweep, target-scale sweep
    sensitivity.py       Efficient frontier, beta sweep, discount-rate sweep
    runner.py            Typer CLI (the `thesis` console script)
  model/
    conversion.py        ZIP intensity primitives
    return_function.py   E[R(X)] and per-path returns
  optimisation/
    baselines.py         Uniform and proportional allocators
    greedy.py            Marginal-gain greedy heuristic
    relaxation.py        CVXPY convex relaxation plus integer projection
    saa.py               Sample-average CVaR primitives
results/                 Per-seed raw CSVs, aggregated CI CSVs, and PDF/PNG figures
tests/                   Pytest suite for solvers, metrics, generators
pyproject.toml           Build, dependencies, console script
requirements.txt         Pinned dependency list
```

## Tests

```
pytest -q
```
