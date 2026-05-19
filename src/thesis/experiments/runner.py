"""Typer CLI driver that dispatches the multi-seed experiments."""

from __future__ import annotations

import time

import typer
from rich.console import Console

from ..config import Config
from .main_results import run_budget_sweep_multi_seed, run_main_results_multi_seed
from .sensitivity import sensitivity_efficient_frontier_multi_seed

app = typer.Typer(add_completion=False, help="Thesis pipeline driver")
console = Console()


def _print_header(title: str) -> None:
    """Print a rich rule-style section header to the console.

    Args:
        title: Title text rendered between horizontal rules.
    """
    console.rule(f"[bold cyan]{title}")


@app.command(name="main-multi")
def main_multi(n_seeds: int = typer.Option(15, "--n-seeds", help="Number of seeds")):
    """Run the headline experiment across ``n_seeds`` independent seeds.

    Args:
        n_seeds: Number of seeds to draw. Default 60.
    """
    cfg = Config()
    _print_header(f"main multi-seed (n_seeds={n_seeds})")
    t0 = time.time()
    df = run_main_results_multi_seed(cfg, n_seeds=n_seeds)
    console.print(df.to_string())
    console.print(f"[green]main-multi completed in {time.time() - t0:.1f}s")


@app.command(name="budget-multi")
def budget_multi(n_seeds: int = typer.Option(15, "--n-seeds", help="Number of seeds")):
    """Run the budget sweep across ``n_seeds`` independent seeds.

    Args:
        n_seeds: Number of seeds to draw. Default 60.
    """
    cfg = Config()
    _print_header(f"budget sweep multi-seed (n_seeds={n_seeds})")
    t0 = time.time()
    df = run_budget_sweep_multi_seed(cfg, n_seeds=n_seeds)
    console.print(df.to_string())
    console.print(f"[green]budget-multi completed in {time.time() - t0:.1f}s")


@app.command(name="frontier-multi")
def frontier_multi(n_seeds: int = typer.Option(15, "--n-seeds", help="Number of seeds")):
    """Run the efficient-frontier sweep across ``n_seeds`` independent seeds.

    Args:
        n_seeds: Number of seeds to draw. Default 60.
    """
    cfg = Config()
    _print_header(f"efficient frontier multi-seed (n_seeds={n_seeds})")
    t0 = time.time()
    df = sensitivity_efficient_frontier_multi_seed(cfg, n_seeds=n_seeds)
    console.print(df.to_string())
    console.print(f"[green]frontier-multi completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    app()
