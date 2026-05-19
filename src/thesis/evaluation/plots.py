"""Figure-generation routines for the thesis experiments and sensitivity sweeps."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .plot_style import COLOURS, PRODUCT_PALETTE, apply_thesis_style


def _ensure_dir(path: Path) -> None:
    """Create ``path`` (and any parents) if it does not already exist.

    Args:
        path: Directory to create.
    """
    path.mkdir(parents=True, exist_ok=True)


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    """Save ``fig`` as both PNG (300 dpi) and PDF under ``out_dir/stem.*``.

    The output directory is created if missing and the figure is closed
    after saving.

    Args:
        fig: Matplotlib figure to save.
        out_dir: Destination directory.
        stem: File stem; ``.png`` and ``.pdf`` are appended automatically.
    """
    _ensure_dir(out_dir)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_allocation_by_topic(
    X: np.ndarray,
    channels: pd.DataFrame,
    products: pd.DataFrame,
    out_dir: Path | str,
    stem: str = "fig01_allocation",
) -> Path:
    """Render the stacked bar chart of spend per topic and product.

    Args:
        X: Integer placement matrix, shape ``(n_channels, n_products)``.
        channels: Channel table; uses ``cost_per_post`` and ``topic``.
        products: Product catalogue; uses ``product_id`` and ``name``.
        out_dir: Destination directory for the saved figure.
        stem: File stem (defaults to ``"fig01_allocation"``).

    Returns:
        Path to the generated PNG file.
    """
    apply_thesis_style()
    out_dir = Path(out_dir)
    cost = channels["cost_per_post"].to_numpy()
    topic = channels["topic"].to_numpy()
    pids = list(products["product_id"])
    pnames = list(products["name"])

    topics_unique = sorted(set(topic))
    spend = np.zeros((len(topics_unique), len(pids)))
    for t_idx, t in enumerate(topics_unique):
        mask = topic == t
        spend[t_idx, :] = (cost[mask, None] * X[mask, :]).sum(axis=0)

    fig, ax = plt.subplots()
    bottom = np.zeros(len(topics_unique))
    for p_idx, _pid in enumerate(pids):
        ax.bar(
            topics_unique,
            spend[:, p_idx] / 1e6,
            bottom=bottom / 1e6,
            color=PRODUCT_PALETTE[p_idx % len(PRODUCT_PALETTE)],
            label=pnames[p_idx],
            edgecolor="white",
            linewidth=0.5,
        )
        bottom += spend[:, p_idx]

    ax.set_xlabel("Channel topic")
    ax.set_ylabel("Spend (million RUB)")
    ax.set_title("Budget allocation by channel topic and product (relaxation solver)")
    ax.legend(title="Product", loc="upper right", frameon=False)
    plt.xticks(rotation=20, ha="right")
    _save(fig, out_dir, stem)
    return out_dir / f"{stem}.png"


def plot_return_curves(
    df: pd.DataFrame,
    out_dir: Path | str,
    stem: str = "fig02_return_curves",
) -> Path:
    """Render the single-seed expected-return-vs-budget curves per solver.

    Args:
        df: Long-format DataFrame with columns ``budget``, ``solver``,
            ``expected_return``.
        out_dir: Destination directory for the saved figure.
        stem: File stem (defaults to ``"fig02_return_curves"``).

    Returns:
        Path to the generated PNG file.
    """
    apply_thesis_style()
    out_dir = Path(out_dir)
    fig, ax = plt.subplots()
    solvers = list(df["solver"].unique())
    for s in solvers:
        sub = df[df["solver"] == s].sort_values("budget")
        ax.plot(
            sub["budget"] / 1e6,
            sub["expected_return"] / 1e6,
            marker="o",
            color=COLOURS.get(s, "#888888"),
            label=s,
            linewidth=2.0,
        )
    ax.set_xlabel("Budget (million RUB)")
    ax.set_ylabel(r"Expected return $\mathbb{E}[R(\mathbf{X})]$ (million RUB)")
    ax.set_title("Expected return vs budget by solver")
    ax.axhline(0, color="grey", linewidth=0.6, linestyle="--")
    ax.legend(loc="best", frameon=False)
    _save(fig, out_dir, stem)
    return out_dir / f"{stem}.png"


def plot_return_curves_with_ci(
    df_with_ci: pd.DataFrame,
    out_dir: Path | str,
    stem: str = "fig02b_return_curves_with_ci",
) -> Path:
    """Render the multi-seed expected-return-vs-budget curves with CI bands.

    Args:
        df_with_ci: Aggregated DataFrame with columns ``budget``,
            ``solver``, ``expected_return_mean``, ``expected_return_ci_low``,
            ``expected_return_ci_high``.
        out_dir: Destination directory for the saved figure.
        stem: File stem (defaults to ``"fig02b_return_curves_with_ci"``).

    Returns:
        Path to the generated PNG file.
    """
    apply_thesis_style()
    out_dir = Path(out_dir)
    fig, ax = plt.subplots()
    solvers = list(df_with_ci["solver"].unique())
    for s in solvers:
        sub = df_with_ci[df_with_ci["solver"] == s].sort_values("budget")
        budgets = sub["budget"].to_numpy() / 1e6
        mean = sub["expected_return_mean"].to_numpy() / 1e6
        low = sub["expected_return_ci_low"].to_numpy() / 1e6
        high = sub["expected_return_ci_high"].to_numpy() / 1e6
        colour = COLOURS.get(s, "#888888")
        ax.plot(
            budgets,
            mean,
            marker="o",
            color=colour,
            label=s,
            linewidth=2.0,
        )
        ax.fill_between(budgets, low, high, color=colour, alpha=0.2, linewidth=0)
    ax.set_xlabel("Budget (million RUB)")
    ax.set_ylabel(r"Expected return $\mathbb{E}[R(\mathbf{X})]$ (million RUB)")
    ax.set_title("Expected return vs budget by solver (95% CI)")
    ax.axhline(0, color="grey", linewidth=0.6, linestyle="--")
    ax.legend(loc="best", frameon=False)
    _save(fig, out_dir, stem)
    return out_dir / f"{stem}.png"


def plot_efficient_frontier(
    df: pd.DataFrame,
    out_dir: Path | str,
    stem: str = "fig03_efficient_frontier",
) -> Path:
    """Render the single-seed efficient frontier in the ``(E[R], CVaR)`` plane.

    Args:
        df: Long-format DataFrame with columns ``risk_aversion``,
            ``solver``, ``expected_return``, ``cvar``.
        out_dir: Destination directory for the saved figure.
        stem: File stem (defaults to ``"fig03_efficient_frontier"``).

    Returns:
        Path to the generated PNG file.
    """
    apply_thesis_style()
    out_dir = Path(out_dir)
    fig, ax = plt.subplots()
    solvers = list(df["solver"].unique())
    for s in solvers:
        sub = df[df["solver"] == s].sort_values("risk_aversion")
        ax.plot(
            sub["expected_return"] / 1e6,
            sub["cvar"] / 1e6,
            marker="o",
            color=COLOURS.get(s, "#888888"),
            label=s,
            linewidth=2.0,
        )
        for _, row in sub.iterrows():
            ax.annotate(
                rf"$\gamma$={row['risk_aversion']:g}",
                (row["expected_return"] / 1e6, row["cvar"] / 1e6),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
            )

    ax.set_xlabel(r"Expected return $\mathbb{E}[R]$ (million RUB)")
    ax.set_ylabel(r"$\mathrm{CVaR}_{0.95}$ of loss (million RUB)")
    ax.set_title("Efficient frontier: tail loss vs expected return")
    ax.legend(loc="best", frameon=False)
    _save(fig, out_dir, stem)
    return out_dir / f"{stem}.png"


def plot_efficient_frontier_with_ci(
    df_with_ci: pd.DataFrame,
    out_dir: Path | str,
    stem: str = "fig03b_efficient_frontier_with_ci",
) -> Path:
    """Render the multi-seed efficient frontier with horizontal and vertical error bars.

    Error bars are derived from the precomputed parametric CI for
    ``expected_return`` and the bootstrap CI for ``cvar``.

    Args:
        df_with_ci: Aggregated DataFrame with columns ``risk_aversion``,
            ``solver``, and the ``*_mean`` / ``*_ci_low`` / ``*_ci_high``
            triples for both ``expected_return`` and ``cvar``.
        out_dir: Destination directory for the saved figure.
        stem: File stem (defaults to ``"fig03b_efficient_frontier_with_ci"``).

    Returns:
        Path to the generated PNG file.
    """
    apply_thesis_style()
    out_dir = Path(out_dir)
    fig, ax = plt.subplots()
    solvers = list(df_with_ci["solver"].unique())
    for s in solvers:
        sub = df_with_ci[df_with_ci["solver"] == s].sort_values("risk_aversion")
        x = sub["expected_return_mean"].to_numpy() / 1e6
        y = sub["cvar_mean"].to_numpy() / 1e6
        x_err_low = (sub["expected_return_mean"] - sub["expected_return_ci_low"]).to_numpy() / 1e6
        x_err_high = (sub["expected_return_ci_high"] - sub["expected_return_mean"]).to_numpy() / 1e6
        y_err_low = (sub["cvar_mean"] - sub["cvar_ci_low"]).to_numpy() / 1e6
        y_err_high = (sub["cvar_ci_high"] - sub["cvar_mean"]).to_numpy() / 1e6

        colour = COLOURS.get(s, "#888888")
        ax.errorbar(
            x,
            y,
            xerr=[x_err_low, x_err_high],
            yerr=[y_err_low, y_err_high],
            marker="o",
            color=colour,
            ecolor=colour,
            label=s,
            linewidth=2.0,
            capsize=3,
            elinewidth=1.0,
            alpha=0.7,
        )
        for _, row in sub.iterrows():
            ax.annotate(
                rf"$\gamma$={row['risk_aversion']:g}",
                (row["expected_return_mean"] / 1e6, row["cvar_mean"] / 1e6),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
            )

    ax.set_xlabel(r"Expected return $\mathbb{E}[R]$ (million RUB)")
    ax.set_ylabel(r"$\mathrm{CVaR}_{0.95}$ of loss (million RUB)")
    ax.set_title("Efficient frontier: tail loss vs expected return (95% CI)")
    ax.legend(loc="best", frameon=False)
    _save(fig, out_dir, stem)
    return out_dir / f"{stem}.png"


def plot_sensitivity_heatmaps(
    grids: dict[str, dict],
    out_dir: Path | str,
    stem: str = "fig04_sensitivity",
) -> Path:
    """Render the three sensitivity heatmaps side by side.

    Cell values are written as signed percentages of the central case;
    the diverging colormap is centred on zero with symmetric vmin/vmax.

    Args:
        grids: Mapping ``title -> grid dict`` with keys ``x_label``,
            ``y_label``, ``x_ticks``, ``y_ticks``, ``z``.
        out_dir: Destination directory for the saved figure.
        stem: File stem (defaults to ``"fig04_sensitivity"``).

    Returns:
        Path to the generated PNG file.
    """
    apply_thesis_style()
    out_dir = Path(out_dir)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    cmap = plt.cm.RdYlGn
    for ax, (title, g) in zip(axes, grids.items(), strict=False):
        z = np.asarray(g["z"], dtype=float)
        vmax = max(abs(z.min()), abs(z.max()), 1e-6)
        im = ax.imshow(
            z,
            cmap=cmap,
            vmin=-vmax,
            vmax=vmax,
            origin="lower",
            aspect="auto",
        )
        ax.set_xticks(range(len(g["x_ticks"])))
        ax.set_xticklabels([str(t) for t in g["x_ticks"]], rotation=30, ha="right")
        ax.set_yticks(range(len(g["y_ticks"])))
        ax.set_yticklabels([str(t) for t in g["y_ticks"]])
        ax.set_xlabel(g["x_label"])
        ax.set_ylabel(g["y_label"])
        ax.set_title(title)
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{z[i, j]:+.0%}",
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=8,
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(r"Sensitivity of $\mathbb{E}[R]$ (relative change vs central case)")
    fig.tight_layout()
    _save(fig, out_dir, stem)
    return out_dir / f"{stem}.png"
