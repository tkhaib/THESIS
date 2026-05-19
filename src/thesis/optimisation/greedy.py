"""Marginal-gain greedy heuristic with a two-phase value-then-target structure."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import Config
from ..model.return_function import _zeta_matrix


@dataclass
class GreedyResult:
    """Container for the greedy solver's output.

    Attributes:
        X: Integer placement matrix.
        objective_value: Risk-adjusted objective ``E[R] - gamma * CVaR``.
        expected_return: ``E[R(X)]`` (RUB).
        cvar: CVaR of losses (RUB).
        solve_time_seconds: Wall-clock time.
        n_iterations: Total number of placements added.
        feasible: Whether per-product target floors were satisfied.
        total_cost: Total spend implied by ``X`` (RUB).
        n_total_placements: ``X.sum()``.
        metadata: Free-form solver metadata.
    """

    X: np.ndarray
    objective_value: float
    expected_return: float
    cvar: float
    solve_time_seconds: float
    n_iterations: int
    feasible: bool
    total_cost: float
    n_total_placements: int
    metadata: dict = field(default_factory=dict)


class _ReturnCache:
    """Incremental cache of the per-channel quantities driving ``R(X)``.

    Keeps the current placement matrix and the bookkeeping needed to
    evaluate the objective and its marginal gains in vectorised form,
    without re-running the full return function after every placement.

    Attributes:
        cfg: Active :class:`Config`.
        eta: Per-channel engagement rates, shape ``(n,)``.
        s: Per-channel subscriber counts, shape ``(n,)``.
        v: Per-channel views per post, shape ``(n,)``.
        cost: Per-channel cost per post, shape ``(n,)``.
        O: Original overlap matrix.
        O_off: Off-diagonal copy of ``O`` (diagonal zeroed).
        pids: Ordered product ids.
        pi: Per-product baseline conversion intensity, shape ``(m,)``.
        zeta: ``(n, m)`` structural-zero matrix.
        gamma: Engagement-saturation exponent.
        g_eta: ``eta ** gamma``, shape ``(n,)``.
        cltv: ``(m, K)`` CLTV array.
        K: Number of macro paths.
        n: Number of channels.
        m: Number of products.
        X: Current integer placement matrix, shape ``(n, m)``.
        x_i: Per-channel total posts, shape ``(n,)``.
        E_i: Per-channel effective reach, shape ``(n,)``.
        ext_into_j: External reach mass into each channel, shape ``(n,)``.
        acq_per_p: Per-product expected acquisitions, shape ``(m,)``.
        cost_total: Running spend (RUB).
        omega: Per-channel overlap-deflation factor, shape ``(n,)``.
    """

    def __init__(
        self,
        channels: pd.DataFrame,
        products: pd.DataFrame,
        zip_params: pd.DataFrame,
        overlap_matrix: np.ndarray,
        cltv_montecarlo: np.ndarray,
        config: Config,
    ):
        """Initialise the cache from instance tables and a config.

        Args:
            channels: Channel table.
            products: Product catalogue.
            zip_params: ZIP parameter table indexed by
                ``(channel_id, product_id)``.
            overlap_matrix: Square overlap matrix.
            cltv_montecarlo: ``(n_products, K)`` CLTV array.
            config: Pipeline configuration; honours
                ``gamma_engagement``, ``risk_aversion``, ``cvar_alpha``.
        """
        self.cfg = config
        self.eta = channels["engagement_rate"].to_numpy().astype(float)
        self.s = channels["subscribers"].to_numpy().astype(float)
        self.v = channels["views_per_post"].to_numpy().astype(float)
        self.cost = channels["cost_per_post"].to_numpy().astype(float)
        self.O = overlap_matrix
        self.O_off = overlap_matrix.copy()
        np.fill_diagonal(self.O_off, 0.0)
        pids = list(products["product_id"])
        self.pids = pids
        self.pi = products["pi_baseline"].to_numpy().astype(float)
        self.zeta = _zeta_matrix(zip_params, channels, pids)
        self.gamma = config.gamma_engagement
        self.g_eta = np.power(self.eta, self.gamma)

        self.cltv = cltv_montecarlo
        self.K = cltv_montecarlo.shape[1]

        n = len(channels)
        m = len(products)
        self.n = n
        self.m = m
        self.X = np.zeros((n, m), dtype=int)
        self.x_i = np.zeros(n, dtype=int)
        self.E_i = np.zeros(n, dtype=float)
        self.ext_into_j = np.zeros(n, dtype=float)
        self.acq_per_p = np.zeros(m, dtype=float)
        self.cost_total = 0.0

        self.omega = np.ones(n, dtype=float)

    def recompute_acq(self) -> None:
        """Refresh ``omega`` and ``acq_per_p`` from the current ``X`` and reach state.

        Recomputes the overlap-deflation factor and the per-product
        expected acquisitions from cached per-channel reach and external
        mass; must be called after any mutation to ``X`` / ``x_i`` /
        ``E_i`` / ``ext_into_j``.
        """
        self.omega = np.clip(1.0 - self.ext_into_j / np.maximum(self.s, 1.0), 0.0, 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(
                self.x_i[:, None] > 0,
                self.X / np.maximum(self.x_i[:, None], 1),
                0.0,
            )
        per_chan_factor = self.E_i * self.g_eta * self.omega
        per_chan = (1.0 - self.zeta) * share * per_chan_factor[:, None]
        self.acq_per_p = self.pi * per_chan.sum(axis=0)

    def add_placement(self, i: int, p: int) -> None:
        """Apply a single ``(channel=i, product=p)`` placement to the cache.

        Updates ``X``, ``x_i``, ``E_i``, ``ext_into_j`` and ``cost_total``
        in place. Call :meth:`recompute_acq` afterwards to refresh
        ``omega`` and ``acq_per_p``.

        Args:
            i: Channel index.
            p: Product index.
        """
        E_old = self.E_i[i]
        self.x_i[i] += 1
        self.X[i, p] += 1
        self.E_i[i] = self.s[i] * (1.0 - (1.0 - self.eta[i]) ** self.x_i[i])
        self.ext_into_j += self.O_off[:, i] * (self.E_i[i] - E_old)
        self.cost_total += self.cost[i]

    def per_path_returns(self) -> np.ndarray:
        """Per-macro-path profit vector at the current state.

        Returns:
            Array of length ``K`` with ``acq_per_p @ cltv - cost_total``
            evaluated path by path.
        """
        return self.acq_per_p @ self.cltv - self.cost_total

    def objective(self) -> tuple[float, float, float]:
        """Evaluate the risk-adjusted objective and its two components.

        Returns:
            Tuple ``(J, expected_return, cvar)`` where
            ``J = E[R] - risk_aversion * CVaR`` is computed from the
            per-path returns at the current state.
        """
        rs = self.per_path_returns()
        mean_r = float(rs.mean())
        cvar, _ = _cvar_from_returns(rs, self.cfg.cvar_alpha)
        J = mean_r - self.cfg.risk_aversion * cvar
        return J, mean_r, cvar

    def all_marginals(
        self, candidate_p: np.ndarray | None = None, return_delta_acq: bool = False
    ) -> (
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ):
        """Vectorised marginal gains for every candidate ``(channel, product)``.

        Computes the change in ``J``, ``E[R]`` and ``CVaR`` from adding
        exactly one placement at each candidate ``(i, p)``. The per-path
        return tensor is built without mutating the cache; cross-channel
        overlap effects through ``omega`` are tracked exactly.

        Args:
            candidate_p: Boolean mask of length ``m`` restricting the
                candidate product columns. ``None`` enumerates all
                products.
            return_delta_acq: If ``True``, also return the full
                ``(n, m_eff, m)`` acquisition-change tensor used by the
                target-repair score.

        Returns:
            Tuple ``(delta_J, delta_ER, delta_CVaR, prods_idx)`` (or the
            same tuple extended with ``delta_acq`` when
            ``return_delta_acq`` is true), where ``prods_idx`` lists the
            actual product indices that the second axis refers to.
        """
        if candidate_p is None:
            prods_idx = np.arange(self.m, dtype=int)
        else:
            prods_idx = np.where(candidate_p)[0]
        m_eff = prods_idx.size

        new_xi = self.x_i + 1
        new_Ei = self.s * (1.0 - (1.0 - self.eta) ** new_xi)
        delta_Ei = new_Ei - self.E_i

        new_ext = self.ext_into_j[None, :] + self.O_off.T * delta_Ei[:, None]
        new_omega = np.clip(1.0 - new_ext / np.maximum(self.s, 1.0)[None, :], 0.0, 1.0)

        with np.errstate(invalid="ignore", divide="ignore"):
            share_old = np.where(
                self.x_i[:, None] > 0,
                self.X / np.maximum(self.x_i[:, None], 1),
                0.0,
            )
        old_factor_j = self.E_i * self.g_eta * self.omega
        contribution_old = (1.0 - self.zeta) * share_old * old_factor_j[:, None]

        new_factor_other = (self.E_i * self.g_eta)[None, :] * new_omega
        delta_factor_other = new_factor_other - old_factor_j[None, :]

        weighted = (1.0 - self.zeta) * share_old
        delta_other_all = delta_factor_other @ weighted
        diag_factor = (self.E_i * self.g_eta) * new_omega.diagonal() - old_factor_j
        delta_other = delta_other_all - weighted * diag_factor[:, None]

        share_new_base = self.X.astype(float) / new_xi[:, None]

        f_i_new = new_Ei * self.g_eta * new_omega.diagonal()

        base_self = (1.0 - self.zeta) * share_new_base * f_i_new[:, None]
        extra_per_pcand = (1.0 - self.zeta) * (f_i_new / new_xi)[:, None]

        delta_self_base = base_self - contribution_old

        delta_other_e = delta_other[:, None, :].repeat(m_eff, axis=1)
        delta_self_e = delta_self_base[:, None, :].repeat(m_eff, axis=1)
        delta_acq_no_extra = delta_other_e + delta_self_e
        for k, p_cand in enumerate(prods_idx):
            delta_acq_no_extra[:, k, p_cand] += extra_per_pcand[:, p_cand]
        delta_acq = delta_acq_no_extra * self.pi[None, None, :]

        new_acq = self.acq_per_p[None, None, :] + delta_acq
        new_per_path = np.einsum("ipq,qk->ipk", new_acq, self.cltv) - (
            self.cost_total + self.cost[:, None, None]
        )

        new_mean = new_per_path.mean(axis=2)
        new_cvar = _cvar_array(new_per_path, self.cfg.cvar_alpha)
        new_J = new_mean - self.cfg.risk_aversion * new_cvar

        cur_J, cur_ER, cur_CVaR = self.objective()
        if return_delta_acq:
            return (
                new_J - cur_J,
                new_mean - cur_ER,
                new_cvar - cur_CVaR,
                prods_idx,
                delta_acq,
            )
        return new_J - cur_J, new_mean - cur_ER, new_cvar - cur_CVaR, prods_idx


def _cvar_from_returns(returns: np.ndarray, alpha: float) -> tuple[float, float]:
    """Compute ``CVaR_alpha`` and ``VaR_alpha`` of losses from a 1-D returns vector.

    Losses are defined as ``-returns``; the empirical ``alpha``-quantile
    of losses (with ``method='higher'``) defines ``VaR`` and the mean of
    the upper tail defines ``CVaR``. Empty tails fall back to ``VaR``.

    Args:
        returns: Per-path profit values (RUB), any shape.
        alpha: Tail probability in ``(0, 1)``.

    Returns:
        Tuple ``(cvar, var)`` in RUB.
    """
    losses = -np.asarray(returns, dtype=float).ravel()
    var = float(np.quantile(losses, alpha, method="higher"))
    tail = losses[losses >= var]
    if tail.size == 0:
        return var, var
    return float(tail.mean()), var


def _cvar_array(returns_3d: np.ndarray, alpha: float) -> np.ndarray:
    """Vectorised ``CVaR_alpha`` of losses along the last axis of ``returns_3d``.

    Sorts per-path losses in place along the trailing axis and averages
    the top ``ceil(alpha * K)`` entries.

    Args:
        returns_3d: Array of returns; the last axis is the path axis.
        alpha: Tail probability in ``(0, 1)``.

    Returns:
        Array with the last axis collapsed, holding empirical CVaR
        values.
    """
    losses = -returns_3d
    K = losses.shape[-1]
    sorted_l = np.sort(losses, axis=-1)
    idx = int(np.ceil(alpha * K)) - 1
    idx = max(idx, 0)
    tail = sorted_l[..., idx:]
    return tail.mean(axis=-1)


def solve_greedy(
    channels: pd.DataFrame,
    products: pd.DataFrame,
    zip_params: pd.DataFrame,
    overlap_matrix: np.ndarray,
    cltv_montecarlo: np.ndarray,
    config: Config,
    targets: dict[str, int] | None = None,
) -> GreedyResult:
    """Greedy heuristic with CVaR-aware marginal gains.

    Iteratively adds the (channel, product) placement that maximises the
    marginal gain in ``E[R] - gamma * CVaR`` subject to the budget. After
    the unconstrained pass, a target-repair phase adds placements to clear
    any unmet per-product floors. See Section 4.4 of the thesis manuscript.

    Args:
        channels: Channel table.
        products: Product catalogue.
        zip_params: ZIP parameter table indexed by ``(channel_id, product_id)``.
        overlap_matrix: Square overlap matrix.
        cltv_montecarlo: ``(n_products, K)`` CLTV array.
        config: Pipeline configuration; honours ``budget``,
            ``risk_aversion``, ``cvar_alpha``, ``greedy_max_iterations``,
            ``greedy_min_marginal_value``.
        targets: Optional per-product acquisition floors.

    Returns:
        :class:`GreedyResult` with the integer placement matrix.
    """
    t0 = time.time()
    cache = _ReturnCache(channels, products, zip_params, overlap_matrix, cltv_montecarlo, config)
    cache.recompute_acq()
    cost = cache.cost
    pids = cache.pids

    budget = config.budget
    n_iters = 0
    max_iters = config.greedy_max_iterations

    while n_iters < max_iters:
        delta_J, _, _, prods_idx = cache.all_marginals()
        affordable = cost <= (budget - cache.cost_total) + 1e-9
        delta_J[~affordable, :] = -np.inf
        flat_idx = int(np.nanargmax(delta_J))
        i = flat_idx // delta_J.shape[1]
        p_eff = flat_idx % delta_J.shape[1]
        p = int(prods_idx[p_eff])
        best_gain = float(delta_J[i, p_eff])
        if best_gain <= config.greedy_min_marginal_value:
            break
        cache.add_placement(int(i), p)
        cache.recompute_acq()
        n_iters += 1

    targets_met = True
    if targets is not None:
        target_vec = np.array([targets.get(pid, 0) for pid in pids], dtype=float)
        cache.recompute_acq()
        cumulative_j_loss = 0.0
        while True:
            shortfall = target_vec - cache.acq_per_p
            below = shortfall > 1e-6
            if not below.any():
                break
            delta_J, _, _, prods_idx, delta_acq = cache.all_marginals(
                candidate_p=below, return_delta_acq=True
            )
            affordable = cost <= (budget - cache.cost_total) + 1e-9
            n_eff = delta_acq.shape[0]
            m_eff = delta_acq.shape[1]
            score = np.full((n_eff, m_eff), -np.inf, dtype=float)
            for k, p_cand in enumerate(prods_idx):
                gain = delta_acq[:, k, p_cand]
                pos = gain > 1e-9
                with np.errstate(invalid="ignore", divide="ignore"):
                    s = np.where(
                        pos & affordable & (cost > 0),
                        gain / cost,
                        -np.inf,
                    )
                score[:, k] = s
            if not np.isfinite(score).any():
                targets_met = False
                break
            flat_idx = int(np.nanargmax(score))
            i = flat_idx // m_eff
            p_eff = flat_idx % m_eff
            p = int(prods_idx[p_eff])
            chosen_delta_J = float(delta_J[i, p_eff])
            if chosen_delta_J < 0:
                prospective_loss = cumulative_j_loss + (-chosen_delta_J)
                if prospective_loss > config.greedy_phase2_max_j_loss:
                    targets_met = False
                    break
                cumulative_j_loss = prospective_loss
            cache.add_placement(int(i), p)
            cache.recompute_acq()
            n_iters += 1
            if n_iters >= max_iters:
                targets_met = False
                break

    cache.recompute_acq()
    J, ER, cvar = cache.objective()

    return GreedyResult(
        X=cache.X,
        objective_value=float(J),
        expected_return=float(ER),
        cvar=float(cvar),
        solve_time_seconds=float(time.time() - t0),
        n_iterations=n_iters,
        feasible=bool(targets_met),
        total_cost=float(cache.cost_total),
        n_total_placements=int(cache.X.sum()),
    )
