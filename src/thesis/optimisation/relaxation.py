"""CVXPY convex relaxation, integer projection, and local-search post-processing."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import Config
from ..model.return_function import _zeta_matrix
from .greedy import _ReturnCache


@dataclass
class RelaxationResult:
    """Container for the convex-relaxation solver's output.

    Attributes:
        X: Integer placement matrix recovered after rounding + repair.
        X_relaxed: Continuous solution to the inner convex program.
        objective_value: Risk-adjusted objective evaluated at ``X``.
        expected_return: ``E[R(X)]`` (RUB).
        cvar: CVaR of losses (RUB).
        solve_time_seconds: Wall-clock time.
        n_swaps_in_local_search: Number of swaps accepted by the local search.
        feasible: Whether per-product target floors were satisfied.
        total_cost: Total spend implied by ``X`` (RUB).
        n_total_placements: ``X.sum()``.
        metadata: Solver status, relaxed objective, and other diagnostics.
    """

    X: np.ndarray
    X_relaxed: np.ndarray
    objective_value: float
    expected_return: float
    cvar: float
    solve_time_seconds: float
    n_swaps_in_local_search: int
    feasible: bool
    total_cost: float
    n_total_placements: int
    metadata: dict = field(default_factory=dict)


def _build_problem_data(
    channels: pd.DataFrame,
    products: pd.DataFrame,
    zip_params: pd.DataFrame,
    cltv_montecarlo: np.ndarray,
    config: Config,
) -> dict:
    """Pre-compute the constant arrays reused by the inner convex solve.

    Materialises the engagement, subscriber, cost, ``zeta`` and ``pi``
    arrays plus the multiplicative ``base = (1 - zeta) * pi * (g_eta *
    s)`` factor needed by :func:`_solve_convex_inner` so they are not
    rebuilt on every overlap iteration.

    Args:
        channels: Channel table.
        products: Product catalogue.
        zip_params: ZIP parameter table indexed by
            ``(channel_id, product_id)``.
        cltv_montecarlo: ``(n_products, K)`` CLTV array.
        config: Pipeline configuration; uses ``gamma_engagement``.

    Returns:
        Dict with keys ``eta, s, cost, pids, pi, zeta, g_eta, base,
        cltv, n, m, K``.
    """
    eta = channels["engagement_rate"].to_numpy().astype(float)
    s = channels["subscribers"].to_numpy().astype(float)
    cost = channels["cost_per_post"].to_numpy().astype(float)
    pids = list(products["product_id"])
    pi = products["pi_baseline"].to_numpy().astype(float)
    gamma_eta = config.gamma_engagement
    g_eta = np.power(eta, gamma_eta)
    zeta = _zeta_matrix(zip_params, channels, pids)

    base = (1.0 - zeta) * pi[None, :] * (g_eta * s)[:, None]
    return {
        "eta": eta,
        "s": s,
        "cost": cost,
        "pids": pids,
        "pi": pi,
        "zeta": zeta,
        "g_eta": g_eta,
        "base": base,
        "cltv": cltv_montecarlo,
        "n": len(channels),
        "m": len(products),
        "K": cltv_montecarlo.shape[1],
    }


def _solve_convex_inner(
    data: dict,
    omega: np.ndarray,
    targets: dict[str, int] | None,
    config: Config,
) -> tuple[np.ndarray, dict]:
    """Solve the inner convex program at fixed overlap-deflation ``omega``.

    Builds the CVXPY model that maximises ``E[R] - risk_aversion * CVaR``
    subject to the budget cap and per-product target floors, using the
    geometric-saturation surrogate ``sat = 1 - exp(-eta * X)`` and the
    Rockafellar-Uryasev linearisation of CVaR. Solvers are tried in the
    order given by ``config.solver`` with a CLARABEL/SCS/ECOS/MOSEK
    fallback chain.

    Args:
        data: Pre-computed problem data from :func:`_build_problem_data`.
        omega: Per-channel overlap-deflation factor, shape ``(n,)``.
        targets: Optional per-product acquisition floors.
        config: Pipeline configuration; honours ``budget``,
            ``risk_aversion``, ``cvar_alpha``, ``solver``,
            ``solver_max_iters``.

    Returns:
        Tuple ``(X_relaxed, info)`` where ``X_relaxed`` is the
        non-negative continuous solution (zeros on failure) and ``info``
        contains ``status``, ``objective`` and ``tau`` diagnostics.

    Raises:
        Exception: The last solver exception is re-raised if every
            attempted solver failed without producing any value.
    """
    import cvxpy as cp

    n, m, K = data["n"], data["m"], data["K"]
    eta = data["eta"]
    cost = data["cost"]
    base = data["base"]
    cltv = data["cltv"]
    pids = data["pids"]

    A_omega = base * omega[:, None]

    X = cp.Variable((n, m), nonneg=True)

    eta_col = eta[:, None]
    sat = 1.0 - cp.exp(-cp.multiply(eta_col, X))

    contrib = cp.multiply(A_omega, sat)
    acq_per_p = cp.sum(contrib, axis=0)

    per_path_revenue = acq_per_p @ cltv
    cost_total = cp.sum(cp.multiply(cost[:, None], X))
    per_path_returns = per_path_revenue - cost_total

    tau = cp.Variable()
    u = cp.Variable(K, nonneg=True)
    cvar_term = tau + cp.sum(u) / (K * (1.0 - config.cvar_alpha))

    cvar_constraints = [per_path_returns + tau + u >= 0]

    expected_R = cp.sum(per_path_returns) / K
    J = expected_R - config.risk_aversion * cvar_term

    constraints = []
    constraints.append(cost_total <= config.budget)

    if targets is not None:
        for j, pid in enumerate(pids):
            tgt = float(targets.get(pid, 0))
            if tgt > 0:
                constraints.append(acq_per_p[j] >= tgt)

    constraints.extend(cvar_constraints)

    problem = cp.Problem(cp.Maximize(J), constraints)

    installed = set(cp.installed_solvers())
    preferred = config.solver.upper()
    fallback_chain = [preferred] + [
        s for s in ["CLARABEL", "SCS", "ECOS", "MOSEK"] if s != preferred
    ]
    last_err: Exception | None = None
    for solver in fallback_chain:
        if solver not in installed:
            continue
        try:
            kwargs = {"verbose": False}
            if solver == "ECOS" or solver == "SCS":
                kwargs["max_iters"] = config.solver_max_iters
            problem.solve(solver=getattr(cp, solver), **kwargs)
            if X.value is not None:
                break
        except Exception as exc:
            last_err = exc
            continue
    if X.value is None and last_err is not None:
        raise last_err

    if X.value is None:
        return np.zeros((n, m), dtype=float), {
            "status": str(problem.status),
            "objective": None,
        }

    X_relaxed = np.maximum(X.value, 0.0)
    return X_relaxed, {
        "status": str(problem.status),
        "objective": float(problem.value) if problem.value is not None else None,
        "tau": float(tau.value) if tau.value is not None else None,
    }


def _omega_from_X(X: np.ndarray, data: dict, overlap_matrix: np.ndarray) -> np.ndarray:  # noqa: N802
    """Recompute the overlap-deflation factor ``omega`` from a candidate ``X``.

    Drives the fixed-point iteration that closes the loop between the
    inner convex program (which treats ``omega`` as constant) and the
    overlap correction (which depends on ``X``).

    Args:
        X: Continuous or integer placement matrix.
        data: Pre-computed problem data from :func:`_build_problem_data`.
        overlap_matrix: Square overlap matrix.

    Returns:
        Per-channel ``omega`` vector in ``[0, 1]``, shape ``(n,)``.
    """
    eta = data["eta"]
    s = data["s"]
    x_i = X.sum(axis=1)
    safe_eta = np.clip(eta, 1e-9, 1.0)
    E_i = s * (1.0 - np.exp(-safe_eta * x_i))
    O_off = overlap_matrix.copy()
    np.fill_diagonal(O_off, 0.0)
    ext = O_off @ E_i
    omega = np.clip(1.0 - ext / np.maximum(s, 1.0), 0.0, 1.0)
    return omega


def _local_swap_search(
    cache: _ReturnCache,
    config: Config,
    targets: dict[str, int] | None,
) -> int:
    """Polish the integer ``X`` by restricted neighbourhood swaps.

    Two move types are considered: in-channel product swaps (one post is
    moved between products on the same channel) and between-channel
    moves on the heaviest channel (one of its posts is reassigned to
    another channel). A swap is accepted only if it strictly improves
    ``J`` and preserves target feasibility. The search terminates when
    no improving move is found or
    ``config.relaxation_local_search_max_swaps`` is exhausted.

    Args:
        cache: :class:`_ReturnCache` initialised at the current ``X``.
        config: Pipeline configuration.
        targets: Optional per-product acquisition floors.

    Returns:
        Number of accepted swaps.
    """
    n, m = cache.n, cache.m
    cost = cache.cost
    n_swaps = 0
    max_swaps = config.relaxation_local_search_max_swaps
    pids = cache.pids
    target_vec = (
        np.array([targets.get(pid, 0) for pid in pids], dtype=float)
        if targets is not None
        else np.zeros(m, dtype=float)
    )

    while n_swaps < max_swaps:
        improved = False
        cur_J, _, _ = cache.objective()

        for i in range(n):
            if cache.x_i[i] < 1:
                continue
            for p in range(m):
                if cache.X[i, p] < 1:
                    continue
                for q in range(m):
                    if q == p:
                        continue
                    cache.X[i, p] -= 1
                    cache.X[i, q] += 1
                    cache.recompute_acq()
                    new_J, _, _ = cache.objective()
                    feas = targets is None or (cache.acq_per_p >= target_vec - 1e-6).all()
                    if new_J > cur_J + 1e-9 and feas:
                        improved = True
                        n_swaps += 1
                        cur_J = new_J
                        break
                    cache.X[i, p] += 1
                    cache.X[i, q] -= 1
                    cache.recompute_acq()
                if improved or n_swaps >= max_swaps:
                    break
            if improved or n_swaps >= max_swaps:
                break
        if improved:
            continue

        i_top = int(np.argmax(cache.x_i))
        if cache.x_i[i_top] < 1:
            break
        for p in range(m):
            if cache.X[i_top, p] < 1:
                continue
            for j in range(n):
                if j == i_top:
                    continue
                if cache.cost_total - cost[i_top] + cost[j] > config.budget + 1e-6:
                    continue
                _swap_one(cache, i_top, p, -1)
                _swap_one(cache, j, p, +1)
                new_J, _, _ = cache.objective()
                feas = targets is None or (cache.acq_per_p >= target_vec - 1e-6).all()
                if new_J > cur_J + 1e-9 and feas:
                    improved = True
                    n_swaps += 1
                    cur_J = new_J
                    break
                _swap_one(cache, j, p, -1)
                _swap_one(cache, i_top, p, +1)
            if improved or n_swaps >= max_swaps:
                break
        if not improved:
            break

    return n_swaps


def _swap_one(cache: _ReturnCache, i: int, p: int, delta: int) -> None:
    """Apply a unit increment (``delta=+1``) or decrement (``delta=-1``) in place.

    Updates the reach, external-mass, cost-total and acquisition state of
    the cache to reflect the change at ``(i, p)``. Does nothing when
    ``delta == 0``.

    Args:
        cache: :class:`_ReturnCache` to mutate.
        i: Channel index.
        p: Product index.
        delta: ``+1`` to add, ``-1`` to remove a placement.
    """
    if delta == 0:
        return
    E_old = cache.E_i[i]
    cache.x_i[i] += delta
    cache.X[i, p] += delta
    eta_i = cache.eta[i]
    s_i = cache.s[i]
    cache.E_i[i] = s_i * (1.0 - (1.0 - eta_i) ** max(int(cache.x_i[i]), 0))
    cache.ext_into_j += cache.O_off[:, i] * (cache.E_i[i] - E_old)
    cache.cost_total += delta * cache.cost[i]
    cache.recompute_acq()


def _greedy_drop(
    cache: _ReturnCache,
    config: Config,
    targets: dict[str, int] | None,
) -> int:
    """Greedily drop placements while strictly improving ``J``.

    Iterates over all placements, tentatively removes each, and accepts
    the drop with the largest positive gain that preserves target
    feasibility. Terminates when no further drop improves ``J`` or
    ``config.greedy_max_iterations`` is reached.

    Args:
        cache: :class:`_ReturnCache` initialised at the current ``X``.
        config: Pipeline configuration.
        targets: Optional per-product acquisition floors.

    Returns:
        Number of placements dropped.
    """
    n_dropped = 0
    pids = cache.pids
    target_vec = (
        np.array([targets.get(pid, 0) for pid in pids], dtype=float)
        if targets is not None
        else None
    )
    while n_dropped < config.greedy_max_iterations:
        cur_J, _, _ = cache.objective()
        best_gain = 1e-9
        best_ip: tuple[int, int] | None = None
        for i in range(cache.n):
            if cache.x_i[i] == 0:
                continue
            for p in range(cache.m):
                if cache.X[i, p] == 0:
                    continue
                _swap_one(cache, i, p, -1)
                new_J, _, _ = cache.objective()
                feas = target_vec is None or (cache.acq_per_p >= target_vec - 1e-6).all()
                gain = new_J - cur_J
                if feas and gain > best_gain:
                    best_gain = gain
                    best_ip = (i, p)
                _swap_one(cache, i, p, +1)
        if best_ip is None:
            break
        _swap_one(cache, best_ip[0], best_ip[1], -1)
        n_dropped += 1
    return n_dropped


def _greedy_improve(cache: _ReturnCache, config: Config) -> int:
    """Greedily add placements while the best marginal exceeds the threshold.

    At each iteration, evaluates the vectorised marginal gains via
    :meth:`_ReturnCache.all_marginals`, masks unaffordable channels, and
    adds the placement with the largest gain provided it exceeds
    ``config.greedy_min_marginal_value``.

    Args:
        cache: :class:`_ReturnCache` initialised at the current ``X``.
        config: Pipeline configuration.

    Returns:
        Number of placements added.
    """
    n_added = 0
    while n_added < config.greedy_max_iterations:
        delta_J, _, _, prods_idx = cache.all_marginals()
        affordable = cache.cost <= (config.budget - cache.cost_total) + 1e-9
        delta_J[~affordable, :] = -np.inf
        flat = int(np.nanargmax(delta_J))
        i = flat // delta_J.shape[1]
        p_eff = flat % delta_J.shape[1]
        gain = float(delta_J[i, p_eff])
        if gain <= config.greedy_min_marginal_value:
            break
        p = int(prods_idx[p_eff])
        cache.add_placement(int(i), p)
        cache.recompute_acq()
        n_added += 1
    return n_added


def _greedy_repair(
    cache: _ReturnCache,
    config: Config,
    targets: dict[str, int] | None,
) -> bool:
    """Add placements until every per-product target is met or no progress is possible.

    Selects each iteration the ``(channel, product)`` that gives the
    largest acquisition-per-cost on a product still below its target,
    subject to the budget. Returns ``False`` when no affordable move
    yields positive progress.

    Args:
        cache: :class:`_ReturnCache` initialised at the current ``X``.
        config: Pipeline configuration.
        targets: Optional per-product acquisition floors. ``None`` is a
            no-op returning ``True``.

    Returns:
        ``True`` if all targets were satisfied, ``False`` otherwise.
    """
    if targets is None:
        return True
    pids = cache.pids
    target_vec = np.array([targets.get(pid, 0) for pid in pids], dtype=float)
    cost = cache.cost
    cache.recompute_acq()
    cumulative_j_loss = 0.0
    while True:
        shortfall = target_vec - cache.acq_per_p
        below = shortfall > 1e-6
        if not below.any():
            return True
        delta_J, _, _, prods_idx, delta_acq = cache.all_marginals(
            candidate_p=below, return_delta_acq=True
        )
        affordable = cost <= (config.budget - cache.cost_total) + 1e-9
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
            return False
        flat = int(np.nanargmax(score))
        i = flat // m_eff
        p_eff = flat % m_eff
        p = int(prods_idx[p_eff])
        chosen_delta_J = float(delta_J[i, p_eff])
        if chosen_delta_J < 0:
            prospective_loss = cumulative_j_loss + (-chosen_delta_J)
            if prospective_loss > config.greedy_phase2_max_j_loss:
                return False
            cumulative_j_loss = prospective_loss
        cache.add_placement(int(i), p)
        cache.recompute_acq()


def solve_relaxation(
    channels: pd.DataFrame,
    products: pd.DataFrame,
    zip_params: pd.DataFrame,
    overlap_matrix: np.ndarray,
    cltv_montecarlo: np.ndarray,
    config: Config,
    targets: dict[str, int] | None = None,
) -> RelaxationResult:
    """Convex relaxation + integer projection + local search.

    Solves the SOC-relaxed problem with CVXPY, fixed-point iterates the
    overlap deflation factors, rounds the continuous solution, repairs
    target violations greedily, and performs a restricted swap-search to
    polish the integer solution. See Section 4.3 of the thesis manuscript.

    Args:
        channels: Channel table.
        products: Product catalogue.
        zip_params: ZIP parameter table.
        overlap_matrix: Square overlap matrix.
        cltv_montecarlo: ``(n_products, K)`` CLTV array.
        config: Pipeline configuration.
        targets: Optional per-product acquisition floors.

    Returns:
        :class:`RelaxationResult` with both the integer ``X`` and the
        continuous ``X_relaxed``.
    """
    t0 = time.time()
    data = _build_problem_data(channels, products, zip_params, cltv_montecarlo, config)
    n, m = data["n"], data["m"]

    omega = np.ones(n, dtype=float)
    X_relaxed = np.zeros((n, m), dtype=float)
    info = {}
    for _ in range(max(1, config.relaxation_overlap_iterations)):
        X_relaxed, info = _solve_convex_inner(data, omega, targets, config)
        new_omega = _omega_from_X(X_relaxed, data, overlap_matrix)
        if np.allclose(new_omega, omega, atol=1e-3):
            break
        omega = new_omega

    X_int = np.floor(X_relaxed).astype(int)

    cache = _ReturnCache(channels, products, zip_params, overlap_matrix, cltv_montecarlo, config)
    for i in range(n):
        for p in range(m):
            for _ in range(int(X_int[i, p])):
                cache.add_placement(i, p)
    cache.recompute_acq()

    feasible = _greedy_repair(cache, config, targets)
    _greedy_improve(cache, config)
    _greedy_drop(cache, config, targets)
    n_swaps = _local_swap_search(cache, config, targets)
    cache.recompute_acq()

    J, ER, cvar = cache.objective()

    return RelaxationResult(
        X=cache.X,
        X_relaxed=X_relaxed,
        objective_value=float(J),
        expected_return=float(ER),
        cvar=float(cvar),
        solve_time_seconds=float(time.time() - t0),
        n_swaps_in_local_search=n_swaps,
        feasible=bool(feasible),
        total_cost=float(cache.cost_total),
        n_total_placements=int(cache.X.sum()),
        metadata={
            "solver_status": info.get("status"),
            "relaxed_objective": info.get("objective"),
        },
    )
