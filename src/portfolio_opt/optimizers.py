"""Portfolio optimizers: Min-Variance, Max-Sharpe, Risk Parity (ERC), and Black-Litterman."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass
class PortfolioAllocation:
    """Optimized portfolio weights, risk attribution, and expected statistics."""

    method: str
    tickers: list[str]
    weights: list[float]
    risk_contributions: list[float]
    expected_return: float
    volatility: float
    sharpe_ratio: float


def _mat_vec(m: Sequence[Sequence[float]], v: Sequence[float]) -> list[float]:
    return [sum(row[j] * v[j] for j in range(len(v))) for row in m]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _project_capped_simplex(w: Sequence[float], max_weight: float = 1.0) -> list[float]:
    """Project vector onto {w : sum(w) = 1, 0 <= w_i <= max_weight} via bisection."""
    n = len(w)
    if max_weight * n < 1.0 - 1e-9:
        raise ValueError("max_weight * n_assets must be >= 1.0.")
    lo = min(w) - max_weight - 1.0
    hi = max(w) + 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        s = sum(min(max_weight, max(0.0, x - mid)) for x in w)
        if s > 1.0:
            lo = mid
        else:
            hi = mid
    res = [min(max_weight, max(0.0, x - 0.5 * (lo + hi))) for x in w]
    tot = sum(res)
    return [x / tot for x in res]


def risk_contributions(weights: Sequence[float], cov: Sequence[Sequence[float]]) -> list[float]:
    """Fractional risk contribution RC_i = w_i * (Sigma w)_i / (w^T Sigma w)."""
    sw = _mat_vec(cov, weights)
    port_var = max(_dot(weights, sw), 1e-16)
    return [(weights[i] * sw[i]) / port_var for i in range(len(weights))]


def _build_allocation(
    method: str,
    tickers: Sequence[str],
    weights: Sequence[float],
    exp_returns: Sequence[float],
    cov: Sequence[Sequence[float]],
    risk_free_rate: float,
) -> PortfolioAllocation:
    er = _dot(weights, exp_returns)
    vol = math.sqrt(max(_dot(weights, _mat_vec(cov, weights)), 1e-16))
    sharpe = (er - risk_free_rate) / vol
    return PortfolioAllocation(
        method=method,
        tickers=list(tickers),
        weights=list(weights),
        risk_contributions=risk_contributions(weights, cov),
        expected_return=er,
        volatility=vol,
        sharpe_ratio=sharpe,
    )


def optimize_min_variance(
    tickers: Sequence[str],
    exp_returns: Sequence[float],
    cov: Sequence[Sequence[float]],
    risk_free_rate: float = 0.04,
    max_weight: float = 0.50,
) -> PortfolioAllocation:
    """Minimum-variance long-only portfolio via projected gradient descent."""
    n = len(tickers)
    w = [1.0 / n] * n
    lr = 0.5 / max(sum(abs(cov[i][j]) for j in range(n)) for i in range(n))
    for _ in range(1500):
        grad = [2.0 * g for g in _mat_vec(cov, w)]
        w_new = _project_capped_simplex([w[i] - lr * grad[i] for i in range(n)], max_weight)
        if sum(abs(a - b) for a, b in zip(w_new, w)) < 1e-11:
            w = w_new
            break
        w = w_new
    return _build_allocation("Min-Variance", tickers, w, exp_returns, cov, risk_free_rate)


def optimize_max_sharpe(
    tickers: Sequence[str],
    exp_returns: Sequence[float],
    cov: Sequence[Sequence[float]],
    risk_free_rate: float = 0.04,
    max_weight: float = 0.50,
) -> PortfolioAllocation:
    """Maximum Sharpe Ratio long-only portfolio via projected gradient ascent."""
    n = len(tickers)
    w = [1.0 / n] * n
    lr = 0.05
    for _ in range(2500):
        sw = _mat_vec(cov, w)
        var = max(_dot(w, sw), 1e-14)
        vol = math.sqrt(var)
        ex_ret = _dot(w, exp_returns) - risk_free_rate
        # d(Sharpe)/dw = (mu - rf)/vol - (ex_ret / vol^3) * (Sigma w)
        grad = [((exp_returns[i] - risk_free_rate) / vol) - (ex_ret / (var * vol)) * sw[i] for i in range(n)]
        w_new = _project_capped_simplex([w[i] + lr * grad[i] for i in range(n)], max_weight)
        if sum(abs(a - b) for a, b in zip(w_new, w)) < 1e-11:
            w = w_new
            break
        w = w_new
    return _build_allocation("Max-Sharpe", tickers, w, exp_returns, cov, risk_free_rate)


def optimize_risk_parity(
    tickers: Sequence[str],
    exp_returns: Sequence[float],
    cov: Sequence[Sequence[float]],
    risk_free_rate: float = 0.04,
    target_budget: Sequence[float] | None = None,
) -> PortfolioAllocation:
    """Equal Risk Contribution (Risk Parity) portfolio via cyclical CCD updates."""
    n = len(tickers)
    b = [1.0 / n] * n if target_budget is None else [x / sum(target_budget) for x in target_budget]
    # Inverse-vol initialization
    inv_vol = [1.0 / math.sqrt(max(cov[i][i], 1e-12)) for i in range(n)]
    s_iv = sum(inv_vol)
    w = [x / s_iv for x in inv_vol]

    # Spinu (2013) cyclical coordinate descent solving w_i * (Sigma w)_i = b_i * (w^T Sigma w)
    for _ in range(500):
        w_prev = w[:]
        for i in range(n):
            a_ii = cov[i][i]
            other = sum(cov[i][j] * w[j] for j in range(n) if j != i)
            # Solve a_ii * w_i^2 + other * w_i - b_i = 0
            disc = max(0.0, other * other + 4.0 * a_ii * b[i])
            w[i] = (-other + math.sqrt(disc)) / (2.0 * a_ii)
        if sum(abs(w[i] - w_prev[i]) for i in range(n)) < 1e-12:
            break
    tot = sum(w)
    w = [x / tot for x in w]
    return _build_allocation("Risk Parity (ERC)", tickers, w, exp_returns, cov, risk_free_rate)


def _invert_matrix(a: Sequence[Sequence[float]]) -> list[list[float]]:
    n = len(a)
    aug = [list(a[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        if abs(div) < 1e-14:
            raise ValueError("Matrix is singular.")
        for j in range(2 * n):
            aug[col][j] /= div
        for r in range(n):
            if r == col:
                continue
            f = aug[r][col]
            for j in range(2 * n):
                aug[r][j] -= f * aug[col][j]
    return [row[n:] for row in aug]


def black_litterman_posterior(
    cov: Sequence[Sequence[float]],
    market_weights: Sequence[float],
    views_p: Sequence[Sequence[float]],
    views_q: Sequence[float],
    risk_aversion: float = 2.5,
    tau: float = 0.05,
    risk_free_rate: float = 0.04,
) -> list[float]:
    """Compute Black-Litterman posterior expected returns blending CAPM prior & investor views."""
    n = len(cov)
    k = len(views_q)
    # Implied equilibrium excess returns: pi = delta * Sigma * w_mkt
    pi = [risk_aversion * x for x in _mat_vec(cov, market_weights)]
    if k == 0:
        return [risk_free_rate + x for x in pi]

    tau_cov = [[tau * cov[i][j] for j in range(n)] for i in range(n)]
    tau_cov_inv = _invert_matrix(tau_cov)

    # Diagonal view uncertainty Omega = diag(P * (tau * Sigma) * P^T)
    omega_inv = [[0.0] * k for _ in range(k)]
    for v_idx in range(k):
        pv = views_p[v_idx]
        var_v = max(_dot(pv, _mat_vec(tau_cov, pv)), 1e-10)
        omega_inv[v_idx][v_idx] = 1.0 / var_v

    # A = (tau Sigma)^-1 + P^T Omega^-1 P
    a_mat = [row[:] for row in tau_cov_inv]
    rhs = _mat_vec(tau_cov_inv, pi)
    for v_idx in range(k):
        w_v = omega_inv[v_idx][v_idx]
        pv = views_p[v_idx]
        for i in range(n):
            rhs[i] += pv[i] * w_v * views_q[v_idx]
            for j in range(n):
                a_mat[i][j] += pv[i] * w_v * pv[j]

    a_inv = _invert_matrix(a_mat)
    post_excess = _mat_vec(a_inv, rhs)
    return [risk_free_rate + x for x in post_excess]
