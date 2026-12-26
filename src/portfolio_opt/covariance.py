"""Covariance estimation, Ledoit-Wolf shrinkage, and multi-asset return generator."""

from __future__ import annotations

import math
import random
from typing import Sequence


def annualized_mean_and_cov(
    returns: Sequence[Sequence[float]],
    periods_per_year: int = 252,
) -> tuple[list[float], list[list[float]]]:
    """Compute annualized sample mean returns and covariance matrix.

    ``returns`` has shape [n_observations][n_assets].
    """
    t = len(returns)
    if t < 2:
        raise ValueError("Need at least 2 observations.")
    n = len(returns[0])
    means = [sum(row[j] for row in returns) / t for j in range(n)]
    cov = [[0.0] * n for _ in range(n)]
    for row in returns:
        diffs = [row[j] - means[j] for j in range(n)]
        for i in range(n):
            for j in range(i, n):
                cov[i][j] += diffs[i] * diffs[j]
    scale = periods_per_year / (t - 1)
    for i in range(n):
        for j in range(i, n):
            v = cov[i][j] * scale
            cov[i][j] = v
            cov[j][i] = v
    ann_means = [m * periods_per_year for m in means]
    return ann_means, cov


def ledoit_wolf_shrinkage(
    cov: Sequence[Sequence[float]],
    shrinkage: float | None = None,
) -> tuple[list[list[float]], float]:
    """Shrink sample covariance toward scaled identity target F = mu * I."""
    n = len(cov)
    avg_var = sum(cov[i][i] for i in range(n)) / n
    alpha = 0.20 if shrinkage is None else max(0.0, min(1.0, shrinkage))
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            target = avg_var if i == j else 0.0
            out[i][j] = (1.0 - alpha) * cov[i][j] + alpha * target
    return out, alpha


def _cholesky(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    n = len(mat)
    l = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(l[i][k] * l[j][k] for k in range(j))
            if i == j:
                l[i][j] = math.sqrt(max(mat[i][i] - s, 1e-12))
            else:
                l[i][j] = (mat[i][j] - s) / l[j][j]
    return l


def generate_multi_asset_returns(
    n_days: int = 504,
    seed: int = 42,
) -> tuple[list[str], list[list[float]]]:
    """Generate realistic daily returns for a 5-asset ETF universe (SPY, QQQ, TLT, GLD, EFA)."""
    tickers = ["SPY", "QQQ", "TLT", "GLD", "EFA"]
    ann_mu = [0.095, 0.125, 0.042, 0.065, 0.075]
    ann_vol = [0.16, 0.22, 0.13, 0.14, 0.17]
    corr = [
        [1.00, 0.86, -0.25, 0.08, 0.78],
        [0.86, 1.00, -0.20, 0.05, 0.70],
        [-0.25, -0.20, 1.00, 0.22, -0.18],
        [0.08, 0.05, 0.22, 1.00, 0.15],
        [0.78, 0.70, -0.18, 0.15, 1.00],
    ]
    n = len(tickers)
    dt = 1.0 / 252.0
    daily_cov = [[corr[i][j] * ann_vol[i] * ann_vol[j] * dt for j in range(n)] for i in range(n)]
    chol = _cholesky(daily_cov)
    rng = random.Random(seed)
    rows: list[list[float]] = []
    for _ in range(n_days):
        z = [rng.gauss(0.0, 1.0) for _ in range(n)]
        r = [
            ann_mu[i] * dt + sum(chol[i][k] * z[k] for k in range(i + 1))
            for i in range(n)
        ]
        rows.append(r)
    return tickers, rows
