"""Unit tests for portfolio-optimizer-risk-parity."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from portfolio_opt import (
    annualized_mean_and_cov,
    black_litterman_posterior,
    generate_html_report,
    generate_multi_asset_returns,
    generate_rebalance_plan,
    ledoit_wolf_shrinkage,
    optimize_max_sharpe,
    optimize_min_variance,
    optimize_risk_parity,
)


class TestPortfolioOpt(unittest.TestCase):
    def test_optimizers_and_equal_risk_contribution(self) -> None:
        tickers, returns = generate_multi_asset_returns(n_days=400, seed=42)
        mu, cov = annualized_mean_and_cov(returns)
        cov_s, _ = ledoit_wolf_shrinkage(cov, shrinkage=0.15)

        mv = optimize_min_variance(tickers, mu, cov_s)
        ms = optimize_max_sharpe(tickers, mu, cov_s)
        erc = optimize_risk_parity(tickers, mu, cov_s)

        for alloc in (mv, ms, erc):
            self.assertAlmostEqual(sum(alloc.weights), 1.0, places=6)
            self.assertTrue(all(w >= -1e-9 for w in alloc.weights))

        # Min-variance must have <= volatility of Max-Sharpe and ERC
        self.assertLessEqual(mv.volatility, ms.volatility + 1e-6)
        self.assertLessEqual(mv.volatility, erc.volatility + 1e-6)

        # ERC must equalize fractional risk contributions to 1/N
        target_rc = 1.0 / len(tickers)
        for rc in erc.risk_contributions:
            self.assertAlmostEqual(rc, target_rc, places=4)

    def test_black_litterman_and_rebalance_report(self) -> None:
        tickers, returns = generate_multi_asset_returns(n_days=300, seed=7)
        _, cov = annualized_mean_and_cov(returns)
        mkt_w = [0.35, 0.20, 0.20, 0.10, 0.15]
        prior = black_litterman_posterior(cov, mkt_w, [], [])
        post = black_litterman_posterior(cov, mkt_w, [[0.0, 1.0, 0.0, 0.0, -1.0]], [0.04])
        # Bullish relative view on QQQ vs EFA increases (mu_QQQ - mu_EFA)
        self.assertGreater(post[1] - post[4], prior[1] - prior[4])

        erc = optimize_risk_parity(tickers, post, cov)
        prices = {"SPY": 500.0, "QQQ": 440.0, "TLT": 90.0, "GLD": 230.0, "EFA": 75.0}
        plan = generate_rebalance_plan(tickers, erc.weights, prices, {"SPY": 100.0}, cash=50_000.0)
        self.assertAlmostEqual(plan.portfolio_value, 100_000.0, places=2)
        self.assertGreater(len(plan.orders), 0)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "alloc.html"
            doc = generate_html_report([erc], erc, plan, output_path=out)
            self.assertTrue(out.exists())
            self.assertIn("<svg", doc)


if __name__ == "__main__":
    unittest.main()
