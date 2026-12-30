"""Unit tests for portfolio-optimizer-risk-parity."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from portfolio_opt import (
    annualized_mean_and_cov,
    black_litterman_posterior,
    build_ic_brief_prompt,
    generate_html_report,
    generate_ic_brief,
    generate_multi_asset_returns,
    generate_rebalance_plan,
    ledoit_wolf_shrinkage,
    optimize_max_sharpe,
    optimize_min_variance,
    optimize_risk_parity,
)
from portfolio_opt.cli import main as cli_main


class TestPortfolioOpt(unittest.TestCase):
    def test_ledoit_wolf_shrinkage_preserves_symmetry_and_shrinks_off_diagonals(self) -> None:
        _, returns = generate_multi_asset_returns(n_days=300, seed=42)
        _, cov = annualized_mean_and_cov(returns)
        cov_s, alpha = ledoit_wolf_shrinkage(cov, shrinkage=0.25)
        self.assertAlmostEqual(alpha, 0.25, places=6)
        n = len(cov)
        for i in range(n):
            for j in range(n):
                self.assertAlmostEqual(cov_s[i][j], cov_s[j][i], places=10)
                if i != j:
                    self.assertLessEqual(abs(cov_s[i][j]), abs(cov[i][j]) + 1e-12)

    def test_min_variance_achieves_lowest_volatility_and_long_only_weights(self) -> None:
        tickers, returns = generate_multi_asset_returns(n_days=400, seed=42)
        mu, cov = annualized_mean_and_cov(returns)
        cov_s, _ = ledoit_wolf_shrinkage(cov, shrinkage=0.15)
        mv = optimize_min_variance(tickers, mu, cov_s)
        ms = optimize_max_sharpe(tickers, mu, cov_s)
        erc = optimize_risk_parity(tickers, mu, cov_s)

        for alloc in (mv, ms, erc):
            self.assertAlmostEqual(sum(alloc.weights), 1.0, places=6)
            self.assertTrue(all(w >= -1e-9 for w in alloc.weights))

        self.assertLessEqual(mv.volatility, ms.volatility + 1e-6)
        self.assertLessEqual(mv.volatility, erc.volatility + 1e-6)

    def test_risk_parity_equalizes_marginal_risk_contributions(self) -> None:
        tickers, returns = generate_multi_asset_returns(n_days=400, seed=42)
        mu, cov = annualized_mean_and_cov(returns)
        cov_s, _ = ledoit_wolf_shrinkage(cov, shrinkage=0.15)
        erc = optimize_risk_parity(tickers, mu, cov_s)
        target_rc = 1.0 / len(tickers)
        self.assertAlmostEqual(sum(erc.risk_contributions), 1.0, places=6)
        for rc in erc.risk_contributions:
            self.assertAlmostEqual(rc, target_rc, places=4)

    def test_max_sharpe_beats_min_variance_sharpe(self) -> None:
        tickers, returns = generate_multi_asset_returns(n_days=400, seed=11)
        mu, cov = annualized_mean_and_cov(returns)
        cov_s, _ = ledoit_wolf_shrinkage(cov, shrinkage=0.15)
        mv = optimize_min_variance(tickers, mu, cov_s)
        ms = optimize_max_sharpe(tickers, mu, cov_s)
        self.assertGreaterEqual(ms.sharpe_ratio, mv.sharpe_ratio - 1e-4)

    def test_black_litterman_relative_view_tilts_posterior_returns(self) -> None:
        _, returns = generate_multi_asset_returns(n_days=300, seed=7)
        _, cov = annualized_mean_and_cov(returns)
        mkt_w = [0.35, 0.20, 0.20, 0.10, 0.15]
        prior = black_litterman_posterior(cov, mkt_w, [], [])
        post = black_litterman_posterior(cov, mkt_w, [[0.0, 1.0, 0.0, 0.0, -1.0]], [0.04])
        self.assertGreater(post[1] - post[4], prior[1] - prior[4])

    def test_rebalance_plan_valuation_and_warm_svg_report(self) -> None:
        tickers, returns = generate_multi_asset_returns(n_days=300, seed=7)
        mu, cov = annualized_mean_and_cov(returns)
        erc = optimize_risk_parity(tickers, mu, cov)
        prices = {"SPY": 500.0, "QQQ": 440.0, "TLT": 90.0, "GLD": 230.0, "EFA": 75.0}
        plan = generate_rebalance_plan(tickers, erc.weights, prices, {"SPY": 100.0}, cash=50_000.0)
        self.assertAlmostEqual(plan.portfolio_value, 100_000.0, places=2)
        self.assertGreater(len(plan.orders), 0)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "alloc.html"
            doc = generate_html_report([erc], erc, plan, output_path=out)
            self.assertTrue(out.exists())
            self.assertIn("<svg", doc)

    def test_already_balanced_portfolio_has_minimal_turnover(self) -> None:
        tickers = ["SPY", "TLT", "GLD"]
        prices = {"SPY": 500.0, "TLT": 100.0, "GLD": 200.0}
        target_w = [0.5, 0.3, 0.2]
        # Exact holdings matching $100,000 target weights
        holdings = {"SPY": 100.0, "TLT": 300.0, "GLD": 100.0}
        plan = generate_rebalance_plan(tickers, target_w, prices, holdings, cash=0.0)
        self.assertAlmostEqual(plan.portfolio_value, 100_000.0, places=2)
        self.assertTrue(all(abs(o.dollar_delta) < 1.0 for o in plan.orders))

    def test_lm_studio_ic_brief_live_mock(self) -> None:
        tickers, returns = generate_multi_asset_returns(n_days=300, seed=7)
        mu, cov = annualized_mean_and_cov(returns)
        erc = optimize_risk_parity(tickers, mu, cov)
        prices = {"SPY": 500.0, "QQQ": 440.0, "TLT": 90.0, "GLD": 230.0, "EFA": 75.0}
        plan = generate_rebalance_plan(tickers, erc.weights, prices, {"SPY": 100.0}, cash=50_000.0)
        prompt = build_ic_brief_prompt([erc], erc, plan)
        self.assertIn("One-Way Turnover", prompt)
        fake_resp = MagicMock()
        fake_resp.read.return_value = json.dumps(
            {
                "model": "llama-3.1-8b-instruct",
                "choices": [{"message": {"content": "- Stage TLT buys across two TWAP tranches to curb slippage."}}],
            }
        ).encode("utf-8")
        fake_resp.__enter__.return_value = fake_resp
        with patch("urllib.request.urlopen", return_value=fake_resp):
            brief = generate_ic_brief([erc], erc, plan, base_url="http://localhost:1234/v1", model="llama-3.1-8b-instruct")
        self.assertEqual(brief.source, "lm_studio")
        self.assertEqual(brief.model, "llama-3.1-8b-instruct")
        self.assertIn("TWAP", brief.brief_markdown)

    def test_lm_studio_ic_brief_offline_fallback(self) -> None:
        tickers, returns = generate_multi_asset_returns(n_days=300, seed=7)
        mu, cov = annualized_mean_and_cov(returns)
        erc = optimize_risk_parity(tickers, mu, cov)
        prices = {"SPY": 500.0, "QQQ": 440.0, "TLT": 90.0, "GLD": 230.0, "EFA": 75.0}
        plan = generate_rebalance_plan(tickers, erc.weights, prices, {"SPY": 100.0}, cash=50_000.0)
        with patch("urllib.request.urlopen", side_effect=OSError("connection refused")):
            brief = generate_ic_brief([erc], erc, plan, base_url="http://localhost:1234/v1")
        self.assertEqual(brief.source, "offline_fallback")
        self.assertIn("Risk-Budget Discipline", brief.brief_markdown)

    def test_cli_with_lm_studio_flag_fallback(self) -> None:
        buf = io.StringIO()
        with patch("urllib.request.urlopen", side_effect=OSError("offline")), patch("sys.stdout", buf):
            rc = cli_main(["--portfolio-value", "200000", "--lm-studio"])
        self.assertEqual(rc, 0)
        self.assertIn("Investment Committee Brief [offline_fallback", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
