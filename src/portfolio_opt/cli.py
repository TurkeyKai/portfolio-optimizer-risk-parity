"""CLI entrypoint for portfolio-optimizer-risk-parity."""

from __future__ import annotations

import argparse
from typing import Sequence

from .covariance import annualized_mean_and_cov, generate_multi_asset_returns, ledoit_wolf_shrinkage
from .optimizers import (
    black_litterman_posterior,
    optimize_max_sharpe,
    optimize_min_variance,
    optimize_risk_parity,
)
from .lm_studio import generate_ic_brief
from .rebalance import generate_rebalance_plan
from .report import generate_html_report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="portfolio-opt", description="Multi-Asset Portfolio Optimizer & Rebalance CLI.")
    parser.add_argument("--portfolio-value", type=float, default=250_000.0)
    parser.add_argument("--risk-free", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", type=str, default=None)
    parser.add_argument("--lm-studio", action="store_true", help="Generate Investment Committee brief via local LM Studio")
    parser.add_argument("--lm-studio-url", type=str, default="http://localhost:1234/v1")
    parser.add_argument("--model", type=str, default="local-model")
    args = parser.parse_args(argv)

    tickers, returns = generate_multi_asset_returns(n_days=504, seed=args.seed)
    mu_sample, cov_sample = annualized_mean_and_cov(returns)
    cov_shrunk, alpha = ledoit_wolf_shrinkage(cov_sample, shrinkage=0.20)

    # Black-Litterman view: QQQ outperforms EFA by +2.5%
    mkt_w = [0.35, 0.20, 0.20, 0.10, 0.15]
    mu_bl = black_litterman_posterior(
        cov_shrunk,
        market_weights=mkt_w,
        views_p=[[0.0, 1.0, 0.0, 0.0, -1.0]],
        views_q=[0.025],
        risk_free_rate=args.risk_free,
    )

    min_var = optimize_min_variance(tickers, mu_sample, cov_shrunk, risk_free_rate=args.risk_free)
    max_sh = optimize_max_sharpe(tickers, mu_bl, cov_shrunk, risk_free_rate=args.risk_free)
    erc = optimize_risk_parity(tickers, mu_bl, cov_shrunk, risk_free_rate=args.risk_free)

    print(f"=== Multi-Asset Portfolio Optimization (Ledoit-Wolf shrinkage={alpha:.0%}) ===")
    for alloc in (min_var, max_sh, erc):
        w_str = ", ".join(f"{t}:{w:.1%}" for t, w in zip(alloc.tickers, alloc.weights))
        print(f"{alloc.method:18s} | Ret={alloc.expected_return:.2%} | Vol={alloc.volatility:.2%} | Sharpe={alloc.sharpe_ratio:.2f} | {w_str}")

    prices = {"SPY": 520.0, "QQQ": 445.0, "TLT": 92.0, "GLD": 230.0, "EFA": 78.0}
    current_shares = {"SPY": 200.0, "QQQ": 150.0, "TLT": 200.0, "GLD": 100.0, "EFA": 100.0}
    cur_val = sum(current_shares[t] * prices[t] for t in tickers)
    cash = max(0.0, args.portfolio_value - cur_val)
    plan = generate_rebalance_plan(tickers, erc.weights, prices, current_shares, cash=cash)
    print(f"Rebalance (ERC)   | Portfolio=${plan.portfolio_value:,.2f} | Turnover={plan.one_way_turnover:.2%} | Orders={len(plan.orders)}")
    for o in plan.orders:
        print(f"  {o.action:4s} {o.shares_delta:8.2f} {o.ticker} @ ${o.price:6.2f} (${o.notional:9,.2f}) [{o.current_weight:.1%} -> {o.target_weight:.1%}]")

    if args.lm_studio:
        brief = generate_ic_brief([min_var, max_sh, erc], erc, plan, base_url=args.lm_studio_url, model=args.model)
        print(f"\n--- Investment Committee Brief [{brief.source} / {brief.model}] ---")
        print(brief.brief_markdown)

    if args.report:
        generate_html_report([min_var, max_sh, erc], erc, plan, output_path=args.report)
        print(f"Saved HTML report to {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
