"""Institutional Multi-Asset Portfolio Optimization & Risk Parity Engine."""

from .covariance import (
    annualized_mean_and_cov,
    generate_multi_asset_returns,
    ledoit_wolf_shrinkage,
)
from .optimizers import (
    PortfolioAllocation,
    black_litterman_posterior,
    optimize_max_sharpe,
    optimize_min_variance,
    optimize_risk_parity,
    risk_contributions,
)
from .lm_studio import AllocationICBrief, build_ic_brief_prompt, generate_ic_brief
from .rebalance import RebalanceOrder, RebalancePlan, generate_rebalance_plan
from .report import generate_html_report

__all__ = [
    "annualized_mean_and_cov",
    "ledoit_wolf_shrinkage",
    "generate_multi_asset_returns",
    "PortfolioAllocation",
    "risk_contributions",
    "optimize_min_variance",
    "optimize_max_sharpe",
    "optimize_risk_parity",
    "black_litterman_posterior",
    "AllocationICBrief",
    "build_ic_brief_prompt",
    "generate_ic_brief",
    "RebalanceOrder",
    "RebalancePlan",
    "generate_rebalance_plan",
    "generate_html_report",
]
