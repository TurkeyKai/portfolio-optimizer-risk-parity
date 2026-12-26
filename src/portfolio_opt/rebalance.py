"""Actionable portfolio rebalancing trade-sheet generator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class RebalanceOrder:
    """Single actionable BUY/SELL rebalancing order."""

    ticker: str
    action: str
    shares_delta: float
    price: float
    notional: float
    current_weight: float
    target_weight: float
    estimated_cost: float


@dataclass
class RebalancePlan:
    """Complete rebalancing trade sheet and turnover summary."""

    portfolio_value: float
    orders: list[RebalanceOrder]
    one_way_turnover: float
    total_estimated_cost: float


def generate_rebalance_plan(
    tickers: Sequence[str],
    target_weights: Sequence[float],
    prices: Mapping[str, float],
    current_shares: Mapping[str, float],
    cash: float = 0.0,
    min_trade_notional: float = 100.0,
    cost_bps: float = 5.0,
) -> RebalancePlan:
    """Convert target portfolio weights into exact BUY/SELL share orders."""
    holdings_val = sum(current_shares.get(t, 0.0) * prices[t] for t in tickers)
    total_val = holdings_val + cash
    if total_val <= 0:
        raise ValueError("Total portfolio value must be positive.")

    orders: list[RebalanceOrder] = []
    traded_notional = 0.0
    total_cost = 0.0

    for t, tw in zip(tickers, target_weights):
        px = prices[t]
        cur_val = current_shares.get(t, 0.0) * px
        cur_w = cur_val / total_val
        delta_val = tw * total_val - cur_val
        if abs(delta_val) < min_trade_notional:
            continue
        action = "BUY" if delta_val > 0 else "SELL"
        shares_d = abs(delta_val) / px
        cost = abs(delta_val) * (cost_bps / 10_000.0)
        traded_notional += abs(delta_val)
        total_cost += cost
        orders.append(
            RebalanceOrder(
                ticker=t,
                action=action,
                shares_delta=shares_d,
                price=px,
                notional=abs(delta_val),
                current_weight=cur_w,
                target_weight=tw,
                estimated_cost=cost,
            )
        )

    return RebalancePlan(
        portfolio_value=total_val,
        orders=orders,
        one_way_turnover=(0.5 * traded_notional) / total_val,
        total_estimated_cost=total_cost,
    )
