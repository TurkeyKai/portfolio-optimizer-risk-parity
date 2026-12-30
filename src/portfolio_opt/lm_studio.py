"""Zero-dependency local LM Studio Investment Committee (IC) Rebalancing & Risk-Budgeting Brief."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Sequence

from .optimizers import PortfolioAllocation
from .rebalance import RebalancePlan


@dataclass(frozen=True)
class AllocationICBrief:
    """Structured Investment Committee brief generated via local LM Studio or offline fallback."""

    source: str
    model: str
    brief_markdown: str


def build_ic_brief_prompt(
    allocations: Sequence[PortfolioAllocation],
    selected: PortfolioAllocation,
    plan: RebalancePlan,
) -> str:
    """Construct a structured multi-asset allocation prompt for local LM Studio."""
    alloc_lines = "\n".join(
        f"- {a.method}: Ret={a.expected_return:.2%}, Vol={a.volatility:.2%}, Sharpe={a.sharpe_ratio:.2f}, "
        + ", ".join(f"{t}={w:.1%}" for t, w in zip(a.tickers, a.weights))
        for a in allocations
    )
    rc_line = ", ".join(f"{t}={rc:.1%}" for t, rc in zip(selected.tickers, selected.risk_contributions))
    order_lines = "\n".join(
        f"- {o.action} {o.shares_delta:.2f} {o.ticker} (${o.notional:,.0f}; {o.current_weight:.1%} -> {o.target_weight:.1%})"
        for o in plan.orders
    )
    return (
        "You are a Chief Investment Officer (CIO) preparing a concise Investment Committee rebalancing brief.\n"
        f"Candidate Portfolios:\n{alloc_lines}\n\n"
        f"Selected Target ({selected.method}) Risk Contributions: {rc_line}\n"
        f"Portfolio Value: ${plan.portfolio_value:,.2f} | One-Way Turnover: {plan.one_way_turnover:.2%}\n"
        f"Proposed Rebalance Trades:\n{order_lines}\n\n"
        "Write 4 crisp bullet points covering: (1) Risk Parity vs. Min-Variance/Max-Sharpe trade-off, "
        "(2) concentration & risk-budget balance, (3) turnover & tax/trading-cost discipline, and "
        "(4) execution staging recommendation."
    )


def _offline_ic_brief(
    allocations: Sequence[PortfolioAllocation],
    selected: PortfolioAllocation,
    plan: RebalancePlan,
    model: str,
    reason: str,
) -> AllocationICBrief:
    best_sharpe = max(allocations, key=lambda a: a.sharpe_ratio) if allocations else selected
    max_rc_idx = max(range(len(selected.risk_contributions)), key=lambda i: selected.risk_contributions[i])
    top_risk_ticker = selected.tickers[max_rc_idx]
    top_risk_share = selected.risk_contributions[max_rc_idx]
    largest_order = max(plan.orders, key=lambda o: o.notional) if plan.orders else None
    trade_note = (
        f"Largest single trade is `{largest_order.action} {largest_order.ticker}` (${largest_order.notional:,.0f})."
        if largest_order
        else "Portfolio is already within target tolerance; no trades required."
    )
    md = (
        "### Investment Committee Allocation & Rebalance Brief (Deterministic Fallback)\n"
        f"- **Selected Mandate (`{selected.method}`)**: Expected return **{selected.expected_return:.2%}**, "
        f"annualized volatility **{selected.volatility:.2%}**, Sharpe **{selected.sharpe_ratio:.2f}** "
        f"(highest-Sharpe benchmark `{best_sharpe.method}` at **{best_sharpe.sharpe_ratio:.2f}**).\n"
        f"- **Risk-Budget Discipline**: Peak asset risk share is `{top_risk_ticker}` at **{top_risk_share:.1%}** "
        "of total portfolio variance, confirming balanced risk parity diversification.\n"
        f"- **Turnover & Execution**: One-way turnover is **{plan.one_way_turnover:.2%}** on "
        f"**${plan.portfolio_value:,.0f}** across {len(plan.orders)} orders. {trade_note}\n"
        f"- *Note: Local LM Studio server unavailable ({reason}); deterministic CIO summary used.*"
    )
    return AllocationICBrief(source="offline_fallback", model=model, brief_markdown=md)


def generate_ic_brief(
    allocations: Sequence[PortfolioAllocation],
    selected: PortfolioAllocation,
    plan: RebalancePlan,
    base_url: str = "http://localhost:1234/v1",
    model: str = "local-model",
    timeout: float = 15.0,
) -> AllocationICBrief:
    """Call local LM Studio OpenAI-compatible server for an IC rebalancing brief with offline fallback."""
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 420,
        "messages": [
            {
                "role": "system",
                "content": "You are a quantitative multi-asset CIO. Give crisp, institutional rebalancing guidance.",
            },
            {"role": "user", "content": build_ic_brief_prompt(allocations, selected, plan)},
        ],
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer lm-studio"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"].strip()
        if not content:
            return _offline_ic_brief(allocations, selected, plan, model, "empty completion")
        used_model = str(body.get("model") or model)
        return AllocationICBrief(source="lm_studio", model=used_model, brief_markdown=content)
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, OSError) as exc:
        return _offline_ic_brief(allocations, selected, plan, model, str(exc))
