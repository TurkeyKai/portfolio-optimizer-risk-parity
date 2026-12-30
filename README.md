# Portfolio Optimizer & Risk Parity Engine

[![CI](https://github.com/TurkeyKai/portfolio-optimizer-risk-parity/actions/workflows/ci.yml/badge.svg)](https://github.com/TurkeyKai/portfolio-optimizer-risk-parity/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-orange.svg)](LICENSE)

A practical, zero-dependency Python engine for **institutional multi-asset portfolio construction, Risk Parity (Equal Risk Contribution), Black-Litterman views blending, Ledoit-Wolf shrinkage, and actionable rebalancing trade sheets**.

Built by **Kai Teng** (University of Toronto — Actuarial Science, Statistics & Quantitative Finance).

---

## Key Capabilities

- **Ledoit-Wolf Covariance Shrinkage (`covariance.py`)**: Reduces estimation noise in sample covariance matrices before optimization.
- **Institutional Portfolio Optimizers (`optimizers.py`)**:
  - **Minimum-Variance** & **Maximum-Sharpe** on a capped long-only simplex ($\sum w_i = 1, 0 \le w_i \le w_{\max}$).
  - **Equal Risk Contribution / Risk Parity (`optimize_risk_parity`)** via Spinu cyclical coordinate descent solving $w_i (\Sigma w)_i = b_i (w^\top \Sigma w)$.
  - **Black-Litterman (`black_litterman_posterior`)**: Blends CAPM market equilibrium prior returns $\Pi = \delta \Sigma w_{\text{mkt}}$ with absolute or relative investor views ($P\mu = Q + \epsilon$).
- **Actionable Rebalancing Trade Sheet (`rebalance.py`)**: Converts target weights + current share holdings + cash into exact **BUY/SELL share orders**, one-way turnover %, and estimated transaction costs.
- **Local LM Studio CIO Rebalancing Brief (`lm_studio.py`)**: Zero-dependency `urllib.request` client for `http://localhost:1234/v1` that writes an Investment Committee allocation & turnover brief with automatic deterministic offline fallback.
- **Standalone HTML Report (`report.py`)**: Renders a warm editorial dashboard with an SVG **Capital Weight vs. Fractional Risk Contribution** chart and rebalancing order table (`docs/sample_report.html`).

---

## Quick Start

```bash
PYTHONPATH=src python3 -m portfolio_opt --portfolio-value 250000 --report docs/sample_report.html

# With local LM Studio Investment Committee Rebalancing Brief (falls back gracefully if offline)
PYTHONPATH=src python3 -m portfolio_opt --portfolio-value 250000 --lm-studio --lm-studio-url http://localhost:1234/v1 --model local-model
```

### Sample Verified Output

```text
=== Multi-Asset Portfolio Optimization (Ledoit-Wolf shrinkage=20%) ===
Min-Variance       | Ret=1.64% | Vol=8.51% | Sharpe=-0.28 | SPY:25.1%, QQQ:0.3%, TLT:40.9%, GLD:22.1%, EFA:11.7%
Max-Sharpe         | Ret=7.31% | Vol=11.51% | Sharpe=0.29 | SPY:35.0%, QQQ:27.8%, TLT:20.0%, GLD:10.0%, EFA:7.2%
Risk Parity (ERC)  | Ret=6.28% | Vol=8.96% | Sharpe=0.25 | SPY:17.2%, QQQ:13.2%, TLT:31.1%, GLD:22.6%, EFA:15.9%
Rebalance (ERC)   | Portfolio=$250,000.00 | Turnover=43.92% | Orders=5
  SELL   117.24 SPY @ $520.00 ($60,964.97) [41.6% -> 17.2%]
  SELL    75.95 QQQ @ $445.00 ($33,799.93) [26.7% -> 13.2%]
  BUY    644.05 TLT @ $ 92.00 ($59,252.76) [7.4% -> 31.1%]
  BUY    145.91 GLD @ $230.00 ($33,559.51) [9.2% -> 22.6%]
  BUY    410.29 EFA @ $ 78.00 ($32,002.62) [3.1% -> 15.9%]
```

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```


---

## Beginner-Friendly Step-by-Step Guide (EN + 中文详解)

> **New to Portfolio Optimization & Risk Parity? / 资产配置与风险平价零基础入门**

1. **Step 1 — Why Shrinkage Covariance? (为什么要做 Ledoit-Wolf 协方差收缩？)**  
   Raw historical covariance matrices contain estimation noise that makes naive Markowitz portfolios put extreme weights in 1–2 assets. Shrinking toward a structured target stabilizes weights dramatically.
2. **Step 2 — Understand Risk Parity (ERC) (理解风险平价的核心直觉)**  
   In a traditional 60/40 stock-bond portfolio, **stocks drive ~90% of total risk**! **Equal Risk Contribution (`optimize_risk_parity`)** sizes each asset so every asset contributes the exact same fraction ($1/N$) of portfolio risk.
3. **Step 3 — Turn Weights into Real Orders (一键生成精确到股数的调仓单)**  
   ```bash
   PYTHONPATH=src python3 -m portfolio_opt --portfolio-value 250000 --report docs/sample_report.html
   ```
   Open `docs/sample_report.html` to compare Capital Weight vs. Risk Contribution and inspect your exact BUY/SELL order sheet.
