# GARCH(1,1) & GJR-GARCH Asymmetric Volatility Forecaster

[![CI](https://github.com/TurkeyKai/garch-gjr-volatility-forecaster/actions/workflows/ci.yml/badge.svg)](https://github.com/TurkeyKai/garch-gjr-volatility-forecaster/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero-15803d.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-orange.svg)](LICENSE)

> **Conditional Volatility Clustering, Leverage Effect ($\gamma$) & Dynamic VaR Engine (English + 中文详解)**  
> Pure-Python variance-targeted Quasi-MLE calibration of **GARCH(1,1)** and **GJR-GARCH(1,1)** (Glosten-Jagannathan-Runkle asymmetric leverage effect where negative crashes spike volatility harder than positive rallies), multi-step volatility term-structure forecasting, dynamic 95%/99% conditional VaR, and warm SVG HTML reports.  
> 零第三方依赖纯 Python 实现 **GARCH(1,1) 与 GJR-GARCH(1,1) 非对称杠杆效应波动率模型**（精准捕捉股市“下跌放量暴涨波动率”的杠杆效应），输出多步波动率期限结构预测、动态条件 95%/99% VaR 与暖色调 SVG 报告。

---

## Core Equation | 核心模型
$$\sigma_t^2 = \omega + \big(\alpha + \gamma \mathbf{1}_{\{r_{t-1}<0\}}\big) r_{t-1}^2 + \beta \sigma_{t-1}^2, \qquad \text{Persistence} = \alpha + \frac{\gamma}{2} + \beta < 1$$

## Quick Start | 快速开始
```bash
PYTHONPATH=src python3 -m garch_vol --days 400 --horizon 20 --lm-studio --report docs/sample_garch_report.html
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

---

## Step-by-Step Beginner Walkthrough (EN + 中文详解)

1. **Step 1 — Understand Volatility Clustering & Leverage ($\gamma$) (理解波动率聚集与非对称杠杆效应)**  
   Equity crashes raise next-day volatility far more than rallies of the same size. GJR-GARCH adds $\gamma \mathbf{1}_{\{r_{t-1}<0\}} r_{t-1}^2$ so negative returns trigger a larger variance jump.
2. **Step 2 — Variance-Targeted Quasi-MLE Calibration (`fit_gjr_garch`) (方差目标化准极大似然标定)**  
   By setting $\omega = \hat{\sigma}^2(1 - \alpha - \gamma/2 - \beta)$ and maximizing the Gaussian log-likelihood over $(\alpha, \gamma, \beta)$ subject to stationarity ($\text{Persistence} < 1$), we obtain stable parameters with zero external libraries.
3. **Step 3 — Multi-Step Term Structure & Conditional VaR (多步波动率期限结构与动态条件 VaR)**  
   Forecast conditional variance $k$ days ahead ($h_{t+k} = \omega + \text{Persistence} \cdot h_{t+k-1}$) and convert next-day volatility into 95% and 99% conditional Value-at-Risk.
4. **Step 4 — Local LM Studio Volatility Desk Memo (`--lm-studio`) (本地 LM Studio 波动率风控简报)**  
   Pass `--lm-studio` to query your local LM Studio server (`http://localhost:1234/v1/chat/completions`) for a concise volatility-sizing and hedging memo — automatically falling back to a deterministic offline summary when LM Studio is stopped.
