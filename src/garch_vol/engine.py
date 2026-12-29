"""Pure-Python GARCH(1,1) & GJR-GARCH(1,1) Asymmetric Volatility Forecaster & Conditional VaR."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class GJRGarchFit:
    """Calibrated GJR-GARCH(1,1) parameters & diagnostics."""

    omega: float
    alpha: float
    gamma: float              # Asymmetric leverage impact on negative shocks
    beta: float
    persistence: float        # alpha + 0.5*gamma + beta (< 1 for stationarity)
    long_run_ann_vol_pct: float
    log_likelihood: float
    cond_ann_vol_series: list[float]
    forecast_ann_vol_pct: list[float]
    next_day_var_95_pct: float
    next_day_var_99_pct: float


def simulate_gjr_garch_returns(
    n_days: int = 400,
    omega: float = 4e-6,
    alpha: float = 0.05,
    gamma: float = 0.10,
    beta: float = 0.86,
    seed: int = 42,
) -> list[float]:
    """Simulate realistic equity returns with volatility clustering & negative-shock leverage."""
    rng = random.Random(seed)
    pers = alpha + 0.5 * gamma + beta
    h = omega / max(1e-4, 1.0 - pers)
    rets: list[float] = []
    for _ in range(n_days):
        r = math.sqrt(max(h, 1e-10)) * rng.gauss(0.0, 1.0)
        rets.append(r)
        ind = 1.0 if r < 0.0 else 0.0
        h = omega + (alpha + gamma * ind) * (r * r) + beta * h
    return rets


def _gjr_log_likelihood(rets: Sequence[float], omega: float, alpha: float, gamma: float, beta: float) -> tuple[float, list[float]]:
    pers = alpha + 0.5 * gamma + beta
    if omega <= 1e-12 or alpha < 0 or gamma < 0 or beta < 0 or pers >= 0.995:
        return -1e18, []
    h = omega / (1.0 - pers)
    ll = 0.0
    hs: list[float] = []
    for r in rets:
        h = max(1e-10, h)
        hs.append(h)
        ll += -0.5 * (math.log(2.0 * math.pi) + math.log(h) + (r * r) / h)
        ind = 1.0 if r < 0.0 else 0.0
        h = omega + (alpha + gamma * ind) * (r * r) + beta * h
    return ll, hs


def fit_gjr_garch(
    returns: Sequence[float],
    horizon_days: int = 20,
    asymmetric: bool = True,
) -> GJRGarchFit:
    """Calibrate GJR-GARCH(1,1) (or symmetric GARCH when asymmetric=False) via variance-targeted MLE."""
    n = len(returns)
    if n < 30:
        raise ValueError("Need at least 30 return observations for GARCH calibration.")
    mu = sum(returns) / n
    centered = [r - mu for r in returns]
    sample_var = max(1e-8, sum(r * r for r in centered) / max(1, n - 1))

    # Variance-targeting grid search + coordinate refinement: omega = sample_var * (1 - persistence)
    best_ll = -1e18
    best_params = (sample_var * 0.05, 0.06, 0.08 if asymmetric else 0.0, 0.85)

    gammas = [0.0, 0.04, 0.08, 0.12, 0.16] if asymmetric else [0.0]
    for a in (0.02, 0.05, 0.08, 0.12):
        for g in gammas:
            for b in (0.72, 0.78, 0.84, 0.88, 0.92):
                pers = a + 0.5 * g + b
                if pers >= 0.985:
                    continue
                om = sample_var * (1.0 - pers)
                ll, _ = _gjr_log_likelihood(centered, om, a, g, b)
                if ll > best_ll:
                    best_ll = ll
                    best_params = (om, a, g, b)

    # Local coordinate polish around best grid point
    om, a, g, b = best_params
    for step in (0.015, 0.005):
        improved = True
        while improved:
            improved = False
            for da, dg, db in (
                (step, 0, 0), (-step, 0, 0),
                (0, step, 0), (0, -step, 0),
                (0, 0, step), (0, 0, -step),
            ):
                if not asymmetric and dg != 0:
                    continue
                na, ng, nb = a + da, g + dg, b + db
                pers = na + 0.5 * ng + nb
                if na < 0 or ng < 0 or nb < 0 or pers >= 0.99:
                    continue
                nom = sample_var * (1.0 - pers)
                ll, _ = _gjr_log_likelihood(centered, nom, na, ng, nb)
                if ll > best_ll + 1e-6:
                    best_ll = ll
                    om, a, g, b = nom, na, ng, nb
                    improved = True

    ll, hs = _gjr_log_likelihood(centered, om, a, g, b)
    pers = a + 0.5 * g + b
    lr_var = om / max(1e-6, 1.0 - pers)

    # Next-step variance from final observed return
    last_r = centered[-1]
    ind_last = 1.0 if last_r < 0 else 0.0
    h_next = om + (a + g * ind_last) * (last_r * last_r) + b * hs[-1]

    f_vols: list[float] = []
    h_k = h_next
    for _ in range(horizon_days):
        f_vols.append(round(math.sqrt(h_k * 252.0) * 100.0, 2))
        h_k = om + pers * h_k

    sig_next = math.sqrt(h_next)
    return GJRGarchFit(
        omega=round(om, 8),
        alpha=round(a, 4),
        gamma=round(g, 4),
        beta=round(b, 4),
        persistence=round(pers, 4),
        long_run_ann_vol_pct=round(math.sqrt(lr_var * 252.0) * 100.0, 2),
        log_likelihood=round(ll, 2),
        cond_ann_vol_series=[round(math.sqrt(h * 252.0) * 100.0, 2) for h in hs],
        forecast_ann_vol_pct=f_vols,
        next_day_var_95_pct=round(1.64485 * sig_next * 100.0, 3),
        next_day_var_99_pct=round(2.32635 * sig_next * 100.0, 3),
    )
