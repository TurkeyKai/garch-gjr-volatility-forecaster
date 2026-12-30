"""Zero-dependency local LM Studio Volatility Desk GJR-GARCH Risk & VaR Memo generator."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from .engine import GJRGarchFit


@dataclass(frozen=True)
class VolDeskMemo:
    """Volatility desk risk memo from local LM Studio or offline deterministic fallback."""

    source: str
    model: str
    memo: str


def _offline_fallback(fit: GJRGarchFit) -> str:
    spot_vol = fit.forecast_ann_vol_pct[0] if fit.forecast_ann_vol_pct else fit.long_run_ann_vol_pct
    end_vol = fit.forecast_ann_vol_pct[-1] if fit.forecast_ann_vol_pct else fit.long_run_ann_vol_pct
    term_structure = "BACKWARDATION (mean-reverting lower)" if spot_vol > end_vol else "CONTANGO (building toward long-run vol)"
    leverage_note = "strong negative-shock leverage" if fit.gamma >= 0.06 else "mild asymmetric leverage"
    return (
        f"Volatility Desk GJR-GARCH Risk Memo (Deterministic Offline Fallback)\n"
        f"- Regime & Term Structure: 1D Forecast Vol={spot_vol:.2f}% vs Long-Run Vol={fit.long_run_ann_vol_pct:.2f}% ({term_structure}).\n"
        f"- Calibration: alpha={fit.alpha:.4f}, gamma={fit.gamma:.4f} ({leverage_note}), beta={fit.beta:.4f}, persistence={fit.persistence:.4f}.\n"
        f"- Risk Limits: Next-Day 95% VaR={fit.next_day_var_95_pct:.3f}% | 99% VaR={fit.next_day_var_99_pct:.3f}%.\n"
        f"- Action: Scale gross leverage inversely with next-day conditional volatility and monitor crash gamma spikes."
    )


def generate_vol_desk_memo(
    fit: GJRGarchFit,
    base_url: str = "http://localhost:1234/v1",
    model: str = "local-model",
    timeout: float = 15.0,
) -> VolDeskMemo:
    """Call local LM Studio OpenAI-compatible API for a GJR-GARCH desk memo, with offline fallback."""
    url = base_url.rstrip("/") + "/chat/completions"
    spot_vol = fit.forecast_ann_vol_pct[0] if fit.forecast_ann_vol_pct else fit.long_run_ann_vol_pct
    prompt = (
        "You are a Quantitative Volatility Risk Manager summarizing a GJR-GARCH(1,1) calibration. "
        "Provide 4 concise bullets on persistence, leverage effect, VaR sizing, and hedging.\n"
        f"alpha={fit.alpha:.4f}, gamma={fit.gamma:.4f}, beta={fit.beta:.4f}, persistence={fit.persistence:.4f}\n"
        f"1-Day Forecast Vol={spot_vol:.2f}%, Long-Run Ann Vol={fit.long_run_ann_vol_pct:.2f}%\n"
        f"Next-Day 95% VaR={fit.next_day_var_95_pct:.3f}%, 99% VaR={fit.next_day_var_99_pct:.3f}%"
    )
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a concise quantitative volatility desk risk manager."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 350,
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"].strip()
        return VolDeskMemo(source="lm_studio", model=data.get("model", model), memo=content)
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, OSError):
        return VolDeskMemo(source="offline_fallback", model="deterministic-vol-desk", memo=_offline_fallback(fit))
