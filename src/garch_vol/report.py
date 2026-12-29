"""Warm editorial HTML & inline SVG report for GARCH / GJR-GARCH Volatility Forecaster."""

from __future__ import annotations

from pathlib import Path

from .engine import GJRGarchFit


def render_garch_report_html(fit: GJRGarchFit, output_path: str | Path | None = None) -> str:
    """Render standalone warm editorial HTML with conditional volatility & term-structure forecast SVG."""
    hist = fit.cond_ann_vol_series[-140:]
    fc = fit.forecast_ann_vol_pct
    all_v = hist + fc + [fit.long_run_ann_vol_pct]
    lo, hi = min(all_v) * 0.9, max(all_v) * 1.05
    span = max(hi - lo, 1e-6)
    w, h = 860, 220
    pl, pr, pt, pb = 54, 22, 26, 28
    pw, ph = w - pl - pr, h - pt - pb
    n_tot = len(hist) + len(fc)

    def sx(i: int) -> float:
        return pl + (i / max(1, n_tot - 1)) * pw

    def sy(v: float) -> float:
        return pt + (1.0 - (v - lo) / span) * ph

    p_hist = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(hist))
    p_fc = f"{sx(len(hist) - 1):.1f},{sy(hist[-1]):.1f} " + " ".join(
        f"{sx(len(hist) + i):.1f},{sy(v):.1f}" for i, v in enumerate(fc)
    )
    lr_y = sy(fit.long_run_ann_vol_pct)

    svg = (
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;display:block;background:#fffdf9;border:1px solid #f0dfd0;border-radius:12px">'
        f'<text x="{pl}" y="18" font-size="13" font-weight="700" fill="#7c2d12">GJR-GARCH(1,1) Conditional Annualized Volatility (%) &amp; {len(fc)}-Day Forecast</text>'
        f'<line x1="{pl}" y1="{lr_y:.1f}" x2="{w - pr}" y2="{lr_y:.1f}" stroke="#9a6b4c" stroke-dasharray="4 4"/>'
        f'<text x="{w - pr - 4}" y="{lr_y - 4:.1f}" text-anchor="end" font-size="10" fill="#9a6b4c">Long-Run Vol {fit.long_run_ann_vol_pct:.1f}%</text>'
        f'<polyline fill="none" stroke="#7c2d12" stroke-width="2.2" points="{p_hist}"/>'
        f'<polyline fill="none" stroke="#c2410c" stroke-width="2.5" stroke-dasharray="6 4" points="{p_fc}"/>'
        f'<text x="8" y="{pt + 8}" font-size="10" fill="#8b6b58">{hi:.1f}%</text>'
        f'<text x="8" y="{h - pb}" font-size="10" fill="#8b6b58">{lo:.1f}%</text>'
        "</svg>"
    )

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GARCH(1,1) &amp; GJR-GARCH Asymmetric Volatility Forecaster</title>
<style>
body{{margin:0;padding:28px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
background:linear-gradient(155deg,#fdfaf5 0%,#fff4e6 55%,#fae8d0 100%);color:#3d2b1f}}
.wrap{{max-width:960px;margin:0 auto}}.card{{background:#fffcf8;border:1px solid #efd8c2;border-radius:16px;
padding:20px 22px;margin-bottom:18px;box-shadow:0 8px 24px rgba(124,45,18,.06)}}
h1{{margin:0 0 6px;color:#7c2d12;font-size:26px}}.sub{{color:#785a46;font-size:14px;margin:0 0 14px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px}}
.kpi{{background:#fff7ed;border:1px solid #fed7aa;border-radius:12px;padding:12px 14px}}
.kpi .lbl{{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:#9a3412}}
.kpi .val{{font-size:20px;font-weight:700;color:#431407;margin-top:4px}}
</style></head><body><div class="wrap">
<div class="card">
  <h1>GARCH(1,1) &amp; GJR-GARCH Asymmetric Volatility Forecaster</h1>
  <p class="sub">Variance-targeted Quasi-MLE calibration, leverage effect (γ) &amp; dynamic conditional VaR · <b>garch-gjr-volatility-forecaster</b></p>
  <div class="kpis">
    <div class="kpi"><div class="lbl">α / γ (Leverage) / β</div><div class="val">{fit.alpha:.3f} / {fit.gamma:.3f} / {fit.beta:.3f}</div></div>
    <div class="kpi"><div class="lbl">Persistence</div><div class="val">{fit.persistence:.3f}</div></div>
    <div class="kpi"><div class="lbl">Long-Run Ann Vol</div><div class="val">{fit.long_run_ann_vol_pct:.2f}%</div></div>
    <div class="kpi"><div class="lbl">Next-Day 95% VaR</div><div class="val">{fit.next_day_var_95_pct:.2f}%</div></div>
    <div class="kpi"><div class="lbl">Next-Day 99% VaR</div><div class="val">{fit.next_day_var_99_pct:.2f}%</div></div>
  </div>
</div>
<div class="card">{svg}</div>
</div></body></html>"""

    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html, encoding="utf-8")
    return html
