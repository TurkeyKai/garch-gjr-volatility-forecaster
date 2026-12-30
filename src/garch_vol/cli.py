"""CLI entrypoint for GARCH / GJR-GARCH Volatility Forecaster."""

from __future__ import annotations

import argparse
from typing import Sequence

from .engine import fit_gjr_garch, simulate_gjr_garch_returns
from .lm_studio import generate_vol_desk_memo
from .report import render_garch_report_html


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="garch-vol", description="Zero-dependency GJR-GARCH(1,1) Volatility Forecaster.")
    parser.add_argument("--days", type=int, default=400)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", default=None)
    parser.add_argument("--lm-studio", action="store_true", help="Generate volatility desk memo via local LM Studio")
    parser.add_argument("--lm-studio-url", default="http://localhost:1234/v1")
    parser.add_argument("--model", default="local-model")
    args = parser.parse_args(argv)

    rets = simulate_gjr_garch_returns(n_days=args.days, seed=args.seed)
    fit = fit_gjr_garch(rets, horizon_days=args.horizon, asymmetric=True)
    print(f"=== GJR-GARCH(1,1) Calibration ({args.days}d) ===")
    print(
        f"Params : alpha={fit.alpha:.3f}, gamma={fit.gamma:.3f}, beta={fit.beta:.3f} "
        f"| Persistence={fit.persistence:.3f} | Long-Run Vol={fit.long_run_ann_vol_pct:.2f}%"
    )
    print(f"Risk   : Next-Day 95% VaR={fit.next_day_var_95_pct:.3f}% | 99% VaR={fit.next_day_var_99_pct:.3f}%")
    if args.lm_studio:
        memo = generate_vol_desk_memo(fit, base_url=args.lm_studio_url, model=args.model)
        print(f"\n[{memo.source} | {memo.model}]\n{memo.memo}")
    if args.report:
        render_garch_report_html(fit, args.report)
        print(f"Saved HTML report to {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
