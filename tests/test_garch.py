"""Unit tests for GARCH(1,1) & GJR-GARCH(1,1) Volatility Forecaster."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from garch_vol import fit_gjr_garch, render_garch_report_html, simulate_gjr_garch_returns


class TestGJRGarch(unittest.TestCase):
    def test_stationarity_constraint_and_positive_vol_forecast(self) -> None:
        rets = simulate_gjr_garch_returns(n_days=400, seed=42)
        fit = fit_gjr_garch(rets, horizon_days=20, asymmetric=True)
        self.assertLess(fit.persistence, 1.0)
        self.assertEqual(len(fit.forecast_ann_vol_pct), 20)
        self.assertGreater(fit.long_run_ann_vol_pct, 5.0)

    def test_gjr_asymmetric_achieves_ge_log_likelihood_than_symmetric_garch(self) -> None:
        rets = simulate_gjr_garch_returns(n_days=500, gamma=0.14, seed=7)
        sym = fit_gjr_garch(rets, asymmetric=False)
        gjr = fit_gjr_garch(rets, asymmetric=True)
        self.assertEqual(sym.gamma, 0.0)
        self.assertGreaterEqual(gjr.log_likelihood, sym.log_likelihood - 1e-4)

    def test_forecast_mean_reverts_toward_long_run_volatility(self) -> None:
        rets = simulate_gjr_garch_returns(n_days=350, seed=42)
        rets[-1] = -0.06  # Large negative crash shock spikes next-day vol
        fit = fit_gjr_garch(rets, horizon_days=30, asymmetric=True)
        self.assertGreater(fit.forecast_ann_vol_pct[0], fit.forecast_ann_vol_pct[-1])

    def test_var_99_exceeds_var_95(self) -> None:
        rets = simulate_gjr_garch_returns(n_days=300, seed=11)
        fit = fit_gjr_garch(rets)
        self.assertGreater(fit.next_day_var_99_pct, fit.next_day_var_95_pct)

    def test_short_series_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            fit_gjr_garch([0.01] * 10)

    def test_warm_svg_garch_report_generation(self) -> None:
        rets = simulate_gjr_garch_returns(n_days=350, seed=42)
        fit = fit_gjr_garch(rets)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "garch.html"
            html = render_garch_report_html(fit, out)
            self.assertTrue(out.exists())
            self.assertIn("<svg", html)
            self.assertIn("GJR-GARCH", html)


if __name__ == "__main__":
    unittest.main()
