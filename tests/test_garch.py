"""Unit tests for GARCH(1,1) & GJR-GARCH(1,1) Volatility Forecaster."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from garch_vol import fit_gjr_garch, generate_vol_desk_memo, render_garch_report_html, simulate_gjr_garch_returns
from garch_vol.cli import main as cli_main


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

    def test_lm_studio_vol_memo_live_mock(self) -> None:
        fit = fit_gjr_garch(simulate_gjr_garch_returns(n_days=250, seed=42))
        fake_resp = MagicMock()
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.read.return_value = json.dumps(
            {"model": "qwen2.5-14b-instruct", "choices": [{"message": {"content": "Desk memo: trim gross exposure on vol spike."}}]}
        ).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=fake_resp):
            memo = generate_vol_desk_memo(fit, base_url="http://localhost:1234/v1")
        self.assertEqual(memo.source, "lm_studio")
        self.assertIn("trim gross exposure", memo.memo)

    def test_lm_studio_vol_memo_offline_fallback(self) -> None:
        fit = fit_gjr_garch(simulate_gjr_garch_returns(n_days=250, seed=42))
        with patch("urllib.request.urlopen", side_effect=OSError("offline")):
            memo = generate_vol_desk_memo(fit, base_url="http://127.0.0.1:9/v1")
        self.assertEqual(memo.source, "offline_fallback")
        self.assertIn("Volatility Desk GJR-GARCH Risk Memo", memo.memo)

    def test_cli_with_lm_studio_flag(self) -> None:
        with patch("urllib.request.urlopen", side_effect=OSError("offline")):
            rc = cli_main(["--days", "220", "--horizon", "10", "--lm-studio"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
