import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
os.environ.setdefault("ALPHA_VP_DB", str(Path(tempfile.gettempdir()) / "alpha_vp_test.db"))
sys.path.insert(0, str(PROJECT_DIR))
import app  # noqa: E402


class CoreAnalyticsTests(unittest.TestCase):
    def make_ohlcv(self, rows=120):
        idx = pd.date_range("2026-01-01", periods=rows, freq="h")
        close = np.linspace(100, 120, rows) + np.sin(np.arange(rows))
        return pd.DataFrame(
            {
                "open": close - 0.2,
                "high": close + 0.8,
                "low": close - 0.8,
                "close": close,
                "volume": np.full(rows, 1000.0),
            }, index=idx
        )

    def test_pipeline_produces_profile_and_order_flow(self):
        df = app.compute_order_flow(self.make_ohlcv())
        self.assertGreaterEqual(len(df), 60)
        self.assertIn("cvd", df.columns)
        vp = app.compute_vp(df)
        self.assertIn("poc", vp)
        self.assertLessEqual(vp["val"], vp["poc"])
        self.assertLessEqual(vp["poc"], vp["vah"])

    def test_position_sizing_and_zone_parsing(self):
        size, notional, stop_pct = app.calc_position(20_000, 1, 100, 95, 0.5)
        self.assertAlmostEqual(size, 20.0)
        self.assertAlmostEqual(notional, 2_000.0)
        self.assertAlmostEqual(stop_pct, 5.0)
        self.assertEqual(app._parse_zone_price("HVZ 12,345.67", 1), 12345.67)

    def test_fvg_and_bos_keep_dataframe_shape(self):
        df = self.make_ohlcv()
        enriched = app.detect_bos(app.detect_fvg(df))
        self.assertEqual(len(enriched), len(df))
        self.assertIn("has_bull_fvg", enriched.columns)
        self.assertIn("bos_bull", enriched.columns)


if __name__ == "__main__":
    unittest.main()
