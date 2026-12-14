import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr

import numpy as np
import pandas as pd

from xaubot.cli import (age_snapshot, calendar_coverage, latest_research, main,
                        prepare_dataset, protect_inputs)
from xaubot.config import Config
from xaubot.data import load_bars
from xaubot.reporting import realized_equity_series, write_json
from xaubot.synthetic import generate_synthetic


class ResearchIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(min_train=100, train_window=300, test_size=40, max_iter=20,
                          model_names=("zero", "ridge", "pca_ridge"))

    def test_calendar_declaration_must_cover_full_blackout_margins(self):
        decision = pd.Timestamp("2025-01-06T12:00:00Z")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"calendar.json"
            obj = dict(coverage_start="2025-01-06T12:00:00Z", coverage_end="2025-01-06T12:15:00Z",
                       verified_at="2025-01-06T11:55:00Z", source="TEST")
            write_json(path, obj)
            self.assertFalse(calendar_coverage(path, decision, self.cfg, decision)[0])
            obj.update(coverage_start="2025-01-06T11:45:00Z", coverage_end="2025-01-06T12:45:00Z")
            write_json(path, obj)
            self.assertTrue(calendar_coverage(path, decision, self.cfg, decision)[0])
            self.assertFalse(calendar_coverage(path, decision, self.cfg, decision+pd.Timedelta(days=2))[0])

    def test_feed_staleness_withdraws_previous_bias_without_new_bar(self):
        snapshot = {"status":"RESEARCH_ONLY", "research_bias":"upward", "synthetic":False,
                    "data_asof_utc":"2025-01-06T12:00:00Z", "forecast_window_end_utc":"2025-01-06T12:15:00Z", "reasons":[]}
        changed = age_snapshot(snapshot, self.cfg, pd.Timestamp("2025-01-06T12:16:00Z"))
        self.assertEqual(changed["research_bias"], "withheld")
        self.assertEqual(changed["status"], "RESEARCH_BLOCKED")
        self.assertIn("STALE_DATA_FOR_CURRENT_RESEARCH", changed["reasons"])
        self.assertIn("FORECAST_INTERVAL_HAS_ENDED", changed["reasons"])
        self.assertEqual(snapshot["research_bias"], "upward")

    def test_paths_and_symlinks_cannot_overwrite_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/"input.csv"
            source.write_text("preserve me")
            link = Path(tmp)/"linked.csv"
            link.symlink_to(source)
            with self.assertRaises(ValueError):
                protect_inputs([source], [link])
            with redirect_stderr(io.StringIO()):
                result = main(["optimizer-study", "--csv", str(source), "--out", str(source)])
            self.assertEqual(result, 2)
            self.assertEqual(source.read_text(), "preserve me")

    def test_report_config_collision_is_rejected_before_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"metrics.json"
            path.write_text("input config must remain")
            with redirect_stderr(io.StringIO()):
                status = main(["run", "--csv", "unused.csv", "--config", str(path), "--out", tmp])
            self.assertEqual(status, 2)
            self.assertEqual(path.read_text(), "input config must remain")

    def test_latest_snapshot_preserves_synthetic_identity_and_boundary_purge(self):
        bars = generate_synthetic(400)
        X, targets, eligible, _ = prepare_dataset(bars, self.cfg)
        snapshot = latest_research(bars, X, targets, self.cfg,
                                  now=bars.index[-1]+pd.Timedelta(minutes=16))
        self.assertEqual(snapshot["status"], "SYNTHETIC_DEMO")
        self.assertEqual(snapshot["research_bias"], "withheld")
        self.assertEqual(snapshot["latest_fit_purged_observable_rows"], 2)
        self.assertLess(snapshot["training_end"], eligible[-1])
        self.assertLessEqual(snapshot["latest_training_label_exit"], snapshot["data_asof_utc"])
        self.assertTrue(np.isfinite(snapshot["predicted_return_bps"]))

    def test_missing_latest_features_do_not_reuse_an_old_row(self):
        bars = generate_synthetic(400)
        X, targets, _, _ = prepare_dataset(bars, self.cfg)
        snapshot = latest_research(bars, X.iloc[:-1], targets, self.cfg,
                                  now=bars.index[-1]+pd.Timedelta(minutes=16))
        self.assertIn("LATEST_FEATURES_UNAVAILABLE", snapshot["reasons"])
        self.assertNotIn("predicted_return_bps", snapshot)

    def test_csv_round_trip_preserves_numeric_inputs_exactly(self):
        bars = generate_synthetic(400)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"synthetic.csv"
            bars.to_csv(path, index_label="timestamp")
            reloaded = load_bars(path)
            for name in ["open", "high", "low", "close", "bid_open", "ask_open"]:
                np.testing.assert_array_equal(bars[name].to_numpy(), reloaded[name].to_numpy())

    def test_equity_chart_records_return_at_exit_time(self):
        entry = pd.Timestamp("2025-01-06T12:15:00Z")
        exit_ = pd.Timestamp("2025-01-06T12:30:00Z")
        ledger = pd.DataFrame({"status":["simulated"], "entry_time":[entry], "exit_time":[exit_], "equity":[1.01]},
                              index=pd.DatetimeIndex([entry-pd.Timedelta(minutes=15)]))
        series = realized_equity_series(ledger)
        self.assertEqual(series.loc[entry], 1.0)
        self.assertEqual(series.loc[exit_], 1.01)
        self.assertNotIn(ledger.index[0], series.index)


if __name__ == "__main__":
    unittest.main()
