"""Data-boundary, chronology, and causal-feature tests; never call the network."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from xaubot.data import (event_blackout_mask, fetch_oanda_bars, load_bars,
                         load_events, load_macro, validate_bars)
from xaubot.features import build_features, build_targets
from xaubot.synthetic import generate_synthetic


class DataFeaturesTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "bars.csv"
        self.bars = generate_synthetic(n=240, seed=11)

    def save(self, frame):
        frame.to_csv(self.path, index=True, index_label="timestamp")
        return self.path

    def test_loader_rejects_naive_duplicate_unsorted_identity_and_wrong_granularity(self):
        naive = self.bars.copy()
        naive.index = naive.index.tz_localize(None)
        with self.assertRaisesRegex(ValueError, "timezone"):
            load_bars(self.save(naive))
        duplicate = pd.concat([self.bars.iloc[:3], self.bars.iloc[2:]])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_bars(self.save(duplicate))
        with self.assertRaisesRegex(ValueError, "increasing"):
            load_bars(self.save(self.bars.iloc[::-1]))
        wrong_identity = self.bars.copy()
        wrong_identity.loc[wrong_identity.index[5], "symbol"] = "GLD"
        with self.assertRaisesRegex(ValueError, "XAU_USD"):
            load_bars(self.save(wrong_identity))
        wrong_interval = self.bars.copy()
        wrong_interval.index = pd.date_range("2024-01-08T00:00:00Z", periods=len(wrong_interval), freq="h")
        with self.assertRaisesRegex(ValueError, "granularity"):
            load_bars(self.save(wrong_interval), bar_minutes=15)

    def test_loader_rejects_bad_ohlc_and_crossed_quotes(self):
        bad = self.bars.copy()
        bad.loc[bad.index[9], "high"] = bad.close.iloc[9] * 0.9
        with self.assertRaisesRegex(ValueError, "OHLC"):
            load_bars(self.save(bad))
        bad = self.bars.copy()
        bad.loc[bad.index[9], "ask_open"] = bad.bid_open.iloc[9] * 0.99
        with self.assertRaisesRegex(ValueError, "bid_open"):
            load_bars(self.save(bad))
        bad = self.bars.copy()
        bad.loc[bad.index[9], "close"] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            load_bars(self.save(bad))

    def test_loader_drops_only_trailing_incomplete_and_preserves_real_gaps(self):
        incomplete = self.bars.copy()
        incomplete.loc[incomplete.index[-2:], "complete"] = False
        loaded = load_bars(self.save(incomplete))
        self.assertEqual(len(loaded), len(incomplete) - 2)
        self.assertEqual(loaded.attrs["excluded_incomplete"], 2)
        self.assertEqual(loaded.attrs["source"], "SYNTHETIC")
        incomplete.loc[incomplete.index[10], "complete"] = False
        with self.assertRaisesRegex(ValueError, "only at the end"):
            load_bars(self.save(incomplete))
        missing = self.bars.drop(self.bars.index[30])
        loaded = load_bars(self.save(missing))
        self.assertEqual(len(loaded), len(missing))
        self.assertEqual(loaded.attrs["gap_count"], 1)
        self.assertNotIn(self.bars.index[30], loaded.index)

    def test_future_price_changes_cannot_change_present_features(self):
        before = build_features(self.bars)
        modified = self.bars.copy()
        price_columns = [col for col in modified if col in ("open", "high", "low", "close") or col.startswith(("bid_", "ask_"))]
        modified.loc[modified.index[141:], price_columns] *= 1.17
        modified.loc[modified.index[141:], "volume"] *= 4
        after = build_features(modified)
        assert_frame_equal(before.iloc[:141], after.iloc[:141], check_exact=True)
        self.assertFalse(np.allclose(before.ret_1.iloc[141:], after.ret_1.iloc[141:], equal_nan=True))

    def test_revalidation_preserves_original_incomplete_exclusion_audit(self):
        incoming = self.bars.copy()
        incoming.loc[incoming.index[-2:], "complete"] = False
        cleaned = load_bars(self.save(incoming))
        self.assertEqual(cleaned.attrs["excluded_incomplete"], 2)
        rechecked = validate_bars(validate_bars(cleaned))
        self.assertEqual(rechecked.attrs["excluded_incomplete"], 2)
        self.assertEqual(len(rechecked), len(incoming) - 2)
        # Newly invalid trailing data add to the audit once, not on every pass.
        rechecked.loc[rechecked.index[-1], "complete"] = False
        newly_cleaned = validate_bars(rechecked)
        self.assertEqual(newly_cleaned.attrs["excluded_incomplete"], 3)
        self.assertEqual(validate_bars(newly_cleaned).attrs["excluded_incomplete"], 3)

    def test_unknown_observed_spread_is_not_asserted_zero(self):
        bare = self.bars.drop(columns=["bid_open", "ask_open", "bid_close", "ask_close"])
        features = build_features(bare)
        self.assertTrue(features.spread_bps.isna().all())
        self.assertEqual(features.attrs["spread_source"], "UNKNOWN")

    def test_next_open_labels_use_correct_timing_and_unknown_tail(self):
        target = build_targets(self.bars, horizon=1)
        expected = 10000 * (self.bars.open.iloc[2] / self.bars.open.iloc[1] - 1)
        self.assertAlmostEqual(target.target_return_bps.iloc[0], expected, places=10)
        self.assertEqual(target.entry_time.iloc[0], self.bars.index[1])
        self.assertEqual(target.exit_time.iloc[0], self.bars.index[2])
        self.assertTrue(target.target_return_bps.iloc[-2:].isna().all())
        self.assertTrue(target.exit_time.iloc[-2:].isna().all())
        h3 = build_targets(self.bars, horizon=3)
        self.assertAlmostEqual(h3.target_return_bps.iloc[0],
                               10000 * (self.bars.open.iloc[4] / self.bars.open.iloc[1] - 1), places=10)
        self.assertEqual(h3.exit_time.iloc[0], self.bars.index[4])

    def test_gap_and_weekend_crossing_labels_are_invalid(self):
        bars = generate_synthetic(n=600, seed=11)
        self.assertFalse((bars.index.dayofweek >= 5).any())
        gaps = np.flatnonzero(np.diff(bars.index.as_unit("ns").asi8) != pd.Timedelta(minutes=15).value)
        self.assertTrue(len(gaps) > 0)
        targets = build_targets(bars)
        for gap_at in gaps:
            self.assertTrue(targets.target_return_bps.iloc[gap_at - 1:gap_at + 1].isna().all())
        known = targets.dropna()
        self.assertTrue(((known.exit_time - known.entry_time) == pd.Timedelta(minutes=15)).all())
        self.assertTrue((known.entry_time.dt.dayofweek < 5).all())
        self.assertTrue((known.exit_time.dt.dayofweek < 5).all())
        missing = self.bars.drop(self.bars.index[40])
        targets = build_targets(missing)
        self.assertTrue(pd.isna(targets.loc[self.bars.index[38], "target_return_bps"]))
        self.assertTrue(pd.isna(targets.loc[self.bars.index[39], "target_return_bps"]))

    def test_macro_is_available_only_on_release_and_revisions_stay_later(self):
        macro_path = Path(self.directory.name) / "macro.csv"
        raw = pd.DataFrame({
            "series": ["yield", "yield"],
            "observation_time": ["2024-01-01T00:00:00Z"] * 2,
            "available_at": ["2024-01-08T01:00:00Z", "2024-01-08T02:00:00Z"],
            "value": [4.0, 4.5],
        })
        raw.to_csv(macro_path, index=False)
        macro = load_macro(macro_path)
        features = build_features(self.bars, macro=macro)
        # The 00:45 bar finishes at 01:00, when the first release is available.
        self.assertTrue(pd.isna(features.macro_yield.iloc[2]))
        self.assertEqual(features.macro_yield.iloc[3], 4.0)
        self.assertEqual(features.macro_yield_age_hours.iloc[3], 0.0)
        self.assertEqual(features.macro_yield.iloc[6], 4.0)
        self.assertEqual(features.macro_yield.iloc[7], 4.5)
        revised = macro.copy()
        revised.loc[1, "value"] = 9000.0
        future_modified = build_features(self.bars, macro=revised)
        assert_frame_equal(features.iloc[:7], future_modified.iloc[:7], check_exact=True)
        raw.loc[1, "available_at"] = raw.loc[0, "available_at"]
        raw.to_csv(macro_path, index=False)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_macro(macro_path)

    def test_event_window_checks_the_next_holding_interval(self):
        event_path = Path(self.directory.name) / "events.csv"
        pd.DataFrame({"timestamp": ["2024-01-08T01:00:00Z"], "name": ["Example release"],
                      "source": ["Synthetic test calendar"]}).to_csv(event_path, index=False)
        events = load_events(event_path)
        mask = event_blackout_mask(self.bars.index, events, before_minutes=0, after_minutes=0)
        self.assertFalse(mask.iloc[0])
        self.assertTrue(mask.iloc[2])  # 00:45 to 01:00 touches the event at exit.
        self.assertTrue(mask.iloc[3])  # 01:00 to 01:15 touches it at entry.
        self.assertFalse(mask.iloc[4])
        unknown = event_blackout_mask(self.bars.index, None)
        self.assertFalse(unknown.any())
        self.assertEqual(unknown.attrs["calendar_coverage"], "UNKNOWN")

    def test_old_observation_revision_cannot_replace_newer_released_observation(self):
        macro_path = Path(self.directory.name) / "macro_revisions.csv"
        raw = pd.DataFrame({
            "series": ["cpi"] * 6,
            "observation_time": ["2024-01-01T00:00:00Z", "2024-02-01T00:00:00Z",
                                 "2024-01-01T00:00:00Z", "2024-02-01T00:00:00Z",
                                 "2024-02-01T00:00:00Z", "2024-03-01T00:00:00Z"],
            "available_at": ["2024-02-01T00:00:00Z", "2024-03-01T00:00:00Z",
                             "2024-04-01T01:00:00Z", "2024-04-01T02:00:00Z",
                             "2024-04-01T03:00:00Z", "2024-04-01T03:00:00Z"],
            "value": [10.0, 20.0, 999.0, 21.0, 22.0, 30.0],
        })
        raw.to_csv(macro_path, index=False)
        macro = load_macro(macro_path)  # Two observation dates at one release are valid.
        bars = self.bars.copy()
        bars.index = pd.date_range("2024-04-01T00:00:00Z", periods=len(bars), freq="15min", name="timestamp")
        features = build_features(bars, macro=macro)
        self.assertEqual(features.macro_cpi.iloc[2], 20.0)
        self.assertEqual(features.macro_cpi.iloc[3], 20.0)  # April revision to January is not current.
        self.assertAlmostEqual(features.macro_cpi_age_hours.iloc[3] - features.macro_cpi_age_hours.iloc[2], 0.25)
        self.assertEqual(features.macro_cpi.iloc[7], 21.0)  # Latest February observation is revised.
        self.assertEqual(features.macro_cpi_age_hours.iloc[7], 0.0)
        self.assertEqual(features.macro_cpi.iloc[11], 30.0)  # March beats a simultaneous February revision.
        self.assertEqual(features.macro_cpi_age_hours.iloc[11], 0.0)

    def test_all_synthetic_scenarios_are_positive_reproducible_and_conspicuous(self):
        for scenario in ("regime", "null", "jumps"):
            first = generate_synthetic(n=200, seed=37, scenario=scenario)
            second = generate_synthetic(n=200, seed=37, scenario=scenario)
            assert_frame_equal(first, second, check_exact=True)
            self.assertEqual(first.attrs["source"], "SYNTHETIC")
            self.assertTrue(first.source.eq("SYNTHETIC").all())
            self.assertTrue((first[["open", "high", "low", "close"]] > 0).all().all())
            validate_bars(first)


def _api_payload(times, complete=True):
    candles = []
    for i, ts in enumerate(times):
        price = 2000.0
        components = {}
        for component, offset in (("mid", 0.0), ("bid", -0.2), ("ask", 0.2)):
            components[component] = {"o": str(price + offset), "h": str(price + offset + 2),
                                     "l": str(price + offset - 2), "c": str(price + offset + 1)}
        candles.append({"time": ts.isoformat(), "complete": complete, "volume": 20, **components})
    return {"instrument": "XAU_USD", "granularity": "M15", "candles": candles}


class OandaAdapterTests(unittest.TestCase):
    def test_read_only_pagination_identity_and_complete_quotes_without_network(self):
        times = pd.date_range("2024-01-08T00:00:00Z", periods=5001, freq="15min")
        calls = []
        def fake_request(url, token):
            calls.append(url)
            parsed = urlparse(url)
            self.assertTrue(parsed.path.endswith("/instruments/XAU_USD/candles"))
            self.assertNotIn("orders", url)
            query = parse_qs(parsed.query)
            self.assertEqual(query["price"], ["MBA"])
            self.assertLessEqual(int(query["count"][0]), 5000)
            if len(calls) == 1:
                return _api_payload(times[1:])
            self.assertIn("to", query)
            return _api_payload(times[:2])
        with patch("xaubot.data._oanda_json", side_effect=fake_request):
            bars = fetch_oanda_bars("TEST-TOKEN", count=5001, account_id="101-001-123")
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(bars), 5001)
        self.assertEqual(bars.attrs["endpoint_scope"], "account")
        self.assertFalse(bars.index.has_duplicates)
        self.assertTrue({"bid_open", "ask_open", "bid_close", "ask_close"}.issubset(bars))
        self.assertNotIn("TEST-TOKEN", str(bars.attrs))
        self.assertNotIn("101-001-123", str(bars.attrs))

    def test_rejects_wrong_provider_identity_and_path_injection(self):
        data = _api_payload(pd.date_range("2024-01-08T00:00:00Z", periods=5, freq="15min"))
        data["instrument"] = "EUR_USD"
        with patch("xaubot.data._oanda_json", return_value=data):
            with self.assertRaisesRegex(RuntimeError, "different instrument"):
                fetch_oanda_bars("TEST-TOKEN", count=5)
        with self.assertRaisesRegex(ValueError, "account_id"):
            fetch_oanda_bars("TEST-TOKEN", account_id="abc/../../orders")


if __name__ == "__main__":
    unittest.main()
