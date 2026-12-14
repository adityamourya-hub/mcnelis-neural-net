"""Tests for chronology and accounting invariants, without network calls."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from xaubot import evaluation
from xaubot.simulation import simulate


class MeanRegressor:
    fitted_rows = []

    def __init__(self, name):
        self.name = name

    def fit(self, X, y):
        self.value = 0.0 if self.name == "zero" else float(np.mean(y))
        self.fitted_rows.append((self.name, X[:, 0].copy(), y.copy()))
        return self

    def predict(self, X):
        return np.full(len(X), self.value)


class ConstantProbability:
    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, X):
        return np.tile([1 - self.probability, self.probability], (len(X), 1))


class ConstantAbsolute:
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


def fake_models():
    return SimpleNamespace(
        make_regressor=lambda name, **kwargs: MeanRegressor(name),
        fit_direction_classifier=lambda X, y, **kwargs: ConstantProbability(float(np.mean(y > 0))),
        fit_volatility_model=lambda X, y, **kwargs: ConstantAbsolute(float(np.mean(y))),
        trimmed_mean=lambda matrix: np.mean(matrix, axis=0),
    )


def research_data(n=70):
    index = pd.date_range("2025-01-06 09:00", periods=n, freq="15min", tz="UTC", name="timestamp")
    X = pd.DataFrame({"sequence": np.arange(n, dtype=float), "second": np.sin(np.arange(n))}, index=index)
    target = np.sin(np.arange(n)) * 3 + 0.2
    labels = pd.DataFrame({
        "target_return_bps": target,
        "target_abs_bps": np.abs(target),
        "entry_time": index + pd.Timedelta(minutes=15),
        "exit_time": index + pd.Timedelta(minutes=30),
    }, index=index)
    return X, labels


def price_bars(opens=(100, 100, 101, 101, 101), start="2025-01-06 10:00", quotes=False, width=0.2):
    index = pd.date_range(start, periods=len(opens), freq="15min", tz="UTC", name="timestamp")
    opens = np.asarray(opens, dtype=float)
    frame = pd.DataFrame({"open": opens, "close": opens, "high": opens + 0.1, "low": opens - 0.1}, index=index)
    if quotes:
        for kind in ("open", "close"):
            frame[f"bid_{kind}"] = opens - width / 2
            frame[f"ask_{kind}"] = opens + width / 2
    return frame


def forecasts(index, predicted=200.0, probability=0.9, absolute=8.0):
    return pd.DataFrame({
        "pred_ensemble": predicted,
        "p_up": probability,
        "abs_forecast_bps": absolute,
        # A deliberately nonsensical label must never affect accounting/gates.
        "actual_bps": -999999.0,
    }, index=index)


class WalkForwardTests(unittest.TestCase):
    def setUp(self):
        MeanRegressor.fitted_rows = []

    def run_walk(self, X, labels, **kwargs):
        with patch.object(evaluation, "_load_model_module", return_value=fake_models()):
            return evaluation.walk_forward(
                X, labels, ["zero", "ridge", "jump"], min_train=10,
                train_window=25, test_size=8, gap=0, **kwargs
            )

    def test_purge_is_at_least_horizon_plus_one_and_labels_observed(self):
        X, labels = research_data()
        prediction, metadata = self.run_walk(X, labels)
        self.assertEqual(metadata["purged_candidate_rows"], 2)
        self.assertEqual(metadata["ensemble_members"], ["jump"])
        self.assertFalse(prediction.index.has_duplicates)
        self.assertEqual(prediction.index[0], X.index[12])
        for fold in metadata["folds"]:
            self.assertLessEqual(pd.Timestamp(fold["max_train_label_exit"]), pd.Timestamp(fold["first_test_decision_time"]))
            self.assertLessEqual(pd.Timestamp(fold["train_end"]) + pd.Timedelta(minutes=45), pd.Timestamp(fold["test_start"]))
        self.assertTrue(np.isfinite(prediction["p_up"]).all())
        json.dumps(metadata, allow_nan=False)

    def test_late_label_is_removed_even_if_row_is_far_in_the_past(self):
        X, labels = research_data()
        labels.loc[X.index[5], "exit_time"] = X.index[-1] + pd.Timedelta(days=1)
        prediction, metadata = self.run_walk(X, labels)
        self.assertGreater(len(prediction), 0)
        for _, rows, _ in MeanRegressor.fitted_rows:
            self.assertNotIn(5.0, rows)
        self.assertTrue(any(f["unobserved_label_rows_removed"] > 0 for f in metadata["folds"]))

    def test_future_features_and_targets_cannot_change_first_fold_fit(self):
        X, labels = research_data()
        first, _ = self.run_walk(X, labels)
        modified_X, modified_y = X.copy(), labels.copy()
        modified_X.loc[X.index[12]:, "second"] = 100000
        modified_y.loc[X.index[12]:, "target_return_bps"] = 100000
        second, _ = self.run_walk(modified_X, modified_y)
        np.testing.assert_allclose(first.loc[first["fold"] == 0, "pred_ensemble"], second.loc[second["fold"] == 0, "pred_ensemble"])

    def test_unknown_tail_and_incomplete_features_are_counted_and_skipped(self):
        X, labels = research_data()
        X.iloc[0, 1] = np.nan
        labels.loc[labels.index[-2]:, "target_return_bps"] = np.nan
        prediction, metadata = self.run_walk(X, labels)
        self.assertEqual(metadata["rows_excluded_incomplete_features"], 1)
        self.assertEqual(metadata["rows_excluded_unknown_target"], 2)
        self.assertNotIn(labels.index[-1], prediction.index)

    def test_probability_baseline_uses_training_prevalence(self):
        X, labels = research_data()
        labels["target_return_bps"] = 1.0
        labels.loc[labels.index[12]:, "target_return_bps"] = -1.0
        prediction, _ = self.run_walk(X, labels)
        first = prediction.loc[prediction["fold"] == 0]
        self.assertTrue((first["baseline_p_up"] == 1).all())
        self.assertTrue((first["actual_bps"] == -1).all())

    def test_horizon_three_increases_purge(self):
        X, labels = research_data()
        labels["exit_time"] = X.index + pd.Timedelta(minutes=60)
        _, metadata = self.run_walk(X, labels, horizon=3)
        self.assertEqual(metadata["purged_candidate_rows"], 4)

    def test_naive_timestamps_are_rejected(self):
        X, labels = research_data()
        X.index = X.index.tz_localize(None)
        with self.assertRaises(ValueError):
            self.run_walk(X, labels)


class ForecastSummaryTests(unittest.TestCase):
    def test_paired_hac_bootstrap_and_baselines_are_reported(self):
        n = 120
        actual = np.sin(np.arange(n) / 3) * 3
        frame = pd.DataFrame({
            "actual_bps": actual, "pred_zero": 0.0, "pred_ridge": actual * 0.2,
            "pred_ensemble": actual * 0.8, "p_up": np.where(actual > 0, 0.7, 0.3),
            "baseline_p_up": 0.5, "abs_forecast_bps": 2.0,
        })
        summary = evaluation.summarize_predictions(frame)
        self.assertLess(summary["models"]["ensemble"]["rmse_bps"], summary["models"]["ridge"]["rmse_bps"])
        comparison = summary["ensemble_vs_ridge"]
        self.assertLess(comparison["mean_loss_difference"], 0)
        self.assertEqual(comparison["hac"]["status"], "ok")
        self.assertGreaterEqual(comparison["hac"]["p_value"], 0)
        self.assertLess(comparison["block_bootstrap"]["interval_95"][1], 0)
        self.assertIn("ljung_box", summary["residual_diagnostics"])
        json.dumps(summary, allow_nan=False)

    def test_short_history_does_not_manufacture_significance(self):
        frame = pd.DataFrame({"actual_bps": [1, -1, 2], "pred_ridge": 0, "pred_ensemble": 1})
        summary = evaluation.summarize_predictions(frame)
        self.assertEqual(summary["ensemble_vs_ridge"]["hac"]["status"], "insufficient_data")
        self.assertIsNone(summary["ensemble_vs_ridge"]["hac"]["p_value"])


class SimulationTests(unittest.TestCase):
    def test_long_uses_ask_entry_bid_exit_and_exact_accounting(self):
        bars = price_bars(quotes=True)
        ledger, summary = simulate(bars, forecasts(bars.index[:1]), slippage_bps=0, edge_buffer_bps=0)
        row = ledger.iloc[0]
        self.assertEqual(row["status"], "simulated")
        self.assertAlmostEqual(row["entry_fill"], 100.1)
        self.assertAlmostEqual(row["exit_fill"], 100.9)
        self.assertAlmostEqual(row["gross_bps"], 100)
        self.assertAlmostEqual(row["net_bps"], 80)
        self.assertAlmostEqual(row["costs_bps"], 20)
        self.assertAlmostEqual(row["gross_bps"] - row["costs_bps"], row["net_bps"])
        self.assertEqual(summary["n_trades"], 1)
        self.assertAlmostEqual(summary["ending_equity"], 1.008)

    def test_short_uses_bid_entry_ask_exit(self):
        bars = price_bars(opens=(100, 100, 99, 99, 99), quotes=True)
        ledger, _ = simulate(bars, forecasts(bars.index[:1], -200, 0.1), slippage_bps=0, edge_buffer_bps=0)
        row = ledger.iloc[0]
        self.assertAlmostEqual(row["entry_fill"], 99.9)
        self.assertAlmostEqual(row["exit_fill"], 99.1)
        self.assertAlmostEqual(row["net_bps"], 80)

    def test_fallback_spread_and_slippage_are_charged_both_sides(self):
        bars = price_bars(opens=(100,) * 5)
        ledger, summary = simulate(bars, forecasts(bars.index[:1], predicted=10), spread_bps=2, slippage_bps=0.5)
        row = ledger.iloc[0]
        self.assertAlmostEqual(row["gross_bps"], 0)
        self.assertAlmostEqual(row["net_bps"], -3)
        self.assertAlmostEqual(row["spread_cost_bps"], 2)
        self.assertAlmostEqual(row["slippage_cost_bps"], 1)
        self.assertEqual(summary["costs_source"], "modeled_spread")

    def test_event_blackout_blocks_and_missing_mask_entries_fail_closed(self):
        bars = price_bars()
        pred = forecasts(bars.index[:2])
        mask = pd.Series([True], index=bars.index[:1])
        ledger, summary = simulate(bars, pred, events_mask=mask)
        self.assertEqual(summary["n_trades"], 0)
        self.assertEqual(ledger.iloc[0]["reason"], "event_blackout")
        self.assertEqual(ledger.iloc[1]["reason"], "event_coverage_missing")

    def test_missing_calendar_is_unknown_not_verified_empty(self):
        bars = price_bars()
        _, summary = simulate(bars, forecasts(bars.index[:1]))
        self.assertEqual(summary["event_coverage"], "unknown")

    def test_future_open_is_never_fabricated(self):
        bars = price_bars()
        ledger, summary = simulate(bars, forecasts(bars.index[-1:]))
        self.assertEqual(summary["n_trades"], 0)
        self.assertEqual(ledger.iloc[0]["reason"], "unavailable_future_open")
        self.assertTrue(pd.isna(ledger.iloc[0]["entry_fill"]))

    def test_gap_and_utc_day_crossing_are_excluded(self):
        bars = price_bars()
        bars = bars.drop(bars.index[1])
        ledger, _ = simulate(bars, forecasts(bars.index[:1]))
        self.assertEqual(ledger.iloc[0]["reason"], "non_contiguous_bars")
        overnight = price_bars(start="2025-01-06 23:30")
        ledger, _ = simulate(overnight, forecasts(overnight.index[:1]))
        self.assertEqual(ledger.iloc[0]["reason"], "utc_day_crossing_excluded")

    def test_halt_uses_loss_already_realized_before_next_decision(self):
        bars = price_bars(opens=(100, 100, 90, 90, 90))
        ledger, summary = simulate(
            bars, forecasts(bars.index[:2], predicted=1000), spread_bps=0,
            slippage_bps=0, drawdown_halt=0.05,
        )
        self.assertEqual(ledger.iloc[0]["status"], "simulated")
        self.assertEqual(ledger.iloc[1]["reason"], "drawdown_halt")
        self.assertLessEqual(ledger.iloc[0]["exit_time"], ledger.iloc[1]["decision_time"])
        self.assertTrue(summary["halt_triggered"])
        self.assertAlmostEqual(summary["ending_equity"], 0.9)

    def test_future_spread_cannot_change_current_eligibility(self):
        bars = price_bars(opens=(100,) * 5, quotes=True, width=0.01)
        bars.loc[bars.index[1:], "bid_open"] = 99.5
        bars.loc[bars.index[1:], "ask_open"] = 100.5
        ledger, _ = simulate(bars, forecasts(bars.index[:1], predicted=10), slippage_bps=0, edge_buffer_bps=0)
        row = ledger.iloc[0]
        self.assertEqual(row["status"], "simulated")
        self.assertAlmostEqual(row["estimated_round_trip_cost_bps"], 1)
        self.assertAlmostEqual(row["costs_bps"], 100)

    def test_probability_gate_and_volatility_exposure(self):
        bars = price_bars()
        ledger, _ = simulate(bars, forecasts(bars.index[:1], predicted=200, probability=0.2))
        self.assertEqual(ledger.iloc[0]["reason"], "probability_disagreement")
        ledger, _ = simulate(bars, forecasts(bars.index[:1], absolute=32), max_exposure=0.75, target_abs_bps=8)
        self.assertAlmostEqual(ledger.iloc[0]["exposure"], 0.25)

    def test_higher_horizon_is_explicitly_rejected(self):
        bars = price_bars()
        with self.assertRaisesRegex(ValueError, "horizon=1"):
            simulate(bars, forecasts(bars.index[:1]), horizon=2)


if __name__ == "__main__":
    unittest.main()
