"""No account credentials or network required; all test prices are synthetic."""
from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from microstructure.oanda_capture import (
    Recorder, SOURCE_FIXTURE, capture, parse_quote, process_line, _request,
)
from microstructure.quote_costs import (
    Observation, analyze, m15_cost_pairs, parse_time, pct, read_quotes,
)


def price(bid="4200", ask="4200.4", *, tradeable=True):
    return {"type": "PRICE", "instrument": "XAU_USD",
            "time": "2026-01-01T00:00:00.123456789Z", "tradeable": tradeable,
            "bids": [{"price": bid, "liquidity": 4}],
            "asks": [{"price": ask, "liquidity": 2}]}


class QuoteCaptureTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.path = self.folder / "prices.csv"
        self.events = self.folder / "events.jsonl"

    def test_best_bucket_and_timestamp(self):
        event = price()
        event["bids"].insert(0, {"price": "4199.98", "liquidity": 500})
        event["asks"].insert(0, {"price": "4200.43", "liquidity": 800})
        at = datetime(2026, 1, 2, tzinfo=timezone.utc)
        r = parse_quote(event, at, 1, 123, "s", SOURCE_FIXTURE)
        self.assertEqual(r["bid"], "4200")
        self.assertEqual(r["ask"], "4200.4")
        self.assertEqual(r["provider_time"], "2026-01-01T00:00:00.123456789Z")
        self.assertEqual(r["bid_size"], "4")

    def test_reject_cross_and_unknown_instrument(self):
        with self.assertRaises(ValueError):
            parse_quote(price("4201", "4200"), datetime.now(timezone.utc), 1, 1, "s", SOURCE_FIXTURE)
        p = price()
        p["instrument"] = "EUR_USD"
        with self.assertRaises(ValueError):
            parse_quote(p, datetime.now(timezone.utc), 1, 1, "s", SOURCE_FIXTURE)

    def test_nontradeable_is_skipped(self):
        self.assertIsNone(parse_quote(price(tradeable=False), datetime.now(timezone.utc), 1, 1, "s", SOURCE_FIXTURE))

    def test_finite_prices(self):
        with self.assertRaises(ValueError):
            parse_quote(price("NaN"), datetime.now(timezone.utc), 1, 1, "s", SOURCE_FIXTURE)

    def test_heartbeat_and_untradeable(self):
        with Recorder(self.path, self.events, SOURCE_FIXTURE) as rec:
            at = datetime(2026, 1, 1, tzinfo=timezone.utc)
            rec.record(price(), at, 123)
            rec.record({"type": "HEARTBEAT", "time": "2026-01-01T00:00:05Z"}, at+timedelta(seconds=5), 124)
            rec.record(price(tradeable=False), at+timedelta(seconds=6), 125)
            self.assertEqual(rec.stats.prices_written, 1)
            self.assertEqual(rec.stats.heartbeats, 1)
            self.assertEqual(rec.stats.nontradeable, 1)
        self.assertEqual(len(read_quotes(self.path)), 1)
        self.assertEqual(len(self.events.read_text().splitlines()), 3)

    def test_same_or_backwards_receive_time_rejected(self):
        with Recorder(self.path, self.events, SOURCE_FIXTURE) as rec:
            at = datetime(2026, 1, 1, tzinfo=timezone.utc)
            rec.record(price(), at, 123)
            rec.record(price(), at, 124)
            self.assertEqual(rec.stats.skipped_clock_backwards, 1)
            self.assertEqual(rec.stats.prices_written, 1)

    def test_existing_schema_mismatch(self):
        self.path.write_text("timestamp,bid,ask\n")
        with self.assertRaises(ValueError):
            with Recorder(self.path, self.events, SOURCE_FIXTURE):
                pass

    def test_no_same_csv_events_path(self):
        with self.assertRaises(ValueError):
            Recorder(self.path, self.path, SOURCE_FIXTURE)

    def test_request_is_read_only_and_correct_host(self):
        r = _request("practice", "test-account", "secret-for-test")
        self.assertEqual(r.get_method(), "GET")
        self.assertIn("stream-fxpractice.oanda.com", r.full_url)
        self.assertIn("XAU_USD", r.full_url)
        self.assertNotIn("secret-for-test", r.full_url)
        self.assertEqual(r.headers["Authorization"], "Bearer secret-for-test")

    def test_capture_fake_read_only_feed(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def __iter__(self):
                return iter([json.dumps(price()).encode()+b"\n",
                             b'{"type":"HEARTBEAT"}\n',
                             json.dumps(price()).encode()+b"\n"])
        invoked = []
        def opener(req, timeout):
            invoked.append((req.get_method(),timeout))
            return Response()
        with Recorder(self.path, self.events, SOURCE_FIXTURE) as rec:
            result = capture(rec, environment="practice", account_id="test-id",
                             token="not-real", seconds=3, max_prices=2,
                             opener=opener)
        self.assertEqual(result["prices_written"], 2)
        self.assertEqual(result["heartbeats"], 1)
        self.assertEqual(invoked, [("GET",8)])


class CostTests(unittest.TestCase):
    def obs(self, t, bid="4200", ask="4200.4"):
        return Observation(t, Decimal(bid), Decimal(ask), None, "fixture", None, None)

    def test_pct(self):
        self.assertEqual(pct([10, 1, 2, 4, 5], 95), 10)
        self.assertEqual(pct([10, 1, 2, 4, 5], 50), 4)

    def test_time_requires_tz(self):
        with self.assertRaises(ValueError): parse_time("2026-01-01T00:00:00")

    def test_m15_boundary_pairs(self):
        base = datetime(2026,1,1,0,0,0,tzinfo=timezone.utc)
        quotes = [self.obs(base+timedelta(milliseconds=400)),
                  self.obs(base+timedelta(minutes=15,milliseconds=600))]
        r = m15_cost_pairs(quotes, max_start_age_ms=1000)
        self.assertEqual(len(r), 1)
        self.assertGreater(r[0]["quote_only_long_drag_bps"], 0)
        self.assertGreater(r[0]["quote_only_short_drag_bps"], 0)
        self.assertEqual(m15_cost_pairs(quotes, max_start_age_ms=300), [])

    def test_model_spread_comparison(self):
        base = datetime(2026,1,1,0,0,0,tzinfo=timezone.utc)
        quotes = [self.obs(base), self.obs(base+timedelta(milliseconds=100))]
        r = analyze(quotes,model_spread_bps=0.1,slippage_per_side_bps=0.5)
        self.assertEqual(r["quotes"], 2)
        self.assertGreater(r["observed_spread_bps"]["p95"], 0.1)
        self.assertEqual(r["model_assumptions"]["observed_quote_fraction_over_baseline_spread"], 1.0)

    def test_staleness_detected(self):
        base=datetime(2026,1,1,tzinfo=timezone.utc)
        r=analyze([self.obs(base),self.obs(base+timedelta(seconds=6))])
        self.assertEqual(r["observed_gaps_exceeding_threshold"],1)

    def test_mixed_sources_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"test.csv"
            p.write_text("timestamp,bid,ask,source\n"
                         "2026-01-01T00:00:00Z,4200,4201,x\n"
                         "2026-01-01T00:00:01Z,4200,4201,y\n")
            with self.assertRaises(ValueError): read_quotes(p)

    def test_crossed_csv_quote_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"test.csv"
            p.write_text("timestamp,bid,ask\n2026-01-01T00:00:00Z,4201,4200\n")
            with self.assertRaises(ValueError): read_quotes(p)


if __name__ == "__main__": unittest.main()
