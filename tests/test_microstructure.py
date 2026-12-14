"""Deterministic matching, quote-quality, and replay-invariant tests."""
import tempfile
import unittest
from pathlib import Path
from decimal import Decimal
from microstructure.book import LimitOrderBook
from microstructure.quotes import load_quotes, summarize
from microstructure.replay import replay


class MatchingTests(unittest.TestCase):
    def setUp(self):
        self.b = LimitOrderBook()

    def test_fifo_partial_and_market(self):
        self.b.add("a", "S", 101, 4)
        self.b.add("b", "S", 101, 3)
        fills, remain = self.b.execute("B", 5)
        self.assertEqual([(f.resting_id, f.quantity) for f in fills], [("a", 4), ("b", 1)])
        self.assertEqual(remain, 0)
        self.assertEqual(self.b.depth()["S"], [{"price_ticks": 101, "quantity": 2}])
        self.assertTrue(self.b.check())

    def test_best_price_before_time(self):
        self.b.add("far", "S", 105, 1)
        self.b.add("near", "S", 103, 2)
        got, missing = self.b.execute("B", 5, 104)
        self.assertEqual([f.resting_id for f in got], ["near"])
        self.assertEqual(missing, 3)

    def test_crossing_rejected(self):
        self.b.add("a", "S", 101, 1)
        with self.assertRaises(ValueError):
            self.b.add("b", "B", 101, 1)
        self.assertTrue(self.b.check())

    def test_resize_keeps_priority(self):
        self.b.add("a", "S", 101, 5)
        self.b.add("b", "S", 101, 5)
        self.b.replace("a", 2)
        got, _ = self.b.execute("B", 2)
        self.assertEqual(got[0].resting_id, "a")

    def test_increase_loses_priority(self):
        self.b.add("a", "S", 101, 1)
        self.b.add("b", "S", 101, 1)
        self.b.replace("a", 3)
        got, _ = self.b.execute("B", 1)
        self.assertEqual(got[0].resting_id, "b")

    def test_cancel_and_empty(self):
        self.b.add("x", "B", 99, 1)
        self.b.cancel("x")
        self.assertIsNone(self.b.best("B"))
        with self.assertRaises(KeyError):
            self.b.cancel("x")

    def test_rejected_replace_is_atomic_to_contents(self):
        self.b.add("a", "B", 99, 4)
        self.b.add("s", "S", 101, 1)
        with self.assertRaises(ValueError):
            self.b.replace("a", 2, 101)
        self.assertEqual(self.b.orders["a"].quantity, 4)
        self.assertEqual(self.b.orders["a"].price_ticks, 99)

    def test_invalid_quantity(self):
        with self.assertRaises(ValueError):
            self.b.add("a", "B", 99, 0)


class ReplayTests(unittest.TestCase):
    def _csv(self, content):
        tmp = tempfile.TemporaryDirectory()
        p = Path(tmp.name) / "file.csv"
        p.write_text(content)
        self.addCleanup(tmp.cleanup)
        return p

    def test_quote_metrics(self):
        p = self._csv("timestamp,bid,ask,bid_size,ask_size\n"
                      "2026-01-01T00:00:00Z,4300.0,4300.4,2,1\n"
                      "2026-01-01T00:00:04Z,4300.1,4300.5,2,1\n")
        rows = load_quotes(p)
        result = summarize(rows, 3000)
        self.assertEqual(result["stale_intervals"], 1)
        self.assertEqual(rows[0].midpoint, Decimal("4300.2"))
        self.assertEqual(rows[0].microprice, (Decimal("4300.4")*2+Decimal("4300.0"))/3)
        self.assertEqual(result["source_type"], "BROKER_TOP_OF_BOOK_NOT_L2")

    def test_crossed_quote(self):
        p = self._csv("timestamp,bid,ask\n2026-01-01T00:00:00Z,101,100\n")
        with self.assertRaises(ValueError):
            load_quotes(p)

    def test_naive_timestamp(self):
        p = self._csv("timestamp,bid,ask\n2026-01-01T00:00:00,100,101\n")
        with self.assertRaises(ValueError):
            load_quotes(p)

    def test_reverse_time_rejected(self):
        p = self._csv("timestamp,bid,ask\n2026-01-01T00:00:01Z,100,101\n2026-01-01T00:00:00Z,100,101\n")
        with self.assertRaises(ValueError):
            load_quotes(p)

    def test_book_replay(self):
        p = self._csv("sequence,operation,order_id,side,price_ticks,quantity\n"
                      "0,add,a,S,101,2\n1,execute,,B,,1\n")
        result = replay(p)
        self.assertEqual(result["events"], 2)
        self.assertEqual(result["executions"][0]["resting_id"], "a")
        self.assertEqual(result["best_ask_ticks"], 101)

    def test_seq_gap_rejected(self):
        p = self._csv("sequence,operation,order_id,side,price_ticks,quantity\n"
                      "3,add,a,B,100,2\n5,cancel,a,,,\n")
        with self.assertRaisesRegex(ValueError, "sequence"):
            replay(p)


if __name__ == "__main__":
    unittest.main()
