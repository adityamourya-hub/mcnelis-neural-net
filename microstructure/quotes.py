"""Broker top-of-book quote quality and deterministic chronological replay.

A broker bid/ask feed is NOT exchange L2 depth. Optional sizes describe only
provider-quoted top-of-book quantities, not consolidated market liquidity.
"""
import csv
import json
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import median


def _dec(value, field):
    try:
        d = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError(f"invalid {field}") from None
    if not d.is_finite():
        raise ValueError(f"nonfinite {field}")
    return d


def _dt(value):
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        raise ValueError("invalid ISO timestamp") from None
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("timestamp needs explicit timezone")
    return stamp


@dataclass(frozen=True)
class Quote:
    timestamp: datetime
    bid: Decimal
    ask: Decimal
    bid_size: Decimal | None = None
    ask_size: Decimal | None = None

    @property
    def midpoint(self):
        return (self.bid + self.ask) / 2

    @property
    def spread_bps(self):
        return (self.ask - self.bid) * Decimal(10000) / self.midpoint

    @property
    def imbalance(self):
        if self.bid_size is None or self.ask_size is None:
            return None
        return (self.bid_size - self.ask_size) / (self.bid_size + self.ask_size)

    @property
    def microprice(self):
        if self.bid_size is None or self.ask_size is None:
            return None
        return (self.ask * self.bid_size + self.bid * self.ask_size) / (self.bid_size + self.ask_size)


def load_quotes(path):
    path = Path(path)
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        needed = {"timestamp", "bid", "ask"}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError("expected columns timestamp,bid,ask")
        previous = None
        for rownum, r in enumerate(reader, 2):
            stamp = _dt(r["timestamp"])
            if previous is not None and stamp <= previous:
                raise ValueError(f"row {rownum}: timestamps must be strictly increasing")
            previous = stamp
            bid, ask = _dec(r["bid"], "bid"), _dec(r["ask"], "ask")
            if bid <= 0 or ask <= 0 or ask < bid:
                raise ValueError(f"row {rownum}: invalid or crossed quote")
            bs, az = r.get("bid_size"), r.get("ask_size")
            if bool(bs) != bool(az):
                raise ValueError(f"row {rownum}: both sizes needed or neither")
            bid_size = _dec(bs, "bid_size") if bs else None
            ask_size = _dec(az, "ask_size") if az else None
            if bid_size is not None and (bid_size <= 0 or ask_size <= 0):
                raise ValueError(f"row {rownum}: quote sizes must be positive")
            rows.append(Quote(stamp, bid, ask, bid_size, ask_size))
    if not rows:
        raise ValueError("empty quote feed")
    return rows


def summarize(quotes, stale_after_ms=3000):
    if type(stale_after_ms) is not int or stale_after_ms <= 0:
        raise ValueError("stale_after_ms must be positive integer")
    if not quotes:
        raise ValueError("no quotes")
    gaps = [(b.timestamp - a.timestamp).total_seconds() * 1000
            for a, b in zip(quotes, quotes[1:])]
    spreads = [float(q.spread_bps) for q in quotes]
    observed = sum(q.imbalance is not None for q in quotes)
    return {
        "source_type": "BROKER_TOP_OF_BOOK_NOT_L2",
        "count": len(quotes),
        "first_timestamp": quotes[0].timestamp.isoformat(),
        "last_timestamp": quotes[-1].timestamp.isoformat(),
        "median_spread_bps": median(spreads),
        "max_spread_bps": max(spreads),
        "median_interarrival_ms": median(gaps) if gaps else None,
        "max_interarrival_ms": max(gaps) if gaps else None,
        "stale_intervals": sum(g > stale_after_ms for g in gaps),
        "size_observations": observed,
        "last_midpoint": str(quotes[-1].midpoint),
        "last_imbalance": str(quotes[-1].imbalance) if quotes[-1].imbalance is not None else None,
        "last_microprice": str(quotes[-1].microprice) if quotes[-1].microprice is not None else None,
        "disclaimer": "Not market depth, trading advice, or an executable order signal."
    }


def report_json(path, stale_after_ms=3000):
    return json.dumps(summarize(load_quotes(path), stale_after_ms), indent=2)
