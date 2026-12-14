"""Empirical quote spread, age-gap and M15 quote-only cost diagnostics.

Never equate account-specific bid/ask snapshots with guaranteed executable fills.
No future returns, PnL, strategy positions or live orders are generated here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path


def parse_time(value):
    try:
        t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError, AttributeError):
        raise ValueError("timestamp must be ISO8601 with timezone") from None
    if t.tzinfo is None or t.utcoffset() is None:
        raise ValueError("timestamp lacks timezone")
    return t.astimezone(timezone.utc)


def decimal(value):
    try:
        v = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError("invalid decimal") from None
    if not v.is_finite() or v <= 0:
        raise ValueError("non-positive/non-finite price")
    return v


@dataclass(frozen=True)
class Observation:
    at: datetime
    bid: Decimal
    ask: Decimal
    provider_at: datetime | None
    source: str
    bid_size: Decimal | None
    ask_size: Decimal | None

    @property
    def midpoint(self):
        return (self.bid + self.ask) / 2

    @property
    def spread_bps(self):
        return float((self.ask - self.bid) / self.midpoint * Decimal(10000))


def read_quotes(path):
    quotes = []
    sources = set()
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not {"timestamp", "bid", "ask"}.issubset(set(reader.fieldnames or [])):
            raise ValueError("missing timestamp,bid,ask columns")
        prev = None
        for line, row in enumerate(reader, 2):
            if (row.get("tradeable") or "true").lower() not in ("true", "1", "yes"):
                raise ValueError(f"line {line}: do not mix nontradeable quotes")
            ts = parse_time(row["timestamp"])
            if prev is not None and ts <= prev:
                raise ValueError(f"line {line}: quote timestamps must be strictly increasing")
            prev = ts
            bid = decimal(row["bid"])
            ask = decimal(row["ask"])
            if bid > ask:
                raise ValueError(f"line {line}: crossed quotes")
            provider_at = parse_time(row["provider_time"]) if row.get("provider_time") else None
            bid_sz, ask_sz = row.get("bid_size"), row.get("ask_size")
            if bool(bid_sz) != bool(ask_sz):
                raise ValueError(f"line {line}: quote sizes must both be present or absent")
            source = row.get("source", "UNLABELED_CSV_QUOTE_SOURCE")
            sources.add(source)
            quotes.append(Observation(ts, bid, ask, provider_at, source,
                                      decimal(bid_sz) if bid_sz else None,
                                      decimal(ask_sz) if ask_sz else None))
    if not quotes:
        raise ValueError("no quote observations")
    if len(sources) != 1:
        raise ValueError("mixed data sources are not comparable; analyze separately")
    return quotes


def pct(values, percent):
    """Nearest rank percentile (1-indexed ceil), no interpolated fictitious spread."""
    if not values or percent < 0 or percent > 100:
        return None
    a = sorted(values)
    return a[max(0, math.ceil(percent * len(a) / 100) - 1)]


def quantiles(values):
    if not values:
        return {"p50": None, "p95": None, "p99": None, "max": None}
    return {"p50": pct(values, 50), "p95": pct(values, 95),
            "p99": pct(values, 99), "max": max(values)}


def m15_cost_pairs(quotes, max_start_age_ms=2000):
    """First quotes *after* adjacent UTC quarter-hour boundaries, when fresh.

    Measures mark-to-market quote-crossing drag, not a guaranteed fill.
    For a long round trip: ask(entry) and bid(exit) versus midpoint changes.
    Shorts use bid(entry) and ask(exit), with no modeled slippage.
    """
    byslot = {}
    for q in quotes:
        slot = int(q.at.timestamp()) // 900
        bound = datetime.fromtimestamp(slot * 900, tz=timezone.utc)
        age_ms = (q.at - bound).total_seconds() * 1000
        if age_ms <= max_start_age_ms and slot not in byslot:
            byslot[slot] = q
    results = []
    for slot in sorted(byslot):
        a, b = byslot[slot], byslot.get(slot + 1)
        if b is None:
            continue
        spread_long = ((a.ask - a.midpoint) + (b.midpoint - b.bid)) / a.midpoint * 10000
        spread_short = ((a.midpoint - a.bid) + (b.ask - b.midpoint)) / a.midpoint * 10000
        results.append({"entry_utc": a.at.isoformat(), "exit_utc": b.at.isoformat(),
                        "quote_only_long_drag_bps": float(spread_long),
                        "quote_only_short_drag_bps": float(spread_short)})
    return results


def analyze(quotes, *, stale_gap_ms=3000, slippage_per_side_bps=0.5,
            model_spread_bps=2.0, m15_boundary_age_ms=2000):
    if stale_gap_ms <= 0 or m15_boundary_age_ms < 0 or slippage_per_side_bps < 0 or model_spread_bps < 0:
        raise ValueError("invalid assumptions")
    spreads = [q.spread_bps for q in quotes]
    gaps_ms = [(b.at-a.at).total_seconds() * 1000 for a, b in zip(quotes, quotes[1:])]
    age_ms = [(q.at-q.provider_at).total_seconds()*1000 for q in quotes if q.provider_at]
    hourly = defaultdict(list)
    for q in quotes:
        hourly[f"{q.at.hour:02d}"].append(q.spread_bps)
    m15 = m15_cost_pairs(quotes, m15_boundary_age_ms)
    long_costs = [x["quote_only_long_drag_bps"] for x in m15]
    short_costs = [x["quote_only_short_drag_bps"] for x in m15]
    spread_quantiles = quantiles(spreads)
    return {
        "source_type": quotes[0].source,
        "quotes": len(quotes),
        "period": {"first_received_utc": quotes[0].at.isoformat(),
                   "last_received_utc": quotes[-1].at.isoformat()},
        "observed_spread_bps": spread_quantiles,
        "observation_gap_ms": quantiles(gaps_ms),
        "observed_gaps_exceeding_threshold": sum(x > stale_gap_ms for x in gaps_ms),
        "stale_gap_threshold_ms": stale_gap_ms,
        "provider_vs_recorder_clock_offset_ms": {
            **quantiles(age_ms),
            "count": len(age_ms),
            "warning": "Different clock domains, not a network RTT or dependable one-way latency."
        },
        "top_of_book_size_available_count": sum(q.bid_size is not None for q in quotes),
        "by_utc_hour": {h: {"n": len(xs), **quantiles(xs)} for h, xs in sorted(hourly.items())},
        "model_assumptions": {
            "baseline_spread_bps": model_spread_bps,
            "assumed_slippage_per_side_bps": slippage_per_side_bps,
            "observed_quote_fraction_over_baseline_spread":
                sum(x > model_spread_bps for x in spreads)/len(spreads),
            "p95_spread_minus_assumed_bps": spread_quantiles["p95"]-model_spread_bps,
            "p50_spread_plus_assumed_roundtrip_slippage_bps":
                spread_quantiles["p50"]+2*slippage_per_side_bps,
            "p95_spread_plus_assumed_roundtrip_slippage_bps":
                spread_quantiles["p95"]+2*slippage_per_side_bps,
            "caveat": "Slippage is an assumption, not observed from quote changes."
        },
        "m15_boundary_quote_pairs": {
            "count": len(m15),
            "max_age_after_boundary_ms": m15_boundary_age_ms,
            "long_quote_crossing_drag_bps": quantiles(long_costs),
            "short_quote_crossing_drag_bps": quantiles(short_costs),
            "note": "Only quote pairs fresh at adjacent UTC M15 boundaries. No fills, commissions, market impact, or positions inferred."
        },
        "limitations": [
            "Account-specific stream is sampled/conflated, not all market quotes.",
            "No exchange market-by-order depth, queue positioning or realized fill slippage.",
            "Large gaps might be quiet periods, a stream interruption, or a market close.",
            "Quote observations are not a validated forecast or trading signal.",
        ]
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="Real quote spread and M15 cost assumptions analyzer")
    p.add_argument("csv", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--stale-ms", type=int, default=3000)
    p.add_argument("--slippage-bps-per-side", type=float, default=0.5)
    p.add_argument("--model-spread-bps", type=float, default=2.0)
    p.add_argument("--boundary-age-ms", type=int, default=2000)
    args = p.parse_args(argv)
    result = analyze(read_quotes(args.csv), stale_gap_ms=args.stale_ms,
                     slippage_per_side_bps=args.slippage_bps_per_side,
                     model_spread_bps=args.model_spread_bps,
                     m15_boundary_age_ms=args.boundary_age_ms)
    result["input_sha256"] = hashlib.sha256(args.csv.read_bytes()).hexdigest()
    content = json.dumps(result, indent=2, sort_keys=True)
    if args.out:
        if args.out.resolve() == args.csv.resolve():
            p.error("cannot overwrite the input CSV")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(content+"\n", encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
