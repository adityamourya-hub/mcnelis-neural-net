"""Read-only OANDA v20 PRICE stream recorder for XAU_USD.

No order endpoints. Never logs credentials. Provider timestamps and local receipt
clocks are distinct, and bid/ask updates are not order-book event data.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import socket
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, TextIO

STREAM_HOST = {
    "practice": "https://stream-fxpractice.oanda.com",
    "live": "https://stream-fxtrade.oanda.com",
}
QUOTE_COLUMNS = (
    "timestamp", "provider_time", "bid", "ask", "bid_size", "ask_size",
    "tradeable", "source", "session_id", "sequence", "received_monotonic_ns",
)
SOURCE_LIVE = "OANDA_ACCOUNT_PRICE_STREAM_NOT_EXCHANGE_L2"
SOURCE_FIXTURE = "SYNTHETIC_STREAM_FIXTURE_NOT_MARKET_DATA"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def strict_decimal(value: Any) -> Decimal:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError("invalid numeric field") from None
    if not result.is_finite() or result <= 0:
        raise ValueError("numeric field must be finite and positive")
    return result


def parse_quote(message: dict[str, Any], received_at: datetime, sequence: int,
                monotonic_ns: int, session_id: str, source: str) -> dict[str, str] | None:
    """Convert a tradeable ClientPrice to a quote row or skip it.

    PriceBucket liquidity is account-specific availability, not public exchange L2.
    The best price is selected independently rather than trusting array ordering.
    """
    if message.get("instrument") != "XAU_USD":
        raise ValueError("unexpected instrument in price stream")
    if not message.get("tradeable", False):
        return None
    if received_at.utcoffset() is None:
        raise ValueError("local receipt time needs timezone")
    raw_bids, raw_asks = message.get("bids"), message.get("asks")
    if not isinstance(raw_bids, list) or not isinstance(raw_asks, list):
        raise ValueError("missing quote buckets")
    if not raw_bids or not raw_asks:
        return None
    bids = [(strict_decimal(x["price"]), x.get("liquidity")) for x in raw_bids]
    asks = [(strict_decimal(x["price"]), x.get("liquidity")) for x in raw_asks]
    bid, bsz = max(bids, key=lambda x: x[0])
    ask, asz = min(asks, key=lambda x: x[0])
    if bid > ask:
        raise ValueError("crossed bid/ask in provider event")
    if bsz is None or asz is None:
        bsz, asz = "", ""
    else:
        bsz, asz = str(strict_decimal(bsz)), str(strict_decimal(asz))
    return {
        "timestamp": received_at.isoformat(timespec="microseconds"),
        "provider_time": str(message.get("time", "")),
        "bid": str(bid), "ask": str(ask),
        "bid_size": bsz, "ask_size": asz,
        "tradeable": "true", "source": source, "session_id": session_id,
        "sequence": str(sequence), "received_monotonic_ns": str(monotonic_ns),
    }


@dataclass
class Counters:
    connections: int = 0
    reconnects: int = 0
    prices_written: int = 0
    heartbeats: int = 0
    nontradeable: int = 0
    malformed: int = 0
    skipped_clock_backwards: int = 0
    ignored: int = 0
    errors: list[str] = field(default_factory=list)

    def report(self):
        return {
            **{k: getattr(self, k) for k in
               ("connections", "reconnects", "prices_written", "heartbeats",
                "nontradeable", "malformed", "skipped_clock_backwards", "ignored")},
            "errors": self.errors,
            "note": "Read-only account quotes, not consolidated gold L2 or a latency benchmark."
        }


class Recorder:
    def __init__(self, out_csv: Path, event_jsonl: Path, source: str, session_id: str | None = None):
        self.out_csv = Path(out_csv)
        self.event_jsonl = Path(event_jsonl)
        if self.out_csv.resolve() == self.event_jsonl.resolve():
            raise ValueError("quote and event logs must be separate")
        self.source = source
        self.session_id = session_id or str(uuid.uuid4())
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        self.event_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self.stats = Counters()
        self._seq = 0
        self._last_received: datetime | None = None
        self._fp: TextIO | None = None
        self._events: TextIO | None = None
        self._writer: csv.DictWriter | None = None

    def __enter__(self):
        existing = self.out_csv.exists() and self.out_csv.stat().st_size > 0
        if existing:
            with self.out_csv.open(encoding="utf-8", newline="") as f:
                header = next(csv.reader(f))
            if tuple(header) != QUOTE_COLUMNS:
                raise ValueError("existing CSV has a different schema; choose another output file")
        self._fp = self.out_csv.open("a", newline="", encoding="utf-8")
        self._events = self.event_jsonl.open("a", encoding="utf-8")
        self._writer = csv.DictWriter(self._fp, fieldnames=QUOTE_COLUMNS)
        if not existing:
            self._writer.writeheader()
        return self

    def __exit__(self, *_):
        if self._fp:
            self._fp.close()
        if self._events:
            self._events.close()

    def record(self, message: dict, received_at: datetime | None = None,
               monotonic_ns: int | None = None) -> None:
        if self._writer is None or self._events is None or self._fp is None:
            raise RuntimeError("use Recorder as a context manager")
        received_at = received_at if received_at is not None else utc_now()
        monotonic_ns = monotonic_ns if monotonic_ns is not None else time.monotonic_ns()
        event_type = message.get("type") or ("PRICE" if "bids" in message else "UNKNOWN")
        if event_type == "HEARTBEAT":
            self.stats.heartbeats += 1
        elif event_type == "PRICE":
            self._seq += 1
            try:
                row = parse_quote(message, received_at, self._seq, monotonic_ns,
                                  self.session_id, self.source)
                if row is None:
                    self.stats.nontradeable += 1
                elif self._last_received is not None and received_at <= self._last_received:
                    self.stats.skipped_clock_backwards += 1
                else:
                    self._writer.writerow(row)
                    self._fp.flush()
                    self._last_received = received_at
                    self.stats.prices_written += 1
            except (ValueError, KeyError, TypeError) as exc:
                self.stats.malformed += 1
                self.stats.errors.append(f"rejected quote: {str(exc)[:110]}")
                self.stats.errors[:] = self.stats.errors[-10:]
        else:
            self.stats.ignored += 1
        # Metadata-only log: never save full responses/account data/tokens.
        self._events.write(json.dumps({
            "received_at": received_at.isoformat(timespec="microseconds"),
            "received_monotonic_ns": monotonic_ns,
            "session_id": self.session_id,
            "type": event_type,
            "provider_time": message.get("time"),
            "instrument": message.get("instrument"),
            "tradeable": message.get("tradeable"),
        }, sort_keys=True) + "\n")
        self._events.flush()


def process_line(line: bytes | str, recorder: Recorder, recv_at=None, mono_ns=None):
    if isinstance(line, bytes):
        line = line.decode("utf-8", errors="strict")
    if not line.strip():
        return
    data = json.loads(line)
    if not isinstance(data, dict):
        raise ValueError("non-object stream message")
    recorder.record(data, recv_at, mono_ns)


def _request(environment: str, account_id: str, token: str):
    if environment not in STREAM_HOST:
        raise ValueError("unknown environment")
    if not account_id or "/" in account_id or "?" in account_id or "#" in account_id:
        raise ValueError("invalid account ID")
    url = (STREAM_HOST[environment] + "/v3/accounts/" +
           urllib.parse.quote(account_id, safe="") +
           "/pricing/stream?" + urllib.parse.urlencode({
               "instruments": "XAU_USD", "snapshot": "true",
               "includeHomeConversions": "false"
           }))
    return urllib.request.Request(url, headers={
        "Authorization": "Bearer " + token,
        "Accept-Datetime-Format": "RFC3339",
        "User-Agent": "mcnelis-microstructure-readonly/1.0",
    }, method="GET")


def capture(recorder: Recorder, *, environment: str, account_id: str, token: str,
            seconds: float, max_prices: int, max_reconnects: int = 3,
            opener=urllib.request.urlopen, sleep_fn=time.sleep,
            monotonic_fn=time.monotonic) -> dict:
    """Start read-only stream. Offline tests inject an opener and a clock."""
    if seconds <= 0 or max_prices < 0 or max_reconnects < 0:
        raise ValueError("invalid capture limits")
    if not token:
        raise ValueError("OANDA_API_TOKEN is not set")
    deadline = monotonic_fn() + seconds
    req = _request(environment, account_id, token)
    attempts = 0
    while monotonic_fn() < deadline and (max_prices == 0 or recorder.stats.prices_written < max_prices):
        try:
            with opener(req, timeout=8) as response:
                recorder.stats.connections += 1
                attempts = 0
                for raw_line in response:
                    try:
                        # Capture receipt clocks immediately on consumption, not at CSV flush.
                        rt = utc_now()
                        mn = time.monotonic_ns()
                        process_line(raw_line, recorder, rt, mn)
                    except (ValueError, UnicodeError, json.JSONDecodeError) as exc:
                        recorder.stats.malformed += 1
                        recorder.stats.errors.append(f"malformed stream line: {str(exc)[:110]}")
                        recorder.stats.errors[:] = recorder.stats.errors[-10:]
                    if monotonic_fn() >= deadline or (max_prices and recorder.stats.prices_written >= max_prices):
                        return recorder.stats.report()
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 401, 403, 404):
                raise RuntimeError(f"OANDA rejected the read-only stream (HTTP {exc.code}); check account/instrument access") from None
            recorder.stats.errors.append(f"stream HTTP {exc.code}")
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError, ssl.SSLError) as exc:
            recorder.stats.errors.append("stream interrupted: " + type(exc).__name__)
        if monotonic_fn() >= deadline or (max_prices and recorder.stats.prices_written >= max_prices):
            break
        if attempts >= max_reconnects:
            recorder.stats.errors.append("maximum reconnect attempts reached")
            break
        attempts += 1
        recorder.stats.reconnects += 1
        sleep_fn(min(2 ** (attempts - 1), 8, max(0, deadline - monotonic_fn())))
    return recorder.stats.report()


def main(argv=None):
    p = argparse.ArgumentParser(description="Read-only gold bid/ask streaming recorder (NOT L2 data)")
    p.add_argument("--out", type=Path, default=Path("data/quotes_xauusd.csv"))
    p.add_argument("--events", type=Path, default=Path("data/quotes_xauusd_events.jsonl"))
    p.add_argument("--environment", choices=("practice", "live"), default="practice")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--max-prices", type=int, default=1000)
    p.add_argument("--max-reconnects", type=int, default=3)
    p.add_argument("--fixture", type=Path, help="offline JSONL PRICE/HEARTBEAT input; synthetic only")
    args = p.parse_args(argv)
    paths = [args.out, args.events]
    if args.fixture is not None:
        paths.append(args.fixture)
    for index, path in enumerate(paths):
        for other in paths[:index]:
            if path.resolve() == other.resolve() or (
                path.exists() and other.exists() and path.samefile(other)
            ):
                p.error("fixture input, quote output, and event output must be separate files")
    source = SOURCE_FIXTURE if args.fixture else SOURCE_LIVE
    with Recorder(args.out, args.events, source) as recorder:
        if args.fixture:
            with args.fixture.open("rb") as f:
                for line in f:
                    try:
                        process_line(line, recorder)
                    except (ValueError, UnicodeError, json.JSONDecodeError) as exc:
                        recorder.stats.malformed += 1
                        recorder.stats.errors.append(f"bad fixture line: {str(exc)[:100]}")
            result = recorder.stats.report()
        else:
            result = capture(recorder, environment=args.environment,
                             account_id=os.getenv("OANDA_ACCOUNT_ID", ""),
                             token=os.getenv("OANDA_API_TOKEN", ""),
                             seconds=args.seconds, max_prices=args.max_prices,
                             max_reconnects=args.max_reconnects)
    print(json.dumps({"output": str(args.out), "events": str(args.events),
                      "source": source, "result": result}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
