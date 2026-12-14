"""CSV event replay with strict sequence validation, benchmark, and safe CLI."""
import argparse
import csv
import json
import time
from pathlib import Path
from .book import LimitOrderBook
from .quotes import report_json


def replay(path):
    book = LimitOrderBook()
    fills = []
    prev_seq = None
    events = 0
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not {"sequence", "operation", "order_id", "side", "price_ticks", "quantity"}.issubset(reader.fieldnames or []):
            raise ValueError("required: sequence,operation,order_id,side,price_ticks,quantity")
        for line, r in enumerate(reader, 2):
            try:
                seq = int(r["sequence"])
                if seq < 0 or (prev_seq is not None and seq != prev_seq + 1):
                    raise ValueError("event sequence gap, duplicate, or reordering")
                prev_seq = seq
                op, key = r["operation"].lower(), r["order_id"]
                side = r["side"]
                price = int(r["price_ticks"]) if r["price_ticks"] else None
                qty = int(r["quantity"]) if r["quantity"] else None
                if op == "add":
                    book.add(key, side, price, qty)
                elif op == "cancel":
                    book.cancel(key)
                elif op == "replace":
                    book.replace(key, qty, price)
                elif op == "execute":
                    taken, remaining = book.execute(side, qty, price)
                    fills.extend({"sequence": seq, "resting_id": x.resting_id,
                                  "price_ticks": x.price_ticks, "quantity": x.quantity} for x in taken)
                    if remaining:
                        fills.append({"sequence": seq, "unfilled_quantity": remaining})
                else:
                    raise ValueError("unknown operation")
                book.check()
                events += 1
            except (ValueError, TypeError, KeyError, AssertionError) as exc:
                raise ValueError(f"event CSV line {line}: {exc}") from exc
    return {"source_type": "SIMULATED_ORDER_EVENTS_NOT_GOLD_SPOT_DEPTH",
            "events": events, "active_orders": len(book.orders),
            "best_bid_ticks": book.best("B"), "best_ask_ticks": book.best("S"),
            "depth": book.depth(), "executions": fills}


def benchmark(n):
    if n <= 0:
        raise ValueError("n must be positive")
    book = LimitOrderBook()
    t0 = time.perf_counter_ns()
    for i in range(n):
        book.add(str(i), "B", 10000 - i % 100, 1)
    elapsed = time.perf_counter_ns() - t0
    book.check()
    return {"operations": n, "add_ns_per_operation": elapsed / n,
            "note": "Python single-threaded wall-clock benchmark; hardware dependent, not HFT latency."}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Quote replay and simulated price-time engine")
    sub = parser.add_subparsers(dest="command", required=True)
    q = sub.add_parser("quotes", help="summarize real broker bid/ask quote CSV")
    q.add_argument("csv")
    q.add_argument("--stale-ms", type=int, default=3000)
    b = sub.add_parser("book", help="replay hypothetical exchange order events")
    b.add_argument("csv")
    bench = sub.add_parser("benchmark", help="measure Python add throughput")
    bench.add_argument("--orders", type=int, default=10000)
    a = parser.parse_args(argv)
    if a.command == "quotes":
        print(report_json(a.csv, a.stale_ms))
    elif a.command == "book":
        print(json.dumps(replay(a.csv), indent=2))
    else:
        print(json.dumps(benchmark(a.orders), indent=2))


if __name__ == "__main__":
    main()
