# Microstructure Engineering: Quote Replay + Simulated Limit Order Book

**Scope:** executable standard-library Python tools for two distinct data types, with deterministic tests and explicit complexity limits. No brokerage order submissions.

Inspired by the engineering discipline of [Crypto-toolbox/HFT-Orderbook](https://github.com/Crypto-toolbox/HFT-Orderbook): explicit event semantics, price-time matching, reproducible examples, and benchmarks. This is an independent implementation, not a copy of their source.

## Why we cannot claim an XAU/USD order book from candles

Spot XAU/USD is an OTC market across liquidity providers. A retail broker's OHLC or bid/ask stream does not identify individual resting limit orders, queue positions, cancellations, or consolidated order-book depth. Do not infer actual depth from candle volume or interpolate fake orders.

The repository therefore provides **two separate interfaces**:

1. **Broker quote replay**: legitimate bid/ask top-of-book observations; optional quoted top-of-book sizes, if the feed provides them; spread, midprice, update intervals, and stale gaps.
2. **Simulated exchange LOB**: user-specified order events with FIFO matching and integer tick prices, for testing execution logic. This is a hypothetical venue, not evidence about live gold liquidity.

## Commands

From the repository root, Python 3.11+:

```bash
python -m microstructure quotes examples/microstructure/quotes.csv --stale-ms 3000
python -m microstructure book examples/microstructure/events.csv
python -m microstructure benchmark --orders 10000
python -m unittest tests.test_microstructure -v
```

The bundled files are **illustrative fixtures**; neither is a live gold feed.

### Quote CSV format

```csv
timestamp,bid,ask,bid_size,ask_size
2026-01-01T00:00:00Z,4300.00,4300.40,2,1
```

The timestamp is the *quote update time*, not a candle opening time. It must include a timezone. Rows must be strictly increasing. Bid and ask must be finite, positive, and non-crossing. Sizes are optional but must appear as a positive pair. Data gaps are measured from observed updates; they are not proof of a network outage, merely absent updates in this file.

Spread (bps) = (ask - bid) / midpoint × 10,000.

If **both** quote sizes are available, top-of-book imbalance = (bid_size - ask_size)/(bid_size + ask_size), and microprice = (ask × bid_size + bid × ask_size)/(bid_size + ask_size). Neither value implies consolidated depth or an actionable signal. The code does not invent missing sizes.

### Synthetic event CSV format

```csv
sequence,operation,order_id,side,price_ticks,quantity
0,add,bid1,B,430000,10
1,add,ask1,S,430010,5
2,execute,,B,430010,3
```

- `add`: place a non-crossing resting limit order; duplicate IDs are rejected.
- `cancel`: remove an existing order ID.
- `replace`: reduce quantity without losing FIFO priority; increase quantity or change price resets priority.
- `execute`: incoming buy (B) or sell (S), matches best price then oldest resting order. Optional positive limit price. Any unmatched quantity is immediately canceled (IOC).
- Sequence numbers must increase by exactly one, with gaps and duplicates rejected.
- Price values are **integer ticks**, and quantity is positive integer lots. The fixture's ticks have no asserted USD tick-size conversion.
- After each event the replay checks book invariants (all IDs indexed once, positive quantities, uncrossed book).

This model omits hidden/iceberg liquidity, self-trade prevention, market halts, auctions, exchange-specific amend rules, fees, message-network timestamps, and transport latency.

## Performance limits and measurement

This independent Python reference implementation uses dictionaries and FIFO deques, but finds the best price with `min`/`max` over active price levels. Its price lookup is O(M), cancellation can be O(N) within a busy price level, and the invariant check scans the book. It is **not an HFT-optimized data structure**. The benchmark reports Python wall-clock add timing for your own machine only; it must never be compared directly with the C/Rust figures in the reference repository.

To move toward a production-grade engine, benchmark with and without invariant checks, then replace active price-level lookup with an appropriate sorted structure and use doubly linked per-level queues with ID→node indexing. Document allocation counts, tail latency p50/p95/p99, replay throughput, and memory consumption under realistic event mixes. Implement snapshot recovery and message-sequence gap handling before handling any external L2 feed.

## What is immediately useful?

Use the **quote replay** first on genuine timestamped broker bid/ask updates. It measures spreads and stale intervals that invalidate optimistic M15 strategy assumptions. The existing `xaubot` model continues to consume M15 bars; this module is a separate quality and execution-assumption research component. There is **no automatic integration**, no alpha claim, and no trade execution.

A verified L2 feed from a specific exchange instrument (for example, an exchange-listed gold future) would enable actual market-depth replay. Do not describe that exchange as the entire OTC spot market.

## Engineering roadmap

1. Record genuine provider quote events in append-only files with original timestamps and source provenance.
2. Implement reliable live feed ingestion, reconnect, deduplication, and monitored sequence gaps where sequence IDs are supported.
3. Compare measured spread distributions against `xaubot` modeled costs for matched market sessions.
4. Add a real exchange L2 adapter **only when licensed depth and event semantics exist**.
5. Optimize the simulator with correct data structures and benchmark against declared reference hardware.

**No profitability or live execution capability is claimed.**
