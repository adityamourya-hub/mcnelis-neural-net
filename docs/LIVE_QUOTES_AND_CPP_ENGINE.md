# Gold microstructure: live quote capture, empirical costs, C++17 matching

This independent engineering upgrade adds a **read-only account-specific XAU/USD quote recorder**, a **cost-analysis tool**, and a **tested deterministic C++17 limit-order matching simulator**. The upgrade does not assume that historical prices alone contain predictable direction, does not place live orders, and does not claim to reconstruct an exchange order book from OTC gold quotes.

## Quick start: no credentials, no network

Python 3.11+ (standard library only for these modules):

```bash
python -m microstructure.oanda_capture \
  --fixture examples/microstructure/oanda_fixture.jsonl \
  --out outputs/fixture_quotes.csv \
  --events outputs/fixture_stream_events.jsonl
python -m microstructure.quote_costs outputs/fixture_quotes.csv \
  --out outputs/fixture_quote_costs.json
python -m unittest tests.test_quote_capture_costs -v
```

The fixture has **synthetic event prices** and exists to test the pipeline, not demonstrate genuine historical spreads. The `timestamp` in the output is the recorder's local UTC receive time; `provider_time` preserves the unaltered event timestamp string, which may contain nanoseconds. This is essential to avoid confusing exchange/market-event timestamps with arrival time.

## Record real read-only OANDA account quotes

The OANDA v20 pricing stream at `/v3/accounts/{accountID}/pricing/stream` sends account-specific `PRICE` events and heartbeats. Official documentation states this stream is **conflated to at most four updates per second per instrument** and heartbeats normally arrive every five seconds. It is not an exchange order-by-order update feed. Source: https://developer.oanda.com/rest-live-v20/pricing-ep/ .

OANDA provides separate practice and live streaming endpoints: https://developer.oanda.com/rest-live-v20/development-guide/ . Instrument availability, jurisdiction, and account permissions vary. A practice account may be sufficient for research, but recorded practice prices should not automatically be treated as real-account execution quotes.

```bash
# Set environment variables in your own shell, not in the repository.
export OANDA_ACCOUNT_ID='your-account-id'
export OANDA_API_TOKEN='your-token'

python -m microstructure.oanda_capture \
  --environment practice \
  --seconds 3600 \
  --max-prices 0 \
  --out data/xauusd_quotes.csv \
  --events data/xauusd_stream_events.jsonl
```

The recorder makes authenticated **GET-only** requests to the pricing stream. It sends no requests to order, transaction, position, or trading endpoints. The token is never written into CSV/JSONL or printed. `--environment live` selects the real-account **data stream**, not trading permission. The process runs only while you keep it running and stops after the requested duration; it is not an installed background service.

The tool applies bounded retries with increasing delays after stream interruption, rejects crossed or malformed prices, and drops nontradeable quotes rather than misrepresenting them as executable. It records stream heartbeats and statuses in a separate metadata-only JSONL file. A useful follow-on is to add an external process supervisor for durable operation and secure token storage.

### Quote data schema

The append-only CSV records:

```text
timestamp, provider_time, bid, ask, bid_size, ask_size,
tradeable, source, session_id, sequence, received_monotonic_ns
```

- `timestamp` is the recorder's UTC wall-clock receive time, not the provider's publication time.
- `provider_time` is the original OANDA event timestamp.
- `received_monotonic_ns` measures monotonic receipt order only. It is *not* a network latency number.
- `bid`/`ask` are the best account-specific streamed quote prices, selected by best price from the received buckets.
- `bid_size`/`ask_size` are optional **account liquidity buckets**, not aggregate gold market depth, confirmed exchange queue sizes, or centrally traded volumes.
- `source` explicitly distinguishes actual stream data from synthetic fixtures.
- `session_id` groups one recorder invocation. `sequence` is a local counter **not an exchange sequence number**.

The recorder logs no full account response and no credentials. It currently rejects non-monotonic receive timestamps inside a recording session; it does not invent timestamps or fill unobserved market intervals.

## Measure quote costs, gaps and M15 assumptions

```bash
python -m microstructure.quote_costs data/xauusd_quotes.csv \
  --out outputs/spread_audit.json \
  --stale-ms 3000 \
  --model-spread-bps 2.0 \
  --slippage-bps-per-side 0.5
```

The JSON includes:

- Actual observed bid/ask spread distribution in basis points (nearest-rank p50/p95/p99/max).
- Per-UTC-hour quote spread distributions (not DST-aligned trading sessions).
- Distribution of times between quote updates and count of intervals exceeding the declared threshold.
- Difference between the empirical p95 spread and the M15 bot's **user-specified assumed** spread.
- Estimated round-trip quote-crossing drag from the bid/ask spread, plus explicitly assumed slippage on both sides.
- Matched first quotes near successive 15-minute UTC bar boundaries, reporting long and short **quote-only** crossing drag. Pairs are omitted when either timestamp is too far from its boundary; missing quotes are not fabricated.
- Input file SHA-256 to document provenance and assumptions.

**Interpretation:** a quote crossing cost is not an observed fill. No queue model, slippage observations, financing, broker commissions, guarantee of executable depth, or latency-sensitive fill probability is supplied. The 'provider versus recorder clock offset' metric is **not one-way network latency** because the host and price provider clocks are separate.

The M15 modeling configuration remains untouched by this analysis. After observing real costs over multiple market hours/days, compare the distributions with your modeled assumptions, and only then explicitly modify `config/m15.json` for a new independently tested experiment. No thresholds are tuned from the held-out test set.

## Compile the C++17 matching engine (Linux or Mac)

```bash
cmake -S hft_cpp -B build/goldbook -DCMAKE_BUILD_TYPE=Release
cmake --build build/goldbook --parallel 2
ctest --test-dir build/goldbook --output-on-failure
./build/goldbook/goldbook_bench 100000
```

For extra correctness checking (supported Clang/GCC environments):

```bash
cmake -S hft_cpp -B build/goldbook-sanitize -DGOLDBOOK_SANITIZE=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/goldbook-sanitize
ctest --test-dir build/goldbook-sanitize --output-on-failure
```

**Engine model:** integer tick prices and integer lots, no floating-point price comparison; FIFO queue per price level, hash table mapping order IDs to queue positions, sorted `std::map` price levels, best bid/ask pointers via map begin. `add`, `cancel`, `amend`, `execute_ioc`, `depth`, `check_invariants` are exposed through a C++ header. Cancels remove the order. A same-price quantity reduction retains queue priority; increases and repricing lose priority. Incoming IOC orders match best price, then oldest order; unfilled size is discarded. The engine rejects crossed resting orders and duplicate IDs.

**Complexity:** price-level insert/lookup uses O(log M) balanced-map operations, ID lookup is expected O(1), and each filled resting order requires expected O(1) ID removal plus possible O(log M) deletion of an emptied price level. This implementation is not guaranteed constant-time for all operations, nor production-ready HFT software.

**Benchmark semantics:** deterministic synthetic fixed-mix add/amend/cancel/IOC, with a pre-populated book. `goldbook_bench` measures per-operation `std::chrono::steady_clock` timings for p50/p95/p99 plus overall throughput. Output depends on CPU, scheduling, compiler, build type, memory allocation, sample mix, and timer overhead. Do not confuse these local values with NIC-to-exchange latency, market fills, or a competing project's benchmarks.

The included `examples/microstructure/local_cpp_benchmark.json` is an **observed container benchmark**, not a transferable speed guarantee. If possible, reproduce on your Mac and report OS, CPU, CMake flags, time resolution, and memory use.

## Genuine order-book depth: gold futures

CME MDP 3.0 supports **Market By Order Full Depth** and **Market By Price** feeds. See:

- CME market data services: https://cmegroupclientsite.atlassian.net/wiki/spaces/EPICSANDBOX/pages/457219613/CME%2BMDP%2B3.0%2BMarket%2BData
- Market-by-order book management: https://cmegroupclientsite.atlassian.net/wiki/spaces/EPICSANDBOX/pages/457605721/MDP%2B3.0%2B-%2BMarket%2Bby%2BOrder%2B-%2BBook%2BManagement

Real replay requires a licensed instrument-specific feed (for example exchange-listed GC/MGC futures), instrument definitions, exact event encoding, order/price priority semantics, recovery and snapshot logic, packet sequencing and session state. CME market-by-order priority information cannot be assumed identical to generic simple FIFO matching for every product/state. This repository **does not contain a CME production feed adapter**. Never label an OTC XAU/USD quote as COMEX order depth, or a futures contract as XAU/USD spot.

## Validation and remaining work

- Python `microstructure` recorder and cost report have 17 independent offline unit tests.
- C++ has deterministic FIFO, partial-fill, amend, overflow, cancel, and invariants tests; Release and sanitizer builds passed in the preparation Linux container.
- OANDA network requests were **not authenticated or executed** (no user API token/account details supplied).
- Cost measurements require real recorded quotes; the included fixtures are synthetic.
- No real XAU/USD forward trading advantage or slippage has been demonstrated.
- No order placement is implemented.

**Engineering next steps:** first gather timestamped genuine account quotes and verify their completeness and costs; then add a price feed adapter with message sequence/recovery semantics if genuine exchange depth becomes available. Only after that consider tighter coupling to the M15 research simulator and deployment of a supervised recording service.
