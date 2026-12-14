# McNelis Neural Net — XAU/USD M15 Research

A working Python research bot for **gold priced in USD, using 15-minute spot bars**. It implements the forecasting, nonlinear modeling, factor extraction, optimization, and evaluation ideas discussed in Paul D. McNelis's *Neural Networks in Finance*.

The bot ingests completed candles, constructs causal features, compares models through time, produces a cost-aware historical simulation, and writes an offline HTML report and JSON research snapshot. It includes **no order-placement or trade-execution code**.

## Research claim and evidence

**No predictive or trading edge in XAU/USD has been established.** The included synthetic run checks software behavior; it does not validate a market strategy. The research starts with the possibility that the historical inputs contain no exploitable directional signal.

Historical observations can help estimate changing risk even when the next return's sign remains unpredictable. Every candidate must be compared against declared baselines on untouched observations, with applicable costs, and then assessed through timestamped forward forecasts. Failed hypotheses are valid results.

- [Historical data, prediction, and the burden of proof](docs/HISTORICAL_DATA.md)
- [Complete implementation guide (PDF)](docs/XAUUSD_M15_Research_Guide.pdf)
- [Book-to-code map](docs/BOOK_MAPPING.md)
- [Validation record](docs/VALIDATION.md)

## What is included

- Strict XAU_USD M15 CSV ingestion; timestamp, price, granularity, identity, and bid/ask validation.
- Optional read-only OANDA candle download, with pagination and incomplete-candle removal.
- Linear ridge baseline; feedforward MLP; jointly fitted linear-plus-neural model; smooth-transition neural regime model; PCA/ridge; and autoencoder/ridge.
- Optional radial-basis regression, differential evolution with local refinement, and Gaussian GARCH(1,1) diagnostics.
- Direction-probability and expected-absolute-return models.
- A fixed, trimmed ensemble; no choosing winners after looking at the test period.
- Purged chronological walk-forward evaluation and recorded training/target timestamps.
- Actual bid/ask accounting when supplied, explicit modeled costs otherwise, slippage on each side, event windows, and a causal historical drawdown halt.
- Statistical comparisons, moving-block bootstrap, residual diagnostics, and cost-stress runs.
- Source hashes, synthetic-data labeling, data-age gates, and user-run monitoring that withdraws stale research bias.
- Meaningful standard-library unit tests and a completely offline synthetic example.

## Live quote and C++ microstructure engineering extension

The **experimental microstructure subsystem** complements the M15 neural research bot with actual timestamped broker bid/ask capture, observed spread distributions, and an independent C++17 matching simulator. It does not represent a live gold order book or an executable strategy.

- [Complete streaming and C++ engineering guide](docs/LIVE_QUOTES_AND_CPP_ENGINE.md)
- [Python OANDA price recorder](microstructure/oanda_capture.py) (read-only account stream, requires your own credentials).
- [Empirical quote-cost analyzer](microstructure/quote_costs.py) (spread p50/p95/p99; quote gaps; M15 quote-only cost comparison).
- [C++17 matching engine and benchmark](hft_cpp/) (integer tick FIFO, IOC execution, p99 latency measurement).
- [Offline Python tests](tests/test_quote_capture_costs.py) and synthetic [stream fixture](examples/microstructure/oanda_fixture.jsonl).

```bash
# Offline, no authentication:
python -m microstructure.oanda_capture --fixture examples/microstructure/oanda_fixture.jsonl --out outputs/fixture_quotes.csv --events outputs/fixture_events.jsonl
python -m microstructure.quote_costs outputs/fixture_quotes.csv
cmake -S hft_cpp -B build/goldbook -DCMAKE_BUILD_TYPE=Release
cmake --build build/goldbook --parallel 2
ctest --test-dir build/goldbook --output-on-failure
./build/goldbook/goldbook_bench 100000
```

**Limits:** No authenticated market capture was performed in preparation. Synthetic fixtures are not real gold market evidence; the C++ matching engine uses hypothetical orders and is not an exchange-connected trading system. Consult the detailed guide before collecting actual account data.

## Quick start on Mac or Linux

Use Python 3.11 or newer. From the unpacked project folder:

On a Mac, `run_demo.command` performs the environment setup, dependency installation, synthetic demo, and report opening. The first setup needs internet access to install the declared Python packages. You can also use the explicit commands below.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m xaubot demo
```

Open `outputs/demo/report.html` in a browser. The report has Overview, Model evidence, Simulation & costs, Ledger, and Method tabs. Everything in that example is **synthetic**. Its prices, forecasts, and hypothetical performance are software demonstrations, not observations of the gold market.

The package also includes a pre-generated report in `examples/demo/report.html`, so you can inspect the output before installing dependencies. No API key is needed for the demo.

To check the implementation:

```bash
python -m unittest discover -s tests -v
```

The terminal command can also be installed with `python -m pip install -e .`, after which `xaubot` is equivalent to `python -m xaubot`.

## Run on your own broker data

```bash
python -m xaubot run --csv data/xauusd_m15.csv --config config/m15.json --out outputs/my_gold_research
```

The input is **XAU/USD spot quoted in USD per troy ounce**, not a futures continuous series, ETF, or mining stock. Data from a broker's XAU/USD quote are venue-specific; the program does not imply that broker prices are a consolidated global spot market.

Required columns:

```csv
timestamp,open,high,low,close
```

Recommended additional columns:

```csv
symbol,bid_open,ask_open,bid_close,ask_close,complete,volume,source
```

`timestamp` must be an ISO timestamp with an explicit timezone, such as `2025-01-06T12:00:00Z`, and must mean the **start of the 15-minute bar**. Broker exports using bar-close timestamps must be converted before use. The input must be sorted, unique, and predominantly spaced 15 minutes apart. Weekend and session gaps are retained; prices are not invented to fill them. A symbol column, if supplied, must be `XAU_USD`.

OHLC must be finite, positive, and consistent; bid cannot exceed ask. Only trailing incomplete candles may be removed. Interior incomplete candles, duplicates, malformed bars, and mixed instruments cause a clear error. OANDA volume means the number of price observations, not centralized exchange trading volume.

Default research settings require at least 3,000 usable training observations plus a test segment and feature warm-up. More data are needed to evaluate different market conditions; reaching the minimum is not evidence of statistical adequacy. `demo` deliberately uses smaller windows for software verification only.

If bid/ask data are missing, `spread_bps` is explicitly modeled. The default 2.0 bps spread, 0.5 bps slippage per side, and 1.0 bps extra edge buffer are **editable experimental assumptions**, not verified quotes or recommended trading parameters. One basis point is 0.01%.

## Optional OANDA candle download

The adapter reads the token from the local `OANDA_API_TOKEN` environment variable. Do not put it in source files, command arguments, logs, or chat. If using the account-scoped endpoint, set `OANDA_ACCOUNT_ID` locally as well. Instrument access depends on the account and jurisdiction; this project does not establish eligibility or recommend a broker.

```bash
python -m xaubot fetch-oanda --count 15000 --environment practice --out data/xauusd_m15.csv
```

With an account ID the adapter uses the currently documented account-scoped candle endpoint. Otherwise it uses the instrument endpoint documented in OANDA's OpenAPI. Only HTTPS GET candle requests are implemented. Provider instrument and granularity are checked, bid/ask/mid candles are requested, and completed candles are retained.

Authenticated downloads were **not** tested in the preparation environment because no account credentials were supplied. Adapter parsing, pagination, identity checks, and token-safe errors were tested with mocked responses. CSV ingestion remains independent of any provider.

The `live` environment option selects OANDA's real-account **data endpoint**; it does not enable order execution. There is no execution switch.

## Add macroeconomic information without hindsight

```bash
python -m xaubot run --csv data/xauusd_m15.csv --macro data/macro.csv --events data/events.csv --calendar-meta data/calendar_coverage.json --out outputs/with_context
```

Macro CSV columns:

```csv
series,observation_time,available_at,value
```

Both timestamps need timezone offsets. `observation_time` is the economic observation date; `available_at` is when the value or revision was actually published and usable. The program joins releases only after `available_at`. It maintains the newest observation known at that time and its latest released revision; a later revision of an older observation cannot replace a newer observation's value.

Candidate series include a real-yield measure, dollar-strength measure, and a risk measure. These are hypotheses to validate, not assumed fixed relationships. Macro levels and their ages become model features. No macro file means a clearly labeled **price-only** experiment, not a fabricated macro feed.

Do not populate historical `available_at` from observation dates or pretend the newest downloaded revisions were known in the past. In particular, a daily observation frequency does not necessarily imply daily publication. See `docs/RESEARCH_DESIGN.md` for the official source evidence.

## Event windows and calendar coverage

Event CSV columns:

```csv
timestamp,name,source
```

Use actual, sourced UTC timestamps for relevant scheduled releases such as inflation, labor-market data, and central-bank decisions. Convert local release times with the correct timezone and daylight-saving rules. Do not hardcode a U.S. local-time announcement to one UTC hour throughout the year.

The default historical blackout spans 30 minutes before through 15 minutes after each supplied event. A hypothetical holding interval touching the blackout is excluded. The event list's completeness is not independently verified by this application.

Latest research qualification additionally requires a coverage declaration:

```json
{
  "coverage_start": "2025-01-06T00:00:00Z",
  "coverage_end": "2025-01-07T00:00:00Z",
  "verified_at": "2025-01-06T10:00:00Z",
  "source": "Replace with the actual sources and verification record"
}
```

These dates are a **schema illustration**, not a current calendar. Coverage must include the holding interval plus the full surrounding blackout margins, and verification must be at most 24 hours old. The declaration is the user's assertion, not a guarantee that all events were captured. Unscheduled news remains outside this filter. Without a suitable calendar, historical testing still runs with unknown event coverage, while latest qualification is blocked by default.

## What exactly is predicted?

At the close of bar `t`, the return target is:

```text
10,000 × (open[t+2] / open[t+1] - 1)
```

This is a one-bar, 15-minute return from the next open to the following open. Features use the completed bar and its history. Incomplete future targets remain unknown. Labels crossing missing intervals are excluded.

The auxiliary risk model predicts **absolute return in bps**. This is not annualized volatility and not a maximum-loss estimate. The optional GARCH diagnostic reports conditional standard deviation and states its Gaussian assumption separately.

The classifier reports a model probability of a positive target return. Probability calibration is not established merely by producing a number between zero and one. Brier score and log loss are reported against a training-prevalence baseline.

## Outputs and meanings

| File | Purpose |
| --- | --- |
| `report.html` | Offline report with model evidence, charts, costs, ledger, and provenance |
| `metrics.json` | Complete experiment metrics, fold boundaries, assumptions, and latest snapshot |
| `latest_research.json` | Machine-readable forecast and qualification reasons |
| `predictions.csv` | Held-out predictions, observed targets, and fold identities |
| `simulation_ledger.csv` | Hypothetical positions and skipped-decision reasons |
| `config_used.json` | Exact settings used for the run |

`SYNTHETIC_DEMO` means generated observations. `RESEARCH_BLOCKED` means at least one quality or evidence condition failed. `RESEARCH_ONLY` means the configured research checks passed, not that the strategy is validated for deployment or that a transaction is recommended. The report always distinguishes historical evaluation from an independent forward trial.

The default gates consider data age, missing latest features, feature distribution shift, optimizer convergence, forecast magnitude relative to costs, classifier agreement, event windows, historical sample length, and evidence relative to ridge. The default freshness limit is five minutes after the latest bar closes. Forecast-window start and end are explicit because next-open assumptions have timing and latency limitations.

## Hypothetical accounting

Positions are decided from information in the completed candle, modeled to open at the next bar, and closed at the following bar. A long exposure uses ask entry and bid exit; a short exposure uses bid entry and ask exit. Slippage worsens both fills. Each position is an independently charged round trip; consecutive same-direction positions are not assumed to transact for free.

Exposure is normalized and capped at one unit of notional/equity in the experiment. It is not a recommendation for your account, a guaranteed maximum loss, or a stop-loss implementation. The historical drawdown halt responds to already realized losses. Gap-crossing and UTC-date-crossing positions are excluded; overnight financing, intrabar stops, queueing, execution latency, rejections, and broker-specific rollover/session rules are not simulated.

The report runs 1.0×, 1.5× and 2.0× spread/slippage stress cases. When quotes are supplied, quote widths are widened around their midpoints; changing a fallback-cost number alone would not stress observed spreads. Equity is plotted at position exit time.

## Optional optimizer study

```bash
python -m xaubot optimizer-study --csv examples/demo/SYNTHETIC_xauusd_m15.csv --budget 8 --out outputs/optimizer_study.json
```

This runs a bounded differential-evolution search followed by local refinement, plus a Gaussian GARCH diagnostic. It uses the earlier 80% of eligible observations with a boundary purge, reserves the later portion from this training study, and does not choose model settings based on held-out performance. A lower training loss does not establish a forecasting advantage. It is optional and not part of every monitoring cycle.

The default ensemble does not include `rbf_ridge`; add it explicitly to `model_names` in your configuration to evaluate that predeclared alternative.

## User-run monitoring

```bash
python -m xaubot monitor --environment practice --count 15000 --cycles 0 --out outputs/monitor
```

This process runs only while you run it locally. It fetches completed candles and refreshes the research report on a new bar. The normal poll aligns shortly after M15 boundaries. It appends timestamped forecasts to `forward_research_log.jsonl`; no network messages or orders are sent. When no new bar arrives, it checks snapshot age and withdraws expired bias without retraining. Stop with Ctrl+C.

No background service, external scheduler, account connection, or deployment was activated during preparation. For a local automation, protect your API credentials and preserve the forward log before changing model settings.

## Validation and limitations

The tests target the consequential failure modes: future observations altering past features; late macro releases appearing too early; labels crossing fold boundaries; hidden spread costs; wrong quote sides; missing fills; event-window edges; stale monitoring snapshots; and output paths overwriting input data. See `docs/VALIDATION.md` for the final preparation results.

No real XAU/USD historical backtest or profitability claim is included, because a verified broker dataset was not supplied. The supplied examples are reproducible software checks. Input data remain unchanged; reports record their hashes. Do not relabel synthetic outcomes as market performance.

For the method rationale, book mapping, additional modules deliberately omitted, and primary sources, read `docs/RESEARCH_DESIGN.md` and `docs/BOOK_MAPPING.md`.

**Disclaimer:** For informational and research purposes only. This is not financial advice. Market data may be delayed or inaccurate; verify material information with primary sources.
