# mcnelis-neural-net

Walk-forward evaluation of small neural forecasters on 15-minute XAU/USD bars, following model families from Paul McNelis, *Neural Networks in Finance* (2005). The repository also contains a read-only quote recorder and a C++17 price-time matching engine for testing execution logic.

The principal finding is negative: on 222,203 out-of-sample forecasts from 2012 to 2022, no model beat a forecast of zero on RMSE. The size of the next move is partly predictable, its sign is not usefully so after costs.

This is research software. It contains no order-placement code and is not investment advice.

## Components

| Path | Contents |
|---|---|
| `xaubot/` | Data loading, features, models, walk-forward evaluation, cost simulation, reports, CLI |
| `microstructure/` | OANDA quote capture, spread analysis, order-book replay |
| `hft_cpp/` | Matching engine with integer ticks, partial fills, amends, cancels and IOC orders |
| `config/m15.json` | Default experiment configuration |

## Evaluation protocol

The decision is made at the close of bar t. The target is the return from the open of t+1 to the open of t+2, so execution delay is part of the target.

- Rolling training window of 12,000 bars, test blocks of 960 bars, 232 folds.
- A training label must have exited before the first test decision. An embargo separates the two.
- Scalers, factor extractors and networks are fitted inside each fold.
- A label is dropped if its interval crosses a missing bar. Gaps are not filled.
- The benchmark is zero. Differences are tested with Diebold-Mariano statistics using HAC variance, and with a block bootstrap.
- Costs are 3.0 bps per round trip, 2.0 of spread and 0.5 of slippage per side, stressed at 1.5 and 2 times.

Macro inputs require an `available_at` time and are joined only after it.

## Results

230,400 broker bars, 2012-05-15 to 2022-03-04.

| Model | RMSE, bps | Relative to zero |
|---|---|---|
| Zero | 9.5535 | |
| Autoencoder and ridge | 9.5554 | +0.02% |
| PCA and ridge | 9.5568 | +0.04% |
| Ridge | 9.5681 | +0.15% |
| Trimmed ensemble | 9.5717 | +0.19% |
| MLP | 9.7001 | +1.53% |
| Smooth-transition regime network | 9.7193 | +1.74% |
| Jump-connection network | 9.7285 | +1.83% |

- Direction: 52.5% accuracy against a 50.5% base rate. The mean gross edge is 0.10 bps per forecast, about 1/30 of the assumed cost.
- Simulation after costs: +0.78% over the whole period at 1x cost, and negative at 1.5x and 2x. This is not evidence of a tradable edge.
- Volatility: the absolute-return model ranks the next move with a Spearman correlation of 0.365, against 0.213 for a trailing mean. On mean absolute error it does not improve on that baseline (4.39 against 4.37 bps).

The full report, with methodology, figures, data sources and references, is in [docs/research-report.md](docs/research-report.md). The numbers are in [real_run_summary.json](docs/figures/real_run_summary.json).

## Installation and tests

Python 3.11 to 3.14.

    python -m venv .venv && . .venv/bin/activate
    pip install .
    xaubot demo                                    # synthetic data, offline
    python -m unittest discover -s tests -v
    python scripts/smoke_test.py

C++ engine:

    cmake -S hft_cpp -B build/goldbook -DCMAKE_BUILD_TYPE=Release
    cmake --build build/goldbook --parallel
    ctest --test-dir build/goldbook -C Release --output-on-failure

`MANIFEST.sha256` covers the source tree and is checked in CI. Regenerate it after changing a listed file.

## Running on data

    xaubot run --csv data/xauusd_m15.csv --config config/m15.json --out outputs/run

Input is OHLC with ISO-8601 bar-open timestamps and an explicit UTC offset. Rows must be sorted and unique. The [report](docs/research-report.md#8-reproduce-every-number) lists the source file, conversion command and checksums for the published run. The data are not included.

    xaubot fetch-oanda --count 15000 --environment practice --out data/xauusd_m15.csv
    xau-capture-quotes --fixture examples/microstructure/oanda_fixture.jsonl --out outputs/quotes.csv
    xau-replay book examples/microstructure/events.csv

OANDA access needs `OANDA_API_TOKEN`, and only GET requests are issued.

## Matching engine

Single-threaded, price-time priority. Quantity reductions keep queue position. Invariants are checked after every event in tests and replay. A recorded run of 100,000 synthetic operations gives medians of 30 to 40 ns per operation, including timer overhead ([data](examples/microstructure/local_cpp_benchmark.json)). That is in-process latency on one machine, without networking or persistence, and the engine is not connected to `xaubot`.

## Limitations

- The price series has no bid or ask. Spread and slippage are assumptions, so cost conclusions depend on them.
- One instrument, one source and one holding period of a single bar.
- No macro or event data were used in the published run.
- No prospective evaluation. Every result is historical, and repeated study of one series weakens the significance tests.
- Spot XAU/USD quotes are not an order book. Queue modelling needs exchange data.

## License

MIT. See [LICENSE](LICENSE). Cite using [CITATION.cff](CITATION.cff).

The repository layout borrows from [ai_quant_trade](https://github.com/charliedream1/ai_quant_trade). The matching engine is an independent implementation that follows the approach of [HFT-Orderbook](https://github.com/Crypto-toolbox/HFT-Orderbook).
