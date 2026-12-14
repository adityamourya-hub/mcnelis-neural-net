# McNelis Neural Net

English · [简体中文](README_ZH.md) · [日本語](README_JA.md)

McNelis Neural Net is a research toolkit for gold priced in US dollars (XAU/USD). Feed it 15-minute candles and it compares neural forecasts with a ridge baseline on data the models haven't seen. The report shows where each model helped, what the hypothetical positions cost, and when the latest forecast is too stale or uncertain to use in a research log.

The models draw on Paul D. McNelis's *Neural Networks in Finance*. The project also includes a quote recorder, a spread analyzer, and a separate matching simulator for studying market microstructure. OANDA integration reads prices only. The example data are synthetic, and a forecasting edge on real gold prices remains unverified.

[Quick start](#quick-start) · [Run on your data](#run-on-your-data) · [Quote capture and replay](#quote-capture-and-replay) · [Documentation](#documentation) · [Changelog](CHANGELOG.md)

## Quick start

From the root of a checkout or extracted source archive, install with Python 3.11–3.14. On Windows, activate the virtual environment with `.venv\Scripts\Activate.ps1` in PowerShell.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
xaubot demo
```

Open `outputs/demo/report.html` in a browser. Start with **Model evidence** to compare the forecasts against the baseline, then check **Simulation & costs** to see what happens when the assumed spread and slippage increase. The same run produces CSV and JSON files for inspection or downstream analysis.

You can also download the [pre-generated report](examples/demo/report.html) or install the wheel from [GitHub Releases](https://github.com/adityamourya-hub/mcnelis-neural-net/releases). The demo runs offline after installation. See the [runtime guide](runtime/README.md) for Docker and containers.

## Run on your data

```bash
xaubot run --csv data/xauusd_m15.csv --config config/m15.json --out outputs/gold
```

Use completed XAU/USD spot candles. The minimum columns are `timestamp,open,high,low,close`. Timestamps mark the **start** of each bar and carry a timezone offset. Supply bid and ask columns when you have them. The report records whether the simulation used observed quotes or modeled spreads.

The default configuration needs at least 3,000 eligible training rows plus feature warm-up and a test segment. The [usage guide](docs/USAGE.md) covers CSV validation, the optional OANDA candle download, point-in-time macro releases, event calendars, and user-run monitoring.

| Output | Where to look |
| --- | --- |
| `report.html` | Compare held-out scores, cost scenarios, and the hypothetical ledger |
| `metrics.json` | Review fold boundaries, diagnostics, assumptions, and source hashes |
| `latest_research.json` | Read the latest forecast window, status, and blocking reasons |
| `predictions.csv` | Compare held-out predictions against realized targets |
| `simulation_ledger.csv` | Inspect hypothetical fills, costs, and skipped decisions |
| `config_used.json` | Recover the exact configuration for a run |

## Quote capture and replay

Run the fixture workflow from the repository root. It needs no account credentials.

```bash
xau-capture-quotes --fixture examples/microstructure/oanda_fixture.jsonl --out outputs/fixture_quotes.csv --events outputs/fixture_events.jsonl
xau-quote-costs outputs/fixture_quotes.csv --out outputs/fixture_costs.json
xau-replay book examples/microstructure/events.csv
```

The [quote capture guide](docs/LIVE_QUOTES_AND_CPP_ENGINE.md) covers the practice and live data endpoints, credential setup, spread percentiles, and coverage gaps. The [replay guide](docs/MICROSTRUCTURE_ENGINE.md) explains how broker quotes and hypothetical order events are replayed. The C++17 engine models price-time priority and IOC orders in a standalone simulator.

```bash
cmake -S hft_cpp -B build/goldbook -DCMAKE_BUILD_TYPE=Release
cmake --build build/goldbook --parallel
ctest --test-dir build/goldbook -C Release --output-on-failure
```

## Project layout

| Path | Contents |
| --- | --- |
| [`xaubot/`](xaubot/) | Candle ingestion, modeling, walk-forward evaluation, simulation, and reports |
| [`microstructure/`](microstructure/) | Read-only quote capture, cost analysis, and deterministic replay |
| [`hft_cpp/`](hft_cpp/) | C++17 matching engine, tests, and benchmark |
| [`config/`](config/) | Research defaults |
| [`examples/`](examples/) | Synthetic inputs, saved reports, and replay fixtures |
| [`docs/`](docs/) | Usage, research methods, and validation |
| [`runtime/`](runtime/) | Container and local operation |
| [`scripts/`](scripts/) and [`tests/`](tests/) | Release smoke checks and regression tests |

The repository layout takes cues from [ai_quant_trade](https://github.com/charliedream1/ai_quant_trade).

## Documentation

- [Usage and data formats](docs/USAGE.md)
- [Research design](docs/RESEARCH_DESIGN.md) and [book-to-code map](docs/BOOK_MAPPING.md)
- [Historical evidence and forecasting limits](docs/HISTORICAL_DATA.md)
- [Validation record](docs/VALIDATION.md) and [research guide PDF](docs/XAUUSD_M15_Research_Guide.pdf)
- [Contributing and testing](CONTRIBUTING.md), [release procedure](docs/RELEASING.md), and [license](LICENSE)
