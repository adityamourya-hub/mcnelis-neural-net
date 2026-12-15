# McNelis Neural Net

<!-- portfolio-context -->
**Research track — Applied research.** Empirical forecasting and low-latency execution research in stochastic systems. [Research index](https://github.com/adityamourya-hub).
<!-- /portfolio-context -->


[![Release verification](https://github.com/adityamourya-hub/mcnelis-neural-net/actions/workflows/tests.yml/badge.svg)](https://github.com/adityamourya-hub/mcnelis-neural-net/actions/workflows/tests.yml)
![Python 3.11–3.14](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Walk-forward neural forecasting for XAU/USD at 15-minute resolution, with side-correct cost accounting and a C++17 price-time matching engine.**

I built this to answer one question properly: *does gold's own price history carry tradable information about the next 15 minutes?* The models come from Paul McNelis's *Neural Networks in Finance* (2005). The rest is how I'd want any signal to be judged before money goes near it. Every transform is fitted inside the training window, labels are purged at the fold boundary, the benchmark is a forecast of zero, and P&L is measured after spread and slippage.

I ran the full pipeline on **230,400 real XAU/USD candles (May 2012 – March 2022)**. Here are the results, including the parts that didn't work.

**At a glance**

- 222,203 out-of-sample forecasts from 232 purged walk-forward folds on ten years of real XAU/USD
- Neural nets scored against a forecast of zero, with Diebold–Mariano/HAC tests and a block bootstrap, and reported plainly where they lose
- A volatility forecast that cuts the swing in two-week portfolio risk by 64% when used to size positions
- A C++17 price-time matching engine at 30–40 ns median per book operation
- 85 tests, CI on Python 3.11–3.14, checksummed sources, and a real-data run you can reproduce byte for byte

---

## Abstract

| | |
|---|---|
| Data | 230,400 broker M15 bars, 2012-05-15 → 2022-03-04 UTC; σ(15m) = 9.58 bps ≈ 14.7% annualized; excess kurtosis 44.6 |
| Protocol | 232 purged walk-forward folds; 12,000-bar rolling train window (≈ 6 months), 960-bar test blocks (≈ 2 weeks) |
| Sample | **222,203 out-of-sample forecasts** from 7 declared models, with none added after seeing results |
| Point forecasts | **No model beats $\hat r = 0$ on RMSE.** Best is autoencoder + ridge, +0.02%; neural nets are 1.5–1.8% worse |
| Direction | Logistic classifier hits **52.5%** against a 50.5% base rate, and was above 51% in every calendar year. Top-decile confidence: 55.9% |
| Economics | Mean gross edge is **0.10 bps** per forecast against a **3.0 bps** round trip. The gated simulation makes +0.78% over ten years at 1× costs and loses at 1.5× and 2× |
| Volatility | The absolute-return model ranks next-bar move size with Spearman **ρ = 0.36**, against 0.21 for a trailing average |

**Conclusion.** At this horizon the first moment of gold returns is close to unforecastable net of costs, and the second moment is clearly forecastable. That is the split McNelis anticipates on p. 10, where he steers readers toward volatility rather than return forecasting, and it matches the volatility-clustering evidence in Engle's Nobel lecture. The useful output of this repo is the measurement machinery and the risk forecast, not a directional strategy.

---

## How this helps a trading desk

This is not a strategy to copy. It's a set of measured answers and working tools that a gold or FX desk can use straight away.

| Use | What the data shows | What to do with it |
|---|---|---|
| **Size positions by forecast volatility** | A fixed-size 15-minute position carries **4.8× more risk** in the top forecast decile than in the bottom (σ 19.0 vs 4.0 bps). Scaling exposure by 1/forecast cuts that to **1.2×**, and the variation in two-week realized volatility falls by **64%** (CV 0.36 → 0.13) | Use the absolute-return forecast as an ex-ante risk budget. Risk per trade stays roughly constant without waiting for realized volatility to catch up |
| **Trade in the right hour** | A 3 bps round trip costs **29%** of a typical 13:00 UTC move but **91%** of a typical 21:00 UTC move | Concentrate execution and short-horizon signals in the US session. Raise thresholds, or stand aside, late in the day |
| **Kill weak signals before they cost money** | A direction signal can hit 52.5%, hold up for 11 straight years, pass a significance test, and still earn only **1/30 of its cost** | Put every new idea through the same purged walk-forward and cost stress. The report asks whether it beats *zero after costs*, not whether it beats ridge |
| **Know your break-even** | At 3 bps per round trip and a 5.87 bps average move, a sign rule needs about a **76% hit rate** to break even | Price any signal in hit rate × move size × cost before building infrastructure around it |
| **Measure your real costs** | The 2 bps spread used here is an assumption, and your broker's will differ by hour | Record your own stream with `xau-capture-quotes` and get p50/p95/p99 spreads by UTC hour. Feed them back into the config |
| **Keep look-ahead out of macro inputs** | The Fed's H.10 dollar data is daily but published weekly. Revised FRED values leak the future into backtests | Join ALFRED vintages on `available_at`. The loader refuses any value before its release time |
| **Test execution logic offline** | Book operations run at 30–40 ns median in-process, with invariants checked after every event | Replay order events, or Databento GC market-by-order data, through the C++ engine before any code goes near a venue |

---

## Contents

1. [Problem setup](#1-problem-setup)
2. [Data](#2-data)
3. [Models](#3-models)
4. [Evaluation protocol](#4-evaluation-protocol)
5. [Results on real gold, 2012–2022](#results-on-real-gold-20122022)
6. [The gold market in numbers](#6-the-gold-market-in-numbers)
7. [Market data APIs: what to use and why](#7-market-data-apis-what-to-use-and-why)
8. [Reproduce every number](#8-reproduce-every-number)
9. [Using the toolkit](#9-using-the-toolkit)
10. [Microstructure: quote capture and the C++17 engine](#10-microstructure-quote-capture-and-the-c17-engine)
11. [Repository layout](#11-repository-layout)
12. [Limitations and next steps](#12-limitations-and-next-steps)
13. [References](#13-references)

---

## 1. Problem setup

Let $O_t$ be the open of bar $t$ and $\mathcal F_t$ everything known when bar $t$ closes. The target is the **next-open to following-open** return in basis points:

$$
r_{t+1} \;=\; 10^4\left(\frac{O_{t+2}}{O_{t+1}} - 1\right).
$$

The decision is made at the close of $t$, the fill is modeled at $O_{t+1}$, and the exit at $O_{t+2}$. Nothing in $\mathcal F_t$ touches the interval being scored, so execution delay is built into the target rather than assumed away.

The null hypothesis is the martingale case $E[r_{t+1}\mid\mathcal F_t]=0$. Under it, the zero forecast minimizes expected squared error, so **zero is the benchmark to beat, not ridge.** A model that beats ridge but loses to zero has learned noise.

Direction and size are separate questions. Take

$$
r_{t+1}=\sigma_t\,\varepsilon_{t+1},\qquad \varepsilon_{t+1}\perp\mathcal F_t,\quad E\varepsilon=0 .
$$

Then $P(r_{t+1}>0\mid\mathcal F_t)=\tfrac12$ while $E[\,|r_{t+1}|\mid\mathcal F_t]\propto\sigma_t$ varies. History can tell you *how much* gold will move without telling you *which way*. The results below look exactly like this.

## 2. Data

| Field | Value |
|---|---|
| Source | [`ejtraderLabs/historical-data`](https://github.com/ejtraderLabs/historical-data), `XAUUSD/XAUUSDm15.csv`, Apache-2.0. A MetaTrader 5 broker export |
| Span | 2012-05-15 05:00 → 2022-03-04 21:45 UTC, 230,400 bars, 98.9% at exactly 15-minute spacing |
| Clock | Broker server time, EET/EEST (`Europe/Athens`). Verified from the data: the weekly open lands on Monday 01:00 and the 17:00 New York break on 00:00, with a one-hour drift in the weeks when US and EU daylight saving disagree. Converted to UTC with no ambiguous or missing local times |
| Quotes | Single price, no bid/ask. Spread is **modeled** at 2.0 bps plus 0.5 bps slippage per side |
| Volume | Broker tick count, not exchange-cleared ounces |
| Input SHA-256 | Raw file `4a179fd4…7621d9e`, converted CSV `3175a038…83fd9fd6` |

Return properties (15-minute close-to-close, in-session only):

| Statistic | Value | Reading |
|---|---|---|
| Std. dev. | 9.58 bps | ≈ 14.7% annualized on ~23,500 bars a year |
| Mean \|r\| | 5.87 bps | about twice the modeled round-trip cost |
| Excess kurtosis | 44.6 | very fat tails, so RMSE is dominated by a few bars |
| ρ₁(r) | −0.016 | slight reversal, the usual signature of quote bounce |
| ρ₁(\|r\|) | 0.274 | strong volatility clustering |
| ρ₉₆(\|r\|) | 0.139 | one-day-lag seasonality in move size |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/price-dark.png">
  <img alt="XAU/USD daily close from May 2012 to March 2022, falling from about $1,790 in late 2012 to a low of $1,053 in December 2015 and rising to a high of $2,069 in August 2020" src="docs/figures/price-light.png" width="100%">
</picture>

The sample covers a 2013 crash, a three-year base, and the 2019–2020 run to a then-record high. That's a reasonable stress test for a rolling six-month training window.

## 3. Models

Every model is declared before the run and owns its own scaler, factor extractor and weights. `predict` never refits anything.

| Model | McNelis (2005) | Implementation |
|---|---|---|
| `zero` | — | $\hat r=0$, the martingale benchmark |
| `ridge` | Linear ARX, pp. 13–15 | L2-regularized regression on 19 causal features |
| `mlp` | Feedforward nets, pp. 21–28 | Small tanh MLP, train-only input and target scaling |
| `jump` | Jump connections, pp. 30–32 | Linear skip + tanh hidden layer, fitted jointly with L-BFGS |
| `regime` | Smooth-transition regimes, pp. 38–40 | Linear core + two sigmoid-gated nonlinear experts |
| `pca_ridge` | Linear components, pp. 41–46 | PCA factors fitted in-fold, then ridge |
| `autoencoder_ridge` | Nonlinear components, pp. 41–46 | Reconstruction-trained tanh autoencoder, then ridge |
| ensemble | Thick modeling, pp. 77–78 | Fixed trimmed mean of the five nonlinear and factor models, never chosen by test results |
| `p_up` | Logit / discrete choice, pp. 49–54 | Logistic direction classifier, scored against training prevalence |
| abs-return | Multiple outputs, pp. 36–38 | Ridge on $\log(1+\lvert r\rvert)$ with a training-residual correction |

Features: returns over 1, 4, 16 and 96 bars; rolling dispersion and trend; normalized ATR; candle range, body and close location; 16-bar mean-reversion distance; hour and weekday encoded as $\sin/\cos$; spread; volume change. Each feature is a function of the completed bar and its history only.

Optional studies: a constrained Gaussian GARCH(1,1) diagnostic, RBF ridge, and a bounded differential-evolution plus local-refinement network search (pp. 15–17, 28–29, 65–77). These run only on the earlier 80% of a sample.

What I deliberately left out: Elman/recurrent nets, the full BDS and Lee–White–Granger test suite, and the book's option-pricing and credit chapters. None of them map onto an OHLC gold series without inputs I don't have, and I won't list a method as implemented when it isn't.

## 4. Evaluation protocol

- **Purged walk-forward.** Training labels must have *exited* before the first test decision. An embargo of at least horizon + 1 rows sits at each boundary. Scaling, PCA, autoencoders and network fits all happen inside the fold.
- **Gap hygiene.** A label is dropped if any interval from decision to exit crosses a missing bar. Weekend and session gaps are never filled with synthetic prices.
- **Forecast comparison.** Paired squared-loss Diebold–Mariano test with Newey–West (Bartlett) HAC variance, plus a circular moving-block bootstrap with 400 resamples and a 61-row block length.
- **Costs.** Long positions buy the ask and sell the bid, and shorts do the reverse. Slippage is charged on both legs, and every position pays a full round trip:

$$
c_{\text{rt}} = s + 2\,\delta = 2.0 + 2(0.5) = 3.0\ \text{bps}.
$$

- **Gating.** A hypothetical position is opened only if $|\hat r_{t+1}| > c_{\text{rt}} + 1.0$ bps edge buffer, the classifier agrees at $p \ge 0.55$, and data, event and drawdown checks pass. Costs are stressed at 1.0×, 1.5× and 2.0×.

<a id="results-on-real-gold-20122022"></a>
## 5. Results on real gold, 2012–2022

### 5.1 Point forecasts: nothing beats zero

| Model | RMSE (bps) | vs zero | MAE (bps) | Hit rate | corr($\hat r$, $r$) |
|---|---:|---:|---:|---:|---:|
| **zero** | **9.5535** | — | 5.8772 | — | — |
| autoencoder + ridge | 9.5554 | +0.02% | **5.8749** | 51.0% | 0.009 |
| PCA + ridge | 9.5568 | +0.04% | 5.8755 | 51.0% | 0.010 |
| ridge | 9.5681 | +0.15% | 5.8855 | 50.8% | 0.012 |
| trimmed ensemble | 9.5717 | +0.19% | 5.8829 | 50.8% | 0.011 |
| MLP (tanh) | 9.7001 | +1.53% | 5.9915 | 50.5% | 0.005 |
| regime net | 9.7193 | +1.74% | 5.9586 | 50.5% | 0.011 |
| jump-connection net | 9.7285 | +1.83% | 5.9735 | 50.4% | 0.006 |

$n = 222{,}203$ for every row. Hit rate counts bars with nonzero realized return.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/rmse_vs_zero-dark.png">
  <img alt="Bar chart of out-of-sample RMSE relative to the zero forecast. All seven models are worse than zero, from +0.02% for autoencoder plus ridge to +1.83% for the jump-connection net" src="docs/figures/rmse_vs_zero-light.png" width="100%">
</picture>

The more nonlinear capacity a model has, the more it loses. That's what fitting noise in a fat-tailed, near-martingale series looks like. The two factor models get to within 0.04% of zero precisely because they shrink hardest. Ensemble against ridge gives a mean loss difference of +0.069 bps², HAC p = 0.28 and a 95% block-bootstrap CI of [−0.055, 0.211]: no evidence that either is better.

### 5.2 Direction: a real effect, two orders of magnitude too small

The logistic classifier is the one component with a measurable directional edge:

| | Model | Training prevalence |
|---|---:|---:|
| Accuracy at 0.5 | **52.5%** | 50.5% |
| Brier score | 0.24923 | 0.24996 |
| Log loss | 0.69167 | 0.69307 |

The edge is above the base rate in **all 11 calendar years** (51.2%–53.7%), and it grows with confidence: 54.0% in the top half, 55.9% in the top decile, 56.4% in the top 1%. It is not a fluke of one regime.

It also isn't money:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/direction_vs_cost-dark.png">
  <img alt="Mean gross basis points per forecast by classifier confidence: 0.10 for all forecasts, 0.15 for the top half, 0.28 for the top decile and 0.75 for the top 1%, all far below the 3.0 bps round-trip cost line" src="docs/figures/direction_vs_cost-light.png" width="100%">
</picture>

A back-of-envelope check: if winning and losing bars have the same average size $E|r| = 5.87$ bps, a sign rule needs a hit rate of

$$
h^\ast = \tfrac12 + \frac{c_{\text{rt}}}{2\,E|r|} = 0.5 + \frac{3.0}{11.74} \approx 75.6\%
$$

just to break even. The classifier is at 52.5%, so the realized gross edge of 0.10 bps per forecast covers about 1/30 of the cost. Even the top 1% of signals (0.75 ± 1.0 bps) cover about a quarter of it. A ρ₁ of −0.016 on single-sided broker quotes points to quote bounce as the likely source, and bounce is precisely what you pay to cross. I can't separate the two without bid/ask ticks, which is the main reason Dukascopy and Databento head the [API section](#7-market-data-apis-what-to-use-and-why).

### 5.3 After costs

The gated simulator accepted 535 of 222,203 decisions:

| Cost multiplier | Positions | Total return | Max drawdown |
|---:|---:|---:|---:|
| 1.0× | 535 | +0.78% | 2.41% |
| 1.5× | 299 | −2.10% | 2.25% |
| 2.0× | 178 | −1.69% | 1.75% |

That's under 0.1% a year at 1× costs, with a 49.7% win rate after costs, and it flips negative at the first stress. I read it as *no demonstrated edge*. Annualizing it into a Sharpe ratio would be dishonest.

### 5.4 Size: the part that works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/vol_calibration-dark.png">
  <img alt="Calibration of forecast versus realized absolute 15-minute return by decile. Deciles 1 through 8 sit on the 45-degree line; the top decile forecasts 16.0 bps against 12.8 realized" src="docs/figures/vol_calibration-light.png" width="100%">
</picture>

The absolute-return model sorts bars by future move size with Spearman ρ = 0.365, against 0.213 for a trailing 960-bar average of $|r|$. Deciles 1 through 8 sit on the diagonal. Deciles 1 and 10 differ by a factor of 4.5 in realized move size (2.8 vs 12.8 bps).

It's not perfect. The top decile over-forecasts (16.0 vs 12.8 bps), and on plain MAE the model only ties the trailing average (4.39 vs 4.37 bps) because tail errors dominate that metric. The ranking is the useful part, for sizing positions, scheduling execution and setting no-trade windows.

### 5.5 When gold moves

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/intraday_abs_return-dark.png">
  <img alt="Mean absolute 15-minute return by UTC hour, peaking at 10.3 bps at 13:00 UTC and bottoming at 3.3 bps at 21:00 UTC" src="docs/figures/intraday_abs_return-light.png" width="100%">
</picture>

Mean |r| peaks at **10.3 bps in the 13:00 UTC hour**, around the US data releases and the COMEX open, and bottoms at **3.3 bps at 21:00 UTC**, a ratio of 3.1×. A fixed 3 bps cost is 29% of a typical 13:00 move and 91% of a typical 21:00 move. The same signal can be viable in one hour and hopeless in another, which is why the hour features and the event blackout exist.

Every number in this section is in [`docs/figures/real_run_summary.json`](docs/figures/real_run_summary.json).

## 6. The gold market in numbers

Context for why intraday gold is both attractive and hard to beat:

| Metric | Figure | Source |
|---|---|---|
| Global gold trading volume, 2025 average | **US\$361bn/day**, a record, +56% on 2024 | World Gold Council [[1]](https://www.gold.org/goldhub/research/gold-etfs-holdings-and-flows/2026/01) |
| OTC (mostly London), 2025 | US\$180bn/day, with LBMA at US\$161bn/day | World Gold Council [[1]](https://www.gold.org/goldhub/research/gold-etfs-holdings-and-flows/2026/01) |
| December 2025 average | US\$410bn/day | World Gold Council [[1]](https://www.gold.org/goldhub/research/gold-etfs-holdings-and-flows/2026/01) |
| COMEX / Shanghai Futures Exchange, 2025 | US\$114bn/day / US\$51bn/day | WGC market primer, via interest.co.nz [[2]](https://www.interest.co.nz/investing/137939/primer-outlines-gold-market%E2%80%99s-size-structure-and-essential-characteristics) |
| COMEX GC equivalent volume | ≈ 27 million oz/day | CME Group [[3]](https://cmegroup.com/markets/metals/precious/gold.timeAndSales.html) |
| London net clearing, October 2026 | 17.2 million oz/day | LBMA data, via GoldSilver [[4]](https://goldsilver.com/industry-news/goldsilver-news/london-silver-clearing-volume-2026/) |
| London vault holdings, end of March 2026 | 9,339 t, worth US\$1.384tn | LBMA Q1 2026 market report [[5]](https://www.lbma.org.uk/articles/lbma-precious-metals-market-report-q1-2026) |
| Q1 2026 low-to-high range | 29.04%, against 16.09% in Q4 2025 | LBMA Q1 2026 market report [[5]](https://www.lbma.org.uk/articles/lbma-precious-metals-market-report-q1-2026) |

Contract arithmetic for the futures side (CME [[6]](https://www.cmegroup.com/education/lessons/product-gold.html), [[7]](https://cmegroup.com/markets/metals/files/1-oz-futures-comparison.pdf)):

| Contract | Size | Tick | Tick value |
|---|---|---|---|
| GC | 100 oz | \$0.10 | \$10.00 |
| MGC | 10 oz | \$0.10 | \$1.00 |
| 1OZ | 1 oz | \$0.25 | \$0.25 |

At \$4,000/oz a GC tick is 0.25 bps. Exchange gold trades in increments that are a fraction of a basis point, while the broker spread modeled above is 2 bps. That gap is the whole economic case for moving research from retail OTC quotes to exchange data.

## 7. Market data APIs: what to use and why

The model is only as good as the timestamps and quotes it's fed. These are the feeds I'd plug in, what each costs, and what each would change in the results above. Prices were checked in December 2026; confirm them before you buy.

| Provider | Gold coverage | Cost | Limits / latency | What it buys you here |
|---|---|---|---|---|
| **OANDA v20** (built in) | `XAU_USD` bid/ask/mid candles, history back to 2005; account price stream | Free with a v20 practice or live account | REST 120 req/s per IP, at most 2 new connections/s; price stream conflated to ≤ 4 updates/s per instrument | Bid/ask candles replace the modeled 2 bps spread with your actual dealing spread. `xaubot fetch-oanda` and `xau-capture-quotes` already speak it. [[8]](https://developer.oanda.com/rest-live-v20/development-guide/) [[9]](https://developer.oanda.com/rest-live-v20/pricing-ep/) |
| **Dukascopy** (SWFX) | Tick-level bid/ask for XAU/USD and ~1,600 instruments | Free, no API key | Day-file downloads; per-hour tick files only after the hour closes | The cheapest way to measure real spreads and test whether the 52.5% direction edge is quote bounce. [[10]](https://www.dukascopy.com/swiss/english/marketwatch/historical/) |
| **Databento** (CME Globex MDP 3.0) | COMEX GC / MGC / 1OZ futures and options. Full-depth market-by-order since June 2010, nanosecond timestamps | Historical from \$0.50/GB. CME Standard plan \$199/month since 22 June 2026, which includes live data; higher tiers \$1,750 and \$4,500 | Received over UDP multicast in Databento's DC3 data center; daily MBO snapshots preserve FIFO priority | Real order-by-order events for the C++ engine, exchange volume instead of tick counts, and sub-bps tick size. [[11]](https://databento.com/docs/datasets/glbx-mdp3) [[12]](https://databento.com/blog/updates-to-subscription-pricing) [[13]](https://databento.com/datasets/GLBX.MDP3/futures/GC) |
| **Massive** (formerly Polygon.io) | Gold as `C:XAUUSD` and silver as `C:XAGUSD` through the forex endpoints | Currencies Business \$999/month: unlimited calls, 10+ years, real time. Basic covers 2 years of bars and no quotes | REST, WebSocket and flat files. The vendor documents gaps in its gold history | One API for FX and gold if you're already on Massive for equities. Check the gap list before backtesting. [[14]](https://massive.com/business-currencies) [[15]](https://massive.com/knowledge-base/article/how-far-back-does-massives-forex-and-gold-history-go-and-are-there-gaps) |
| **FRED / ALFRED** | Real yields (`DFII10`), broad dollar (`DTWEXBGS`), plus historical vintages | Free API key | 120 requests/min per key | Point-in-time macro inputs. ALFRED's `realtime_start` / `realtime_end` give the `available_at` column `--macro` needs, so revisions can't leak into the past. [[16]](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html) [[17]](https://fred.stlouisfed.org/docs/api/fred/errors.html) |
| **LBMA Trade Data** (Nasdaq) | Daily aggregated OTC volume for London and Zurich gold, silver, platinum and palladium | Free sample on request; also on Bloomberg Terminal and B-PIPE and LSEG Eikon | Daily snapshot | Context for flows in the OTC market where most gold changes hands, rather than an intraday signal. [[18]](https://www.nasdaq.com/products/data/lbma-trade-data) |

**Which feed for which job**

- **Research on a budget:** Dukascopy ticks plus FRED/ALFRED. That's everything needed to rerun §5 with real spreads and honest macro inputs, at zero cost.
- **Your broker's actual costs:** run `xau-capture-quotes` against your OANDA account for a few weeks, then feed the measured spread percentiles back into `config/m15.json`.
- **Microstructure and latency work:** Databento GC market-by-order into `hft_cpp/`. It's the only feed in this list where queue position means anything.
- **Production desk:** Bloomberg B-PIPE or LSEG, for consolidated OTC quotes and licensing that covers redistribution.

## 8. Reproduce every number

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install .

mkdir -p data
curl -L -o data/XAUUSDm15.csv \
  https://raw.githubusercontent.com/ejtraderLabs/historical-data/main/XAUUSD/XAUUSDm15.csv
python scripts/convert_mt5_export.py data/XAUUSDm15.csv data/xauusd_m15_2012_2022.csv \
  --price-divisor 100 --source "ejtraderLabs/historical-data (MT5 broker export)"

xaubot run --csv data/xauusd_m15_2012_2022.csv --config config/m15.json --out outputs/real

python -m pip install matplotlib
python scripts/make_readme_figures.py outputs/real data/xauusd_m15_2012_2022.csv docs/figures
```

The full run takes about 7 minutes on two CPU cores. The seed is fixed at 17 in `config/m15.json`, and BLAS is pinned to one thread during fits. Check the SHA-256 values in §2 before comparing numbers.

## 9. Using the toolkit

### Install and demo

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
python -m pip install .
xaubot demo                          # synthetic data, runs offline
```

Open `outputs/demo/report.html`. Start with **Model evidence**, then **Simulation & costs**. A prebuilt copy is in [`examples/demo/report.html`](examples/demo/report.html), and wheels are on the [Releases](https://github.com/adityamourya-hub/mcnelis-neural-net/releases) page. Python 3.11–3.14.

Docker, with networking off at runtime:

```bash
docker build -t mcnelis-neural-net .
mkdir -p outputs
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$PWD/outputs,target=/work/outputs" mcnelis-neural-net
```

### Your own candles

```bash
xaubot run --csv data/xauusd_m15.csv --config config/m15.json --out outputs/gold
```

The CSV must have `timestamp,open,high,low,close`. Optional columns are `symbol,bid_open,ask_open,bid_close,ask_close,complete,volume,source`.

- **Timestamps** are ISO-8601 with an explicit offset and mark the bar **open**. Convert bar-close exports first.
- Rows must be sorted, unique and mostly 15 minutes apart. Gaps are kept, never filled.
- **Instrument** must be XAU/USD spot. Futures, ETFs and miners are rejected rather than silently substituted.
- If you supply bid/ask, fills use the side that would actually be crossed. Otherwise the report says the spread was modeled.
- The default config needs at least 3,000 training rows plus warm-up and one test block.

| Output | Contents |
|---|---|
| `report.html` | Held-out scores, cost stress, hypothetical ledger, provenance |
| `metrics.json` | Fold boundaries, diagnostics, DM/bootstrap tests, assumptions, input hashes |
| `latest_research.json` | Latest forecast window and every reason it is blocked |
| `predictions.csv` | Held-out predictions next to realized targets |
| `simulation_ledger.csv` | Fills, costs and the reason for every skipped decision |
| `config_used.json` | The exact configuration of the run |

### OANDA candles (read-only)

```bash
export OANDA_API_TOKEN=...           # never commit it; see .env.example
export OANDA_ACCOUNT_ID=...          # optional: account-scoped endpoint
xaubot fetch-oanda --count 15000 --environment practice --out data/xauusd_m15.csv
```

Only HTTPS GET candle requests exist in the code. `--environment live` selects the live **data** host; there is no order-placement code anywhere in this repo.

### Macro and event inputs without hindsight

```bash
xaubot run --csv data/xauusd_m15.csv --macro data/macro.csv --events data/events.csv \
  --calendar-meta data/calendar_coverage.json --out outputs/with_context
```

- `macro.csv`: `series,observation_time,available_at,value`. A value joins a bar only after `available_at`, and revisions stay separate from first releases. Build it from ALFRED vintages, not today's revised FRED series. The H.10 dollar data, for example, is daily but published weekly.
- `events.csv`: `timestamp,name,source` in UTC, for example from the FOMC and BLS calendars. Holds that touch the window from 30 minutes before to 15 minutes after an event are blocked.
- `calendar_coverage.json` declares the period you've verified. Without it, the latest snapshot stays `RESEARCH_BLOCKED`.

### Forward log

```bash
xaubot monitor --environment practice --count 15000 --cycles 0 --out outputs/monitor
```

This refreshes after each M15 close and appends timestamped forecasts to `forward_research_log.jsonl` before outcomes are known. That log is the only evidence that can confirm or kill a signal once the historical study is done.

`xaubot optimizer-study` runs the bounded evolutionary search and GARCH diagnostic on the first 80% of a sample only.

## 10. Microstructure: quote capture and the C++17 engine

```bash
xau-capture-quotes --fixture examples/microstructure/oanda_fixture.jsonl \
  --out outputs/fixture_quotes.csv --events outputs/fixture_events.jsonl
xau-quote-costs outputs/fixture_quotes.csv --out outputs/fixture_costs.json
xau-replay book examples/microstructure/events.csv
```

- **Quote recorder.** A read-only OANDA price-stream client. It logs the local receive time *and* the provider's timestamp, because arrival time and event time are different things, and it never writes tokens to disk. Drop `--fixture` and add `--environment practice --seconds 3600` to record your own account.
- **Cost report.** Spread percentiles in bps, round-trip drag, update intervals and stale-quote gaps.
- **Replay.** Strict sequence numbers, non-crossing adds, FIFO priority, quantity-down amends that keep priority, and IOC executions. Book invariants are checked after every event.

```bash
cmake -S hft_cpp -B build/goldbook -DCMAKE_BUILD_TYPE=Release
cmake --build build/goldbook --parallel
ctest --test-dir build/goldbook -C Release --output-on-failure
```

The C++17 engine (`hft_cpp/`) uses integer ticks and price-time priority, with partial fills, amends, cancels and IOC. The recorded synthetic benchmark in [`examples/microstructure/local_cpp_benchmark.json`](examples/microstructure/local_cpp_benchmark.json) is:

| Operation | p50 | p95 | p99 |
|---|---:|---:|---:|
| add | 40 ns | 51 ns | 80 ns |
| amend | 30 ns | 30 ns | 40 ns |
| cancel | 40 ns | 60 ns | 171 ns |
| IOC execute | 40 ns | 70 ns | 180 ns |

That's about 5.9M events/s on 100,000 mixed operations, with invariants holding at the end. The tails include timer overhead. This is in-process book latency on one machine, not exchange or network latency.

OTC XAU/USD quotes are **not** an order book, and this repo never presents them as one. The engine is for testing execution logic. Real queue modeling needs exchange market-by-order data, such as Databento GC.

## 11. Repository layout

| Path | Contents |
|---|---|
| [`xaubot/`](xaubot/) | Ingestion, features, models, walk-forward evaluation, simulation, reports, CLI |
| [`microstructure/`](microstructure/) | Read-only quote capture, cost analysis, deterministic replay |
| [`hft_cpp/`](hft_cpp/) | C++17 matching engine, tests, benchmark |
| [`config/`](config/) | `m15.json` research defaults |
| [`scripts/`](scripts/) | MT5 export converter, README figures, wheel smoke test |
| [`tests/`](tests/) | 85 Python unit tests; CTest suite in `hft_cpp/tests` |
| [`examples/`](examples/) | Synthetic demo output and microstructure fixtures, all labeled synthetic |
| [`docs/`](docs/) | Figures, real-run summary, and the full [research guide PDF](docs/XAUUSD_M15_Research_Guide.pdf) |

CI runs the unit tests on Python 3.11–3.14 with the locked environment, builds and smoke-tests the wheel from an empty directory, builds and tests the C++ engine, runs the Docker demo, and checks every tracked file against `MANIFEST.sha256`.

## 12. Limitations and next steps

**Limitations**

- Single-sided broker quotes: spread and slippage are modeled, not observed.
- Price-only inputs: no macro series and no event calendar in the real-data run, so event coverage is unknown.
- One holding horizon (one bar). No financing, intrabar stops, latency, partial fills or rejected orders.
- 222k forecasts on overlapping training windows from one series. DM p-values are approximate, and every look at the same history spends some of its independence.
- No prospective forward log yet. Everything in §5 is historical.

**Next steps**

1. Rerun §5 on Dukascopy bid/ask ticks to see whether the direction edge survives proper quote handling.
2. Treat the volatility model as the product. Build conditional position sizing and execution scheduling on top of the absolute-return forecast and the intraday profile, then compare against GARCH and HAR baselines.
3. Add point-in-time real-yield and dollar inputs from ALFRED, with a sourced FOMC/CPI/NFP calendar.
4. Replay Databento GC market-by-order data through the C++ engine to measure queue position and the real cost of crossing at the 13:00 UTC peak.

### Contributing and security

Run `python -m unittest discover -s tests -v` and `python scripts/smoke_test.py` before opening a pull request. For engine changes, run the CMake/CTest commands above. Changes to a model, adapter or simulator should say which inputs, time boundaries and cost assumptions they touch. Keep fixtures small and label synthetic data as synthetic.

Report vulnerabilities privately through GitHub's **Report a vulnerability** form. Redact tokens and account IDs from anything you attach. If a token leaks, revoke it with the provider first.

## 13. References

1. Paul D. McNelis, *Neural Networks in Finance: Gaining Predictive Edge in the Market*, Elsevier Academic Press, 2005. The book is not redistributed here; page numbers refer to the printed edition.
2. Robert F. Engle, *Risk and Volatility: Econometric Models and Financial Practice*, Nobel Lecture, 2003. [PDF](https://www.nobelprize.org/uploads/2018/06/engle-lecture.pdf)
3. Francis X. Diebold and Roberto S. Mariano, "Comparing Predictive Accuracy," *Journal of Business & Economic Statistics* 13(3), 1995.
4. Whitney K. Newey and Kenneth D. West, "A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix," *Econometrica* 55(3), 1987.
5. David H. Bailey, Jonathan M. Borwein, Marcos López de Prado and Qiji Jim Zhu, "The Probability of Backtest Overfitting," *Journal of Computational Finance*, 2016. [DOI](https://doi.org/10.21314/jcf.2016.322)
6. R. David McLean and Jeffrey Pontiff, "Does Academic Research Destroy Stock Return Predictability?," *Journal of Finance* 71(1), 2016. [DOI](https://doi.org/10.1111/jofi.12365)
7. Marcos López de Prado, *Advances in Financial Machine Learning*, Wiley, 2018: purging and embargoing in cross-validation.

Market statistics and API facts are linked inline in §6 and §7.

Repository layout borrows from [ai_quant_trade](https://github.com/charliedream1/ai_quant_trade). The matching engine follows the engineering approach of [HFT-Orderbook](https://github.com/Crypto-toolbox/HFT-Orderbook) but is an independent implementation.

---

**Author:** Aditya Mourya ([@adityamourya-hub](https://github.com/adityamourya-hub)) · [MIT License](LICENSE) · [Cite this work](CITATION.cff)

I'm open to conversations about quantitative research, trading systems and market-data infrastructure. Open an issue or reach me through GitHub.

*Research software, not investment advice. Nothing here places orders, and nothing here should be read as evidence of a profitable gold strategy.*
