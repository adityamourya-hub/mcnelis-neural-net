# XAU/USD on 15-minute bars: design and evidence

Prepared 14 December 2026. This document explains modeling choices and verified data conventions. It does not contain a current gold-price quote or a prediction that gold will rise or fall.

## 1. The object being modeled

The instrument is XAU/USD spot, quoted in U.S. dollars per troy ounce. A broker's candle stream represents that provider's quotes. A continuous gold-futures series, a gold ETF, and a spot XAU/USD stream have different market structures and costs. The application rejects instrument substitution rather than using an unlabeled proxy.

The chosen frequency is 15 minutes. OANDA defines M15 as 15-minute candles and its candle timestamp as the start time. The API distinguishes midpoint, bid and ask candles, and supplies a completion flag. Its volume field counts price observations during the candle, not exchange-cleared ounces. These definitions directly determine the parser and price-side accounting. [S1]

## 2. Separate near-term price information from slower economic context

The price model uses one-, four-, sixteen-, and ninety-six-bar returns, rolling dispersion, normalized true range, price location, moving-average deviations, calendar encodings, and observed or explicitly modeled spread. These are candidate summaries of momentum, reversal, volatility, and liquidity; their predictive value is measured rather than asserted.

The World Gold Council groups gold drivers into economic expansion, risk/uncertainty, opportunity costs from rates and currencies, and momentum/trends. Its attribution tool also emphasizes that relationships can change through time. This motivates optional dollar, yield and risk inputs and a state-dependent model; it does not supply fixed coefficients for an M15 trading rule. Its monthly/weekly attribution analysis is not evidence of 15-minute predictive power. [S2]

FRED identifies DFII10 as a daily 10-year inflation-indexed Treasury yield and DTWEXBGS as a daily broad dollar index. However, the Federal Reserve's H.10 daily exchange-rate observations are published through a weekly release; ALFRED explicitly explains this delay. Consequently, observation date and availability date are not interchangeable. The macro loader requires both and resolves revisions without allowing future releases into earlier bars. [S3–S4]

Forward filling a released value is an as-of representation of known information, not a newly observed intraday macro value. The associated age feature exposes that distinction. The system performs no backward filling and does not manufacture missing macro data.

## 3. The exact prediction experiment

At the close of bar t, all features come from that completed candle and earlier information. The forecast target is next-open to following-open return, in basis points. This makes the action delay explicit and prevents filling at a close already used in the features.

The integrated experiment is one 15-minute holding interval. The standalone target/evaluation functions support other horizons, but the historical accounting function explicitly rejects them because overlapping holdings require a separately specified portfolio ledger.

Features and targets are aligned by timestamp. A label is excluded if any interval from the decision bar through its exit is non-contiguous. Unknown labels at the end remain unknown. No synthetic price filling is used to repair weekend/session gaps.

## 4. Model design and ablations

The default set includes a zero-return baseline, regularized linear regression, a small feedforward network, a joint linear/neural network, a smooth-transition neural model, and linear/nonlinear factor models. Each owns its training-only transformations and returns predictions in bps. A fixed trimmed ensemble combines the declared nonlinear candidates; the test set is never used to choose which models enter that ensemble.

This permits direct ablations: does nonlinear correction help the linear model; does state dependence improve on a single response; do compressed factors outperform raw features; and does combining models stabilize errors? The answer can be no. The report retains all comparisons.

Logistic direction probabilities and expected absolute returns serve distinct tasks. The expected-absolute-return model uses a transformed target and a training-residual correction. It does not claim to estimate a guaranteed loss bound. The smooth transition coefficient similarly is a blending weight, not a crisis probability.

## 5. Evaluation and selection discipline

Training windows precede disjoint test blocks. A boundary embargo removes at least horizon+1 candidate rows, and training labels must have ended before the first test decision. Scaling, factor extraction and neural fitting happen inside the fold. The latest snapshot also purges recent observable training candidates.

The report includes RMSE, MAE, directional summaries, probability scores against training prevalence, convergence metadata, paired forecast-loss comparisons with autocorrelation adjustment, and a moving-block bootstrap interval. The tests are approximate diagnostics; short histories, changing distributions, repeated research choices and rolling-model dependence limit the strength of inference.

This project supplies one declared configuration. It does not run an unconstrained search across dozens of thresholds and then call the best historical outcome a strategy. If the user changes the design after inspecting results, that history becomes development evidence and a later, untouched period is needed for a final assessment. An independent forward log is separate from the historical report.

## 6. Why costs matter at M15

The historical simulator uses the quote side that a position would cross: ask-to-bid for a positive exposure, bid-to-ask for a negative exposure. Adverse slippage applies at both entry and exit. Without quotes, a stated spread assumption is used. Eligibility uses the spread observed at decision time, not the future spread at the hypothetical fill.

Each accepted one-bar position is charged as a full round trip. This deliberately avoids assuming frictionless continuation across consecutive positions. Costs are stressed at 1.0×, 1.5× and 2.0×. Any attractive synthetic or historical result that disappears under plausible costs is weak evidence for further development.

The experiment excludes missing-interval and UTC-date-crossing holdings. It does not model financing, broker-specific rollover, intrabar stop execution, partial fills, queue priority, rejected orders, or latency. Excluding midnight does not prove that every broker rollover condition has been modeled. These assumptions are visible in the report.

## 7. Calendar and data-quality gates

The event input is sourced calendar data supplied by the user. Official examples of sources are the Federal Reserve's FOMC calendar and the BLS release calendar. The application does not infer surprise values from subsequently revised releases and does not invent current event timestamps. [S5–S6]

Events affect any holding interval that touches the configured blackout window. A coverage declaration must span the holding interval plus both blackout margins, cite its source, and have a recent verification time. It remains user-declared coverage, not independent confirmation of completeness. Unscheduled news is unmodeled.

The latest snapshot withholds a directional research classification when data are stale, features are missing or far outside the training distribution, fitting has not converged, the expected move is too small relative to modeled costs, models disagree, event coverage is missing, or the stated historical evidence checks fail. Even when the gates pass the state is RESEARCH_ONLY. It cannot authorize an order.

## 8. Data access and what was actually verified

OANDA documents separate practice and live-account REST hosts. Both require authentication. The adapter implements only GET candles; a host choice cannot activate execution. Its current pricing documentation presents an account-scoped endpoint, while OANDA's OpenAPI also documents an instrument endpoint. The adapter supports the account form when an account ID is supplied. [S7–S8]

No account credentials or verified real M15 history were available during preparation. Therefore no authenticated provider call, real-price forecast, real historical performance claim, or ongoing service is presented. The end-to-end examples use clearly labeled generated observations, and mocked provider responses test protocol handling. This is a usable implementation with an explicit remaining data-validation step.

## Sources

- **S1:** [OANDA Instrument Definitions](https://developer.oanda.com/rest-live-v20/instrument-df/): M15, timestamp, bid/ask/mid, volume and completion definitions.
- **S2:** [World Gold Council Gold Return Attribution Model](https://www.gold.org/goldhub/tools/gold-return-attribution-model): driver groups, monthly/weekly attribution and changing relationships.
- **S3:** [FRED DFII10 and DTWEXBGS](https://fred.stlouisfed.org/graph/?id=DFII10%2CDTWEXBGS): series definitions and units.
- **S4:** [ALFRED daily exchange-rate release notes](https://alfred.stlouisfed.org/category?cid=94&ob=pv&od=desc&t=broad): daily observations published through the weekly H.10 release.
- **S5:** [Federal Reserve FOMC calendar](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm).
- **S6:** [Bureau of Labor Statistics release calendar](https://www.bls.gov/schedule/news_release/).
- **S7:** [OANDA Development Guide](https://developer.oanda.com/rest-live-v20/development-guide/): authenticated practice/live REST hosts.
- **S8:** [OANDA Pricing Endpoints](https://developer.oanda.com/rest-live-v20/pricing-ep/) and [OANDA official instrument OpenAPI](https://github.com/oanda/v20-openapi/blob/master/yaml/separate/v20_instrument.yaml).
- **Book:** McNelis (2005), chapters 2–5 and 9; detailed mapping in BOOK_MAPPING.md.

**Disclaimer:** For informational and research purposes only. This is not financial advice. Market data may be delayed or inaccurate; verify material information with primary sources.
