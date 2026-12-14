# Can historical data predict anything useful?

## The claim this project has to earn

This project has **no demonstrated predictive or trading edge in XAU/USD on 15-minute bars**. Its synthetic examples and software tests establish that the machinery runs and that selected implementation failures are checked. They cannot establish that genuine gold prices contain a useful signal.

The working hypothesis is that the chosen historical inputs may contain no exploitable information about the next return's direction. Neural networks, regime models, factor compression, and evolutionary search are candidate methods to test. Their sophistication is not evidence that the hypothesis is false.

McNelis explicitly states on printed page 10 (page 27 of the supplied PDF) that the book does not discuss intraday or real-time forecasting, or forecasting stock-market returns and changes in other asset prices or exchange rates. He suggests volatility forecasting as a potentially more rewarding application. This repository's M15 gold-return experiment is therefore a methodological extension requiring its own evidence.

## Direction and risk are different targets

Consider the following mathematical example. It is not an empirical model of gold:

$$
r_{t+1}=\sigma_t\varepsilon_{t+1},\qquad
\varepsilon_{t+1}\sim N(0,1).
$$

Suppose the next shock is independent of currently available information, while the positive scale $\sigma_t$ depends on past observations. Then:

$$
E[r_{t+1}\mid\mathcal F_t]=0,\quad
P(r_{t+1}>0\mid\mathcal F_t)=\tfrac12,\quad
\operatorname{Var}(r_{t+1}\mid\mathcal F_t)=\sigma_t^2.
$$

History can help forecast movement size in this example while providing no directional advantage. Estimating uncertainty may help assess exposure, but it does not by itself identify a profitable entry. Whether a volatility model adds useful information in this dataset still requires evaluation.

Engle's original work discusses the empirical combination of weak return predictability, clustered volatility, and extreme observations, and explains how historical forecast errors can inform conditional variance models. This supports testing risk forecasts as a distinct task; it does not validate this bot's M15 forecasts. [1]

## Why historical results can fail

1. **New information:** An independent future shock cannot be recovered from past prices. A model may estimate a distribution of outcomes or react to information after release.
2. **Changing relationships:** A relationship that existed can weaken when participants, policy, liquidity, or other conditions change. Recent training windows do not guarantee adaptation.
3. **Overfitting:** A flexible model can discover an accidental historical relationship. Searching many variants and reporting only the winner compounds this problem. Ordinary holdout practice can also be compromised when the holdout is repeatedly used for selection. [2]
4. **Economic insignificance:** An improvement in forecast error or sign accuracy may be smaller than applicable spread, slippage, financing, and execution costs.
5. **Price-level illusions:** A next-price forecast can look close to the observed price merely because the latest price is already a strong level benchmark. The relevant experiment here predicts returns and includes a zero-return baseline.

There is empirical evidence that published predictors can weaken: McLean and Pontiff studied 97 stock-return predictors and found lower portfolio returns outside the original samples and after publication. This is evidence from equities, not a measured decay rate for gold or proof that every signal disappears. [3]

## What additional information changes

News releases, rates, currency observations, spreads, and order-flow data may change the information set available to a model. They do not automatically supply an edge. Their publication times, revisions, feed latency, coverage, and costs matter. This bot supports optional timestamped macro inputs and event windows; it does not include a live news-understanding or order-book system.

The distinction is between information that was actually available when a forecast was made and information that appeared later. A historical download using revised values can otherwise appear to know the future.

## A falsifiable research procedure

Before looking at the evaluation period, record:

- The instrument, venue, timestamp convention, forecast horizon, target, and data-quality exclusions.
- The available inputs and their publication delays.
- The model families, training windows, preprocessing, selection process, and permitted tuning budget.
- Credible baselines: the included zero-return and ridge models, a probability prevalence baseline, and an appropriate simple volatility baseline for a separate volatility study.
- Forecast-scoring rules, uncertainty estimates, realistic cost assumptions, and the criterion for continuing or rejecting the experiment.

Evaluate chronologically. Keep all fitted transformations inside the training window. Purge label overlap. Report all declared models, failed fits, and cost stress cases. Record any subsequent model changes; a period used to choose a change becomes development evidence.

Then freeze the procedure and append prospective forecasts before their outcomes are known. Assess an adequately sized forward record across relevant conditions. There is no universal number of candles or weeks that proves an edge. Repeatedly changing the model after reviewing the same test outcomes destroys the intended independence of the assessment.

If the declared procedure does not improve on its baseline with adequate uncertainty and cost evidence, the proper result is **no demonstrated advantage for that procedure**. That result does not prove all use of history impossible. It does mean this project must not advertise a successful gold strategy.

The current historical position ledger is exploratory. Additional latest-snapshot qualification gates are documented separately; the ledger is not a deployed-strategy backtest incorporating every such gate. No independent forward trial is included.

## What the software can still contribute

The package can audit data timing, compare forecasts, estimate uncertainty, expose cost sensitivity, and preserve evidence about failed hypotheses. A well-supported conclusion that a proposed signal does not work is a valid research result.

The illustrative percentages in the earlier chat dashboard were mock interface values, not measured model accuracy or real gold forecasts. The sample files in this repository remain clearly labeled synthetic.

## Primary sources

1. Robert F. Engle, *Risk and Volatility: Econometric Models and Financial Practice*, Nobel Lecture, 2003. [Original lecture](https://www.nobelprize.org/uploads/2018/06/engle-lecture.pdf).
2. David H. Bailey, Jonathan M. Borwein, Marcos López de Prado, and Qiji Jim Zhu, *The Probability of Backtest Overfitting*. [University of California research repository](https://escholarship.org/uc/item/4w1110bb), [DOI](https://doi.org/10.21314/jcf.2016.322).
3. R. David McLean and Jeffrey Pontiff, *Does Academic Research Destroy Stock Return Predictability?*, The Journal of Finance 71(1), 2016. [American Finance Association abstract](https://afajof.org/issue/volume-71-issue-1/), [DOI](https://doi.org/10.1111/jofi.12365).
4. Paul D. McNelis, *Neural Networks in Finance: Gaining Predictive Edge in the Market*, 2005, printed p. 10. The book itself is not redistributed in this repository.

For informational and research purposes only. This is not financial advice.
