# Validation record

**Recorded:** 2026-12-14  
**Scope:** Offline software validation of the XAU/USD M15 research application. This record documents functional checks, not evidence of market profitability.

## Environment

| Component | Validated version |
| --- | --- |
| Platform | Linux x86_64 |
| Python | 3.12.16 |
| NumPy | 2.3.5 |
| pandas | 2.2.3 |
| SciPy | 1.17.0 |
| scikit-learn | 1.8.0 |
| threadpoolctl | 3.6.0 |

## Completed checks

- **Automated tests:** 54 standard-library `unittest` tests passed in 7.868 seconds. Checks cover data validation and timing, feature and label construction, estimator behavior, chronological evaluation, simulation accounting and gates, and integration behavior. Feed requests were mocked; passing feed tests does not establish authenticated provider access.
- **Synthetic end-to-end demonstration:** 1,800 generated bars yielded 1,696 usable labeled rows, 1,194 out-of-sample observations across five walk-forward folds, and 73 exploratory hypothetical positions. Every observation in this demonstration is synthetic.
- **CSV reproducibility:** A CLI rerun using the saved synthetic CSV exactly reproduced the in-memory model metrics after CSV loading was configured with `float_precision='round_trip'`.
- **Optional optimizer study:** The bounded experiment completed with budget 2. The GARCH routine was available and converged. This verifies that the experiment runs; it does not establish a global optimum or superior predictive performance.
- **Latest research snapshot:** The demonstration reported `SYNTHETIC_DEMO`. Convergence information and the applicable coverage, evidence, and staleness qualification gates remained visible. Synthetic output was not presented as a current gold-market inference.

## Interpretation of the simulation

The historical ledger is an **exploratory hypothetical simulation**. Its eligibility rules, price-side accounting, estimated costs, event mask, exposure normalization, and causal drawdown halt are assessed separately from the additional qualification gates applied to the latest research snapshot.

The 73 synthetic positions therefore do not constitute a backtest of a validated deployed strategy incorporating every latest-snapshot gate. They are not actual trades, and they provide no evidence of an investable edge. Out-of-sample model scores describe held-out portions of the generated dataset; they are not an independent live forward trial.

## Not verified

- Performance on genuine broker-sourced gold prices.
- Authenticated OANDA access, instrument availability, or execution-quality quotes for a particular account or jurisdiction.
- Live execution or order placement; this application has no order-execution capability.
- Installation or operation on a Mac. The environment validated here was Linux x86_64.
- Forecast-probability calibration, future returns, or robustness to unmodeled financing, latency, liquidity, and operational conditions.

The HTML report was generated successfully. Browser visual and interaction checks could not run because the environment's Chromium launcher had no installed browser binary. Those checks remain unverified; the automated accounting and report-data checks above are separate.

## Version 1.0.0 release checks

The release adds independent checks for the installed wheel, the C++17 simulator, and the Docker image. The wheel smoke test runs from an empty directory and exercises the synthetic research report, fixture-based quote recording, spread reporting, and simulated fills. It also verifies that the quote recorder rejects attempts to append to its own fixture input.

On Linux x86_64, 85 Python unit tests and the C++ CTest suite passed. The Docker demo completed with networking disabled at runtime and produced a synthetic research report on the host. The packaging workflow checks Python 3.11 through 3.14 and validates the wheel and source distribution metadata.
