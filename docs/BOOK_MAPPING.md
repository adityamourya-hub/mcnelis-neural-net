# What was adapted from McNelis

Source: Paul D. McNelis, *Neural Networks in Finance: Gaining Predictive Edge in the Market*, Elsevier Academic Press, 2005. References are printed pages; add 17 for the page in the user-supplied PDF. No book pages, proprietary datasets, or original companion software are redistributed.

## Implemented in the main bot

| Book concept | Implementation | Interpretation |
| --- | --- | --- |
| Linear/ARX reference model, pp. 13–15 | Ridge on historical return, volatility, trend, calendar, and optional macro features | A regularized baseline, not an intentionally weak comparison |
| Feedforward networks, pp. 21–28 | Small tanh MLP with training-only input and target scaling | Nonlinear return regression |
| Jump connections, pp. 30–32 | Joint linear component plus nonlinear hidden layer | The nonlinear contribution must prove useful out of sample |
| Multiple outputs, pp. 36–38 | Separate return, sign-probability, and absolute-return tasks | The integrated holding horizon remains one M15 bar; this is not a single shared multi-output network |
| Smooth-transition neural regimes, pp. 38–40 | A linear component plus two sigmoid-gated nonlinear experts | The gate is a blending weight, not a calibrated probability of a crash |
| Linear and nonlinear components, pp. 41–46 | PCA/ridge and an actual reconstruction-trained autoencoder followed by ridge | Latent inputs are fitted on training data; their downstream return forecasts are evaluated separately |
| Logit/discrete choice, pp. 49–54 | Logistic direction classifier with single-class fallback | Sign classification; no borrower-default model is transferred to gold |
| Data preparation, pp. 59–65 | Returns, historical rolling statistics, calendar encodings, train-only scaling | No centered windows, backward filling, or forward-looking imputation |
| Thick modeling, pp. 77–78, 110 | Fixed trimmed ensemble across declared nonlinear/factor architectures | No cherry-picking based on the test set |
| Residual diagnostics, pp. 85–94 | Serial-correlation and residual distribution diagnostics | Failed tests are evidence to inspect, not proof of a specific economic cause |
| Recursive evaluation, pp. 94–103 | Purged rolling training and disjoint test blocks | Labels must have exited by the training cutoff |
| Forecast comparisons, pp. 96–102 | Paired squared-loss HAC comparison and moving-block bootstrap | Approximate inference; rolling fits, serial dependence and multiple trials limit interpretation |
| Input derivatives, pp. 104–108 | Finite-difference input sensitivities | Fitted-model responses, not causal policy effects |
| Artificial data, pp. 115–143 | Labeled synthetic regime/null/jump generators | Software and methodology tests, not actual gold observations |

## Implemented as optional research studies

| Book concept | Implemented study | Scope |
| --- | --- | --- |
| Radial-basis models, pp. 28–29 | `rbf_ridge` with training-fitted centers and ridge | Optional regressor, deliberately not silently added to default results |
| GARCH concepts, pp. 15–17 | Constrained Gaussian GARCH(1,1) likelihood fit | Separate volatility diagnostic; assumptions and convergence are reported |
| Evolutionary/local hybrids, pp. 65–77 | Bounded SciPy differential evolution followed by local refinement | A modern evolutionary adaptation, not an exact reproduction of the book's genetic operators; training-only experiment |

## Relevant ideas deliberately not claimed as implemented

- **Elman/recurrent networks and ridgelets:** the core is kept small and CPU-friendly; no unimplemented neural family is advertised as running.
- **Full ADF, BDS and Lee–White–Granger suite:** the package does not claim every diagnostic in chapter 4. Tests of stationarity or nonlinearity require correct implementations and interpretation; they are not invented when dependencies are absent.
- **Chapter 5 option inversion:** OHLC gold data do not contain option prices, strikes, expiries, rates, or contract conventions. An IV model would need those inputs and its own root-finder benchmark.
- **Chapter 6 corporate spreads and automobile production:** the experiment design transfers, but these targets are not gold forecasts.
- **Chapter 7 macro inflation forecasts:** optional macro observations inform features; this bot does not separately forecast an entire national inflation model.
- **Chapter 8 credit/bank risk:** classification methods transfer; default labels do not. A positive-return probability is not a probability of bank failure or credit default.
- **Chapter 9 exact volatility curves:** the book's interest-rate volatility panel is not bundled. Its described held-out reconstruction is not mislabeled as future prediction. The bot instead explicitly evaluates a future return target after training its factor reducer.
- **Arbitrage-free option surfaces, portfolio optimization, broker execution, order books and reinforcement learning:** these need separate specifications and evidence.

## Corrections carried into the design

The original book contains useful mixed results, including neural ties/losses. This project reports all declared models. The reported option RMSE change on p. 142 is about 71.3%, not the adjacent prose's more-than-80% claim. The bank table on p. 207 contains an inconsistent weighted average. Neither historical claim is treated as a performance promise for gold.

The book's one-step and multi-step forecast ideas are implemented with explicit feature-availability and label-exit timestamps. Its bootstrap concepts are adapted to consecutive blocks for serial data. The general lesson is empirical comparison with a credible baseline, not a presumption that neural complexity must win.
