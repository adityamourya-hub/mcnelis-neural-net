"""Chronological research evaluation, with observable-label purging.

These functions compare *forecasts*. They do not infer executable returns or
select the best held-out model for a trading rule. All ensemble members are fixed
before walking forward. Statistical tests are descriptive historical diagnostics.
"""

from __future__ import annotations

import importlib
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def _load_model_module():
    return importlib.import_module(".models", package=__package__)


def _utc_index(index: pd.Index, label: str) -> pd.DatetimeIndex:
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError(f"{label} must have a timezone-aware DatetimeIndex")
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError(f"{label} timestamps must be unique and increasing")
    return index.tz_convert("UTC")


def _positive_integer(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or int(value) != value or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _timestamp_series(values: pd.Series, label: str) -> pd.Series:
    """Reject ambiguous naive timestamps; NaT is allowed for unknown labels."""
    for value in values.dropna():
        if pd.Timestamp(value).tzinfo is None:
            raise ValueError(f"{label} must contain explicit timezones")
    return pd.to_datetime(values, utc=True, errors="coerce")


def walk_forward(
    X: pd.DataFrame,
    targets: pd.DataFrame,
    model_names,
    min_train: int = 600,
    train_window: int = 1600,
    test_size: int = 240,
    gap: int = 2,
    horizon: int = 1,
    seed: int = 17,
    max_iter: int = 120,
    bar_minutes: int = 15,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit on past labels and predict disjoint, fixed chronological blocks.

    A row indexed by t describes the bar opened at t, observable at t plus one
    bar. Training labels must have exited by the first test decision time. In
    addition, at least horizon+1 *eligible candidate rows* are removed immediately
    before every test block. Scaling is owned by each estimator and fitted only
    on that fold's training matrix. No held-out winner selection takes place.

    A model is frozen throughout its test block; it is refitted at the next
    block, not after each forecast. Incomplete features and unknown label tails
    are excluded and counted, never imputed using subsequent observations.
    """
    min_train = _positive_integer(min_train, "min_train", 2)
    train_window = _positive_integer(train_window, "train_window", 2)
    test_size = _positive_integer(test_size, "test_size")
    gap = _positive_integer(gap, "gap", 0)
    horizon = _positive_integer(horizon, "horizon")
    bar_minutes = _positive_integer(bar_minutes, "bar_minutes")
    if train_window < min_train:
        raise ValueError("train_window must be at least min_train")
    names = list(model_names)
    if not names or len(names) != len(set(names)):
        raise ValueError("model_names must be a nonempty list of unique names")
    if not all(isinstance(name, str) and name for name in names):
        raise ValueError("model_names must contain nonempty strings")
    if X.shape[1] == 0 or X.columns.has_duplicates:
        raise ValueError("X must contain uniquely named feature columns")
    required = {"target_return_bps", "entry_time", "exit_time"}
    if not required.issubset(targets.columns):
        raise ValueError(f"targets must include {sorted(required)}")

    features = X.copy()
    labels = targets.copy()
    features.index = _utc_index(features.index, "X")
    labels.index = _utc_index(labels.index, "targets")
    common = features.index.intersection(labels.index).sort_values()
    features = features.loc[common].astype(float)
    labels = labels.loc[common]
    y = pd.to_numeric(labels["target_return_bps"], errors="coerce")
    entry = _timestamp_series(labels["entry_time"], "entry_time")
    exits = _timestamp_series(labels["exit_time"], "exit_time")
    decision_times = pd.Series(
        common + pd.Timedelta(minutes=bar_minutes), index=common
    )
    complete_features = pd.Series(
        np.isfinite(features.to_numpy()).all(axis=1), index=common
    )
    valid_timing = entry.notna() & exits.notna()
    valid_timing &= entry.ge(decision_times) & exits.gt(entry)
    known = pd.Series(np.isfinite(y.to_numpy(dtype=float)), index=common)
    valid = complete_features & known & valid_timing
    features = features.loc[valid]
    y = y.loc[valid].astype(float)
    exits = exits.loc[valid]
    entry = entry.loc[valid]

    # This is a declared rule, not a ranking derived from evaluation outcomes.
    members = [name for name in names if name not in {"zero", "ridge"}]
    if not members:
        members = ["ridge"] if "ridge" in names else names.copy()
    purge = max(gap, horizon + 1)
    models = _load_model_module()
    folds: list[dict[str, Any]] = []
    pieces: list[pd.DataFrame] = []
    skipped_folds: list[dict[str, Any]] = []

    for start in range(min_train + purge, len(features), test_size):
        test_index = features.index[start : start + test_size]
        first_decision = test_index[0] + pd.Timedelta(minutes=bar_minutes)
        candidates = features.index[: start - purge]
        observed = exits.loc[candidates].le(first_decision)
        train_index = candidates[observed.to_numpy()][-train_window:]
        if len(train_index) < min_train:
            skipped_folds.append(
                {
                    "test_start": test_index[0].isoformat(),
                    "reason": "insufficient_observed_training_labels",
                    "available_train_rows": int(len(train_index)),
                }
            )
            continue
        x_train = features.loc[train_index].to_numpy(dtype=float)
        y_train = y.loc[train_index].to_numpy(dtype=float)
        x_test = features.loc[test_index].to_numpy(dtype=float)
        fold_id = len(folds)
        frame = pd.DataFrame(index=test_index)
        frame.index.name = "timestamp"
        frame["actual_bps"] = y.loc[test_index].to_numpy()
        convergence = {}
        for name in names:
            estimator = models.make_regressor(name, seed=seed, max_iter=max_iter)
            estimator.fit(x_train, y_train)
            prediction = np.asarray(estimator.predict(x_test), dtype=float).reshape(-1)
            if len(prediction) != len(frame) or not np.isfinite(prediction).all():
                raise ValueError(f"{name} returned invalid held-out forecasts")
            frame[f"pred_{name}"] = prediction
            convergence[name] = {
                "converged": bool(getattr(estimator, "converged_", True)),
                "warnings": [str(w) for w in getattr(estimator, "convergence_warnings_", [])],
            }
        fixed_predictions = np.vstack([frame[f"pred_{name}"] for name in members])
        ensemble = np.asarray(models.trimmed_mean(fixed_predictions), dtype=float)
        if ensemble.shape != (len(frame),) or not np.isfinite(ensemble).all():
            raise ValueError("The fixed ensemble returned invalid forecasts")
        frame["pred_ensemble"] = ensemble

        classifier = models.fit_direction_classifier(x_train, y_train, seed=seed)
        probabilities = np.asarray(classifier.predict_proba(x_test), dtype=float)
        if probabilities.shape != (len(frame), 2):
            raise ValueError("Direction classifier must return two [down, up] columns")
        if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError("Direction classifier returned invalid probabilities")
        frame["p_up"] = probabilities[:, 1]
        # A causal prevalence baseline, rather than the eventual test majority.
        frame["baseline_p_up"] = float(np.mean(y_train > 0))
        volatility = models.fit_volatility_model(x_train, np.abs(y_train), seed=seed)
        abs_prediction = np.asarray(volatility.predict(x_test), dtype=float).reshape(-1)
        if len(abs_prediction) != len(frame) or not np.isfinite(abs_prediction).all():
            raise ValueError("Absolute-return model returned invalid forecasts")
        if np.any(abs_prediction < 0):
            raise ValueError("Absolute-return forecasts must be nonnegative")
        frame["abs_forecast_bps"] = abs_prediction
        frame["fold"] = fold_id
        pieces.append(frame)
        folds.append(
            {
                "fold": fold_id,
                "train_count": int(len(train_index)),
                "test_count": int(len(test_index)),
                "train_indices": features.index.get_indexer(train_index).tolist(),
                "test_indices": list(range(start, start + len(test_index))),
                "train_start": train_index[0].isoformat(),
                "train_end": train_index[-1].isoformat(),
                "test_start": test_index[0].isoformat(),
                "test_end": test_index[-1].isoformat(),
                "first_test_decision_time": first_decision.isoformat(),
                "max_train_label_exit": exits.loc[train_index].max().isoformat(),
                "purged_candidate_rows": purge,
                "unobserved_label_rows_removed": int((~observed).sum()),
                "train_feature_mean": dict(zip(features.columns, x_train.mean(axis=0).tolist())),
                "train_feature_std": dict(zip(features.columns, x_train.std(axis=0).tolist())),
                "train_target_mean_bps": float(y_train.mean()),
                "train_target_std_bps": float(y_train.std()),
                "train_up_fraction": float(np.mean(y_train > 0)),
                "model_convergence": convergence,
                "auxiliary_convergence": {
                    "direction": {
                        "converged": bool(getattr(classifier, "converged_", True)),
                        "warnings": [str(w) for w in getattr(classifier, "convergence_warnings_", [])],
                    },
                    "absolute_return": {
                        "converged": bool(getattr(volatility, "converged_", True)),
                        "warnings": [str(w) for w in getattr(volatility, "convergence_warnings_", [])],
                    },
                },
            }
        )
    columns = (
        ["actual_bps"] + [f"pred_{name}" for name in names]
        + ["pred_ensemble", "p_up", "baseline_p_up", "abs_forecast_bps", "fold"]
    )
    if pieces:
        predictions = pd.concat(pieces).sort_index()
    else:
        predictions = pd.DataFrame(
            columns=columns, index=pd.DatetimeIndex([], tz="UTC", name="timestamp")
        )
    predictions.attrs["horizon"] = horizon
    predictions.attrs["bar_minutes"] = bar_minutes
    predictions.attrs["ensemble_members"] = members
    metadata = {
        "eligible_rows": int(len(features)),
        "common_rows": int(len(common)),
        "rows_excluded_incomplete_features": int((~complete_features).sum()),
        "rows_excluded_unknown_target": int((~known).sum()),
        "rows_excluded_invalid_label_timing": int((~valid_timing).sum()),
        "n_predictions": int(len(predictions)),
        "horizon": horizon,
        "bar_minutes": bar_minutes,
        "fold_index_reference": "zero-based positions in complete-feature, known-target chronological rows",
        "purged_candidate_rows": purge,
        "ensemble_members": members,
        "ensemble_rule": "predeclared non-zero/non-ridge candidates; trimmed mean; no test selection",
        "models": names,
        "folds": folds,
        "skipped_folds": skipped_folds,
        "assumptions": [
            "Bar-open timestamps; decisions use a completed bar at timestamp + bar_minutes.",
            "Training labels must exit no later than the first decision in a test block.",
            "All transformations and auxiliary models are fitted on that fold's training rows.",
            "Models remain frozen within each disjoint test block.",
            "Direction probabilities are model outputs, not asserted calibrated probabilities.",
        ],
    }
    return predictions, metadata


def _ljung_box(values: np.ndarray, max_lags: int = 10) -> dict[str, Any]:
    n = len(values)
    lags = min(max_lags, max(0, n // 5), n - 2)
    if lags < 1:
        return {"status": "insufficient_data", "lags": 0, "statistic": None, "p_value": None}
    centered = values - values.mean()
    denominator = float(centered @ centered)
    if denominator <= np.finfo(float).eps:
        return {"status": "constant_series", "lags": lags, "statistic": None, "p_value": None}
    correlations = [float(centered[k:] @ centered[:-k]) / denominator for k in range(1, lags + 1)]
    statistic = n * (n + 2) * sum(rho * rho / (n - k) for k, rho in enumerate(correlations, 1))
    return {
        "status": "ok", "lags": lags, "statistic": float(statistic),
        "p_value": float(stats.chi2.sf(statistic, lags)),
        "interpretation": "Descriptive residual autocorrelation test; fold estimation is not adjusted in degrees of freedom.",
    }


def _paired_comparison(
    actual: np.ndarray, candidate: np.ndarray, benchmark: np.ndarray,
    horizon: int = 1, seed: int = 17, bootstrap_draws: int = 400,
) -> dict[str, Any]:
    differences = (actual - candidate) ** 2 - (actual - benchmark) ** 2
    n = len(differences)
    result: dict[str, Any] = {
        "candidate": "ensemble", "benchmark": "ridge", "n": n,
        "loss": "squared forecast error in bps squared",
        "mean_loss_difference": float(differences.mean()) if n else None,
        "loss_difference_mean": float(differences.mean()) if n else None,
        "bootstrap_ci_95": None,
        "hac_pvalue": None,
        "negative_favors": "ensemble",
        "null": "Equal expected squared forecast loss",
        "assumptions": [
            "HAC normal approximation requires a sufficiently long, weakly dependent loss-difference series.",
            "Bandwidth and block length are heuristics, not evidence that dependence has vanished.",
            "Regime changes, fitted/nested models, repeated comparisons and research selection can invalidate nominal significance.",
            "The bootstrap interval describes this historical paired-loss sequence; it is not a future-profit interval.",
        ],
    }
    if n < 20:
        result["hac"] = {"status": "insufficient_data", "statistic": None, "p_value": None}
        result["block_bootstrap"] = {"status": "insufficient_data", "interval_95": None}
        return result
    lags = min(n - 2, max(horizon - 1, int(math.floor(4 * (n / 100.0) ** (2 / 9)))))
    centered = differences - differences.mean()
    long_run_variance = float(centered @ centered / n)
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        covariance = float(centered[lag:] @ centered[:-lag] / n)
        long_run_variance += 2.0 * weight * covariance
    if long_run_variance > np.finfo(float).eps:
        se = math.sqrt(long_run_variance / n)
        statistic = float(differences.mean() / se)
        hac = {
            "status": "ok", "statistic": statistic,
            "p_value": float(2 * stats.norm.sf(abs(statistic))),
            "standard_error": se,
        }
    else:
        hac = {
            "status": "degenerate_loss_difference", "statistic": None,
            "p_value": None, "standard_error": None,
        }
    hac.update({"method": "Newey-West Bartlett HAC, two-sided normal approximation", "lags": lags})
    result["hac"] = hac
    result["hac_pvalue"] = hac["p_value"]
    block_length = min(max(2, int(round(n ** (1 / 3))), horizon), max(2, n // 4))
    blocks = int(math.ceil(n / block_length))
    rng = np.random.default_rng(seed)
    means = np.empty(bootstrap_draws)
    offsets = np.arange(block_length)
    for i in range(bootstrap_draws):
        starts = rng.integers(0, n, size=blocks)
        indices = ((starts[:, None] + offsets) % n).ravel()[:n]
        means[i] = differences[indices].mean()
    result["block_bootstrap"] = {
        "status": "ok", "method": "circular moving-block percentile bootstrap",
        "block_length_rows": block_length, "resamples": bootstrap_draws,
        "seed": seed, "interval_95": np.quantile(means, [0.025, 0.975]).tolist(),
    }
    result["bootstrap_ci_95"] = result["block_bootstrap"]["interval_95"]
    return result


def summarize_predictions(predictions: pd.DataFrame) -> dict[str, Any]:
    """Produce JSON-compatible forecast diagnostics; no alpha claim is made."""
    if "actual_bps" not in predictions:
        raise ValueError("predictions must contain actual_bps")
    summary: dict[str, Any] = {
        "n_predictions": int(len(predictions)), "models": {},
        "probability_metrics": {},
        "stationarity_test": {
            "status": "not_computed", "reason": "No ADF test is implemented; no stationarity conclusion is inferred."
        },
        "interpretation": "Forecast diagnostics on held-out historical blocks; predictive significance does not establish tradable alpha.",
    }
    actual_all = pd.to_numeric(predictions["actual_bps"], errors="coerce").to_numpy(dtype=float)
    finite_actual = actual_all[np.isfinite(actual_all)]
    if len(finite_actual):
        up_fraction = float(np.mean(finite_actual > 0))
        summary["retrospective_majority_accuracy_reference"] = max(up_fraction, 1 - up_fraction)
        summary["majority_reference_note"] = "Test-set majority is descriptive only, not an available-at-decision strategy."
    for column in predictions.columns:
        if not column.startswith("pred_"):
            continue
        predicted = pd.to_numeric(predictions[column], errors="coerce").to_numpy(dtype=float)
        usable = np.isfinite(actual_all) & np.isfinite(predicted)
        actual, forecast = actual_all[usable], predicted[usable]
        if not len(actual):
            summary["models"][column[5:]] = {"n": 0}
            continue
        error = actual - forecast
        nonzero = actual != 0
        directional = float(np.mean(np.sign(actual[nonzero]) == np.sign(forecast[nonzero]))) if nonzero.any() else None
        correlation = None
        if len(actual) > 2 and actual.std() > 0 and forecast.std() > 0:
            correlation = float(np.corrcoef(actual, forecast)[0, 1])
        summary["models"][column[5:]] = {
            "n": int(len(actual)), "rmse_bps": float(np.sqrt(np.mean(error ** 2))),
            "mae_bps": float(np.mean(np.abs(error))), "mean_error_bps": float(error.mean()),
            "directional_accuracy_nonzero_actual": directional,
            "nonzero_prediction_fraction": float(np.mean(forecast != 0)),
            "prediction_actual_correlation": correlation,
        }
    for column in ("p_up", "baseline_p_up"):
        if column not in predictions:
            continue
        raw = pd.to_numeric(predictions[column], errors="coerce").to_numpy(dtype=float)
        usable = np.isfinite(actual_all) & np.isfinite(raw) & (raw >= 0) & (raw <= 1)
        truth, prob = (actual_all[usable] > 0).astype(float), raw[usable]
        if not len(truth):
            continue
        clipped = np.clip(prob, 1e-12, 1 - 1e-12)
        summary["probability_metrics"][column] = {
            "n": int(len(truth)), "brier": float(np.mean((truth - prob) ** 2)),
            "log_loss": float(-np.mean(truth * np.log(clipped) + (1 - truth) * np.log1p(-clipped))),
            "accuracy_at_0_5": float(np.mean((prob >= 0.5) == truth)),
            "note": "Scores assess historical model probabilities; calibration is not assumed.",
        }
    if "abs_forecast_bps" in predictions:
        absolute = pd.to_numeric(predictions["abs_forecast_bps"], errors="coerce").to_numpy(dtype=float)
        usable = np.isfinite(actual_all) & np.isfinite(absolute)
        if usable.any():
            summary["absolute_return_forecast"] = {
                "mae_bps": float(np.mean(np.abs(np.abs(actual_all[usable]) - absolute[usable]))),
                "note": "Expected absolute return proxy, not annualized volatility.",
            }
    if {"pred_ensemble", "pred_ridge"}.issubset(predictions.columns):
        ens = pd.to_numeric(predictions["pred_ensemble"], errors="coerce").to_numpy(dtype=float)
        ridge = pd.to_numeric(predictions["pred_ridge"], errors="coerce").to_numpy(dtype=float)
        usable = np.isfinite(actual_all) & np.isfinite(ens) & np.isfinite(ridge)
        summary["ensemble_vs_ridge"] = _paired_comparison(
            actual_all[usable], ens[usable], ridge[usable],
            horizon=int(predictions.attrs.get("horizon", 1)),
        )
    if "pred_ensemble" in predictions:
        ens = pd.to_numeric(predictions["pred_ensemble"], errors="coerce").to_numpy(dtype=float)
        usable = np.isfinite(actual_all) & np.isfinite(ens)
        residuals = actual_all[usable] - ens[usable]
        if len(residuals):
            diagnostics: dict[str, Any] = {
                "n": int(len(residuals)), "mean_bps": float(residuals.mean()),
                "std_bps": float(residuals.std()),
                "ljung_box": _ljung_box(residuals),
                "squared_residual_ljung_box": _ljung_box(residuals ** 2),
                "note": "Residual tests are descriptive; testing many diagnostics increases false discoveries.",
            }
            if len(residuals) >= 8 and residuals.std() > 0:
                jb = stats.jarque_bera(residuals)
                diagnostics.update({
                    "skewness": float(stats.skew(residuals)),
                    "excess_kurtosis": float(stats.kurtosis(residuals)),
                    "jarque_bera": {"statistic": float(jb.statistic), "p_value": float(jb.pvalue)},
                })
            summary["residual_diagnostics"] = diagnostics
    return summary
