"""CLI for repeatable gold research. All network operations are read-only."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import __version__
from .config import Config, demo_config, load_config
from .data import (event_blackout_mask, fetch_oanda_bars, load_bars, load_events,
                   load_macro, validate_bars)
from .features import build_features, build_targets
from .models import (fit_direction_classifier, fit_volatility_model, input_sensitivity,
                     make_regressor, trimmed_mean)
from .reporting import build_report, jsonable, write_json


def _now():
    return pd.Timestamp.now(tz="UTC")


def _is_synthetic(bars):
    if "SYNTHETIC" in str(bars.attrs.get("source", "")).upper():
        return True
    return "source" in bars and bars.source.astype(str).str.upper().str.contains("SYNTHETIC", regex=False).any()


REPORT_OUTPUTS = ("metrics.json", "latest_research.json", "predictions.csv", "simulation_ledger.csv",
                  "report.html", "config_used.json", "monitor_state.json", "forward_research_log.jsonl")


def protect_inputs(inputs, outputs):
    """Refuse resolved-path/symlink collisions before writing artifacts."""
    sources = {Path(p).resolve() for p in inputs if p is not None}
    destinations = {Path(p).resolve() for p in outputs}
    if sources & destinations:
        raise ValueError("An output path collides with an input file. Choose a separate output directory.")


def _protect_report_inputs(args, source=None):
    inputs = [source] + [getattr(args, field, None) for field in ("config", "macro", "events", "calendar_meta")]
    protect_inputs(inputs, [Path(args.out)/name for name in REPORT_OUTPUTS])


def prepare_dataset(bars, cfg, macro=None):
    bars = validate_bars(bars, cfg.bar_minutes, cfg.symbol)
    features = build_features(bars, cfg.bar_minutes, macro)
    notes = []
    if features.spread_bps.isna().all():
        features["spread_bps"] = cfg.spread_bps
        notes.append(f"No observed closing bid/ask spread. Explicit modeled spread: {cfg.spread_bps} bps.")
    elif features.spread_bps.isna().any():
        raise ValueError("Partially missing bid/ask spreads are not silently imputed.")
    empty = [c for c in features if features[c].isna().all()]
    if empty:
        raise ValueError("Entirely unavailable feature columns: " + ", ".join(empty))
    valid = features.replace([np.inf, -np.inf], np.nan).dropna()
    targets = build_targets(bars, cfg.horizon, cfg.bar_minutes)
    known = targets.target_return_bps.notna()
    usable = valid.index.intersection(targets.index[known])
    notes.append(f"{len(features)-len(valid)} rows excluded from modeling for warm-up or unavailable features.")
    notes.append(f"{int((~known).sum())} target rows unavailable at the tail or invalid across a session/data gap.")
    return valid, targets, usable, notes


def calendar_coverage(path, decision_time, cfg, now=None):
    """A user-supplied coverage declaration is necessary, not independently verified."""
    if path is None:
        return False, "No calendar coverage declaration supplied."
    try:
        obj = json.loads(Path(path).read_text())
        values = {k: pd.Timestamp(obj[k]) for k in ("coverage_start", "coverage_end", "verified_at")}
        if any(v.tzinfo is None for v in values.values()):
            raise ValueError("Coverage timestamps require explicit timezone offsets.")
        values = {k: v.tz_convert("UTC") for k, v in values.items()}
        current = _now() if now is None else pd.Timestamp(now)
        start = decision_time-pd.Timedelta(minutes=cfg.event_after_minutes)
        end = decision_time + pd.Timedelta(minutes=cfg.bar_minutes * cfg.horizon+cfg.event_before_minutes)
        if not str(obj.get("source", "")).strip():
            raise ValueError("Coverage declaration needs a source.")
        if values["verified_at"] > current or current-values["verified_at"] > pd.Timedelta(hours=24):
            return False, "Calendar coverage declaration is future-dated or older than 24 hours."
        ok = values["coverage_start"] <= start and values["coverage_end"] >= end
        return bool(ok), "User-declared calendar coverage; not independently verified." if ok else "Calendar declaration does not cover the holding interval and full blackout margins."
    except (ValueError, KeyError, OSError, TypeError) as exc:
        return False, f"Invalid calendar coverage declaration: {type(exc).__name__}."


def latest_research(bars, X, targets, cfg, events=None, calendar_meta=None, predictions=None, now=None, forecast_metrics=None):
    current = _now() if now is None else pd.Timestamp(now)
    if current.tzinfo is None:
        raise ValueError("now must carry a timezone.")
    current = current.tz_convert("UTC")
    last_bar = bars.index[-1]
    decision_time = last_bar + pd.Timedelta(minutes=cfg.bar_minutes)
    synthetic = bool(_is_synthetic(bars))
    result = {
        "status": "RESEARCH_ONLY", "research_bias": "withheld", "instrument": cfg.symbol,
        "timeframe": cfg.timeframe, "data_asof_utc": decision_time,
        "forecast_window_start_utc": decision_time,
        "forecast_window_end_utc": decision_time+pd.Timedelta(minutes=cfg.bar_minutes*cfg.horizon),
        "generated_at_utc": current, "forecast_horizon_minutes": cfg.bar_minutes * cfg.horizon,
        "timing": "Features through the latest completed bar; hypothetical next-open to following-open return.",
        "synthetic": synthetic, "reasons": [], "calibration": "Direction-probability calibration is not established.",
        "order_execution": False,
    }
    reasons = result["reasons"]
    if synthetic:
        reasons.append("SYNTHETIC_DATA_NO_MARKET_INFERENCE")
    age_minutes = (current-decision_time).total_seconds()/60
    result["data_age_minutes"] = age_minutes
    if age_minutes < 0:
        reasons.append("FUTURE_OR_INCOMPLETE_BAR")
    elif age_minutes > cfg.max_age_minutes:
        reasons.append("STALE_DATA_FOR_CURRENT_RESEARCH")
    if last_bar not in X.index:
        reasons.append("LATEST_FEATURES_UNAVAILABLE")
        result["status"] = "SYNTHETIC_DEMO" if synthetic else "DATA_BLOCKED"
        return result
    eligible = X.index.intersection(targets.index[targets.target_return_bps.notna()])
    eligible = eligible[targets.loc[eligible, "exit_time"].le(decision_time).to_numpy()]
    eligible = eligible[eligible < last_bar]
    purge = max(cfg.gap, cfg.horizon+1)
    eligible = eligible[:-purge] if len(eligible) > purge else eligible[:0]
    eligible = eligible[-cfg.train_window:]
    if len(eligible) < cfg.min_train:
        reasons.append("INSUFFICIENT_TRAINING_HISTORY")
        result["status"] = "INSUFFICIENT_HISTORY"
        return result
    train = X.loc[eligible]
    y = targets.loc[eligible, "target_return_bps"].to_numpy(float)
    latest_x = X.loc[[last_bar]].to_numpy(float)
    predictions_by_model = {}
    models = {}
    convergence = {}
    for name in cfg.model_names:
        model = make_regressor(name, cfg.seed, cfg.max_iter)
        model.fit(train.to_numpy(float), y)
        value = float(model.predict(latest_x)[0])
        if not np.isfinite(value):
            raise ValueError(f"Non-finite {name} prediction; research snapshot withheld.")
        predictions_by_model[name] = value
        convergence[name] = {"converged": getattr(model, "converged_", None),
                             "warnings": getattr(model, "convergence_warnings_", [])}
        models[name] = model
    members = [name for name in cfg.model_names if name not in {"zero", "ridge"}]
    if any(convergence[n]["converged"] is False for n in members):
        reasons.append("ONE_OR_MORE_ENSEMBLE_FITS_DID_NOT_CONVERGE")
    candidate_values = np.array([predictions_by_model[n] for n in members], float)
    estimate = float(trimmed_mean(candidate_values[:, None])[0])
    direction = fit_direction_classifier(train.to_numpy(float), y, cfg.seed)
    p_up = float(direction.predict_proba(latest_x)[0, 1])
    vol = fit_volatility_model(train.to_numpy(float), np.abs(y), cfg.seed)
    abs_estimate = max(float(vol.predict(latest_x)[0]), 0.0)
    means = train.mean().to_numpy(float)
    std = train.std(ddof=0).to_numpy(float)
    z = np.abs((latest_x[0] - means)/np.maximum(std, 1e-8))
    # Features constant in training cannot safely absorb a large new change.
    z[std < 1e-8] = np.where(np.abs(latest_x[0][std < 1e-8]-means[std < 1e-8]) > 1e-6, 1e9, 0)
    max_z = float(np.max(z))
    if max_z > cfg.max_feature_zscore:
        reasons.append("FEATURE_DISTRIBUTION_SHIFT")
    spread = float(X.loc[last_bar, "spread_bps"])
    estimated_cost = spread + 2 * cfg.slippage_bps
    if abs(estimate) <= estimated_cost + cfg.edge_buffer_bps:
        reasons.append("ESTIMATED_MOVE_DOES_NOT_EXCEED_MODELED_COST_BUFFER")
    probability_agrees = (estimate > 0 and p_up >= cfg.probability_threshold) or (estimate < 0 and p_up <= 1-cfg.probability_threshold)
    if not probability_agrees:
        reasons.append("DIRECTION_MODELS_DO_NOT_AGREE_AT_CONFIGURED_THRESHOLD")
    event_mask = event_blackout_mask(pd.DatetimeIndex([last_bar]), events, cfg.bar_minutes,
                                    cfg.event_before_minutes, cfg.event_after_minutes)
    if bool(event_mask.iloc[0]):
        reasons.append("ECONOMIC_EVENT_WINDOW")
    covered, coverage_note = calendar_coverage(calendar_meta, decision_time, cfg, current)
    if cfg.require_events_for_latest and (events is None or not covered):
        reasons.append("EVENT_CALENDAR_COVERAGE_UNVERIFIED")
    evidence = {"independent_forward_trial": False, "out_of_sample_rows": 0}
    if predictions is not None and len(predictions):
        evidence["out_of_sample_rows"] = len(predictions)
        if {"actual_bps", "pred_ensemble", "pred_ridge"} <= set(predictions):
            actual = predictions.actual_bps.to_numpy(float)
            ensemble_mse = float(np.mean((predictions.pred_ensemble.to_numpy(float)-actual)**2))
            ridge_mse = float(np.mean((predictions.pred_ridge.to_numpy(float)-actual)**2))
            evidence.update(ensemble_rmse_bps=float(np.sqrt(ensemble_mse)), ridge_rmse_bps=float(np.sqrt(ridge_mse)),
                            ensemble_lower_rmse=bool(ensemble_mse < ridge_mse))
            if ensemble_mse >= ridge_mse:
                reasons.append("ENSEMBLE_HAS_NOT_BEATEN_RIDGE_ON_THIS_HISTORY")
    if evidence["out_of_sample_rows"] < cfg.min_oos_observations:
        reasons.append("INSUFFICIENT_OUT_OF_SAMPLE_HISTORY")
    if forecast_metrics is not None:
        comparison = forecast_metrics.get("ensemble_vs_ridge", {})
        ci = comparison.get("bootstrap_ci_95")
        evidence["paired_loss_difference_ci_95"] = ci
        if ci is None or len(ci) != 2 or ci[1] is None or ci[1] >= 0:
            reasons.append("ENSEMBLE_ADVANTAGE_NOT_ESTABLISHED_BY_BLOCK_BOOTSTRAP")
    if not synthetic and not reasons:
        result["research_bias"] = "upward" if estimate > 0 else "downward" if estimate < 0 else "inconclusive"
    result.update(
        status="SYNTHETIC_DEMO" if synthetic else "RESEARCH_BLOCKED" if reasons else "RESEARCH_ONLY",
        predicted_return_bps=estimate, p_up_uncalibrated=p_up, expected_abs_return_bps=abs_estimate,
        ensemble_disagreement_bps=float(np.std(candidate_values, ddof=0)), ensemble_members=members,
        model_predictions_bps=predictions_by_model, estimated_round_trip_cost_bps=estimated_cost,
        calendar_coverage_note=coverage_note, feature_max_zscore=max_z,
        training_rows=len(train), training_start=train.index[0], training_end=train.index[-1],
        latest_fit_purged_observable_rows=purge,
        latest_training_label_exit=targets.loc[eligible, "exit_time"].max(),
        sensitivity=input_sensitivity(models["ridge"], latest_x, list(train.columns)),
        sensitivity_model="ridge baseline", convergence=convergence, evidence=evidence,
    )
    return result


def _cost_stressed_bars(bars, factor):
    copy = bars.copy()
    for side in ("open", "close"):
        if {f"bid_{side}", f"ask_{side}"} <= set(copy):
            mid = (copy[f"bid_{side}"] + copy[f"ask_{side}"])/2
            half = (copy[f"ask_{side}"] - copy[f"bid_{side}"])*factor/2
            copy[f"bid_{side}"] = mid-half
            copy[f"ask_{side}"] = mid+half
    return copy


def run_research(bars, cfg, out_dir, macro=None, events=None, calendar_meta=None, source_file=None):
    from .evaluation import summarize_predictions, walk_forward
    from .simulation import simulate
    out = Path(out_dir)
    protect_inputs([source_file, calendar_meta], [out/p for p in REPORT_OUTPUTS])
    bars = validate_bars(bars, cfg.bar_minutes, cfg.symbol)
    if len(bars) == 0:
        raise ValueError("No complete bars.")
    if not _is_synthetic(bars) and bars.index[-1]+pd.Timedelta(minutes=cfg.bar_minutes) > _now():
        raise ValueError("Input includes a future or not-yet-completed candle; remove it or mark it incomplete.")
    X, targets, usable, notes = prepare_dataset(bars, cfg, macro)
    if len(usable) < cfg.min_train+cfg.gap+10:
        raise ValueError(f"Only {len(usable)} usable labeled bars; need at least {cfg.min_train+cfg.gap+10}. Supply more M15 history.")
    print(f"Evaluating {len(cfg.model_names)} declared models on {len(usable)} labeled M15 observations...", flush=True)
    with threadpool_limits(limits=1):
        predictions, metadata = walk_forward(
            X, targets, cfg.model_names, min_train=cfg.min_train, train_window=cfg.train_window,
            test_size=cfg.test_size, gap=cfg.gap, horizon=cfg.horizon, seed=cfg.seed,
            max_iter=cfg.max_iter, bar_minutes=cfg.bar_minutes)
        metrics = summarize_predictions(predictions)
        event_mask = None if events is None else event_blackout_mask(
            bars.index, events, cfg.bar_minutes, cfg.event_before_minutes, cfg.event_after_minutes)
        sim_args = dict(events_mask=event_mask, spread_bps=cfg.spread_bps, slippage_bps=cfg.slippage_bps,
                        edge_buffer_bps=cfg.edge_buffer_bps, probability_threshold=cfg.probability_threshold,
                        max_exposure=cfg.max_exposure, drawdown_halt=cfg.drawdown_halt,
                        vol_floor_bps=cfg.vol_floor_bps, target_abs_bps=cfg.target_abs_bps,
                        horizon=cfg.horizon, bar_minutes=cfg.bar_minutes)
        ledger, sim_metrics = simulate(bars, predictions, **sim_args)
        stress = []
        for multiplier in (1.0, 1.5, 2.0):
            args = {**sim_args, "spread_bps": cfg.spread_bps*multiplier, "slippage_bps": cfg.slippage_bps*multiplier}
            _, result = simulate(_cost_stressed_bars(bars, multiplier), predictions, **args)
            stress.append({"cost_multiplier": multiplier, "n_trades": result.get("n_trades"),
                           "total_return": result.get("total_return"), "max_drawdown": result.get("max_drawdown")})
        latest = latest_research(bars, X, targets, cfg, events, calendar_meta, predictions, forecast_metrics=metrics)
    if events is None:
        notes.append("No event calendar supplied. Historical simulation has unknown event coverage, and latest research qualification is blocked by default.")
    else:
        notes.append("Event windows use only the supplied event file; completeness and unscheduled headlines are not established.")
    if macro is None:
        notes.append("Price-only model run. No dollar, yield, inflation or risk-series observations were supplied.")
    notes.extend(["No independent live forward trial has been run.",
                  "Costs, probability thresholds and exposure are research assumptions, not personalized capital-allocation advice.",
                  "A 15-minute next-open simulation omits intrabar path, latency, financing, rejected fills and broker-specific sessions."])
    serialized = bars.to_csv().encode()
    original_hash = hashlib.sha256(Path(source_file).read_bytes()).hexdigest() if source_file is not None else None
    payload = {
        "schema_version": 1, "config": cfg.to_dict(), "warnings": notes,
        "provenance": {"source": bars.attrs.get("source", "USER_SUPPLIED_UNVERIFIED"),
                       "synthetic": bool(_is_synthetic(bars)), "scenario": bars.attrs.get("scenario"),
                       "symbol": cfg.symbol, "timeframe": cfg.timeframe, "rows": len(bars),
                       "excluded_incomplete_bars": bars.attrs.get("excluded_incomplete", 0),
                       "first_bar_open_utc": bars.index[0], "last_bar_open_utc": bars.index[-1],
                       "bar_timestamp_convention": "UTC bar OPEN; decision at bar close",
                       "input_sha256": original_hash, "normalized_data_sha256": hashlib.sha256(serialized).hexdigest(),
                       "generated_at_utc": _now(), "original_input_preserved": True,
                       "feature_columns": list(X.columns), "source_file": Path(source_file).name if source_file else None},
        "forecast_metrics": metrics, "simulation": sim_metrics, "cost_stress": stress,
        "latest": latest, "walk_forward": metadata,
    }
    report = build_report(out, bars, predictions, ledger, payload)
    write_json(out/"config_used.json", cfg.to_dict())
    print(f"Research status: {latest['status']}", flush=True)
    print(f"Report: {report.resolve()}", flush=True)
    return payload


def _load_optional(args):
    return (load_macro(args.macro) if args.macro else None,
            load_events(args.events) if args.events else None)


def age_snapshot(snapshot, cfg, now=None, extra_reason=None):
    """Withdraw old research bias even when a feed stops producing bars."""
    updated = json.loads(json.dumps(jsonable(snapshot)))
    current = _now() if now is None else pd.Timestamp(now)
    if current.tzinfo is None:
        raise ValueError("Snapshot check time requires a timezone.")
    current = current.tz_convert("UTC")
    reasons = updated.setdefault("reasons", [])
    stamp = pd.Timestamp(updated["data_asof_utc"])
    if stamp.tzinfo is None:
        raise ValueError("Snapshot data time requires a timezone.")
    age = (current-stamp).total_seconds()/60
    updated["data_age_minutes"] = age
    updated["last_checked_at_utc"] = current.isoformat()
    if age > cfg.max_age_minutes and "STALE_DATA_FOR_CURRENT_RESEARCH" not in reasons:
        reasons.append("STALE_DATA_FOR_CURRENT_RESEARCH")
    if age < 0 and "FUTURE_OR_INCOMPLETE_BAR" not in reasons:
        reasons.append("FUTURE_OR_INCOMPLETE_BAR")
    end = pd.Timestamp(updated.get("forecast_window_end_utc", stamp+pd.Timedelta(minutes=cfg.bar_minutes)))
    if current >= end and "FORECAST_INTERVAL_HAS_ENDED" not in reasons:
        reasons.append("FORECAST_INTERVAL_HAS_ENDED")
    if extra_reason and extra_reason not in reasons:
        reasons.append(extra_reason)
    if reasons:
        updated["research_bias"] = "withheld"
        updated["status"] = "SYNTHETIC_DEMO" if updated.get("synthetic") else "RESEARCH_BLOCKED"
    return updated


def _refresh_monitor_snapshot(output, cfg, bars, extra_reason=None):
    metrics_path = Path(output)/"metrics.json"
    if not metrics_path.exists():
        return
    payload = json.loads(metrics_path.read_text())
    payload["latest"] = age_snapshot(payload["latest"], cfg, extra_reason=extra_reason)
    # Refresh the report's status without refitting on an unchanged candle.
    preds = pd.read_csv(Path(output)/"predictions.csv", index_col=0, float_precision="round_trip")
    ledger = pd.read_csv(Path(output)/"simulation_ledger.csv", index_col=0, float_precision="round_trip")
    preds.index = pd.to_datetime(preds.index, utc=True)
    ledger.index = pd.to_datetime(ledger.index, utc=True)
    build_report(output, bars, preds, ledger, payload)


def _fetch(args):
    token = os.environ.get("OANDA_API_TOKEN", "")
    if not token:
        raise ValueError("Set OANDA_API_TOKEN in your local environment. Do not paste credentials into chat or commit them.")
    return fetch_oanda_bars(token, count=args.count, environment=args.environment,
                           granularity="M15", symbol="XAU_USD", account_id=os.environ.get("OANDA_ACCOUNT_ID") or None)


def _add_context(parser):
    parser.add_argument("--config", help="JSON configuration; defaults to production research settings")
    parser.add_argument("--macro", help="Macro CSV with observation_time and available_at")
    parser.add_argument("--events", help="Event CSV with timestamp,name,source")
    parser.add_argument("--calendar-meta", help="JSON declaration of verified event-calendar coverage")
    parser.add_argument("--out", default="outputs/research", help="Output directory")


def parser():
    p = argparse.ArgumentParser(description="XAU/USD M15 model research and historical simulation. No orders.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Generate clearly synthetic data and run the complete workflow")
    demo.add_argument("--bars", type=int, default=1800)
    demo.add_argument("--scenario", choices=["regime", "null", "jumps"], default="regime")
    demo.add_argument("--out", default="outputs/demo")
    run = sub.add_parser("run", help="Analyze a strict UTC XAU_USD M15 CSV")
    run.add_argument("--csv", required=True)
    _add_context(run)
    fetch = sub.add_parser("fetch-oanda", help="Download only completed read-only XAU_USD M15 candles")
    fetch.add_argument("--count", type=int, default=15000)
    fetch.add_argument("--environment", choices=["practice", "live"], default="practice")
    fetch.add_argument("--out", default="data/xauusd_m15.csv")
    monitor = sub.add_parser("monitor", help="User-run read-only monitoring; refresh reports when a new completed bar arrives")
    monitor.add_argument("--count", type=int, default=15000)
    monitor.add_argument("--environment", choices=["practice", "live"], default="practice")
    monitor.add_argument("--cycles", type=int, default=1, help="1 by default; 0 continues until interrupted")
    monitor.add_argument("--interval-seconds", type=int, default=900)
    _add_context(monitor)
    research = sub.add_parser("optimizer-study", help="Opt-in bounded-budget evolution/GARCH experiment; never selected on a test set")
    research.add_argument("--csv", required=True)
    research.add_argument("--budget", type=int, default=8)
    research.add_argument("--out", default="outputs/optimizer_study.json")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "demo":
            from .synthetic import generate_synthetic
            cfg = demo_config()
            bars = generate_synthetic(args.bars, cfg.seed, cfg.bar_minutes, args.scenario)
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            demo_path = out / "SYNTHETIC_xauusd_m15.csv"
            bars.to_csv(demo_path, index_label="timestamp")
            run_research(bars, cfg, out, source_file=demo_path)
        elif args.command == "run":
            _protect_report_inputs(args, args.csv)
            cfg = load_config(args.config)
            macro, events = _load_optional(args)
            run_research(load_bars(args.csv), cfg, args.out, macro, events, args.calendar_meta, args.csv)
        elif args.command == "fetch-oanda":
            bars = _fetch(args)
            output = Path(args.out)
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.exists():
                raise ValueError("Fetch destination already exists; choose a new filename to preserve your original dataset.")
            bars.to_csv(output, index_label="timestamp")
            write_json(output.with_suffix(".provenance.json"), {"source": "OANDA_READ_ONLY_CANDLES",
                       "symbol": "XAU_USD", "granularity": "M15", "fetched_at_utc": _now(),
                       "rows": len(bars), "attributes": bars.attrs})
            print(f"Saved {len(bars)} completed M15 observations to {output.resolve()}.")
        elif args.command == "monitor":
            if args.cycles < 0 or args.interval_seconds < 60:
                raise ValueError("cycles must be >=0 and interval-seconds >=60.")
            _protect_report_inputs(args)
            cfg = load_config(args.config)
            output = Path(args.out)
            output.mkdir(parents=True, exist_ok=True)
            state_path = output / "monitor_state.json"
            previous = json.loads(state_path.read_text()).get("last_bar") if state_path.exists() else None
            cycle = 0
            while args.cycles == 0 or cycle < args.cycles:
                bars = _fetch(args)
                stamp = bars.index[-1].isoformat()
                if previous is None or pd.Timestamp(stamp) > pd.Timestamp(previous):
                    macro, events = _load_optional(args)
                    result = run_research(bars, cfg, output, macro, events, args.calendar_meta)
                    with (output / "forward_research_log.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(jsonable(result["latest"]), allow_nan=False)+"\n")
                    write_json(state_path, {"last_bar": stamp, "processed_at_utc": _now(), "no_order_execution": True})
                    previous = stamp
                else:
                    regression = "FEED_TIME_REGRESSION" if pd.Timestamp(stamp) < pd.Timestamp(previous) else None
                    _refresh_monitor_snapshot(output, cfg, bars, regression)
                    print("No new completed M15 bar. Research snapshot age checked; stale bias withdrawn.", flush=True)
                cycle += 1
                if args.cycles == 0 or cycle < args.cycles:
                    if args.interval_seconds == 900:
                        # Align the normal polling cycle shortly after the next M15 boundary.
                        seconds = time.time()
                        delay = ((int(seconds)//900)+1)*900+3-seconds
                    else:
                        delay = args.interval_seconds
                    time.sleep(max(1, delay))
        elif args.command == "optimizer-study":
            from .optimizers import garch_forecast, optimize_small_network
            protect_inputs([args.csv], [args.out])
            cfg = demo_config()
            bars = load_bars(args.csv)
            X, targets, usable, _ = prepare_dataset(bars, cfg)
            # Deliberately reserve the most recent 20%; do not choose settings using it.
            boundary = int(len(usable)*.8)
            train_idx = usable[:max(0,boundary-max(cfg.gap,cfg.horizon+1))]
            if boundary < len(usable):
                train_idx = train_idx[targets.loc[train_idx,"exit_time"].le(usable[boundary]).to_numpy()]
            if len(train_idx) < 100:
                raise ValueError("Not enough training observations for the optimizer study.")
            with threadpool_limits(limits=1):
                result = optimize_small_network(X.loc[train_idx].to_numpy(float),
                                                targets.loc[train_idx,"target_return_bps"].to_numpy(float),
                                                seed=cfg.seed, budget=args.budget)
                result["garch"] = garch_forecast(targets.loc[train_idx,"target_return_bps"].to_numpy(float))
            result["synthetic"] = bool(_is_synthetic(bars))
            result["training_only_study"] = True
            path = Path(args.out)
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, result)
            print(f"Training-only optimizer study saved to {path.resolve()}.")
        return 0
    except KeyboardInterrupt:
        print("Research monitoring stopped. No orders were placed.", file=sys.stderr)
        return 130
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Research run stopped: {exc}", file=sys.stderr)
        return 2
