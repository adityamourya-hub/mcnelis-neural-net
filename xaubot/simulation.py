"""Offline, hypothetical next-open accounting for one-bar XAU/USD research.

No function here sends orders or connects to a broker. Price-side fills are
historical accounting assumptions, not a claim that those fills were executable.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd


def _validate_index(index: pd.Index, label: str) -> pd.DatetimeIndex:
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError(f"{label} requires timezone-aware timestamps")
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError(f"{label} timestamps must be unique and increasing")
    return index.tz_convert("UTC")


def _number(value, name: str, minimum: float = 0.0, maximum: float | None = None) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite number") from None
    if not np.isfinite(value) or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} is outside its permitted range")
    return value


def simulate(
    bars: pd.DataFrame,
    predictions: pd.DataFrame,
    events_mask: pd.Series | None = None,
    spread_bps: float = 2.0,
    slippage_bps: float = 0.5,
    edge_buffer_bps: float = 1.0,
    probability_threshold: float = 0.55,
    max_exposure: float = 1.0,
    drawdown_halt: float = 0.10,
    vol_floor_bps: float = 2.0,
    target_abs_bps: float = 8.0,
    horizon: int = 1,
    bar_minutes: int = 15,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run an educational hypothetical ledger, never an order-execution path.

    Decision at close of bar t, entry at open t+1, exit at open t+2. Only horizon
    one is supported: longer holdings need explicit overlap, financing and
    intra-holding mark-to-market rules and are deliberately rejected.

    Spread eligibility uses the *decision-close* quote or configured fallback,
    never an unseen next-open spread. Realized costs use both historical entry
    and exit sides, and adverse slippage on each side. Returns use entry midpoint
    as their common denominator, so gross minus costs equals net exactly.
    Exposure is an inverse predicted-absolute-move research normalization capped
    at one; it is neither a stop loss nor a guarantee of fixed maximum loss.
    """
    if isinstance(horizon, bool) or horizon != 1:
        raise ValueError("Historical simulator supports horizon=1 only; multi-bar risk/financing is not modeled")
    if isinstance(bar_minutes, bool) or int(bar_minutes) != bar_minutes or bar_minutes <= 0:
        raise ValueError("bar_minutes must be a positive integer")
    spread_bps = _number(spread_bps, "spread_bps")
    slippage_bps = _number(slippage_bps, "slippage_bps", maximum=1000)
    edge_buffer_bps = _number(edge_buffer_bps, "edge_buffer_bps")
    probability_threshold = _number(probability_threshold, "probability_threshold", 0.5, 1)
    max_exposure = _number(max_exposure, "max_exposure", 0, 1)
    drawdown_halt = _number(drawdown_halt, "drawdown_halt", np.finfo(float).eps, 1)
    vol_floor_bps = _number(vol_floor_bps, "vol_floor_bps", np.finfo(float).eps)
    target_abs_bps = _number(target_abs_bps, "target_abs_bps", np.finfo(float).eps)
    if spread_bps >= 20000:
        raise ValueError("spread_bps would make the modeled bid nonpositive")
    required_predictions = {"pred_ensemble", "p_up", "abs_forecast_bps"}
    if not required_predictions.issubset(predictions.columns):
        raise ValueError(f"predictions must include {sorted(required_predictions)}")
    if not {"open", "close"}.issubset(bars.columns):
        raise ValueError("bars must include open and close")
    prices = bars.copy()
    prices.index = _validate_index(prices.index, "bars")
    forecasts = predictions.copy()
    forecasts.index = _validate_index(forecasts.index, "predictions")
    step = pd.Timedelta(minutes=int(bar_minutes))
    if len(prices) > 1 and (prices.index[1:] - prices.index[:-1] < step).any():
        raise ValueError("Bars cannot be closer together than the configured interval")
    has_open_quotes = {"bid_open", "ask_open"}.issubset(prices.columns)
    has_close_quotes = {"bid_close", "ask_close"}.issubset(prices.columns)
    if ("bid_open" in prices) != ("ask_open" in prices) or ("bid_close" in prices) != ("ask_close" in prices):
        raise ValueError("Bid and ask columns must be supplied together")
    mask = None
    if events_mask is not None:
        mask = events_mask.copy()
        mask.index = _validate_index(mask.index, "events_mask")
    locations = {timestamp: i for i, timestamp in enumerate(prices.index)}
    records: list[dict[str, Any]] = []
    equity, peak, largest_drawdown = 1.0, 1.0, 0.0
    halted = False
    last_exit = None
    slip_fraction = slippage_bps / 10000.0

    def quote(row: pd.Series, kind: str, observed: bool) -> tuple[float, float, float]:
        if observed:
            bid, ask = float(row[f"bid_{kind}"]), float(row[f"ask_{kind}"])
        else:
            midpoint = float(row[kind])
            half_spread = midpoint * spread_bps / 20000.0
            bid, ask = midpoint - half_spread, midpoint + half_spread
        if not np.isfinite([bid, ask]).all() or bid <= 0 or ask < bid:
            raise ValueError("Invalid bid/ask quote")
        return bid, ask, (bid + ask) / 2

    for timestamp, prediction in forecasts.iterrows():
        decision_time = timestamp + step
        row: dict[str, Any] = {
            "timestamp": timestamp, "decision_time": decision_time,
            "entry_time": pd.NaT, "exit_time": pd.NaT,
            "direction": 0, "side": "none", "status": "skipped", "reason": "",
            "gross_bps": 0.0, "net_bps": 0.0, "costs_bps": 0.0,
            "spread_cost_bps": 0.0, "slippage_cost_bps": 0.0,
            "estimated_round_trip_cost_bps": np.nan,
            "exposure": 0.0, "position_return": 0.0,
            "equity_before": equity, "equity": equity,
            "drawdown": 1 - equity / peak, "halted": halted,
            "entry_mid": np.nan, "exit_mid": np.nan,
            "entry_fill": np.nan, "exit_fill": np.nan,
            "costs_source": "observed_bid_ask" if has_open_quotes else "modeled_spread",
        }

        def skip(reason: str) -> None:
            row["reason"] = reason
            records.append(row)

        i = locations.get(timestamp)
        if i is None:
            skip("missing_decision_bar")
            continue
        if last_exit is not None and decision_time < last_exit:
            # This cannot arise for validated one-bar cadence, but never use a
            # previous position's future exit to authorize an overlapping one.
            skip("overlapping_position")
            continue
        if halted:
            skip("drawdown_halt")
            continue
        if mask is not None:
            event_flag = mask.get(timestamp, pd.NA)
            if pd.isna(event_flag) or bool(event_flag):
                skip("event_blackout" if not pd.isna(event_flag) else "event_coverage_missing")
                continue
        try:
            predicted = float(prediction["pred_ensemble"])
            p_up = float(prediction["p_up"])
            predicted_abs = float(prediction["abs_forecast_bps"])
        except (TypeError, ValueError):
            skip("invalid_prediction")
            continue
        if not np.isfinite([predicted, p_up, predicted_abs]).all() or not 0 <= p_up <= 1 or predicted_abs < 0:
            skip("invalid_prediction")
            continue
        direction = int(np.sign(predicted))
        row["direction"] = direction
        row["side"] = "long" if direction > 0 else "short" if direction < 0 else "none"
        if direction == 0:
            skip("zero_forecast")
            continue
        try:
            decision_bid, decision_ask, decision_mid = quote(prices.iloc[i], "close", has_close_quotes)
        except (ValueError, TypeError):
            skip("invalid_decision_quote")
            continue
        visible_spread = (decision_ask - decision_bid) / decision_mid * 10000.0
        estimated_cost = visible_spread + 2 * slippage_bps
        row["estimated_round_trip_cost_bps"] = estimated_cost
        if abs(predicted) <= estimated_cost + edge_buffer_bps:
            skip("insufficient_edge_after_estimated_costs")
            continue
        if (direction > 0 and p_up < probability_threshold) or (direction < 0 and p_up > 1 - probability_threshold):
            skip("probability_disagreement")
            continue
        if max_exposure == 0:
            skip("zero_exposure_limit")
            continue
        if i + 2 >= len(prices):
            skip("unavailable_future_open")
            continue
        entry_time, exit_time = prices.index[i + 1], prices.index[i + 2]
        row["entry_time"], row["exit_time"] = entry_time, exit_time
        if entry_time != decision_time or exit_time != entry_time + step:
            skip("non_contiguous_bars")
            continue
        if entry_time.date() != exit_time.date():
            skip("utc_day_crossing_excluded")
            continue
        try:
            entry_bid, entry_ask, entry_mid = quote(prices.iloc[i + 1], "open", has_open_quotes)
            exit_bid, exit_ask, exit_mid = quote(prices.iloc[i + 2], "open", has_open_quotes)
        except (ValueError, TypeError):
            skip("invalid_historical_fill_quote")
            continue
        if direction > 0:
            entry_base, exit_base = entry_ask, exit_bid
            entry_fill, exit_fill = entry_base * (1 + slip_fraction), exit_base * (1 - slip_fraction)
            spread_cost = (entry_ask - entry_mid) + (exit_mid - exit_bid)
        else:
            entry_base, exit_base = entry_bid, exit_ask
            entry_fill, exit_fill = entry_base * (1 - slip_fraction), exit_base * (1 + slip_fraction)
            spread_cost = (entry_mid - entry_bid) + (exit_ask - exit_mid)
        gross = direction * (exit_mid - entry_mid) / entry_mid * 10000
        net = direction * (exit_fill - entry_fill) / entry_mid * 10000
        slippage_cost = (abs(entry_fill - entry_base) + abs(exit_fill - exit_base)) / entry_mid * 10000
        spread_cost = spread_cost / entry_mid * 10000
        exposure = min(max_exposure, target_abs_bps / max(predicted_abs, vol_floor_bps))
        position_return = exposure * net / 10000
        equity *= 1 + position_return
        peak = max(peak, equity)
        drawdown = 1 - equity / peak
        largest_drawdown = max(largest_drawdown, drawdown)
        if drawdown >= drawdown_halt or equity <= 0:
            halted = True
        last_exit = exit_time
        row.update({
            "status": "simulated", "reason": "eligible_historical_position",
            "gross_bps": float(gross), "net_bps": float(net),
            "costs_bps": float(gross - net), "spread_cost_bps": float(spread_cost),
            "slippage_cost_bps": float(slippage_cost), "exposure": float(exposure),
            "position_return": float(position_return), "equity": float(equity),
            "drawdown": float(drawdown), "halted": halted,
            "entry_mid": entry_mid, "exit_mid": exit_mid,
            "entry_fill": entry_fill, "exit_fill": exit_fill,
        })
        records.append(row)

    if records:
        ledger = pd.DataFrame.from_records(records).set_index("timestamp")
        ledger.index.name = "timestamp"
        positions = ledger.loc[ledger["status"] == "simulated"]
        reasons = dict(Counter(ledger["reason"]))
    else:
        ledger = pd.DataFrame(
            columns=["status", "reason", "entry_time", "exit_time", "direction", "gross_bps", "net_bps", "costs_bps", "exposure", "equity"],
            index=pd.DatetimeIndex([], tz="UTC", name="timestamp"),
        )
        positions = ledger
        reasons = {}
    n_trades = len(positions)
    summary: dict[str, Any] = {
        "mode": "OFFLINE_HISTORICAL_HYPOTHETICAL_SIMULATION",
        "n_decisions": int(len(forecasts)), "n_trades": int(n_trades),
        "ending_equity": float(equity), "total_return": float(equity - 1),
        "max_drawdown": float(largest_drawdown), "halt_triggered": halted,
        "drawdown_halt_threshold": drawdown_halt,
        "win_fraction_after_costs": float((positions["net_bps"] > 0).mean()) if n_trades else None,
        "mean_net_bps_at_unit_exposure": float(positions["net_bps"].mean()) if n_trades else None,
        "total_cost_bps_times_exposure": float((positions["costs_bps"] * positions["exposure"]).sum()) if n_trades else 0.0,
        "round_trip_turnover": float(2 * positions["exposure"].sum()) if n_trades else 0.0,
        "reason_counts": reasons,
        "costs_source": "observed_bid_ask" if has_open_quotes else "modeled_spread",
        "decision_spread_source": "observed_close_bid_ask" if has_close_quotes else "modeled_spread",
        "event_coverage": "provided_mask" if mask is not None else "unknown",
        "horizon": 1, "bar_minutes": int(bar_minutes),
        "assumptions": [
            "No orders are created or transmitted. Historical side quotes do not establish executable liquidity.",
            "Decisions use the completed bar; entry is next open and exit is the following open.",
            "Eligibility uses decision-close spread; realized costs charge entry and exit quotes and per-side slippage.",
            "Net bps are normalized by entry midpoint; exposure is a capped research normalization, not a fixed-loss guarantee.",
            "Positions crossing UTC days or missing bars are excluded; overnight financing and gap fills are not modeled.",
            "Equity is marked at position exits; intrabar adverse moves are not measured. A drawdown halt can overshoot its threshold.",
            "A missing event calendar means unknown coverage; a supplied mask's missing entries block eligibility.",
            "No annualized Sharpe or future profitability claim is inferred from this ledger.",
        ],
    }
    return ledger, summary
