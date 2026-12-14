"""Explicitly fictional OHLC data for reproducible software experiments.

The level and dynamics are arbitrary.  They are neither historical gold data
nor a current quote, a forecast, or a model calibrated to a live instrument.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import _check_minutes, validate_bars


def generate_synthetic(n: int = 2400, seed: int = 17, bar_minutes: int = 15,
                       scenario: str = "regime") -> pd.DataFrame:
    """Create coherent positive weekday bars for regime/null/jumps controls.

    `null` has independent, zero-mean log innovations and no designed return
    signal.  `regime` has persistent hidden states and weak serial dependence.
    `jumps` adds rare shocks to a stochastic-volatility process.  Calendar
    omissions are conspicuous: weekends have no fabricated candles.
    """
    minutes = _check_minutes(bar_minutes)
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer.")
    if scenario not in ("regime", "null", "jumps"):
        raise ValueError("scenario must be regime, null, or jumps.")
    rng = np.random.default_rng(seed)
    # An arbitrary historical-looking timestamp is used only as a simulation clock.
    timestamp = pd.Timestamp("2024-01-08T00:00:00Z")
    delta = pd.Timedelta(minutes=minutes)
    dates = []
    while len(dates) < int(n):
        if timestamp.dayofweek < 5:
            dates.append(timestamp)
        timestamp += delta
    index = pd.DatetimeIndex(dates, name="timestamp")
    values = np.empty((int(n), 4), dtype=float)
    opens_bid = np.empty(int(n))
    opens_ask = np.empty(int(n))
    closes_bid = np.empty(int(n))
    closes_ask = np.empty(int(n))
    volume = np.empty(int(n), dtype=int)
    last_close = 2000.0  # arbitrary fictional level, not a quote
    state = 0
    previous_innovation = 0.0
    log_vol = np.log(0.00055)
    for i in range(int(n)):
        if scenario == "null":
            sigma = 0.0006
            innovation = float(rng.normal(0.0, sigma))
        elif scenario == "regime":
            if rng.random() < 0.015:
                state = 1 - state
            sigma = 0.00035 if state == 0 else 0.0010
            drift = 0.000025 if state == 0 else -0.000025
            innovation = drift + 0.10 * previous_innovation + float(rng.normal(0.0, sigma))
        else:
            log_vol = 0.98 * log_vol + 0.02 * np.log(0.0006) + float(rng.normal(0.0, 0.06))
            sigma = float(np.exp(np.clip(log_vol, np.log(0.0001), np.log(0.003))))
            innovation = float(rng.normal(0.0, sigma))
            if rng.random() < 0.012:
                innovation += float(rng.normal(0.0, 0.004))
        # Unsmoothed opens differ slightly from the previous close.  After a
        # weekend a larger fictional gap is permitted; labels must reject it.
        is_gap = i > 0 and index[i] - index[i - 1] != delta
        gap_scale = 0.001 if is_gap else sigma * 0.06
        open_ = last_close * np.exp(float(rng.normal(0.0, gap_scale)))
        close = open_ * np.exp(innovation)
        wick_up = abs(float(rng.normal(0.0, sigma * 0.5)))
        wick_down = abs(float(rng.normal(0.0, sigma * 0.5)))
        high = max(open_, close) * np.exp(wick_up)
        low = min(open_, close) * np.exp(-wick_down)
        values[i] = (open_, high, low, close)
        # Model spread is independent of the next bar's return, and known at
        # this bar's close only.  It is fictional, like every price here.
        spread_fraction = float(np.clip(rng.normal(0.00018, 0.00003), 0.00008, 0.0004))
        opens_bid[i], opens_ask[i] = open_ * (1 - spread_fraction / 2), open_ * (1 + spread_fraction / 2)
        closes_bid[i], closes_ask[i] = close * (1 - spread_fraction / 2), close * (1 + spread_fraction / 2)
        volume[i] = int(rng.poisson(120 + 60 * min(abs(innovation) / max(sigma, 1e-9), 4)))
        previous_innovation = innovation
        last_close = close
    out = pd.DataFrame(values, index=index, columns=["open", "high", "low", "close"])
    out["bid_open"], out["ask_open"] = opens_bid, opens_ask
    out["bid_close"], out["ask_close"] = closes_bid, closes_ask
    out["volume"] = volume
    out["complete"] = True
    out["symbol"] = "XAU_USD"
    out["source"] = "SYNTHETIC"
    out["scenario"] = scenario
    out.attrs.update(source="SYNTHETIC", scenario=scenario, seed=int(seed),
                     description="FICTIONAL PRICES: not historical quotes or market forecasts",
                     volume_kind="synthetic_activity_count", calendar="UTC weekdays, no weekend candles")
    return validate_bars(out, bar_minutes=minutes)
