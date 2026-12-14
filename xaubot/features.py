"""Causal features and explicit next-open research targets for spot gold."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import _check_minutes, _validate_macro, validate_bars


def _macro_release_state(history: pd.DataFrame) -> pd.DataFrame:
    """Newest known observation, with its latest available vintage, at each release.

    A newly published revision of an older observation updates that vintage's
    state but must not replace a more recent observation or reset its age.
    Multiple reference periods released at one instant are processed together.
    """
    known: dict[pd.Timestamp, tuple[float, pd.Timestamp]] = {}
    snapshots = []
    for publication, batch in history.groupby("available_at", sort=True):
        for row in batch.itertuples(index=False):
            known[row.observation_time] = (float(row.value), publication)
        newest = max(known)
        value, current_available = known[newest]
        snapshots.append({"state_at": publication, "value": value,
                          "current_available_at": current_available,
                          "current_observation_time": newest})
    return pd.DataFrame(snapshots)


def build_features(bars: pd.DataFrame, bar_minutes: int = 15,
                   macro: pd.DataFrame | None = None) -> pd.DataFrame:
    """Features known when the indexed candle finishes, before the next open.

    Rolling estimates use only this and earlier bars.  This routine does not
    scale, impute, select features, backfill, or fit on future observations.
    Unknown bid/ask spreads remain NaN rather than being asserted to be zero.
    """
    minutes = _check_minutes(bar_minutes)
    bars = validate_bars(bars, bar_minutes=minutes)
    close = bars.close
    previous = close.shift(1)
    out = pd.DataFrame(index=bars.index)
    for lag in (1, 4, 16, 96):
        out[f"ret_{lag}"] = close / close.shift(lag) - 1.0
    ret = out.ret_1
    for window in (16, 96):
        out[f"vol_{window}"] = ret.rolling(window, min_periods=window).std(ddof=0)
        ema = close.ewm(span=window, adjust=False, min_periods=window).mean()
        out[f"trend_{window}"] = close / ema - 1.0
    tr = pd.concat([bars.high - bars.low, (bars.high - previous).abs(),
                    (bars.low - previous).abs()], axis=1).max(axis=1)
    out["atr_14"] = tr.rolling(14, min_periods=14).mean() / close
    width = bars.high - bars.low
    out["range_fraction"] = width / close
    out["body_fraction"] = (close - bars.open) / bars.open
    out["close_location"] = ((close - bars.low) / width.where(width != 0)).where(width != 0, 0.5)
    mean16 = close.rolling(16, min_periods=16).mean()
    std16 = close.rolling(16, min_periods=16).std(ddof=0)
    out["mean_reversion_16"] = ((close - mean16) / std16.where(std16 != 0)).where(std16 != 0, 0.0)
    decision = bars.index + pd.Timedelta(minutes=minutes)
    hours = decision.hour + decision.minute / 60.0
    weekday = decision.dayofweek
    out["hour_sin"] = np.sin(2 * np.pi * hours / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hours / 24)
    out["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    out["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)
    if {"bid_close", "ask_close"}.issubset(bars.columns):
        out["spread_bps"] = 10000 * (bars.ask_close - bars.bid_close) / close
    else:
        out["spread_bps"] = np.nan
    if "volume" in bars:
        lag_volume = bars.volume.shift(1)
        out["volume_change"] = bars.volume / lag_volume.where(lag_volume > 0) - 1.0

    if macro is not None:
        releases = _validate_macro(macro)
        query = pd.DataFrame({"decision_time": decision})
        for name in sorted(releases.series.unique()):
            history = releases.loc[releases.series.eq(name), ["observation_time", "available_at", "value"]]
            states = _macro_release_state(history)
            joined = pd.merge_asof(query, states, left_on="decision_time", right_on="state_at",
                                   direction="backward", allow_exact_matches=True)
            out[f"macro_{name}"] = joined.value.to_numpy()
            out[f"macro_{name}_age_hours"] = (
                (joined.decision_time - joined.current_available_at).dt.total_seconds() / 3600
            ).to_numpy()
    out = out.replace([np.inf, -np.inf], np.nan)
    out.attrs.update(source=bars.attrs.get("source", "UNKNOWN"), bar_minutes=minutes,
                     decision_time="bar_open_plus_bar_minutes", feature_fit="none",
                     spread_source="observed_bid_ask_close" if "bid_close" in bars else "UNKNOWN",
                     volume_meaning=bars.attrs.get("volume_kind", "not_supplied"))
    return out


def build_targets(bars: pd.DataFrame, horizon: int = 1, bar_minutes: int = 15) -> pd.DataFrame:
    """Return next-open to later-open labels with all intervening gaps purged.

    At bar t close the hypothetical entry is open[t+1], and the exit is
    open[t+horizon+1].  Unknown or non-contiguous labels have NaN values and
    NaT timestamps.  No target uses the decision candle's close as a fill.
    """
    minutes = _check_minutes(bar_minutes)
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be an integer >= 1.")
    horizon = int(horizon)
    bars = validate_bars(bars, bar_minutes=minutes)
    index = bars.index
    stamps = pd.Series(index, index=index)
    entry = stamps.shift(-1)
    exit_ = stamps.shift(-(horizon + 1))
    valid = np.ones(len(index), dtype=bool)
    for step in range(1, horizon + 2):
        actual = stamps.shift(-step)
        expected = stamps + pd.Timedelta(minutes=minutes * step)
        valid &= actual.eq(expected).to_numpy()
    values = 10000 * (bars.open.shift(-(horizon + 1)) / bars.open.shift(-1) - 1.0)
    out = pd.DataFrame(index=index)
    out["target_return_bps"] = values.where(valid)
    out["target_abs_bps"] = out.target_return_bps.abs()
    out["entry_time"] = entry.where(valid)
    out["exit_time"] = exit_.where(valid)
    out.attrs.update(horizon=horizon, bar_minutes=minutes, label="next_open_to_later_open",
                     gaps_invalidate_labels=True, invalid_count=int((~valid).sum()))
    return out
