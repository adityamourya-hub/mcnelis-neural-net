"""Strict input handling and a read-only OANDA candle adapter.

Timestamps always identify a bar's OPEN in UTC.  Missing observations stay
missing; this module never manufactures candles, prices, or release dates.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np
import pandas as pd


SYMBOL = "XAU_USD"
_TZ_SUFFIX = re.compile(r"(?:[zZ]|[+-]\d{2}:?\d{2})$")
_SAFE_SERIES = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_OHLC = ("open", "high", "low", "close")
_GRANULARITY_MINUTES = {
    "M1": 1, "M2": 2, "M4": 4, "M5": 5, "M10": 10, "M15": 15,
    "M30": 30, "H1": 60, "H2": 120, "H3": 180, "H4": 240,
    "H6": 360, "H8": 480, "H12": 720,
}


def _check_minutes(bar_minutes: int) -> int:
    if isinstance(bar_minutes, bool) or not isinstance(bar_minutes, (int, np.integer)) or bar_minutes < 1:
        raise ValueError("bar_minutes must be a positive integer.")
    return int(bar_minutes)


def _parse_utc(values, field: str) -> pd.DatetimeIndex:
    """Reject naive/ambiguous timestamps instead of assuming a timezone."""
    raw = list(values)
    for value in raw:
        if isinstance(value, str):
            if not _TZ_SUFFIX.search(value.strip()):
                raise ValueError(f"{field} must contain an explicit ISO timezone (Z or +/-HH:MM).")
        else:
            try:
                ts = pd.Timestamp(value)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"{field} contains an invalid timestamp.") from None
            if pd.isna(ts) or ts.tzinfo is None:
                raise ValueError(f"{field} must contain explicit timezone-aware timestamps.")
    try:
        parsed = pd.DatetimeIndex(pd.to_datetime(raw, utc=True, format="mixed", errors="raise"))
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{field} contains an invalid timestamp.") from None
    if parsed.hasnans:
        raise ValueError(f"{field} contains missing timestamps.")
    return parsed


def _finite_numeric(series: pd.Series, name: str, positive: bool = False) -> pd.Series:
    try:
        out = pd.to_numeric(series, errors="raise").astype(float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be numeric.") from None
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError(f"{name} must contain finite values without missing entries.")
    if positive and not (out > 0).all():
        raise ValueError(f"{name} must contain strictly positive prices.")
    return out


def _parse_complete(values: pd.Series) -> np.ndarray:
    parsed = []
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            parsed.append(bool(value))
        elif isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
            parsed.append(bool(value))
        elif isinstance(value, str) and value.strip().lower() in ("true", "false", "1", "0"):
            parsed.append(value.strip().lower() in ("true", "1"))
        else:
            raise ValueError("complete must contain only true/false or 1/0.")
    return np.asarray(parsed, dtype=bool)


def validate_bars(frame: pd.DataFrame, bar_minutes: int = 15, symbol: str = SYMBOL) -> pd.DataFrame:
    """Validate/copy an in-memory bar table, also used by CSV and API readers."""
    bar_minutes = _check_minutes(bar_minutes)
    if symbol != SYMBOL:
        raise ValueError("This application accepts XAU_USD spot bars only; no proxy substitution.")
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("At least one completed bar is required.")
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate column names are not allowed.")
    out = frame.copy(deep=True)
    original_attrs = dict(frame.attrs)
    if "timestamp" in out.columns:
        out.index = _parse_utc(out.pop("timestamp"), "timestamp")
    elif isinstance(out.index, pd.DatetimeIndex):
        if out.index.tz is None or out.index.hasnans:
            raise ValueError("Bar index must be timezone-aware and nonmissing.")
        out.index = out.index.tz_convert("UTC")
    else:
        raise ValueError("Bars require a timestamp column or timezone-aware DatetimeIndex.")
    out.index.name = "timestamp"
    if out.index.has_duplicates:
        raise ValueError("Duplicate bar timestamps are not allowed.")
    if not out.index.is_monotonic_increasing:
        raise ValueError("Bar timestamps must be strictly increasing; input is not silently sorted.")
    if "symbol" in out:
        identities = out["symbol"].astype("string")
        if identities.isna().any() or not identities.eq(SYMBOL).all():
            raise ValueError("Every symbol must be exactly XAU_USD; mixed identities are rejected.")
    else:
        out["symbol"] = SYMBOL

    missing = set(_OHLC).difference(out.columns)
    if missing:
        raise ValueError("Missing OHLC columns: " + ", ".join(sorted(missing)))

    excluded = 0
    if "complete" in out:
        complete = _parse_complete(out["complete"])
        if not complete.all():
            first_incomplete = int(np.flatnonzero(~complete)[0])
            if complete[first_incomplete:].any():
                raise ValueError("Incomplete bars may appear only at the end of history.")
            excluded = len(out) - first_incomplete
            out = out.iloc[:first_incomplete].copy()
            if out.empty:
                raise ValueError("No completed bars remain after excluding incomplete trailing bars.")
        out["complete"] = True

    for name in _OHLC:
        out[name] = _finite_numeric(out[name], name, positive=True)
    if ((out.high < out[["open", "close", "low"]].max(axis=1)) |
            (out.low > out[["open", "close", "high"]].min(axis=1))).any():
        raise ValueError("OHLC inconsistency: low <= open/close <= high is required.")

    for end in ("open", "close"):
        pair = (f"bid_{end}", f"ask_{end}")
        present = [name in out for name in pair]
        if any(present) and not all(present):
            raise ValueError(f"{pair[0]} and {pair[1]} must be supplied together.")
    for prefix in ("bid_", "ask_"):
        available = [name for name in out.columns if name in {prefix + part for part in _OHLC}]
        for name in available:
            out[name] = _finite_numeric(out[name], name, positive=True)
        if any(prefix + end in out for end in ("high", "low")):
            if not all(prefix + part in out for part in _OHLC):
                raise ValueError(f"Full {prefix[:-1]} OHLC is required when quote high/low is supplied.")
            if ((out[prefix + "high"] < out[[prefix + p for p in ("open", "close", "low")]].max(axis=1)) |
                    (out[prefix + "low"] > out[[prefix + p for p in ("open", "close", "high")]].min(axis=1))).any():
                raise ValueError(f"Inconsistent {prefix[:-1]} OHLC values.")
    for end in _OHLC:
        if f"bid_{end}" in out and f"ask_{end}" in out:
            if (out[f"bid_{end}"] > out[f"ask_{end}"]).any():
                raise ValueError(f"bid_{end} exceeds ask_{end}.")
    if "volume" in out:
        out["volume"] = _finite_numeric(out["volume"], "volume")
        if (out.volume < 0).any():
            raise ValueError("volume cannot be negative.")

    expected_ns = pd.Timedelta(minutes=bar_minutes).value
    # pandas 3 keeps the parsed resolution (often seconds), so pin to ns before diffing.
    differences = np.diff(out.index.as_unit("ns").asi8)
    if (differences < expected_ns).any():
        raise ValueError("Bar spacing is shorter than the configured bar interval.")
    if (differences % expected_ns != 0).any():
        raise ValueError("Bar timestamps do not follow multiples of the configured interval.")
    if len(differences) and np.mean(differences == expected_ns) <= 0.5:
        raise ValueError("Most adjacent bars must match bar_minutes; wrong granularity or excessively sparse history.")
    out.attrs = original_attrs
    # Retain the ingestion audit when callers validate an already-cleaned frame.
    # If new trailing incomplete bars were appended, add only those newly removed.
    total_excluded = int(original_attrs.get("excluded_incomplete", 0)) + excluded
    out.attrs.update(symbol=SYMBOL, bar_minutes=bar_minutes, timestamp_meaning="BAR_OPEN_UTC",
                     excluded_incomplete=total_excluded, gap_count=int((differences != expected_ns).sum()),
                     missing_intervals_filled=False)
    if "source" in out and out["source"].astype(str).eq("SYNTHETIC").all():
        out.attrs["source"] = "SYNTHETIC"
    if "scenario" in out and out.scenario.nunique(dropna=False) == 1:
        out.attrs["scenario"] = str(out.scenario.iloc[0])
    if "volume" in out:
        out.attrs.setdefault("volume_kind", "provider_activity_measure_not_exchange_volume")
    return out


def load_bars(path, bar_minutes: int = 15, symbol: str = SYMBOL) -> pd.DataFrame:
    """Read a strictly dated OHLC CSV; final incomplete candles are removed."""
    try:
        raw = pd.read_csv(Path(path), float_precision="round_trip")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError):
        raise ValueError("Bar file must be a nonempty, valid UTF-8 CSV.") from None
    raw.attrs["source"] = "USER_CSV"
    raw.attrs["source_file"] = Path(path).name
    return validate_bars(raw, bar_minutes=bar_minutes, symbol=symbol)


def _validate_macro(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"series", "observation_time", "available_at", "value"}
    if not required.issubset(frame.columns):
        raise ValueError("Macro CSV requires series, observation_time, available_at, value.")
    out = frame.copy()
    if out.series.isna().any() or not out.series.astype(str).map(lambda value: bool(_SAFE_SERIES.fullmatch(value))).all():
        raise ValueError("Macro series names must start with a letter and contain only letters, digits, underscores.")
    out["observation_time"] = _parse_utc(out.observation_time, "observation_time")
    out["available_at"] = _parse_utc(out.available_at, "available_at")
    out["value"] = _finite_numeric(out.value, "macro value")
    release_key = ["series", "observation_time", "available_at"]
    repeated = out.duplicated(release_key, keep=False)
    if repeated.any():
        conflicts = out.loc[repeated].groupby(release_key, dropna=False).value.nunique(dropna=False)
        if (conflicts > 1).any():
            raise ValueError("Duplicate series/observation_time/available_at releases have conflicting values.")
        out = out.drop_duplicates(release_key, keep="last")
    return out.sort_values(["available_at", "series", "observation_time"], kind="stable").reset_index(drop=True)


def load_macro(path) -> pd.DataFrame:
    """Read point-in-time releases; observations and later revisions stay distinct."""
    return _validate_macro(pd.read_csv(Path(path)))


def load_events(path) -> pd.DataFrame:
    """Read an explicitly sourced event calendar; no calendar is fetched or inferred."""
    out = pd.read_csv(Path(path))
    if not {"timestamp", "name", "source"}.issubset(out.columns):
        raise ValueError("Event CSV requires timestamp, name, source.")
    out["timestamp"] = _parse_utc(out.timestamp, "event timestamp")
    for field in ("name", "source"):
        if out[field].isna().any() or out[field].astype(str).str.strip().eq("").any():
            raise ValueError(f"Each event requires a nonempty {field}.")
    return out.sort_values("timestamp", kind="stable").reset_index(drop=True)


def event_blackout_mask(index, events, bar_minutes: int = 15, before_minutes: int = 30,
                        after_minutes: int = 15) -> pd.Series:
    """Block one-bar hypothetical holds touching an event window, inclusive.

    The decision/entry is at bar-open + bar_minutes.  Missing calendar coverage
    returns a false mask with coverage='UNKNOWN', not a claim of no events.
    """
    minutes = _check_minutes(bar_minutes)
    if before_minutes < 0 or after_minutes < 0:
        raise ValueError("Event blackout widths must be nonnegative.")
    idx = _parse_utc(index, "bar timestamp")
    result = pd.Series(False, index=idx, name="event_blackout")
    result.index.name = getattr(index, "name", None) or "timestamp"
    if events is None:
        result.attrs["calendar_coverage"] = "UNKNOWN"
        return result
    if "timestamp" not in events:
        raise ValueError("Events require timestamp.")
    times = _parse_utc(events.timestamp, "event timestamp")
    start = idx + pd.Timedelta(minutes=minutes)
    end = start + pd.Timedelta(minutes=minutes)
    for event in times:
        left = event - pd.Timedelta(minutes=before_minutes)
        right = event + pd.Timedelta(minutes=after_minutes)
        result |= (start <= right) & (end >= left)
    result.attrs["calendar_coverage"] = "USER_SUPPLIED_NOT_INDEPENDENTLY_VERIFIED"
    result.attrs["boundary_policy"] = "inclusive_window_touches"
    return result


class _NoRedirects(HTTPRedirectHandler):
    """Do not send an Authorization header to a redirected host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _oanda_json(url: str, token: str) -> dict:
    req = Request(url, headers={"Authorization": "Bearer " + token,
                               "Accept-Datetime-Format": "RFC3339",
                               "Accept": "application/json"}, method="GET")
    try:
        opener = build_opener(_NoRedirects())
        with opener.open(req, timeout=30) as response:
            # A bounded response avoids loading an unexpectedly large payload.
            raw = response.read(16_000_001)
        if len(raw) > 16_000_000:
            raise ValueError("OANDA candle response exceeds the permitted size.")
        payload = json.loads(raw)
    except HTTPError as exc:
        # Neither the request nor the provider response body is printed.
        raise RuntimeError(f"OANDA candle request failed (HTTP {exc.code}); check access and instrument availability.") from None
    except (URLError, TimeoutError, OSError):
        raise RuntimeError("OANDA candle request failed due to a network or TLS error.") from None
    except (json.JSONDecodeError, UnicodeError):
        raise RuntimeError("OANDA returned an invalid JSON candle response.") from None
    if not isinstance(payload, dict):
        raise RuntimeError("OANDA candle response must be an object.")
    return payload


def fetch_oanda_bars(token: str, count: int = 5000, environment: str = "practice",
                     granularity: str = "M15", symbol: str = SYMBOL,
                     account_id: str | None = None) -> pd.DataFrame:
    """Download completed MBA candles, paginating backward without order access.

    Endpoint/schema: OANDA's official v20 OpenAPI instrument specification:
    https://github.com/oanda/v20-openapi/blob/master/yaml/separate/v20_instrument.yaml
    Availability depends on the user's OANDA division and instrument permissions.
    """
    if symbol != SYMBOL:
        raise ValueError("Only XAU_USD spot candles are accepted.")
    if environment not in ("practice", "live"):
        raise ValueError("environment must be practice or live (read-only candles in both cases).")
    if granularity not in _GRANULARITY_MINUTES:
        raise ValueError("Use a supported fixed intraday OANDA granularity, such as M15.")
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("count must be a positive integer.")
    if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9._~\-]+", token.strip()):
        raise ValueError("A valid nonempty ASCII OANDA bearer token is required.")
    if account_id is not None and (not isinstance(account_id, str) or
                                   not re.fullmatch(r"[A-Za-z0-9\-]+", account_id)):
        raise ValueError("account_id may contain only letters, digits, and hyphens.")
    host = "api-fxpractice.oanda.com" if environment == "practice" else "api-fxtrade.oanda.com"
    account_path = f"accounts/{account_id}/" if account_id is not None else ""
    base_url = f"https://{host}/v3/{account_path}instruments/XAU_USD/candles"
    records: dict[pd.Timestamp, dict] = {}
    cursor = None
    pages = 0
    incomplete_seen = 0
    max_pages = (int(count) + 4999) // 5000 + 4
    while len(records) < count and pages < max_pages:
        # A one-candle overlap accommodates inclusive/exclusive `to` boundaries.
        size = min(5000, int(count) - len(records) + 1)
        params = {"price": "MBA", "granularity": granularity, "count": str(size), "smooth": "false"}
        if cursor is not None:
            params["to"] = cursor.isoformat().replace("+00:00", "Z")
        payload = _oanda_json(base_url + "?" + urlencode(params), token.strip())
        pages += 1
        if payload.get("instrument") != SYMBOL or payload.get("granularity") != granularity:
            raise RuntimeError("OANDA returned a different instrument or granularity; data rejected.")
        candles = payload.get("candles")
        if not isinstance(candles, list):
            raise RuntimeError("OANDA response does not contain a candle list.")
        if not candles:
            break
        earliest = None
        added = 0
        for candle in candles:
            if not isinstance(candle, dict) or not isinstance(candle.get("complete"), bool):
                raise RuntimeError("OANDA candle has an invalid completion flag.")
            try:
                ts = _parse_utc([candle["time"]], "OANDA timestamp")[0]
            except (KeyError, ValueError):
                raise RuntimeError("OANDA candle has an invalid UTC timestamp.") from None
            earliest = ts if earliest is None else min(earliest, ts)
            if not candle["complete"]:
                incomplete_seen += 1
                continue
            row = {"timestamp": ts, "symbol": SYMBOL, "complete": True,
                   "volume": candle.get("volume"), "source": "OANDA"}
            try:
                for component, prefix in (("mid", ""), ("bid", "bid_"), ("ask", "ask_")):
                    prices = candle[component]
                    for key, name in zip(("o", "h", "l", "c"), _OHLC):
                        row[prefix + name] = float(prices[key])
            except (KeyError, TypeError, ValueError, OverflowError):
                raise RuntimeError("OANDA must supply complete mid, bid, and ask OHLC components.") from None
            if ts not in records:
                records[ts] = row
                added += 1
            elif records[ts] != row:
                raise RuntimeError("OANDA returned conflicting duplicate completed candles.")
        if earliest is None or (cursor is not None and earliest >= cursor):
            break
        cursor = earliest
        if added == 0 and len(candles) < 2:
            break
    if not records:
        raise RuntimeError("OANDA returned no completed XAU_USD candles.")
    ordered = sorted(records)
    selected = ordered[-int(count):]
    raw = pd.DataFrame([records[ts] for ts in selected])
    raw.attrs.update(source="OANDA", environment=environment, granularity=granularity,
                     requested_count=int(count), received_count=len(selected), fetched_pages=pages,
                     excluded_provider_incomplete=incomplete_seen, volume_kind="price_update_count",
                     retrieval_mode="READ_ONLY_HISTORICAL_CANDLES",
                     endpoint_scope="account" if account_id is not None else "instrument")
    result = validate_bars(raw, bar_minutes=_GRANULARITY_MINUTES[granularity], symbol=symbol)
    result.attrs["history_shortfall"] = max(0, int(count) - len(result))
    return result
