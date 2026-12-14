"""Turn a MetaTrader-style XAUUSD M15 export into the CSV that `xaubot run` expects.

Most MT4/MT5 brokers stamp bars on a server clock of UTC+2 in winter and UTC+3 in summer,
switching on EU dates, so the gold week opens at Monday 01:00 and the 17:00 New York break
lands at 00:00. Check that against your own file before trusting the default.

    python scripts/convert_mt5_export.py XAUUSDm15.csv data/xauusd_m15.csv --price-divisor 100

Input columns: Date (or time), open, high, low, close, and optionally tick_volume.
"""

from __future__ import annotations

import argparse

import pandas as pd


def convert(src: str, dst: str, server_tz: str, price_divisor: float, source: str) -> pd.DataFrame:
    raw = pd.read_csv(src)
    time_col = next((c for c in ("Date", "date", "time", "Time", "timestamp") if c in raw.columns), None)
    if time_col is None:
        raise SystemExit("No Date/time column found.")
    local = pd.to_datetime(raw[time_col])
    # Gold is shut over every EU daylight-saving switch (early Sunday), so nothing is ambiguous.
    utc = local.dt.tz_localize(server_tz, ambiguous="raise", nonexistent="raise").dt.tz_convert("UTC")
    out = pd.DataFrame({
        "timestamp": utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "symbol": "XAU_USD",
        "open": raw["open"] / price_divisor,
        "high": raw["high"] / price_divisor,
        "low": raw["low"] / price_divisor,
        "close": raw["close"] / price_divisor,
    })
    if "tick_volume" in raw.columns:
        out["volume"] = raw["tick_volume"]
    out["source"] = source
    out.to_csv(dst, index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("src")
    parser.add_argument("dst")
    parser.add_argument("--server-tz", default="Europe/Athens",
                        help="IANA zone that matches the broker server clock (default: Europe/Athens)")
    parser.add_argument("--price-divisor", type=float, default=1.0,
                        help="Divide prices by this, e.g. 100 when 1554.08 is stored as 155408")
    parser.add_argument("--source", default="MT5 broker export")
    args = parser.parse_args()
    out = convert(args.src, args.dst, args.server_tz, args.price_divisor, args.source)
    print(f"{len(out):,} bars, {out.timestamp.iloc[0]} to {out.timestamp.iloc[-1]}")


if __name__ == "__main__":
    main()
