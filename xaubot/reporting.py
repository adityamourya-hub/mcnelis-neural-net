"""Self-contained, offline HTML and machine-readable research reports."""

from datetime import datetime
from html import escape
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return None if pd.isna(value) else value.isoformat()
    if value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, obj):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                     prefix=".research-write-", suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
        json.dump(jsonable(obj), handle, indent=2, allow_nan=False)
    try:
        temp.replace(destination)
    finally:
        if temp.exists():
            temp.unlink()


def _fmt(value):
    if value is None:
        return "Unavailable"
    if isinstance(value, float):
        return f"{value:.6g}" if math.isfinite(value) else "Unavailable"
    if isinstance(value, (list, dict, tuple)):
        return json.dumps(jsonable(value), ensure_ascii=False)
    return str(value)


def table(frame, max_rows=200, table_id=""):
    if frame is None or frame.empty:
        return '<p class="muted">No observations in this view.</p>'
    f = frame.head(max_rows)
    head = "".join(f"<th>{escape(str(c))}</th>" for c in f.columns)
    rows = "".join("<tr>" + "".join(f"<td>{escape(_fmt(v))}</td>" for v in row) + "</tr>"
                   for row in f.itertuples(index=False, name=None))
    ident = f' id="{escape(table_id)}"' if table_id else ""
    suffix = f"<p class='muted'>Showing {len(f)} of {len(frame)} rows. Full data are in the CSV output.</p>" if len(frame) > max_rows else ""
    return f"<div class='scroll'><table{ident}><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>{suffix}"


def key_values(obj):
    return table(pd.DataFrame([{"field": k, "value": _fmt(v)} for k, v in obj.items()]), max_rows=100)


def _line_chart(series, title, units):
    clean = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 2:
        return '<p class="muted">Not enough observations for this chart.</p>'
    if len(clean) > 800:
        clean = clean.iloc[np.unique(np.linspace(0, len(clean) - 1, 800).astype(int))]
    values = clean.to_numpy(float)
    low, high = float(values.min()), float(values.max())
    pad = max((high - low) * 0.08, abs(high) * 0.001, 0.001)
    low, high = low - pad, high + pad
    w, h = 960, 250
    left, right, top, bottom = 80, 20, 25, 45
    plot_w, plot_h = w - left - right, h - top - bottom
    x = np.linspace(left, w - right, len(values))
    y = top + (high - values) / (high - low) * plot_h
    points = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y))
    grid = ""
    for fraction in (0, .5, 1):
        yy = top + fraction * plot_h
        label = high - fraction * (high - low)
        grid += f'<line x1="{left}" x2="{w-right}" y1="{yy}" y2="{yy}" stroke="#303946"/><text x="{left-10}" y="{yy+4}" text-anchor="end">{label:.4g}</text>'
    start, end = str(clean.index[0])[:16], str(clean.index[-1])[:16]
    return (f'<h3>{escape(title)}</h3><svg viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}">'
            f'<title>{escape(title)}; {escape(units)}; {escape(start)} to {escape(end)} UTC</title>{grid}'
            f'<polyline fill="none" stroke="#e9bc62" stroke-width="2" points="{points}"/>'
            f'<text x="{left}" y="{h-12}">{escape(start)} UTC</text>'
            f'<text x="{w-right}" y="{h-12}" text-anchor="end">{escape(end)} UTC</text></svg>'
            f'<p class="muted">Units: {escape(units)}. Data source: this report’s input dataset.</p>')


def realized_equity_series(ledger):
    """Post-position equity belongs to exit time, never the earlier decision index."""
    if ledger.empty or not {"status", "exit_time", "entry_time", "equity"} <= set(ledger):
        return pd.Series(dtype=float)
    completed = ledger.loc[ledger.status.eq("simulated")].copy()
    if completed.empty:
        return pd.Series(dtype=float)
    exits = pd.to_datetime(completed.exit_time, utc=True)
    result = pd.Series(completed.equity.to_numpy(float), index=exits)
    first_entry = pd.to_datetime(completed.entry_time, utc=True).min()
    result = pd.concat([pd.Series([1.0], index=pd.DatetimeIndex([first_entry])), result])
    return result.sort_index().groupby(level=0).last()


def build_report(out_dir, bars, predictions, ledger, payload):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metrics.json", payload)
    write_json(out / "latest_research.json", payload.get("latest", {}))
    predictions.to_csv(out / "predictions.csv", index_label="timestamp")
    ledger.to_csv(out / "simulation_ledger.csv", index_label="timestamp")
    source = payload["provenance"]
    synthetic = source["synthetic"]
    banner = "SYNTHETIC DATA · SOFTWARE CHECK ONLY" if synthetic else "HISTORICAL RESEARCH · NO ORDER EXECUTION"
    note = ("Every market observation in this demonstration is generated. It is not current gold data and provides no evidence of profitability."
            if synthetic else "This report describes the supplied dataset. A historical simulation does not establish future performance; data provenance and timing remain essential.")
    latest = payload.get("latest", {})
    metrics = payload.get("forecast_metrics", {})
    model_metrics = metrics.get("models", metrics.get("model_metrics", {}))
    if isinstance(model_metrics, dict):
        metric_frame = pd.DataFrame([{"model": k, **v} for k, v in model_metrics.items() if isinstance(v, dict)])
    else:
        metric_frame = pd.DataFrame(model_metrics)
    latest_small = {k: latest.get(k) for k in ["status", "research_bias", "data_asof_utc", "forecast_horizon_minutes",
                   "predicted_return_bps", "p_up_uncalibrated", "expected_abs_return_bps", "ensemble_disagreement_bps", "reasons"]}
    equity = realized_equity_series(ledger)
    sim = payload.get("simulation", {})
    cards = "".join(f'<div class="card"><span>{escape(label)}</span><strong>{escape(_fmt(value))}</strong></div>' for label, value in [
        ("Instrument / bars", "XAU/USD · 15 minutes"),
        ("Research status", latest.get("status", "Unavailable")),
        ("Held-out observations", len(predictions)),
        ("Hypothetical positions", sim.get("n_trades", 0))])
    feature_table = table(pd.DataFrame(latest.get("sensitivity", [])))
    ledger_view = ledger.reset_index()
    html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>XAU/USD M15 Research Bot — {escape(banner)}</title>
<style>
:root{{color-scheme:dark;--bg:#10141b;--panel:#171e28;--text:#e8edf4;--muted:#a9b6c6;--accent:#e9bc62;--line:#303946}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:15px/1.65 system-ui,-apple-system,sans-serif}}main{{max-width:1220px;margin:auto;padding:36px 24px 70px}}h1{{font-size:clamp(29px,4vw,46px);line-height:1.12;letter-spacing:-.025em;margin:14px 0}}h2{{font-size:24px;margin-top:34px}}h3{{font-size:17px}}a{{color:var(--accent)}}.eyebrow{{color:var(--accent);letter-spacing:.12em;font-size:12px;font-weight:700}}.banner{{padding:15px 19px;border:1px solid #977439;border-radius:10px;background:#2b2418;color:#f3d394}}.muted{{color:var(--muted);font-size:13px}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;margin:24px 0}}.card{{padding:18px;background:var(--panel);border:1px solid var(--line);border-radius:12px}}.card span{{color:var(--muted);font-size:12px;display:block}}.card strong{{display:block;font-size:19px;margin-top:7px;overflow-wrap:anywhere}}nav{{display:flex;flex-wrap:wrap;gap:8px;border-bottom:1px solid var(--line);padding-bottom:12px;position:sticky;top:0;background:var(--bg);z-index:2}}button{{background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:6px;padding:9px 14px;cursor:pointer}}button.active{{background:var(--accent);color:#171717;font-weight:700}}.tab{{display:none}}.tab.active{{display:block}}table{{width:100%;border-collapse:collapse;font-size:12px}}th,td{{padding:10px 12px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top;overflow-wrap:anywhere;max-width:440px}}th{{background:#222c38;color:#e9bc62}}tr:nth-child(even){{background:#151c25}}.scroll{{overflow:auto;border:1px solid var(--line);border-radius:10px;margin:16px 0}}svg{{width:100%;background:var(--panel);border-radius:10px}}svg text{{fill:var(--muted);font:11px system-ui}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:var(--panel);padding:20px;border:1px solid var(--line);border-radius:10px;font-size:12px}}input{{padding:10px;border-radius:6px;background:var(--panel);border:1px solid var(--line);color:var(--text);width:min(100%,430px)}}details{{margin:20px 0}}summary{{cursor:pointer;color:var(--accent)}}footer{{margin-top:40px;border-top:1px solid var(--line);padding-top:20px;color:var(--muted)}}@media print{{nav{{display:none}}.tab{{display:block}}body{{background:white;color:black}}.muted,svg text{{color:#333;fill:#333}}table,th,td,pre,.card{{background:white;color:black}}}}
</style></head><body><main>
<div class="eyebrow">GOLD / USD · M15 · MCNELIS METHODS</div>
<h1>A testable gold research engine.</h1>
<p>Forecasts, regime models, factor compression, and a cost-aware historical simulator.</p>
<div class="banner"><strong>{escape(banner)}</strong><br>{escape(note)}</div>
<div class="cards">{cards}</div>
<nav aria-label="Report sections"><button class="active" data-tab="overview">Overview</button><button data-tab="models">Model evidence</button><button data-tab="simulation">Simulation & costs</button><button data-tab="ledger">Ledger</button><button data-tab="method">Method & provenance</button></nav>
<section id="overview" class="tab active"><h2>Latest research snapshot</h2>{key_values(latest_small)}
<p class="muted">The direction probability is a model estimate; calibration is not established. Forecasts are not instructions to transact.</p>
{_line_chart(bars['close'], 'Synthetic price path' if synthetic else 'Input gold price history', 'USD per troy ounce; illustrative only' if synthetic else 'USD per troy ounce')}
<h3>Local model sensitivities</h3>{feature_table}<p class="muted">Numerical changes in the fitted forecast, not causal economic effects.</p></section>
<section id="models" class="tab"><h2>Held-out model comparisons</h2>{table(metric_frame)}
<p>Models are predeclared. The ensemble is not selected from the best-performing test-period models. Walk-forward scores are an evaluation history, not a separate forward trial.</p>
<details><summary>Statistical comparisons and diagnostics</summary><pre>{escape(json.dumps(jsonable(metrics),indent=2))}</pre></details>
<h3>Latest model forecasts</h3>{key_values(latest.get('model_predictions_bps', {}))}</section>
<section id="simulation" class="tab"><h2>Hypothetical simulation</h2>{key_values(sim)}
{_line_chart(equity,'Synthetic simulation equity' if synthetic else 'Historical hypothetical equity','Normalized starting equity = 1')}
<h3>Cost sensitivity</h3>{table(pd.DataFrame(payload.get('cost_stress', [])))}
<p>Decisions follow closed bars; fills are modeled at the next open. Bid/ask data are used when supplied. Otherwise spread is a stated assumption. Slippage is charged on each side. Positions crossing a UTC date boundary or a missing interval are excluded; financing and latency are not modeled.</p></section>
<section id="ledger" class="tab"><h2>Historical decision ledger</h2><input id="ledger-filter" placeholder="Filter visible rows by status or reason" aria-label="Filter ledger">
{table(ledger_view, max_rows=300, table_id='ledger-table')}</section>
<section id="method" class="tab"><h2>Data and experiment provenance</h2>{key_values(source)}
<h3>Configuration</h3><pre>{escape(json.dumps(jsonable(payload.get('config',{})),indent=2))}</pre>
<h3>Data-quality notes</h3><ul>{''.join('<li>'+escape(str(w))+'</li>' for w in payload.get('warnings',[]))}</ul>
<details><summary>Fold boundaries and convergence metadata</summary><pre>{escape(json.dumps(jsonable(payload.get('walk_forward',{})),indent=2))}</pre></details>
<p>Book basis: McNelis (2005), Neural Networks in Finance, chapters 2–5 and 9. The original book and third-party market data are not bundled. The README and docs/XAUUSD_M15_Research_Guide.pdf map each model to the book.</p></section>
<footer>For informational and research purposes only. This is not financial advice. Market data may be delayed or inaccurate; verify material information with primary sources. No order-execution capability is included.</footer>
</main><script>
document.querySelectorAll('nav button').forEach(b=>b.addEventListener('click',()=>{{document.querySelectorAll('nav button,.tab').forEach(x=>x.classList.remove('active'));b.classList.add('active');document.getElementById(b.dataset.tab).classList.add('active');}}));
document.getElementById('ledger-filter').addEventListener('input',e=>{{const q=e.target.value.toLowerCase();document.querySelectorAll('#ledger-table tbody tr').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(q));}});
</script></body></html>'''
    (out / "report.html").write_text(html, encoding="utf-8")
    return out / "report.html"
