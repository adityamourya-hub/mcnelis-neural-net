"""Rebuild the README figures and docs/figures/real_run_summary.json from a finished `xaubot run`.

    pip install matplotlib
    python scripts/make_readme_figures.py outputs/real data/xauusd_m15_2012_2022.csv docs/figures

Each chart is written twice, -light.png and -dark.png, so GitHub can match the reader's theme.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

run, bars_csv, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2", s1="#257de0", s2="#f47230"),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747", s1="#338ced", s2="#e76624"),
}

metrics = json.loads((run / "metrics.json").read_text())
pred = pd.read_csv(run / "predictions.csv", parse_dates=["timestamp"])
bars = pd.read_csv(bars_csv, parse_dates=["timestamp"])


def frame(t, title, subtitle, figsize=(9, 4.6)):
    fig, ax = plt.subplots(figsize=figsize, dpi=160)
    fig.patch.set_facecolor(t["surface"]); ax.set_facecolor(t["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])
    ax.tick_params(colors=t["ink2"], labelsize=9, length=0)
    ax.grid(axis="y", color=t["grid"], linewidth=0.8); ax.set_axisbelow(True)
    fig.text(0.06, 0.95, title, color=t["ink"], fontsize=13, fontweight="bold", ha="left", va="top")
    fig.text(0.06, 0.885, subtitle, color=t["ink2"], fontsize=9.5, ha="left", va="top")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.12)
    return fig, ax


def save(fig, name, mode):
    fig.savefig(out / f"{name}-{mode}.png", facecolor=fig.get_facecolor())
    plt.close(fig)


# 1. the market the models had to live through
daily = bars.set_index("timestamp").close.resample("1D").last().dropna()
lo_t, hi_t = daily.idxmin(), daily.idxmax()
for mode, t in THEMES.items():
    fig, ax = frame(t, "Ten years of XAU/USD on 15-minute bars",
                    f"Broker MT5 candles, May 2012 to March 2022: {len(bars):,} bars, daily close shown. USD per troy ounce.")
    ax.plot(daily.index, daily.values, color=t["s1"], linewidth=1.6)
    for ts, xy, ha in ((lo_t, (10, -4), "left"), (hi_t, (-10, 4), "right")):
        v = daily[ts]
        ax.scatter([ts], [v], s=28, color=t["s1"], edgecolor=t["surface"], linewidth=1.5, zorder=3)
        ax.annotate(f"${v:,.0f}  {ts:%b %Y}", (ts, v), xytext=xy, textcoords="offset points",
                    color=t["ink"], fontsize=9, va="center", ha=ha)
    ax.set_ylim(950, daily.max() * 1.04)
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("${x:,.0f}"))
    save(fig, "price", mode)

# 2. squared-error skill against a forecast of zero
models = metrics["forecast_metrics"]["models"]
zero = models["zero"]["rmse_bps"]
labels = {"ridge": "Ridge", "mlp": "MLP (tanh)", "jump": "Jump-connection net", "regime": "Smooth-transition regime net",
          "pca_ridge": "PCA + ridge", "autoencoder_ridge": "Autoencoder + ridge", "ensemble": "Trimmed ensemble"}
rel = pd.Series({labels[k]: 100 * (models[k]["rmse_bps"] / zero - 1) for k in labels}).sort_values()
for mode, t in THEMES.items():
    fig, ax = frame(t, "No model beats a forecast of zero",
                    f"Out-of-sample RMSE vs the zero-return forecast ({zero:.2f} bps), {metrics['forecast_metrics']['n_predictions']:,} forecasts. Right of zero is worse.")
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color=t["grid"], linewidth=0.8)
    y = np.arange(len(rel))
    ax.barh(y, rel.values, height=0.5, color=t["s1"])
    ax.axvline(0, color=t["axis"], linewidth=1)
    for yi, v in zip(y, rel.values):
        ax.text(v + 0.04, yi, f"+{v:.2f}%", va="center", color=t["ink"], fontsize=9)
    ax.set_yticks(y, rel.index, color=t["ink"]); ax.tick_params(axis="y", labelcolor=t["ink"])
    ax.set_xlim(-0.1, rel.max() * 1.18)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.1f}%"))
    fig.subplots_adjust(left=0.27)
    save(fig, "rmse_vs_zero", mode)

# 3. size is forecastable: decile calibration of the absolute-return model
a, f = pred.actual_bps.abs(), pred.abs_forecast_bps
naive = a.shift(2).rolling(960, min_periods=200).mean(); m = naive.notna()
rho_model = f[m].rank().corr(a[m].rank()); rho_naive = naive[m].rank().corr(a[m].rank())
dec = pd.qcut(f, 10, labels=False)
cal = pd.DataFrame({"pred": f.groupby(dec).mean(), "real": a.groupby(dec).mean()})
for mode, t in THEMES.items():
    fig, ax = frame(t, "How far gold will move is forecastable",
                    f"Forecast vs realized mean |15-min return|, by forecast decile. Rank correlation {rho_model:.2f} (trailing-average benchmark: {rho_naive:.2f}).",
                    figsize=(9, 5))
    lim = [0, cal.max().max() * 1.08]
    ax.plot(lim, lim, color=t["ink2"], linewidth=1, linestyle=(0, (4, 3)))
    ax.text(11.2, 11.9, "perfect calibration", color=t["ink2"], fontsize=8.5, ha="right")
    ax.plot(cal.pred, cal.real, color=t["s1"], linewidth=2, marker="o", markersize=7,
            markeredgecolor=t["surface"], markeredgewidth=1.5)
    for i in (0, 9):
        ax.annotate(f"decile {i + 1}: forecast {cal.pred[i]:.1f}, realized {cal.real[i]:.1f} bps", (cal.pred[i], cal.real[i]),
                    xytext=(-12, 10) if i == 9 else (12, -14), textcoords="offset points", color=t["ink"], fontsize=9,
                    ha="right" if i == 9 else "left", va="bottom" if i == 9 else "top")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("forecast |return|, bps", color=t["ink2"], fontsize=9)
    ax.set_ylabel("realized |return|, bps", color=t["ink2"], fontsize=9)
    fig.subplots_adjust(left=0.09, bottom=0.12)
    save(fig, "vol_calibration", mode)

# 4. direction: real edge, wrong order of magnitude
conf = (pred.p_up - 0.5).abs(); gross = np.sign(pred.p_up - 0.5) * pred.actual_bps
cost = metrics["config"]["spread_bps"] + 2 * metrics["config"]["slippage_bps"]
rows = []
for q, name in ((0.0, "All forecasts"), (0.5, "Top 50%"), (0.9, "Top 10%"), (0.99, "Top 1%")):
    s = conf >= conf.quantile(q)
    hit = ((pred.p_up[s] > 0.5) == (pred.actual_bps[s] > 0)).mean()
    rows.append((f"{name}\nhit rate {hit:.1%}", gross[s].mean(), 1.96 * gross[s].std() / np.sqrt(s.sum())))
for mode, t in THEMES.items():
    fig, ax = frame(t, "The direction signal is real, and far too small to trade",
                    f"Mean gross bps per 15-min forecast, by classifier confidence (95% CI), vs a {cost:.1f} bps round trip.")
    x = np.arange(len(rows))
    ax.bar(x, [r[1] for r in rows], width=0.5, color=t["s1"],
           yerr=[r[2] for r in rows], error_kw=dict(ecolor=t["ink2"], elinewidth=1, capsize=3))
    ax.axhline(cost, color=t["s2"], linewidth=2)
    ax.text(-0.25, cost + 0.08, f"round-trip cost {cost:.1f} bps (2.0 spread + 2 × 0.5 slippage)",
            color=t["ink"], fontsize=9, ha="left", va="bottom")
    for xi, r in zip(x, rows):
        ax.text(xi + 0.29, r[1], f"{r[1]:.2f}", color=t["ink"], fontsize=9, va="center")
    ax.axhline(0, color=t["axis"], linewidth=1)
    ax.set_xticks(x, [r[0] for r in rows]); ax.tick_params(axis="x", labelcolor=t["ink"])
    ax.set_ylim(min(0, min(r[1] - r[2] for r in rows)) - 0.1, cost * 1.25)
    ax.set_ylabel("bps", color=t["ink2"], fontsize=9)
    fig.subplots_adjust(bottom=0.17)
    save(fig, "direction_vs_cost", mode)

# 5. intraday seasonality of absolute returns
r = np.log(bars.close).diff() * 1e4
r = r.where(bars.timestamp.diff().dt.total_seconds() == 900)
hourly = r.abs().groupby(bars.timestamp.dt.hour).mean()
for mode, t in THEMES.items():
    fig, ax = frame(t, "When gold moves: the US session dominates",
                    "Mean |15-min close-to-close return| by UTC hour of bar open, 2012 to 2022, bps.")
    ax.bar(hourly.index, hourly.values, width=0.62, color=t["s1"])
    for h in (hourly.idxmax(), hourly.idxmin()):
        ax.text(h, hourly[h] + 0.15, f"{hourly[h]:.1f}", ha="center", va="bottom", color=t["ink"], fontsize=9)
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}:00" for h in range(0, 24, 2)])
    ax.axhline(0, color=t["axis"], linewidth=1)
    ax.set_xlim(-0.6, 23.6)
    save(fig, "intraday_abs_return", mode)

# Ex-ante risk budgeting: scale exposure by 1/forecast |r| (out-of-sample forecasts only).
ret = pred.actual_bps
scaled = ret / f * f.mean()
roll_fixed, roll_scaled = ret.rolling(960).std(), scaled.rolling(960).std()
vol_targeting = {
    "per_decile_std_bps_fixed": ret.groupby(dec).std().round(2).tolist(),
    "per_decile_std_scaled": scaled.groupby(dec).std().round(2).tolist(),
    "top_over_bottom_decile_std_fixed": round(float(ret.groupby(dec).std().iloc[-1] / ret.groupby(dec).std().iloc[0]), 2),
    "top_over_bottom_decile_std_scaled": round(float(scaled.groupby(dec).std().iloc[-1] / scaled.groupby(dec).std().iloc[0]), 2),
    "cv_of_rolling_960_bar_vol_fixed": round(float(roll_fixed.std() / roll_fixed.mean()), 3),
    "cv_of_rolling_960_bar_vol_scaled": round(float(roll_scaled.std() / roll_scaled.mean()), 3),
}

summary = {
    "data": {"source": "github.com/ejtraderLabs/historical-data XAUUSD/XAUUSDm15.csv (Apache-2.0)",
             "bars": len(bars), "first_bar_utc": str(bars.timestamp.iloc[0]), "last_bar_utc": str(bars.timestamp.iloc[-1]),
             "server_clock": "Europe/Athens (EET/EEST), converted to UTC", "quotes": "single price, no bid/ask; spread modeled at 2.0 bps"},
    "walk_forward": {"folds": len(metrics["walk_forward"]["folds"]), "train_window": metrics["config"]["train_window"],
                     "test_block": metrics["config"]["test_size"], "oos_forecasts": metrics["forecast_metrics"]["n_predictions"]},
    "rmse_bps": {k: round(v["rmse_bps"], 4) for k, v in models.items()},
    "mae_bps": {k: round(v["mae_bps"], 4) for k, v in models.items()},
    "directional_accuracy": {k: round(v["directional_accuracy_nonzero_actual"], 4) for k, v in models.items() if k != "zero"},
    "classifier": metrics["forecast_metrics"]["probability_metrics"],
    "classifier_by_confidence": [{"bucket": r[0].split("\n")[0], "hit_rate": r[0].split("hit rate ")[1], "mean_gross_bps": round(r[1], 3), "ci95_halfwidth_bps": round(r[2], 3)} for r in rows],
    "ensemble_vs_ridge": {k: metrics["forecast_metrics"]["ensemble_vs_ridge"][k] for k in ("mean_loss_difference", "hac_pvalue", "bootstrap_ci_95")},
    "abs_return_rank_corr": {"model": round(rho_model, 4), "trailing_960_bar_mean": round(rho_naive, 4)},
    "abs_return_deciles_bps": cal.round(3).to_dict(orient="list"),
    "simulation_1x_costs": {k: metrics["simulation"][k] for k in ("n_trades", "total_return", "max_drawdown", "win_fraction_after_costs")},
    "cost_stress": metrics["cost_stress"],
    "returns_15m": {"std_bps": round(float(r.std()), 3), "mean_abs_bps": round(float(r.abs().mean()), 3), "excess_kurtosis": round(float(r.kurt()), 2),
                    "lag1_autocorr": round(float(r.autocorr(1)), 4), "lag1_autocorr_abs": round(float(r.abs().autocorr(1)), 4),
                    "lag96_autocorr_abs": round(float(r.abs().autocorr(96)), 4)},
    "mean_abs_return_by_utc_hour_bps": hourly.round(2).to_dict(),
    "volatility_targeting": vol_targeting,
}
(out / "real_run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
print(json.dumps(summary["classifier_by_confidence"], indent=1)); print(summary["abs_return_rank_corr"])
