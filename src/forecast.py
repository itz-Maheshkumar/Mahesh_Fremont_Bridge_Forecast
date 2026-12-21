"""Task 2: forecast daily Total crossings for 1-7 December 2026.

Uses the best model from src/evaluate.py, which must be run first. Writes the forecast
CSV, outputs/forecast_results.json and figure 08.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from baseline import H, seasonal_naive, snaive_4wk
from data_prep import ROOT, clean_hourly, daily_series, filled_hours_per_day
from model import FEATURES, LGBDirect, ets

FIG = ROOT / "reports" / "figures"
OUT = ROOT / "outputs"
ORIGIN = pd.Timestamp("2026-11-30")
BLUE, ORANGE, GREY = "#2a6fdb", "#e8833a", "#8a8a8a"


def interval_ratios(bt: pd.DataFrame, model: str) -> tuple[pd.DataFrame, float]:
    """10th and 90th percentile of actual / forecast by horizon, and their coverage.

    Coverage is out of sample: each backtest week is checked against limits set on the other weeks.
    """
    sel = bt[bt.model == model].assign(ratio=lambda d: d.actual / d.pred)

    def limits(d):
        return d.groupby("h").ratio.quantile([0.1, 0.9]).unstack()

    inside = []
    for origin, week in sel.groupby("origin"):
        q = limits(sel[sel.origin != origin])
        inside.append(week.ratio.between(week.h.map(q[0.1]), week.h.map(q[0.9])))
    return limits(sel), float(pd.concat(inside).mean())


def main():
    best = json.loads((OUT / "model_comparison.json").read_text())["best_model"]
    bt = pd.read_csv(OUT / "backtest_52wk.csv")
    hourly = clean_hourly()
    y = daily_series(hourly).loc[:ORIGIN]
    filled = filled_hours_per_day(hourly)
    lgbm = LGBDirect(filled.index[filled > 0])

    fc = pd.DataFrame({"date": pd.date_range(ORIGIN + pd.Timedelta(days=1), periods=H, freq="D")})
    fc["weekday"] = fc.date.dt.day_name()
    for name, model in {"seasonal_naive": seasonal_naive, "snaive_4wk": snaive_4wk, "ets": ets, "lgbm": lgbm}.items():
        fc[name] = model(y, ORIGIN)
    q, coverage = interval_ratios(bt, best)
    fc["forecast"] = fc[best]
    fc["lower_80"] = fc["forecast"] * q[0.1].values
    fc["upper_80"] = fc["forecast"] * q[0.9].values
    numbers = fc.columns[2:]
    fc[numbers] = fc[numbers].round().astype(int)

    fig, ax = plt.subplots(figsize=(10, 3.6))
    hist = y.loc["2026-10-01":]
    ax.plot(hist.index, hist.values, color=GREY, lw=1.2, label="actual (outage days filled)")
    ax.fill_between(fc.date, fc.lower_80, fc.upper_80, color=BLUE, alpha=0.15, label="80% interval")
    ax.plot(fc.date, fc.forecast, color=BLUE, lw=2, marker="o", ms=4, label=f"forecast ({best})")
    ax.plot(fc.date, fc.seasonal_naive, color=ORANGE, lw=1.4, ls="--", marker="x", ms=4, label="seasonal naive baseline")
    ax.axvline(ORIGIN + pd.Timedelta(hours=12), color=GREY, lw=0.8, ls=":")
    ax.set_ylabel("riders / day")
    ax.set_title("Forecast for 1-7 December 2026")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "08_forecast.png")
    plt.close(fig)

    fc["date"] = fc.date.dt.strftime("%Y-%m-%d")
    fc.to_csv(OUT / "forecast_2026-12-01_to_07.csv", index=False)
    importance = pd.Series(lgbm.model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    results = {"model": best,
               "interval_80_ratio_quantiles_by_h": q.round(3).to_dict(orient="index"),
               "interval_80_out_of_sample_coverage": round(coverage, 3),
               "lgbm_feature_importance": {k: int(v) for k, v in importance.items()},
               "forecast": fc.to_dict(orient="records")}
    (OUT / "forecast_results.json").write_text(json.dumps(results, indent=2))
    print(fc.to_string(index=False), f"\n80% interval coverage on held-out weeks: {coverage:.0%}")


if __name__ == "__main__":
    main()
