"""Optional task: hourly forecast for 1-7 December 2026.

Each day's forecast from the daily model is split over 24 hours, using the average share of
riders per hour on the same weekday in the last 8 weeks. The baseline is the same hour last week.
Run src/evaluate.py and src/forecast.py first. Writes the hourly CSV, a results JSON and figure 11.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_prep import ROOT, analysis_window, clean_hourly, load_raw
from model import calendar

FIG = ROOT / "reports" / "figures"
OUT = ROOT / "outputs"
ORIGIN = pd.Timestamp("2026-11-30")
WEEKS = 8
FILLED = ["missing_filled", "false_zero_filled"]


def day_table(hourly: pd.DataFrame, column: str = "total") -> pd.DataFrame:
    """One row per day, one column per hour."""
    return hourly[column].groupby([hourly.index.normalize(), hourly.index.hour]).first().unstack()


def is_special(days: pd.DatetimeIndex) -> np.ndarray:
    cal = calendar(days)
    return ((cal["holiday"] == 1) | (cal["thanksgiving_fri"] == 1)).values


def hourly_shares(hourly: pd.DataFrame, target: pd.Timestamp) -> np.ndarray:
    """Share of the day's riders in each hour. `hourly` must end at the forecast origin."""
    recent = hourly.iloc[-24 * 7 * WEEKS:]
    days = day_table(recent)
    filled = day_table(recent.assign(filled=recent["status"].isin(FILLED)), "filled").any(axis=1)
    normal = days[~filled.values & ~is_special(days.index)]
    # people ride at weekend hours on a public holiday, so holidays borrow the Sunday shape
    weekday = 6 if is_special(pd.DatetimeIndex([target]))[0] else target.dayofweek
    total = normal[normal.index.dayofweek == weekday].sum()
    return (total / total.sum()).values


def split_days(hourly: pd.DataFrame, daily: pd.Series) -> pd.DataFrame:
    """Hourly forecast and same-hour-last-week baseline for each day in `daily`."""
    parts = []
    for day, total in daily.items():
        hours = pd.date_range(day, periods=24, freq="h")
        parts.append(pd.DataFrame({
            "datetime": hours, "forecast": total * hourly_shares(hourly, day),
            "seasonal_naive": hourly["total"].reindex(hours - pd.Timedelta(days=7)).values}))
    return pd.concat(parts, ignore_index=True)


def backtest(raw: pd.DataFrame, daily_bt: pd.DataFrame) -> pd.DataFrame:
    """Split the daily backtest forecasts, using only the hours known at each origin."""
    truth = clean_hourly(raw)
    actual = truth["total"].where(truth["status"] == "observed")
    parts = []
    for origin, week in daily_bt.groupby("origin"):
        known = clean_hourly(raw.loc[:origin + pd.Timedelta(hours=23)])
        parts.append(split_days(known, week.set_index("date")["pred"]))
    bt = pd.concat(parts, ignore_index=True)
    bt["actual"] = actual.reindex(bt["datetime"]).values
    return bt.dropna(subset=["actual"])


def score(bt: pd.DataFrame) -> dict:
    out = {}
    for m in ("forecast", "seasonal_naive"):
        err = bt[m] - bt["actual"]
        out[m] = {"MAE": round(float(err.abs().mean()), 1), "RMSE": round(float(np.sqrt((err ** 2).mean())), 1),
                  # total error over total riders; MAPE breaks down when a night hour has 0 riders
                  "WAPE_%": round(float(err.abs().sum() / bt["actual"].sum() * 100), 1), "hours": len(bt)}
    return out


def groups(t: pd.Series) -> list:
    return [(t.dt.dayofweek >= 5).rename("weekend"), t.dt.hour.rename("hour")]


def main():
    raw = analysis_window(load_raw())
    best = json.loads((OUT / "model_comparison.json").read_text())["best_model"]
    scores, frames = {}, {}
    for label, name in (("52_weeks", "backtest_52wk.csv"), ("early_december", "backtest_early_dec.csv")):
        daily_bt = pd.read_csv(OUT / name, parse_dates=["origin", "date"])
        frames[label] = backtest(raw, daily_bt[daily_bt.model == best])
        scores[label] = score(frames[label])
        print(label, json.dumps(scores[label], indent=1))
    bt = frames["52_weeks"]

    daily = pd.read_csv(OUT / "forecast_2026-12-01_to_07.csv", parse_dates=["date"]).set_index("date")["forecast"]
    fc = split_days(clean_hourly(raw.loc[:ORIGIN + pd.Timedelta(hours=23)]), daily)
    # 80% interval: spread of actual / forecast in the backtest, by hour, weekdays and weekends apart
    q = (bt["actual"] / bt["forecast"]).groupby(groups(bt["datetime"])).quantile([0.1, 0.9]).unstack()
    ratio = q.loc[list(zip(*groups(fc["datetime"])))]
    fc["lower_80"] = fc["forecast"] * ratio[0.1].values
    fc["upper_80"] = fc["forecast"] * ratio[0.9].values
    numbers = ["forecast", "lower_80", "upper_80", "seasonal_naive"]
    fc = fc[["datetime", *numbers]]
    fc[numbers] = fc[numbers].round().astype(int)
    fc.to_csv(OUT / "forecast_hourly_2026-12-01_to_07.csv", index=False)
    (OUT / "hourly_results.json").write_text(json.dumps({"daily_model": best, "backtest": scores}, indent=2))

    by_day = fc.groupby(fc["datetime"].dt.normalize())["forecast"].sum()
    print("hourly sum minus daily forecast:", (by_day - daily).tolist())
    print(fc.loc[fc.groupby(fc["datetime"].dt.normalize())["forecast"].idxmax()].to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.fill_between(fc["datetime"], fc["lower_80"], fc["upper_80"], color="#2a6fdb", alpha=0.15, label="80% interval")
    ax.plot(fc["datetime"], fc["forecast"], color="#2a6fdb", lw=1.8, label="hourly forecast")
    ax.plot(fc["datetime"], fc["seasonal_naive"], color="#e8833a", lw=1.2, ls="--", label="same hour last week")
    ax.set_ylabel("riders / hour")
    ax.set_title("Hourly forecast for 1-7 December 2026")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "11_hourly_forecast.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
