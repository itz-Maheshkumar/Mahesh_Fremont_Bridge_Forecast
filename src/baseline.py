"""Seasonal naive baseline and the rolling backtest used to score every model.

The brief's baseline forecasts each day as the count on the same weekday last week.

Two rules keep the backtest honest around the November 2026 sensor outage:
  * each forecast sees the series rebuilt from data up to its own origin, so a filled
    gap never contains information from after the forecast was made;
  * days with filled hours are not scored, because their true counts are unknown.
"""
import numpy as np
import pandas as pd

from data_prep import analysis_window, clean_hourly, daily_series, load_raw

H = 7
WEEKLY_ORIGINS = pd.date_range(end="2026-11-23", periods=52, freq="7D")
DEC_ORIGINS = pd.DatetimeIndex(["2023-11-30", "2024-11-30", "2025-11-30"])


def seasonal_naive(y: pd.Series, o: pd.Timestamp) -> np.ndarray:
    """Same weekday last week."""
    return np.array([y[o + pd.Timedelta(days=h - 7)] for h in range(1, H + 1)])


def snaive_4wk(y: pd.Series, o: pd.Timestamp) -> np.ndarray:
    """Median of the same weekday over the last 4 weeks."""
    return np.array([np.median([y[o + pd.Timedelta(days=h - 7 * k)] for k in range(1, 5)])
                     for h in range(1, H + 1)])


def series_as_of(raw: pd.DataFrame, o: pd.Timestamp) -> pd.Series:
    """Daily totals cleaned using only the hours up to the end of day `o`."""
    return daily_series(clean_hourly(raw.loc[:o + pd.Timedelta(hours=23)]))


def observed_daily(raw: pd.DataFrame) -> pd.Series:
    """Daily totals with NaN on days that contain any filled hour."""
    hourly = clean_hourly(raw)
    filled = hourly["status"].isin(["missing_filled", "false_zero_filled"])
    return daily_series(hourly).mask(filled.groupby(filled.index.normalize()).any())


def metrics(actual, pred) -> dict:
    err = pred - actual
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "MAPE": float(np.mean(np.abs(err) / actual) * 100),
            "Bias": float(np.mean(err)), "days": len(err)}


def backtest(raw: pd.DataFrame, origins: pd.DatetimeIndex, models: dict) -> pd.DataFrame:
    """Score each model, a function of (series, origin), over the 7 days after each origin."""
    actual = observed_daily(raw)
    recs = []
    for o in sorted(origins, reverse=True):  # newest first, so a model can reuse its training table
        y = series_as_of(raw, o)
        for name, forecast in models.items():
            for h, p in enumerate(forecast(y, o), start=1):
                t = o + pd.Timedelta(days=h)
                recs.append({"origin": o, "h": h, "date": t, "model": name, "actual": actual[t], "pred": p})
    bt = pd.DataFrame(recs).dropna(subset=["actual"])
    return bt.sort_values(["origin", "model", "h"], ignore_index=True)


def summarise(bt: pd.DataFrame) -> pd.DataFrame:
    rows = {m: metrics(g.actual.values, g.pred.values) for m, g in bt.groupby("model")}
    s = pd.DataFrame(rows).T.sort_values("MAE")
    s["MAE_skill_vs_baseline_%"] = (1 - s["MAE"] / s.loc["seasonal_naive", "MAE"]) * 100
    return s


if __name__ == "__main__":
    raw = analysis_window(load_raw())
    simple = {"seasonal_naive": seasonal_naive, "snaive_4wk": snaive_4wk}
    print("52 weekly forecasts\n", summarise(backtest(raw, WEEKLY_ORIGINS, simple)).round(1))
    print("\n1-7 December 2023-2025\n", summarise(backtest(raw, DEC_ORIGINS, simple)).round(1))
