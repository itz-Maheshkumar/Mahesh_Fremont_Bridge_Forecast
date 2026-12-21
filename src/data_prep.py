"""Load, clean and impute the Fremont Bridge counter data.

Missing-value policy (see reports/insights_report.md for the evidence):

1. Daylight-saving "spring forward" hours (one per March) do not exist in local
   time, so the counter can never record them. They are not lost riders. For the
   hourly series we fill them by linear interpolation; they add nothing to daily
   totals.
2. Genuine gaps (NaN), e.g. 18 Apr 2023 00:00-10:00, are filled with the median
   of the same hour on the same weekday in the 4 weeks before and the 4 weeks
   after (a "seasonal median" fill). This keeps the daily and weekly shape.
3. Counter outages recorded as zero. 13-17 Nov 2026 and the morning of
   18 Nov 2026 show 0 in every hour, including weekday rush hours. The lowest
   other weekday 5 pm count in the window is 6 (Christmas Day 2023), and no other
   day is all zero. These are treated as missing counts, not as real traffic, so we set them to NaN and then fill
   them like rule 2.

The fills in rules 2 and 3 use weeks on both sides of a gap. That is right for
describing the past, but a backtest must rebuild the series from data up to each
forecast origin only, and must not score filled days as if they were observed.

Only the Total column is used downstream, as the brief requires.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "fremont_bridge_hourly.csv"
START, END = "2023-01-01", "2026-11-30 23:00"


DATE_FORMAT = "%m/%d/%Y %I:%M:%S %p"
DATE_PATTERN = r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2} (AM|PM)$"


def check_date_format(dates: pd.Series) -> dict:
    """Validate the raw Date strings before parsing.

    The portal export uses one format, MM/DD/YYYY hh:mm:ss AM/PM. Opening the CSV in
    Excel with a DD/MM locale can make dates look mixed (days <= 12 become real dates,
    the rest stay text) and can hide AM/PM, so we check the raw text, not a spreadsheet view.
    Any row that does not match is reported and the run stops.
    """
    s = dates.astype(str)
    bad = s[~s.str.match(DATE_PATTERN)]
    report = {"rows": int(len(s)), "rows_matching_format": int(len(s) - len(bad)),
              "rows_with_AM": int(s.str.endswith("AM").sum()),
              "rows_with_PM": int(s.str.endswith("PM").sum()),
              "nonconforming_examples": bad.head(10).tolist()}
    if len(bad):
        raise ValueError(f"{len(bad)} Date values do not match {DATE_FORMAT}: {report['nonconforming_examples']}")
    return report


def load_raw(path: Path = RAW) -> pd.DataFrame:
    # thousands="," handles the 4 counts written like "1,071" (all in 2019)
    df = pd.read_csv(path, thousands=",", dtype={0: str})
    df.columns = ["date", "total", "west", "east"]
    df["date"] = df["date"].str.strip()
    check_date_format(df["date"])
    # strict format: errors raise instead of silently guessing day/month order
    df["date"] = pd.to_datetime(df["date"], format=DATE_FORMAT)
    # The export has one row per local hour, also on the autumn clock-change days, so nothing
    # has to be merged. If a future export repeats a timestamp, stop instead of dropping counts.
    dup = df["date"].duplicated(keep=False)
    if dup.any():
        raise ValueError(f"{int(dup.sum())} rows share a timestamp, e.g. {df.loc[dup, 'date'].iloc[0]}")
    return df.sort_values("date").set_index("date")


def analysis_window(df: pd.DataFrame) -> pd.DataFrame:
    """Restrict to the brief's window and put it on a complete hourly grid."""
    grid = pd.date_range(START, END, freq="h")
    return df.loc[START:END].reindex(grid)


def flag_false_zeros(total: pd.Series, min_run: int = 6) -> pd.Series:
    """Mark runs of >= min_run consecutive zero hours that touch daytime
    (07:00-19:00). Overnight zeros (2-4 am) are real and are left alone."""
    is_zero = total.eq(0)
    run_id = (is_zero != is_zero.shift()).cumsum()
    flag = pd.Series(False, index=total.index)
    for _, idx in total[is_zero].groupby(run_id[is_zero]).groups.items():
        hours = pd.DatetimeIndex(idx).hour
        if len(idx) >= min_run and ((hours >= 7) & (hours <= 19)).any():
            flag.loc[idx] = True
    return flag


def seasonal_median_fill(s: pd.Series, weeks: int = 4) -> pd.Series:
    """Fill NaN with the median of the same hour-of-week in +/- `weeks` weeks."""
    out = s.copy()
    for ts in s.index[s.isna()]:
        donors = [ts + pd.Timedelta(weeks=k) for k in range(-weeks, weeks + 1) if k]
        vals = s.reindex(donors).dropna()
        if len(vals):
            out.loc[ts] = vals.median()
    return out


def clean_hourly(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return the hourly Total series with a column saying how each value was treated."""
    if df is None:
        df = analysis_window(load_raw())
    total = df["total"].astype(float)
    status = pd.Series("observed", index=total.index)

    dst = total.isna() & (total.index.month == 3) & (total.index.hour == 2)
    false_zero = flag_false_zeros(total)
    gap = total.isna() & ~dst

    status[dst] = "dst_nonexistent_hour"
    status[gap] = "missing_filled"
    status[false_zero] = "false_zero_filled"

    work = total.mask(false_zero)
    work[dst] = np.nan
    # seasonal fill for gaps and outage zeros (not DST hours)
    filled = seasonal_median_fill(work.mask(dst, 0.0)).where(~dst)
    filled = filled.interpolate(limit=2)  # the DST hours
    return pd.DataFrame({"total": filled.round(), "raw_total": total, "status": status})


def daily_series(hourly: pd.DataFrame | None = None) -> pd.Series:
    if hourly is None:
        hourly = clean_hourly()
    # DST hours are not real hours, so they do not count towards the day
    h = hourly["total"].where(hourly["status"] != "dst_nonexistent_hour", 0.0)
    daily = h.resample("D").sum()
    daily.name = "total"
    return daily


def filled_hours_per_day(hourly: pd.DataFrame) -> pd.Series:
    """How many hours of each day are estimates (0 = every hour was observed)."""
    filled = hourly["status"].isin(["missing_filled", "false_zero_filled"])
    return filled.resample("D").sum().astype(int).rename("filled_hours")


if __name__ == "__main__":
    hourly = clean_hourly()
    print(hourly["status"].value_counts())
    daily = daily_series(hourly)
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    daily.to_frame().join(filled_hours_per_day(hourly)).to_csv(out / "daily_total_clean.csv", index_label="date")
    hourly.to_csv(out / "hourly_total_clean.csv", index_label="date")
    print(daily.loc["2026-11-10":"2026-11-20"])
