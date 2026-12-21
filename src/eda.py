"""Exploratory data analysis for 1 Jan 2023 - 30 Nov 2026.

Writes figures to reports/figures/ and a JSON of key numbers to outputs/eda_stats.json.
"""
import json

import holidays
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.tsa.stattools import acf

from data_prep import (
    RAW,
    ROOT,
    analysis_window,
    check_date_format,
    clean_hourly,
    daily_series,
    filled_hours_per_day,
    load_raw,
)

FIG = ROOT / "reports" / "figures"
OUT = ROOT / "outputs"
FIG.mkdir(parents=True, exist_ok=True)
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})
BLUE, ORANGE, GREY = "#2a6fdb", "#e8833a", "#8a8a8a"
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

raw = analysis_window(load_raw())
hourly = clean_hourly(raw)
daily = daily_series(hourly)
stats: dict = {}

# ---------------------------------------------------------------- data quality
stats["date_format_check_full_file"] = check_date_format(pd.read_csv(RAW, usecols=[0], dtype=str).iloc[:, 0])
stats["hours_in_window"] = int(len(raw))
stats["status_counts"] = hourly["status"].value_counts().to_dict()
stats["nan_hours_raw"] = int(raw["total"].isna().sum())
stats["total_equals_west_plus_east"] = bool(
    ((raw["total"] - raw["west"] - raw["east"]).abs().fillna(0) == 0).all())
zero_days = (raw["total"].resample("D").sum(min_count=1) == 0)
stats["all_zero_days"] = [d.strftime("%Y-%m-%d") for d in zero_days[zero_days].index]
wk_rush = raw[(raw.index.dayofweek < 5) & (raw.index.hour == 17)]["total"]
wk_rush_ok = wk_rush.drop(hourly.index[hourly.status == "false_zero_filled"], errors="ignore")
stats["weekday_5pm_min_excluding_outage"] = float(wk_rush_ok.min())
stats["weekday_5pm_min_date"] = wk_rush_ok.idxmin().strftime("%Y-%m-%d")
# days whose 24 hourly counts exactly repeat another day (a sign of copied data)
by_day = raw["total"].groupby([raw.index.normalize(), raw.index.hour]).first().unstack().dropna()
by_day = by_day[by_day.sum(axis=1) > 0]
stats["days_identical_to_another_day"] = [d.strftime("%Y-%m-%d") for d in
                                          by_day.index[by_day.duplicated(keep=False)]]

fig, ax = plt.subplots(figsize=(10, 3.2))
seg = raw.loc["2026-11-06":"2026-11-24", "total"]
ax.plot(seg.index, seg, color=GREY, lw=0.8, label="raw (zeros = outage)")
ax.plot(seg.index, hourly.loc[seg.index, "total"].where(
    hourly.loc[seg.index, "status"] == "false_zero_filled"), color=ORANGE, lw=0.9,
    label="seasonal-median fill")
ax.set_title("Counter outage 13-18 Nov 2026: recorded as zeros, treated as missing")
ax.set_ylabel("riders / hour")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "01_outage_fill.png")
plt.close(fig)

# ------------------------------------------------ effect of the cleaning steps
filled_days = filled_hours_per_day(hourly) > 0
stats["filled_days"] = [d.strftime("%Y-%m-%d") for d in filled_days.index[filled_days]]
stats["lowest_day_without_filled_hours"] = int(daily[~filled_days].min())
stats["mean_daily_2026_without_filled_days"] = round(float(daily[~filled_days].loc["2026"].mean()))
stats["mean_last_28_days_clean_vs_raw_zeros"] = [
    round(float(daily.iloc[-28:].mean())), round(float(raw["total"].resample("D").sum().iloc[-28:].mean()))]
extra = hourly["total"].resample("D").sum() - daily
stats["interpolated_dst_hour_riders"] = {d.strftime("%Y-%m-%d"): int(v) for d, v in extra[extra > 0].items()}
fall_back = pd.to_datetime(["2023-11-05", "2024-11-03", "2025-11-02", "2026-11-01"])
stats["count_at_1am_on_autumn_clock_change"] = {
    d.strftime("%Y-%m-%d"): int(raw["total"][d + pd.Timedelta(hours=1)]) for d in fall_back}

# --------------------------------------------------------------- level & trend
roll = daily.rolling(28, center=True).mean()
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(daily.index, daily, color=BLUE, alpha=0.25, lw=0.6, label="daily total")
ax.plot(roll.index, roll, color=BLUE, lw=1.8, label="28-day mean")
ax.set_title("Daily crossings, Jan 2023 - Nov 2026")
ax.set_ylabel("riders / day")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "02_daily_series.png")
plt.close(fig)

yearly = daily.groupby(daily.index.year).mean().round(0)
stats["mean_daily_by_year"] = {int(k): float(v) for k, v in yearly.items()}
jan_nov = daily[daily.index.month <= 11]
stats["mean_daily_jan_nov_by_year"] = {int(k): float(v) for k, v in
                                       jan_nov.groupby(jan_nov.index.year).mean().round(0).items()}

jan_sep = daily[daily.index.month <= 9]
quarterly = jan_sep.groupby([jan_sep.index.year, jan_sep.index.quarter]).mean()
stats["mean_daily_q1_to_q3"] = {f"{y}-Q{q}": round(float(v)) for (y, q), v in quarterly.items()}
oct_nov = daily[daily.index.month.isin([10, 11])]
stats["mean_daily_oct_nov_by_year"] = {int(k): round(float(v)) for k, v in
                                       oct_nov.groupby(oct_nov.index.year).mean().items()}

# -------------------------------------------------------------- annual season
monthly = daily.groupby([daily.index.year, daily.index.month]).mean().unstack(0)
fig, ax = plt.subplots(figsize=(7, 3.4))
for i, y in enumerate(monthly.columns):
    ax.plot(monthly.index, monthly[y], marker="o", ms=3, label=str(y),
            color=plt.cm.Blues(0.4 + 0.2 * i))
ax.set_xticks(range(1, 13))
ax.set_xlabel("month")
ax.set_ylabel("mean riders / day")
ax.set_title("Annual seasonality: summer is about 2.4x winter")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "03_monthly_by_year.png")
plt.close(fig)
mm = daily.groupby(daily.index.month).mean()
stats["mean_daily_by_month"] = {int(k): round(float(v)) for k, v in mm.items()}
stats["summer_winter_ratio"] = round(float(mm.loc[[6, 7, 8]].mean() / mm.loc[[12, 1, 2]].mean()), 2)

# ------------------------------------------------------------- weekly pattern
dow_by_year = daily.groupby([daily.index.year, daily.index.dayofweek]).mean().unstack(0)
dow_by_year.index = DOW
stats["mean_daily_by_weekday_by_year"] = {int(y): {d: round(float(v)) for d, v in dow_by_year[y].items()}
                                          for y in dow_by_year.columns}
fig, ax = plt.subplots(figsize=(7, 3.4))
dow_by_year.plot(kind="bar", ax=ax, color=[plt.cm.Blues(0.4 + 0.2 * i) for i in range(4)], width=0.8)
ax.set_title("Weekly pattern: Tue-Thu peak, lower on Fridays and weekends")
ax.set_ylabel("mean riders / day")
ax.tick_params(axis="x", rotation=0)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "04_weekday_by_year.png")
plt.close(fig)

# --------------------------------------------------------------- daily profile
h = hourly["total"]
prof = h.groupby([h.index.dayofweek >= 5, h.index.hour]).mean().unstack(0)
prof.columns = ["weekday", "weekend"]
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(prof.index, prof["weekday"], color=BLUE, lw=2, label="Mon-Fri")
ax.plot(prof.index, prof["weekend"], color=ORANGE, lw=2, label="Sat-Sun")
ax.set_xticks(range(0, 24, 2))
ax.set_xlabel("hour of day")
ax.set_ylabel("mean riders / hour")
ax.set_title("Commuter peaks at 8 am and 5 pm on weekdays; a midday hump at weekends")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "05_hourly_profile.png")
plt.close(fig)
stats["weekday_peak_hours"] = [int(x) for x in prof["weekday"].nlargest(2).index]
# direction: AM peak west vs east
am = raw[(raw.index.dayofweek < 5) & (raw.index.hour == 8)][["west", "east"]].mean()
pm = raw[(raw.index.dayofweek < 5) & (raw.index.hour == 17)][["west", "east"]].mean()
stats["weekday_8am_west_east"] = am.round(0).to_dict()
stats["weekday_5pm_west_east"] = pm.round(0).to_dict()

# -------------------------------------------------------------- holidays
us = holidays.US(years=range(2023, 2027))
hol = daily[[d in us for d in daily.index.date]]
same_dow = []
for d, v in hol.items():
    ref = daily.reindex([d - pd.Timedelta(weeks=k) for k in (1, 2)] +
                        [d + pd.Timedelta(weeks=k) for k in (1, 2)]).median()
    same_dow.append({"date": d.strftime("%Y-%m-%d"), "holiday": us.get(d.date()),
                     "total": int(v), "pct_vs_same_weekday": round(100 * (v / ref - 1))})
stats["holidays"] = same_dow

# -------------------------------------------------- Nov/Dec around forecast window
win = []
for y in (2023, 2024, 2025):
    s = daily.loc[f"{y}-11-01":f"{y}-12-14"]
    win.append(s.rename(y).reset_index(drop=True))
stats["mean_daily_1_7_dec"] = {y: round(float(daily.loc[f"{y}-12-01":f"{y}-12-07"].mean())) for y in (2023, 2024, 2025)}
stats["mean_daily_17_30_nov"] = {y: round(float(daily.loc[f"{y}-11-17":f"{y}-11-30"].mean()))
                                 for y in (2023, 2024, 2025, 2026)}
stats["dec1_7_over_nov17_30"] = {y: round(stats["mean_daily_1_7_dec"][y] / stats["mean_daily_17_30_nov"][y], 3)
                                 for y in (2023, 2024, 2025)}

fig, ax = plt.subplots(figsize=(10, 3.4))
for y, c in zip((2023, 2024, 2025, 2026), [plt.cm.Blues(0.45), plt.cm.Blues(0.65), plt.cm.Blues(0.85), ORANGE]):
    s = daily.loc[f"{y}-11-01":f"{y}-12-14"]
    ax.plot((s.index - pd.Timestamp(f"{y}-11-01")).days, s.values, label=str(y), color=c,
            lw=2 if y == 2026 else 1.2)
ax.axvspan(30, 36.9, color=GREY, alpha=0.15)
ax.text(30.3, ax.get_ylim()[1] * 0.92, "1-7 Dec", fontsize=8)
ax.set_xlabel("days since 1 Nov")
ax.set_ylabel("riders / day")
ax.set_title("November and December in each year, with a dip at Thanksgiving")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "06_nov_dec_by_year.png")
plt.close(fig)

# -------------------------------------------------------------- autocorrelation
a = acf(daily, nlags=28)
stats["acf_daily_lag1_lag7_lag14"] = [round(float(a[1]), 3), round(float(a[7]), 3), round(float(a[14]), 3)]
fig, ax = plt.subplots(figsize=(7, 3))
ax.bar(range(len(a)), a, color=[ORANGE if k % 7 == 0 and k else BLUE for k in range(len(a))])
ax.set_xlabel("lag (days)")
ax.set_title("Autocorrelation of daily totals: spikes every 7 days")
fig.tight_layout()
fig.savefig(FIG / "07_acf.png")
plt.close(fig)

# -------------------------------------------------- day-to-day volatility
resid = daily / daily.groupby([daily.index.year, daily.index.month, daily.index.dayofweek]).transform("median")
stats["day_vs_month_weekday_median_pct_abs_dev"] = round(float((resid - 1).abs().median() * 100), 1)
stats["share_days_more_than_30pct_below_typical"] = round(float((resid < 0.7).mean() * 100), 1)
stats["dec_cv_pct"] = round(float((resid[resid.index.month == 12] - 1).std() * 100), 1)
stats["jul_cv_pct"] = round(float((resid[resid.index.month == 7] - 1).std() * 100), 1)
low = daily[resid < 0.5].sort_values().head(8)
stats["lowest_ratio_days"] = {d.strftime("%Y-%m-%d"): int(v) for d, v in low.items()}

# sidewalk split drift
split = (raw["west"].resample("QS").sum() / raw["total"].resample("QS").sum()).round(3)
for label, part in (("before", raw.loc[:"2025-06-30"]), ("from", raw.loc["2025-07-01":])):
    rush = part[part.index.dayofweek < 5]
    share = {f"{hr}h": rush[rush.index.hour == hr][["west", "total"]].sum() for hr in (8, 17)}
    stats[f"weekday_west_share_{label}_2025_07_01"] = {k: round(float(v["west"] / v["total"]), 2)
                                                       for k, v in share.items()}
for day in ("2025-06-30", "2025-07-01"):
    stats[f"west_share_{day}"] = round(float(raw.loc[day, "west"].sum() / raw.loc[day, "total"].sum()), 2)
stats["west_share_by_quarter"] = {d.strftime("%Y-Q") + str((d.month - 1) // 3 + 1): float(v) for d, v in split.items()}

(OUT / "eda_stats.json").write_text(json.dumps(stats, indent=2, default=str))
print(json.dumps(stats, indent=1, default=str))
