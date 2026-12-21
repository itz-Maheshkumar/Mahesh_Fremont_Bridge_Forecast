# Task 1: Data insights report

**Data:** Fremont Bridge bicycle and scooter counter, City of Seattle open data portal
(source and checksum in [`data/README.md`](../data/README.md)). Hourly counts, 1 January 2023 to 30 November 2026 (34,320 hours, 1,430 days).
Columns: `Total`, `West Sidewalk`, `East Sidewalk`. `Total` equals West + East in every hour.
Code: [`src/data_prep.py`](../src/data_prep.py), [`src/eda.py`](../src/eda.py). The numbers below are in [`outputs/eda_stats.json`](../outputs/eda_stats.json).

## 1. Data format checks and missing values

**Date format.** Every one of the 124,139 rows in the portal CSV uses the same format,
`MM/DD/YYYY hh:mm:ss AM/PM` (62,064 AM, 62,075 PM, 0 non-conforming), checked on the raw text by
`check_date_format()` in `src/data_prep.py`. Dates are then parsed with that exact format, so the run stops
instead of guessing if a row ever differs. Opening the file in Excel with a DD/MM locale makes the dates
*look* mixed: days 1-12 are read as day/month and converted, days 13-31 stay as text, and AM/PM can be
hidden by the display format. We therefore never round-trip the file through a spreadsheet.
Four counts are written with a thousands separator (e.g. `"1,071"`, all in 2019, before the analysis window) and are read as numbers. There are no
duplicate timestamps, including on the autumn clock-change days, where the portal publishes a single row per local hour.
The repeated 1 am hour has one count each year (14, 17, 43 and 120 riders), used as published.

**Missing values.**

| Issue | Hours | Evidence | Treatment | Why |
|---|---|---|---|---|
| Daylight-saving "spring forward" hour (2 am, one Sunday each March) | 4 | Always exactly the 02:00 slot on the DST date | Not counted in daily totals; linearly interpolated in the hourly series and marked `dst_nonexistent_hour`, so summing that file gives 2 to 23 riders more on those 4 days | The hour does not exist in local time, so no rider was missed |
| Real gap, 18 Apr 2023 00:00-10:00 | 11 | NaN in all three columns, counts resume normally at 11:00 | Seasonal-median fill: median of the same hour on the same weekday, 4 weeks either side | Keeps the weekday and hour-of-day shape. A plain interpolation would flatten the 8 am commuter peak |
| **Counter outage recorded as zero**, 13 Nov 2026 to 18 Nov 2026 12:00 | 133 | 5 whole days of 0 in every hour, then 0 until midday on the 18th. No other day in the window is all zero (the lowest has 105 riders), and these zeros include weekday 8 am and 5 pm, which average 369 and 419 riders | Re-coded as missing, then the same seasonal-median fill | Five days without a single rider do not fit the rest of the series. Left in, they would drag the 28-day level down by about 20% and break the seasonal naive baseline right before the forecast window |

Only 148 of 34,320 hours (0.4%) were changed. Zeros between 11 pm and 6 am were left alone: single quiet hours
like these occur throughout the four years.
Outside the outage the lowest weekday 5 pm count is 6, on Christmas Day 2023 (105 riders all day).
2 July and 9 July 2025 have identical counts in all 24 hours. The portal publishes them this way and both are kept.
Seven days contain filled hours (18 Apr 2023 and 13-18 Nov 2026). They are marked in the `filled_hours` column of
`outputs/daily_total_clean.csv`, and the averages below include them. Without them the 2026 mean would be 3,601 instead of 3,585.

![Hourly counts around the outage, with the filled values](figures/01_outage_fill.png)

The outage is the most important data-quality finding: it sits two weeks before the forecast
window, so any method that uses the raw zeros (including the baseline) would be biased low.

## 2. Insights

**1. Ridership is growing fast, and 2026 is a record year.** Mean daily crossings for January to November
were 2,589 (2023), 2,657 (2024), 2,939 (2025) and 3,585 (2026), up 22% on 2025. The first three quarters of 2026
and October to November are each the highest of their kind in the window (Q3: 4,577 per day vs 3,634 in 2025).
A model must therefore follow the *recent level*, not the four-year average.

![Daily crossings with the 28-day mean](figures/02_daily_series.png)

**2. Strong annual seasonality.** Summer months (Jun-Aug) average 2.4 times the winter months (Dec-Feb):
4,062 per day in July against 1,408 in December. December is the quietest month of the year, so the forecast
week falls in the low season. The largest month-to-month drop comes just before it, from October to November.

![Mean daily crossings by month and year](figures/03_monthly_by_year.png)

**3. Weekday traffic follows commuting hours.** Weekday traffic has two peaks, 8 am and 5 pm. Weekends have a single
midday hump. We do not read a commute direction from the sidewalk columns, because their split breaks in
July 2025 (insight 8).

![Mean hourly crossings on weekdays and weekends](figures/05_hourly_profile.png)

**4. The weekly cycle is strong.**
Tuesday to Thursday are the busiest days (about 4,200 per day in 2026). Monday is about 10% lower and
Friday about 20% lower, so it sits between the midweek and weekend levels. Saturday and Sunday are 33-40% lower. Autocorrelation of daily totals is 0.77 at lag 1 and 0.76 at
lag 7, with spikes every 7 days. This is why a "same weekday last week" baseline is a sensible starting
point.

![Mean daily crossings by weekday and year](figures/04_weekday_by_year.png)

![Autocorrelation of daily totals](figures/07_acf.png)

**5. Thanksgiving and Christmas always cut traffic, other holidays vary.** Compared with the same weekday in the
surrounding weeks, Thanksgiving is down 67-80% every year and Christmas Day down 78-94%. Washington's Birthday
(-30% to -57%), Memorial Day (-11% to -72%) and Labor Day (-36% to -45%) are down every year. MLK Day
(+10%, -52%, -54%, -4%) and Veterans Day (-17%, -32%, 0%, +5%) vary from year to year, and Columbus Day is
mixed (-13% to +24%). Independence Day ranges from -73% (2025) to +17% (2026). Thanksgiving 2026
(26 Nov, 765 riders) falls exactly one week before 3 December, so the seasonal naive baseline will copy a
holiday into a normal working day.

**6. Winter days are volatile.** We measured how far each day is from the median for its
month and weekday. In July the spread is 12%, in December it is 37%. 11% of all days are more than 30%
below "typical", and the lowest non-holiday day (13 Jan 2024: 232 riders) fell in winter too.
The dataset has no weather columns, so this report draws no conclusions about weather.

**7. The early-December level is not stable from year to year.** The ratio of mean 1-7 December to mean
17-30 November was 0.74 (2023), 1.27 (2024) and 1.00 (2025). This is why the forecast
comes with an 80% interval.

![November and December crossings in each year](figures/06_nov_dec_by_year.png)

**8. The sidewalk split changed overnight on 1 July 2025, but the Total did not.** The West sidewalk's share of riders
was 62-65% each quarter until Q2 2025, then 28% in Q3 2025, 31% in Q4 2025, 39% in Q1 2026 and 42-44%
from Q2 2026.
The daily share went from 66% on 30 June to 31% on 1 July. On weekdays the West share at 5 pm fell from 74% before
that date to 24% after it. `Total` shows no matching jump, and neither
column has missing hours at that time. The brief asks for `Total`, which this break does not affect.

## 3. What this means for the forecast

* Clean the November 2026 outage before forecasting, or the baseline and any lag features are wrong.
* Use the weekly pattern and the recent level as the main signals, with annual seasonality on top.
* Flag holidays, so that Thanksgiving week is not copied into the forecast week.
* Expect larger percentage errors in winter and give an interval, not just a point.
