# Fremont Bridge bicycle counter: insights and 7-day forecast

Analysis and forecasting of Seattle's Fremont Bridge bicycle and scooter counter
([City of Seattle open data](https://cos-data.seattle.gov/d/65db-xm6k)), using hourly counts from
1 January 2023 to 30 November 2026.

| Task | Status | Result |
|---|---|---|
| Task 1: EDA and insights report | Completed | [Insights report](reports/insights_report.md) |
| Task 2: daily forecast, 1-7 December 2026 | Completed | [Forecast report](reports/forecast_report.md), [forecast CSV](outputs/forecast_2026-12-01_to_07.csv) |
| Optional: hourly 7-day forecast | Completed | [Report, section 5](reports/forecast_report.md#5-optional-hourly-forecast), [hourly CSV](outputs/forecast_hourly_2026-12-01_to_07.csv) |

## Task 1 in brief

The [insights report](reports/insights_report.md) covers date and missing-value checks, trend, yearly,
weekly and hourly patterns, and holidays. The main points:

* The counter shows only zeros from 13 November to midday on 18 November 2026. They are treated as missing and filled.
* Ridership is growing: January to November 2026 is up 22% on 2025.
* Summer is about 2.4 times winter, and Tuesday to Thursday are the busiest days.
* Thanksgiving cuts traffic by 67-80%, which matters for a forecast starting the week after.

## Task 2 in brief

Daily crossings from a LightGBM model that uses only the `Total` column. The baseline is the same weekday last week.

| Date | Day | Forecast | 80% interval | Baseline |
|---|---|---:|---|---:|
| 2026-12-01 | Tue | 3,129 | 2,332 - 3,949 | 2,417 |
| 2026-12-02 | Wed | 3,032 | 1,850 - 4,126 | 1,577 |
| 2026-12-03 | Thu | 2,519 | 1,919 - 3,196 | 765 |
| 2026-12-04 | Fri | 2,128 | 1,427 - 3,095 | 1,047 |
| 2026-12-05 | Sat | 1,613 | 1,344 - 2,431 | 1,987 |
| 2026-12-06 | Sun | 1,242 | 1,052 - 1,738 | 1,202 |
| 2026-12-07 | Mon | 2,464 | 1,971 - 3,272 | 1,777 |

Over 52 weekly test forecasts the model is off by 595 riders a day on average (MAPE 21.2%), against 782 (30.2%)
for the baseline, a 24% reduction.

![Forecast for 1-7 December 2026](reports/figures/08_forecast.png)

> **Note: the optional task is also done.** The hourly forecast for the same 7 days is in
> [section 5 of the forecast report](reports/forecast_report.md#5-optional-hourly-forecast), with the values in the
> [hourly CSV](outputs/forecast_hourly_2026-12-01_to_07.csv). Its average error is 31 riders an hour, against 39 for the same hour last week.

## Project structure

```
data/fremont_bridge_hourly.csv   raw hourly export (Oct 2012 - Nov 2026), source and checksum in data/README.md
src/data_prep.py                 load, check, clean and fill the counts
src/eda.py                       analysis, figures 01-07 and outputs/eda_stats.json
src/baseline.py                  same-weekday-last-week baseline and the rolling backtest
src/model.py                     features, ETS and LightGBM models
src/evaluate.py                  52-week model comparison, figures 09-10
src/forecast.py                  final forecast, figure 08
src/hourly_forecast.py           optional hourly forecast, figure 11
reports/                         the two reports and all figures
outputs/                         cleaned series, backtest results and the forecast
```

## Reproduce

Python 3.12 or 3.13. Run the scripts in this order; the model comparison takes 2 to 3 minutes.

```
pip install -r requirements.txt
python src/data_prep.py
python src/eda.py
python src/evaluate.py
python src/forecast.py
python src/hourly_forecast.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to make changes.
