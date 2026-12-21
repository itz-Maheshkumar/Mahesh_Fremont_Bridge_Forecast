# Fremont Bridge bicycle counter: insights and 7-day forecast

Analysis and forecasting of Seattle's Fremont Bridge bicycle and scooter counter
([City of Seattle open data](https://cos-data.seattle.gov/d/65db-xm6k)), using hourly counts from
1 January 2023 to 30 November 2026.

| Task | Status | Result |
|---|---|---|
| Task 1: EDA and insights report | Completed | [Insights report](reports/insights_report.md) |
| Task 2: daily forecast, 1-7 December 2026 | In progress | |

## Task 1 in brief

The [insights report](reports/insights_report.md) covers date and missing-value checks, trend, yearly,
weekly and hourly patterns, and holidays. The main points:

* The counter recorded false zeros from 13 to 18 November 2026. They are treated as missing and filled.
* Ridership is growing: January to November 2026 is up 22% on 2025.
* Summer is about 2.4 times winter, and Tuesday to Thursday are the busiest days.
* Thanksgiving cuts traffic by 67-80%, which matters for a forecast starting the week after.

## Project structure

```
data/fremont_bridge_hourly.csv   raw hourly export (Oct 2012 - Nov 2026)
src/data_prep.py                 load, check, clean and fill the counts
src/eda.py                       analysis, figures 01-07 and outputs/eda_stats.json
reports/                         reports and figures
outputs/                         cleaned series and key numbers
```

## Reproduce

Python 3.12 or 3.13.

```
pip install -r requirements.txt
python src/data_prep.py
python src/eda.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to make changes.
