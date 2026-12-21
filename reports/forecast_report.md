# Task 2: Technical report, 7-day forecast (1-7 December 2026)

**Target:** daily sum of the `Total` column. No other column and no external data are used; calendar
features (weekday, day of year, US public holidays) are derived from the date itself.
**Training data:** 1 Jan 2023 to 30 Nov 2026, cleaned as described in the insights report
(the 13-18 Nov 2026 counter outage is treated as missing and filled). Code:
[`src/baseline.py`](../src/baseline.py), [`src/model.py`](../src/model.py), [`src/evaluate.py`](../src/evaluate.py), [`src/forecast.py`](../src/forecast.py).

## 1. Forecast

| Date | Day | **Forecast** | 80% interval | Seasonal naive baseline |
|---|---|---:|---|---:|
| 2026-12-01 | Tue | **3,129** | 2,332 - 3,949 | 2,417 |
| 2026-12-02 | Wed | **3,032** | 1,850 - 4,126 | 1,577 |
| 2026-12-03 | Thu | **2,519** | 1,919 - 3,196 | 765 |
| 2026-12-04 | Fri | **2,128** | 1,427 - 3,095 | 1,047 |
| 2026-12-05 | Sat | **1,613** | 1,344 - 2,431 | 1,987 |
| 2026-12-06 | Sun | **1,242** | 1,052 - 1,738 | 1,202 |
| 2026-12-07 | Mon | **2,464** | 1,971 - 3,272 | 1,777 |
| **Week** | | **16,127** | | 10,772 |

![Forecast for 1-7 December 2026 with the 80% interval and the baseline](figures/08_forecast.png)

File: [`outputs/forecast_2026-12-01_to_07.csv`](../outputs/forecast_2026-12-01_to_07.csv) (includes every model's forecast).

The forecast keeps the usual shape (Tue/Wed peak, Sunday low). The baseline is far lower on 2-4 December
because it copies the Thanksgiving week (25-27 Nov). The model leaves 26 and 27 November out of its same-weekday values.

## 2. Models compared

1. **Seasonal naive (baseline, required by the brief):** each day = the same weekday last week.
2. **Seasonal naive, 4-week median:** median of the same weekday over the last 4 weeks. Cheap and robust to one odd day.
3. **ETS (Holt-Winters):** additive damped trend and weekly seasonality on log counts, refitted on the last 2 years at each origin.
4. **LightGBM, direct multi-horizon (chosen):** one gradient-boosted tree model predicts all 7 horizons.
   For a forecast made on day *o* for day *t = o + h*:
   * target = log(count on *t*) minus log(mean of the 28 days to *o*). Predicting a *ratio to the recent level* lets trees, which cannot extrapolate, follow the record 2026 level;
   * features: horizon *h*; weekday; day-of-year sine/cosine (2 harmonics); holiday, Thanksgiving-Friday and Christmas-period flags;
     7-day vs 28-day level; same-weekday values 7 and 14 days back and the 4-week same-weekday median (each relative to the level, with
     holidays and the Friday after Thanksgiving blanked out, so they are never used as "normal" lags); the same date last year relative to its own level.
   * L1 loss (less sensitive to unusually low or high days), 600 trees, learning rate 0.03, 15 leaves.

Every feature only uses data up to the forecast origin. Days with filled hours are never used as training targets.

## 3. Evaluation

**Rolling-origin backtest.** We re-trained and forecast 7 days ahead from 52 weekly origins
(1 Dec 2025 to 23 Nov 2026), a full year of seasons. We also scored the
same calendar week as the task, 1-7 December, in 2023, 2024 and 2025.

Two rules avoid leakage around the November 2026 outage. At each origin the series is cleaned again using only
data up to that day, so a filled gap never contains later information. The 6 days with filled hours
(13-18 November) are not scored, because their true counts are unknown. That leaves 358 scored days.

| Model | MAE | RMSE | MAPE | MAE vs baseline | Weeks beating baseline |
|---|---:|---:|---:|---:|---:|
| **LightGBM** | **595** | **796** | **21.2%** | **-24%** | 77% |
| ETS | 621 | 843 | 23.8% | -21% | 73% |
| Seasonal naive, 4-wk median | 671 | 892 | 26.3% | -14% | 63% |
| Seasonal naive (baseline) | 782 | 1,057 | 30.2% | - | - |

| 1-7 Dec 2023-2025 (21 days) | MAE | MAPE |
|---|---:|---:|
| Seasonal naive, 4-wk median | 399 | 31.3% |
| **LightGBM** | 474 | 33.9% |
| ETS | 565 | 34.4% |
| Seasonal naive (baseline) | 657 | 43.8% |

Over the last quarter (origins from September 2026, including Thanksgiving week) LightGBM's MAE was 464
(18.4%) against 707 (30.6%) for the baseline. Detailed results:
[`model_comparison.json`](../outputs/model_comparison.json), [`backtest_52wk.csv`](../outputs/backtest_52wk.csv),
[`backtest_early_dec.csv`](../outputs/backtest_early_dec.csv).

![Average error by days ahead for each model](figures/09_mae_by_horizon.png)

![Average error in each test week, LightGBM and baseline](figures/10_weekly_mae.png)

**Why LightGBM.** It has the lowest error over the full year on all three metrics and the lowest error in the
most recent quarter, which is closest to the forecast conditions. It is the only model that both follows the
2026 growth (via the level-ratio target) and handles holidays. On the three early-December weeks the
4-week median was better, but that is only 21 days, some of them unusually quiet (for example 3 Dec 2023: 601 riders), and
LightGBM still beat the baseline by 28%. A simple average of LightGBM and ETS was slightly better over the year
(MAE 574) but worse in early December (513), so we kept the single model. Both figures come from the backtest CSVs.

**Uncertainty.** The 80% interval uses the empirical 10th and 90th percentiles of actual/forecast in the
backtest, per horizon. When each backtest week is checked against limits set on the other
51 weeks, it covers 77% of days, close to the 80% target. The band is wide because single days vary a lot, most of all in winter.

## 4. Scope and limits

* **Inputs.** The model uses only `Total` and the calendar, as the brief asks. It has no weather input. December days vary
  more than July days (37% vs 12% spread), and the interval reflects that spread.
* **Filled days.** The 28-day level used on 30 Nov includes the equivalent of 5.5 filled days.
* **December sample.** The window has three past early-December weeks (21 days), so the 52-week test decides the model choice.
* **Sensitivity.** Leaving the 7 days with filled hours out of training (pull request #10) moved the week's total by 2% and
  single days by up to 8%.

## 5. Optional: hourly forecast

Each daily forecast is split over 24 hours, using the average share of riders per hour on the same weekday in the
last 8 weeks (holidays, the Friday after Thanksgiving and outage days left out). The hours therefore add up to the daily
forecast, apart from rounding. The baseline is the same hour last week. Both were tested on the same forecast
weeks as the daily model, leaving out filled hours. WAPE is the total error divided by total riders;
MAPE is not usable here because some night hours have no riders.

| Test | Model | MAE (riders/hour) | RMSE | WAPE |
|---|---|---:|---:|---:|
| 52 weeks | **Hourly forecast** | **31.2** | **52.3** | **21.8%** |
| 52 weeks | Same hour last week | 39.4 | 68.5 | 27.6% |
| 1-7 Dec 2023-2025 | **Hourly forecast** | **21.3** | **33.0** | **29.9%** |
| 1-7 Dec 2023-2025 | Same hour last week | 30.0 | 52.0 | 42.0% |

The error is 21% lower than the baseline over the year. The busiest hour is 5 pm on each weekday (433 riders on
Tuesday 1 December) and 1-2 pm at the weekend. The hourly forecast inherits any error in the daily total.

![Hourly forecast for 1-7 December 2026](figures/11_hourly_forecast.png)

Files: [`forecast_hourly_2026-12-01_to_07.csv`](../outputs/forecast_hourly_2026-12-01_to_07.csv) (with an 80% interval),
[`hourly_results.json`](../outputs/hourly_results.json). Code: [`src/hourly_forecast.py`](../src/hourly_forecast.py).

## 6. Reproduce

```
pip install -r requirements.txt
python src/data_prep.py   # clean data -> outputs/
python src/eda.py         # Task 1 figures and stats
python src/evaluate.py    # backtest of all models (2 to 3 minutes)
python src/forecast.py    # 1-7 December forecast
python src/hourly_forecast.py   # optional hourly forecast (about 30 s)
```
