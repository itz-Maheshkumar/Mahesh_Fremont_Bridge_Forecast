"""Forecasting models: ETS and a direct multi-horizon LightGBM.

Only the Total column is used. Calendar features (weekday, day of year, US public
holidays) are derived from the date itself, not from any other data source.
"""
import warnings

import holidays
import lightgbm as lgb
import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from baseline import H

US_HOL = holidays.US(years=range(2022, 2028))
LGB_PARAMS = {"objective": "l1", "learning_rate": 0.03, "n_estimators": 600, "num_leaves": 15,
              "min_child_samples": 20, "subsample": 0.8, "subsample_freq": 1,
              "colsample_bytree": 0.8, "verbose": -1, "random_state": 42}


def calendar(dates: pd.DatetimeIndex) -> pd.DataFrame:
    d = pd.DatetimeIndex(dates)
    hol = np.array([x in US_HOL for x in d.date])
    thanks_fri = np.array([(x - pd.Timedelta(days=1)).date() in US_HOL and x.month == 11
                           and x.dayofweek == 4 for x in d])
    xmas = ((d.month == 12) & (d.day >= 20)) | ((d.month == 1) & (d.day <= 2))
    doy = d.dayofyear.values
    return pd.DataFrame({
        "dow": d.dayofweek.values,
        "doy_sin1": np.sin(2 * np.pi * doy / 365.25), "doy_cos1": np.cos(2 * np.pi * doy / 365.25),
        "doy_sin2": np.sin(4 * np.pi * doy / 365.25), "doy_cos2": np.cos(4 * np.pi * doy / 365.25),
        "holiday": hol.astype(int), "thanksgiving_fri": thanks_fri.astype(int),
        "xmas_period": xmas.astype(int),
    }, index=d)


def make_rows(y: pd.Series, origins: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per (origin, horizon). Features use only data up to the origin."""
    # a wider index, so lags before the start and targets after the end are simply NaN
    days = pd.date_range(y.index[0] - pd.Timedelta(days=400), y.index[-1] + pd.Timedelta(days=H), freq="D")
    y = y.reindex(days)
    cal = calendar(days)
    # same-weekday values on holidays (or the Friday after Thanksgiving) carry no information about a normal day
    y_clean = y.where((cal["holiday"] == 0) & (cal["thanksgiving_fri"] == 0))
    lags = pd.DataFrame({k: y_clean.shift(k) for k in (7, 14, 21, 28)})
    last_year = y.shift(364)
    last_year_level = y.rolling(29, center=True, min_periods=1).mean().shift(364)
    level7, level28 = y.rolling(7).mean(), y.rolling(28).mean()

    parts = []
    for h in range(1, H + 1):
        t = origins + pd.Timedelta(days=h)
        lvl28 = level28.loc[origins].values
        log_lvl28 = np.log1p(lvl28)
        part = pd.DataFrame({
            "origin": origins, "target_date": t, "h": h,
            "log_lvl28": log_lvl28,
            "lvl7_over_lvl28": level7.loc[origins].values / lvl28,
            "lag7_rel": np.log1p(lags.loc[t, 7].values) - log_lvl28,
            "lag14_rel": np.log1p(lags.loc[t, 14].values) - log_lvl28,
            "sdw_med_rel": np.log1p(lags.loc[t].median(axis=1).values) - log_lvl28,
            "last_year_rel": np.log1p(last_year.loc[t].values) - np.log1p(last_year_level.loc[t].values),
            "y": y.loc[t].values})
        parts.append(pd.concat([part, cal.loc[t].reset_index(drop=True)], axis=1))
    df = pd.concat(parts).sort_values(["origin", "h"], ignore_index=True)
    df["target"] = np.log1p(df["y"]) - df["log_lvl28"]
    return df


FEATURES = ["h", "dow", "doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2", "holiday",
            "thanksgiving_fri", "xmas_period", "lvl7_over_lvl28", "lag7_rel", "lag14_rel",
            "sdw_med_rel", "last_year_rel", "log_lvl28"]


def ets(y: pd.Series, o: pd.Timestamp) -> np.ndarray:
    """Holt-Winters with a damped trend and weekly season on log counts, last 2 years."""
    hist = np.log1p(y.loc[:o].iloc[-730:])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fit = ExponentialSmoothing(hist.values, trend="add", damped_trend=True, seasonal="add",
                                   seasonal_periods=7).fit()
    return np.expm1(fit.forecast(H))


class LGBDirect:
    """One LightGBM model for all 7 horizons, refitted at every origin.

    `filled_days` are days with estimated hours. They are never used as training targets.
    """

    def __init__(self, filled_days: pd.DatetimeIndex):
        self.filled_days = filled_days
        self.y = self.table = self.model = None

    def _training_table(self, y: pd.Series) -> pd.DataFrame:
        """Rows whose target was known at the end of `y`. Reuses the last table when it can.

        Rows only look back from their origin, so a table built from a longer series still holds
        for a shorter one, as long as the shared history is the same (filling a gap can change it).
        """
        if self.y is None or len(y) > len(self.y) or not y.equals(self.y.iloc[:len(y)]):
            self.table, self.y = make_rows(y, y.index[35:-1]), y
        known = self.table.target_date <= y.index[-1]
        return self.table[known & ~self.table.target_date.isin(self.filled_days)]

    def __call__(self, y: pd.Series, o: pd.Timestamp) -> np.ndarray:
        y = y.loc[:o]
        train = self._training_table(y)
        self.model = lgb.LGBMRegressor(**LGB_PARAMS).fit(train[FEATURES], train["target"])
        test = make_rows(y, pd.DatetimeIndex([o]))
        return np.expm1(self.model.predict(test[FEATURES]) + test["log_lvl28"].values)
