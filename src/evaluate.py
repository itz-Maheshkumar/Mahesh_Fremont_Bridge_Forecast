"""Compare every model with the seasonal naive baseline in a rolling backtest.

Writes the backtest CSVs, outputs/model_comparison.json and figures 09 and 10.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from baseline import DEC_ORIGINS, WEEKLY_ORIGINS, backtest, observed_daily, seasonal_naive, snaive_4wk, summarise
from data_prep import ROOT, analysis_window, load_raw
from model import LGBDirect, ets

FIG = ROOT / "reports" / "figures"
OUT = ROOT / "outputs"
COLOURS = {"seasonal_naive": "#e8833a", "snaive_4wk": "#8a8a8a", "ets": "#2e9e6a", "lgbm": "#2a6fdb"}


def main():
    raw = analysis_window(load_raw())
    observed = observed_daily(raw)
    lgbm = LGBDirect(observed.index[observed.isna()])
    models = {"seasonal_naive": seasonal_naive, "snaive_4wk": snaive_4wk, "ets": ets, "lgbm": lgbm}
    bt = backtest(raw, WEEKLY_ORIGINS, models)
    bt_dec = backtest(raw, DEC_ORIGINS, models)
    bt.to_csv(OUT / "backtest_52wk.csv", index=False)
    bt_dec.to_csv(OUT / "backtest_early_dec.csv", index=False)

    s52, sdec = summarise(bt), summarise(bt_dec)
    recent = summarise(bt[bt.origin >= "2026-09-01"])
    ae = bt.assign(ae=(bt.pred - bt.actual).abs())
    weekly = ae.groupby(["origin", "model"]).ae.mean().unstack()
    by_h = ae.groupby(["h", "model"]).ae.mean().unstack()
    wins = {m: round(float((weekly[m] < weekly["seasonal_naive"]).mean() * 100), 1)
            for m in weekly if m != "seasonal_naive"}
    results = {"best_model": s52.index[0],
               "backtest_52wk": s52.round(2).to_dict(orient="index"),
               "backtest_early_dec": sdec.round(2).to_dict(orient="index"),
               "backtest_recent_sep_nov_2026": recent.round(2).to_dict(orient="index"),
               "weekly_win_rate_vs_baseline_%": wins,
               "mae_by_horizon": by_h.round(0).to_dict()}
    (OUT / "model_comparison.json").write_text(json.dumps(results, indent=2))
    print("52 weeks\n", s52.round(1), "\n\n1-7 December\n", sdec.round(1),
          "\n\nSep-Nov 2026\n", recent.round(1), "\n\nweeks better than baseline (%)", wins)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    for m, c in COLOURS.items():
        ax.plot(by_h.index, by_h[m], marker="o", ms=4, color=c, label=m)
    ax.set_xlabel("days ahead")
    ax.set_ylabel("MAE (riders / day)")
    ax.set_title("Backtest error by horizon (52 weekly origins)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "09_mae_by_horizon.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.4))
    for m in ("seasonal_naive", results["best_model"]):
        ax.plot(weekly.index, weekly[m], color=COLOURS[m], marker="o", ms=3, label=m)
    ax.set_ylabel("weekly MAE")
    ax.set_title("Backtest MAE for each forecast week, Dec 2025 - Nov 2026")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "10_weekly_mae.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
