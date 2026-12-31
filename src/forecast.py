"""Weekly sales for 45 Walmart stores: what moves them, and the next 12 weeks for each.

    python src/forecast.py         # backtest, forecast, write reports/
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
HORIZON = 12
DRIVERS = ["Temperature", "Fuel_Price", "CPI", "Unemployment"]


def load(path: Path = ROOT / "data" / "Walmart.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
    return df.sort_values(["Store", "Date"], ignore_index=True)


def wide(df: pd.DataFrame) -> pd.DataFrame:
    """One column per store, one row per week."""
    return df.pivot(index="Date", columns="Store", values="Weekly_Sales").asfreq("7D")


def wape(actual, forecast) -> float:
    """Weighted absolute percentage error: total miss divided by total sales."""
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.abs(a - f).sum() / np.abs(a).sum())


# Every model takes sales up to the cut-off and returns the next `h` weeks. None sees the future.
def last_value(hist: pd.DataFrame, h: int) -> np.ndarray:
    return np.repeat(hist.to_numpy()[-1:], h, axis=0)


def seasonal_naive(hist: pd.DataFrame, h: int) -> np.ndarray:
    return hist.to_numpy()[-52:][:h]


def seasonal_growth(hist: pd.DataFrame, h: int) -> np.ndarray:
    """Same weeks last year, scaled by each store's recent year-on-year change."""
    v = hist.to_numpy()
    growth = v[-8:].sum(0) / v[-60:-52].sum(0)
    return v[-52:][:h] * growth


def holt_on_residual(hist: pd.DataFrame, h: int) -> np.ndarray:
    """Last year's shape plus a smoothed, damped year-on-year difference."""
    v, out = hist.to_numpy(), []
    for s in range(v.shape[1]):
        diff = v[52:, s] - v[:-52, s]
        fit = ExponentialSmoothing(diff, trend="add", damped_trend=True, initialization_method="estimated").fit()
        out.append(v[-52:, s][:h] + fit.forecast(h))
    return np.array(out).T


def _features(v: np.ndarray, dates: pd.DatetimeIndex, t: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Features for target week t as known at `origin`; everything is scaled by the store's recent level."""
    level = np.stack([v[o - 7:o + 1].mean(0) for o in origin])
    blocks = [v[t - 52] / level, v[t - 51] / level, v[t - 53] / level, v[origin] / level,
              level / np.stack([v[o - 59:o - 51].mean(0) for o in origin])]
    n, s = level.shape
    week = np.repeat(dates[t].isocalendar().week.to_numpy(int)[:, None], s, 1)
    step = np.repeat((t - origin)[:, None], s, 1)
    return np.stack([b.reshape(-1) for b in [*blocks, week, step, np.tile(np.arange(s), (n, 1))]], 1), level


def boosted(hist: pd.DataFrame, h: int) -> np.ndarray:
    """One LightGBM model shared by all stores, trained on every past forecast it could have made."""
    v = hist.to_numpy()
    T = len(v)
    dates = pd.date_range(hist.index[0], periods=T + h, freq="7D")
    pairs = [(o + k, o) for o in range(60, T - 1) for k in range(1, h + 1) if o + k < T]
    t, o = map(np.array, zip(*pairs))
    X, level = _features(v, dates, t, o)
    model = lgb.LGBMRegressor(objective="l1", n_estimators=300, learning_rate=0.04, num_leaves=15,
                              min_child_samples=40, subsample=0.8, subsample_freq=1, random_state=7, verbose=-1)
    model.fit(X, (v[t] / level).reshape(-1))
    ft = np.arange(T, T + h)
    Xf, lf = _features(v, dates, ft, np.full(h, T - 1))
    return model.predict(Xf).reshape(h, -1) * lf


def blend(hist: pd.DataFrame, h: int) -> np.ndarray:
    return (seasonal_growth(hist, h) + boosted(hist, h)) / 2


MODELS = {"Last value": last_value, "Same week last year": seasonal_naive,
          "Last year x recent growth": seasonal_growth, "Holt on yearly difference": holt_on_residual,
          "LightGBM, all stores": boosted, "Blend": blend}


def backtest(sales: pd.DataFrame, folds: int = 4, step: int = 6):
    """Rolling origin: cut history, forecast 12 weeks, compare, move the cut, repeat."""
    rows, misses = [], {m: [] for m in MODELS}
    for f in range(folds):
        cut = len(sales) - HORIZON - f * step
        hist, future = sales.iloc[:cut], sales.iloc[cut:cut + HORIZON]
        for name, model in MODELS.items():
            pred = model(hist, HORIZON)
            rows.append({"model": name, "cutoff": str(hist.index[-1].date()), "wape": wape(future, pred)})
            misses[name].append(future.to_numpy() / pred - 1)
    return pd.DataFrame(rows), {k: np.stack(v) for k, v in misses.items()}


def drivers(df: pd.DataFrame) -> pd.DataFrame:
    """Correlation inside each store. Pooling stores would compare big shops with small ones instead."""
    return pd.DataFrame({d: df.groupby("Store")[[d, "Weekly_Sales"]].apply(
        lambda g, d=d: g[d].corr(g["Weekly_Sales"])) for d in DRIVERS})


def main() -> dict:
    OUT.mkdir(exist_ok=True)
    df = load()
    sales = wide(df)
    assert not sales.isna().any().any()

    corr = drivers(df)
    total = df.groupby("Store")["Weekly_Sales"].sum().sort_values(ascending=False)
    hol = df.groupby("Holiday_Flag")["Weekly_Sales"].mean()
    by_name = df[df.Holiday_Flag == 1].groupby(df["Date"].dt.month)["Weekly_Sales"].mean() / hol[0] - 1

    scores, misses = backtest(sales)
    table = scores.groupby("model")["wape"].agg(["mean", "max"]).sort_values("mean")
    best = table.index[0]

    pred = pd.DataFrame(MODELS[best](sales, HORIZON), columns=sales.columns,
                        index=pd.date_range(sales.index[-1], periods=HORIZON + 1, freq="7D")[1:])
    lo, hi = np.quantile(misses[best], [0.1, 0.9])
    long = pred.rename_axis("Date").reset_index().melt("Date", var_name="Store", value_name="Forecast")
    long["Low80"], long["High80"] = long["Forecast"] * (1 + lo), long["Forecast"] * (1 + hi)
    long.round(0).to_csv(OUT / "forecast_12_weeks.csv", index=False)

    report = {
        "rows": len(df), "stores": int(df.Store.nunique()), "weeks": len(sales),
        "backtest_wape": {k: {"mean": round(r["mean"], 4), "worst_fold": round(r["max"], 4)} for k, r in table.iterrows()},
        "best_model": best, "interval80": [round(float(lo), 4), round(float(hi), 4)],
        "holiday_uplift_all": round(float(hol[1] / hol[0] - 1), 4),
        "holiday_uplift_by_month": {int(k): round(float(v), 4) for k, v in by_name.items()},
        "best_store": int(total.index[0]), "worst_store": int(total.index[-1]),
        "best_to_worst_ratio": round(float(total.iloc[0] / total.iloc[-1]), 2),
        "median_within_store_correlation": corr.median().round(3).to_dict(),
        "stores_most_hurt_by_unemployment": corr["Unemployment"].nsmallest(5).round(2).to_dict(),
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    figures(df, sales, pred, lo, hi, corr, table, best)
    return report


def figures(df, sales, pred, lo, hi, corr, table, best) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    ink, hot, cool = "#22223b", "#e07a1f", "#2a6f97"

    fig, ax = plt.subplots(figsize=(11, 4))
    tot, f = sales.sum(1) / 1e6, pred.sum(1) / 1e6
    ax.plot(tot.index, tot, color=ink, lw=1.4)
    ax.plot(f.index, f, color=hot, lw=2.4)
    ax.fill_between(f.index, f * (1 + lo), f * (1 + hi), color=hot, alpha=0.2, lw=0)
    ax.text(f.index[-1], f.iloc[-1], "  forecast", color=hot, va="center")
    ax.set(ylabel="Sales per week, $ million", title="All 45 stores, with the next 12 weeks")
    fig.tight_layout(); fig.savefig(OUT / "forecast.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    t = table["mean"][::-1] * 100
    ax[0].barh(t.index, t, color=[hot if i == best else "#b8bcc6" for i in t.index])
    ax[0].bar_label(ax[0].containers[0], fmt="%.1f%%", padding=3)
    ax[0].set(xlabel="Average miss over four 12-week tests (WAPE)", title="Every model must beat last year")
    ax[1].boxplot([corr[d] for d in DRIVERS], orientation="horizontal", tick_labels=[d.replace("_", " ") for d in DRIVERS],
                  medianprops={"color": hot, "lw": 2})
    ax[1].axvline(0, color=ink, lw=0.8)
    ax[1].set(xlabel="Correlation with sales inside a store (45 stores)", title="Outside drivers are weak")
    fig.tight_layout(); fig.savefig(OUT / "models_and_drivers.png", dpi=150); plt.close(fig)

    rank = df.groupby("Store")["Weekly_Sales"].mean().sort_values(ascending=False) / 1e6
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.bar(rank.index.astype(str), rank, color=cool)
    ax.set(xlabel="Store", ylabel="Average week, $ million", title="The top store sells many times the bottom one")
    ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout(); fig.savefig(OUT / "store_ranking.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
