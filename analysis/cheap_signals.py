"""Does 'cheap' pay, and does it pay more when both valuation models say it?

Two opinions at each month-end, each from data known that day:

    market model   cheap when the market premium is below the one the stock's own history explains (premium_model)
    owner value    cheap when the close is below the bear value of the owner-earnings model (owner_value)

Every stock-month falls in one of four groups: both, market model only, owner value only, neither. A group's result is
its return after that day less the average return of ALL stocks in the test over the same months, so a rising market
helps no group.

Two traps a pooled average falls into, and what is done about them:

* Months overlap. A 24-month return measured every month counts each good year two dozen times. The test statistic is
  worked out on the calendar series (one number a month: the group's average excess return) with Newey-West errors
  that allow for the overlap, and the number of separate periods is shown.
* Stocks move together. Fifty cheap stocks in one month are one observation, not fifty: hence one number a month.
"""

import numpy as np
import pandas as pd

HORIZONS = (3, 12, 24, 36)
GROUPS = {"both": "Both say cheap", "market": "Market model only", "owner": "Owner value only", "neither": "Neither"}


def signal_group(market_cheap, owner_cheap):
    """The group of each month; None where either model has no opinion (NaN/None)."""

    def one(market, owner):
        if market is None or owner is None or pd.isna(market) or pd.isna(owner):
            return None
        return ("both" if owner else "market") if market else ("owner" if owner else "neither")

    return pd.Series([one(m, o) for m, o in zip(market_cheap, owner_cheap)], index=pd.Series(market_cheap).index, dtype=object)


def later_returns(prices, days, horizons=HORIZONS):
    """Return in % over each horizon in months after each of ``days``, bought at the next trading day's price and sold
    at the last one on or before the end; NaN while the end is still in the future. ``prices``: with dividends in."""

    prices = pd.to_numeric(prices, errors="coerce").dropna().sort_index()
    out = pd.DataFrame(np.nan, index=pd.DatetimeIndex(days), columns=[f"return_{months}" for months in horizons])
    if prices.empty:
        return out
    for day in out.index:
        entry = prices.index.searchsorted(day, side="right")
        if entry >= len(prices):
            continue
        for months in horizons:
            end = prices.index[entry] + pd.DateOffset(months=months)
            if end > prices.index[-1]:
                continue
            sold = prices.index.searchsorted(end, side="right") - 1
            out.at[day, f"return_{months}"] = (prices.iloc[sold] / prices.iloc[entry] - 1) * 100
    return out


def add_excess(samples, horizons=HORIZONS, min_stocks=20):
    """``samples`` (columns month, return_N) with excess_N: the return less that month's average over all its stocks,
    NaN in a month with fewer than ``min_stocks``."""

    out = samples.copy()
    for months in horizons:
        column = out[f"return_{months}"]
        by_month = column.groupby(out["month"])
        out[f"excess_{months}"] = (column - by_month.transform("mean")).where(by_month.transform("count") >= min_stocks)
    return out


def newey_west_t(series, lags):
    """(mean, t-statistic) of a series whose neighbours overlap, with Bartlett-weighted Newey-West errors."""

    x = pd.Series(series, dtype=float).dropna().to_numpy()
    n = len(x)
    if n < 12:
        return (float(x.mean()) if n else np.nan), np.nan
    centred = x - x.mean()
    variance = centred @ centred / n
    for lag in range(1, min(int(lags), n - 1) + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (centred[lag:] @ centred[:-lag]) / n
    return float(x.mean()), float(x.mean() / np.sqrt(variance / n)) if variance > 1e-12 else np.nan


def _monthly(samples, mask, column, months_index):
    """One number a month: the average of ``column`` over the rows in ``mask``, NaN in months without any."""

    part = samples.loc[mask].dropna(subset=[column])
    return part.groupby("month")[column].mean().reindex(months_index)


def group_table(samples, masks, horizons=HORIZONS):
    """A row per group and horizon. ``masks``: {name: boolean Series over ``samples``} (with excess_N columns)."""

    rows = []
    for name, mask in masks.items():
        for months in horizons:
            column = f"excess_{months}"
            part = samples.loc[mask].dropna(subset=[column])
            calendar = pd.period_range(samples["month"].min(), samples["month"].max(), freq="M")
            series = _monthly(samples, mask, column, calendar)
            mean, t = newey_west_t(series, months)
            rows.append({"Group": name, "Horizon": months, "Stock-months": len(part),
                         "Stocks": part["ticker"].nunique(), "Months": int(series.notna().sum()),
                         "Separate periods": int(series.notna().sum() // months), "Excess %": mean, "t": t,
                         "Beat the average %": float((part[column] > 0).mean() * 100) if len(part) else np.nan,
                         "Median excess %": float(part[column].median()) if len(part) else np.nan})
    return pd.DataFrame(rows)


def difference_table(samples, pairs, horizons=HORIZONS):
    """Does the first group beat the second? ``pairs``: {name: (mask, mask)}; only months in which both exist."""

    rows = []
    calendar = pd.period_range(samples["month"].min(), samples["month"].max(), freq="M")
    for name, (first, second) in pairs.items():
        for months in horizons:
            column = f"excess_{months}"
            gap = (_monthly(samples, first, column, calendar) - _monthly(samples, second, column, calendar)).dropna()
            mean, t = newey_west_t(gap, months)
            rows.append({"Comparison": name, "Horizon": months, "Months": len(gap),
                         "Separate periods": len(gap) // months, "Difference %": mean, "t": t})
    return pd.DataFrame(rows)


def monthly_rank(samples, column):
    """Where each stock sits among that month's stocks, 0 (lowest) to 1."""

    return samples.groupby("month")[column].rank(pct=True)


def own_record(frame, horizons=HORIZONS):
    """One stock's own months: for each group, how many and the average return after them against all its months."""

    rows = []
    for key, name in [*GROUPS.items(), (None, "All months")]:
        part = frame if key is None else frame[frame["group"] == key]
        row = {"Group": name, "Months": len(part)}
        for months in horizons:
            values = part[f"return_{months}"].dropna()
            row[f"{months} months later %"] = float(values.mean()) if len(values) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
