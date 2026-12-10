"""Model vs analysts at 3, 6 and 12 months: EPS, revenue, P/E and price side by side.

Horizons count reported quarters: 3 months is after the next report, 6 months after two, 12 months after four. The
"last 4 quarters" figure at a horizon is the reported quarters still in the window plus the expected new ones.

Analysts: Yahoo's consensus means. It gives the current quarter (0q), the next (+1q) and the current and next fiscal
years; the two quarters after +1q come from the year estimates (``later_quarter_estimates``). Price targets are 12-month
targets only, so 3 and 6 months are a straight line from today's close to the 12-month mean target.

Model: each coming quarter is the same quarter a year earlier grown by the model's yearly change, so the last four
quarters at 12 months are exactly the model's expected EPS (and revenue grown by its base growth). The fair value grows
at the model's required return (yield + risk premium): what a fair price earns in a year if nothing else changes.
"""

import numpy as np
import pandas as pd

from analysis.valuation_chart import later_quarter_estimates

HORIZONS = {"3 months": 1, "6 months": 2, "12 months": 4}  # label -> quarters reported by then
SOURCES = ["Model", "Analysts"]
# Short names so the table fits a phone: "4Q" = the last four quarters, "quarter" = the latest quarter reported.
ROWS = ["Fair value / target", "vs close %", "EPS 4Q", "EPS quarter", "Revenue 4Q (B)", "Revenue quarter (B)", "P/E"]
GAP_FLAG_PCT = 15.0  # a model vs analysts gap at least this large gets a line under the table


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return np.nan
    return value if np.isfinite(value) else np.nan


def _average(estimates, period):
    if estimates is None or getattr(estimates, "empty", True) or "avg" not in estimates.columns:
        return np.nan
    return _number(estimates.at[period, "avg"]) if period in estimates.index else np.nan


def analyst_quarters(estimates, reported, fiscal_year_end=None, scale=1.0):
    """Analysts' mean for the next four quarters to be reported (fewer when Yahoo has fewer), times ``scale``.

    ``estimates``: Yahoo's earnings_estimate or revenue_estimate (rows 0q, +1q, 0y, +1y, column avg) in the units of
    ``reported`` / ``scale``; ``reported``: the reported quarterly figures by release date (for which quarters the
    year estimates still leave open).
    """

    this_quarter, next_quarter = _average(estimates, "0q"), _average(estimates, "+1q")
    if not np.isfinite(this_quarter):
        return []
    if not np.isfinite(next_quarter):
        return [this_quarter * scale]
    ahead = [this_quarter, next_quarter]
    known = pd.to_numeric(pd.Series(reported, dtype=float), errors="coerce").dropna().sort_index() / scale
    if len(known):
        ahead += later_quarter_estimates(this_quarter, next_quarter, _average(estimates, "0y"),
                                         _average(estimates, "+1y"), known, fiscal_year_end,
                                         known.index[-1] - pd.Timedelta(days=35))
    return [value * scale for value in ahead[:4]]


def _window(past, ahead, quarters):
    """Sum of the last four quarters once ``quarters`` new ones are reported, or NaN when one is missing."""

    if len(past) < 4 or len(ahead) < quarters:
        return np.nan
    kept = list(past[-4:])[quarters:]
    return float(sum(kept) + sum(ahead[:quarters]))


def model_quarters(past, yearly_change, quarters=4):
    """The model's next quarters: the same quarter a year earlier times ``yearly_change`` (e.g. 1.2 = +20%)."""

    if len(past) < 4 or not np.isfinite(yearly_change):
        return []
    return [float(value) * yearly_change for value in list(past[-4:])[:quarters]]


def _fits(analysts, reported_sum):
    """False when the analysts' figure is clearly in another unit or currency than the reported one (10x apart)."""

    if not np.isfinite(analysts) or not np.isfinite(reported_sum) or reported_sum == 0:
        return True
    ratio = abs(analysts / reported_sum)
    return 0.1 <= ratio <= 10


def street_view(close, eps_past, revenue_past, model, analysts):
    """The comparison table, one row per figure (``ROWS``), columns Last and "<horizon> Model" / "<horizon> Analysts".

    ``eps_past`` / ``revenue_past``: reported quarters, oldest first (at least four). ``model``: expected_eps (next
    four quarters), fair_value (today), required_return % (yearly), revenue_growth % (next year).
    ``analysts``: eps (list of the next quarters), revenue (same), target_mean (12-month price target).
    """

    eps_past = [float(v) for v in eps_past if np.isfinite(_number(v))]
    revenue_past = [float(v) for v in revenue_past if np.isfinite(_number(v))]
    close = _number(close)
    last_eps = float(sum(eps_past[-4:])) if len(eps_past) >= 4 else np.nan
    last_revenue = float(sum(revenue_past[-4:])) if len(revenue_past) >= 4 else np.nan
    expected = _number(model.get("expected_eps"))
    eps_change = expected / last_eps if np.isfinite(expected) and np.isfinite(last_eps) and last_eps > 0 else np.nan
    growth = _number(model.get("revenue_growth"))
    revenue_change = 1 + growth / 100 if np.isfinite(growth) else np.nan
    paths = {
        "Model": {"eps": model_quarters(eps_past, eps_change), "revenue": model_quarters(revenue_past, revenue_change)},
        "Analysts": {"eps": list(analysts.get("eps") or []), "revenue": list(analysts.get("revenue") or [])},
    }
    # Estimates in another currency or per-share unit than the reported figures (e.g. per home share, not per ADR).
    for key, last in [("eps", last_eps), ("revenue", last_revenue)]:
        if paths["Analysts"][key] and not _fits(paths["Analysts"][key][0] * 4, last):
            paths["Analysts"][key] = []
    fair, required = _number(model.get("fair_value")), _number(model.get("required_return"))
    target = _number(analysts.get("target_mean"))

    def price(source, months):
        if source == "Model":
            if not np.isfinite(fair):
                return np.nan
            return fair * (1 + required / 100) ** (months / 12) if np.isfinite(required) else fair
        if not (np.isfinite(target) and np.isfinite(close)):
            return np.nan
        return close + (target - close) * months / 12

    columns = {"Metric": ROWS}
    billions = lambda value: value / 1e9 if np.isfinite(value) else np.nan
    columns["Last"] = [close, np.nan, last_eps, eps_past[-1] if eps_past else np.nan, billions(last_revenue),
                       billions(revenue_past[-1]) if revenue_past else np.nan,
                       close / last_eps if np.isfinite(close) and last_eps > 0 else np.nan]
    for label, quarters in HORIZONS.items():
        months = quarters * 3
        for source in SOURCES:
            path = paths[source]
            eps_sum = _window(eps_past, path["eps"], quarters)
            revenue_sum = _window(revenue_past, path["revenue"], quarters)
            value = price(source, months)
            columns[f"{label} {source}"] = [
                value,
                (value / close - 1) * 100 if np.isfinite(value) and np.isfinite(close) and close > 0 else np.nan,
                eps_sum,
                path["eps"][quarters - 1] if len(path["eps"]) >= quarters else np.nan,
                billions(revenue_sum),
                billions(path["revenue"][quarters - 1]) if len(path["revenue"]) >= quarters else np.nan,
                value / eps_sum if np.isfinite(value) and np.isfinite(eps_sum) and eps_sum > 0 else np.nan,
            ]
    return pd.DataFrame(columns)


def gap_lines(table, horizon="12 months", flag_pct=GAP_FLAG_PCT):
    """Plain lines for the figures where the model and the analysts are ``flag_pct`` % or more apart at ``horizon``."""

    model, analysts = f"{horizon} Model", f"{horizon} Analysts"
    if table.empty or model not in table or analysts not in table:
        return []
    lines = []
    for _, row in table.iterrows():
        if row["Metric"] == "vs close %":
            continue
        ours, theirs = _number(row[model]), _number(row[analysts])
        if not (np.isfinite(ours) and np.isfinite(theirs)) or theirs <= 0 or ours <= 0:
            continue
        gap = (ours / theirs - 1) * 100
        if abs(gap) >= flag_pct:
            lines.append(f"{row['Metric']} at {horizon}: the model is {abs(gap):.0f}% "
                         f"{'above' if gap > 0 else 'below'} the analysts ({ours:,.2f} vs {theirs:,.2f}).")
    return lines


def horizon_view(table, horizon):
    """One horizon's columns (Last, Model, Analysts, Model vs analysts %) for a narrow screen."""

    model, analysts = f"{horizon} Model", f"{horizon} Analysts"
    view = table[["Metric", "Last", model, analysts]].rename(columns={model: "Model", analysts: "Analysts"})
    ours, theirs = view["Model"].astype(float), view["Analysts"].astype(float)
    gap = (ours / theirs - 1) * 100
    view["Gap %"] = gap.where((ours > 0) & (theirs > 0) & (view["Metric"] != "vs close %"))
    return view


def direction_colors(table, up="#2e8b57", down="#cd5c5c"):
    """CSS per cell: green when a forecast is above Last, red when below (like a broker's projections table)."""

    styles = pd.DataFrame("", index=table.index, columns=table.columns)
    if "Last" not in table:
        return styles
    last = pd.to_numeric(table["Last"], errors="coerce")
    for column in table.columns:
        if column in ("Metric", "Last", "Gap %"):
            continue
        values = pd.to_numeric(table[column], errors="coerce")
        styles.loc[values > last * 1.0005, column] = f"color: {up}"
        styles.loc[values < last * 0.9995, column] = f"color: {down}"
    if "Metric" in table:
        vs_close = table["Metric"] == "vs close %"
        for column in table.columns:
            if column in ("Metric", "Last", "Gap %"):
                continue
            values = pd.to_numeric(table[column], errors="coerce")
            styles.loc[vs_close & (values > 0), column] = f"color: {up}"
            styles.loc[vs_close & (values < 0), column] = f"color: {down}"
    return styles
