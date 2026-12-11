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
ROWS = ["Fair value / target", "vs close %", "EPS 4Q", "EPS quarter", "Revenue 4Q (B)", "Revenue quarter (B)",
        "Net profit 4Q (B)", "Net margin %", "Gross margin %", "P/E"]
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


def street_view(close, eps_past, revenue_past, model, analysts, profit=None):
    """The comparison table, one row per figure (``ROWS``), columns Last and "<horizon> Model" / "<horizon> Analysts".

    ``eps_past`` / ``revenue_past``: reported quarters, oldest first (at least four). ``model``: expected_eps (next
    four quarters), fair_value (today), required_return % (yearly), revenue_growth % (next year).
    ``analysts``: eps (list of the next quarters), revenue (same), target_mean (12-month price target).
    ``profit`` (optional): shares (latest diluted count), eps_to_revenue_units (multiplier from the EPS currency to
    the revenue's, 1 for most stocks), net_income (reported quarters, for the check), gross_profit (reported
    quarters). Net profit = EPS x shares (the analysts give EPS only), so it is on the adjusted EPS basis; it is left
    out when it is not within half to double the reported net income (shares or currency do not match).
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
    profit = profit or {}
    to_profit = _number(profit.get("shares")) * _number(profit.get("eps_to_revenue_units", 1.0))
    reported_net = [float(v) for v in (profit.get("net_income") or []) if np.isfinite(_number(v))]
    reported_net = float(sum(reported_net[-4:])) if len(reported_net) >= 4 else np.nan
    if not (np.isfinite(to_profit) and to_profit > 0 and np.isfinite(last_eps) and np.isfinite(reported_net)
            and reported_net > 0 and 0.5 <= last_eps * to_profit / reported_net <= 2):
        to_profit = np.nan
    gross = [float(v) for v in (profit.get("gross_profit") or []) if np.isfinite(_number(v))]
    gross_margin = (float(sum(gross[-4:])) / last_revenue * 100 if len(gross) >= 4 and np.isfinite(last_revenue)
                    and last_revenue > 0 else np.nan)

    def net(eps_sum):
        return eps_sum * to_profit if np.isfinite(eps_sum) and np.isfinite(to_profit) else np.nan

    def margin(net_sum, revenue_sum):
        return net_sum / revenue_sum * 100 if np.isfinite(net_sum) and np.isfinite(revenue_sum) and revenue_sum > 0 \
            else np.nan

    columns["Last"] = [close, np.nan, last_eps, eps_past[-1] if eps_past else np.nan, billions(last_revenue),
                       billions(revenue_past[-1]) if revenue_past else np.nan, billions(net(last_eps)),
                       margin(net(last_eps), last_revenue), gross_margin,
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
                billions(net(eps_sum)),
                margin(net(eps_sum), revenue_sum),
                np.nan,  # no forecast of the gross margin: the analysts give none, the model forecasts the net margin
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
        if row["Metric"] in ("vs close %", "Net margin %"):
            continue
        ours, theirs = _number(row[model]), _number(row[analysts])
        if not (np.isfinite(ours) and np.isfinite(theirs)) or theirs <= 0 or ours <= 0:
            continue
        gap = (ours / theirs - 1) * 100
        if abs(gap) >= flag_pct:
            lines.append(f"{row['Metric']} at {horizon}: the model is {abs(gap):.0f}% "
                         f"{'above' if gap > 0 else 'below'} the analysts ({ours:,.2f} vs {theirs:,.2f}).")
    return lines


def source_view(table, source):
    """One source's columns (Last, 3 months, 6 months, 12 months): the analysts' or the model's own table."""

    view = table[["Metric", "Last", *[f"{label} {source}" for label in HORIZONS]]]
    view = view.rename(columns={f"{label} {source}": label for label in HORIZONS})
    name = "Fair value" if source == "Model" else "Price target"
    return view.assign(Metric=view["Metric"].replace({"Fair value / target": name}))


REPORT_COLOR, ANALYST_COLOR = "#8b5a2b", "#8a8a8a"  # brown: the company's reports; grey: analysts' estimates
MISSING = "-"


def direction_marks(table):
    """"▲" where a forecast is above Last, "▼" where below (for "vs close %": above or below 0), else ""."""

    marks = pd.DataFrame("", index=table.index, columns=table.columns)
    if "Last" not in table:
        return marks
    last = pd.to_numeric(table["Last"], errors="coerce")
    vs_close = table["Metric"] == "vs close %" if "Metric" in table else pd.Series(False, index=table.index)
    base = last.where(~vs_close, 0.0)
    for column in table.columns:
        if column in ("Metric", "Last"):
            continue
        values = pd.to_numeric(table[column], errors="coerce")
        marks.loc[values > base + base.abs() * 0.0005, column] = "▲"
        marks.loc[values < base - base.abs() * 0.0005, column] = "▼"
    return marks


MARKET_ROWS = ("Fair value / target", "Price target", "Fair value", "vs close %", "P/E")


def value_kind(metric, column, source):
    """"report" (brown): from the company's financial reports; "analyst" (grey): analysts' estimates, as Yahoo gives
    them or summed with reported quarters; "" (default colour): the model's, the market price, or worked out here.

    ``column``: "Last" or a horizon label; ``source``: "Analysts" or "Model". Last: price, vs close and P/E rest on
    the market close, the rest on reported results (net profit is EPS x shares). Analysts' 3 and 6 month price is a
    straight line to the 12-month target, so it (and what uses it) is the app's.
    """

    if column == "Last":
        return "" if metric in MARKET_ROWS else "report"
    if source == "Model":
        return ""
    if metric in MARKET_ROWS and HORIZONS.get(column, 4) != 4:
        return ""
    return "analyst"


def source_styles(table, source):
    """CSS per cell: brown text for figures from the company's reports, grey for the analysts', default otherwise."""

    colors = {"report": REPORT_COLOR, "analyst": ANALYST_COLOR}
    styles = pd.DataFrame("", index=table.index, columns=table.columns)
    for row in table.index:
        for column in table.columns:
            kind = "" if column == "Metric" else value_kind(table.at[row, "Metric"], column, source)
            styles.at[row, column] = f"color: {colors[kind]}" if kind else ""
    return styles
