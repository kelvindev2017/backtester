"""Chart and tables of the owner-earnings value for the Valuation Model tab."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Result of scripts/validate_owner_value.py on 24 December 2026 (GitHub Actions run 51637429972), rules fixed beforehand.
STUDY = {
    "headline": "**Not proven.** Months in which both models said cheap did better on average after two years, but the lead rests on "
                "a few big winners and is well within chance. Use it as a reason to look closer, not as a buy signal.",
    "rows": [
        {"Group": "Both say cheap", "12 months": "-0.9", "24 months": "+7.7", "36 months": "+6.5", "Beat the average, 24 m": "40%"},
        {"Group": "Market model only", "12 months": "-1.2", "24 months": "-2.0", "36 months": "+2.8", "Beat the average, 24 m": "40%"},
        {"Group": "Owner value only", "12 months": "-4.5", "24 months": "+0.3", "36 months": "-12.4", "Beat the average, 24 m": "37%"},
        {"Group": "Neither", "12 months": "+2.7", "24 months": "+1.0", "36 months": "+0.1", "Beat the average, 24 m": "43%"},
        {"Group": "Both, less market only", "12 months": "+0.3", "24 months": "+9.7", "36 months": "+3.6", "Beat the average, 24 m": ""}],
    "notes": "Return in % points against the average of all stocks in the test over the same months, dividends included. "
             "290 non-financial companies from the S&P 500 of January 2014, every month from December 2015 to November 2026. "
             "The 9.7-point lead has a t-statistic of 0.9; about 2 is needed. "
             "It was 21.6 points in one random half of the stocks and 2.9 in the other. "
             "Only 4 separate two-year periods fit in the test, so it cannot rule out a real but modest edge either. "
             "120 companies that were taken over or failed have no prices any more and are missing. "
             "Owner value alone lagged: its cheap stocks trailed by 4.6 points after a year."}


def study_table():
    """The backtest on many stocks, as text for display."""

    return pd.DataFrame(STUDY["rows"])


def breakdown_table(row):
    """The latest twelve months from net income to owner earnings, per share."""

    shares = row["shares"]
    lines = [("Net income", row["net_income"]), ("+ Depreciation etc.", row["charges"]),
             ("- Upkeep (replacing worn assets)", -row["upkeep"]),
             ("- Working capital for inflation", -row["inflation_working"]),
             ("= Owner earnings", row["owner_earnings"]),
             ("At the normal margin (used)", row["revenue"] * row["margin_normal"] / 100),
             ("All capital spending, to compare", row["capex"])]
    return pd.DataFrame([{"Item": name, "Per share": value / shares if np.isfinite(value) else np.nan} for name, value in lines])


def owner_value_figure(history, mobile=False):
    """The close against the bear-to-bull range of the owner-earnings value, with the months both models said cheap."""

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history.index, y=history["bull"], mode="lines", line=dict(width=0), showlegend=False,
                             hovertemplate="Expensive above: %{y:,.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=history.index, y=history["bear"], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(46,139,87,0.15)", name="Bear to bull value",
                             hovertemplate="Cheap below: %{y:,.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=history.index, y=history["base"], mode="lines", name="Base value",
                             line=dict(width=2, color="seagreen"), hovertemplate="Base value: %{y:,.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=history.index, y=history["close"], mode="lines", name="Close",
                             line=dict(width=1.8, color="dimgray"), hovertemplate="Close: %{y:,.2f}<extra></extra>"))
    both = history[history["group"] == "both"] if "group" in history else history.iloc[:0]
    if len(both):
        fig.add_trace(go.Scatter(x=both.index, y=both["close"], mode="markers", name="Both models cheap",
                                 marker=dict(size=9, color="seagreen", line=dict(width=1, color="white")), hoverinfo="skip"))
    small = 9 if mobile else 11
    fig.update_layout(height=380 if mobile else 440, hovermode="x unified", margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", yanchor="top", y=-0.16, x=0, font=dict(size=small)))
    fig.update_yaxes(rangemode="tozero")
    return fig
