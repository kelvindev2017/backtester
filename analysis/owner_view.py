"""Chart and tables of the owner-earnings value for the Valuation Model tab."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

STUDY = {"headline": "", "notes": "", "rows": []}


def study_table():
    """The backtest on many stocks, as text for display."""

    return pd.DataFrame(STUDY["rows"])


def breakdown_table(row):
    """The latest twelve months from net income to owner earnings, per share."""

    shares = row["shares"]
    lines = [("Net income", row["net_income"]), ("+ Depreciation and other non-cash charges", row["charges"]),
             ("- Upkeep: replacing worn assets at today's prices", -row["upkeep"]),
             ("- Extra working capital for inflation", -row["inflation_working"]),
             ("= Owner earnings, last 12 months", row["owner_earnings"]),
             ("Owner earnings at the normal margin (used)", row["revenue"] * row["margin_normal"] / 100),
             ("For comparison: all capital spending", row["capex"])]
    return pd.DataFrame([{"Item": name, "Per share": value / shares if np.isfinite(value) else np.nan} for name, value in lines])


def owner_value_figure(history, ticker="", mobile=False):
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
    fig.update_layout(title=dict(text=f"{ticker} close against its owner-earnings value", font=dict(size=13 if mobile else 15)),
                      height=360 if mobile else 420, hovermode="x unified", margin=dict(l=10, r=10, t=44, b=10),
                      legend=dict(orientation="h", yanchor="top", y=-0.1, x=0, font=dict(size=small)))
    fig.update_yaxes(rangemode="tozero")
    return fig
