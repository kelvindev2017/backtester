"""Pictures of the valuation model (analysis.valuation_model): its block diagram, the signals of one block and the
risk-adjusted fair value against the close.

The diagram follows the two sample rates: the quarterly blocks sit in the upper region, the daily blocks in the
lower one, with a hold block on every signal that crosses. Each block shows its latest output, each wire the value
it carries, and an invisible marker on each block makes it clickable.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from analysis.valuation_chart import legends_under_panels
from analysis.valuation_model import (
    BLOCKS, FAIR_VALUE_CHANGE_MONTHS, FORWARD_PARAMS, MODELLED, SCENARIOS, SIGNALS, fair_value_change, latest_values,
    scenario_weights,
)

BLOCK_FILL = "rgba(65, 105, 225, 0.12)"
BLOCK_LINE = "royalblue"
PLAIN_FILL = "rgba(128, 128, 128, 0.10)"
INPUT_FILL = "rgba(128, 128, 128, 0.22)"
OUTPUT_FILL = "rgba(46, 139, 87, 0.22)"
OUTPUT_LINE = "seagreen"
WIRE = "rgba(110, 110, 110, 0.9)"
PARKED_WIRE = "rgba(110, 110, 110, 0.6)"
REGION_LINE = "rgba(128, 128, 128, 0.6)"
SCENARIO_COLORS = {"Bear": "indianred", "Base": "royalblue", "Bull": "seagreen"}
GUIDANCE_COLOR = "deeppink"     # markers on the close where the company announced guidance
AXIS_TITLES = {"amount": "Reporting currency", "eps": "Per share", "price": "Price", "percent": "%", "share": "%",
               "multiple": "P/E (x)", "points": "P/E points", "count": "Items", "rate": "% a year",
               "rate_change": "% points"}

LEFT, RIGHT = 2.8, 7.4          # column centres
HALF_WIDTH, HALF_HEIGHT = 1.9, 0.5
# Block centres (x, y); y grows downwards.
POSITIONS = {
    "documents": (LEFT, 1.2), "income_map": (LEFT, 2.7), "item_tracker": (RIGHT, 2.7),
    "earnings_quality": (LEFT, 4.2), "triage_gate": (RIGHT, 4.2),
    "scenario_engine": (LEFT, 5.7), "item_router": (RIGHT, 5.7),
    "risk_weighting": (LEFT, 7.2),
    "hold_eps": (LEFT, 8.7), "hold_pe": (RIGHT, 8.7),
    "product": (LEFT, 10.4), "multiple_builder": (RIGHT, 10.4),
    "rate_model": (RIGHT, 12.0),
    "market_data": (RIGHT, 13.6),
    "price": (LEFT, 15.1), "market_check": (RIGHT, 15.1),
}
PLAIN_BLOCKS = {"documents": "Filings, calls, news", "market_data": "Market data", "hold_eps": "Hold",
                "hold_pe": "Hold", "price": "Price per share"}
QUARTERLY_REGION, DAILY_REGION = (0.3, 7.95), (9.55, 16.1)
BOTTOM = 16.3
NOW_COLOR, FORWARD_COLOR = "gray", "royalblue"


def format_value(value, unit="", axis=""):
    """A signal value for a label: ``12.3%``, ``17.5x``, ``-6 pts``, ``1.23B`` or ``2.49``."""

    if value is None or not np.isfinite(value):
        return "n/a"
    if unit == "%":
        if axis == "rate":
            return f"{value:.2f}%"
        if axis == "rate_change":
            return f"{value:+.2f}%"
        return f"{value:+.1f}%" if axis == "percent" else f"{value:.1f}%"
    if unit == "x":
        return f"{value:.1f}x"
    if unit == "pts":
        return f"{value:+.1f} pts"
    if axis == "count":
        return f"{value:.0f}"
    if abs(value) >= 1e9:
        return f"{value / 1e9:.2f}B"
    if abs(value) >= 1e6:
        return f"{value / 1e6:.1f}M"
    return f"{value:,.2f}"


def signal_text(values, name):
    _, label, unit, axis = SIGNALS[name]
    return format_value(values.get(name, np.nan), unit, axis)


def block_summary(block, values):
    """One line for the block's face: its main output on the chosen day."""

    lines = {
        "income_map": lambda: f"Growth {signal_text(values, 'revenue_yoy')} · margin {signal_text(values, 'net_margin')}",
        "earnings_quality": lambda: f"Clean EPS {signal_text(values, 'clean_eps')}",
        "item_tracker": lambda: f"{signal_text(values, 'items_modelled')} modelled · {signal_text(values, 'items_parked')} parked",
        "triage_gate": lambda: f"{signal_text(values, 'items_modelled')} passed",
        "item_router": lambda: f"EPS {signal_text(values, 'event_effect')} · P/E {signal_text(values, 'pe_adjust')}",
        "scenario_engine": lambda: " / ".join(signal_text(values, f"eps_{name.lower()}") for name in SCENARIOS),
        "risk_weighting": lambda: f"EPS {signal_text(values, 'risk_adjusted_eps')}",
        "multiple_builder": lambda: (f"Fund. {signal_text(values, 'fundamental_pe')} → P/E {signal_text(values, 'acceptable_pe')}"
                                     if np.isfinite(values.get("fundamental_pe", np.nan))
                                     else f"P/E {signal_text(values, 'acceptable_pe')}"),
        "product": lambda: f"{signal_text(values, 'held_eps')} x {signal_text(values, 'acceptable_pe')}",
        "market_check": lambda: f"Risk-adjusted fair value vs close {signal_text(values, 'residual_pct')}",
        "price": lambda: signal_text(values, "model_price"),
        "market_data": lambda: f"Close {signal_text(values, 'close')}" + (
            f" · rate {signal_text(values, 'policy_rate')}" if np.isfinite(values.get("policy_rate", np.nan)) else ""),
        "rate_model": lambda: (f"Yield {signal_text(values, 'model_yield')} · Δ {signal_text(values, 'yield_gap')}"
                               if np.isfinite(values.get("policy_rate", np.nan)) else "Off: no policy rate"),
    }
    return lines[block]() if block in lines else ""


def now_and_forward_text(block, values):
    """(now, forward) for a block that a forward assumption changes, or None.

    Now is today's data with no forward assumption (today's policy rate, no register items, the clean trailing EPS
    with no growth or margin change); forward is the block's output with them.
    """

    rates = np.isfinite(values.get("policy_rate", np.nan))
    pairs = {
        "rate_model": ("now_yield", "model_yield") if rates else None,
        "scenario_engine": ("clean_eps", "eps_base"),
        "risk_weighting": ("clean_eps", "risk_adjusted_eps"),
        "multiple_builder": ("now_pe", "acceptable_pe"),
        "product": ("now_price", "model_price"),
        "price": ("now_price", "model_price"),
        "market_check": ("now_residual_pct", "residual_pct"),
    }
    if block == "item_router":
        return "none", f"EPS {signal_text(values, 'event_effect')}, P/E {signal_text(values, 'pe_adjust')}"
    names = pairs.get(block)
    if names is None:
        return None
    forward = signal_text(values, names[1])
    return signal_text(values, names[0]), (f"base {forward}" if block == "scenario_engine" else forward)


def parameter_table(result, block):
    """The parameters one block owns, with the values in use."""

    params = result["params"]
    rows = [{"Parameter": label + (" (forward)" if key in FORWARD_PARAMS else ""),
             "Value": int(params[key]) if isinstance(params[key], bool) else params[key]}
            for key, label in BLOCKS[block]["params"].items()]
    if block == "risk_weighting":
        rows += [{"Parameter": f"{name} weight, normalised %", "Value": round(float(weight) * 100, 1)}
                 for name, weight in zip(SCENARIOS, scenario_weights(params))]
    return pd.DataFrame(rows, columns=["Parameter", "Value"])


def block_hover(result, block, values):
    """Hover text of a block: what it reads, what it writes and its parameters."""

    spec = BLOCKS[block]
    lines = [f"<b>{spec['title']}</b> · runs {'each earnings release' if spec['rate'] == 'quarterly' else 'each close'}"]
    for title, names in [("In", spec["inputs"]), ("Out", spec["outputs"])]:
        for name in names:
            lines.append(f"{title}: {SIGNALS[name][1]} {signal_text(values, name)}")
    for row in parameter_table(result, block).to_dict("records"):
        value = row["Value"]
        lines.append(f"Param: {row['Parameter']} = {value:g}" if isinstance(value, (int, float, np.number))
                     else f"Param: {row['Parameter']} = {value}")
    return "<br>".join(lines)


class _Sketch:
    """Collects a figure's shapes and annotations and sets them at once in ``done()``.

    ``fig.add_shape`` and ``fig.add_annotation`` copy every earlier shape or annotation on each call, so the
    diagram's hundred or so pieces took over a second when added one by one.
    """

    def __init__(self, fig):
        self.fig, self.shapes, self.annotations = fig, [], []

    def add_shape(self, **shape):
        self.shapes.append(shape)

    def add_annotation(self, **annotation):
        self.annotations.append(annotation)

    def add_trace(self, trace):
        self.fig.add_trace(trace)

    def done(self):
        self.fig.update_layout(shapes=list(self.fig.layout.shapes) + self.shapes,
                               annotations=list(self.fig.layout.annotations) + self.annotations)
        return self.fig


def _box(fig, centre, fill, line, width=1.0, pill=False):
    x, y = centre
    fig.add_shape(type="rect", x0=x - HALF_WIDTH, x1=x + HALF_WIDTH, y0=y - (0.36 if pill else HALF_HEIGHT),
                  y1=y + (0.36 if pill else HALF_HEIGHT), fillcolor=fill, line=dict(color=line, width=width),
                  layer="below")


def _wire(fig, points, text=None, dashed=False, label_at=None, size=10):
    """A wire through ``points`` with an arrowhead on its last leg and, optionally, the value it carries."""

    color = PARKED_WIRE if dashed else WIRE
    for (x0, y0), (x1, y1) in zip(points[:-2], points[1:-1]):
        fig.add_shape(type="line", x0=x0, y0=y0, x1=x1, y1=y1, layer="below",
                      line=dict(color=color, width=1.3, dash="dash" if dashed else "solid"))
    (x0, y0), (x1, y1) = points[-2], points[-1]
    if dashed:
        # An annotation arrow cannot be dashed: draw the leg as a dashed line and keep only a short arrow tip.
        fig.add_shape(type="line", x0=x0, y0=y0, x1=x1, y1=y1, layer="below",
                      line=dict(color=color, width=1.3, dash="dash"))
        length = max(abs(x1 - x0), abs(y1 - y0)) or 1.0
        x0, y0 = x1 - (x1 - x0) / length * 0.25, y1 - (y1 - y0) / length * 0.25
    fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", text="",
                       showarrow=True, arrowhead=2, arrowsize=1.1, arrowwidth=1.3, arrowcolor=color)
    if text:
        x, y = label_at if label_at is not None else ((points[0][0] + points[1][0]) / 2, (points[0][1] + points[1][1]) / 2)
        fig.add_annotation(x=x, y=y, text=text, showarrow=False, font=dict(size=size), xanchor="left", xshift=4)


def model_diagram(result, selected=None, on=None, mobile=False):
    """The block diagram with the values of ``on`` (default: the last close) on its blocks and wires.

    ``selected`` is the block drawn with a heavy border. Each block has an invisible marker whose ``customdata`` is
    the block's key, so a click on it can be read back as a selection.
    """

    values = latest_values(result, on)
    fig = _Sketch(go.Figure())
    small = 9 if mobile else 11
    title_size = 10 if mobile else 12

    for (top, bottom), label in [(QUARTERLY_REGION, "<b>Quarterly rate</b> · each earnings release"),
                                 (DAILY_REGION, "<b>Daily rate</b> · each close")]:
        fig.add_shape(type="rect", x0=0.2, x1=9.95, y0=top, y1=bottom, fillcolor="rgba(0,0,0,0)", layer="below",
                      line=dict(color=REGION_LINE, width=1, dash="dash"))
        fig.add_annotation(x=0.35, y=top + 0.22, text=label, showarrow=False, xanchor="left", yanchor="middle",
                           font=dict(size=small))

    def edge(block, side):
        x, y = POSITIONS[block]
        half = 0.36 if block in ("documents", "market_data", "price") else HALF_HEIGHT
        return {"top": (x, y - half), "bottom": (x, y + half), "left": (x - HALF_WIDTH, y),
                "right": (x + HALF_WIDTH, y)}[side]

    def text(name):
        return signal_text(values, name)

    # Quarterly part.
    _wire(fig, [edge("documents", "bottom"), edge("income_map", "top")], "results")
    _wire(fig, [edge("documents", "right"), (RIGHT, POSITIONS["documents"][1]), edge("item_tracker", "top")], "items, stories",
          label_at=(LEFT + HALF_WIDTH + 0.1, POSITIONS["documents"][1] - 0.22))
    _wire(fig, [edge("income_map", "bottom"), edge("earnings_quality", "top")], f"growth {text('revenue_yoy')}")
    _wire(fig, [edge("earnings_quality", "bottom"), edge("scenario_engine", "top")], f"clean EPS {text('clean_eps')}")
    _wire(fig, [edge("scenario_engine", "bottom"), edge("risk_weighting", "top")], "bear / base / bull EPS")
    _wire(fig, [edge("item_tracker", "bottom"), edge("triage_gate", "top")], f"{text('items_modelled')} + {text('items_parked')} items")
    _wire(fig, [edge("triage_gate", "bottom"), edge("item_router", "top")], f"{text('items_modelled')} modelled")
    # Earnings quality's P/E deduction runs down the gap between the columns to the P/E hold.
    gap_x = LEFT + HALF_WIDTH + 0.4
    quality_y = POSITIONS["earnings_quality"][1] + 0.25
    _wire(fig, [(LEFT + HALF_WIDTH, quality_y), (gap_x, quality_y), (gap_x, POSITIONS["hold_pe"][1]),
                edge("hold_pe", "left")], f"P/E {text('quality_pe')}",
          label_at=(gap_x, (POSITIONS["risk_weighting"][1] + POSITIONS["item_router"][1]) / 2 + 0.3))
    _wire(fig, [edge("item_router", "left"), edge("scenario_engine", "right")], f"EPS {text('event_effect')}",
          label_at=(gap_x, POSITIONS["item_router"][1] - 0.65))
    _wire(fig, [edge("item_router", "bottom"), edge("hold_pe", "top")], f"P/E {text('pe_adjust')}")
    _wire(fig, [edge("risk_weighting", "bottom"), edge("hold_eps", "top")], f"EPS {text('risk_adjusted_eps')}")
    # Daily part.
    _wire(fig, [edge("hold_eps", "bottom"), edge("product", "top")], f"EPS {text('held_eps')}")
    _wire(fig, [edge("hold_pe", "bottom"), edge("multiple_builder", "top")],
          f"P/E {text('held_pe_adjust')}<br>quality {text('held_quality_pe')}")
    _wire(fig, [edge("multiple_builder", "left"), edge("product", "right")], f"P/E {text('acceptable_pe')}",
          label_at=(LEFT + HALF_WIDTH - 0.05, POSITIONS["product"][1] - 0.25))
    peers_used = result["params"].get("anchor_source") == "Peers"
    market_y, builder_y = POSITIONS["market_data"][1], POSITIONS["multiple_builder"][1]
    if peers_used:
        # The peers' P/E runs up the right-hand side, past the rate model, into the multiple builder.
        peer_x = RIGHT + HALF_WIDTH + 0.3
        _wire(fig, [(RIGHT + HALF_WIDTH, market_y - 0.2), (peer_x, market_y - 0.2), (peer_x, builder_y + 0.25),
                    (RIGHT + HALF_WIDTH, builder_y + 0.25)])
        fig.add_annotation(x=peer_x - 0.14, y=POSITIONS["rate_model"][1], text="peer P/E", showarrow=False,
                           textangle=-90, font=dict(size=small))
    _wire(fig, [edge("market_data", "top"), edge("rate_model", "bottom")], f"rate {text('policy_rate')}<br>N-year yield")
    _wire(fig, [edge("rate_model", "top"), edge("multiple_builder", "bottom")],
          f"Δy own {text('yield_gap')}<br>{'peers' if peers_used else 'yield'} "
          f"{text('forward_gap') if peers_used else text('model_yield')}")
    _wire(fig, [edge("market_data", "bottom"), edge("market_check", "top")], f"close {text('close')}")
    _wire(fig, [edge("product", "bottom"), edge("price", "top")], f"price {text('model_price')}")
    # The risk-adjusted fair value branches to the market check.
    branch_y = POSITIONS["market_data"][1] + 0.55
    middle_x = (LEFT + RIGHT) / 2 + 0.15
    fig.add_trace(go.Scatter(x=[LEFT], y=[branch_y], mode="markers", marker=dict(size=7, color=WIRE),
                             hoverinfo="skip", showlegend=False))
    _wire(fig, [(LEFT, branch_y), (middle_x, branch_y), (middle_x, POSITIONS["market_check"][1]),
                edge("market_check", "left")])
    # Parked items reach the market check without touching the price.
    tracker_right = edge("item_tracker", "right")
    _wire(fig, [tracker_right, (9.8, tracker_right[1]), (9.8, POSITIONS["market_check"][1]), edge("market_check", "right")],
          dashed=True)

    for block, centre in POSITIONS.items():
        chosen = block == selected
        if block in BLOCKS:
            plain = block == "product"
            _box(fig, centre, PLAIN_FILL if plain else BLOCK_FILL, "gray" if plain else BLOCK_LINE, 3.0 if chosen else 1.0)
            spec = BLOCKS[block]
            label = f"<b>{spec['title']}</b><br><i>{spec['role']}</i><br>{block_summary(block, values)}"
        else:
            output = block == "price"
            pill = block in ("documents", "market_data", "price")
            _box(fig, centre, OUTPUT_FILL if output else (INPUT_FILL if pill else PLAIN_FILL),
                 OUTPUT_LINE if output else "gray", 1.0, pill=pill)
            summary = block_summary(block, values)
            label = f"<b>{PLAIN_BLOCKS[block]}</b>" + (f"<br>{summary}" if summary else "")
        fig.add_annotation(x=centre[0], y=centre[1], text=label, showarrow=False, font=dict(size=title_size),
                           align="center")

    # Now and forward, outside each block a forward assumption changes: under it, left of the wire leaving it.
    for block, (x, y) in POSITIONS.items():
        pair = now_and_forward_text(block, values)
        if pair is None:
            continue
        bottom = y + (0.36 if block in ("documents", "market_data", "price") else HALF_HEIGHT)
        fig.add_annotation(
            x=x - 0.12, y=bottom + 0.04, xanchor="right", yanchor="top", showarrow=False, align="right",
            font=dict(size=9 if mobile else 10),
            text=(f"<b><span style='color:{NOW_COLOR}'>model {pair[0]}</span></b><br>"
                  f"<span style='color:{FORWARD_COLOR}'>risk-adj {pair[1]}</span>"))

    fig = fig.done()
    keys = list(BLOCKS)
    fig.add_trace(go.Scatter(
        x=[POSITIONS[key][0] for key in keys], y=[POSITIONS[key][1] for key in keys], mode="markers",
        marker=dict(size=46 if mobile else 60, color="rgba(0,0,0,0)", symbol="square"),
        customdata=[[key] for key in keys], hovertext=[block_hover(result, key, values) for key in keys],
        hoverinfo="text", showlegend=False, name="blocks"))

    hidden = dict(visible=False, fixedrange=True)
    fig.update_layout(height=840 if mobile else 1000, margin=dict(l=5, r=5, t=10, b=10), dragmode=False,
                      clickmode="event+select", xaxis=dict(range=[0, 10.1], **hidden),
                      yaxis=dict(range=[BOTTOM, 0.1], **hidden), hoverlabel=dict(align="left"), showlegend=False)
    return fig


def _held(frame, index):
    """Quarterly values held on a daily index."""

    if frame.empty or len(index) == 0:
        return pd.DataFrame(index=index, columns=frame.columns, dtype=float)
    return frame.reindex(frame.index.union(index)).ffill().reindex(index)


def _signal_trace(result, name, color=None):
    frame, label, unit, _ = SIGNALS[name]
    series = result[frame][name].dropna() if name in result[frame] else pd.Series(dtype=float)
    suffix = unit if unit in ("%", "x") else (f" {unit}" if unit else "")
    quarterly = frame == "quarterly"
    return go.Scatter(
        x=series.index, y=series.values, name=label, mode="lines+markers" if quarterly else "lines",
        line=dict(width=1.6, shape="hv" if quarterly else "linear", color=color), marker=dict(size=5),
        hovertemplate=f"{label}: %{{y:,.2f}}{suffix}<extra></extra>")


CHART_HIDDEN = ("cycle_on", "cycle_past_sum", "cycle_years_used")
CYCLE_SIGNALS = ("next_year_eps", "cycle_eps", "cycle_trend")


def guidance_days(result, days):
    """The days in ``days``' window on which the company announced guidance the model used, with the guided
    growth (%) and what was guided (next quarter or the fiscal year). Empty when there is none."""

    guided = result.get("guidance")
    if guided is None or len(guided) == 0 or len(days) == 0:
        return pd.DataFrame(columns=["growth", "period"])
    guided = guided[(guided.index >= days[0]) & (guided.index <= days[-1])]
    return guided[["growth", "period"]]


def add_guidance_markers(fig, result, days, price, row=1):
    """A diamond on the close on each day the company announced guidance the model used; tapping one names the
    guided growth and what it covers. One legend entry. Nothing without a price or guidance."""

    guided = guidance_days(result, days)
    if guided.empty or price is None:
        return
    what = np.where(guided["period"].astype(str) == "quarter", "next quarter", "fiscal year")
    y = pd.Series(price).reindex(guided.index, method="ffill").to_numpy(dtype=float)
    trace = go.Scatter(x=guided.index, y=y, mode="markers", name="Guidance announced",
                       marker=dict(symbol="diamond", size=8, color=GUIDANCE_COLOR),
                       customdata=np.column_stack([guided["growth"].astype(float), what]),
                       hovertemplate="Guidance: %{customdata[0]:+.1f}% growth, %{customdata[1]}<extra></extra>")
    if row is None:
        fig.add_trace(trace)
    else:
        fig.add_trace(trace, row=row, col=1)

REPORTED_COLOR = "saddlebrown"  # reported figures (Kelvin's colour code: brown reported, grey analysts, black model)
GUIDANCE_PANELS = [("revenue", "quarter", "Revenue: next quarter guided vs reported"),
                   ("revenue", "year", "Revenue: fiscal year guided vs reported (last 4 quarters)"),
                   ("eps", "quarter", "EPS: next quarter guided vs reported"),
                   ("eps", "year", "EPS: fiscal year guided vs reported (last 4 quarters)")]


def guidance_points(guidance, quarters):
    """Each revenue or EPS figure a company guided, set beside what it then reported for that period.

    One row per guided figure: ``figure`` (revenue or eps), ``period`` (quarter or year), ``x`` (the release that
    reported the period, or about 35 days after its end when not reported yet), ``low``/``mid``/``high`` (revenue
    in the reporting currency; revenue growth turned into an amount against the year-earlier figure), ``actual``
    (the quarter, or the four quarters to the fiscal year's end), ``announced``, ``basis``, ``text`` and ``latest``
    (True for the last guidance given for that period). A figure under half or over three times the year-earlier
    one is taken as a misread (such as a reported figure in the outlook sentence) and left out."""

    columns = ["figure", "period", "x", "low", "mid", "high", "actual", "announced", "basis", "text", "latest"]
    if guidance is None or len(guidance) == 0 or quarters is None or quarters.empty:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(guidance).copy()
    frame = frame[frame["metric"].isin(["revenue", "revenue_growth", "eps"])]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    quarters = quarters.sort_index()
    series = {}
    for figure, column in [("revenue", "Revenue"), ("eps", "EPS")]:
        values = pd.to_numeric(quarters[column], errors="coerce") if column in quarters else pd.Series(dtype=float)
        values.index = pd.DatetimeIndex(values.index).normalize()
        series[figure] = values[~values.index.duplicated(keep="last")].dropna()

    def reported(figure, period, end):
        """The value for the period that ended on ``end`` and the day it was released (NaN, None if not yet)."""
        values = series[figure]
        dates = values.index
        after = values[(dates > end + pd.Timedelta(days=5)) & (dates <= end + pd.Timedelta(days=100))]
        if after.empty:
            return np.nan, None
        day = after.index[0]
        if period == "quarter":
            return float(after.iloc[0]), day
        last4 = values[values.index <= day].tail(4)
        if len(last4) < 4 or (last4.index[-1] - last4.index[0]).days > 400:
            return np.nan, day
        return float(last4.sum()), day

    rows = []
    for row in frame.itertuples():
        end = pd.to_datetime(row.period_end, errors="coerce")
        low, high = pd.to_numeric(row.low, errors="coerce"), pd.to_numeric(row.high, errors="coerce")
        if pd.isna(end) or not (np.isfinite(low) and np.isfinite(high)) or row.period not in ("quarter", "year"):
            continue
        figure = "eps" if row.metric == "eps" else "revenue"
        base, _ = reported(figure, row.period, end - pd.Timedelta(days=365))
        if row.metric == "revenue_growth":
            if not (np.isfinite(base) and base > 0):
                continue
            low, high = base * (1 + low / 100), base * (1 + high / 100)
        mid = (low + high) / 2
        actual, day = reported(figure, row.period, end)
        # Checked against the year-earlier figure, else what was reported for the period, else (not reported yet)
        # the latest figure: with none of them it cannot be checked and is left out.
        check = base if np.isfinite(base) and base > 0 else actual
        if not (np.isfinite(check) and check > 0) and day is None and len(series[figure]) >= 4:
            latest = series[figure]
            check = float(latest.iloc[-1] if row.period == "quarter" else latest.tail(4).sum())
        if not (np.isfinite(check) and check > 0 and 0.5 <= mid / check <= 3):
            continue
        rows.append({"figure": figure, "period": row.period, "x": day if day is not None else end + pd.Timedelta(days=35),
                     "low": min(low, high), "mid": mid, "high": max(low, high), "actual": actual,
                     "announced": pd.to_datetime(row.date).normalize(), "basis": getattr(row, "basis", ""),
                     "text": getattr(row, "text", ""), "end": end})
    if not rows:
        return pd.DataFrame(columns=columns)
    out = pd.DataFrame(rows).sort_values(["figure", "period", "end", "announced"])
    # Several figures can come on one day for one period (a revenue amount and a growth rate): keep the amount's.
    out = out.drop_duplicates(["figure", "period", "end", "announced"], keep="first")
    out["latest"] = ~out.duplicated(["figure", "period", "end"], keep="last")
    out["basis"] = out["basis"].fillna("").astype(str)
    return out[columns].reset_index(drop=True)


def guidance_figure(guidance, quarters, ticker="", mobile=False):
    """Guided revenue and EPS (the middle of the range, whiskers to its low and high) against what the company then
    reported, one panel each for next-quarter and fiscal-year guidance that the company gave. None without any."""

    points = guidance_points(guidance, quarters)
    if points.empty:
        return None
    # Only where there are reported figures to set the guidance against.
    first = pd.DatetimeIndex(quarters.index).normalize().min() - pd.Timedelta(days=60)
    points = points[points["x"] >= first]
    if points.empty:
        return None
    panels = [(figure, period, title) for figure, period, title in GUIDANCE_PANELS
              if ((points["figure"] == figure) & (points["period"] == period)).any()]
    revenue = points[points["figure"] == "revenue"]
    scale, unit = (1e9, "B") if len(revenue) and revenue["mid"].abs().max() >= 1e9 else (1e6, "M")
    height = 300 * len(panels) + 60
    fig = make_subplots(rows=len(panels), cols=1, vertical_spacing=(110 if mobile else 80) / height,
                        subplot_titles=[f"{ticker} {title}".strip() if i == 0 else title
                                        for i, (_, _, title) in enumerate(panels)])
    for row, (figure, period, _) in enumerate(panels, start=1):
        div = scale if figure == "revenue" else 1.0
        fmt = f"%{{y:,.2f}}{unit}" if figure == "revenue" else "%{y:,.2f}"
        column = "EPS" if figure == "eps" else "Revenue"
        values = pd.to_numeric(quarters[column], errors="coerce") if column in quarters else pd.Series(dtype=float)
        values.index = pd.DatetimeIndex(values.index).normalize()
        values = values[~values.index.duplicated(keep="last")].dropna()
        if period == "year":
            values = values.rolling(4).sum().dropna()
        values = values[values.index >= first]
        label = "Reported" if period == "quarter" else "Reported, last 4 quarters"
        fig.add_trace(go.Scatter(x=values.index, y=values / div, name=label, mode="lines+markers",
                                 line=dict(width=1.6, color=REPORTED_COLOR), marker=dict(size=5, color=REPORTED_COLOR),
                                 hovertemplate=f"{label}: {fmt}<extra></extra>"), row=row, col=1)
        part = points[(points["figure"] == figure) & (points["period"] == period)].copy()
        # Earlier updates for the same period step left of the release (12 days each), so the path of the
        # guidance toward what was reported reads left to right.
        later = part.groupby("x").cumcount(ascending=False)
        part["x"] = part["x"] - pd.to_timedelta(12 * later, unit="D")
        for latest, name, opacity in [(False, "Earlier guidance for the period", 0.35), (True, "Guidance (last given)", 1.0)]:
            shown = part[part["latest"] == latest]
            if shown.empty:
                continue
            what = np.column_stack([shown["low"] / div, shown["high"] / div, shown["announced"].dt.strftime("%Y-%m-%d"),
                                    shown["basis"].replace("", "basis not stated")])
            fig.add_trace(go.Scatter(
                x=shown["x"], y=shown["mid"] / div, name=name, mode="markers",
                marker=dict(symbol="diamond", size=9, color=GUIDANCE_COLOR, opacity=opacity),
                error_y=dict(type="data", symmetric=False, array=(shown["high"] - shown["mid"]) / div,
                             arrayminus=(shown["mid"] - shown["low"]) / div, color=GUIDANCE_COLOR, thickness=1.4, width=4),
                customdata=what,
                hovertemplate=(f"{name}: %{{customdata[0]:,.2f}} to %{{customdata[1]:,.2f}}"
                               + (unit if figure == "revenue" else "")
                               + " (given %{customdata[2]}, %{customdata[3]})<extra></extra>")), row=row, col=1)
        fig.update_yaxes(title_text=None if mobile else (f"Revenue ({unit})" if figure == "revenue" else "EPS"),
                         row=row, col=1)
    for annotation in fig.layout.annotations:
        annotation.update(font=dict(size=10 if mobile else 12), x=0, xanchor="left")
    fig.update_layout(height=height, hovermode="x unified", margin=dict(l=10, r=10, t=40, b=40))
    legends_under_panels(fig, len(panels), height, dates_every_row=True)
    return fig


def block_signals_figure(result, block, mobile=False):
    """Every input and output signal of one block over time: inputs in the upper panels, outputs in the lower ones.

    Signals on the same scale share a panel. Quarterly signals are drawn as steps (their value is held between
    updates), daily ones as lines. Returns None for a block with no signals to show.
    """

    spec = BLOCKS[block]
    panels = []
    quarterly = result["quarterly"]
    cycle_used = "cycle_on" in quarterly and bool((quarterly["cycle_on"] == 1).any())
    # Bookkeeping signals stay in the table; the through-cycle lines only show for a stock valued on them.
    hidden = set(CHART_HIDDEN) | (set() if cycle_used else set(CYCLE_SIGNALS))
    for side, names in [("Input", spec["inputs"]), ("Output", spec["outputs"])]:
        groups = {}
        for name in [name for name in names if name not in hidden]:
            groups.setdefault(SIGNALS[name][3], []).append(name)
        panels += [(side, axis, group) for axis, group in groups.items()]
    if not panels:
        return None
    titles = [f"{side}: " + ", ".join(SIGNALS[name][1] for name in group) for side, _, group in panels]
    fig = make_subplots(rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=min(0.09, 0.4 / len(panels)),
                        subplot_titles=titles)
    for row, (_, axis, group) in enumerate(panels, start=1):
        for name in group:
            scenario = next((case for case in SCENARIOS if name.endswith(f"_{case.lower()}")), None)
            fig.add_trace(_signal_trace(result, name, SCENARIO_COLORS.get(scenario)), row=row, col=1)
        fig.update_yaxes(title_text=None if mobile else AXIS_TITLES.get(axis), row=row, col=1)
    for annotation in fig.layout.annotations:
        annotation.update(font=dict(size=10 if mobile else 12), x=0, xanchor="left")
    fig.update_layout(height=max(320, (190 if mobile else 220) * len(panels) + 80), hovermode="x unified",
                      margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="left", x=0))
    return fig


def model_price_figure(result, ticker="", mobile=False):
    """The model's output over time: the risk-adjusted fair value and its bear-to-bull range against the close, the P/E the
    market pays for the expected EPS against the risk-adjusted P/E, and the gap between model and close."""

    daily, quarterly = result["daily"], result["quarterly"]
    # Room between the panels for each panel's own legend, right under it, and the next panel's title.
    height = 900
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=(110 if mobile else 80) / height,
                        row_heights=[0.5, 0.25, 0.25],
                        subplot_titles=[f"{ticker} risk-adjusted fair value per share and close".strip(),
                                        "P/E: what the market pays and what the model accepts",
                                        "Fair value vs close, %"])
    held = _held(quarterly[[f"eps_{name.lower()}" for name in SCENARIOS]] if not quarterly.empty else pd.DataFrame(
        columns=[f"eps_{name.lower()}" for name in SCENARIOS]), daily.index)
    roll = daily["eps_roll"] if "eps_roll" in daily else 1.0
    if {"cycle_on", "cycle_past_sum", "cycle_years_used"} <= set(quarterly.columns):
        # On through-cycle EPS the cases are next year's share of the cycle mean, like the expected EPS, so
        # the band sits around the line (one year's bull EPS on its own was 15x the cycle mean for AMD in 2018).
        cycle = _held(quarterly[["cycle_on", "cycle_past_sum", "cycle_years_used"]], daily.index)
        on = (cycle["cycle_on"] == 1) & np.isfinite(cycle["cycle_past_sum"]) & (cycle["cycle_years_used"] > 0)
        for column in held.columns:
            held[column] = held[column].where(~on, (cycle["cycle_past_sum"] + held[column]) / cycle["cycle_years_used"])
    bear = held["eps_bear"].where(held["eps_bear"] > 0) * roll * daily["acceptable_pe"]
    bull = held["eps_bull"].where(held["eps_bull"] > 0) * roll * daily["acceptable_pe"]
    # The risk-adjusted fair value is the main line: its P/E is set on next year's EPS and applied to next year's EPS,
    # so its gap with the close is like for like. The band is the bear-to-bull range around it. The model fair value
    # (no growth next year) puts the same P/E on the last four quarters' EPS and is the dashed line.
    fig.add_trace(go.Scatter(x=daily.index, y=bull, name="Bull case", mode="lines",
                             line=dict(width=0.6, color=SCENARIO_COLORS["Bull"]),
                             hovertemplate="Bull case: %{y:,.2f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=daily.index, y=bear, name="Bear case", mode="lines", fill="tonexty",
                             fillcolor="rgba(65, 105, 225, 0.10)", line=dict(width=0.6, color=SCENARIO_COLORS["Bear"]),
                             hovertemplate="Bear case: %{y:,.2f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=daily.index, y=daily["model_price"], name="Risk-adjusted fair value", mode="lines",
                             line=dict(width=2, color="royalblue"),
                             hovertemplate="Risk-adjusted fair value: %{y:,.2f}<extra></extra>"), row=1, col=1)
    if "now_price" in daily:
        fig.add_trace(go.Scatter(x=daily.index, y=daily["now_price"], name="Model fair value, no growth next year",
                                 mode="lines", line=dict(width=1.4, color="royalblue", dash="dash"),
                                 hovertemplate="Model fair value, no growth next year: %{y:,.2f}<extra></extra>"),
                      row=1, col=1)
    fig.add_trace(go.Scatter(x=daily.index, y=daily["close"], name="Close", mode="lines",
                             line=dict(width=1.6, color="dimgray"),
                             hovertemplate="Close: %{y:,.2f}<extra></extra>"), row=1, col=1)
    if "held_clean_eps" in daily:
        clean = daily["held_clean_eps"].astype(float)
        fig.add_trace(go.Scatter(x=daily.index, y=daily["close"] / clean.where(clean > 0), name="Market price / last four quarters' EPS",
                                 mode="lines", line=dict(width=1.4, color="dimgray"),
                                 hovertemplate="Market P/E on last four quarters' EPS: %{y:.1f}x<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=daily.index, y=daily["market_pe"], name="Market price / expected EPS", mode="lines",
                             line=dict(width=1.2, color="dimgray", dash="dash"),
                             hovertemplate="Market P/E on model EPS: %{y:.1f}x<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=daily.index, y=daily["acceptable_pe"], name="Risk-adjusted P/E", mode="lines",
                             line=dict(width=1.6, color="goldenrod"),
                             hovertemplate="Risk-adjusted P/E: %{y:.1f}x<extra></extra>"), row=2, col=1)
    if "now_pe" in daily:
        fig.add_trace(go.Scatter(x=daily.index, y=daily["now_pe"], name="Model P/E", mode="lines",
                                 line=dict(width=1.4, color="goldenrod", dash="dash"),
                                 hovertemplate="Model P/E: %{y:.1f}x<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=daily.index, y=daily["residual_pct"], name="Risk-adjusted fair value vs close", mode="lines",
                             line=dict(width=1.6, color="teal"),
                             hovertemplate="Risk-adjusted fair value vs close: %{y:+.1f}%<extra></extra>"), row=3, col=1)
    if "now_residual_pct" in daily:
        fig.add_trace(go.Scatter(x=daily.index, y=daily["now_residual_pct"], name="Model fair value (no growth next year) vs close",
                                 mode="lines", line=dict(width=1.2, color="teal", dash="dash"),
                                 hovertemplate="Model fair value, no growth next year, vs close: %{y:+.1f}%<extra></extra>"), row=3, col=1)
    fig.add_hline(y=0, line=dict(color="gray", width=1, dash="dot"), row=3, col=1)
    # A dotted line at every update of the quarterly part that falls in the window.
    if len(daily):
        inside = quarterly.index[(quarterly.index >= daily.index[0]) & (quarterly.index <= daily.index[-1])]
        fig.layout.shapes = list(fig.layout.shapes) + [
            dict(type="line", x0=when, x1=when, y0=0, y1=1, xref="x", yref="paper", layer="below",
                 line=dict(color="rgba(120, 120, 120, 0.35)", width=1, dash="dot")) for when in inside]
    add_guidance_markers(fig, result, daily.index, daily["close"])
    for annotation in fig.layout.annotations:
        annotation.update(font=dict(size=10 if mobile else 12), x=0, xanchor="left")
    fig.update_layout(height=height, hovermode="x unified", margin=dict(l=10, r=10, t=40, b=40))
    legends_under_panels(fig, 3, height)
    return fig


def price_and_fundamentals_figure(result, ticker="", mobile=False):
    """Close and risk-adjusted fair value on the left axis; revenue growth (the latest quarter against the same quarter a year
    earlier, and a year over the growth history) and gross margin (%) on the right; earnings as an
    index (highest = 100) on a second right-hand axis. Growth, margin and earnings are held from each release."""

    daily = result["daily"]
    fig = go.Figure()
    for name, label, style in [("close", "Close", dict(width=1.6, color="dimgray")),
                               ("model_price", "Risk-adjusted fair value", dict(width=2, color="royalblue")),
                               ("now_price", "Model fair value, no growth next year", dict(width=1.4, color="royalblue", dash="dash"))]:
        if name in daily:
            fig.add_trace(go.Scatter(x=daily.index, y=daily[name], name=label, mode="lines", line=style, yaxis="y",
                                     hovertemplate=f"{label}: %{{y:,.2f}}<extra></extra>"))
    for name, label, color, dash in [
            ("held_quarter_yoy", "Revenue growth, latest quarter vs a year ago", "crimson", "solid"),
            ("held_guided_growth", "Revenue growth the company guided", "crimson", "dot"),
            ("held_cagr", "Revenue growth, a year over the growth history", "seagreen", "dash"),
            ("held_gross_margin", "Gross margin", "darkorange", "dash")]:
        if name in daily and daily[name].notna().any():
            fig.add_trace(go.Scatter(x=daily.index, y=daily[name], name=label, mode="lines", line_shape="hv",
                                     line=dict(width=2.2 if dash == "dot" else 1.4, color=color, dash=dash), yaxis="y2",
                                     hovertemplate=f"{label}: %{{y:.1f}}%<extra></extra>"))
    earnings = daily["held_clean_eps"] if "held_clean_eps" in daily else pd.Series(dtype=float)
    top = earnings.max() if len(earnings.dropna()) else np.nan
    if np.isfinite(top) and top > 0:
        fig.add_trace(go.Scatter(x=daily.index, y=earnings / top * 100, name="Earnings (highest = 100)", mode="lines",
                                 line_shape="hv", line=dict(width=1.4, color="mediumpurple", dash="dot"), yaxis="y3",
                                 hovertemplate="Earnings: %{y:.0f} (highest = 100)<extra></extra>"))
    add_guidance_markers(fig, result, daily.index, daily["close"] if "close" in daily else None, row=None)
    small = 9 if mobile else 11
    fig.update_layout(
        height=400 if mobile else 440, hovermode="x unified", margin=dict(l=10, r=10, t=30, b=10),
        title=dict(text=f"{ticker} price against growth, gross margin and earnings".strip(),
                   font=dict(size=10 if mobile else 12), x=0, xanchor="left"),
        xaxis=dict(domain=[0, 0.86]),
        yaxis=dict(title=dict(text="Price", font=dict(size=small))),
        yaxis2=dict(title=dict(text="%", font=dict(size=small)), overlaying="y", side="right", anchor="x",
                    showgrid=False, zeroline=True, zerolinecolor="lightgray"),
        yaxis3=dict(title=dict(text="Earnings index", font=dict(size=small)), overlaying="y", side="right",
                    anchor="free", position=1.0, showgrid=False, range=[0, 105]),
        legend=dict(orientation="h", yanchor="top", y=-0.12, x=0, xanchor="left", entrywidth=0.5,
                    entrywidthmode="fraction", font=dict(size=small)))
    return fig


def fair_value_change_figure(result, ticker="", months=FAIR_VALUE_CHANGE_MONTHS, mobile=False):
    """The risk-adjusted fair value's change over a rolling window, split into the part from earnings (shaded, first)
    and the part from the P/E, against the close's change over the same window; dotted lines mark the releases."""

    daily, quarterly = result["daily"], result["quarterly"]
    change = fair_value_change(daily, months)
    fig = go.Figure()
    for column, label, style, extra in [
            ("from_earnings_pct", "From earnings", dict(width=2.2, color="seagreen"),
             dict(fill="tozeroy", fillcolor="rgba(46, 139, 87, 0.15)")),
            ("from_pe_pct", "From P/E", dict(width=1.4, color="goldenrod"), {}),
            ("fair_value_change_pct", "Fair value change", dict(width=1.4, color="royalblue", dash="dash"), {}),
            ("close_change_pct", "Close change", dict(width=1.8, color="dimgray"), {})]:
        fig.add_trace(go.Scatter(x=change.index, y=change[column], name=label, mode="lines", line=style,
                                 hovertemplate=f"{label}: %{{y:+.1f}}%<extra></extra>", **extra))
    fig.add_hline(y=0, line=dict(color="gray", width=1, dash="dot"))
    if len(daily):
        inside = quarterly.index[(quarterly.index >= daily.index[0]) & (quarterly.index <= daily.index[-1])]
        fig.layout.shapes = list(fig.layout.shapes) + [
            dict(type="line", x0=when, x1=when, y0=0, y1=1, xref="x", yref="paper", layer="below",
                 line=dict(color="rgba(120, 120, 120, 0.35)", width=1, dash="dot")) for when in inside]
    # A fair value that starts from a tiny EPS can change by thousands of % for months, which flattens every other
    # day: the axis opens on the close's range and the usual earnings part (5th to 95th percentile), with 0 and
    # today's values, and the hover shows anything beyond it.
    y_range = None
    close_change = change["close_change_pct"].dropna()
    earnings = change["from_earnings_pct"].dropna()
    if len(close_change) or len(earnings):
        latest = change.dropna(how="all").iloc[-1].to_numpy(dtype=float)
        bounds = [0.0, *latest[np.isfinite(latest)]]
        if len(close_change):
            bounds += [close_change.min(), close_change.max()]
        if len(earnings):
            bounds += [earnings.quantile(0.05), earnings.quantile(0.95)]
        low, high = min(bounds), max(bounds)
        pad = 0.1 * (high - low) if high > low else 10.0
        y_range = [low - pad, high + pad]
    small = 9 if mobile else 11
    fig.update_layout(
        height=400 if mobile else 440, hovermode="x unified", margin=dict(l=10, r=10, t=30, b=10),
        title=dict(text=f"{ticker} fair value change over {int(months)} months, from earnings and from P/E, "
                        f"against the close".strip(), font=dict(size=10 if mobile else 12), x=0, xanchor="left"),
        yaxis=dict(title=None if mobile else dict(text="% change", font=dict(size=small)), ticksuffix="%", range=y_range, automargin=True),
        legend=dict(orientation="h", yanchor="top", y=-0.12, x=0, xanchor="left", font=dict(size=small)))
    return fig


def premium_figure(calibration, ticker="", mobile=False):
    """Calibration on history: the trailing P/E the market paid against the one the fundamentals and the explained
    premium give (both walk-forward), and the close against the price forecast a quarter earlier."""

    history = calibration["history"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Trailing P/E: market against model", "Close against the forecast made a quarter before"))
    explained_pe = history["justified_pe"] * np.exp(history["explained_premium"])
    for y, name, style in [(history["actual_pe"], "Market trailing P/E", dict(width=1.8, color="dimgray")),
                           (history["justified_pe"], "Justified by fundamentals", dict(width=1.2, color="seagreen", dash="dot")),
                           (explained_pe, "Justified + explained premium", dict(width=2, color="royalblue"))]:
        fig.add_trace(go.Scatter(x=history.index, y=y, name=name, mode="lines", line=style,
                                 hovertemplate=f"{name}: %{{y:.1f}}x<extra></extra>"), row=1, col=1)
    shifted = history[["forecast", "bear", "bull"]].copy()
    shifted.index = shifted.index + pd.DateOffset(months=3)
    if shifted["bear"].notna().any():
        fig.add_trace(go.Scatter(x=shifted.index, y=shifted["bull"], mode="lines", line=dict(width=0), showlegend=False,
                                 hoverinfo="skip"), row=2, col=1)
        fig.add_trace(go.Scatter(x=shifted.index, y=shifted["bear"], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(65,105,225,0.12)", name="Bear-to-bull band (set then)",
                                 hoverinfo="skip"), row=2, col=1)
    fig.add_trace(go.Scatter(x=history.index, y=history["close"], name="Close", mode="lines",
                             line=dict(width=1.8, color="dimgray"), showlegend=False,
                             hovertemplate="Close: %{y:,.2f}<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=shifted.index, y=shifted["forecast"], name="Forecast a quarter before", mode="lines",
                             line=dict(width=1.4, color="royalblue"),
                             hovertemplate="Forecast: %{y:,.2f}<extra></extra>"), row=2, col=1)
    today = calibration["today"]
    for value, label, color in [(today["bear"], "Bear", "firebrick"), (today["base"], "Base", "royalblue"),
                                (today["bull"], "Bull", "seagreen")]:
        if np.isfinite(value):
            fig.add_trace(go.Scatter(x=[today["date"], today["horizon"]], y=[today["close"], value], mode="lines+markers",
                                     name=f"{label} next quarter", line=dict(width=1.4, color=color, dash="dash"),
                                     hovertemplate=f"{label}: %{{y:,.2f}}<extra></extra>"), row=2, col=1)
    small = 9 if mobile else 11
    fig.update_layout(height=560 if mobile else 620, hovermode="x unified", margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", yanchor="top", y=-0.06, x=0, entrywidth=0.5,
                                  entrywidthmode="fraction", font=dict(size=small)))
    fig.update_annotations(font=dict(size=small))
    return fig


def items_table(result, tracked=None):
    """The register after the gate and router, for display: where each item goes and what it does."""

    items = result["items"].copy()
    if items.empty:
        return pd.DataFrame(columns=["Item", "Type", "Goes to", "Effect", "Gate"])
    unit = np.where(items["Route"] == "Scenario engine", "% of EPS", "P/E points")
    items["Effect"] = [f"{effect:+.1f} {text}" if np.isfinite(effect) else "not sized" for effect, text in zip(items["Effect"], unit)]
    table = items.rename(columns={"Route": "Goes to"})[["Item", "Type", "Goes to", "Effect", "Gate"]]
    if tracked is not None and len(tracked) == len(table):
        table["Mentions"] = tracked["Mentions"].to_numpy()
        table["Stale"] = np.where(tracked["Stale"].to_numpy(), "not mentioned lately", "")
    table["In the model"] = items["Gate"].to_numpy() == MODELLED
    return table
