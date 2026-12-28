"""Illustrations (made-up prices) of how each signal rule enters and exits.

They sit under the rule's settings so the numbers in the settings and the labels in the picture match. The
prices are invented to show the mechanism clearly; periods in the labels come from the settings, while the
lines are drawn with short periods so the pattern fits in a few bars.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

UP, DOWN = "seagreen", "indianred"
LEVEL, AVERAGE, SLOW_AVERAGE, TEXT = "royalblue", "darkorange", "mediumpurple", "#333"
TREND_SLOW = "gray"
LABEL_BACKGROUND = "rgba(255,255,255,0.85)"


def bars_from_closes(closes, wick=0.6, gaps=None):
    """Candles around a close path: each bar opens at the prior close (plus an optional gap)."""

    closes = np.asarray(closes, dtype=float)
    gaps = np.zeros(len(closes)) if gaps is None else np.asarray(gaps, dtype=float)
    opens = np.concatenate([[closes[0] - 0.5], closes[:-1]]) + gaps
    highs = np.maximum(opens, closes) + wick
    lows = np.minimum(opens, closes) - wick
    return pd.DataFrame({"Open": opens, "High": highs, "Low": lows, "Close": closes})


def candles(fig, frame, **position):
    fig.add_trace(go.Candlestick(
        x=list(range(1, len(frame) + 1)), open=frame["Open"], high=frame["High"], low=frame["Low"],
        close=frame["Close"], showlegend=False, increasing_line_color=UP, decreasing_line_color=DOWN,
        hoverinfo="skip",
    ), **position)


def line(fig, values, color, dash=None, **position):
    fig.add_trace(go.Scatter(x=list(range(1, len(values) + 1)), y=values, mode="lines", showlegend=False,
                             hoverinfo="skip", line=dict(color=color, width=1.6, dash=dash)), **position)


def note(fig, x, y, text, color=TEXT, ax=0, ay=-40, arrow=True, **extra):
    fig.add_annotation(x=x, y=y, text=text, ax=ax, ay=ay, showarrow=arrow, arrowhead=2, arrowcolor=color,
                       font=dict(size=10, color=color), bgcolor=LABEL_BACKGROUND, **extra)


def finish(fig, y_range=None, height=290, title="How the rule trades (illustration)"):
    fig.update_layout(height=height, margin=dict(l=5, r=5, t=30, b=5), title=dict(text=title, font=dict(size=13)),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showticklabels=False, showgrid=False, rangeslider_visible=False)
    fig.update_yaxes(showticklabels=False, showgrid=False)
    if y_range is not None:
        fig.update_yaxes(range=y_range)
    return fig


def day_breakout_figure(lookback=10, exit_mode="top_range", keep_fraction=2 / 3, ma_label="SMA 20", break_days=1):
    """Day breakout: buy-stop above the prior N-day high, then the chosen overnight exit."""

    # (open, high, low, close): a base under 104, the breakout day, two strong closes, then a pullback.
    bars = [(100, 102, 98.5, 101), (101, 103, 99.5, 99.8), (99.8, 101.5, 98, 100.6), (100.6, 104, 100, 103.2),
            (103.2, 103.6, 100.5, 101.4), (101.4, 102.4, 99.8, 100.2), (100.2, 102.8, 99.6, 102.2),
            (102.2, 103.4, 101, 101.8), (101.8, 102.6, 100.4, 102.1), (102.1, 103.5, 101.2, 102.9),
            (103.4, 108, 102.8, 107.6), (107.6, 110.5, 106.8, 110.1), (110.1, 112.4, 109.4, 112.0),
            (112.0, 113.0, 108.6, 109.4), (109.4, 110.2, 106.5, 107.0), (107.0, 108.0, 104.2, 104.6)]
    frame = pd.DataFrame(bars, columns=["Open", "High", "Low", "Close"])
    breakout = 10
    level = frame["High"].iloc[:breakout].max()
    ma = frame["Close"].rolling(6, min_periods=1).mean()
    location = (frame["Close"] - frame["Low"]) / (frame["High"] - frame["Low"])
    exit_pct = (1 - keep_fraction) * 100
    # The daily-break line is drawn with at most 3 days so it reacts within the few bars shown.
    break_days = max(1, int(break_days))
    prior_average = frame["Close"].shift(1).rolling(min(break_days, 3), min_periods=1).mean()
    break_label = "yesterday's close" if break_days == 1 else f"the prior {break_days}-day<br>average close"
    if exit_mode == "same_day":
        exit_index, exit_text = breakout, "Sell at the close<br>(never held overnight)"
    elif exit_mode == "above_ma":
        exit_index = next((i for i in range(breakout, len(frame)) if frame["Close"].iloc[i] < ma.iloc[i]), len(frame) - 1)
        exit_text = f"First close below<br>the {ma_label}: sell"
    elif exit_mode == "daily_break":
        exit_index = next((i for i in range(breakout, len(frame)) if frame["Close"].iloc[i] < prior_average.iloc[i]),
                          len(frame) - 1)
        exit_text = f"Close below<br>{break_label}: sell"
    else:
        exit_index = next((i for i in range(breakout, len(frame)) if location.iloc[i] < keep_fraction), len(frame) - 1)
        exit_text = f"Close more than {exit_pct:.0f}%<br>below the high: sell"

    fig = go.Figure()
    candles(fig, frame)
    fig.add_shape(type="line", x0=0.5, x1=breakout + 1.5, y0=level, y1=level, line=dict(color=LEVEL, dash="dash"))
    note(fig, 3, level, f"Prior {lookback}-day high", LEVEL, arrow=False, yshift=9)
    if exit_mode == "above_ma":
        line(fig, ma, AVERAGE)
        note(fig, 3, ma.iloc[2], ma_label, AVERAGE, arrow=False, yshift=-14)
    elif exit_mode == "daily_break" and break_days > 1:
        line(fig, prior_average, AVERAGE, dash="dot")
    elif exit_mode == "top_range":
        # Shade the hold zone of the breakout bar: within the exit % of the day's high.
        high, low = frame["High"].iloc[breakout], frame["Low"].iloc[breakout]
        fig.add_shape(type="rect", x0=breakout + 0.6, x1=breakout + 1.4, y0=low + keep_fraction * (high - low),
                      y1=high, fillcolor=UP, opacity=0.35, line_width=0)
    note(fig, breakout + 1, level, "Buy-stop fills<br>at the high", ax=-50, ay=55)
    hold_text = (f"Close within {exit_pct:.0f}% of the high: hold" if exit_mode == "top_range"
                 else f"Close not below<br>{break_label}: hold" if exit_mode == "daily_break"
                 else f"Close above the {ma_label}: hold")
    if exit_index > breakout:
        note(fig, breakout + 1, frame["High"].iloc[breakout], hold_text, UP, ax=-45, ay=-28)
    same_day = exit_index == breakout
    note(fig, exit_index + 1, frame["Close"].iloc[exit_index], exit_text, DOWN,
         ax=-50 if same_day else 0, ay=-45 if same_day else 60)
    return finish(fig, [93, 115])


def ma_rule_figure(fast_label="EMA 20", slow_label="SMA 50", buy_text="Fast MA crosses above slow MA",
                   sell_text="Fast MA crosses below slow MA"):
    """Moving-average rule: buy and sell when the rule's conditions first become true."""

    steps = np.r_[np.linspace(100, 94, 8), np.linspace(94, 110, 14), np.linspace(110, 98, 12)]
    closes = steps + np.sin(np.arange(len(steps)) * 1.7) * 0.8
    frame = bars_from_closes(closes)
    fast = pd.Series(closes).ewm(span=4, adjust=False).mean()
    slow = pd.Series(closes).rolling(9, min_periods=1).mean()
    above = fast > slow
    buy = next(i for i in range(9, len(closes)) if above[i] and not above[i - 1])
    sell = next(i for i in range(buy + 1, len(closes)) if not above[i] and above[i - 1])

    fig = go.Figure()
    candles(fig, frame)
    line(fig, fast, AVERAGE)
    line(fig, slow, SLOW_AVERAGE)
    note(fig, 2, fast.iloc[1], fast_label, AVERAGE, arrow=False, yshift=12)
    note(fig, 6, slow.iloc[5], slow_label, SLOW_AVERAGE, arrow=False, yshift=-16)
    note(fig, buy + 1, frame["Low"].iloc[buy], f"BUY: {buy_text}", UP, ax=20, ay=45)
    note(fig, sell + 1, frame["High"].iloc[sell], f"SELL: {sell_text}", DOWN, ax=-30, ay=-45)
    return finish(fig)


def breakout_figure(lookback=20, volume_multiple=1.5, exit_ma=200):
    """Breakout: first close above the prior N-bar high; sell on a close below the exit SMA."""

    closes = np.r_[[100, 101.5, 99.5, 101, 102.5, 100.5, 99, 100.8, 102.2, 101, 100, 101.6],
                   [105.2, 106.5, 107.2, 105.8, 104, 102.4, 101.2, 99.6]]
    frame = bars_from_closes(closes, wick=0.7)
    volume = np.r_[np.full(12, 1.0) + np.sin(np.arange(12)) * 0.15, [2.3, 1.4, 1.2, 1.0, 1.1, 1.2, 1.3, 1.5]]
    breakout = 12
    high = frame["High"].iloc[:breakout].max()
    average = pd.Series(np.r_[np.full(4, 99.0), closes]).rolling(10).mean().iloc[4:].bfill().reset_index(drop=True)
    exit_index = next(i for i in range(breakout + 1, len(frame)) if frame["Close"].iloc[i] < average.iloc[i])

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    candles(fig, frame, row=1, col=1)
    line(fig, average, SLOW_AVERAGE, row=1, col=1)
    fig.add_shape(type="line", x0=0.5, x1=breakout + 1.5, y0=high, y1=high, line=dict(color=LEVEL, dash="dash"),
                  row=1, col=1)
    fig.add_annotation(x=3, y=high, text=f"Prior {lookback}-bar high", showarrow=False, yshift=9,
                       font=dict(size=10, color=LEVEL), row=1, col=1)
    fig.add_annotation(x=4, y=average.iloc[3], text=f"{exit_ma}-bar SMA", showarrow=False, yshift=-12,
                       font=dict(size=10, color=SLOW_AVERAGE), bgcolor=LABEL_BACKGROUND, row=1, col=1)
    fig.add_trace(go.Bar(x=list(range(1, len(frame) + 1)), y=volume, showlegend=False, hoverinfo="skip",
                         marker_color=["darkorange" if i == breakout else "lightgray" for i in range(len(frame))]),
                  row=2, col=1)
    fig.add_annotation(x=breakout + 1, y=frame["Close"].iloc[breakout],
                       text=f"BUY: close above the high<br>(Signal Analysis: on ≥{volume_multiple:g}x volume)",
                       ax=-65, ay=-40, arrowhead=2, arrowcolor=UP, font=dict(size=10, color=UP),
                       bgcolor=LABEL_BACKGROUND, row=1, col=1)
    fig.add_annotation(x=exit_index + 1, y=frame["Close"].iloc[exit_index], text=f"SELL: close below<br>the {exit_ma}-bar SMA",
                       ax=-45, ay=35, arrowhead=2, arrowcolor=DOWN, font=dict(size=10, color=DOWN),
                       bgcolor=LABEL_BACKGROUND, row=1, col=1)
    fig.add_annotation(x=2, y=1.6, text="Volume", showarrow=False, font=dict(size=9, color="gray"), row=2, col=1)
    return finish(fig, height=320)


def pullback_figure(pullback_ema=20, trend_mid=50, trend_slow=200, min_depth_atr=1.5, swing_bars=20,
                    pullback_bars=5):
    """Pullback in an uptrend: a dip to the EMA, then the first close above the prior bar's high.

    Every setting is drawn where it acts, numbered in the order the rule checks them, with the steps spelled
    out under the chart: the two trend MAs, the swing-high lookback as a bracket over the bars it scans, the
    pullback window as a shaded band of the last bars, the dip depth and the pullback EMA.
    """

    closes = np.r_[np.linspace(95, 108, 12), [109.5, 108.2, 106.6, 105.3, 104.6, 104.9, 106.4, 107.8, 109.6, 111]]
    frame = bars_from_closes(closes, wick=0.6)
    ema = pd.Series(closes).ewm(span=8, adjust=False).mean()
    fast_trend = pd.Series(np.linspace(93, 103, len(closes)))
    slow_trend = pd.Series(np.linspace(90, 95.5, len(closes)))
    swing = 12
    trigger = 18  # first close above the prior bar's high after the dip
    low_bar = int(frame["Low"].iloc[swing:trigger + 1].idxmin())
    swing_high, dip_low = frame["High"].iloc[swing], frame["Low"].iloc[low_bar]
    window_start = trigger - 4  # five bars drawn, ending on the signal bar
    lookback_start = trigger - 12  # the bars before the signal bar searched for the swing high
    bracket_y = swing_high + 2

    fig = go.Figure()
    fig.add_shape(type="rect", x0=window_start + 0.5, x1=trigger + 1.5, y0=dip_low - 1.6, y1=swing_high + 0.9,
                  fillcolor=LEVEL, opacity=0.12, line_width=0)
    note(fig, (window_start + trigger) / 2 + 1, dip_low - 1.6, f"③ Pullback window:<br>last {pullback_bars} bars",
         LEVEL, arrow=False, yanchor="top")
    fig.add_shape(type="path", path=f"M {lookback_start + 0.5},{bracket_y - 0.6} V {bracket_y} H {trigger + 0.5} "
                  f"V {bracket_y - 0.6}", line=dict(color=TEXT, width=1))
    note(fig, (lookback_start + trigger) / 2 + 0.5, bracket_y, f"② Swing high lookback: {swing_bars} bars", TEXT,
         arrow=False, yshift=9)
    candles(fig, frame)
    line(fig, ema, AVERAGE)
    line(fig, fast_trend, SLOW_AVERAGE)
    line(fig, slow_trend, TREND_SLOW, dash="dot")
    note(fig, 3, ema.iloc[1], f"③ Pullback EMA {pullback_ema}", AVERAGE, arrow=False, yshift=12, xanchor="left")
    note(fig, 1, fast_trend.iloc[0], f"① Fast MA {trend_mid} (rising)", SLOW_AVERAGE, arrow=False, yshift=-10,
         xanchor="left")
    note(fig, 1, slow_trend.iloc[0], f"① Slow MA {trend_slow}", TREND_SLOW, arrow=False, yshift=-10, xanchor="left")
    note(fig, swing + 1, swing_high, "Swing high", TEXT, ax=-35, ay=-12)
    depth_x = swing + 0.4
    fig.add_shape(type="line", x0=depth_x, x1=low_bar + 1, y0=dip_low, y1=dip_low, line=dict(color=DOWN, width=1, dash="dot"))
    fig.add_annotation(x=depth_x, y=dip_low, ax=depth_x, ay=swing_high, xref="x", yref="y", axref="x", ayref="y",
                       showarrow=True, arrowhead=2, arrowside="end+start", arrowcolor=DOWN, text="")
    note(fig, depth_x - 0.2, (swing_high + dip_low) / 2, f"③ Dip ≥ {min_depth_atr:g} ATR", DOWN, arrow=False,
         xanchor="right")
    note(fig, trigger + 1, frame["High"].iloc[trigger], "④ BUY", UP, ax=-5, ay=-40)
    steps = [
        f"① Trend: fast MA {trend_mid} rising, above slow MA {trend_slow}",
        f"② Swing high: highest high of the {swing_bars} bars before",
        f"③ In the last {pullback_bars} bars the low fell ≥ {min_depth_atr:g} ATR",
        f"    below the swing high and reached the {pullback_ema} EMA",
        "④ BUY: first close above the prior bar's high",
    ]
    fig.add_annotation(x=0, y=0, xref="paper", yref="paper", xanchor="left", yanchor="top", yshift=-6, align="left",
                       showarrow=False, text="<br>".join(steps), font=dict(size=11, color=TEXT))
    finish(fig, [slow_trend.min() - 2.5, bracket_y + 2.5], height=440)
    fig.update_layout(margin=dict(b=95))
    fig.update_xaxes(range=[0.3, len(frame) + 0.7])
    return fig


def reversal_figure(lookback=20, trend_mid=50, trend_slow=200, max_hold=10):
    """Reversal: in a long-term uptrend, buy the first close below the prior N-bar low; sell on the bounce."""

    closes = np.r_[np.linspace(100, 109, 10), [108.4, 109.2, 108.6, 107.5, 106.8, 105.2, 104.4, 105.6, 107.2, 108.8]]
    frame = bars_from_closes(closes, wick=0.6)
    trend = pd.Series(np.linspace(94, 101, len(closes)))
    signal = 16
    low = frame["Low"].iloc[signal - 10:signal].min()
    exit_index = next(i for i in range(signal + 1, len(frame)) if frame["Close"].iloc[i] > frame["High"].iloc[i - 1])

    fig = go.Figure()
    candles(fig, frame)
    line(fig, trend, SLOW_AVERAGE, dash="dot")
    fig.add_shape(type="line", x0=signal - 9.5, x1=signal + 1.5, y0=low, y1=low, line=dict(color=LEVEL, dash="dash"))
    note(fig, signal - 6, low, f"Prior {lookback}-bar low", LEVEL, arrow=False, yshift=-10)
    note(fig, 5, trend.iloc[4], f"Above the {trend_slow}-bar MA, {trend_mid} above it", SLOW_AVERAGE, arrow=False,
         yshift=-12)
    note(fig, signal + 1, frame["Low"].iloc[signal], "BUY: first close below<br>the low, in an uptrend", UP,
         ax=-60, ay=40)
    note(fig, exit_index + 1, frame["High"].iloc[exit_index],
         f"SELL: first close above the prior<br>bar's high, or after {max_hold} bars", DOWN, ax=-30, ay=-45)
    return finish(fig)


def opening_bar_figure(min_move=0.0, skip_bars=2, exit_mode="pullback", bar_minutes=5, custom=None):
    """First-5-minute day trade: a green first bar buys at its close, stop at its low, then the chosen exit."""

    from analysis.opening_bar import exit_session

    # (open, high, low, close) of intraday bars: a green first bar, a run up with a dip, then a pullback break.
    bars = [(100, 101.4, 99.6, 101.2), (101.2, 101.9, 100.8, 101.7), (101.7, 102.2, 101.0, 101.3),
            (101.3, 102.6, 101.2, 102.4), (102.4, 103.3, 102.1, 103.0), (103.0, 103.2, 102.3, 102.6),
            (102.6, 103.8, 102.5, 103.6), (103.6, 104.3, 103.3, 104.1), (104.1, 104.2, 103.2, 103.5),
            (103.5, 103.9, 102.9, 103.1), (103.1, 103.4, 102.4, 102.7), (102.7, 103.0, 102.2, 102.5)]
    frame = pd.DataFrame(bars, columns=["Open", "High", "Low", "Close"])
    entry, stop = frame["Close"].iloc[0], frame["Low"].iloc[0]
    # Up to 4 skipped bars are drawn so the exit still fits in the picture.
    drawn_skip = min(max(int(skip_bars), 0), 4)
    exit_bar, exit_price, reason = exit_session(frame, entry, stop, drawn_skip, "close", exit_mode, custom=custom)

    fig = go.Figure()
    candles(fig, frame)
    if drawn_skip:
        fig.add_shape(type="rect", x0=1.5, x1=drawn_skip + 1.5, y0=98.6, y1=105.2, fillcolor=TREND_SLOW,
                      opacity=0.12, line_width=0)
        bars_text = "bar" if skip_bars == 1 else "bars"
        note(fig, 1.5 + drawn_skip / 2, 105.0, f"Next {skip_bars} {bars_text} ignored", TEXT, arrow=False)
    fig.add_shape(type="line", x0=0.6, x1=len(frame) + 0.4, y0=stop, y1=stop, line=dict(color=DOWN, dash="dash"))
    note(fig, len(frame) - 1.5, stop, "Stop: first bar's low", DOWN, arrow=False, yshift=-10)
    move_text = "Close > open" if not min_move else f"Close ≥ open + {min_move:g}"
    note(fig, 1, frame["Low"].iloc[0], f"Long day ({move_text}):<br>BUY at the first bar's close", UP, ax=45, ay=35)
    if exit_mode == "custom":
        rule = custom.describe() if custom is not None else "the custom exit"
        sell_text = f"{rule}:<br>SELL all at its close" if reason == "Custom" else f"{rule} never held:<br>sold before the close"
        note(fig, exit_bar + 1, frame["High"].iloc[exit_bar], sell_text, DOWN, ax=-20, ay=-50)
    elif exit_mode == "lower_high":
        highs = frame["High"].to_numpy()
        fig.add_shape(type="line", x0=exit_bar - 0.4, x1=exit_bar + 1.4, y0=highs[exit_bar - 1], y1=highs[exit_bar - 1],
                      line=dict(color=LEVEL, dash="dot"))
        note(fig, exit_bar + 1, highs[exit_bar], "High below the prior<br>bar's high: SELL all<br>at its close", DOWN,
             ax=0, ay=-50)
    else:
        closes = frame["Close"].to_numpy()
        pullback_bar = max(k for k in range(drawn_skip + 1, exit_bar) if closes[k] < closes[k - 1])
        pullback = closes[pullback_bar]
        fig.add_shape(type="line", x0=pullback_bar + 0.6, x1=exit_bar + 1.4, y0=pullback, y1=pullback,
                      line=dict(color=LEVEL, dash="dot"))
        note(fig, pullback_bar + 1, frame["High"].iloc[pullback_bar], "Close below the prior<br>close = pullback",
             LEVEL, ax=-10, ay=-40)
        note(fig, exit_bar + 1, exit_price, "Next close below the<br>pullback: SELL all", DOWN, ax=-15, ay=50)
    return finish(fig, [97.6, 105.6], title=f"How the rule trades (illustration, {bar_minutes}-minute bars)")


def macd_bollinger_figure(ma_period=20, stop_pct=3.0, exit_on_ma_down=False, widen_pct=10.0, widen_days=5):
    """MACD + Bollinger breakout: buy when the MACD histogram turns positive, the bands widen and the close is
    above a rising SMA; sell at the first close below the SMA (or at the stop)."""

    # An uptrend, a shallow dip that turns the MACD histogram negative, then the push that turns it positive.
    closes = np.r_[np.linspace(96, 101, 8), [101.6, 101.2, 101.0, 101.1, 102.6],
                   [104.4, 106.0, 107.2, 108.2, 108.8, 108.4, 107.0, 105.2, 103.6]]
    frame = bars_from_closes(closes, wick=0.5)
    period = 6  # short so the lines react within the bars shown
    sma = frame["Close"].rolling(period, min_periods=1).mean()
    spread = frame["Close"].rolling(period, min_periods=2).std().bfill() * 2
    upper, lower = sma + spread, sma - spread
    close = frame["Close"]
    macd = close.ewm(span=4, adjust=False).mean() - close.ewm(span=9, adjust=False).mean()
    hist = (macd - macd.ewm(span=3, adjust=False).mean()).to_numpy()
    entry = next(i for i in range(8, len(frame))
                 if hist[i] > 0 >= hist[i - 1] and close.iloc[i] > sma.iloc[i] > sma.iloc[i - 1])
    exit_index = next((i for i in range(entry + 1, len(frame)) if close.iloc[i] < sma.iloc[i]), len(frame) - 1)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.04)
    candles(fig, frame, row=1, col=1)
    line(fig, sma, AVERAGE, row=1, col=1)
    line(fig, upper, LEVEL, dash="dot", row=1, col=1)
    line(fig, lower, LEVEL, dash="dot", row=1, col=1)
    note(fig, 3, sma.iloc[2], f"SMA {ma_period}", AVERAGE, arrow=False, yshift=-14, row=1, col=1)
    note(fig, entry + 3, upper.iloc[entry + 2], f"Bands {widen_pct:g}% wider<br>than {widen_days} day(s) before", LEVEL, ax=-55, ay=-25, row=1, col=1)
    note(fig, entry + 1, close.iloc[entry], f"BUY at the close: MACD turns up,<br>bands widen, above rising SMA {ma_period}",
         UP, ax=-40, ay=55, row=1, col=1)
    if stop_pct:
        stop = close.iloc[entry] * (1 - stop_pct / 100)
        fig.add_shape(type="line", x0=entry + 0.6, x1=len(frame) + 0.5, y0=stop, y1=stop,
                      line=dict(color=DOWN, dash="dash"), row=1, col=1)
        note(fig, len(frame) - 1, stop, f"Stop {stop_pct:g}% below entry", DOWN, arrow=False, yshift=-10, row=1, col=1)
    exit_text = f"First close below<br>the SMA {ma_period}: sell"
    if exit_on_ma_down:
        exit_text += f"<br>(or SMA {ma_period} turns down)"
    note(fig, exit_index + 1, close.iloc[exit_index], exit_text, DOWN, ax=10, ay=-60, row=1, col=1)

    fig.add_trace(go.Bar(x=list(range(1, len(hist) + 1)), y=hist, showlegend=False, hoverinfo="skip",
                         marker_color=[UP if v > 0 else DOWN for v in hist]), row=2, col=1)
    note(fig, entry + 1, 0, "MACD histogram<br>turns positive", UP, ax=-60, ay=-18, row=2, col=1)
    return finish(fig, height=340)


def macd_divergence_figure(rise_days=2, low_days=3, wait_days=15, stop_pct=0.0):
    """Early MACD golden cross: after a dead cross, buy when the histogram is closing while price still makes a new
    low (a bullish divergence); sell at the next dead cross."""

    # A rally, a sharp drop (dead cross), a slower slide to a lower low, then the rally that brings the golden cross.
    closes = np.r_[np.linspace(100, 106, 7), [104.0, 101.5, 99.5, 98.8, 98.4, 98.1, 97.6, 97.2],
                   [98.6, 100.4, 102.0, 103.4, 104.4, 104.9, 104.6, 103.2, 101.6]]
    frame = bars_from_closes(closes, wick=0.5)
    close = frame["Close"]
    macd = close.ewm(span=4, adjust=False).mean() - close.ewm(span=9, adjust=False).mean()
    hist = (macd - macd.ewm(span=3, adjust=False).mean()).to_numpy()
    lows = frame["Low"].to_numpy()
    dead = next(i for i in range(1, len(hist)) if hist[i] < 0 <= hist[i - 1])
    hist_low = dead + int(np.argmin(hist[dead:dead + 6]))
    price_low = hist_low + 1 + int(np.argmin(lows[hist_low + 1:hist_low + 8]))
    entry = next(i for i in range(hist_low + 2, len(hist)) if hist[i] > hist[i - 1] > hist[i - 2] and i >= price_low)
    golden = next(i for i in range(entry, len(hist)) if hist[i] > 0)
    exit_index = next((i for i in range(golden + 1, len(hist)) if hist[i] <= 0), len(hist) - 1)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.04)
    candles(fig, frame, row=1, col=1)
    note(fig, price_low + 1, lows[price_low], f"New price low (within<br>{low_days} day(s) of the buy)", DOWN,
         ax=-50, ay=35, row=1, col=1)
    note(fig, entry + 1, close.iloc[entry], f"BUY at the close: histogram up<br>{rise_days} day(s), before the golden cross",
         UP, ax=-30, ay=-60, row=1, col=1)
    if stop_pct:
        stop = close.iloc[entry] * (1 - stop_pct / 100)
        fig.add_shape(type="line", x0=entry + 0.6, x1=len(frame) + 0.5, y0=stop, y1=stop,
                      line=dict(color=DOWN, dash="dash"), row=1, col=1)
        note(fig, len(frame) - 1, stop, f"Stop {stop_pct:g}% below entry", DOWN, arrow=False, yshift=-10, row=1, col=1)
    note(fig, exit_index + 1, close.iloc[exit_index], "Next dead cross: sell", DOWN, ax=-40, ay=-40, row=1, col=1)

    fig.add_trace(go.Bar(x=list(range(1, len(hist) + 1)), y=hist, showlegend=False, hoverinfo="skip",
                         marker_color=[UP if v > 0 else DOWN for v in hist]), row=2, col=1)
    note(fig, dead + 1, 0, "Dead cross", DOWN, ax=-25, ay=-22, row=2, col=1)
    note(fig, hist_low + 1, hist[hist_low], "Histogram low<br>(before the price low)", DOWN, ax=-45, ay=8, row=2, col=1)
    note(fig, golden + 1, 0, f"Golden cross<br>(sell if none in {wait_days} days)", UP, ax=-70, ay=-30, row=2, col=1)
    return finish(fig, height=360)
