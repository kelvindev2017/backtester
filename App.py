import dataclasses
import hashlib
from datetime import date, timedelta
import json
import logging
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from urllib.parse import unquote
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
from plotly.subplots import make_subplots
from streamlit.errors import StreamlitAPIException

from analysis import settings_store
from analysis.cloud_settings import CloudSettings
from analysis.opening_bar import (
    EXIT_FILLS as OPENING_BAR_FILLS,
    EXIT_MODES as OPENING_BAR_EXITS,
    EXIT_OPERATORS as OPENING_BAR_OPERATORS,
    EXIT_VALUES as OPENING_BAR_VALUES,
    CustomExit,
    COMMISSION_PLANS as OPENING_BAR_COMMISSIONS,
    OpeningBarSettings,
    order_costs,
    run_opening_bar,
    summarize_opening_bar,
)
from analysis.optimizer import (
    N_STARTUP_TRIALS,
    OBJECTIVES,
    PENALTY_TERMS,
    PERIODS_PER_YEAR,
    SCORE_TERMS,
    SEARCH_SPACES,
    TERM_FORMULAS,
    nearest_trials,
    objective_latex,
    objective_score,
    param_importance,
    params_of,
    period_metrics,
    pick_settings,
    run_search,
    split_date,
    unique_scored,
)
from analysis.chart_fit import fit_y_axes
from analysis import portfolio
from analysis import pyramid
from analysis import trend_lab
from analysis.economy import (
    ASSETS,
    BENCHMARK as ECONOMY_BENCHMARK,
    DEFAULT_ASSETS,
    DEFAULT_INDICATORS,
    HISTORY_CHOICES,
    INDICATORS,
    RECESSION_SERIES,
    SP500_INDEX,
    asset_table,
    assets_figure,
    fred_series,
    indicator_values,
    latest_text,
    macro_figure,
    rebase,
    window_start,
)
from analysis.earnings_dates import (
    EASTERN,
    change_since_release,
    describe_release,
    merge_releases,
    next_release_text,
    past_and_next,
    reaction_summary,
    release_table,
    releases_with_reaction,
    sec_releases,
    surprise_held,
    with_valuation_changes,
    yahoo_releases,
)
from analysis.engine import AnalysisSettings, analyze, report_to_dict, report_to_markdown
from analysis.indicators import resample_ohlcv
from analysis.notify import send_webhook, short_summary
from analysis.patterns import (
    MA_RULE_OPERATORS,
    MA_RULE_SERIES,
    describe_ma_rule,
    detect_signals,
    ma_rule_conditions,
    moving_average,
    rule_condition,
)
from analysis.risk import RiskSettings
from analysis.rule_diagrams import (
    breakout_figure,
    day_breakout_figure,
    ma_rule_figure,
    macd_bollinger_figure,
    macd_divergence_figure,
    opening_bar_figure,
    pullback_figure,
    reversal_figure,
)
from analysis.condition_table import (
    ALL_OPERATORS as CONDITION_OPERATORS,
    COLUMNS as CONDITION_COLUMNS,
    SIGNALS as CONDITION_SIGNALS,
    default_row as condition_default_row,
    default_table as default_condition_table,
    normalize as normalize_condition_table,
    row_condition,
)
from analysis.screener import (
    MARKET_CAP_BUCKETS,
    RATE_OF_CHANGE,
    TRADING_DAYS_PER_YEAR,
    breadth_history,
    close_sparkline,
    condition_label,
    fundamental_trend,
    index_trend,
    leaders_health,
    market_gate,
    screen_stocks,
    snapshot_table,
    stock_snapshot,
    vix_summary,
)
from analysis.scoring import COMPONENT_WEIGHTS
from analysis.supply_chain import (
    ALL_CHAINS as ALL_SUPPLY_CHAINS,
    CHAINS as SUPPLY_CHAINS,
    COMPANIES as SUPPLY_COMPANIES,
    LEVEL_SHORT_NAMES as SUPPLY_LEVEL_SHORT_NAMES,
    LEVELS as SUPPLY_LEVELS,
    NODE_METRICS as SUPPLY_NODE_METRICS,
    chain_tickers,
    linked_tickers,
    neighbors,
    node_positions,
    node_table,
)
from analysis.signal_groups import (
    ANALYST_RATINGS,
    DEFAULT_INDUSTRIES,
    FUNDAMENTAL_COLUMNS,
    GICS_SECTORS,
    INDUSTRY_INDEXES,
    INDUSTRY_TOP_HOLDINGS,
    MOVING_AVERAGE,
    SIGNAL_GROUPS,
    condition_column,
    fundamental_row,
    overlay_frame,
    period_start,
)
from analysis.premium_model import calibrate
from analysis.cheap_signals import later_returns, own_record, signal_group
from analysis.owner_value import (
    OWNER_DEFAULTS, ZONES as OWNER_ZONES, current_shares, expected_return, filing_states, implied_growth, known_row,
    owner_params, required_return, statement_states, value_history, value_inputs)
from analysis.owner_view import STUDY, breakdown_table, owner_value_figure, study_table
from analysis.model_advisor import (
    MARKET_SYMBOL,
    market_beta,
    model_checks,
    suggested_params,
    suggestions,
)
from analysis.valuation_chart import (
    DOWN_COLOR,
    expected_growth_check,
    no_hindsight_forward_pe,
    UP_COLOR,
    VALUATION_HISTORY_YEARS,
    add_volume_overlay,
    correlation_text,
    earnings_signal_figure,
    eps_estimate_quarters,
    forward_eps,
    forward_valuation,
    growth_price_correlation,
    legends_under_panels,
    pe_summary,
    pe_summary_text,
    peg_gap_reasons,
    peg_summary_text,
    price_yoy,
    quarterly_eps,
    revenue_estimate_quarters,
    revenue_pe_figure,
    trailing_peg,
    yoy_change,
)
from analysis.what_happened_next import (
    CHECK_FREQUENCIES,
    DEFAULT_BAND,
    DEFAULT_LOOKBACK_YEARS,
    LOOK_AHEADS,
    LOOKBACK_CHOICES,
    observations,
    scatter_figure,
    similar_mask,
    summary_table,
    today_text,
    walkthrough_figure,
)
from analysis.guidance import company_guidance
from analysis.sec_periods import quarters_from_periods
from analysis.foreign_results import align_units, foreign_quarters, from_log
from analysis.text_points import as_points
import analysis.textbook_models as textbook
from analysis.street_view import (ANALYST_COLOR, MISSING, REPORT_COLOR, analyst_quarters, direction_marks, gap_lines, source_styles,
                                  source_view, street_view)
from analysis.valuation_model import (
    BUILD_UP_COLUMNS,
    GUIDANCE_COLUMNS,
    BLOCKS as MODEL_BLOCKS,
    premium_warning,
    growth_flip_warning,
    surprise_table,
    split_adjusted_shares,
    PRESETS as MODEL_PRESETS,
    RATE_CASE_COLUMNS,
    DEFAULT_PARAMS as MODEL_DEFAULTS,
    REGISTER_DEFAULTS,
    SCENARIOS as MODEL_SCENARIOS,
    SIGNALS as MODEL_SIGNALS,
    YIELD_MATURITIES,
    FAIR_VALUE_CHANGE_MONTHS,
    case_table,
    case_table_changes,
    fair_value_change,
    pe_table,
    pe_table_changes,
    clean_register,
    default_rate_cases,
    has_rates,
    implied_dials,
    market_implied_probabilities,
    now_and_forward,
    growth_step_equations,
    latest_values,
    model_params,
    preset_params,
    preset_register,
    rate_cases,
    register_changes,
    run_model,
    sensitivities,
    track_items,
)
from analysis.model_equations import EQUATIONS as MODEL_EQUATIONS, SYMBOLS as MODEL_SYMBOLS, stock_pay_haircut_per_share, worked_equations
from analysis.model_diagram import (
    block_signals_figure,
    fair_value_change_figure,
    guidance_figure,
    items_table,
    model_diagram,
    model_price_figure,
    premium_figure,
    price_and_fundamentals_figure,
    parameter_table,
    signal_text,
)
from analysis.news import (
    MARKET_GROUP as NEWS_MARKET_GROUP,
    MARKET_SYMBOLS as NEWS_MARKET_SYMBOLS,
    NEWS_CSS,
    NEWS_PERIODS,
    SECTOR_LEADERS,
    TONES as NEWS_TONES,
    add_tone,
    collect_news,
    filter_news,
    group_news,
    story_card_html,
    time_ago,
    with_semi_ai_sector,
)
from analysis.peers import merge_peers, rank_by_size, target_weight
from analysis.universe import (
    MARKETS as SCREENER_MARKETS,
    load_us_index_members,
    normalize_symbol,
    normalize_ticker,
    parse_ticker_list,
)
from analysis.trade_journal import (
    BREAKDOWNS as JOURNAL_BREAKDOWNS,
    CASH_LIKE as JOURNAL_CASH_LIKE,
    CHART_TIMEFRAMES,
    ESTIMATED_ACTIONS,
    IMPROVEMENT_ACTIONS,
    INTRADAY_CHART_INTERVALS,
    NO_ACTION,
    WhatIfRules,
    apply_filters as journal_filter,
    breakdown as journal_breakdown,
    chart_request,
    chart_timeframes,
    chart_window,
    equity_curve as journal_equity,
    action_rules,
    fill_bar_positions,
    improvement_summary,
    load_ibkr_trades,
    notes_frame,
    notes_from_csv,
    prepare as journal_prepare,
    round_trips,
    simulate as journal_simulate,
    stop_sweep,
    summarize as journal_summary,
)
from analysis.validation import ValidationSettings, base_rates, exit_signal_stats, summarize, verdict, walk_forward


# ============================================================
# Page configuration
# ============================================================

st.set_page_config(
    page_title="Trade Strategy Backtest",
    page_icon=os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "icon.png"),
    layout="wide",
    initial_sidebar_state="auto",
)

# Touch screens: Plotly's own touch handling (drag to zoom) is replaced, so that
# - a swipe over a chart scrolls the page, like anywhere else;
# - a tap shows the values under the finger, and a double-tap resets the zoom;
# - holding a finger still for HOLD_MS and then moving it moves the hover line with the finger;
# - two fingers zoom (pinch) and pan the dates; the values fit themselves to the dates in view (CHART_FIT_Y_JS);
# - after a tap on the chart's own Pan button, one finger pans the chart instead of scrolling the page,
#   until the Zoom button is tapped.
# The gestures reach Plotly as the mouse and wheel events it already understands (wheel zoom needs the
# chart's scrollZoom, which show_chart turns on in the mobile layout). Mice and touchpads are untouched.
# Charts that turn dragging off themselves (the supply chain graph) are left alone.
# Runs in the app page itself (not this component's iframe), so it outlives reruns; installed once.
CHART_TOUCH_JS = """
(function () {
  const HOLD_MS = 200, SLOP_PX = 10, DOUBLE_TAP_MS = 350;
  let gesture = null, lastTap = null;

  // The chart under a touch on its plot area (Plotly's drag layers), unless the chart turned dragging off.
  function chartOf(target) {
    const gd = target.closest && target.closest(".drag") ? target.closest(".js-plotly-plot") : null;
    const layout = gd && (gd._fullLayout || gd.layout);
    return gd && !(layout && layout.dragmode === false) ? gd : null;
  }
  function mouse(type, target, x, y, buttons) {
    target.dispatchEvent(new MouseEvent(type, { clientX: x, clientY: y, button: 0, buttons: buttons || 0,
                                                bubbles: true, cancelable: true, view: window }));
  }
  function wheel(target, x, y, deltaY) {
    target.dispatchEvent(new WheelEvent("wheel", { clientX: x, clientY: y, deltaY: deltaY, deltaMode: 0,
                                                   bubbles: true, cancelable: true, view: window }));
  }
  function modebar(gd, attr, values) {  // press one of the chart's own toolbar buttons
    for (const value of values) {
      const button = gd.querySelector('.modebar-btn[data-attr="' + attr + '"][data-val="' + value + '"]');
      if (button) { button.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true })); return; }
    }
  }
  // Hover at a point afresh: Plotly sends no hover event for the point it thinks is still hovered, and
  // the labels were cleared when the touch began.
  function hoverAt(target, x, y) {
    mouse("mouseout", target, x, y);
    mouse("mousemove", target, x, y);
  }
  function centre(touches) {
    return { x: (touches[0].clientX + touches[1].clientX) / 2, y: (touches[0].clientY + touches[1].clientY) / 2 };
  }
  function spread(touches) {
    return Math.hypot(touches[0].clientX - touches[1].clientX, touches[0].clientY - touches[1].clientY);
  }
  // The drag mode the person chose on the chart's toolbar. The pinch presses Pan itself, which must not
  // stop swipes from scrolling the page, so only a real tap counts.
  document.addEventListener("click", function (event) {
    const button = event.isTrusted && event.target.closest && event.target.closest('.modebar-btn[data-attr="dragmode"]');
    const gd = button && button.closest(".js-plotly-plot");
    if (gd) gd.dataset.chosenDrag = button.getAttribute("data-val");
  }, true);
  function span(touches, axis) {
    return axis === "x" ? Math.abs(touches[0].clientX - touches[1].clientX) : Math.abs(touches[0].clientY - touches[1].clientY);
  }
  // The x and y axes of the panel under a touch, from its drag box ("x2y3" names xaxis2 and yaxis3). The y-axis
  // may be fixed (it fits itself to the dates in view); the dates must not be.
  function axesOf(gd, target) {
    const box = target.closest && target.closest(".drag");
    const subplot = box && box.getAttribute("data-subplot");
    const layout = gd._fullLayout, match = subplot && /^(x\\d*)(y\\d*)$/.exec(subplot);
    if (!match || !window.Plotly) return null;
    const xa = layout[match[1].replace("x", "xaxis")], ya = layout[match[2].replace("y", "yaxis")];
    return xa && ya && !xa.fixedrange ? { x: xa, y: ya } : null;
  }
  function axisRange(axis) { return axis.range.map(axis.r2l); }
  // Zoom one axis by how far apart the fingers moved along it, and pan it as their centre moves: the value under
  // the fingers when they landed stays under their centre, so both fingers moving the same way pan.
  function zoomAxis(gesture, touches) {
    const axis = gesture.axes[gesture.axis], rect = gesture.gd.getBoundingClientRect(), length = axis._length;
    function along(c) {  // 0 at the axis's range[0] end, 1 at range[1]
      const pixel = (gesture.axis === "x" ? c.x - rect.left : c.y - rect.top) - axis._offset;
      return gesture.axis === "x" ? pixel / length : 1 - pixel / length;
    }
    const start = gesture.start, width = start[1] - start[0];
    const at = start[0] + along(gesture.centre) * width;
    const newWidth = width * gesture.span / Math.max(span(touches, gesture.axis), 1);
    const low = at - along(centre(touches)) * newWidth;
    const update = {};
    update[axis._name + ".range"] = [low, low + newWidth].map(function (v) { return axis.l2r(v); });
    if (gesture.frame) cancelAnimationFrame(gesture.frame);
    gesture.frame = requestAnimationFrame(function () { window.Plotly.relayout(gesture.gd, update); });
  }
  function endPinch() {
    if (gesture && (gesture.mode === "pinch" || gesture.mode === "pan")) mouse("mouseup", gesture.target, gesture.centre.x, gesture.centre.y, 0);
  }

  document.addEventListener("touchstart", function (event) {
    if (!event.isTrusted) return;
    const multi = event.touches.length >= 2;
    const gd = chartOf(event.target) || (multi && gesture && gesture.gd) || null;
    if (!gd) { endPinch(); gesture = null; return; }
    event.stopPropagation();  // Plotly never sees the touch itself
    if (multi) {
      // A second finger: pinch to zoom, move both to pan. This holds whatever the first finger did (a swipe that
      // started scrolling the page, or a touch beside the plot): left to the browser, a pinch zooms the whole
      // page, every chart with it, and springs back when the fingers lift.
      if (gesture) clearTimeout(gesture.timer);
      if (event.cancelable) event.preventDefault();
      if (gesture && (gesture.mode === "pinch" || gesture.mode === "axis-pinch")) return;
      const c = centre(event.touches);
      const target = gesture && gesture.gd === gd && gesture.target.closest(".drag") ? gesture.target : event.target;
      if (gesture && gesture.mode === "pan") mouse("mouseup", gesture.target, c.x, c.y, 0);
      // Two fingers zoom and pan the time only, however they are held: the values fit themselves to it.
      const axis = "x";
      const axes = axesOf(gd, target);
      if (axes) {
        gesture = { gd: gd, target: target, mode: "axis-pinch", axis: axis, axes: axes, centre: c,
                    span: Math.max(span(event.touches, axis), 1), start: axisRange(axes[axis]) };
        return;
      }
      modebar(gd, "dragmode", ["pan"]);
      // Not on a panel's plot area (e.g. on an axis): zoom and pan through Plotly's own wheel zoom and pan, which
      // leave the fixed y-axes alone.
      gesture = { gd: gd, target: target, mode: "pinch", centre: c, spread: spread(event.touches) };
      mouse("mousedown", target, c.x, c.y, 1);
      return;
    }
    if (event.touches.length !== 1) return;
    const touch = event.touches[0];
    gesture = { gd: gd, target: event.target, mode: "pending", x: touch.clientX, y: touch.clientY };
    const held = gesture;
    held.timer = setTimeout(function () {
      if (gesture !== held || held.mode !== "pending") return;
      held.mode = "scrub";
      if (navigator.vibrate) navigator.vibrate(15);
      hoverAt(held.target, held.x, held.y);
    }, HOLD_MS);
  }, { capture: true, passive: false });

  document.addEventListener("touchmove", function (event) {
    if (!gesture || !event.isTrusted) return;
    if (gesture.mode === "pending") {
      const touch = event.touches[0];
      if (Math.abs(touch.clientX - gesture.x) > SLOP_PX || Math.abs(touch.clientY - gesture.y) > SLOP_PX) {
        clearTimeout(gesture.timer);
        if (gesture.gd.dataset.chosenDrag === "pan") {
          // Pan chosen on the toolbar: the chart follows the finger.
          gesture.mode = "pan";
          modebar(gesture.gd, "dragmode", ["pan"]);
          mouse("mousedown", gesture.target, gesture.x, gesture.y, 1);
        } else {
          gesture.mode = "scroll";  // a swipe: the browser scrolls the page
          return;
        }
      } else {
        return;
      }
    }
    if (gesture.mode === "scroll") return;
    event.stopPropagation();
    if (event.cancelable) event.preventDefault();  // the page stays still while the chart follows the finger
    if (gesture.mode === "pan") {
      mouse("mousemove", gesture.target, event.touches[0].clientX, event.touches[0].clientY, 1);
    } else if (gesture.mode === "scrub") {
      const touch = event.touches[0];
      const target = document.elementFromPoint(touch.clientX, touch.clientY);
      mouse("mousemove", target && target.closest && target.closest(".drag") ? target : gesture.target,
            touch.clientX, touch.clientY);
    } else if (gesture.mode === "axis-pinch" && event.touches.length >= 2) {
      zoomAxis(gesture, event.touches);
    } else if (gesture.mode === "pinch" && event.touches.length >= 2) {
      const c = centre(event.touches), s = spread(event.touches);
      mouse("mousemove", gesture.target, c.x, c.y, 1);  // pan with the fingers
      // Zoom by the change in finger spread. Plotly zooms at most ~10% per wheel step of 20.
      let delta = -200 * Math.log(s / gesture.spread);
      while (Math.abs(delta) > 0.5) {
        const step = Math.max(-20, Math.min(20, delta));
        wheel(gesture.target, c.x, c.y, step);
        delta -= step;
      }
      gesture.centre = c;
      gesture.spread = s;
    }
  }, { capture: true, passive: false });

  document.addEventListener("touchend", function (event) {
    if (!gesture || !event.isTrusted) return;
    if (gesture.mode === "pinch" || gesture.mode === "axis-pinch") {
      if (event.touches.length < 2) { endPinch(); gesture.mode = "done"; }
      return;
    }
    if (event.touches.length) return;
    clearTimeout(gesture.timer);
    if (gesture.mode === "pan") {
      const touch = event.changedTouches[0];
      mouse("mouseup", gesture.target, touch.clientX, touch.clientY, 0);
      gesture = null;
      return;
    }
    if (gesture.mode === "pending") {
      // A tap: show the values under the finger; a second tap soon after resets the zoom. Cancel the
      // browser's follow-up mouse events, whose mouseout would hide the values again.
      if (event.cancelable) event.preventDefault();
      const now = Date.now();
      if (lastTap && lastTap.gd === gesture.gd && now - lastTap.time < DOUBLE_TAP_MS) {
        modebar(gesture.gd, "zoom", ["reset", "auto"]);
        lastTap = null;
      } else {
        lastTap = { gd: gesture.gd, time: now };
      }
      hoverAt(gesture.target, gesture.x, gesture.y);
    }
    gesture = null;
  }, { capture: true, passive: false });
  document.addEventListener("touchcancel", function () { endPinch(); gesture = null; }, { capture: true, passive: true });
})();
"""

# Every chart zooms its dates (x) only; show_chart (analysis.chart_fit.fit_y_axes) fixes the y-axes and lists them
# in layout meta "fit_y". After each zoom or pan of the dates, each listed y-axis is refitted to the lowest and
# highest value drawn in view on it (candles by their low and high). An axis whose range the chart chose itself
# ("cap") stays inside that range and opens on it; volume bars ("volume") keep to the bottom quarter of their panel.
# When the dates are back where the chart opened (double-tap, reset button), every axis goes back to its first range.
CHART_FIT_Y_JS = """
(function () {
  const PAD = 0.05;
  function near(a, b) {
    const scale = Math.max(Math.abs(a[1] - a[0]), 1e-9);
    return Math.abs(a[0] - b[0]) / scale < 1e-6 && Math.abs(a[1] - b[1]) / scale < 1e-6;
  }
  function rangeOf(axis) { return axis.range.map(axis.r2l); }
  // A trace's x values in the axis's linear units (dates as milliseconds, categories as slots), worked out once.
  function xValues(gd, index, trace, xa) {
    const cache = gd._fitXCache || (gd._fitXCache = {});
    const hit = cache[index];
    if (hit && hit.source === trace.x && hit.axis === xa.type) return hit.values;
    const n = (trace.x || trace.y || trace.low || []).length, values = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const v = trace.x ? xa.d2l(trace.x[i]) : i;
      values[i] = typeof v === "number" ? v : NaN;
    }
    cache[index] = { source: trace.x, axis: xa.type, values: values };
    return values;
  }
  // Lowest and highest value (in the y-axis's linear units: log10 on a log axis) drawn in view on each fitted axis.
  function visibleExtents(gd, specs) {
    const layout = gd._fullLayout, out = {};
    gd._fullData.forEach(function (trace, index) {
      if (trace.visible !== true) return;
      const yname = (trace.yaxis || "y").replace("y", "yaxis"), xname = (trace.xaxis || "x").replace("x", "xaxis");
      if (!(yname in specs)) return;
      const xa = layout[xname], ya = layout[yname];
      if (!xa || !ya || !xa.range) return;
      const r = rangeOf(xa), lo = Math.min(r[0], r[1]), hi = Math.max(r[0], r[1]);
      const xs = xValues(gd, index, trace, xa);
      const candle = trace.type === "candlestick" || trace.type === "ohlc";
      const lows = candle ? trace.low : trace.y, highs = candle ? trace.high : trace.y;
      if (!lows) return;
      const e = out[yname] || (out[yname] = { low: Infinity, high: -Infinity, zero: false });
      if (trace.type === "bar" || trace.fill === "tozeroy") e.zero = true;
      for (let i = 0; i < xs.length; i++) {
        const x = xs[i];
        if (!(x >= lo && x <= hi)) continue;
        const a = ya.c2l(+lows[i]), b = ya.c2l(+highs[i]);
        if (isFinite(a) && a < e.low) e.low = a;
        if (isFinite(b) && b > e.high) e.high = b;
      }
    });
    return out;
  }
  function capture(gd) {
    const layout = gd._fullLayout, start = {};
    for (const key of Object.keys(layout)) {
      if (/^[xy]axis\\d*$/.test(key) && layout[key] && layout[key].range) start[key] = rangeOf(layout[key]).slice();
    }
    gd._fitStart = start;
    gd._fitMeta = gd.layout.meta;
    gd._fitXCache = {};
  }
  function fit(gd) {
    const meta = gd.layout && gd.layout.meta, specs = meta && meta.fit_y;
    if (!specs || !window.Plotly || !gd._fullLayout) return;
    if (gd._fitMeta !== meta) capture(gd);  // a new figure (the app reran)
    const layout = gd._fullLayout, start = gd._fitStart, extents = visibleExtents(gd, specs), update = {};
    // The x-axes of each fitted y-axis, from its traces.
    const xsOf = {};
    for (const trace of gd._fullData) {
      const yname = (trace.yaxis || "y").replace("y", "yaxis");
      (xsOf[yname] = xsOf[yname] || new Set()).add((trace.xaxis || "x").replace("x", "xaxis"));
    }
    for (const yname of Object.keys(specs)) {
      const ya = layout[yname], spec = specs[yname] || {};
      if (!ya || !ya.range) continue;
      const xnames = Array.from(xsOf[yname] || []);
      const atStart = xnames.every(function (x) { return layout[x] && start[x] && near(rangeOf(layout[x]), start[x]); });
      // Dates where the chart opened: an axis the chart sized itself keeps that size, and so does one opened on
      // every date (Plotly already fitted it). A chart that opens on part of its dates gets the other axes fitted.
      const openedOnAll = xnames.every(function (x) { const a = gd.layout[x]; return !a || !a.range; });
      let target = null;
      if (atStart && (spec.cap || spec.volume || openedOnAll)) {
        target = start[yname];
      } else {
        const e = extents[yname];
        if (!e || !isFinite(e.low) || !isFinite(e.high)) continue;
        let low = e.low, high = e.high;
        if (e.zero && ya.type !== "log") { low = Math.min(low, 0); high = Math.max(high, 0); }
        if (spec.volume) {
          target = [0, (high || 1) * 4];
        } else {
          const pad = (high - low) * PAD || Math.abs(high) * PAD || 1;
          low = e.zero && low === 0 ? 0 : low - pad;
          high = e.zero && high === 0 ? 0 : high + pad;
          if (spec.cap) {
            const capLow = Math.min(spec.cap[0], spec.cap[1]), capHigh = Math.max(spec.cap[0], spec.cap[1]);
            low = Math.max(low, capLow);
            high = Math.min(high, capHigh);
            if (!(high > low)) { low = capLow; high = capHigh; }
          }
          target = [low, high];
        }
      }
      if (!target) continue;
      const now = rangeOf(ya), reversed = now[0] > now[1];
      const wanted = reversed ? [target[1], target[0]] : target;
      if (!near(now, wanted)) update[yname + ".range"] = wanted.map(ya.l2r);
    }
    if (Object.keys(update).length) window.Plotly.relayout(gd, update);
  }
  function attach(gd) {
    if (gd.dataset.fitY || !gd.on) return;
    gd.dataset.fitY = "1";
    gd.on("plotly_relayout", function (event) {
      if (Object.keys(event).some(function (key) { return /^xaxis\\d*\\.(range|autorange)/.test(key) || /^xaxis\\d*$/.test(key); })) fit(gd);
    });
    // A new figure (first draw or a rerun) that opens on part of its dates: fit its axes to them.
    gd.on("plotly_afterplot", function () {
      const meta = gd.layout && gd.layout.meta;
      if (meta && meta.fit_y && gd._fitMeta !== meta) { capture(gd); fit(gd); }
    });
    const meta = gd.layout && gd.layout.meta;
    if (meta && meta.fit_y && gd._fullLayout) { capture(gd); fit(gd); }
  }
  function scan() { document.querySelectorAll(".js-plotly-plot").forEach(attach); }
  new MutationObserver(scan).observe(document.body, { childList: true, subtree: true });
  scan();
})();
"""

# Charts whose layout has meta={"axis_hover": True} drop Plotly's hover box, which covers the lines, for
# TradingView-style labels: each hovered value sits on its own y-axis (left or right) in the series' colour,
# with a dashed line across the panel at that level, and the date sits on the x-axis.
CHART_AXIS_HOVER_JS = """
(function () {
  const style = document.createElement("style");
  style.textContent = ".axis-hover .hoverlayer .legend, .axis-hover .hoverlayer .hovertext{display:none}"
    + ".axis-hover-overlay{position:absolute;inset:0;pointer-events:none;z-index:5}"
    + ".axis-hover-overlay div{position:absolute;font:11px sans-serif;line-height:16px;white-space:nowrap}";
  document.head.appendChild(style);

  function format(value, axis) {
    const digits = Math.abs(value) >= 1000 ? 0 : 2;
    return value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits })
      + (axis.ticksuffix || "");
  }
  function pixel(axis, value) {
    const position = axis.type === "date" || axis.type === "category" ? axis.d2p(value) : axis.c2p(value);
    return axis._offset + position;
  }
  function box(overlay, css, text) {
    const el = document.createElement("div");
    Object.assign(el.style, css);
    if (text) el.textContent = text;
    overlay.appendChild(el);
    return el;
  }
  function show(gd, points, xvals) {
    let overlay = gd.querySelector(".axis-hover-overlay");
    if (!overlay) {
      overlay = document.createElement("div");
      overlay.className = "axis-hover-overlay";
      gd.style.position = "relative";
      gd.appendChild(overlay);
    }
    overlay.textContent = "";
    const labels = { left: [], right: [] }, dates = new Map(), notes = [];
    for (const point of points) {
      const xa = point.xaxis, ya = point.yaxis;
      // A candle is labelled at its close.
      const value = typeof point.y === "number" ? point.y : point.close;
      if (!xa || !ya || typeof value !== "number" || !isFinite(value)) continue;
      const trace = point.fullData || point.data;  // the full trace has the default colours filled in
      // Earnings release markers show their text in a box near the top of the panel instead of a value label.
      if (trace.meta && trace.meta.earnings) {
        if (!xvals || !xvals.length || Math.abs(pixel(xa, point.x) - pixel(xa, xvals[0])) <= 12) notes.push(point);
        continue;
      }
      // A line with no point near the hovered date (a gap, or a line that starts later) gets no label: Plotly
      // offers its nearest point, which can be months away.
      if (xvals && xvals.length && trace.mode === "lines" && xa.type === "date"
          && Math.abs(pixel(xa, point.x) - pixel(xa, xvals[0])) > 6) continue;
      const bottom = ya._offset + ya._length;
      if (!dates.has(xa) || dates.get(xa).bottom < bottom) dates.set(xa, { bottom: bottom, x: point.x });
      const y = pixel(ya, value);
      if (y < ya._offset - 1 || y > ya._offset + ya._length + 1) continue;  // off the visible range
      let color = trace.type === "candlestick"
        ? ((point.close >= point.open ? trace.increasing : trace.decreasing) || {}).line
        : null;
      color = (color && color.color) || (trace.line && trace.line.color) || (trace.marker && trace.marker.color);
      if (Array.isArray(color)) color = color[point.pointNumber];
      color = typeof color === "string" ? color : "#555";
      // Markers (trade signals) carry their name, since the hover box with it is gone.
      const markersOnly = trace.mode && trace.mode.indexOf("markers") >= 0 && trace.mode.indexOf("lines") < 0;
      box(overlay, { left: xa._offset + "px", width: xa._length + "px", top: y + "px",
                     borderTop: "1px dashed " + color, opacity: "0.8" });
      labels[ya.side === "right" ? "right" : "left"].push(
        { y: y, xa: xa, color: color, text: (markersOnly && trace.name ? trace.name + " " : "") + format(value, ya) });
    }
    for (const side of ["left", "right"]) {
      // Keep labels on the same axis from overlapping: push each one at least a label's height down.
      labels[side].sort((a, b) => a.y - b.y);
      let last = -Infinity;
      for (const label of labels[side]) {
        const top = Math.max(label.y - 8, last + 17);
        last = top;
        const css = { top: top + "px", background: label.color, color: "#fff", padding: "0 4px", borderRadius: "2px" };
        if (side === "left") css.right = (gd.clientWidth - label.xa._offset + 1) + "px";
        else css.left = (label.xa._offset + label.xa._length + 1) + "px";
        const el = box(overlay, css, label.text);
        // A narrow margin (phones) can be thinner than the label: keep the whole number on screen, overlapping
        // the plot's edge rather than cutting off the leading digits.
        if (side === "left" && el.offsetLeft < 0) { el.style.right = ""; el.style.left = "0px"; }
        if (side === "right" && el.offsetLeft + el.offsetWidth > gd.clientWidth) {
          el.style.left = ""; el.style.right = "0px";
        }
      }
    }
    for (const point of notes) {
      const xa = point.xaxis, ya = point.yaxis, x = pixel(xa, point.x), width = 210;
      const text = String(point.text || (point.data && point.data.name) || "");
      // Beside the line, on whichever side has room, kept inside the panel.
      const left = x + 8 + width <= xa._offset + xa._length ? x + 8 : Math.max(xa._offset, x - 8 - width);
      box(overlay, { left: left + "px", top: (ya._offset + 4) + "px", width: width + "px", whiteSpace: "pre-wrap",
                     background: "rgba(35,35,35,0.88)", color: "#fff", padding: "3px 6px", borderRadius: "3px",
                     boxSizing: "border-box" }, text);
      box(overlay, { left: x + "px", top: ya._offset + "px", height: ya._length + "px",
                     borderLeft: "1px dashed " + ((point.fullData.marker || {}).color || "#555") });
    }
    for (const [xa, date] of dates) {
      const x = pixel(xa, date.x);
      // The time too on intraday charts.
      const full = String(date.x), time = full.slice(11, 16);
      // A category axis (one slot per bar) already names its bars, e.g. "Oct 28 09:35".
      const text = xa.type === "category" ? full : time && time !== "00:00" ? full.slice(0, 10) + " " + time : full.slice(0, 10);
      const width = text.length > 10 ? 108 : 72;
      // Centred on the hover line, but kept inside the chart near its edges.
      const left = Math.max(0, Math.min(x - width / 2, gd.clientWidth - width));
      box(overlay, { top: (date.bottom + 2) + "px", left: left + "px", width: width + "px",
                     textAlign: "center", background: "#444", color: "#fff", borderRadius: "2px" }, text);
    }
  }
  function attach(gd) {
    if (gd.dataset.axisHover || !gd.layout || !gd.layout.meta || !gd.layout.meta.axis_hover || !gd.on) return;
    gd.dataset.axisHover = "1";
    gd.classList.add("axis-hover");
    gd.on("plotly_hover", function (event) { show(gd, event.points, event.xvals); });
    // A tap on a touch screen hovers without a hover event; Plotly reports it as a click instead.
    gd.on("plotly_click", function (event) { show(gd, event.points, event.xvals); });
    gd.on("plotly_unhover", function () { const o = gd.querySelector(".axis-hover-overlay"); if (o) o.textContent = ""; });
    gd.on("plotly_relayout", function () { const o = gd.querySelector(".axis-hover-overlay"); if (o) o.textContent = ""; });
  }
  function scan() { document.querySelectorAll(".js-plotly-plot").forEach(attach); }
  // Touch screens get no unhover: clear the labels when the next touch starts (a tap draws them again).
  document.addEventListener("touchstart", function () {
    document.querySelectorAll(".axis-hover-overlay").forEach(function (o) { o.textContent = ""; });
  }, { capture: true, passive: true });
  new MutationObserver(scan).observe(document.body, { childList: true, subtree: true });
  scan();
})();
"""

# Tables (st.dataframe / st.data_editor) keep their column order. Streamlit's grid lets a user drag a column
# header to another place and has no option to turn that off, so when a press that began on a header row ends
# after moving (or the browser cancels it because the finger scrolled), the script swallows the release, hovers
# the pointer back over the starting column so the move is onto itself, and releases it outside the grid.
# A plain tap on a header (sorting), resizing a column at its edge and cell selection are untouched.
TABLE_COLUMN_LOCK_JS = """
(function () {
  const HEADER_PX = 36;  // table header row height
  let press = null;
  let swallowClick = false;
  function gridCanvas(target) {
    const grid = target instanceof Element ? target.closest("[data-testid='stDataFrame']") : null;
    return grid ? grid.querySelector("canvas") : null;
  }
  function fire(target, type, x, y) {
    target.dispatchEvent(new PointerEvent(type, {
      bubbles: true, cancelable: true, composed: true, pointerId: 1, pointerType: "mouse", isPrimary: true,
      clientX: x, clientY: y, button: 0, buttons: type === "pointerup" ? 0 : 1,
    }));
  }
  document.addEventListener("pointerdown", function (e) {
    press = null;
    const canvas = gridCanvas(e.target);
    if (!canvas || e.button !== 0) return;
    const box = canvas.getBoundingClientRect();
    if (e.clientY - box.top > HEADER_PX) return;            // a cell, not the header
    if (canvas.style.cursor === "col-resize") return;       // dragging a column edge resizes it
    press = { canvas: canvas, x: e.clientX, y: e.clientY, moved: false };
  }, true);
  document.addEventListener("pointermove", function (e) {
    if (press && e.isTrusted && Math.abs(e.clientX - press.x) + Math.abs(e.clientY - press.y) > 4) press.moved = true;
  }, true);
  function snapBack(p) {
    fire(p.canvas, "pointermove", p.x, p.y);
    // Release once the grid has re-rendered with the pointer back over the starting column.
    setTimeout(function () { fire(p.canvas, "pointerup", -9999, -9999); }, 80);
  }
  document.addEventListener("pointerup", function (e) {
    if (!press || !e.isTrusted) return;
    const p = press;
    press = null;
    if (!p.moved) return;
    e.stopPropagation();
    swallowClick = true;
    snapBack(p);
  }, true);
  // On a touch screen a swipe that starts on a header scrolls instead, and the browser cancels the press.
  // The grid never hears it end and keeps the column "picked up": the next tap on another column would drop it there.
  document.addEventListener("pointercancel", function (e) {
    if (!press || !e.isTrusted) return;
    const p = press;
    press = null;
    snapBack(p);
  }, true);
  document.addEventListener("click", function (e) {
    if (swallowClick && e.isTrusted) { swallowClick = false; e.stopPropagation(); }
  }, true);
})();
"""

# Streamlit Community Cloud wraps the app in its own page, whose install
# manifest and home-screen icon are Streamlit's. Both pages share an origin,
# so point the wrapper's manifest and apple-touch-icon at our favicon.
# The manifest's id is ours too: see the comment on it below.
components.html(
    """
<script>
(function () {
  try {
    const top = window.top.document;
    const favicon = window.parent.document.querySelector("link[rel~='icon']");
    if (!favicon || top.documentElement.dataset.backtestIcon) return;
    const icon = favicon.href;
    const origin = window.top.location.origin;
    const manifest = {
      // An id of our own, so Chrome treats Streamlit's manifest (which it sometimes reads when it checks an
      // installed app for updates, before this script has run) as a different app instead of an update
      // that swaps our icon and splash screen back to Streamlit's.
      id: "/backtest-app",
      name: "Trade Strategy Backtest",
      short_name: "Backtest",
      icons: [{ src: icon, type: "image/png", sizes: "512x512", purpose: "any" }],
      start_url: origin + "/",
      scope: origin + "/",
      display: "standalone",
      theme_color: "#000000",
      background_color: "#000000",
    };
    const blob = new Blob([JSON.stringify(manifest)], { type: "application/manifest+json" });
    let link = top.querySelector("link[rel='manifest']");
    if (!link) {
      link = top.createElement("link");
      link.rel = "manifest";
      top.head.appendChild(link);
    }
    link.href = URL.createObjectURL(blob);
    top.querySelectorAll("link[rel='apple-touch-icon']").forEach((el) => (el.href = icon));
    top.documentElement.dataset.backtestIcon = "1";
  } catch (e) {
    // Not same-origin (e.g. embedded elsewhere): keep the defaults.
  }
})();
(function () {
  const app = window.parent.document;
  if (app.documentElement.dataset.chartTouch) return;
  app.documentElement.dataset.chartTouch = "1";
  const script = app.createElement("script");
  script.textContent = %s;
  app.head.appendChild(script);
})();
</script>
""" % json.dumps(CHART_TOUCH_JS + CHART_AXIS_HOVER_JS + CHART_FIT_Y_JS + TABLE_COLUMN_LOCK_JS),
    height=0,
)

st.title("Trade Strategy Backtester")

# Streamlit sizes a setting's help tooltip to its text and can place it past the right edge of a phone
# screen; keep it inside the screen and let the text wrap.
st.markdown(
    "<style>div[data-baseweb='tooltip'], div[data-baseweb='popover'] {max-width: calc(100vw - 1rem)}"
    "[data-testid='stTooltipContent'] {max-width: calc(100vw - 2rem); white-space: normal; "
    "overflow-wrap: anywhere}</style>",
    unsafe_allow_html=True,
)


# ============================================================
# Password protection
# ============================================================


def caption(body, **kwargs):
    """``st.caption`` with long explanations as points, one sentence each (Kelvin: paragraphs are hard to read)."""

    return st.caption(as_points(body), **kwargs)


def check_password():
    """Return True after the correct password has been entered."""

    if "password_correct" not in st.session_state:
        st.session_state.password_correct = False

    if st.session_state.password_correct:
        return True

    password = st.text_input("Enter Password", type="password")

    if password:
        try:
            correct_password = st.secrets["password"]
        except KeyError:
            st.error("The password is not configured in Streamlit secrets.")
            return False

        if password == correct_password:
            st.session_state.password_correct = True
            st.rerun()
        else:
            st.error("Password incorrect")

    return False


# ============================================================
# Indicators and signal conditions
# ============================================================

compute_ma = moving_average
build_condition = rule_condition


# ============================================================
# Price-data loader
# ============================================================

@st.cache_data(ttl=900, show_spinner=False)
def load_data(symbol, start_date_str, end_date_str, timeframe):
    """Download prices. Yahoo Finance treats the end date as exclusive."""

    start_timestamp = pd.Timestamp(start_date_str).normalize()
    selected_end_timestamp = pd.Timestamp(end_date_str).normalize()
    download_end_timestamp = selected_end_timestamp + pd.Timedelta(days=1)

    try:
        price_data = yf.download(
            symbol,
            start=start_timestamp.strftime("%Y-%m-%d"),
            end=download_end_timestamp.strftime("%Y-%m-%d"),
            auto_adjust=False,
            progress=False,
            threads=False,
        )

        if price_data is None or price_data.empty:
            return pd.DataFrame()

        price_data = price_data.copy()

        if isinstance(price_data.columns, pd.MultiIndex):
            final_level = price_data.columns.get_level_values(-1)
            if symbol in final_level:
                price_data = price_data.xs(symbol, axis=1, level=-1)
            else:
                price_data.columns = price_data.columns.get_level_values(0)

        price_data.index = pd.to_datetime(price_data.index)
        if getattr(price_data.index, "tz", None) is not None:
            price_data.index = price_data.index.tz_localize(None)

        price_data = price_data.sort_index()
        price_data = price_data.loc[~price_data.index.duplicated(keep="last")]
        price_data = price_data.loc[
            (price_data.index >= start_timestamp)
            & (price_data.index <= selected_end_timestamp)
        ]

        required_columns = ["Open", "High", "Low", "Close", "Volume"]
        if any(column not in price_data.columns for column in required_columns):
            return pd.DataFrame()

        price_data = price_data[required_columns].copy()
        price_data = price_data.dropna(subset=["Close"])

        if timeframe == "Weekly":
            price_data = (
                price_data.resample("W-FRI")
                .agg(
                    {
                        "Open": "first",
                        "High": "max",
                        "Low": "min",
                        "Close": "last",
                        "Volume": "sum",
                    }
                )
                .dropna(subset=["Close"])
            )
            price_data = price_data.loc[price_data.index <= selected_end_timestamp]

        elif timeframe == "Monthly":
            price_data = (
                price_data.resample("ME")
                .agg(
                    {
                        "Open": "first",
                        "High": "max",
                        "Low": "min",
                        "Close": "last",
                        "Volume": "sum",
                    }
                )
                .dropna(subset=["Close"])
            )
            price_data = price_data.loc[price_data.index <= selected_end_timestamp]

        return price_data

    except Exception:
        return pd.DataFrame()


# ============================================================
# Earnings loader
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_earnings_dates(symbol):
    """Yahoo's earnings dates (past and scheduled), as Yahoo returns them; raises when empty so failures are not cached."""

    earnings = yf.Ticker(symbol).get_earnings_dates(limit=100)
    if earnings is None or earnings.empty:
        raise ValueError(f"Yahoo returned no earnings dates for {symbol}")
    return earnings


@st.cache_data(ttl=3600, show_spinner=False)
def load_earnings_data(symbol, start_date_str, end_date_str):
    """Retrieve historical earnings dates and EPS values."""

    try:
        earnings = fetch_earnings_dates(symbol)
        earnings = earnings.copy().reset_index()
        date_column = earnings.columns[0]
        earnings[date_column] = pd.to_datetime(
            earnings[date_column], errors="coerce", utc=True
        ).dt.tz_convert(None)
        earnings = earnings.rename(columns={date_column: "Earnings_Date"})

        for column in ["EPS Estimate", "Reported EPS", "Surprise(%)"]:
            if column in earnings.columns:
                earnings[column] = pd.to_numeric(earnings[column], errors="coerce")

        start_timestamp = pd.Timestamp(start_date_str).normalize()
        end_exclusive = pd.Timestamp(end_date_str).normalize() + pd.Timedelta(days=1)
        earnings = earnings.loc[
            (earnings["Earnings_Date"] >= start_timestamp)
            & (earnings["Earnings_Date"] < end_exclusive)
        ]
        earnings = earnings.dropna(subset=["Earnings_Date"])
        earnings = earnings.sort_values("Earnings_Date")
        earnings = earnings.drop_duplicates(subset=["Earnings_Date"], keep="last")
        return earnings.set_index("Earnings_Date")

    except Exception:
        return pd.DataFrame()


# ============================================================
# Quarterly fundamentals loader
# ============================================================

def first_available_statement(stock, attribute_names):
    """Return the first non-empty financial statement available."""

    for attribute_name in attribute_names:
        try:
            statement = getattr(stock, attribute_name)
            if callable(statement):
                statement = statement()
            if statement is not None and not statement.empty:
                return statement.copy()
        except Exception:
            continue
    return pd.DataFrame()


def extract_statement_row(statement, candidate_names):
    """Extract the first available statement row using name fallbacks."""

    if statement is None or statement.empty:
        return pd.Series(dtype=float)

    normalized_lookup = {
        str(index_value).strip().lower(): index_value
        for index_value in statement.index
    }

    for candidate in candidate_names:
        original_name = normalized_lookup.get(candidate.strip().lower())
        if original_name is not None:
            values = statement.loc[original_name]
            if isinstance(values, pd.DataFrame):
                values = values.iloc[0]
            values = pd.to_numeric(values, errors="coerce")
            values.index = pd.to_datetime(values.index, errors="coerce")
            values = values.loc[~values.index.isna()]
            return values.sort_index()

    return pd.Series(dtype=float)


def load_yahoo_quarterly_fundamentals(symbol):
    """Load the recent quarters available through Yahoo Finance."""

    try:
        stock = yf.Ticker(symbol)
        income_statement = first_available_statement(
            stock,
            ["quarterly_income_stmt", "quarterly_financials"],
        )
        cash_flow_statement = first_available_statement(
            stock,
            ["quarterly_cashflow", "quarterly_cash_flow"],
        )

        revenue = extract_statement_row(
            income_statement,
            ["Total Revenue", "Operating Revenue", "Revenue"],
        )
        operating_expense = extract_statement_row(
            income_statement,
            ["Operating Expense", "Total Operating Expenses", "Operating Expenses"],
        )
        total_expense = extract_statement_row(
            income_statement,
            ["Total Expenses", "Costs And Expenses", "Total Costs And Expenses"],
        )
        operating_income = extract_statement_row(
            income_statement,
            ["Operating Income", "Operating Income Loss"],
        )
        net_income = extract_statement_row(
            income_statement,
            [
                "Net Income",
                "Net Income Common Stockholders",
                "Net Income Including Noncontrolling Interests",
            ],
        )
        gross_profit = extract_statement_row(income_statement, ["Gross Profit"])
        cost_of_revenue = extract_statement_row(income_statement, ["Cost Of Revenue", "Reconciled Cost Of Revenue"])
        shares = extract_statement_row(income_statement, ["Diluted Average Shares", "Basic Average Shares"])
        capex = extract_statement_row(
            cash_flow_statement,
            [
                "Capital Expenditure",
                "Capital Expenditures",
                "Purchase Of PPE",
                "Investments In Property Plant And Equipment",
            ],
        ).abs()

        all_dates = revenue.index.union(operating_expense.index)
        all_dates = all_dates.union(total_expense.index).union(capex.index)
        all_dates = all_dates.union(net_income.index).sort_values()
        if len(all_dates) == 0:
            return pd.DataFrame()

        result = pd.DataFrame(index=all_dates)
        result["Revenue"] = revenue.reindex(all_dates)
        result["Operating_Expense"] = operating_expense.reindex(all_dates)
        result["Total_Expense"] = total_expense.reindex(all_dates)
        result["CapEx"] = capex.reindex(all_dates)
        result["Net_Income"] = net_income.reindex(all_dates)
        result["Gross_Profit"] = gross_profit.reindex(all_dates).combine_first(
            revenue.reindex(all_dates) - cost_of_revenue.reindex(all_dates))
        result["Shares"] = shares.reindex(all_dates)

        # If Yahoo omits total expenses, derive it as revenue minus operating income.
        derived_total_expense = revenue.reindex(all_dates) - operating_income.reindex(all_dates)
        result["Total_Expense"] = result["Total_Expense"].combine_first(
            derived_total_expense
        )
        return result.dropna(how="all")

    except Exception:
        return pd.DataFrame()


def get_sec_user_agent():
    """Return an SEC-compliant identifying User-Agent."""

    try:
        configured_value = st.secrets.get("SEC_USER_AGENT", "")
    except Exception:
        configured_value = ""

    return (
        configured_value
        or os.getenv("SEC_USER_AGENT", "")
        or "StreamlitBacktester/1.0 kelvin@example.com"
    )


def sec_request_json(url):
    """Read JSON from an SEC endpoint with an identifying User-Agent."""

    request = Request(
        url,
        headers={
            "User-Agent": get_sec_user_agent(),
            "Accept": "application/json",
            "Accept-Encoding": "identity",
        },
    )

    with urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_sec_submissions(cik):
    """A company's SEC filing index (the latest 1,000 filings), downloaded once a day."""

    return sec_request_json(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json")


def load_earnings_releases(symbol):
    """Earnings releases from Yahoo, plus SEC 8-K (item 2.02) releases Yahoo is missing, by US/Eastern time.

    Either source may fail (Yahoo rate limits, foreign filers have no 8-K); what is left is returned.
    """

    try:
        yahoo = yahoo_releases(fetch_earnings_dates(symbol))
    except Exception:
        yahoo = None
    try:
        cik = get_sec_cik(symbol)
        sec = sec_releases(fetch_sec_submissions(cik)) if cik else None
    except Exception:
        sec = None
    return merge_releases(yahoo_releases(None) if yahoo is None else yahoo, sec)


def next_earnings(symbol, releases=None):
    """``(past releases, next release)`` for a ticker; see :func:`past_and_next`."""

    releases = load_earnings_releases(symbol) if releases is None else releases
    now = pd.Timestamp.now(tz=EASTERN).tz_localize(None)
    return past_and_next(releases, now, load_fundamental_snapshot(symbol))


@st.cache_data(ttl=86400, show_spinner=False)
def load_sec_ticker_map():
    """SEC ticker-to-CIK map (about 1 MB), downloaded once a day."""

    return sec_request_json("https://www.sec.gov/files/company_tickers.json")


def get_sec_cik(symbol):
    """Resolve a US-listed ticker to its SEC CIK."""

    ticker_map = load_sec_ticker_map()

    requested_symbol = symbol.upper().replace(".", "-")

    for item in ticker_map.values():
        sec_symbol = str(item.get("ticker", "")).upper()
        if sec_symbol == requested_symbol:
            return int(item["cik_str"])

    return None


def get_sec_fact_entries(company_facts, tag):
    """Return the USD fact entries reported under one SEC tag."""

    us_gaap_facts = company_facts.get("facts", {}).get("us-gaap", {})
    return us_gaap_facts.get(tag, {}).get("units", {}).get("USD", [])


def extract_sec_quarterly_shares(company_facts):
    """Diluted weighted average shares of each fiscal quarter (3-month periods only; an annual average says nothing
    about the fourth quarter), by quarter end."""

    us_gaap_facts = company_facts.get("facts", {}).get("us-gaap", {})
    values = {}
    for tag in ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]:
        for entry in us_gaap_facts.get(tag, {}).get("units", {}).get("shares", []):
            start, end = pd.to_datetime(entry.get("start"), errors="coerce"), pd.to_datetime(entry.get("end"), errors="coerce")
            value = pd.to_numeric(entry.get("val"), errors="coerce")
            if pd.isna(start) or pd.isna(end) or pd.isna(value) or value <= 0 or not 60 <= (end - start).days <= 100:
                continue
            if not any(abs((end - known).days) <= 14 for known in values):
                values[end] = float(value)
    return pd.Series(values, dtype=float).sort_index()


def combine_sec_tags(company_facts, candidate_tags, extract):
    """Quarterly series merged across tags, earlier tags taking priority.

    Companies switch tags over time (NVIDIA reported revenue under
    RevenueFromContractWithCustomerExcludingAssessedTax until 2022, then
    Revenues), so taking only the first tag with data drops whole years.
    """

    combined = pd.Series(dtype=float)
    for tag in candidate_tags:
        series = extract(get_sec_fact_entries(company_facts, tag))
        if series.empty:
            continue
        # Treat quarter ends a few days apart as the same quarter.
        new_dates = [
            timestamp for timestamp in series.index
            if combined.empty or np.abs(combined.index - timestamp).min() > pd.Timedelta(days=14)
        ]
        combined = pd.concat([combined, series.loc[new_dates]]).sort_index()
    return combined


def prepare_sec_duration_entries(entries):
    """Clean SEC duration facts and keep quarterly/annual filing observations."""

    records = []

    for entry in entries:
        if entry.get("form") not in {"10-Q", "10-K", "20-F", "40-F"}:
            continue

        start_date = pd.to_datetime(entry.get("start"), errors="coerce")
        end_date = pd.to_datetime(entry.get("end"), errors="coerce")
        filed_date = pd.to_datetime(entry.get("filed"), errors="coerce")
        value = pd.to_numeric(entry.get("val"), errors="coerce")
        fiscal_year = pd.to_numeric(entry.get("fy"), errors="coerce")
        fiscal_period = str(entry.get("fp", "")).upper()

        if (
            pd.isna(start_date)
            or pd.isna(end_date)
            or pd.isna(value)
            or pd.isna(fiscal_year)
        ):
            continue

        duration_days = int((end_date - start_date).days) + 1

        if duration_days < 60 or duration_days > 390:
            continue

        records.append(
            {
                "Start_Date": start_date,
                "End_Date": end_date,
                "Filed_Date": filed_date,
                "Value": float(value),
                "Fiscal_Year": int(fiscal_year),
                "Fiscal_Period": fiscal_period,
                "Duration_Days": duration_days,
                "Form": entry.get("form"),
            }
        )

    if not records:
        return pd.DataFrame()

    return pd.DataFrame(records).sort_values(
        ["Fiscal_Year", "End_Date", "Duration_Days", "Filed_Date"]
    )


def select_latest_shortest(group, minimum_days, maximum_days):
    """Select the latest-filed value among the shortest matching durations."""

    candidates = group.loc[
        (group["Duration_Days"] >= minimum_days)
        & (group["Duration_Days"] <= maximum_days)
    ].copy()

    if candidates.empty:
        return None

    shortest_duration = candidates["Duration_Days"].min()
    candidates = candidates.loc[
        candidates["Duration_Days"] <= shortest_duration + 7
    ]
    candidates = candidates.sort_values("Filed_Date")
    return candidates.iloc[-1]


def select_latest_longest(group, minimum_days, maximum_days):
    """Select the latest-filed value among the longest matching durations."""

    candidates = group.loc[
        (group["Duration_Days"] >= minimum_days)
        & (group["Duration_Days"] <= maximum_days)
    ].copy()

    if candidates.empty:
        return None

    longest_duration = candidates["Duration_Days"].max()
    candidates = candidates.loc[
        candidates["Duration_Days"] >= longest_duration - 7
    ]
    candidates = candidates.sort_values("Filed_Date")
    return candidates.iloc[-1]


def extract_sec_fiscal_quarters(company_facts, candidate_tags):
    """Fiscal-quarter values from SEC duration facts, merged across ``candidate_tags``."""

    return combine_sec_tags(company_facts, candidate_tags, fiscal_quarters_from_entries)


def fiscal_quarters_from_entries(entries):
    """
    Build fiscal-quarter values from SEC duration facts.

    Q1-Q3 use standalone approximately three-month facts whenever available.
    Q4 is derived from the full fiscal-year value less Q1, Q2 and Q3. This
    avoids relying on CYyyyyQn frame labels, which omit many fiscal quarters.
    """

    facts = prepare_sec_duration_entries(entries)

    if facts.empty:
        return pd.Series(dtype=float)

    quarter_records = []

    for fiscal_year, fiscal_year_group in facts.groupby("Fiscal_Year"):
        selected_quarters = {}

        for quarter_name in ["Q1", "Q2", "Q3"]:
            period_group = fiscal_year_group.loc[
                fiscal_year_group["Fiscal_Period"] == quarter_name
            ]
            selected = select_latest_shortest(period_group, 60, 120)

            if selected is not None:
                selected_quarters[quarter_name] = selected
                quarter_records.append(
                    (
                        selected["End_Date"],
                        selected["Value"],
                        fiscal_year,
                        quarter_name,
                    )
                )

        annual_group = fiscal_year_group.loc[
            fiscal_year_group["Fiscal_Period"] == "FY"
        ]
        annual = select_latest_longest(annual_group, 300, 390)

        if annual is not None and all(
            quarter_name in selected_quarters
            for quarter_name in ["Q1", "Q2", "Q3"]
        ):
            q4_value = annual["Value"] - sum(
                selected_quarters[quarter_name]["Value"]
                for quarter_name in ["Q1", "Q2", "Q3"]
            )

            # Accept ordinary positive/negative accounting values but reject
            # implausibly large derivation errors caused by mixed contexts.
            comparison_scale = max(abs(annual["Value"]), 1.0)
            if abs(q4_value) <= comparison_scale * 1.5:
                quarter_records.append(
                    (annual["End_Date"], q4_value, fiscal_year, "Q4")
                )

    if not quarter_records:
        return pd.Series(dtype=float)

    quarter_df = pd.DataFrame(
        quarter_records,
        columns=["End_Date", "Value", "Fiscal_Year", "Fiscal_Quarter"],
    )
    quarter_df = quarter_df.sort_values(
        ["End_Date", "Fiscal_Year", "Fiscal_Quarter"]
    )
    quarter_df = quarter_df.drop_duplicates(
        subset=["End_Date"],
        keep="last",
    )

    return pd.Series(
        quarter_df["Value"].to_numpy(),
        index=pd.DatetimeIndex(quarter_df["End_Date"]),
        dtype=float,
    ).sort_index()


def extract_sec_cumulative_quarters(company_facts, candidate_tags):
    """Fiscal quarters from cumulative SEC facts, merged across ``candidate_tags``."""

    return combine_sec_tags(company_facts, candidate_tags, cumulative_quarters_from_entries)


def cumulative_quarters_from_entries(entries):
    """
    Convert cumulative SEC cash-flow facts into individual fiscal quarters.

    This is used for CapEx because 10-Q cash-flow statements commonly report
    year-to-date values rather than standalone Q2 and Q3 amounts.
    """

    facts = prepare_sec_duration_entries(entries)

    if facts.empty:
        return pd.Series(dtype=float)

    quarter_records = []

    for fiscal_year, fiscal_year_group in facts.groupby("Fiscal_Year"):
        cumulative = {}

        period_ranges = {
            "Q1": (60, 120),
            "Q2": (120, 220),
            "Q3": (200, 310),
            "FY": (300, 390),
        }

        for period_name, (minimum_days, maximum_days) in period_ranges.items():
            period_group = fiscal_year_group.loc[
                fiscal_year_group["Fiscal_Period"] == period_name
            ]
            selected = select_latest_longest(
                period_group,
                minimum_days,
                maximum_days,
            )
            if selected is not None:
                cumulative[period_name] = selected

        if "Q1" in cumulative:
            quarter_records.append(
                (cumulative["Q1"]["End_Date"], cumulative["Q1"]["Value"])
            )

        if "Q2" in cumulative and "Q1" in cumulative:
            quarter_records.append(
                (
                    cumulative["Q2"]["End_Date"],
                    cumulative["Q2"]["Value"] - cumulative["Q1"]["Value"],
                )
            )

        if "Q3" in cumulative and "Q2" in cumulative:
            quarter_records.append(
                (
                    cumulative["Q3"]["End_Date"],
                    cumulative["Q3"]["Value"] - cumulative["Q2"]["Value"],
                )
            )

        if "FY" in cumulative and "Q3" in cumulative:
            quarter_records.append(
                (
                    cumulative["FY"]["End_Date"],
                    cumulative["FY"]["Value"] - cumulative["Q3"]["Value"],
                )
            )

    if not quarter_records:
        return pd.Series(dtype=float)

    quarter_df = pd.DataFrame(
        quarter_records,
        columns=["End_Date", "Value"],
    ).sort_values("End_Date")
    quarter_df = quarter_df.drop_duplicates(subset=["End_Date"], keep="last")

    return pd.Series(
        quarter_df["Value"].abs().to_numpy(),
        index=pd.DatetimeIndex(quarter_df["End_Date"]),
        dtype=float,
    ).sort_index()


def load_sec_quarterly_fundamentals(symbol):
    """Load extended quarterly financial history from SEC Company Facts."""

    try:
        cik = get_sec_cik(symbol)
        if cik is None:
            return pd.DataFrame(), "Ticker is not mapped to an SEC CIK."

        company_facts = sec_request_json(
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
        )
        result = sec_quarterly_frame(company_facts)
        # A company that moved to a new holding company files under a new CIK; its history stays on the old one.
        for old_cik in PREDECESSOR_CIKS.get(str(symbol).upper(), []):
            try:
                older = sec_quarterly_frame(sec_request_json(
                    f"https://data.sec.gov/api/xbrl/companyfacts/CIK{old_cik:010d}.json"))
            except Exception:
                continue
            result = result.combine_first(older) if len(result) else older
        if result.empty:
            return pd.DataFrame(), "SEC returned no usable quarterly duration facts."
        return result.sort_index(), ""

    except Exception as error:
        return pd.DataFrame(), f"{type(error).__name__}: {error}"


# One-time costs left out of the build-up's operating income (Kelvin: exclude acquisition costs). Each group is a
# quarter's largest tag, so a total and its parts are not counted twice.
ONE_OFF_TAG_GROUPS = {
    "acquired intangibles amortization": ["AmortizationOfIntangibleAssets", "AmortizationOfAcquiredIntangibleAssets"],
    "impairments": ["GoodwillAndIntangibleAssetImpairment", "GoodwillImpairmentLoss",
                    "ImpairmentOfIntangibleAssetsExcludingGoodwill", "ImpairmentOfIntangibleAssetsFinitelived",
                    "ImpairmentOfIntangibleAssetsIndefinitelivedExcludingGoodwill", "AssetImpairmentCharges",
                    "ImpairmentOfLongLivedAssetsHeldForUse"],
    "acquired in-process R&D": ["ResearchAndDevelopmentInProcess",
                                "ResearchAndDevelopmentAssetAcquiredOtherThanThroughBusinessCombinationWrittenOff"],
    "deal costs": ["BusinessCombinationAcquisitionRelatedCosts", "BusinessCombinationIntegrationRelatedCosts"],
}


def sec_one_off_costs(company_facts, quarter_ends=None):
    """A quarter's one-time costs (sum over ONE_OFF_TAG_GROUPS of each group's largest tag), positive = a cost.

    Amortization runs smoothly from quarter to quarter, so a quarter a company left untagged between two tagged ones
    (``quarter_ends``: the company's quarter ends) is filled in between them; impairments and the like are not.
    """

    groups = []
    for name, tags in ONE_OFF_TAG_GROUPS.items():
        series = [quarters_from_periods(get_sec_fact_entries(company_facts, tag)).clip(lower=0) for tag in tags]
        series = [one for one in series if len(one)]
        if not series:
            continue
        group = pd.concat(series, axis=1).max(axis=1)
        if name == "acquired intangibles amortization" and quarter_ends is not None and len(group) > 1:
            grid = pd.DatetimeIndex(quarter_ends)
            grid = grid[(grid > group.index.min() + pd.Timedelta(days=14)) & (grid < group.index.max() - pd.Timedelta(days=14))]
            # Only short gaps (a quarter or two between tagged ones); a longer one may hide an acquisition's start.
            missing = [day for day in grid if np.abs((group.index - day).days).min() > 14
                       and (group.index[group.index < day].max() - day).days >= -200
                       and (group.index[group.index > day].min() - day).days <= 200]
            if missing:
                filled = group.reindex(group.index.union(pd.DatetimeIndex(missing))).interpolate(method="time")
                group = filled
        groups.append(group)
    if not groups:
        return pd.Series(dtype=float)
    # One company reports every tag on the same quarter end.
    return pd.concat(groups, axis=1).sum(axis=1, min_count=1).sort_index()


def sec_build_up_inputs(company_facts):
    """Quarterly inputs of the EPS build-up (analysis/valuation_model.py ``build_up_eps``) from Company Facts.

    Income statement items keep their sign (a tax benefit is negative); cash-flow items (stock-based pay, buybacks)
    are year-to-date in filings and become single quarters.
    """

    quarterly = lambda tags: extract_sec_fiscal_quarters(company_facts, tags)
    return {
        "Pretax_Income": quarterly([
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic",
        ]),
        "Income_Tax": quarterly(["IncomeTaxExpenseBenefit", "IncomeTaxExpenseBenefitContinuingOperations"]),
        "Interest_Expense": quarterly([
            "InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt", "InterestAndDebtExpense",
            "InterestExpenseOperating",
        ]),
        "Interest_Income": quarterly([
            "InvestmentIncomeInterest", "InterestIncomeOther", "InvestmentIncomeInterestAndDividend",
            "InterestIncomeNonoperating",
        ]),
        # Net interest income (positive) or expense (negative) outside operations, when tagged as one figure.
        "Net_Interest_Nonoperating": quarterly(["InterestIncomeExpenseNonoperatingNet"]),
        "Preferred_Dividends": quarterly([
            "PreferredStockDividendsIncomeStatementImpact", "DividendsPreferredStock",
            "PreferredStockDividendsAndOtherAdjustments",
        ]),
        "Stock_Comp": extract_sec_cumulative_quarters(company_facts, [
            "ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"]),
        "Buybacks": extract_sec_cumulative_quarters(company_facts, [
            "PaymentsForRepurchaseOfCommonStock", "PaymentsForRepurchaseOfEquity"]),
        "One_Off_Costs": sec_one_off_costs(company_facts, extract_sec_fiscal_quarters(company_facts, ["OperatingIncomeLoss"]).index),
    }


# New CIK -> the CIKs its history was filed under (Exxon Mobil moved to a new holding company in 2025).
PREDECESSOR_CIKS = {"XOM": [34088]}


def sec_quarterly_frame(company_facts):
    """Quarterly Revenue, expenses, CapEx, Net_Income, Gross_Profit and Shares from one CIK's Company Facts."""

    revenue = extract_sec_fiscal_quarters(
        company_facts,
        [
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "RevenueFromContractWithCustomerIncludingAssessedTax",
            "SalesRevenueNet",
            # Banks report net revenue (after interest expense) here.
            "RevenuesNetOfInterestExpense",
            "Revenues",
            # Last resort: goods-only revenue (Coca-Cola before 2018 used no other tag).
            "SalesRevenueGoodsNet",
            # Utilities (DTE, XEL) after they stopped tagging Revenues.
            "RegulatedAndUnregulatedOperatingRevenue",
        ],
    )
    # Banks that tag no revenue (RF, SYF, TFC, BNY, FITB): net interest income plus noninterest income.
    bank_revenue = (extract_sec_fiscal_quarters(company_facts, ["InterestIncomeExpenseNet", "InterestRevenueExpenseNet"])
                    + extract_sec_fiscal_quarters(company_facts, ["NoninterestIncome"])).dropna()
    # Residential REITs (VMRK) after they stopped tagging Revenues: rental income. Checked after the banks, whose
    # small lease income must not stand in for their revenue.
    lease_revenue = extract_sec_fiscal_quarters(company_facts, ["OperatingLeaseLeaseIncome"])
    for fallback in [bank_revenue, lease_revenue]:
        revenue = revenue.combine_first(fallback) if len(revenue) else fallback
    operating_expense = extract_sec_fiscal_quarters(
        company_facts,
        ["OperatingExpenses"],
    )
    total_expense = extract_sec_fiscal_quarters(
        company_facts,
        ["CostsAndExpenses"],
    )
    operating_income = extract_sec_fiscal_quarters(
        company_facts,
        ["OperatingIncomeLoss"],
    )
    capex = extract_sec_cumulative_quarters(
        company_facts,
        [
            "PaymentsToAcquirePropertyPlantAndEquipment",
            "PaymentsForAdditionsToPropertyPlantAndEquipment",
        ],
    )
    net_income = extract_sec_fiscal_quarters(
        company_facts,
        ["NetIncomeLoss", "ProfitLoss"],
    )
    gross_profit = extract_sec_fiscal_quarters(company_facts, ["GrossProfit"])
    cost_of_revenue = extract_sec_fiscal_quarters(
        company_facts, ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"])
    shares = extract_sec_quarterly_shares(company_facts)
    build_up = sec_build_up_inputs(company_facts)

    all_dates = revenue.index.union(operating_expense.index)
    all_dates = all_dates.union(total_expense.index).union(capex.index)
    all_dates = all_dates.union(net_income.index).sort_values()

    if len(all_dates) == 0:
        return pd.DataFrame()

    result = pd.DataFrame(index=all_dates)
    result["Revenue"] = revenue.reindex(all_dates)
    result["Operating_Expense"] = operating_expense.reindex(all_dates)
    result["Total_Expense"] = total_expense.reindex(all_dates)
    result["CapEx"] = capex.reindex(all_dates)
    result["Net_Income"] = net_income.reindex(all_dates)
    result["Gross_Profit"] = gross_profit.reindex(all_dates).combine_first(
        revenue.reindex(all_dates) - cost_of_revenue.reindex(all_dates))
    # Share counts reported a few days off the quarter end land on the nearest quarter.
    result["Shares"] = (shares.reindex(all_dates, method="nearest", tolerance=pd.Timedelta(days=14))
                        if len(shares) else np.nan)

    # The EPS build-up's inputs (operating income, interest, tax, preferred dividends, stock pay, buybacks), on the
    # nearest quarter end like the share counts.
    for column, series in [("Operating_Income", operating_income), *build_up.items()]:
        result[column] = (series.reindex(all_dates, method="nearest", tolerance=pd.Timedelta(days=14))
                          if len(series) else np.nan)

    derived_total_expense = (
        revenue.reindex(all_dates) - operating_income.reindex(all_dates)
    )
    result["Total_Expense"] = result["Total_Expense"].combine_first(
        derived_total_expense
    )

    return result.dropna(how="all")


FOREIGN_LOG = "https://raw.githubusercontent.com/kelvindev2017/backtester/data-log/foreign_quarters.csv"
FOREIGN_LIVE_SECONDS = 25  # longest a live read of 6-K releases may take before the app falls back to Yahoo


@st.cache_data(ttl=86400, show_spinner=False)
def load_foreign_log():
    """Foreign filers' quarters saved by the daily log (scripts/log_guidance.py) and the tickers it has read:
    ``(rows, tickers read)``; empty when not reachable."""

    try:
        rows = pd.read_csv(FOREIGN_LOG)
    except Exception:
        return pd.DataFrame(), set()
    try:
        read = set(pd.read_csv(FOREIGN_LOG.replace("foreign_quarters.csv", "foreign_read.csv"))["ticker"].astype(str))
    except Exception:
        read = set()
    return rows, read


@st.cache_data(ttl=7 * 86400, show_spinner="Reading quarterly results from the company's 6-K releases...")
def read_foreign_quarters_live(symbol, start_date_str):
    """A live read of the 6-K releases, stopped after FOREIGN_LIVE_SECONDS (TimeoutError, which is not cached)."""

    import time
    import requests

    cik = get_sec_cik(symbol)
    if cik is None:
        return pd.DataFrame()
    earnings = load_earnings_data(symbol, start_date_str, date.today().strftime("%Y-%m-%d"))
    if earnings.empty:
        return pd.DataFrame()
    return foreign_quarters(cik, earnings.index, requests.Session(), get_sec_user_agent(), since=start_date_str,
                            deadline=time.time() + FOREIGN_LIVE_SECONDS)


def load_foreign_quarters(symbol, start_date_str):
    """Quarterly results of a foreign filer from its 6-K results releases (analysis/foreign_results.py): from the
    daily log when it has the ticker, else read live within a time limit. Empty when neither works, and the
    fundamentals then fall back to Yahoo's few quarters."""

    log, read = load_foreign_log()
    saved = from_log(log, symbol)
    if len(saved) or symbol in read:
        return saved  # the log has read this ticker: a live read would find no more
    try:
        return read_foreign_quarters_live(symbol, start_date_str)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=21600, show_spinner=False)
def load_quarterly_fundamentals(
    symbol,
    start_date_str,
    end_date_str,
    cache_version="2026-11-27-v11",
):
    """Combine long SEC history with recent Yahoo Finance statements."""

    del cache_version

    sec_data, sec_error = load_sec_quarterly_fundamentals(symbol)
    yahoo_data = load_yahoo_quarterly_fundamentals(symbol)
    foreign = False
    if sec_data.empty or "Revenue" not in sec_data or sec_data["Revenue"].notna().sum() < 8:
        # A foreign filer (20-F) has only yearly figures in Company Facts: read its quarters from 6-K releases.
        results = load_foreign_quarters(symbol, start_date_str)
        if len(results) >= 8:
            sec_data, foreign = results.drop(columns=["EPS"], errors="ignore"), True
            # Yahoo may count shares in ADRs: put its figures on the releases' units, and let it only fill gaps.
            yahoo_data = align_units(yahoo_data, sec_data)

    if sec_data.empty and yahoo_data.empty:
        return pd.DataFrame(), "No SEC or Yahoo quarterly fundamentals were returned.", "None"

    if sec_data.empty:
        fundamentals = yahoo_data.copy()
        source = "Yahoo Finance only"
    elif yahoo_data.empty:
        fundamentals = sec_data.copy()
        source = "SEC 6-K results releases only" if foreign else "SEC Company Facts only"
    else:
        # Quarter-end dates can differ by a few days between data suppliers.
        # Keep SEC as the historical base, then use Yahoo only for dates not
        # already represented within 14 days of an SEC fiscal quarter end.
        fundamentals = sec_data.copy()

        for yahoo_date, yahoo_row in yahoo_data.iterrows():
            if fundamentals.empty:
                fundamentals.loc[yahoo_date] = yahoo_row
                continue

            # Convert the Yahoo date into a timezone-naive Timestamp.
            yahoo_timestamp = pd.Timestamp(yahoo_date)
            
            if yahoo_timestamp.tzinfo is not None:
                yahoo_timestamp = yahoo_timestamp.tz_localize(None)
            
            # Ensure the SEC fundamentals index contains timezone-naive timestamps.
            fundamentals.index = pd.DatetimeIndex(
                pd.to_datetime(
                    fundamentals.index,
                    errors="coerce"
                )
            )
            
            # Remove invalid dates.
            fundamentals = fundamentals.loc[
                ~fundamentals.index.isna()
            ]
            
            if fundamentals.index.tz is not None:
                fundamentals.index = (
                    fundamentals.index.tz_localize(None)
                )
            
            # Calculate distance from every SEC quarter date to the Yahoo date.
            # The index of this Series must contain the actual quarter dates.
            date_distances = pd.Series(
                np.abs(
                    fundamentals.index
                    - yahoo_timestamp
                ),
                index=fundamentals.index
            )
            
            # idxmin now returns the actual nearest Timestamp.
            nearest_date = pd.Timestamp(
                date_distances.idxmin()
            )
            
            nearest_distance_days = abs(
                (
                    nearest_date
                    - yahoo_timestamp
                ).days
            )
            
            # Match Yahoo and SEC records when their quarter-end dates
            # differ by no more than 14 days.
            if nearest_distance_days <= 14:
                for column in yahoo_data.columns:
                    yahoo_value = yahoo_row.get(column)
                    if foreign and column in fundamentals and pd.notna(fundamentals.loc[nearest_date, column]):
                        continue  # the company's own release wins
            
                    if pd.notna(yahoo_value):
                        fundamentals.loc[
                            nearest_date,
                            column
                        ] = yahoo_value
            
            else:
                # No nearby SEC quarter exists, so add the Yahoo row.
                fundamentals.loc[
                    yahoo_timestamp
                ] = yahoo_row

        source = ("SEC 6-K results releases plus Yahoo Finance" if foreign
                  else "SEC Company Facts plus Yahoo Finance")

    start_timestamp = pd.Timestamp(start_date_str).normalize()
    end_exclusive = pd.Timestamp(end_date_str).normalize() + pd.Timedelta(days=1)
    fundamentals = fundamentals.loc[
        (fundamentals.index >= start_timestamp)
        & (fundamentals.index < end_exclusive)
    ]
    fundamentals = fundamentals.sort_index()
    fundamentals = fundamentals.loc[
        ~fundamentals.index.duplicated(keep="last")
    ]

    return fundamentals.dropna(how="all"), sec_error, source


def choose_fundamental_scale(fundamentals_df):
    """Choose USD millions or billions based on the largest absolute value."""

    if fundamentals_df is None or fundamentals_df.empty:
        return 1e9, "USD billions"
    numeric_values = fundamentals_df.select_dtypes(include=[np.number])
    if numeric_values.empty:
        return 1e9, "USD billions"
    maximum_value = numeric_values.abs().max().max()
    if pd.isna(maximum_value) or maximum_value >= 1e9:
        return 1e9, "USD billions"
    return 1e6, "USD millions"

def align_fundamentals_to_earnings_dates(
    fundamentals_df,
    earnings_df,
    maximum_days=120,
):
    """
    Align fiscal quarter-end fundamentals with earnings announcement dates.

    Fundamentals from SEC and Yahoo statements normally use fiscal
    quarter-end dates, while the EPS plot uses earnings announcement
    dates. This function maps each fundamentals quarter to the first
    earnings announcement occurring after that quarter-end date.

    If no suitable earnings announcement is found, the original
    fiscal quarter-end date is retained.
    """

    if fundamentals_df is None or fundamentals_df.empty:
        return pd.DataFrame()

    aligned_fundamentals = (
        fundamentals_df
        .copy()
        .sort_index()
    )

    aligned_fundamentals.index = pd.DatetimeIndex(
        pd.to_datetime(
            aligned_fundamentals.index,
            errors="coerce",
        )
    )

    aligned_fundamentals = aligned_fundamentals.loc[
        ~aligned_fundamentals.index.isna()
    ]

    if aligned_fundamentals.index.tz is not None:
        aligned_fundamentals.index = (
            aligned_fundamentals.index.tz_localize(None)
        )

    # Keep the original fiscal quarter-end date for hover information.
    aligned_fundamentals["Fiscal_Quarter_End"] = (
        aligned_fundamentals.index
    )

    if earnings_df is None or earnings_df.empty:
        aligned_fundamentals["Display_Date"] = (
            aligned_fundamentals.index
        )

        return aligned_fundamentals.set_index(
            "Display_Date"
        )

    earnings_dates = pd.DatetimeIndex(
        pd.to_datetime(
            earnings_df.index,
            errors="coerce",
        )
    )

    earnings_dates = earnings_dates[
        ~earnings_dates.isna()
    ]

    if earnings_dates.tz is not None:
        earnings_dates = (
            earnings_dates.tz_localize(None)
        )

    earnings_dates = (
        earnings_dates
        .sort_values()
        .unique()
    )

    display_dates = []

    for fiscal_quarter_end in aligned_fundamentals.index:
        # An earnings announcement should normally occur after
        # the corresponding fiscal quarter has ended.
        later_earnings_dates = earnings_dates[
            earnings_dates >= fiscal_quarter_end
        ]

        if len(later_earnings_dates) == 0:
            display_dates.append(
                fiscal_quarter_end
            )
            continue

        matching_earnings_date = pd.Timestamp(
            later_earnings_dates[0]
        )

        date_difference_days = (
            matching_earnings_date
            - fiscal_quarter_end
        ).days

        if (
            0
            <= date_difference_days
            <= maximum_days
        ):
            display_dates.append(
                matching_earnings_date
            )
        else:
            display_dates.append(
                fiscal_quarter_end
            )

    aligned_fundamentals["Display_Date"] = (
        pd.DatetimeIndex(display_dates)
    )

    aligned_fundamentals = (
        aligned_fundamentals
        .set_index("Display_Date")
        .sort_index()
    )

    return aligned_fundamentals


# ============================================================
# EPS and valuation calculations
# ============================================================

def build_valuation_data(price_df, earnings_history_df):
    """Calculate TTM EPS, trailing P/E and an estimate-based P/E proxy."""

    valuation = pd.DataFrame(index=price_df.index)
    valuation["Close"] = pd.to_numeric(price_df["Close"], errors="coerce")
    valuation["TTM_Reported_EPS"] = np.nan
    valuation["TTM_Estimated_EPS"] = np.nan
    valuation["Trailing_PE"] = np.nan
    valuation["Estimate_Based_PE_Proxy"] = np.nan

    if earnings_history_df is None or earnings_history_df.empty:
        valuation["PE_Reconstruction_Error"] = np.nan
        return valuation, pd.DataFrame()

    earnings = earnings_history_df.copy().sort_index()

    for column in ["Reported EPS", "EPS Estimate"]:
        if column in earnings.columns:
            earnings[column] = pd.to_numeric(earnings[column], errors="coerce")
        else:
            earnings[column] = np.nan

    earnings["TTM_Reported_EPS"] = (
        earnings["Reported EPS"].rolling(window=4, min_periods=4).sum()
    )
    earnings["TTM_Estimated_EPS"] = (
        earnings["EPS Estimate"].rolling(window=4, min_periods=4).sum()
    )

    eps_columns = earnings[["TTM_Reported_EPS", "TTM_Estimated_EPS"]].copy()
    combined_index = valuation.index.union(eps_columns.index).sort_values()
    earnings_daily = eps_columns.reindex(combined_index).ffill().reindex(valuation.index)

    valuation["TTM_Reported_EPS"] = earnings_daily["TTM_Reported_EPS"]
    valuation["TTM_Estimated_EPS"] = earnings_daily["TTM_Estimated_EPS"]
    valuation["Trailing_PE"] = np.where(
        valuation["TTM_Reported_EPS"] > 0,
        valuation["Close"] / valuation["TTM_Reported_EPS"],
        np.nan,
    )
    valuation["Estimate_Based_PE_Proxy"] = np.where(
        valuation["TTM_Estimated_EPS"] > 0,
        valuation["Close"] / valuation["TTM_Estimated_EPS"],
        np.nan,
    )
    valuation = valuation.replace([np.inf, -np.inf], np.nan)
    valuation["Implied_Close_From_PE"] = (
        valuation["Trailing_PE"] * valuation["TTM_Reported_EPS"]
    )
    valuation["PE_Reconstruction_Error"] = (
        valuation["Implied_Close_From_PE"] - valuation["Close"]
    ).abs()
    return valuation, earnings


# ============================================================
# Benchmark loader
# ============================================================

@st.cache_data(ttl=900, show_spinner=False)
def load_benchmark_data(start_date_str, end_date_str, timeframe):
    """Download S&P 500 and Nasdaq-100 and normalize each to 100."""

    symbols = ["^GSPC", "^NDX"]
    start_timestamp = pd.Timestamp(start_date_str).normalize()
    selected_end_timestamp = pd.Timestamp(end_date_str).normalize()
    download_end_timestamp = selected_end_timestamp + pd.Timedelta(days=1)

    try:
        data = yf.download(
            symbols,
            start=start_timestamp.strftime("%Y-%m-%d"),
            end=download_end_timestamp.strftime("%Y-%m-%d"),
            auto_adjust=False,
            progress=False,
            threads=False,
        )
        if data is None or data.empty:
            return pd.DataFrame()

        close = data["Close"].copy() if isinstance(data.columns, pd.MultiIndex) else data.copy()
        close.index = pd.to_datetime(close.index)
        if getattr(close.index, "tz", None) is not None:
            close.index = close.index.tz_localize(None)
        close = close.sort_index()
        close = close.loc[
            (close.index >= start_timestamp) & (close.index <= selected_end_timestamp)
        ]
        close = close.rename(columns={"^GSPC": "S&P 500", "^NDX": "Nasdaq-100"})

        if timeframe == "Weekly":
            close = close.resample("W-FRI").last().dropna(how="all")
            close = close.loc[close.index <= selected_end_timestamp]
        elif timeframe == "Monthly":
            close = close.resample("ME").last().dropna(how="all")
            close = close.loc[close.index <= selected_end_timestamp]

        normalized = pd.DataFrame(index=close.index)
        for column in close.columns:
            valid = close[column].dropna()
            if not valid.empty and valid.iloc[0] != 0:
                normalized[column] = close[column] / valid.iloc[0] * 100
        return normalized

    except Exception:
        return pd.DataFrame()


# ============================================================
# Position engine
# ============================================================

def trading_cost_settings():
    """Broker fees and slippage, charged on every buy and every sell of every Backtest rule."""

    with settings_panel("Trading costs"):
        plan_label = st.selectbox(
            "Broker fees", list(OPENING_BAR_COMMISSIONS), key="cost_commissions",
            help="IBKR Pro Tiered: $0.0035 a share (min $0.35 an order) plus exchange (~$0.003 a share for a market "
            "order), clearing and pass-through fees. Fixed: $0.005 a share, min $1 an order. Sales also pay the SEC "
            "and FINRA fees. On a $10,000 position Tiered comes to about $1.30 a round trip.")
        slippage = float(st.number_input(
            "Slippage per share, each buy and sell ($)", min_value=0.0, max_value=5.0, value=0.01, step=0.01,
            format="%.2f", key="cost_slippage",
            help="How much worse than the chart price each order fills. About 1 cent is typical for liquid large "
            "caps; use more for thinner stocks or fast markets."))
        caption("Charged on every buy and every sell, for every signal rule.")
    return OPENING_BAR_COMMISSIONS[plan_label], slippage


def position_building_settings():
    """How the Backtest enters: the full position at the buy, or Livermore's pyramid (add only while in profit)."""

    with settings_panel("Position building"):
        sizing = st.radio(
            "Entry", pyramid.SIZING_OPTIONS, key="backtest_sizing", horizontal=True,
            help="All at once: the whole position at the buy signal. Pyramid (Livermore): a first part at the "
            "buy, more only after the price rises above the entry; never adds on a loss.")
        first_pct, add_pct, step_pct = 25.0, 25.0, 5.0
        if sizing == pyramid.SIZING_PYRAMID:
            columns = st.columns(3)
            first_pct = float(columns[0].number_input(
                "First buy %", min_value=5.0, max_value=100.0, value=25.0, step=5.0, key="pyramid_first_pct",
                help="Share of the full position bought at the buy signal. The full position is the equity at "
                "the buy."))
            add_pct = float(columns[1].number_input(
                "Each add %", min_value=5.0, max_value=100.0, value=25.0, step=5.0, key="pyramid_add_pct",
                help="Share of the full position bought at each add, until the position is full."))
            step_pct = float(columns[2].number_input(
                "Add every +%", min_value=0.5, max_value=50.0, value=5.0, step=0.5, key="pyramid_step_pct",
                help="Gain above the entry close needed for each add: the 1st add at entry x (1 + step), the 2nd "
                "at entry x (1 + 2 x step), and so on, bought at that close."))
            caption(pyramid.describe(first_pct, add_pct, step_pct))
    return sizing, first_pct, add_pct, step_pct


def equity_with_costs(df, account_size, commission_plan="tiered", slippage=0.01):
    """Equity of a full-position backtest (``Position``, ``Buy_Signal``, ``Sell_Signal`` from the position engine),
    paying broker fees and ``slippage`` $ a share on every buy and sell at the signal bar's close.

    Returns (equity series, total costs $, number of orders).
    """

    closes = df["Close"].to_numpy(dtype=float)
    returns = (df["Position"] * df["Close"].pct_change().fillna(0.0)).to_numpy(dtype=float)
    buys, sells = df["Buy_Signal"].to_numpy(dtype=bool), df["Sell_Signal"].to_numpy(dtype=bool)
    if "Exit_Price" in df:
        # A stop filled during the day sells at the stop (or the open on a gap), not at the close.
        fills = df["Exit_Price"].to_numpy(dtype=float)
        previous = df["Close"].shift(1).to_numpy(dtype=float)
        stopped = np.isfinite(fills) & sells
        returns = np.where(stopped, fills / previous - 1.0, returns)
        closes = np.where(stopped, fills, closes)
    if "Units" in df:
        return pyramid_equity(df, closes, account_size, commission_plan, slippage)
    equity, shares, total_costs, orders = float(account_size), 0.0, 0.0, 0
    values = []
    for row in range(len(df)):
        equity *= 1.0 + returns[row]
        if buys[row] or sells[row]:
            if buys[row]:
                shares = equity / closes[row]
            cost = order_costs(shares, closes[row], sell=bool(sells[row]), plan=commission_plan) + slippage * shares
            equity -= cost
            total_costs += cost
            orders += 1
        values.append(equity)
    return pd.Series(values, index=df.index), total_costs, orders


def pyramid_equity(df, fills, account_size, commission_plan="tiered", slippage=0.01):
    """Equity when the position is built in steps (``Units``: share of the planned position after each close).

    The planned position is the equity at the buy, so each step buys a fixed number of dollars at that bar's
    close; the sell sells every share at ``fills`` (the close, or the stop fill). Uninvested cash earns nothing,
    as in the full-position backtest.
    """

    closes = df["Close"].to_numpy(dtype=float)
    units = df["Units"].to_numpy(dtype=float)
    buys, sells = df["Buy_Signal"].to_numpy(dtype=bool), df["Sell_Signal"].to_numpy(dtype=bool)
    cash, shares, planned, held_units = float(account_size), 0.0, 0.0, 0.0
    total_costs, orders, values = 0.0, 0, []
    for row in range(len(df)):
        if sells[row] and shares:
            proceeds = shares * fills[row]
            cost = order_costs(shares, fills[row], sell=True, plan=commission_plan) + slippage * shares
            cash += proceeds - cost
            total_costs += cost
            orders += 1
            shares, held_units = 0.0, 0.0
        if buys[row]:
            planned, held_units = cash, 0.0
        if units[row] > held_units + 1e-12 and planned > 0:
            dollars = min((units[row] - held_units) * planned, cash)
            bought = dollars / closes[row]
            if bought > 0:
                cost = order_costs(bought, closes[row], sell=False, plan=commission_plan) + slippage * bought
                cash -= dollars + cost
                shares += bought
                total_costs += cost
                orders += 1
            held_units = units[row]
        values.append(cash + shares * closes[row])
    return pd.Series(values, index=df.index), total_costs, orders


def run_position_engine(price_df, buy_condition, sell_condition, max_hold=0, stop_pct=0.0, cooldown=0,
                        breakeven_pct=0.0, intraday_stop=False):
    """Generate long-only positions and entry/exit markers.

    ``max_hold`` (bars, 0 = no limit) also sells a position that has been held that long. ``stop_pct`` (0 = off)
    sells at the first close at least that % below the entry close. ``breakeven_pct`` (0 = off): once a bar after
    the entry trades that % above the entry close (its high), the stop moves up to the entry, so from the next bar
    the first close at or below the entry sells. ``cooldown`` bars must pass after a sell before the next buy.
    With ``intraday_stop`` the stops act like resting stop orders instead: a bar whose low reaches the stop sells
    at the stop, or at the open when it gaps below, and ``Exit_Price`` holds that fill.
    """

    positions, buy_markers, sell_markers = [], [], []
    in_trade = False
    entry_row = 0
    exit_row = -10**9
    closes = price_df["Close"].to_numpy(dtype=float)
    # Plain arrays: the parameter search runs this many times, and .iloc per bar is slow.
    highs = price_df["High"].to_numpy(dtype=float) if "High" in price_df else closes
    lows = price_df["Low"].to_numpy(dtype=float) if "Low" in price_df else closes
    opens = price_df["Open"].to_numpy(dtype=float) if "Open" in price_df else closes
    exit_prices = np.full(len(price_df), np.nan)
    buys = np.asarray(buy_condition, dtype=bool)
    sells = np.asarray(sell_condition, dtype=bool)
    at_breakeven = False

    for row_number in range(len(price_df)):
        buy_signal = False
        sell_signal = False
        if (not in_trade and buys[row_number]
                and row_number - exit_row > cooldown):
            in_trade = True
            buy_signal = True
            entry_row = row_number
            at_breakeven = False
        elif in_trade and intraday_stop and (stop_pct or at_breakeven) and lows[row_number] <= max(
                closes[entry_row] * (1 - stop_pct / 100) if stop_pct else 0.0,
                closes[entry_row] if at_breakeven else 0.0):
            level = max(closes[entry_row] * (1 - stop_pct / 100) if stop_pct else 0.0,
                        closes[entry_row] if at_breakeven else 0.0)
            exit_prices[row_number] = min(opens[row_number], level)
            in_trade = False
            sell_signal = True
            exit_row = row_number
        elif in_trade and (sells[row_number]
                           or (max_hold and row_number - entry_row >= max_hold)
                           or (not intraday_stop and stop_pct
                               and closes[row_number] <= closes[entry_row] * (1 - stop_pct / 100))
                           or (not intraday_stop and at_breakeven and closes[row_number] <= closes[entry_row])):
            in_trade = False
            sell_signal = True
            exit_row = row_number
        elif in_trade and breakeven_pct and highs[row_number] >= closes[entry_row] * (1 + breakeven_pct / 100):
            at_breakeven = True

        positions.append(1 if in_trade else 0)
        buy_markers.append(buy_signal)
        sell_markers.append(sell_signal)

    result = price_df.copy()
    result["Raw_Position"] = pd.Series(positions, index=result.index, dtype=int)
    result["Buy_Signal"] = pd.Series(buy_markers, index=result.index, dtype=bool)
    result["Sell_Signal"] = pd.Series(sell_markers, index=result.index, dtype=bool)
    if intraday_stop:
        result["Exit_Price"] = exit_prices
    result["Position"] = result["Raw_Position"].shift(1).fillna(0).astype(int)
    return result


# ============================================================
# Signal analysis: data loaders
# ============================================================

def get_secret(name, default=""):
    """Read a Streamlit secret or environment variable without raising."""

    try:
        value = st.secrets.get(name, "")
    except Exception:
        value = ""
    return value or os.getenv(name, default)


@st.cache_data(ttl=300, show_spinner=False)
def load_intraday_data(symbol, interval="5m", period="10d", start=None, end=None):
    """Download regular-session intraday bars (Yahoo keeps ~60 days of 5m data, ~30 days of 1m data).

    ``start`` and ``end`` (dates as text), when given, replace ``period``.

    The bar that is still forming is dropped, and timestamps are kept in the
    exchange's local time so that 09:30 is the open for US listings.
    """

    try:
        window = dict(start=start, end=end) if start else dict(period=period)
        bars = yf.download(
            symbol,
            **window,
            interval=interval,
            auto_adjust=False,
            prepost=False,
            progress=False,
            threads=False,
        )
        if bars is None or bars.empty:
            return pd.DataFrame()

        bars = bars.copy()
        if isinstance(bars.columns, pd.MultiIndex):
            final_level = bars.columns.get_level_values(-1)
            if symbol in final_level:
                bars = bars.xs(symbol, axis=1, level=-1)
            else:
                bars.columns = bars.columns.get_level_values(0)

        bars.index = pd.to_datetime(bars.index)
        if bars.index.tz is not None:
            bar_length = pd.Timedelta(interval.replace("m", "min"))
            now = pd.Timestamp.now(tz=bars.index.tz)
            bars = bars.loc[bars.index + bar_length <= now]
            bars.index = bars.index.tz_localize(None)

        required_columns = ["Open", "High", "Low", "Close", "Volume"]
        if any(column not in bars.columns for column in required_columns):
            return pd.DataFrame()
        bars = bars[required_columns].dropna(subset=["Close"]).sort_index()
        return bars.loc[~bars.index.duplicated(keep="last")]

    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_fundamental_snapshot(symbol):
    """Yahoo valuation fields; raises when Yahoo returns nothing so failures are not cached."""

    keys = [
        "trailingPE", "forwardPE", "pegRatio", "trailingPegRatio", "earningsGrowth",
        "revenueGrowth", "profitMargins", "priceToBook", "debtToEquity", "sector", "industry", "shortName",
        "nextFiscalYearEnd", "earningsTimestamp", "earningsTimestampStart", "isEarningsDateEstimate",
    ]
    info = yf.Ticker(symbol).info or {}
    snapshot = {key: info.get(key) for key in keys if info.get(key) is not None}
    if not snapshot:
        raise ValueError(f"Yahoo returned no valuation fields for {symbol}")
    return snapshot


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_revenue_estimates(symbol):
    """Yahoo's analyst revenue estimates (rows 0q, +1q, 0y, +1y); raises when empty so failures are not cached."""

    estimates = yf.Ticker(symbol).revenue_estimate
    if estimates is None or estimates.empty:
        raise ValueError(f"Yahoo returned no revenue estimates for {symbol}")
    return estimates


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_earnings_estimates(symbol):
    """Yahoo's analyst EPS estimates (rows 0q, +1q, 0y, +1y; columns avg, growth ...); raises when empty."""

    estimates = yf.Ticker(symbol).earnings_estimate
    if estimates is None or estimates.empty:
        raise ValueError(f"Yahoo returned no earnings estimates for {symbol}")
    return estimates


def load_earnings_estimates(symbol):
    """Analyst EPS estimates from Yahoo, or an empty frame when unavailable."""

    try:
        return fetch_earnings_estimates(symbol)
    except Exception:
        return pd.DataFrame()


def next_year_eps_growth(symbol):
    """Analysts' expected EPS growth for next fiscal year (0.70 = +70%), or None when unavailable."""

    try:
        value = float(fetch_earnings_estimates(symbol).at["+1y", "growth"])
    except Exception:
        return None
    return value if np.isfinite(value) else None


@st.cache_data(ttl=3600, show_spinner=False)
def load_total_return(symbol, start_date_str, end_date_str):
    """Daily close adjusted for splits and dividends (a total-return series), or an empty Series."""

    try:
        data = yf.download(symbol, start=start_date_str,
                           end=(pd.Timestamp(end_date_str) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                           auto_adjust=True, progress=False, threads=False)
        close = data["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = pd.to_numeric(close, errors="coerce").dropna().sort_index()
        close.index = pd.to_datetime(close.index)
        if getattr(close.index, "tz", None) is not None:
            close.index = close.index.tz_localize(None)
        return close.loc[~close.index.duplicated(keep="last")]
    except Exception:
        return pd.Series(dtype=float)


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_price_targets(symbol):
    """Yahoo's analyst 12-month price targets (current, mean, median, high, low); raises when there is no mean."""

    targets = yf.Ticker(symbol).analyst_price_targets or {}
    if not targets.get("mean"):
        raise ValueError(f"Yahoo returned no price targets for {symbol}")
    return dict(targets)


def load_price_targets(symbol):
    """Analyst price targets from Yahoo, or {} when unavailable."""

    for attempt in range(2):  # Yahoo sometimes refuses one call with "Invalid Crumb"
        try:
            return fetch_price_targets(symbol)
        except Exception:
            continue
    return {}


def load_revenue_estimates(symbol):
    """Analyst revenue estimates from Yahoo, or an empty frame when unavailable."""

    try:
        return fetch_revenue_estimates(symbol)
    except Exception:
        return pd.DataFrame()


def load_fundamental_snapshot(symbol):
    """Current valuation fields from Yahoo (forward P/E, PEG, growth ...), or {} when unavailable."""

    try:
        return fetch_fundamental_snapshot(symbol)
    except Exception:
        return {}


def fundamentals_by_release_date(fundamentals_df, earnings_df, fallback_lag_days=45):
    """Re-index quarterly fundamentals by the date they became public.

    Quarters are matched to their earnings announcement; a quarter with no
    matching announcement is assumed public ``fallback_lag_days`` after its
    fiscal quarter end. This keeps historical analysis free of look-ahead.
    """

    if fundamentals_df is None or fundamentals_df.empty:
        return pd.DataFrame()
    aligned = align_fundamentals_to_earnings_dates(fundamentals_df, earnings_df, maximum_days=120)
    unmatched = aligned.index == pd.DatetimeIndex(aligned["Fiscal_Quarter_End"])
    release_dates = aligned.index.where(
        ~unmatched, aligned.index + pd.Timedelta(days=fallback_lag_days)
    )
    aligned.index = pd.DatetimeIndex(release_dates)
    aligned = aligned.drop(columns=["Fiscal_Quarter_End"]).sort_index()
    return aligned.loc[~aligned.index.duplicated(keep="last")]


def drop_in_progress_daily_bar(daily):
    """Exclude today's daily bar while the US session is still open."""

    if daily.empty:
        return daily, False
    now_new_york = pd.Timestamp.now(tz="America/New_York")
    today = now_new_york.normalize().tz_localize(None)
    if daily.index[-1].normalize() == today and now_new_york.hour < 16:
        return daily.iloc[:-1], True
    return daily, False


def resample_weekly(daily):
    """Weekly bars ending Friday."""

    return resample_ohlcv(daily, "W-FRI")


# ============================================================
# Signal analysis: charts and report rendering
# ============================================================

def build_signal_chart(daily, report, bars_to_show=180):
    """Daily candles with S/R zones, breakout markers and the trade plan."""

    view = daily.iloc[-bars_to_show:]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    fig.add_trace(
        go.Candlestick(
            x=view.index, open=view["Open"], high=view["High"], low=view["Low"], close=view["Close"],
            name="Daily", increasing_line_color="seagreen", decreasing_line_color="indianred",
        ),
        row=1, col=1,
    )

    visible_low = view["Low"].min() * 0.9
    visible_high = view["High"].max() * 1.1
    for zones, color, label in [(report.supports, "green", "Support"), (report.resistances, "red", "Resistance")]:
        for zone in zones[:4]:
            if zone.high < visible_low or zone.low > visible_high:
                continue
            fig.add_hrect(
                y0=zone.low, y1=zone.high, fillcolor=color, opacity=0.12, line_width=0,
                annotation_text=f"{label} {zone.low:,.2f}-{zone.high:,.2f}", annotation_position="top left",
                annotation_font_size=10, row=1, col=1,
            )

    signals = report.signals.reindex(view.index) if report.signals is not None else None
    if signals is not None:
        for column, symbol, color, name in [
            ("Signal_Up", "triangle-up", "lime", "Bullish signal (vol. confirmed)"),
            ("Signal_Down", "triangle-down", "red", "Bearish signal (vol. confirmed)"),
        ]:
            mask = signals[column].fillna(False).astype(bool) & signals["Volume_Confirmed"].fillna(False).astype(bool)
            points = view.loc[mask]
            if not points.empty:
                fig.add_trace(
                    go.Scatter(
                        x=points.index, y=points["Close"], mode="markers", name=name,
                        marker=dict(symbol=symbol, size=12, color=color, line=dict(color="black", width=1)),
                    ),
                    row=1, col=1,
                )

    if report.signal:
        fig.add_hline(
            y=report.signal["trigger"], line_dash="dot", line_color="orange",
            annotation_text=f"Trigger {report.signal['trigger']:,.2f}", row=1, col=1,
        )
    if report.plan is not None:
        for value, color, label in [
            (report.plan.entry, "royalblue", "Entry"),
            (report.plan.stop, "red", "Stop"),
            (report.plan.target, "green", "Target"),
        ]:
            fig.add_hline(
                y=value, line_dash="dash", line_color=color,
                annotation_text=f"{label} {value:,.2f}", annotation_position="bottom right", row=1, col=1,
            )

    volume_colors = np.where(view["Close"] >= view["Open"], "seagreen", "indianred")
    fig.add_trace(go.Bar(x=view.index, y=view["Volume"], name="Volume", marker_color=volume_colors, opacity=0.7), row=2, col=1)
    average_volume = daily["Volume"].rolling(50).mean().reindex(view.index)
    fig.add_trace(go.Scatter(x=view.index, y=average_volume, name="50-bar avg volume", line=dict(color="gray", width=1)), row=2, col=1)

    fig.update_xaxes(rangeslider_visible=False, rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_layout(height=680, margin=dict(l=20, r=20, t=30, b=20), hovermode="x unified", showlegend=True)
    return fig


def build_intraday_chart(intraday, trigger_level):
    """5-minute candles for the evaluated session with VWAP and opening range."""

    session = intraday.session_bars
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=session.index, open=session["Open"], high=session["High"], low=session["Low"], close=session["Close"],
            name="5-min", increasing_line_color="seagreen", decreasing_line_color="indianred",
        )
    )
    if "VWAP" in session.columns:
        fig.add_trace(go.Scatter(x=session.index, y=session["VWAP"], name="VWAP", line=dict(color="purple", width=1.5)))
    for value, color, label in [
        (intraday.opening_range_high, "gray", "OR high"),
        (intraday.opening_range_low, "gray", "OR low"),
        (trigger_level, "orange", "Daily trigger"),
    ]:
        if value is not None:
            fig.add_hline(y=value, line_dash="dot", line_color=color, annotation_text=f"{label} {value:,.2f}")
    if intraday.entry_time is not None:
        fig.add_trace(
            go.Scatter(
                x=[intraday.entry_time], y=[intraday.entry_price], mode="markers", name="Entry trigger",
                marker=dict(symbol="star", size=16, color="gold", line=dict(color="black", width=1)),
            )
        )
    fig.update_xaxes(rangeslider_visible=False)
    fig.update_layout(height=420, margin=dict(l=20, r=20, t=30, b=20), hovermode="x unified")
    return fig


def format_metric_value(value):
    if isinstance(value, (int, float, np.floating)) and np.isfinite(value):
        return f"{value:,.3f}" if abs(value) < 10 else f"{value:,.1f}"
    return str(value)


def render_signal_analysis(ticker, end_date, signal_settings, risk_settings):
    """Pattern/trend signal, intraday entry, fundamentals, sizing and report."""

    end_timestamp = pd.Timestamp(end_date).normalize()
    end_str = end_timestamp.strftime("%Y-%m-%d")
    analysis_start = (end_timestamp - pd.DateOffset(years=5)).strftime("%Y-%m-%d")
    fundamentals_start = (end_timestamp - pd.DateOffset(years=7)).strftime("%Y-%m-%d")
    is_live = end_timestamp >= pd.Timestamp(date.today()) - pd.Timedelta(days=5)

    st.info(as_points(
        "**Validation note:** replayed on 52 large US stocks over 2016-2026, the breakout, pullback and reversal "
        "setups did not beat random entry days with the same stops and targets, and the confidence score did not "
        "rank trades better than chance. The moving-average and day-breakout rules were not part of that study. Treat signals as a structured checklist, and use the **Validate** tab on "
        "your own tickers before acting on them."
    ))
    caption(
        "Daily/weekly breakout and trend analysis with volume confirmation, a 5-min/15-min entry "
        "trigger, fundamental confirmation and risk-based sizing. The analysis date is the end of the "
        "date range in the settings; it always uses up to 5 years of daily history."
    )

    with st.spinner(f"Running signal analysis for {ticker} as of {end_str}..."):
        daily = load_data(ticker, analysis_start, end_str, "Daily")
        earnings = load_earnings_data(ticker, fundamentals_start, end_str)
        fundamentals, _, fundamentals_source = load_quarterly_fundamentals(ticker, fundamentals_start, end_str)
        snapshot = load_fundamental_snapshot(ticker) if is_live else None
        bars_5m = load_intraday_data(ticker) if is_live else pd.DataFrame()

    if daily.empty:
        st.error(f"No daily data was returned for {ticker}.")
        return

    dropped_today = False
    if is_live:
        daily, dropped_today = drop_in_progress_daily_bar(daily)
    else:
        st.info(
            "Historical analysis date: intraday entry and the live valuation snapshot (forward P/E, Yahoo PEG) "
            "are skipped to avoid look-ahead bias. Fundamentals use only data reported up to that date."
        )
    if dropped_today:
        caption("Today's daily bar is still forming and was excluded - daily signals use completed bars only.")

    valuation_df, earnings_calculated = build_valuation_data(daily, earnings)
    fundamentals = fundamentals_by_release_date(fundamentals, earnings_calculated)
    report = analyze(
        ticker,
        daily,
        resample_weekly(daily),
        bars_5m=bars_5m,
        valuation_df=valuation_df,
        fundamentals_df=fundamentals,
        snapshot=snapshot,
        settings=signal_settings,
        risk_settings=risk_settings,
    )

    # Headline -------------------------------------------------------------
    if report.action in ("BUY", "SELL"):
        st.success(f"**{report.headline}**")
    elif report.action.endswith("SETUP") or report.action in ("WATCH", "EXIT"):
        st.warning(f"**{report.headline}**")
    elif report.action == "NO TRADE":
        st.error(f"**{report.headline}**")
    else:
        st.info(f"**{report.headline}**")

    trend_lookup = {trend.timeframe: trend for trend in report.trends}
    metric_columns = st.columns(6)
    metric_columns[0].metric("Confidence", "n/a" if report.confidence is None else f"{report.confidence:.0f}/100")
    for column, timeframe in zip(metric_columns[1:3], ["Daily", "Weekly"]):
        trend = trend_lookup.get(timeframe)
        if trend is not None and np.isfinite(trend.score):
            column.metric(f"{timeframe} trend", trend.label, f"{trend.score:+.2f}", delta_color="off")
        else:
            column.metric(f"{timeframe} trend", "n/a")
    if report.plan is not None:
        metric_columns[3].metric("Reward / risk", f"{report.plan.reward_risk:.2f}")
        metric_columns[4].metric(
            "Shares",
            f"{report.plan.shares:,}",
            f"{report.plan.size_multiplier:g}x size" if report.plan.shares > 0 else None,
            delta_color="off",
        )
        metric_columns[5].metric("Dollar risk", f"${report.plan.dollar_risk:,.0f}")

    for warning in report.warnings:
        if warning != report.headline:
            st.warning(warning)

    # Trade plan and reasoning ---------------------------------------------
    if report.plan is not None:
        plan = report.plan
        plan_column, reasons_column = st.columns([1, 1.3])
        exit_only = plan.direction < 0 and not signal_settings.allow_short
        with plan_column:
            st.subheader("Exit guidance" if exit_only else "Trade plan")
        if exit_only:
            invalidation = report.signal["invalidation"] if report.signal else plan.stop
            plan_column.info(as_points(
                f"Bearish signal in long-only mode: no new position. If you hold {ticker}, consider closing or "
                f"reducing it, or raise its stop to about {plan.stop:,.2f}. The signal is invalidated if price "
                f"closes back above {invalidation:,.2f}. The next support zone is near {plan.target:,.2f}."
            ))
        else:
            with plan_column:
                st.table(
                    pd.DataFrame(
                        {
                            "Value": [
                                plan.side, f"{plan.entry:,.2f}", f"{plan.stop:,.2f}", f"{plan.target:,.2f}",
                                f"{plan.risk_per_share:,.2f}", f"{plan.reward_risk:.2f}", f"{plan.shares:,}",
                                f"${plan.position_value:,.0f}", f"${plan.dollar_risk:,.0f}",
                            ],
                            "Basis": [
                                "", plan.notes[0] if plan.notes else "", plan.stop_basis, plan.target_basis,
                                "", "", f"{risk_settings.risk_pct:g}% risk x {plan.size_multiplier:g} (confidence tier)",
                                f"cap {risk_settings.max_position_pct:g}% of equity", "",
                            ],
                        },
                        index=["Side", "Entry", "Stop", "Target", "Risk / share", "Reward / risk", "Shares", "Position value", "Dollar risk"],
                    )
                )
                for note in plan.notes[1:]:
                    caption(note)
        with reasons_column:
            st.subheader("Reasoning")
            st.markdown("**Supporting evidence**")
            st.markdown("\n".join(f"- {reason}" for reason in report.reasons_for) or "- None")
            st.markdown("**Risks and conflicts**")
            risks = report.reasons_against + [warning for warning in report.warnings if warning != report.headline]
            st.markdown("\n".join(f"- {reason}" for reason in risks) or "- None identified")

    show_chart(build_signal_chart(daily, report), width="stretch", config={"displaylogo": False})

    if report.components:
        st.subheader("Confidence breakdown")
        caption(
            "Each component scores from -1 (argues against the trade) to +1 (supports it). "
            "Confidence = 50 + 50 x weighted average; unavailable components are left out and the weights re-normalised. "
            "The weights are a starting point and have not been validated against outcomes yet - treat the score as a "
            "structured checklist, not a probability."
        )
        for component in report.components:
            weight = COMPONENT_WEIGHTS.get(component.name, 0) * 100
            score_text = f"{component.score:+.2f}" if component.available else "n/a"
            with st.expander(f"{component.name} - weight {weight:.0f}% - score {score_text}"):
                st.markdown("\n".join(f"- {detail}" for detail in component.details))
                if component.metrics:
                    st.dataframe(
                        pd.DataFrame(
                            {"Value": [format_metric_value(value) for value in component.metrics.values()]},
                            index=list(component.metrics.keys()),
                        ),
                        width="stretch",
                    )

    if report.intraday is not None and report.intraday.session_bars is not None and not report.intraday.session_bars.empty:
        st.subheader(f"Intraday entry - session {report.intraday.session_date}")
        caption(f"Status: {report.intraday.status}. 15-minute bars are resampled from the 5-minute data.")
        show_chart(
            build_intraday_chart(report.intraday, report.signal["trigger"]),
            width="stretch",
            config={"displaylogo": False},
        )

    if report.history_summary is not None and not report.history_summary.empty:
        st.subheader("Historical edge of this signal on this ticker")
        caption("Past volume-confirmed signals in the same direction, entering at the next bar's open.")
        summary = report.history_summary.copy()
        for column in ["Win rate", "Average return", "Median return", "Base win rate (any day)", "Base average return"]:
            summary[column] = summary[column].map(lambda value: "n/a" if pd.isna(value) else f"{value * 100:.1f}%")
        st.dataframe(summary, hide_index=True, width="stretch")
        if report.history_events is not None and not report.history_events.empty:
            with st.expander(f"{len(report.history_events)} past signals"):
                st.dataframe(report.history_events, hide_index=True, width="stretch")

    if fundamentals is not None and not fundamentals.empty:
        caption(f"Quarterly fundamentals source: {fundamentals_source}.")

    # Report export and notification ----------------------------------------
    st.subheader("Pre-trade report")
    markdown_report = report_to_markdown(report)
    export_columns = st.columns(3)
    export_columns[0].download_button(
        "Download report (Markdown)", markdown_report,
        file_name=f"{ticker}_{end_str}_signal_report.md", mime="text/markdown",
    )
    export_columns[1].download_button(
        "Download report (JSON)", json.dumps(report_to_dict(report), indent=2, default=str),
        file_name=f"{ticker}_{end_str}_signal_report.json", mime="application/json",
    )
    webhook_url = get_secret("ALERT_WEBHOOK_URL")
    if webhook_url:
        if export_columns[2].button("Send notification"):
            ok, message = send_webhook(webhook_url, short_summary(report))
            (st.success if ok else st.error)(f"Notification {'sent' if ok else 'failed'}: {message}")
    else:
        export_columns[2].caption("Add `ALERT_WEBHOOK_URL` (Slack/Discord webhook) to Streamlit secrets to send notifications.")
    with st.expander("Report preview"):
        st.markdown(markdown_report)


# ============================================================
# Validation: walk-forward replay of the signal engine
# ============================================================

DEFAULT_VALIDATION_TICKERS = "AAPL, MSFT, NVDA, AMZN, META, GOOGL, JPM, XOM, KO, COST, UNH, CAT"


@st.cache_data(ttl=21600, show_spinner=False)
def run_ticker_validation(ticker, start_str, end_str, settings_dict, risk_dict, max_hold, include_fundamentals):
    """Walk-forward replay for one ticker. Cached, so re-runs are instant."""

    data_start = (pd.Timestamp(start_str) - pd.DateOffset(years=6)).strftime("%Y-%m-%d")
    data_end = pd.Timestamp(date.today()).strftime("%Y-%m-%d")
    daily = load_data(ticker, data_start, data_end, "Daily")
    if daily.empty:
        return pd.DataFrame(), pd.Series(dtype=float)
    daily, _ = drop_in_progress_daily_bar(daily)

    valuation_df, fundamentals_df = None, None
    if include_fundamentals:
        earnings = load_earnings_data(ticker, data_start, data_end)
        valuation_df, earnings_calculated = build_valuation_data(daily, earnings)
        fundamentals, _, _ = load_quarterly_fundamentals(ticker, data_start, data_end)
        fundamentals_df = fundamentals_by_release_date(fundamentals, earnings_calculated)

    trades = walk_forward(
        ticker,
        daily,
        valuation_df,
        fundamentals_df,
        AnalysisSettings(**settings_dict),
        RiskSettings(**risk_dict),
        start_str,
        end_str,
        ValidationSettings(max_hold=int(max_hold)),
    )
    return trades, base_rates(daily, start_str, end_str, horizon=10)


def format_stats_table(frame):
    """Format R, percentage and count columns for display."""

    formatted = frame.copy()
    percent_columns = ["Win rate", "Average return", "Target hit", "Stopped out", "Time exit"]
    for column in formatted.columns:
        if column in percent_columns:
            formatted[column] = formatted[column].map(lambda v: "" if pd.isna(v) else f"{v * 100:.1f}%")
        elif column in ("Average R", "Median R", "Random-entry avg R", "Edge vs random (R)"):
            formatted[column] = formatted[column].map(lambda v: "" if pd.isna(v) else f"{v:+.2f}R")
        elif column in ("t-stat (avg R)", "t-stat (edge)", "Profit factor", "Avg bars held", "Rank correlation with R", "95% noise band"):
            formatted[column] = formatted[column].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    for column in formatted.columns:
        if formatted[column].dtype.name == "category" or column == "Confidence bucket":
            formatted[column] = formatted[column].astype(str)
    return formatted


def fill_similar_stocks(ticker, key="robustness_tickers", count=9):
    """Button callback: the stock plus up to ``count`` S&P 500 stocks in its sub-industry, into the ``key`` box."""

    peers = sp500_competitors(ticker, count)
    if peers:
        st.session_state[key] = ", ".join([ticker] + peers)
    else:
        st.session_state[key.replace("_tickers", "_peers_error")] = (
            f"No S&P 500 sub-industry found for {ticker}; type the stocks to test instead.")


def yearly_returns(backtest):
    """Return of the backtest's equity in each calendar year (rebased at each year's first bar)."""

    equity = backtest["Equity"].astype(float)
    return equity.groupby(equity.index.year).apply(lambda year: year.iloc[-1] / year.iloc[0] - 1 if len(year) > 1 else np.nan)


def robustness_settings(s, space):
    """The settings to compare: the last Optimization's picks (when it was run on this rule) and the current ones.

    Returns (list of (label, params), the Optimization result or None).
    """

    current = current_param_values(s, space)
    result = st.session_state.get("optimizer_result")
    if result and "weights" in result and json.loads(result["signature"])[4] == s.setup:
        best, stable = pick_settings(result["trials"], space)
        if stable is not None:
            return [("Most stable (plateau)", params_of(stable, space)), ("Best single trial", params_of(best, space)),
                    ("Your current settings", current)], result
    return [("Your current settings", current)], None


def render_robustness(s):
    """Validate tab: run the Optimization's picks and the current settings on other stocks, before and after the
    tuning period's end, and year by year, against buy & hold."""

    space = SEARCH_SPACES.get(s.setup)
    result = st.session_state.get("optimizer_result")
    has_result = bool(result and "weights" in result and json.loads(result["signature"])[4] == s.setup)
    with st.expander("Test optimized settings on other stocks and periods", expanded=has_result):
        if space is None:
            caption("Works on the daily signal rules, not the first-bar day trade.")
            return
        candidates, result = robustness_settings(s, space)
        if result is None:
            st.info("No Optimization result for this rule yet: run one on the Backtest tab (Optimization) to compare "
                    "its picks here. Until then this tests your current settings.")
            tuned_ticker, tune_end, weights, label = s.ticker, None, {"sharpe": 1.0}, "Sharpe ratio"
        else:
            tuned_ticker = ", ".join(result.get("tickers") or [json.loads(result["signature"])[0]])
            tune_end, weights, label = result["tune_end"], result["weights"], result["objective_label"]
        caption(
            f"Runs each set of settings with the Backtest's own engine and costs on every stock below, over the "
            f"Backtest date range ({s.start_date} to {s.end_date}, {s.timeframe.lower()} bars). The picks were tuned on "
            f"**{tuned_ticker}**"
            + (f" up to {tune_end:%Y-%m-%d}" if tune_end is not None else "")
            + ": every other stock, and every date after that, is data the search never saw. Score: "
            f"{label}.")
        st.latex(objective_latex(weights))
        if "robustness_tickers" not in st.session_state:
            st.session_state["robustness_tickers"] = tuned_ticker
        columns = st.columns([3, 1], vertical_alignment="bottom")
        tickers_text = columns[0].text_input("Stocks to test (comma-separated)", key="robustness_tickers")
        columns[1].button("Fill with similar stocks", on_click=fill_similar_stocks, args=(tuned_ticker.split(", ")[0],),
                          key="robustness_fill_btn",
                          help=f"{tuned_ticker.split(', ')[0]} plus up to 9 S&P 500 stocks in its sub-industry, largest by trading.")
        error = st.session_state.pop("robustness_peers_error", None)
        if error:
            st.warning(error)
        run_clicked = st.button("Run test", type="primary", key="robustness_run_btn")

        tickers = list(dict.fromkeys(t.strip().upper() for t in tickers_text.replace(";", ",").split(",") if t.strip()))
        start_str = pd.Timestamp(s.start_date).strftime("%Y-%m-%d")
        end_str = pd.Timestamp(s.end_date).strftime("%Y-%m-%d")
        run_key = json.dumps([tickers, start_str, end_str, s.timeframe, s.setup, candidates, weights, str(tune_end)],
                             default=str)
        if run_clicked and tickers:
            periods = PERIODS_PER_YEAR.get(s.timeframe, 252)
            rows, yearly, failed = [], [], []
            progress = st.progress(0.0)
            for number, ticker in enumerate(tickers):
                progress.progress(number / len(tickers), text=f"Testing {ticker} ({number + 1}/{len(tickers)})...")
                prices = load_data(ticker, start_str, end_str, s.timeframe)
                if prices.empty or len(prices) < 50:
                    failed.append(ticker)
                    continue
                prices = prices[["Open", "High", "Low", "Close", "Volume"]].dropna()
                split = tune_end if tune_end is not None else split_date(prices.index, 0.7)
                windows = {"Tuning": (prices.index[0], split), "Forward": (split + pd.Timedelta(days=1), prices.index[-1])}
                buy_hold = prices[["Close"]].assign(Equity=prices["Close"] / prices["Close"].iloc[0], Buy_Signal=False)
                runs = [(name, rule_backtest(prices, s, params)) for name, params in candidates] + [("Buy & hold", buy_hold)]
                for name, backtest in runs:
                    row = {"Stock": ticker, "Settings": name,
                           "Total gain %": period_metrics(backtest, prices.index[0], prices.index[-1], periods)["return"] * 100}
                    for window, (start, end) in windows.items():
                        metrics = period_metrics(backtest, start, end, periods)
                        row[f"{window} score"] = objective_score(metrics, weights) if metrics["trades"] or name == "Buy & hold" else np.nan
                        row[f"{window} return %"] = metrics["return"] * 100
                        row[f"{window} max DD %"] = -metrics["max_dd_pct"]
                        row[f"{window} trades"] = metrics["trades"] if name != "Buy & hold" else None
                    rows.append(row)
                    yearly.append(yearly_returns(backtest).rename(name).to_frame().assign(Stock=ticker))
            progress.empty()
            st.session_state["robustness_result"] = {
                "key": run_key, "rows": pd.DataFrame(rows), "failed": failed, "tune_end": tune_end,
                "yearly": pd.concat(yearly) if yearly else pd.DataFrame(), "tickers": tickers,
                "tuned_ticker": tuned_ticker}

        stored = st.session_state.get("robustness_result")
        if not stored or stored["key"] != run_key:
            return
        render_robustness_results(stored, [name for name, _ in candidates])


def render_robustness_results(stored, names):
    rows, yearly = stored["rows"], stored["yearly"]
    if stored["failed"]:
        st.warning("No prices for: " + ", ".join(stored["failed"]))
    if rows.empty:
        return
    if "Total gain %" not in rows:  # a result stored before total gain was added
        rows = rows.assign(**{"Total gain %": np.nan})
    by_stock = rows.pivot(index="Stock", columns="Settings", values="Forward score")
    summary = []
    for name in names:
        group = rows.loc[rows["Settings"].eq(name)]
        others = group.loc[~group["Stock"].isin(stored["tuned_ticker"].split(", "))]
        forward = by_stock[name]
        summary.append({
            "Settings": name,
            "Median total gain %": group["Total gain %"].median(),
            "Median tuning score": group["Tuning score"].median(),
            "Median forward score": group["Forward score"].median(),
            "Median forward score, other stocks": others["Forward score"].median(),
            "Forward: beats buy & hold": (forward > by_stock["Buy & hold"]).mean() * 100,
            "Forward: beats current settings": ((forward > by_stock["Your current settings"]).mean() * 100
                                                if name != "Your current settings" else np.nan),
            "Median forward return %": group["Forward return %"].median(),
            "Median forward max DD %": group["Forward max DD %"].median(),
        })
    bh = rows.loc[rows["Settings"].eq("Buy & hold")]
    summary.append({"Settings": "Buy & hold", "Median total gain %": bh["Total gain %"].median(),
                    "Median tuning score": bh["Tuning score"].median(),
                    "Median forward score": bh["Forward score"].median(),
                    "Median forward score, other stocks": bh.loc[~bh["Stock"].isin(stored["tuned_ticker"].split(", ")), "Forward score"].median(),
                    "Median forward return %": bh["Forward return %"].median(),
                    "Median forward max DD %": bh["Forward max DD %"].median()})
    summary = pd.DataFrame(summary)
    st.markdown(f"**Across {rows['Stock'].nunique()} stocks**")
    st.dataframe(summary, hide_index=True, width="stretch", key="robustness_summary_table", column_config={
        **{column: st.column_config.NumberColumn(format="%.2f") for column in summary.columns if "score" in column or "%" in column},
        "Forward: beats buy & hold": st.column_config.NumberColumn(format="%.0f%% of stocks"),
        "Forward: beats current settings": st.column_config.NumberColumn(format="%.0f%% of stocks")})
    caption(
        "Scores are medians across the stocks (the middle stock, so one outlier can't carry it). \"Other stocks\" "
        f"leaves out {stored['tuned_ticker']}, the stock(s) the picks were tuned on. Settings that only work on the stock "
        "they were tuned on, or only before the forward period, did not find a lasting edge.")

    if not yearly.empty:
        st.markdown("**Year by year**")
        columns = st.columns(2)
        shown = columns[0].selectbox("Settings", names, key="robustness_heat_settings")
        baselines = ["Buy & hold"] + [name for name in names if name != shown and name == "Your current settings"]
        baseline = columns[1].selectbox("Compared with", baselines, key="robustness_heat_baseline")
        show_chart(robustness_heatmap(yearly, shown, baseline, stored["tickers"], stored["tune_end"]),
                   width="stretch", key="robustness_heatmap")
        caption(
            f"Each cell is the year's return of {shown.lower()} minus {baseline.lower()}, in percentage points: green "
            "means it did better that year. Rows that stay green across stocks and across the forward years are "
            "what a lasting edge looks like; green only on one stock or only before the dashed line is not.")

    with st.expander("Every stock"):
        st.dataframe(rows, hide_index=True, width="stretch", key="robustness_rows_table", column_config={
            column: st.column_config.NumberColumn(format="%.2f") for column in rows.columns
            if "score" in column or "%" in column})


def robustness_heatmap(yearly, shown, baseline, tickers, tune_end):
    """Stocks x years: the year's return of ``shown`` minus ``baseline``, in percentage points."""

    table = yearly.reset_index(names="Year")
    pivot = {}
    for name in (shown, baseline):
        pivot[name] = table.dropna(subset=[name]).pivot(index="Stock", columns="Year", values=name)
    diff = ((pivot[shown] - pivot[baseline]) * 100).reindex([t for t in tickers if t in pivot[shown].index])
    years = [str(year) for year in diff.columns]
    # Colour scale to the 95th percentile, so one extreme year (a stock that tripled) doesn't wash out the rest.
    limit = float(np.nanpercentile(np.abs(diff.to_numpy()), 95)) if diff.notna().any().any() else 1.0
    limit = limit or 1.0
    text = [[f"{stock} {year}: {value:+.1f} pp" if np.isfinite(value) else f"{stock} {year}: no data"
             for year, value in zip(years, values)] for stock, values in zip(diff.index, diff.to_numpy())]
    fig = go.Figure(go.Heatmap(
        x=years, y=list(diff.index), z=diff.to_numpy(), text=text, hoverinfo="text", colorscale="RdYlGn",
        zmid=0, zmin=-limit, zmax=limit, xgap=1, ygap=1,
        colorbar=dict(title=dict(text="pp", side="right"), thickness=12)))
    if tune_end is not None:
        # Between the last tuning year and the first forward year (the split year itself is mixed).
        position = sum(1 for year in diff.columns if year < tune_end.year) - 0.5 + (tune_end.month - 0.5) / 12
        fig.add_vline(x=position, line_dash="dash", line_color="black",
                      annotation_text="forward →", annotation_position="top right")
    fig.update_layout(height=max(260, 34 * len(diff) + 120), margin=dict(t=60 if MOBILE else 30, b=40, l=60, r=20),
                      xaxis=dict(type="category", tickangle=-45 if MOBILE else 0), yaxis=dict(autorange="reversed"))
    return fig


def render_validation(signal_settings, risk_settings, default_end):
    """Validate tab: does the engine make money, and does confidence mean anything?"""

    caption(
        "Replays the Signal Analysis engine on every past day the selected setup fired, using only data available "
        "on that day, then simulates the trade plan: entry at the next open, exit at the stop or target (stop assumed "
        "first if both are hit in one bar; gaps fill at the open) or after the maximum holding period. Results are "
        "in R - profit divided by the amount risked. Setup, volume, risk and confidence settings come from the "
        "settings. The intraday trigger cannot be replayed (Yahoo keeps ~60 days of 5-minute data), so taken trades "
        "enter at the next open."
    )

    with settings_panel("Validation"):
        tickers_text = st.text_input("Tickers (comma-separated)", DEFAULT_VALIDATION_TICKERS, key="validation_tickers")
        date_columns = st.columns(2)
        test_start = date_columns[0].date_input(
            "Test from", value=(pd.Timestamp(default_end) - pd.DateOffset(years=2)).date(), max_value=date.today(), key="validation_start"
        )
        test_end = date_columns[1].date_input("Test to", value=default_end, max_value=date.today(), key="validation_end")
        max_hold = int(st.number_input("Max holding period (bars)", min_value=3, max_value=120, value=20, step=1,
                                       key="validation_max_hold"))
        include_fundamentals = st.checkbox(
            "Include fundamentals (slower: loads SEC and earnings history for each ticker)", value=True,
            key="validation_fundamentals",
        )
        run_clicked = st.button("Run validation", type="primary", key="validation_run_btn")

    tickers = list(dict.fromkeys(t.strip().upper() for t in tickers_text.replace(";", ",").split(",") if t.strip()))
    settings_dict = dict(signal_settings.__dict__)
    risk_dict = dict(risk_settings.__dict__)
    start_str = pd.Timestamp(test_start).strftime("%Y-%m-%d")
    end_str = pd.Timestamp(test_end).strftime("%Y-%m-%d")
    run_key = json.dumps([tickers, start_str, end_str, settings_dict, risk_dict, max_hold, include_fundamentals], default=str)

    if run_clicked and tickers and test_start < test_end:
        progress = st.progress(0.0)
        frames, bases, failed = [], [], []
        for index, ticker in enumerate(tickers):
            progress.progress(index / len(tickers), text=f"Replaying {ticker} ({index + 1}/{len(tickers)})...")
            try:
                trades, base = run_ticker_validation(
                    ticker, start_str, end_str, settings_dict, risk_dict, max_hold, include_fundamentals
                )
            except Exception as error:
                trades, base = pd.DataFrame(), pd.Series(dtype=float)
                failed.append(f"{ticker} ({type(error).__name__})")
            if trades.empty and base.empty:
                failed.append(ticker)
            if not trades.empty:
                frames.append(trades)
            if not base.empty:
                bases.append(base)
        progress.empty()
        st.session_state["validation_result"] = {
            "key": run_key,
            "trades": pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(),
            "base": pd.concat(bases) if bases else pd.Series(dtype=float),
            "failed": failed,
            "setup": signal_settings.setup,
        }

    result = st.session_state.get("validation_result")
    if result is None:
        st.info("Choose tickers and a test period, then press **Run validation**. Expect roughly 5-15 seconds per ticker.")
        return
    if result["key"] != run_key:
        st.warning("The settings changed since this run - press **Run validation** to refresh.")
    if result["failed"]:
        caption(f"No data for: {', '.join(result['failed'])}")

    trades = result["trades"]
    if trades.empty:
        st.warning("No signals fired for these tickers and dates.")
        return

    summary = summarize(trades)
    taken_stats = summary["taken"]
    message = verdict(taken_stats)
    if message.startswith("Positive"):
        st.success(f"**Trades the engine would take:** {message}")
    elif message.startswith("Negative"):
        st.error(f"**Trades the engine would take:** {message}")
    else:
        st.warning(f"**Trades the engine would take:** {message}")

    metric_columns = st.columns(6)
    metric_columns[0].metric("Signals replayed", f"{len(trades):,}")
    metric_columns[1].metric("Trades taken", f"{taken_stats.get('Trades', 0):,}")
    if taken_stats.get("Trades", 0):
        metric_columns[2].metric("Win rate", f"{taken_stats['Win rate'] * 100:.1f}%")
        metric_columns[3].metric("Average R", f"{taken_stats['Average R']:+.2f}R")
        random_average = taken_stats.get("Random-entry avg R", np.nan)
        metric_columns[4].metric("Random entries", "n/a" if pd.isna(random_average) else f"{random_average:+.2f}R")
        edge, edge_t = taken_stats.get("Edge vs random (R)", np.nan), taken_stats.get("t-stat (edge)", np.nan)
        metric_columns[5].metric(
            "Edge vs random" if pd.isna(edge_t) else f"Edge vs random (t = {edge_t:.1f})",
            "n/a" if pd.isna(edge) else f"{edge:+.2f}R",
        )
    caption(
        "**Random entries** copy each signal's stop and target distances (in ATR) onto random days of the same "
        "ticker and period. Positive R that random entries also earn comes from market drift and the exit rules - "
        "only the **edge vs random** shows whether the signal's timing adds value (|t| >= 2 to trust it)."
    )

    base = result["base"]
    if not base.empty:
        caption(
            f"Benchmark - buying these tickers on *any* day in the window and holding 10 bars: "
            f"{(base > 0).mean() * 100:.1f}% of holds were profitable, average {base.mean() * 100:+.2f}%. "
            f"Taken trades averaged {taken_stats.get('Average return', np.nan) * 100:+.2f}% per trade."
        )

    # Cumulative R: what following every taken signal (1R risk each) would have produced.
    curve = go.Figure()
    taken_trades = trades.loc[trades["Taken"]].dropna(subset=["R"]).sort_values("Exit_Date")
    for label, column, subset, color, dash in [
        ("Trades taken", "R", taken_trades, "seagreen", "solid"),
        ("Random entries, same stops/targets", "Random_R", taken_trades, "darkorange", "dot"),
        ("All signals (incl. WATCH / NO TRADE / EXIT)", "R", trades.dropna(subset=["R"]).sort_values("Exit_Date"), "gray", "solid"),
    ]:
        if column in subset and not subset.empty:
            curve.add_trace(
                go.Scatter(
                    x=subset["Exit_Date"], y=subset[column].fillna(0).cumsum(), name=label, mode="lines",
                    line=dict(color=color, width=2, dash=dash),
                )
            )
    curve.add_hline(y=0, line_dash="dot", line_color="gray")
    curve.update_layout(
        height=380, margin=dict(l=20, r=20, t=40, b=20), title="Cumulative R (each trade risks 1R)",
        yaxis_title="Cumulative R", hovermode="x unified",
    )
    show_chart(curve, width="stretch", config={"displaylogo": False})

    exits = exit_signal_stats(trades, base_forward=base)
    if exits:
        move = exits["Stock 10-bar return after signal"]
        any_day = exits.get("Any-day 10-bar return", np.nan)
        helped = exits.get("Exit helped vs holding")
        st.subheader("Were the bearish (EXIT) signals worth acting on?")
        (st.success if helped else st.warning)(
            f"After {exits['Bearish signals']:,} bearish signals the stock moved {move * 100:+.2f}% over the next "
            f"10 bars (rose {exits['Share of signals followed by a rise'] * 100:.0f}% of the time), versus "
            f"{any_day * 100:+.2f}% after any day. "
            + ("Exiting on them avoided below-average returns." if helped else
               "Exiting on them gave up above-average returns - treat EXIT signals with caution.")
        )

    st.subheader("Does the confidence score mean anything?")
    caption(
        "If confidence works, higher buckets should show a higher average R, and its rank correlation with R should "
        "sit outside the 95% noise band (the range a random score would produce)."
    )
    st.dataframe(format_stats_table(summary["by_confidence"]), hide_index=True, width="stretch")
    st.dataframe(format_stats_table(summary["components"]), hide_index=True, width="stretch")
    with st.expander("Results if only trades at or above a confidence threshold were taken"):
        st.dataframe(format_stats_table(summary["thresholds"]), hide_index=True, width="stretch")

    for title, key in [
        ("By action", "by_action"),
        ("By direction (1 = bullish, -1 = bearish)", "by_direction"),
        ("By year", "by_year"),
        ("By ticker", "by_ticker"),
    ]:
        with st.expander(title):
            st.dataframe(format_stats_table(summary[key]), hide_index=True, width="stretch")

    with st.expander(f"All {len(trades):,} replayed signals"):
        st.dataframe(trades, hide_index=True, width="stretch")
    st.download_button(
        "Download replayed signals (CSV)",
        trades.to_csv(index=False),
        file_name=f"validation_{result['setup']}_{start_str}_{end_str}.csv",
        mime="text/csv",
    )


# ============================================================
# Stock screener: data loaders
# ============================================================

def split_download(data, tickers):
    """Turn a multi-ticker ``yf.download`` frame into {ticker: OHLCV frame}."""

    frames = {}
    if data is None or data.empty:
        return frames
    fields = ["Open", "High", "Low", "Close", "Volume"]
    if not isinstance(data.columns, pd.MultiIndex):
        if len(tickers) == 1:
            frames[tickers[0]] = data
    else:
        level_0 = set(data.columns.get_level_values(0))
        for ticker in tickers:
            try:
                if ticker in level_0:
                    frame = data[ticker]
                else:
                    frame = data.xs(ticker, axis=1, level=1)
            except KeyError:
                continue
            frames[ticker] = frame
    cleaned = {}
    for ticker, frame in frames.items():
        if any(field not in frame.columns for field in fields):
            continue
        frame = frame[fields].copy()
        frame.index = pd.to_datetime(frame.index)
        if getattr(frame.index, "tz", None) is not None:
            frame.index = frame.index.tz_localize(None)
        frame = frame.sort_index()
        frame = frame.loc[~frame.index.duplicated(keep="last")].dropna(subset=["Close"])
        if not frame.empty:
            cleaned[ticker] = frame
    return cleaned


@st.cache_data(ttl=21600, show_spinner=False)
def load_price_chunk(tickers, start_str, end_str):
    """Daily OHLCV for a batch of tickers. Cached for 6 hours."""

    try:
        data = yf.download(
            list(tickers),
            start=start_str,
            end=end_str,
            auto_adjust=False,
            progress=False,
            threads=True,
        )
    except Exception:
        return {}
    return split_download(data, list(tickers))


def load_price_panel(tickers, chunk_size=50, progress=None, days=1100):
    """Daily OHLCV for many tickers (``days`` calendar days, about 3 years by default), downloaded in batches."""

    end = pd.Timestamp(date.today()) + pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=days)
    tickers = list(tickers)
    prices = {}
    for first in range(0, len(tickers), chunk_size):
        chunk = tuple(tickers[first:first + chunk_size])
        prices.update(load_price_chunk(chunk, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")))
        if progress is not None:
            progress(min(1.0, (first + chunk_size) / max(1, len(tickers))))
    return prices


@st.cache_data(ttl=86400, show_spinner=False)
def load_universe_members(market, universe):
    """Members of a screener universe. Cached for a day."""

    try:
        return load_us_index_members(universe), ""
    except Exception as error:
        return pd.DataFrame(columns=["Ticker", "Name", "Sector", "Industry"]), f"{type(error).__name__}: {error}"


# ============================================================
# Stock screener: page
# ============================================================

def price_lines_chart(frame, title, ma_periods=(), bars=TRADING_DAYS_PER_YEAR, height=380):
    """Last ``bars`` closes with SMAs (computed on the full history so they start filled)."""

    view = frame.iloc[-bars:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view.index, y=view["Close"], name="Close", line=dict(color="gray", width=1.4)))
    for color, period in zip(["orange", "royalblue", "purple"], ma_periods):
        moving = frame["Close"].rolling(period, min_periods=period).mean().iloc[-bars:]
        fig.add_trace(go.Scatter(x=moving.index, y=moving, name=f"SMA {period}", line=dict(color=color, width=1.2)))
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified")
    return fig


# Short sector names for the first column of the screener table (narrow on phones).
SHORT_SECTORS = {
    "Communication Services": "Comm.", "Consumer Discretionary": "Cons. disc.",
    "Consumer Staples": "Staples", "Information Technology": "Tech", "Health Care": "Health care",
    "Real Estate": "Real estate",
}
SCREENER_PAGE_SIZE = 10
SCREENER_CHART_BARS = 126  # about 6 months of trading days in view when the chart opens


def screener_candles_figure(frame, ticker, ma_periods=(), bars=SCREENER_CHART_BARS, height=460):
    """Daily OHLC candles over the whole loaded history, with SMAs and volume on a right-hand axis (like the
    Stock Fundamentals price panel). It opens on the last ``bars`` days, with the price scale fitted to
    them; zooming out shows the rest."""

    fig = make_subplots(rows=1, cols=1)
    fig.add_trace(go.Candlestick(x=frame.index, open=frame["Open"], high=frame["High"], low=frame["Low"],
                                 close=frame["Close"], name="OHLC", increasing_line_color=UP_COLOR,
                                 decreasing_line_color=DOWN_COLOR, line=dict(width=1)), row=1, col=1)
    lines = []
    for color, period in zip(["orange", "royalblue", "purple"], ma_periods):
        moving = frame["Close"].rolling(period, min_periods=period).mean()
        if moving.notna().any():
            lines.append(moving)
            fig.add_trace(go.Scatter(x=moving.index, y=moving, name=f"SMA {period}", mode="lines",
                                     line=dict(color=color, width=1.2)), row=1, col=1)
    if "Volume" in frame:
        add_volume_overlay(fig, frame, 1)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="left", x=0))
    # Open on the last ``bars`` days, the price scale fitted to the candles and averages in that window.
    view = frame.iloc[-bars:]
    low = min([float(view["Low"].min())] + [float(line.loc[view.index].min()) for line in lines if line.loc[view.index].notna().any()])
    high = max([float(view["High"].max())] + [float(line.loc[view.index].max()) for line in lines if line.loc[view.index].notna().any()])
    pad = (high - low) * 0.05 or 1.0
    half_day = pd.Timedelta(hours=12)
    # No weekend gaps, and no range slider under the candles.
    fig.update_xaxes(rangeslider_visible=False, rangebreaks=[dict(bounds=["sat", "mon"])],
                     range=[view.index[0] - half_day, view.index[-1] + half_day])
    fig.update_yaxes(tickformat=",.2f", range=[low - pad, high + pad], row=1, col=1)
    return fig


@st.cache_resource(show_spinner=False)
def fundamentals_store():
    """Yahoo quote-summary rows shared across reruns: {ticker: (fetched at, row)}."""

    return {}


def fetch_fundamental_row(ticker):
    """Screener fundamentals for one ticker, or None when Yahoo fails (so the failure is not stored)."""

    try:
        return fundamental_row(yf.Ticker(ticker).info or {})
    except Exception:
        return None


def load_fundamental_table(tickers, progress=None, max_age_hours=12, retry_failed_minutes=15):
    """Fundamentals (market cap, P/E, growth, earnings dates ...) for many tickers, fetched 8 at a time."""

    store = fundamentals_store()
    now = time.time()
    def stale(ticker):
        fetched_at, row = store[ticker]
        return now - fetched_at > (max_age_hours * 3600 if row is not None else retry_failed_minutes * 60)

    missing = [ticker for ticker in tickers if ticker not in store or stale(ticker)]
    if missing:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for done, (ticker, row) in enumerate(zip(missing, pool.map(fetch_fundamental_row, missing)), start=1):
                # Failed lookups are stored too (as None) so every rerun does not refetch them; they retry sooner.
                store[ticker] = (now, row)
                if progress is not None:
                    progress(done / len(missing))
    rows = {ticker: store[ticker][1] for ticker in tickers if ticker in store and store[ticker][1]}
    return pd.DataFrame.from_dict(rows, orient="index")


def index_membership(market, tickers):
    """{ticker: [index names it belongs to]} over the market's built-in universes."""

    membership = {ticker: [] for ticker in tickers}
    for name in SCREENER_MARKETS[market]["universes"]:
        if name == "Custom list":
            continue
        members, _ = load_universe_members(market, name)
        for ticker in set(members["Ticker"]) & set(tickers):
            membership[ticker].append(name)
    return membership


# ============================================================
# Layout: desktop sidebar or mobile menus
# ============================================================

SUPPLY_CHAIN_TAB = "Semicon Supply Chain"
FUNDAMENTALS_TAB = "Stock Fundamentals"
ECONOMY_TAB = "Economic analysis"
JOURNAL_TAB = "Trade Journal"
NEWS_TAB = "News"
MODEL_TAB = "Valuation Model"
TREND_LAB_TAB = "Trend Lab"
FUNDAMENTALS_YEARS = [3, 5, 8, 10]
NEXT_BENCHMARK = "SPY"
TAB_NAMES = [NEWS_TAB, "Stock Screener", ECONOMY_TAB, "Market Analysis", "Industry Analysis", FUNDAMENTALS_TAB, MODEL_TAB,
             SUPPLY_CHAIN_TAB,
             "Backtest", "Portfolio", TREND_LAB_TAB, "Signal Analysis & Trade Plan", "Validate", JOURNAL_TAB]
SIGNAL_TAB = "Signal Analysis & Trade Plan"
MOBILE_AGENT = re.compile(r"Mobi|Android|iPhone|iPad|iPod", re.IGNORECASE)
# Session keys that are actions or display state rather than settings; they are not carried across tab switches.
# A file uploader's value cannot be set; "_draft" keys are unsaved trade notes.
TRANSIENT_KEY_SUFFIXES = ("_btn", "_table", "_chart", "_upload", "_draft")
TRANSIENT_KEYS = {"main_tab", "password_correct", "settings_store"}
VIX_SYMBOL = "^VIX"
MAIN_INDEX_SYMBOLS = list(dict.fromkeys(
    list(SCREENER_MARKETS["US"]["indexes"].values()) + list(INDUSTRY_INDEXES.values()) + [VIX_SYMBOL]))

# Writing a widget's own value back into Session State is how its setting survives a tab switch (see
# keep_settings_across_tabs); Streamlit logs a warning for every such widget that also has a default.
logging.getLogger("streamlit.elements.lib.policies").setLevel(logging.ERROR)


def keep_settings_across_tabs():
    """Only the open tab runs, and Streamlit forgets the value of any widget that did not run.

    Re-storing every keyed setting at the start of each run keeps it, so a tab's settings are still
    there after a visit to another tab.
    """

    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key not in TRANSIENT_KEYS and not key.endswith(TRANSIENT_KEY_SUFFIXES):
            st.session_state[key] = st.session_state[key]


def detect_mobile():
    """Mobile layout on phones and tablets, told apart by the browser's user agent.

    ``layout_mode`` in Session State ("Desktop" or "Mobile") overrides it; the tests use it.

    Streamlit has no device check of its own; the user agent is the signal the server can see.
    """

    mode = st.session_state.get("layout_mode", "Auto")
    if mode != "Auto":
        return mode == "Mobile"
    try:
        agent = st.context.headers.get("User-Agent", "") or ""
    except Exception:
        agent = ""
    return bool(MOBILE_AGENT.search(agent))


MOBILE = False


def settings_panel(title, expanded=True):
    """Where a tab's settings go: the sidebar on desktop, a collapsible menu at the top of the tab on mobile."""

    if MOBILE:
        return st.expander(title, expanded=False)
    return st.sidebar.expander(title, expanded=expanded)


def _copy_widget_value(source, target):
    st.session_state[target] = st.session_state[source]


def slider_with_input(label, min_value, max_value, value, step=1, key=None, help=None, **slider_kwargs):
    """A slider with a number box beside it for typing an exact value; the two stay in sync.

    The slider keeps ``key``, so code that reads ``st.session_state[key]`` is unchanged.
    """

    box_key = f"{key}_input"
    if key not in st.session_state:
        st.session_state[key] = value
    if box_key not in st.session_state:
        st.session_state[box_key] = st.session_state[key]
    # Keep the box beside the slider on phones too, where Streamlit would otherwise stack the columns.
    st.markdown(
        "<style>[class*='st-key-slider-pair-'] [data-testid='stHorizontalBlock'] {flex-wrap: nowrap; gap: 0.75rem}"
        "[class*='st-key-slider-pair-'] [data-testid='stColumn'] {min-width: 0}"
        "[class*='st-key-slider-pair-'] [data-testid='stColumn']:last-child {flex: 0 0 4.5rem}</style>",
        unsafe_allow_html=True,
    )
    with st.container(key=f"slider-pair-{key}"):
        slider_column, box_column = st.columns([3, 1], vertical_alignment="bottom")
    with slider_column:
        result = st.slider(label, min_value, max_value, step=step, key=key, help=help,
                           on_change=_copy_widget_value, args=(key, box_key), **slider_kwargs)
    with box_column:
        st.number_input(f"{label} (type a value)", min_value=min_value, max_value=max_value, step=step, key=box_key,
                        label_visibility="collapsed", on_change=_copy_widget_value, args=(box_key, key))
    return result


def has_date_axis(fig):
    """True when a trace of ``fig`` is drawn against dates (a time chart rather than a scatter or a bar by label)."""

    for trace in fig.data:
        x = getattr(trace, "x", None)
        if x is None or len(x) == 0:
            continue
        first = next((value for value in x if value is not None), None)
        if isinstance(first, (pd.Timestamp, np.datetime64, date)):
            return True
        if isinstance(first, str) and re.match(r"^\d{4}-\d{2}-\d{2}", first):
            return True
    return False


def show_chart(fig, **kwargs):
    """``st.plotly_chart`` that, on mobile, moves the legend under the plot so the plot gets the full width.

    Charts with a unified x hover show the hovered values as labels on their axes (see CHART_AXIS_HOVER_JS).

    Charts zoom and pan along x only, and every y-axis fits the data in view (see analysis.chart_fit and
    CHART_FIT_Y_JS).

    On touch screens a swipe over a chart scrolls the page and two fingers zoom it (see CHART_TOUCH_JS),
    which needs Plotly's scroll zoom; it is only turned on in the mobile layout, so a mouse wheel on
    desktop still scrolls the page.
    """

    # Time charts (one hover line across the panels) get the TradingView-style value labels on the axes; a
    # chart over dates that doesn't pick its own hover gets them too, like Market Analysis.
    if fig.layout.hovermode is None and has_date_axis(fig):
        fig.update_layout(hovermode="x unified")
    if fig.layout.hovermode == "x unified" and fig.layout.meta is None:
        fig.update_layout(meta=dict(axis_hover=True))
    # Zoom the dates only; each y-axis fits the values in view (CHART_FIT_Y_JS).
    fit_y_axes(fig)
    if MOBILE:
        kwargs["config"] = {**kwargs.get("config", {}), "scrollZoom": True}
        compact = dict(font=dict(size=10), entrywidth=0.5, entrywidthmode="fraction")
        legends = [key for key in fig.layout.to_plotly_json() if key.startswith("legend") and key != "legend"]
        if legends:
            # A chart with a legend under each panel keeps them where they are, just smaller.
            for key in ["legend"] + legends:
                fig.layout[key].update(compact)
            fig.update_layout(margin=dict(l=5, r=5))
        else:
            fig.update_layout(
                legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="left", x=0, **compact),
                margin=dict(l=5, r=5),
            )
    st.plotly_chart(fig, **kwargs)


@st.cache_data(ttl=21600, show_spinner=False)
def load_main_indexes():
    """Daily prices (about 5 years) for the main US and industry indexes, loaded when the app starts."""

    return load_price_panel(MAIN_INDEX_SYMBOLS, days=1900)


# ============================================================
# Economic analysis tab
# ============================================================

@st.cache_data(ttl=21600, show_spinner=False)
def _download_asset_closes(symbols):
    end = pd.Timestamp(date.today()) + pd.Timedelta(days=1)
    data = yf.download(list(symbols), start="1950-01-01", end=end.strftime("%Y-%m-%d"), auto_adjust=True,
                       progress=False, threads=True)
    if data is None or data.empty or "Close" not in data.columns.get_level_values(0):
        raise ValueError("no prices returned")  # raised, not returned, so a failure is not cached
    closes = data["Close"]
    if isinstance(closes, pd.Series):
        closes = closes.to_frame(symbols[0])
    closes = closes.reindex(columns=list(symbols))
    closes.index = pd.to_datetime(closes.index)
    if getattr(closes.index, "tz", None) is not None:
        closes.index = closes.index.tz_localize(None)
    return closes.sort_index()


def load_asset_closes(symbols):
    """Dividend-adjusted daily closes since 1950, a column per symbol (empty on failure). Cached for 6 hours."""

    try:
        return _download_asset_closes(symbols)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=43200, show_spinner=False)
def _download_fred(series_id):
    return fred_series(series_id)


def load_fred(series_id):
    """A FRED series and "", or an empty Series and the error. Successes are cached for 12 hours."""

    try:
        return _download_fred(series_id), ""
    except Exception as error:
        return pd.Series(dtype=float), f"{type(error).__name__}: {error}"


def render_economic_analysis():
    """The S&P 500 next to other asset classes, and next to inflation, unemployment and interest rates."""

    with settings_panel("Assets"):
        asset_names = st.multiselect("Assets", list(ASSETS), default=DEFAULT_ASSETS, key="economy_assets",
                                     help="The correlation panel and column need Stock (S&P 500) in the list.")
        asset_history = st.select_slider("Asset history", list(HISTORY_CHOICES), value="10y", key="economy_asset_years",
                                         help="All lines start at 100 on the first day every asset shown has a price, "
                                              "so an asset with a short history (bitcoin from 2014) moves the start.")
        asset_scale = st.radio("Scale", ["Start = 100", "Highest = 100%"], horizontal=True, key="economy_asset_scale",
                               help="Highest = 100% shows each asset as a share of its own highest value in the window, "
                                    "so assets with very different gains fit on one linear axis.")
    with settings_panel("Economy"):
        indicator_names = st.multiselect("Indicators", list(INDICATORS), default=DEFAULT_INDICATORS,
                                         key="economy_indicators",
                                         help="Each gets its own panel, with the S&P 500 on a right-hand log axis.")
        macro_history = st.select_slider("Economy history", list(HISTORY_CHOICES), value="30y", key="economy_macro_years")

    caption(
        "Context, not a timing signal. Over 1992-2026, switching from stocks to Treasuries on inflation, "
        "unemployment, the Fed rate or the yield curve did not beat holding the S&P 500; the better rules mostly "
        "cut the worst fall at a small cost in return. How much to hold elsewhere is mostly a question of how big "
        "a fall you can sit through: the table below shows each asset's volatility, worst fall and correlation."
    )

    st.subheader("Asset classes compared")
    names = [name for name in ASSETS if name in asset_names]
    if not names:
        st.info("Pick at least one asset in the settings.")
    else:
        symbols = tuple(ASSETS[name][0] for name in names)
        with st.spinner("Loading asset prices..."):
            closes = load_asset_closes(symbols)
        missing = [name for name in names
                   if closes.empty or ASSETS[name][0] not in closes or closes[ASSETS[name][0]].dropna().empty]
        if len(missing) == len(names):
            st.warning("No prices were returned. Yahoo Finance may be rate-limiting; try again in a few minutes.")
        elif missing:
            st.warning(f"No prices for {', '.join(missing)}; left out.")
    if names and len(missing) < len(names):
        shown = [name for name in names if name not in missing]
        frame = closes[[ASSETS[name][0] for name in shown]].set_axis(shown, axis=1)
        last_day = frame.dropna(how="all").index[-1]
        rebased, first_day = rebase(frame, window_start(last_day, HISTORY_CHOICES[asset_history]))
        if first_day is None or len(rebased) < 30:
            st.info("Not enough overlapping history to compare these assets.")
        else:
            starts = {name: frame[name].first_valid_index() for name in shown}
            limiter = max(starts, key=starts.get)
            note = (f" ({limiter} has prices only from {starts[limiter]:%b %Y})"
                    if starts[limiter] is not None and starts[limiter] >= first_day - pd.Timedelta(days=7) else "")
            caption(f"Rebased to 100 on {first_day:%d %b %Y}{note}. Stock (S&P 500) is SPY; it, the Treasury ETFs and "
                       "GLD are shown with dividends reinvested. Oil is the Brent front-month futures price, which an oil fund "
                       "does not earn (rolling futures costs money); bitcoin is BTC-USD.")
            show_chart(assets_figure(rebased, gap_px=163 if MOBILE else 108,
                                     scale="peak" if asset_scale == "Highest = 100%" else "start"), width="stretch")
            table = asset_table(rebased)
            formats = {column: "{:+,.0f}" for column in ["Total return %", "Below peak now %", "Worst fall %"]}
            formats |= {"Per year %": "{:+.1f}", "Volatility %/yr": "{:.0f}"}
            formats |= {column: "{:+.2f}" for column in table.columns if column.startswith("Correlation")}
            st.dataframe(table.style.format(formats, na_rep="-"),
                         width="stretch")
            caption("Volatility and correlation use weekly returns. A correlation near 0 or below means the asset "
                       "has tended to move on its own when the S&P 500 moves, which is what makes it a diversifier; it "
                       "changes over time (see the bottom panel), e.g. stocks and Treasuries fell together in 2022.")

    st.subheader("S&P 500 vs the US economy")
    if not indicator_names:
        st.info("Pick at least one indicator in the settings.")
        return
    with st.spinner("Loading FRED data..."):
        values, errors = {}, []
        for name in indicator_names:
            series_id, transform, _, _ = INDICATORS[name]
            raw, error = load_fred(series_id)
            if raw.empty:
                errors.append(f"{name} ({series_id}): {error or 'no data'}")
            else:
                values[name] = indicator_values(raw, transform)
        recession, _ = load_fred(RECESSION_SERIES)
        sp500 = load_asset_closes((SP500_INDEX,))
    if errors:
        st.warning("Could not load from FRED: " + "; ".join(errors))
    if not values:
        return
    sp500 = sp500[SP500_INDEX].dropna() if SP500_INDEX in sp500 else pd.Series(dtype=float)
    last_day = max(series.index[-1] for series in values.values())
    start = window_start(last_day, HISTORY_CHOICES[macro_history])
    fig = macro_figure(values, sp500, recession, start=start, gap_px=138 if MOBILE else 108)
    if fig is None:
        st.info("No data in the chosen window.")
        return
    caption("Monthly data from FRED (St. Louis Fed); the S&P 500 index level (^GSPC, no dividends) on a right-hand "
               "log axis in every panel. Grey bands are NBER US recessions. Where the lines cross depends only on "
               "how each axis is scaled, so a crossing is not a signal.")
    show_chart(fig, width="stretch")
    st.markdown("\n".join(f"- {latest_text(name, series)}" for name, series in values.items()))


# ============================================================
# Market Analysis tab
# ============================================================

# Index -> member list used for its breadth. Indexes without a member list have no breadth.
MARKET_BREADTH_UNIVERSES = {"S&P 500": "S&P 500", "Nasdaq-100": "Nasdaq-100", "Dow Jones": "Dow Jones 30"}


# VIX chart bands: (from, to, colour, label); the labels match vix_level.
VIX_BANDS = [(0, 16, "rgba(46,139,87,0.10)", "Calm"), (16, 20, "rgba(128,128,128,0.08)", "Normal"),
             (20, 30, "rgba(255,165,0,0.12)", "Nervous"), (30, 200, "rgba(205,92,92,0.14)", "Fear")]


def render_vix(frame, vix):
    """VIX tiles and a one-year chart with its 20-day average over calm / normal / nervous / fear bands."""

    st.subheader("Volatility (VIX)")
    if not vix:
        st.info("No VIX data was returned. Yahoo Finance may be rate-limiting; try again in a few minutes.")
        return
    tiles = st.columns(4)
    tiles[0].metric("VIX", f"{vix['Close']:.1f}", None if pd.isna(vix["Change"]) else f"{vix['Change']:+.1f}",
                    delta_color="inverse")
    tiles[1].metric("Level", vix["Level"])
    tiles[2].metric("20-day average", f"{vix['Average']:.1f}")
    tiles[3].metric("Higher than, past year", f"{vix['Percentile']:.0f}% of days")
    view = frame["Close"].dropna().iloc[-TRADING_DAYS_PER_YEAR:]
    average = frame["Close"].rolling(20, min_periods=20).mean().iloc[-TRADING_DAYS_PER_YEAR:]
    fig = go.Figure()
    top = max(35.0, float(view.max()) * 1.05)
    for low, high, color, label in VIX_BANDS:
        if low < top:
            fig.add_hrect(y0=low, y1=min(high, top), fillcolor=color, line_width=0, layer="below",
                          annotation_text=label, annotation_position="top left", annotation_font_size=10)
    fig.add_trace(go.Scatter(x=view.index, y=view, name="VIX", line=dict(color="gray", width=1.4)))
    fig.add_trace(go.Scatter(x=average.index, y=average, name="20-day average", line=dict(color="orange", width=1.2)))
    fig.update_layout(title="VIX, last year", height=340, margin=dict(l=10, r=10, t=40, b=10),
                      hovermode="x unified", yaxis=dict(range=[min(10.0, float(view.min()) * 0.95), top]))
    show_chart(fig, width="stretch")
    caption("VIX is the market's expected S&P 500 swing over the next 30 days, from option prices, as a yearly %. "
               "Divide by 16 for the expected daily move (VIX 16 is about 1% a day). Low VIX usually means calm, "
               "steady markets; high VIX means bigger, choppier swings.")


def render_market_analysis(index_prices):
    """US index trends, market breadth and the market filter. Stores the filter verdict for the screener."""

    indexes = SCREENER_MARKETS["US"]["indexes"]
    with settings_panel("Index"):
        chart_index = st.selectbox(
            "Index", list(indexes), key="market_index",
            help="Drives the index chart and the market breadth below. Breadth needs a member list, so it covers "
                 "S&P 500, Nasdaq-100 and Dow Jones only.",
        )
        universe = MARKET_BREADTH_UNIVERSES.get(chart_index)
        recent_days = int(st.number_input(
            "New-high window (days)", min_value=1, max_value=120, value=20, step=1, key="market_recent_days",
            help="Breadth counts stocks that made a new 52-week high (or low) at least once in this many trading days.",
        ))
        load_clicked = st.button("Load breadth data", type="primary", key="market_load_btn",
                                 help="Downloads every member of the universe; about a minute the first time, then cached.")
    with settings_panel("Moving averages"):
        ma_columns = st.columns(3)
        ma_fast = int(ma_columns[0].number_input("Short", min_value=2, max_value=400, value=20, step=1, key="market_ma_fast"))
        ma_mid = int(ma_columns[1].number_input("Medium", min_value=2, max_value=400, value=50, step=1, key="market_ma_mid"))
        ma_slow = int(ma_columns[2].number_input("Long", min_value=2, max_value=400, value=200, step=1, key="market_ma_slow"))
    ma_periods = tuple(dict.fromkeys([ma_fast, ma_mid, ma_slow]))
    with settings_panel("Market filter", expanded=False):
        gate_index = st.selectbox("Index", list(indexes), key="market_gate_index")
        use_index_ma = st.checkbox(f"Index close above its SMA {ma_slow}", value=True, key="market_gate_close")
        use_index_order = st.checkbox(f"Index SMA {ma_mid} above SMA {ma_slow}", value=False, key="market_gate_order")
        use_breadth = st.checkbox(f"Minimum % of stocks above SMA {ma_slow}", value=True, key="market_gate_breadth")
        breadth_threshold = st.number_input("% above", 0.0, 100.0, 50.0, 5.0, key="market_gate_breadth_pct", disabled=not use_breadth)
        use_highs = st.checkbox(f"Minimum % of stocks with a new 52w high in the last {recent_days} days", value=False, key="market_gate_highs")
        highs_threshold = st.number_input("% with new highs", 0.0, 100.0, 5.0, 1.0, key="market_gate_highs_pct", disabled=not use_highs)
        use_vix = st.checkbox("VIX below a level", value=False, key="market_gate_vix",
                              help="Passes while the latest VIX close is below this level. Calm markets are usually below 16-20.")
        vix_threshold = st.number_input("VIX below", 5.0, 80.0, 20.0, 1.0, key="market_gate_vix_level", disabled=not use_vix)

    caption(
        "The US market as a whole: index trends (loaded when the app starts) and the breadth of an index's members "
        "(share above their moving averages, share making new 52-week highs or lows). The market filter can gate "
        "the Stock Screener."
    )
    st.subheader("US indexes")
    index_rows = {}
    for name, symbol in indexes.items():
        if symbol in index_prices:
            row = stock_snapshot(index_prices[symbol], ma_periods=ma_periods, recent_days=recent_days)
            row["Trend"] = index_trend(index_prices[symbol], ma_mid, ma_slow)
            index_rows[name] = row
    if index_rows:
        index_table = pd.DataFrame.from_dict(index_rows, orient="index")
        index_columns = ["Trend", "Close", "Change %"] + [f"Close vs SMA {p} %" for p in ma_periods] + [
            "% from 52w high", "Return 1m %", "Return 3m %", "Return YTD %"]
        st.dataframe(index_table[index_columns].style.format(precision=2), width="stretch")
        if chart_index in index_rows:
            show_chart(price_lines_chart(index_prices[indexes[chart_index]], chart_index, ma_periods), width="stretch")
    else:
        st.warning("No index data was returned. Yahoo Finance may be rate-limiting; try again in a few minutes.")

    vix = vix_summary(index_prices[VIX_SYMBOL]) if VIX_SYMBOL in index_prices else {}
    render_vix(index_prices.get(VIX_SYMBOL), vix)

    # Prices are kept per universe, so switching index shows that index's breadth. Once any breadth
    # has been loaded this session, picking another index downloads its members without the button.
    loaded_universes = st.session_state.setdefault("market_data", {})
    breadth_latest = pd.Series(dtype=float)
    st.subheader(f"Market breadth: {chart_index}")
    members, members_error = (pd.DataFrame(), "") if universe is None else load_universe_members("US", universe)
    tickers = [] if members.empty else members["Ticker"].tolist()
    data_key = json.dumps([universe, tickers])
    loaded = loaded_universes.get(data_key)
    if tickers and (load_clicked or (loaded is None and loaded_universes)):
        progress = st.progress(0.0, text=f"Downloading {chart_index} prices...")
        prices = load_price_panel(tickers, progress=lambda value: progress.progress(value, text=f"Downloading {chart_index} prices..."))
        progress.empty()
        loaded = loaded_universes[data_key] = {"prices": prices}

    if universe is None:
        st.info(f"No member list for {chart_index}, so no breadth. Pick S&P 500, Nasdaq-100 or Dow Jones.")
    elif members.empty:
        st.error(f"Could not load the members of {universe}. {members_error}")
    elif loaded is None:
        st.info(f"Press **Load breadth data** in the settings to download the {len(tickers)} members of {universe}.")
    elif not loaded["prices"]:
        st.error("No price data was returned. Yahoo Finance may be rate-limiting; try again in a few minutes.")
    else:
        breadth = breadth_history(loaded["prices"], ma_periods=(ma_mid, ma_slow), recent_days=recent_days)
        if not breadth.empty:
            breadth_latest = breadth.dropna(how="all").iloc[-1]
            caption(f"{int(breadth_latest['Stocks'])} stocks with price data.")
            tiles = st.columns(4)
            tiles[0].metric(f"Above SMA {ma_mid}", f"{breadth_latest[f'% above SMA {ma_mid}']:.0f}%")
            tiles[1].metric(f"Above SMA {ma_slow}", f"{breadth_latest[f'% above SMA {ma_slow}']:.0f}%")
            tiles[2].metric(f"New 52w high, last {recent_days}d", f"{breadth_latest[f'% new 52w high in last {recent_days}d']:.1f}%")
            tiles[3].metric(f"New 52w low, last {recent_days}d", f"{breadth_latest[f'% new 52w low in last {recent_days}d']:.1f}%")
            recent_breadth = breadth.iloc[-TRADING_DAYS_PER_YEAR:]
            fig = go.Figure()
            for column, color in [
                (f"% above SMA {ma_mid}", "royalblue"), (f"% above SMA {ma_slow}", "purple"),
                (f"% new 52w high in last {recent_days}d", "seagreen"), (f"% new 52w low in last {recent_days}d", "indianred"),
            ]:
                fig.add_trace(go.Scatter(x=recent_breadth.index, y=recent_breadth[column], name=column, line=dict(color=color, width=1.4)))
            fig.update_layout(title="Market breadth (% of stocks)", height=340, margin=dict(l=10, r=10, t=40, b=10),
                              hovermode="x unified", yaxis=dict(range=[0, 100]))
            show_chart(fig, width="stretch")

    market_rules = {"index": gate_index}
    if use_index_ma:
        market_rules["index_ma"] = ma_slow
    if use_index_order:
        market_rules["index_ma_order"] = (ma_mid, ma_slow)
    if use_breadth:
        market_rules["min_pct_above_ma"] = (ma_slow, float(breadth_threshold))
    if use_highs:
        market_rules["min_pct_new_highs"] = (f"% new 52w high in last {recent_days}d", float(highs_threshold))
    if use_vix:
        market_rules["max_vix"] = (float(vix_threshold), vix.get("Close"))
    market_ok, market_checks = market_gate(index_rows, breadth_latest, market_rules)
    check_lines = "\n".join(
        f"- {'✅' if ok else ('⚠️ no data:' if ok is None else '❌')} {text}" for text, ok in market_checks
    )
    (st.success if market_ok else st.error)(f"**Market filter: {'PASS' if market_ok else 'FAIL'}**\n\n{check_lines}")
    st.session_state["market_filter_ok"] = market_ok


# ============================================================
# Industry Analysis tab
# ============================================================

INDUSTRY_PERIODS = ["1M", "3M", "6M", "YTD", "1Y", "2Y", "3Y", "5Y"]
# The industry list (chosen indexes and the ones the user added) is kept in a browser cookie, so it is
# still there on the next visit. Streamlit reads cookies when a session starts; the page writes them.
INDUSTRY_COOKIE = "industry_indexes"
INDUSTRY_MIN_BARS = 20  # days of history an added index needs to be worth a line on the chart


def industry_list_from_cookie():
    """(chosen labels, added indexes as {label: symbol}) as saved in the browser, else the defaults."""

    try:
        saved = json.loads(unquote(st.context.cookies.get(INDUSTRY_COOKIE) or "")) or {}
        added = {str(label): str(symbol) for label, symbol in dict(saved.get("added", {})).items()}
        chosen = [str(label) for label in saved["chosen"] if label in INDUSTRY_INDEXES or label in added]
        return chosen, {label: symbol for label, symbol in added.items() if label in chosen}
    except Exception:
        return list(DEFAULT_INDUSTRIES), {}


def save_industry_list(chosen, added):
    """Write the industry list to the browser cookie (for a year) when it differs from what is saved."""

    value = json.dumps({"chosen": chosen, "added": {label: added[label] for label in chosen if label in added}})
    if st.session_state.get("industry_saved") == value:
        return
    st.session_state["industry_saved"] = value
    components.html(
        "<script>window.parent.document.cookie = %s + '=' + encodeURIComponent(%s)"
        " + '; path=/; max-age=31536000; SameSite=Lax';</script>" % (json.dumps(INDUSTRY_COOKIE), json.dumps(value)),
        height=0,
    )


def add_industry_index():
    """Add the typed symbol (and optional name) to the industry list; a built-in index is just chosen."""

    symbol = normalize_ticker(st.session_state.get("industry_add_symbol", ""))
    name = st.session_state.get("industry_add_name", "").strip()
    st.session_state["industry_add_symbol"] = st.session_state["industry_add_name"] = ""
    if not symbol:
        return
    history = load_price_panel([symbol], days=60).get(symbol)
    if history is None or len(history) < INDUSTRY_MIN_BARS:
        st.session_state["industry_add_error"] = (
            f"Yahoo has no daily price history for {symbol}, so it can't be charted. Check the symbol, or add an ETF "
            "that tracks the index instead (some indexes, such as ^SPACE, only have today's quote on Yahoo)."
        )
        return
    builtin = next((label for label, known in INDUSTRY_INDEXES.items() if known == symbol), None)
    label = builtin or (f"{name} ({symbol})" if name else symbol)
    if not builtin:
        st.session_state["industry_added"][label] = symbol
    if label not in st.session_state["industry_indexes"]:
        st.session_state["industry_indexes"] = st.session_state["industry_indexes"] + [label]


# Yahoo lists holdings for funds, not indexes: the ETF that tracks each index stands in for it.
INDEX_FUNDS = {"^GSPC": "SPY", "^SOX": "SOXX", "^BKX": "KBWB", "^NBI": "IBB", "^DJT": "IYT", "^HUI": "GDX",
               "^IXIC": "QQQ", "^NDX": "QQQ", "^DJI": "DIA", "^RUT": "IWM"}
NO_LEADERS = "None"


@st.cache_data(ttl=86400, show_spinner=False)
def _yahoo_industry_leaders(symbol, count):
    fund = INDEX_FUNDS.get(symbol, symbol)
    try:
        holdings = yf.Ticker(fund).funds_data.top_holdings
    except Exception:
        holdings = None
    if holdings is not None and not holdings.empty:
        return [normalize_ticker(ticker) for ticker in holdings.index if str(ticker).strip()][:count]
    industry = (yf.Ticker(symbol).info or {}).get("industryKey")
    if industry:
        peers = [normalize_ticker(ticker) for ticker in yf.Industry(industry).top_companies.index]
        return [symbol] + [ticker for ticker in peers if ticker and ticker != symbol][:count - 1]
    raise LookupError(symbol)  # raised, not returned, so a Yahoo hiccup is not cached


def sp500_competitors(symbol, count):
    """The S&P 500 members in the stock's GICS sub-industry that trade the most dollars a day (a stand-in for size)."""

    members, _ = load_universe_members("US", "S&P 500")
    row = members[members["Ticker"].map(normalize_ticker) == symbol]
    if row.empty or not str(row["Industry"].iloc[0]).strip():
        return []
    peers = [normalize_ticker(ticker) for ticker in members.loc[members["Industry"] == row["Industry"].iloc[0], "Ticker"]]
    peers = [ticker for ticker in peers if ticker != symbol]
    dollar_volume = {ticker: (frame["Close"] * frame["Volume"]).tail(60).mean()
                     for ticker, frame in load_price_panel(peers, days=100).items() if not frame.empty}
    return sorted(dollar_volume, key=dollar_volume.get, reverse=True)[:count]


@st.cache_data(ttl=86400, show_spinner=False)
def _yahoo_industry_peers(symbol, count):
    """Companies in the stock's Yahoo industry, closest in size first, and the industry's name."""

    info = yf.Ticker(symbol).info or {}
    industry = info.get("industryKey")
    if not industry:
        raise LookupError(symbol)  # raised, not returned, so a Yahoo hiccup is not cached
    companies = yf.Industry(industry).top_companies
    if companies is None or companies.empty or "market weight" not in companies:
        raise LookupError(symbol)
    weights = pd.Series(companies["market weight"].values,
                        index=[normalize_ticker(ticker) for ticker in companies.index], dtype=float)
    target = target_weight(weights, symbol)
    if target is None and info.get("marketCap"):
        # Scale the stock's market cap by the largest listed company's cap and weight (one more quote).
        largest = weights.idxmax()
        largest_cap = (yf.Ticker(largest).info or {}).get("marketCap")
        target = target_weight(weights, symbol, info["marketCap"], (largest, largest_cap))
    return rank_by_size(weights, target, count, exclude=[symbol]), info.get("industry") or industry


def sp500_sub_industry(symbol):
    """The stock's GICS sub-industry when it is an S&P 500 member, else ""."""

    members, _ = load_universe_members("US", "S&P 500")
    row = members[members["Ticker"].map(normalize_ticker) == symbol]
    return str(row["Industry"].iloc[0]).strip() if not row.empty else ""


def find_peers(symbol, count=5):
    """Peers for the P/E anchor and where they came from (see analysis.peers): the S&P 500 sub-industry
    first, topped up from the Yahoo industry by closeness in size. ([], "") when neither answers."""

    symbol = normalize_ticker(symbol)
    groups, sources = [], []
    try:
        sub_industry = sp500_sub_industry(symbol)
        competitors = sp500_competitors(symbol, count) if sub_industry else []
    except Exception:
        sub_industry, competitors = "", []
    if competitors:
        groups.append(competitors)
        sources.append(f"S&P 500 sub-industry \"{sub_industry}\", most traded first")
    if len(merge_peers(groups, symbol, count)) < count:
        try:
            ranked, industry = _yahoo_industry_peers(symbol, count + len(competitors))
        except Exception:
            ranked, industry = [], ""
        if ranked:
            groups.append(ranked)
            sources.append(f"Yahoo industry \"{industry}\", closest in size first")
    return merge_peers(groups, symbol, count), "; ".join(sources)


def fill_model_peers(ticker=None):
    """Find the peers of the model's ticker and put them in the peers box (the user can still edit them)."""

    ticker = (ticker if ticker is not None else st.session_state.get("model_ticker", "")).strip().upper()
    peers, source = find_peers(ticker) if ticker else ([], "")
    st.session_state["model_peers"] = ", ".join(peers)
    st.session_state["model_peers_found"] = (st.session_state["model_peers"], source)


def industry_leaders(symbol, count=3):
    """The leading companies for one line of the industry chart.

    For an ETF (or the ETF that tracks an index) its largest holdings; for a stock, the stock and the largest
    companies in its industry. Yahoo answers first; without it, a built-in list for the built-in industries, and
    the stock's S&P 500 sub-industry for a stock. Empty when none of these has an answer.
    """

    try:
        return _yahoo_industry_leaders(symbol, count)
    except Exception:
        pass
    if symbol in INDUSTRY_TOP_HOLDINGS:
        return INDUSTRY_TOP_HOLDINGS[symbol][:count]
    competitors = sp500_competitors(symbol, count - 1)
    return [symbol] + competitors if competitors else []


def fill_industry_leaders():
    label = st.session_state.get("industry_leaders_of", NO_LEADERS)
    if label == NO_LEADERS:
        return
    symbol = INDUSTRY_INDEXES.get(label) or st.session_state.get("industry_added", {}).get(label, label)
    leaders = industry_leaders(symbol)
    if leaders:
        st.session_state["industry_leaders"] = ", ".join(leaders)
    else:
        st.session_state["industry_leaders_error"] = (
            f"Yahoo has no holdings or industry for {label}; type the tickers to compare in the settings.")


def reset_industry_list():
    st.session_state["industry_indexes"] = list(DEFAULT_INDUSTRIES)
    st.session_state["industry_added"] = {}


def render_industry_analysis(index_prices):
    """Overlay the main index of each chosen industry, plus an optional look at an industry's leading companies."""

    if "industry_indexes" not in st.session_state or "industry_added" not in st.session_state:
        st.session_state["industry_indexes"], st.session_state["industry_added"] = industry_list_from_cookie()
    added = st.session_state["industry_added"]
    with settings_panel("Industries"):
        chosen = st.multiselect(
            "Industry indexes", list(INDUSTRY_INDEXES) + [label for label in added if label not in INDUSTRY_INDEXES],
            key="industry_indexes",
            help="Tap × on an index to remove it, or pick one from the list. Your list is remembered on this device.",
        )
        st.text_input("Add an index: Yahoo symbol", key="industry_add_symbol", placeholder="e.g. SMH, ^RUT, ^N225")
        st.text_input("Name (optional)", key="industry_add_name", placeholder="e.g. Semiconductor ETF")
        add_column, reset_column = st.columns(2)
        add_column.button("Add index", key="industry_add_btn", on_click=add_industry_index)
        reset_column.button("Reset list", key="industry_reset_btn", on_click=reset_industry_list)
        if st.session_state.get("industry_add_error"):
            st.warning(st.session_state.pop("industry_add_error"))
        save_industry_list(chosen, added)
    with settings_panel("Chart"):
        period = st.select_slider("Period", INDUSTRY_PERIODS, value="1Y", key="industry_period")
        normalize = st.toggle("Normalize (start = 100)", value=True, key="industry_normalize")
        log_scale = st.checkbox("Log scale", value=False, key="industry_log")
    with settings_panel("Leading companies", expanded=False):
        if st.session_state.get("industry_leaders_of", NO_LEADERS) not in chosen:
            st.session_state["industry_leaders_of"] = NO_LEADERS
        leaders_of = st.selectbox(
            "Compare the leading companies of", [NO_LEADERS] + chosen, key="industry_leaders_of",
            on_change=fill_industry_leaders,
            help="Picks the top 3 holdings of an index or ETF, or a stock and its 2 largest competitors. "
            "You can change the tickers below.",
        )
        leaders_on = leaders_of != NO_LEADERS
        leaders_text = st.text_input("Industry leaders (up to 5 tickers)", value="NVDA, AMD, AVGO, TSM, INTC",
                                     key="industry_leaders", disabled=not leaders_on)
        if st.session_state.get("industry_leaders_error"):
            st.warning(st.session_state.pop("industry_leaders_error"))
        leaders_metric = st.radio("Quarterly chart", ["Revenue", "Net_Income"], horizontal=True, key="industry_fund_metric",
                                  format_func=lambda value: value.replace("_", " "), disabled=not leaders_on)

    caption(
        "Compare industries through their main index (or the ETF that tracks it, where Yahoo has no index history). "
        "With **Normalize** on, every line starts at 100 so moves are comparable."
    )
    symbols = {label: INDUSTRY_INDEXES.get(label) or added[label] for label in chosen}
    if not symbols:
        st.info("Pick at least one industry index in the settings.")
    else:
        raw_prices = {symbol: index_prices[symbol] for symbol in symbols.values() if symbol in index_prices}
        to_fetch = [symbol for symbol in dict.fromkeys(symbols.values()) if symbol not in raw_prices]
        if to_fetch:
            with st.spinner("Loading prices..."):
                raw_prices.update(load_price_panel(to_fetch, days=1900))
        prices = {label: raw_prices[symbol] for label, symbol in symbols.items()
                  if symbol in raw_prices and len(raw_prices[symbol]) >= INDUSTRY_MIN_BARS}
        missing = [label for label in symbols if label not in prices]
        if missing:
            st.warning(f"Not charted, because Yahoo has no daily price history for: {', '.join(missing)}. "
                       "Remove it and add an ETF that tracks the index instead.")
        if prices:
            last_date = max(frame.index[-1] for frame in prices.values())
            start = period_start(last_date, period)
            overlay = overlay_frame(prices, start=start, normalize=normalize)
            fig = go.Figure()
            for label in overlay.columns:
                benchmark = symbols[label] == "^GSPC"
                fig.add_trace(go.Scatter(x=overlay.index, y=overlay[label], name=label,
                                         line=dict(width=2.2 if benchmark else 1.5, dash="dash" if benchmark else None)))
            if normalize:
                fig.add_hline(y=100, line=dict(color="gray", width=1, dash="dot"))
            fig.update_layout(
                title=f"Industry indexes, {period} ({'rebased to 100' if normalize else 'price'})", height=460,
                margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
                yaxis=dict(type="log" if log_scale else "linear"),
            )
            show_chart(fig, width="stretch")

            table = snapshot_table(prices, ma_periods=(50, 200))
            raw_overlay = overlay_frame(prices, start=start, normalize=True)
            period_column = f"Return {period} %"
            table[period_column] = (raw_overlay.ffill().iloc[-1] - 100).reindex(table.index)
            table.insert(0, "Trend", [index_trend(prices[label]) for label in table.index])
            table.insert(1, "Symbol", [symbols[label] for label in table.index])
            columns = ["Trend", "Symbol", "Close", "Change %", period_column, "Return 1m %", "Return 3m %", "Return YTD %",
                       "Return 1y %", "% from 52w high", "Close vs SMA 50 %", "Close vs SMA 200 %"]
            columns = [column for column in dict.fromkeys(columns)
                       if column == period_column or column.lower() != period_column.lower()]
            table.index.name = "Industry"
            st.dataframe(table.sort_values(period_column, ascending=False)[columns].style.format(precision=2), width="stretch")
            caption("Trend: Uptrend when the close is above its 50-day SMA and that is above the 200-day SMA; "
                       "Downtrend when both are reversed; otherwise Mixed.")

    if leaders_on:
        st.subheader(f"Leading companies: {leaders_of}")
        render_industry_leaders(leaders_text, leaders_metric)


def render_industry_leaders(leaders_text, metric):
    leaders = parse_ticker_list(leaders_text)
    if len(leaders) > 5:
        st.warning(f"Only the first 5 of {len(leaders)} tickers are compared.")
        leaders = leaders[:5]
    if not leaders:
        st.info("Type up to 5 tickers in the settings.")
        return
    ma_periods = (20, 50, 200)
    leader_prices = load_price_panel(leaders)
    leader_table = snapshot_table(leader_prices, ma_periods=ma_periods)
    if leader_table.empty:
        st.warning("No price data for these tickers.")
        return
    leader_columns = ["Close", "Prev close", "Change %"] + [f"SMA {p}" for p in ma_periods] + [
        f"Close vs SMA {p} %" for p in ma_periods] + ["Volume / avg", "% from 52w high", "Return 1m %", "Return 3m %", "Return 6m %"]
    st.dataframe(leader_table[leader_columns].style.format(precision=2), width="stretch")

    rebased = overlay_frame(leader_prices, start=period_start(max(f.index[-1] for f in leader_prices.values()), "1Y"))
    fig = go.Figure([go.Scatter(x=rebased.index, y=rebased[column], name=column) for column in rebased.columns])
    fig.update_layout(title="Price over the last year (rebased to 100)", height=340,
                      margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified")
    show_chart(fig, width="stretch")

    fundamentals_start = (pd.Timestamp(date.today()) - pd.DateOffset(years=4)).strftime("%Y-%m-%d")
    today_str = pd.Timestamp(date.today()).strftime("%Y-%m-%d")
    fundamental_rows, quarterly = {}, {}
    with st.spinner("Loading quarterly fundamentals..."):
        for ticker in leader_table.index:
            fundamentals, _, _ = load_quarterly_fundamentals(ticker, fundamentals_start, today_str)
            trend = fundamental_trend(fundamentals)
            if trend:
                fundamental_rows[ticker] = trend
                quarterly[ticker] = fundamentals
    if fundamental_rows:
        fundamental_table = pd.DataFrame.from_dict(fundamental_rows, orient="index")
        for column in fundamental_table.columns:
            if column.endswith("(last Q)") or column.endswith("TTM"):
                fundamental_table[column] = fundamental_table[column] / 1e6
        fundamental_table = fundamental_table.rename(columns=lambda c: f"{c} ($M)" if c.endswith("(last Q)") or c.endswith("TTM") else c)
        st.dataframe(fundamental_table.style.format(precision=1), width="stretch")
        caption("Amounts in millions of the reporting currency. YoY compares with the same quarter a year earlier.")
        fig = go.Figure()
        for ticker, frame in quarterly.items():
            if metric in frame:
                series = frame[metric].dropna().iloc[-8:] / 1e6
                fig.add_trace(go.Bar(x=series.index, y=series, name=ticker))
        fig.update_layout(title=f"{metric.replace('_', ' ')} by quarter (millions)", barmode="group", height=340,
                          margin=dict(l=10, r=10, t=40, b=10))
        show_chart(fig, width="stretch")
    else:
        caption("No quarterly fundamentals were available for these tickers.")

    health = leaders_health(leader_table, (50, 200))
    health_columns = st.columns(4)
    health_columns[0].metric("Leaders above SMA 50", f"{health.get('Above SMA 50', 0)} / {health['Leaders']}")
    health_columns[1].metric("Leaders above SMA 200", f"{health.get('Above SMA 200', 0)} / {health['Leaders']}")
    health_columns[2].metric("Avg % from 52w high", f"{health.get('Avg % from 52w high', float('nan')):.1f}%")
    health_columns[3].metric("Avg 3-month return", f"{health.get('Avg 3m return %', float('nan')):.1f}%")


# ============================================================
# Semicon Supply Chain tab
# ============================================================

NO_FOCUS = "(none)"


def supply_graph_key():
    return f"supply_graph_{st.session_state.get('supply_graph_round', 0)}_chart"


def focus_from_graph():
    """A tap or click on a company node in the supply-chain graph makes it the focused company.

    Every click also gives the chart a new key, so the next run draws it fresh instead of keeping Plotly's own
    selection, which would grey out every other point and hide the highlighted chain.
    """

    event = st.session_state.get(supply_graph_key())
    st.session_state["supply_graph_round"] = st.session_state.get("supply_graph_round", 0) + 1
    points = event.selection.points if event and event.selection else []
    for point in points:
        customdata = point.get("customdata")
        if customdata and customdata[0] in SUPPLY_COMPANIES:
            st.session_state["supply_focus"] = customdata[0]
            return


def wrap_text(text, width=48):
    words, lines, line = text.split(), [], ""
    for word in words:
        if line and len(line) + len(word) + 1 > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return "<br>".join(lines + [line])


def node_colors(values, metric):
    """Color range for the node metric: symmetric around 0 for returns, from the lowest value to 0 for % from the high."""

    finite = values[np.isfinite(values)]
    if metric == "% from 52w high":
        return dict(cmin=min(-1.0, float(finite.min())) if finite.size else -30.0, cmax=0.0)
    bound = max(1.0, float(np.nanpercentile(np.abs(finite), 90))) if finite.size else 20.0
    return dict(cmin=-bound, cmax=bound)


def supply_chain_figure(chain, table, metric, focus, highlight):
    positions = node_positions(chain)
    linked = linked_tickers(chain, focus) if focus and highlight else set(positions)
    fig = go.Figure()

    for active in (False, True):
        xs, ys = [], []
        for source, target, _ in SUPPLY_CHAINS[chain]["edges"]:
            if (source in linked and target in linked) == active:
                xs += [positions[source][0], positions[target][0], None]
                ys += [positions[source][1], positions[target][1], None]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
            line=dict(width=1.6 if active and focus else 1.0,
                      color="rgba(65,105,225,0.75)" if active and focus else "rgba(128,128,128,0.35)"),
        ))

    # Invisible markers along each edge carry the edge's hover text. They sit 30% of the way from the customer,
    # which never lands on a company (companies sit on whole-number columns, edges span 1 to 3 columns).
    edges = SUPPLY_CHAINS[chain]["edges"]
    fig.add_trace(go.Scatter(
        x=[positions[t][0] + 0.3 * (positions[s][0] - positions[t][0]) for s, t, _ in edges],
        y=[positions[t][1] + 0.3 * (positions[s][1] - positions[t][1]) for s, t, _ in edges],
        mode="markers", marker=dict(size=10, color="rgba(0,0,0,0)"), showlegend=False,
        hovertext=[f"<b>{s} → {t}</b><br>{wrap_text(note)}" for s, t, note in edges], hoverinfo="text",
    ))

    tickers = list(positions)
    values = table.loc[tickers, metric].astype(float).to_numpy()
    labels = [f"<b>{t}</b><br>{v:+.1f}%" if np.isfinite(v) else f"<b>{t}</b><br>n/a" for t, v in zip(tickers, values)]
    customdata = [
        [t, SUPPLY_COMPANIES[t][0], table.at[t, "Level"], wrap_text(SUPPLY_COMPANIES[t][1]), table.at[t, "Trend"],
         *[f"{table.at[t, column]:+.1f}%" if pd.notna(table.at[t, column]) else "n/a"
           for column in ["Return 1m %", "Return 3m %", "Return YTD %", "% from 52w high"]],
         f"{table.at[t, 'Close']:.2f}" if pd.notna(table.at[t, "Close"]) else "n/a"]
        for t in tickers
    ]
    fig.add_trace(go.Scatter(
        x=[positions[t][0] for t in tickers], y=[positions[t][1] for t in tickers],
        mode="markers+text", text=labels, textposition="middle right",
        textfont=dict(size=10 if MOBILE else 12), customdata=customdata, showlegend=False,
        marker=dict(
            size=[26 if t == focus else 18 for t in tickers],
            color=np.where(np.isfinite(values), values, np.nan), colorscale="RdYlGn", **node_colors(values, metric),
            opacity=[1.0 if t in linked else 0.25 for t in tickers],
            line=dict(width=[3 if t == focus else 1 for t in tickers], color="gray"),
            showscale=not MOBILE, colorbar=dict(title=dict(text=metric, side="right"), thickness=10, len=0.6),
        ),
        hovertemplate=(
            "<b>%{customdata[0]}</b> · %{customdata[1]}<br><i>%{customdata[2]}</i><br>%{customdata[3]}<br><br>"
            "Close %{customdata[9]} · %{customdata[4]}<br>1m %{customdata[5]} · 3m %{customdata[6]} · "
            "YTD %{customdata[7]}<br>From 52w high %{customdata[8]}<extra></extra>"
        ),
    ))

    for x, level in enumerate(SUPPLY_LEVEL_SHORT_NAMES if MOBILE else SUPPLY_LEVELS):
        fig.add_annotation(x=x, y=1.09, text=f"<b>{level}</b>", showarrow=False, xanchor="left",
                           font=dict(size=11 if MOBILE else 12))
    hidden = dict(visible=False, fixedrange=True)
    fig.update_layout(
        height=max(640, 44 * max(len(level) for level in SUPPLY_CHAINS[chain]["levels"]) + 100),
        margin=dict(l=5, r=5, t=30, b=10), dragmode=False, clickmode="event+select",
        xaxis=dict(range=[-0.15, len(SUPPLY_LEVELS) - 0.35], **hidden), yaxis=dict(range=[-0.06, 1.14], **hidden),
        hoverlabel=dict(align="left"),
    )
    return fig


def render_fundamentals(ticker, years=VALUATION_HISTORY_YEARS, log_price=False, link_dates=False, next_note=True):
    """Growth vs price, revenue, EPS, trailing P/E and PEG for one ticker, with their captions.

    Returns False, after a warning, when there is no price history for the ticker. ``next_note`` shows the
    next earnings date above the chart (the supply chain panel shows it higher up itself).
    """

    today = pd.Timestamp(date.today()).strftime("%Y-%m-%d")
    history_start = (pd.Timestamp(date.today()) - pd.DateOffset(years=years)).strftime("%Y-%m-%d")
    with st.spinner("Loading quarterly revenue and P/E history..."):
        fundamentals, _, _ = load_quarterly_fundamentals(ticker, history_start, today)
        # Load two extra years so TTM EPS, and its year-on-year growth for PEG, exist from the first day shown.
        earnings_start = (pd.Timestamp(history_start) - pd.DateOffset(years=2)).strftime("%Y-%m-%d")
        earnings = load_earnings_data(ticker, earnings_start, today)
        prices = load_data(ticker, earnings_start, today, "Daily")
    if prices.empty or "Close" not in prices:
        st.warning(f"Yahoo Finance has no price history for {ticker}. Check the symbol: it must be the ticker "
                   "Yahoo uses, e.g. a US listing or an OTC ADR such as BESIY.")
        return False
    valuation, _ = build_valuation_data(prices, earnings)
    trend = fundamental_trend(fundamentals)
    forward = None
    past_releases, upcoming = next_earnings(ticker)
    quarter_ends = fundamentals.index if "Revenue" in fundamentals else None
    reactions = releases_with_reaction(past_releases, prices["Close"], quarter_ends)
    reactions["Text"] = [describe_release(row) for _, row in reactions.iterrows()]
    next_text = next_release_text(upcoming, today)
    if next_note:
        st.markdown(f"**{next_text}**" if upcoming else next_text)
    if trend and "Revenue" in fundamentals:
        revenue = fundamentals["Revenue"].dropna()
        yoy = trend.get("Revenue YoY %")
        margin = trend.get("Net margin %")
        caption(
            f"Revenue last quarter: {revenue.iloc[-1] / 1e6:,.0f}M in its reporting currency"
            + (f", {yoy:+.1f}% year on year" if yoy is not None and pd.notna(yoy) else "")
            + (f". Net margin {margin:.1f}%." if margin is not None and pd.notna(margin) else ".")
        )
        st.markdown(f"**{ticker} fundamentals: growth, revenue, EPS and valuation, last {years} years**")
        peg = trailing_peg(valuation).loc[history_start:]
        peg_gaps = peg_gap_reasons(valuation).loc[history_start:]
        # Yahoo's nextFiscalYearEnd is the end of the fiscal year in progress (its "0y").
        fiscal_year_end = load_fundamental_snapshot(ticker).get("nextFiscalYearEnd")
        fiscal_year_end = pd.to_datetime(fiscal_year_end, unit="s") if fiscal_year_end else None
        forward = forward_valuation(valuation, forward_eps(earnings, load_earnings_estimates(ticker),
                                                           fiscal_year_end=fiscal_year_end)).loc[history_start:]
        trailing_pe = valuation["Trailing_PE"].loc[history_start:]
        forward_pe = load_fundamental_snapshot(ticker).get("forwardPE")
        estimates = revenue_estimate_quarters(load_revenue_estimates(ticker), revenue.index[-1])
        all_eps = quarterly_eps(earnings, revenue.index)
        eps = all_eps.loc[history_start:]
        eps_estimates = eps_estimate_quarters(load_earnings_estimates(ticker), revenue.index[-1])
        price_change = price_yoy(valuation["Close"]).loc[history_start:]
        growth = {"Revenue": yoy_change(revenue), "EPS": yoy_change(all_eps)}
        # Captions follow the panel order: growth vs price above the chart, valuation below it.
        caption(correlation_text({name: growth_price_correlation(series.loc[history_start:], price_change)
                                     for name, series in growth.items()}))
        show_chart(revenue_pe_figure(revenue, trailing_pe, estimates, peg=peg, eps=eps, eps_estimates=eps_estimates,
                                     price_change=price_change, growth=growth,
                                     close=valuation["Close"].loc[history_start:], log_price=log_price,
                                     ohlcv=prices.loc[history_start:] if not prices.empty else None,
                                     peg_gaps=peg_gaps, forward=forward, link_dates=link_dates,
                                     releases=reactions.loc[reactions["Release"] >= pd.Timestamp(history_start)],
                                     next_release=(upcoming[0], next_text) if upcoming else None),
                   width="stretch")
        caption(pe_summary_text(pe_summary(trailing_pe), forward_pe))
        caption(peg_summary_text(peg, forward_pe, next_year_eps_growth(ticker), peg_gaps))
        caption(
            "YoY change: the price daily, revenue and EPS by quarter, left empty when the year-ago value is zero or "
            "negative. Revenue is in billions of the reporting currency. EPS is Yahoo's reported (adjusted) EPS per "
            "share, on the quarter it reports rather than the announcement date. The top panel shows daily candles "
            "(open, high, low, close), split-adjusted but not dividend-adjusted, the same price the P/E uses, with "
            "daily volume on its right-hand axis. The gray line on the right-hand axis of every other panel is that "
            "close, for comparison; where it crosses a panel's own line depends only on the axis scales. Trailing "
            "P/E is price / last 4 quarters' EPS, so it can differ from GAAP P/E; a spike usually means earnings "
            "fell, not that the price ran. PEG is that P/E / EPS growth %. It is blank, and shaded, while EPS is a "
            "loss, while the year-ago EPS was a loss (growth from a loss has no %), or while EPS is below a year ago. "
            "The purple lines are forward P/E (price / next four quarters' EPS) and forward PEG (that P/E / "
            "EPS growth % from the last four quarters to the next four). Past points use the EPS later reported, "
            "which nobody knew on the day, so they show how cheap the stock really was, not what it looked like then. "
            "The faded end uses analyst estimates for quarters not yet reported (Yahoo gives two quarters and next "
            "fiscal year; the quarters between are filled on a steady growth path). Hatched bars are analyst "
            "estimates, not results. Dotted vertical lines are earnings releases (tap the small triangle at the "
            "bottom of a panel for the quarter, EPS against the estimate and the price move); the red dashed line "
            "is the next one."
        )
    else:
        caption("No quarterly revenue was available for this company.")
    forward_pe = forward["Forward_PE"] if forward is not None and not forward.empty else None
    render_earnings_signals(ticker, with_valuation_changes(reactions, valuation["Trailing_PE"], forward_pe),
                            valuation, forward_pe, history_start, log_price)


def render_earnings_signals(ticker, releases, valuation, forward_pe, start, log_price=False, count=8):
    """Each earnings release on the price chart, with its EPS surprise and the P/E change from the release before."""

    st.markdown(f"**{ticker} earnings releases: surprise and P/E change**")
    if releases.empty:
        caption("No earnings release dates were available (Yahoo may be rate limiting; foreign filers have no "
                   "SEC 8-K to fall back on). Try again in a few minutes.")
        return
    summary = reaction_summary(releases, count)
    if summary:
        caption(summary)
    # The release before the window is kept for the first change, then dropped from the chart.
    start = pd.Timestamp(start)
    shown = releases[releases["Release"] >= start]
    days = valuation.loc[start:].index
    show_chart(earnings_signal_figure(
        valuation["Close"].loc[start:], shown,
        surprise=surprise_held(releases, days),
        pe_change=change_since_release(valuation["Trailing_PE"], releases).loc[start:],
        forward_change=change_since_release(forward_pe, releases).loc[start:] if forward_pe is not None else None,
        log_price=log_price, height=600 if MOBILE else None), width="stretch")
    caption(
        "Dashed lines mark each earnings release, on the first session that could react (the next day for a release "
        "after the close). Top: the daily close, with a dot at each release (green = EPS beat the analysts' average "
        "estimate, red = missed; a bigger dot is a bigger surprise). Bottom, daily: the last release's EPS surprise %, "
        "held until the next release, and how far the trailing and forward P/E have moved since the close just before "
        "the last release (0 going into each release). On the release the trailing P/E jumps by the new quarter's "
        "EPS replacing the oldest one plus the price reaction; between releases both P/E lines move only with the "
        "price, so they run parallel. Forward P/E uses the EPS later reported (hindsight) where it is known."
    )
    with st.expander("Show as table"):
        render_earnings_table(releases, count)


def render_earnings_table(reactions, count=8):
    """The latest earnings releases with their EPS surprise, the price move after 1 and 5 sessions and the P/E change."""

    table = release_table(reactions, count)
    if MOBILE:
        # Keep the surprise and the price moves on screen; the tap box on the chart has the rest.
        table = table.drop(columns=["Quarter to", "EPS est.", "Source"])
        table["When"] = table["When"].str.replace(" close", "").str.replace(" open", "").str.replace(" market", "")
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "EPS est.": st.column_config.NumberColumn(format="%.2f"),
        "EPS": st.column_config.NumberColumn(format="%.2f"),
        "Surprise %": st.column_config.NumberColumn(format="%+.1f"),
        "1-day %": st.column_config.NumberColumn(format="%+.1f"),
        "5-day %": st.column_config.NumberColumn(format="%+.1f"),
        "P/E chg %": st.column_config.NumberColumn(format="%+.1f"),
        "Fwd P/E chg %": st.column_config.NumberColumn(format="%+.1f"),
    })
    caption(
        "Dates and EPS are Yahoo's (reported EPS is adjusted, as companies headline it); a release Yahoo is "
        "missing comes from the company's SEC 8-K filing, which has the time but no EPS. The price moves run from "
        "the close before the first session that could react: the next day for a release after the close, the "
        "same day for one before the open, so they include the overnight gap. 5-day is the close 5 sessions in."
    )



def render_what_happened_next(ticker, years, frequency, look_ahead, lookback_years, band):
    """After past dates with a P/E percentile like today's, how did the stock do against SPY?"""

    st.markdown(f"**What happened next: {ticker} after past dates with a P/E like today's**")
    today = pd.Timestamp(date.today())
    start = today - pd.DateOffset(years=years)
    # The first check needs its full look-back window, plus a year of EPS for the growth figure.
    load_start = (start - pd.DateOffset(years=lookback_years + 1)).strftime("%Y-%m-%d")
    end = today.strftime("%Y-%m-%d")
    with st.spinner("Loading prices and earnings for the look-back..."):
        valuation, _ = build_valuation_data(load_data(ticker, load_start, end, "Daily"),
                                            load_earnings_data(ticker, load_start, end))
        total_return = load_total_return(ticker, load_start, end)
        benchmark = load_total_return(NEXT_BENCHMARK, load_start, end)
    obs = observations(valuation, total_return, benchmark, frequency, look_ahead, lookback_years, start=start)
    if obs.empty or not np.isfinite(obs["percentile"].iloc[-1]):
        caption(f"Not enough trailing P/E history for a {lookback_years}-year comparison of {ticker}.")
        return
    caption(today_text(obs, lookback_years))
    table = summary_table(obs, look_ahead, band).rename(columns=lambda c: c.replace("benchmark", NEXT_BENCHMARK))
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        column: st.column_config.NumberColumn(format="%+.1f") for column in table.columns if column.endswith(("%", "pts"))
    } | {f"Beat {NEXT_BENCHMARK} %": st.column_config.NumberColumn(format="%.0f")})

    past = obs.iloc[:-1].dropna(subset=["excess", "percentile"])
    similar = past[similar_mask(past, obs.iloc[-1], band)]
    choices = list(reversed(past.index))
    default = similar.index[-1] if len(similar) else choices[0]
    example = st.selectbox("Explain the dot from", choices, index=choices.index(default),
                           format_func=lambda when: f"{when:%d %b %Y}" + (" (similar to today)" if when in similar.index else ""),
                           key=f"next_example_{ticker}_{frequency}_{look_ahead}_{lookback_years}", help="Defaults to the latest check with a P/E percentile like today's.")
    show_chart(scatter_figure(obs, ticker, look_ahead, NEXT_BENCHMARK, band, lookback_years, example,
                              height=420 if MOBILE else None), width="stretch")
    show_chart(walkthrough_figure(valuation, total_return, benchmark, obs, example, ticker, look_ahead, NEXT_BENCHMARK,
                                  lookback_years, height=900 if MOBILE else None), width="stretch")
    caption(
        f"Each dot is one check date. x: the share of trading days in the {lookback_years} years before it with a lower "
        "trailing P/E, using only EPS reported by then. y: the return with dividends over the next "
        f"{look_ahead}, minus {NEXT_BENCHMARK}'s, in percentage points. Checks close together share most of their "
        "look-ahead, so they are not independent; 'Non-overlapping' counts how many do not overlap, a better guide to "
        "how much evidence there is. Past results describe this stock's history only; they are not a forecast."
    )


def render_stock_fundamentals():
    """Fundamentals of any ticker: growth vs price, revenue, EPS, trailing P/E and PEG."""

    with settings_panel("Stock"):
        ticker = st.text_input("Ticker", value="NVDA", key="fundamentals_ticker",
                               help="Any Yahoo symbol with quarterly results, e.g. NVDA, TSM, BESIY.").strip().upper()
        years = st.select_slider("History (years)", FUNDAMENTALS_YEARS, value=VALUATION_HISTORY_YEARS,
                                 key="fundamentals_years")
        log_price = st.checkbox("Log scale for the price", value=False, key="fundamentals_log_price",
                                help="Equal % moves look the same size, so early years aren't flattened.")
        link_dates = st.checkbox("Zoom all panels together", value=False, key="fundamentals_link_dates",
                                 help="Off: a zoom or pan on one panel leaves the others as they are. On: every "
                                      "panel follows, and a tap shows the values of all panels on the same date.")
    with settings_panel("What happened next"):
        frequency = st.radio("Check every", list(CHECK_FREQUENCIES), index=2, horizontal=True, key="next_frequency",
                             help="How often a dot is taken. Daily gives more dots, not more independent evidence.")
        look_ahead = st.select_slider("Look ahead", list(LOOK_AHEADS), value="12 months", key="next_look_ahead",
                                      help="The return measured after each check.")
        lookback_years = st.select_slider("Compare P/E with the past (years)", LOOKBACK_CHOICES,
                                          value=DEFAULT_LOOKBACK_YEARS, key="next_lookback")
        band = slider_with_input("Similar to today = P/E percentile within", 5, 25, DEFAULT_BAND, step=5,
                                 key="next_band")
    caption(
        "Is the price following the business? The top panel compares the year-over-year change in revenue and EPS "
        "with the price's own change; below it are revenue, EPS and the valuation those results imply."
    )
    if not ticker:
        st.info("Enter a ticker in the settings.")
        return
    name = load_fundamental_snapshot(ticker).get("shortName")
    st.subheader(f"{ticker} · {name}" if name else ticker)
    if render_fundamentals(ticker, years, log_price, link_dates) is False:
        return
    render_what_happened_next(ticker, years, frequency, look_ahead, lookback_years, band)


# ============================================================
# Valuation model: page
# ============================================================

MODEL_YEARS = [2, 3, 5, 8]
MODEL_LOOKBACKS = [3, 5, 8, 10]
MODEL_PE_BASES = ["Trailing", "Forward"]
MODEL_BLOCK_NOTES = {
    "income_map": "Reads each quarter's revenue and net income on the day it was released and turns them into the "
                  "trailing growth and net margin the scenarios start from.",
    "earnings_quality": "Takes the reported EPS of the last four quarters and removes the share you consider not real "
                        "earnings. The haircut starts at the company's stock-based pay as a share of its net income plus that pay "
                        "(a cost most 'adjusted' EPS leaves out, so the clean EPS lands near GAAP EPS); add one-offs "
                        "that keep coming back. It also sets a "
                        "P/E deduction for weak earnings quality.",
    "item_tracker": "Holds the risk and product register and compares the latest stories with it: how often each "
                    "item is mentioned, and which stories no item explains.",
    "triage_gate": "Lets an item into the model only when you have marked it Modelled, it is sized, and its effect "
                   "clears the materiality bar. Everything else stays parked, with no effect on the price.",
    "item_router": "Sends each item to one place only: an event inside the forecast year changes earnings, a general "
                   "risk or anything further out changes the P/E.",
    "scenario_engine": "Builds next year's EPS in a bear, base and bull case: the clean EPS grows with revenue and is "
                       "scaled by the change in net margin, then takes the expected hit or gain from the event items.",
    "risk_weighting": "Multiplies each case by its weight and adds them up.",
    "rate_model": "Turns a policy rate into an N-year yield: the short rate is expected to drift back to a neutral "
                  "rate, so only part of a rate change reaches a long yield (about 28% for a 10-year yield with a "
                  "2-year half-life). Before the last day it uses the actual US policy rate (FRED's effective Fed "
                  "funds rate); on the last day, your forward rate if you set one. It sends the Multiple builder "
                  "how far the yield is from the years the own P/E median covers, and how far your forward rate "
                  "moves it from today's.",
    "multiple_builder": "Starts from an outside view of the P/E (by default the P/E the company's own revenue "
                        "growth and gross margin justify: growth that fades to the terminal rate over more years the "
                        "higher the gross margin, discounted at the yield plus a risk premium; or the peers' median) "
                        "and the stock's own past median, each moved by the Rate model's yield change (a higher yield lifts the earnings yield 1/P/E point for point), "
                        "then adds the P/E points of the general items and takes off the earnings quality "
                        "deduction. Recomputed every day, because peer prices move every day.",
    "product": "Expected EPS, held since the last release, times the day's risk-adjusted P/E.",
    "market_check": "Compares the risk-adjusted fair value with the close, and works backwards from the close to the value each "
                    "dial would need to explain the gap.",
}


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_stock_pay_haircut(symbol):
    """(the stock-based pay per share that reported EPS leaves out, after tax, as a % of it; where it came from), or
    (NaN, reason) when Yahoo lacks the numbers. Zero when reported EPS is not above GAAP EPS (the pay is already in)."""

    try:
        stock = yf.Ticker(symbol)
        income = first_available_statement(stock, ["quarterly_income_stmt", "quarterly_financials"])
        cash = first_available_statement(stock, ["quarterly_cashflow", "quarterly_cash_flow"])
        pay = extract_statement_row(cash, ["Stock Based Compensation"])
        shares = extract_statement_row(income, ["Diluted Average Shares", "Basic Average Shares"])
        gaap = extract_statement_row(income, ["Diluted EPS", "Basic EPS"])
        tax = extract_statement_row(income, ["Tax Rate For Calcs"])
        tax = pd.to_numeric(tax, errors="coerce").dropna().sort_index().tail(4) if tax is not None else pd.Series(dtype=float)
        tax_rate = float(tax.clip(0, 0.35).mean()) if len(tax) else 0.21
        dates = stock.get_earnings_dates(limit=12)
        reported = (pd.to_numeric(dates["Reported EPS"], errors="coerce").dropna().sort_index()
                    if dates is not None and "Reported EPS" in dates else pd.Series(dtype=float))
        share, reason = stock_pay_haircut_per_share(pay, shares, reported, gaap, tax_rate)
        if np.isfinite(share):
            return share, reason + " (Yahoo)"
        return np.nan, f"Yahoo data: {reason}"
    except Exception:
        pass
    return np.nan, "Yahoo has no stock-based pay, shares or EPS to compare"


def model_param_key(name, ticker=None):
    """Each ticker has its own setting boxes, so a box can never show the value it had for another ticker."""

    ticker = ticker if ticker is not None else st.session_state.get("model_preset_for") or ""
    return f"model_{ticker}_{name}"


def model_box_value(name, value):
    """A parameter as its setting box holds it: text and on/off as they are, whole years as int, the rest float."""

    if isinstance(value, (str, bool)):
        return value
    return int(value) if name in ("pe_lookback_years", "yield_years", "growth_history_quarters", "erp_lookback_years", "cycle_years") else float(value)


def fill_missing_model_boxes(ticker):
    """Boxes added since the ticker's preset was applied (e.g. a new block) start at the preset or the defaults."""

    for name, value in preset_params(ticker).items():
        st.session_state.setdefault(model_param_key(name, ticker), model_box_value(name, value))


def apply_model_preset(ticker=None):
    """Set every model parameter, the peers and the register to the ticker's preset, or to the defaults."""

    ticker = (ticker if ticker is not None else st.session_state.get("model_ticker", "")).strip().upper()
    params = preset_params(ticker)
    if "eps_haircut_pct" not in MODEL_PRESETS.get(ticker, {}).get("params", {}) and ticker:
        share, source = load_stock_pay_haircut(ticker)
        if np.isfinite(share):
            params["eps_haircut_pct"] = round(share, 1)
        st.session_state["model_haircut_source"] = (ticker, source)
    else:
        st.session_state["model_haircut_source"] = (ticker, f"the {ticker} worked example")
    for name, value in params.items():
        st.session_state[model_param_key(name, ticker)] = model_box_value(name, value)
    for name, value in {**OWNER_DEFAULTS, **textbook.TEXTBOOK_DEFAULTS}.items():
        st.session_state[model_param_key(name, ticker)] = value
    preset_peers = MODEL_PRESETS.get(ticker, {}).get("peers", [])
    if preset_peers:
        st.session_state["model_peers"] = ", ".join(preset_peers)
        st.session_state["model_peers_found"] = (st.session_state["model_peers"], f"the {ticker} worked example")
    else:
        # No preset: find the peers automatically; the box stays editable.
        fill_model_peers(ticker)
    store_model_register(preset_register(ticker))
    st.session_state["model_log"] = []
    st.session_state["model_preset_for"] = ticker


def start_forward_rate():
    """Ticking the forward rate box fills in today's policy rate, so the forward rate starts as 'no change'."""

    if st.session_state.get(model_param_key("use_forward_rate")):
        today = st.session_state.get("model_policy_rate_now")
        if today is not None and np.isfinite(today):
            st.session_state[model_param_key("forward_rate")] = round(float(today), 2)


POLICY_RATE_SERIES = "DFF"  # effective Fed funds rate, daily


def load_model_rates(years):
    """(policy rate, market N-year yield, note) from FRED; empty Series and a note when FRED cannot be reached."""

    policy, error = load_fred(POLICY_RATE_SERIES)
    market, _ = load_fred(f"DGS{int(years)}")
    if policy.empty:
        return policy, market, f"No policy rate from FRED ({error}), so the rate model is off."
    st.session_state["model_policy_rate_now"] = float(policy.iloc[-1])
    return policy, market, ""


def model_ticker_changed():
    # Only mark the preset as due: model_settings applies it before the parameter boxes are drawn. Applied here, it
    # can be undone when the change lands on a run of another tab (ticker typed, then another tab tapped): the
    # boxes are not drawn in that run, and their old values come back.
    st.session_state["model_preset_for"] = None


def model_register():
    if "model_register" not in st.session_state:
        st.session_state["model_register"] = preset_register(st.session_state.get("model_ticker", ""))
        st.session_state["model_register_version"] = 0
    return st.session_state["model_register"]


def store_model_register(table):
    st.session_state["model_register"] = clean_register(table)
    # A new editor key each time, so the grid starts from the stored table rather than replaying old edits.
    st.session_state["model_register_version"] = st.session_state.get("model_register_version", 0) + 1


def model_graph_key():
    return f"model_graph_{st.session_state.get('model_graph_round', 0)}_chart"


def focus_model_block():
    """A tap or click on a block of the diagram opens it in the inspector (see focus_from_graph)."""

    event = st.session_state.get(model_graph_key())
    st.session_state["model_graph_round"] = st.session_state.get("model_graph_round", 0) + 1
    points = event.selection.points if event and event.selection else []
    for point in points:
        customdata = point.get("customdata")
        if customdata and customdata[0] in MODEL_BLOCKS:
            st.session_state["model_block"] = customdata[0]
            return


def show_model_equations(block):
    """A block's equations and what its symbols stand for, at the top of its settings or in the inspector."""

    for equation in MODEL_EQUATIONS.get(block, []):
        st.latex(r"\small " + equation)
    if block in MODEL_SYMBOLS:
        caption(MODEL_SYMBOLS[block])


FORWARD_TABLES_BOX = None  # set by model_settings: where the Forward tables go once the model has run
CASE_TABLE_PARAMS = ["forward_growth", "forward_margin", "bull_growth_gap", "bear_growth_gap", "bull_margin_pts",
                     "bear_margin_pts", "forward_pe_growth", "forward_half_life", "forward_equity_premium",
                     "market_premium"]
FORWARD_ITEM_COLUMNS = ["Item", "Status", "Current %", "Forward %", "Bull adj", "Bear adj", "EPS impact %", "P/E points"]


def forward_version():
    return st.session_state.get("model_forward_version", 0)


def bump_forward_version():
    # A new editor key each time, so a grid starts from the stored values rather than replaying old edits.
    st.session_state["model_forward_version"] = forward_version() + 1


def render_forward_tables(result):
    """The growth and margin table and the item table in the Forward assumptions section."""

    if FORWARD_TABLES_BOX is None:
        return
    with FORWARD_TABLES_BOX:
        render_case_table(result)
        render_pe_table(result)
        render_forward_items(result)


def render_case_table(result):
    st.markdown("**Growth and margin** · Scenario engine")
    drawn = case_table(result)
    edited = st.data_editor(
        drawn, hide_index=True, width="stretch", num_rows="fixed", key=f"model_case_{forward_version()}_table",
        column_config={
            "Metric": st.column_config.TextColumn("Metric", disabled=True),
            "Current": st.column_config.NumberColumn("Current", disabled=True, format="%.1f",
                                                     help="Latest reported, last 4 quarters."),
            "Forward": st.column_config.NumberColumn("Forward", format="%.1f",
                                                     help="Your base case for the next year. Clear it to go back to "
                                                          "the auto rule (Scenario engine settings)."),
            "Bull adj": st.column_config.NumberColumn("Bull adj", format="%+.1f", help="Points added to Forward."),
            "Bear adj": st.column_config.NumberColumn("Bear adj", format="%+.1f", help="Points added to Forward."),
            "Current from": st.column_config.TextColumn("Current from", disabled=True,
                                                        help="'fallback': no reported value, so the Scenario engine's "
                                                             "fallback is used (e.g. ADR financials in another currency)."),
            "Forward from": st.column_config.TextColumn("Forward from", disabled=True),
        })
    updates = case_table_changes(drawn, edited, result["params"])
    if updates:
        for name, value in updates.items():
            st.session_state[model_param_key(name)] = float(value)
        log_model_change([f"{name}: {value:g}" for name, value in updates.items()], st.session_state.get("model_last_price"))
        bump_forward_version()
        st.rerun()
    caption("Each case grows the clean EPS by its growth and scales it by its margin over the current one. Your "
               "Forward values apply from the latest release; earlier quarters use the auto rule.")


def render_pe_table(result):
    st.markdown("**P/E** · Multiple builder")
    drawn = pe_table(result)
    edited = st.data_editor(
        drawn, hide_index=True, width="stretch", num_rows="fixed", key=f"model_pe_{forward_version()}_table",
        column_config={
            "Metric": st.column_config.TextColumn("Metric", disabled=True),
            "Current": st.column_config.NumberColumn(
                "Current", disabled=True, format="%.1f",
                help="From the history: revenue growth a year over the growth history, half-life from the gross "
                     "margin, the default risk premium. For the market premium: what the market pays over the "
                     "model before your premium."),
            "Forward": st.column_config.NumberColumn(
                "Forward", format="%.1f",
                help="Your reasonable guess, used from the latest release. Clear it to go back to the history "
                     "(the premium to 0)."),
            "Forward from": st.column_config.TextColumn("Forward from", disabled=True),
        })
    updates = pe_table_changes(drawn, edited, result["params"])
    if updates:
        for name, value in updates.items():
            st.session_state[model_param_key(name)] = float(value)
        log_model_change([f"{name}: {value:g}" for name, value in updates.items()], st.session_state.get("model_last_price"))
        bump_forward_version()
        st.rerun()
    caption("Growth, half-life and risk premium are what the fundamental P/E rests on; your forward guesses "
               "replace the history from the latest release. The market premium is kept apart: a % on the P/E for "
               "what no fundamental explains (brand, scarcity, a story). Current shows how much the market pays "
               "today; Forward is what you choose to accept (0 = none).")


def render_forward_items(result):
    st.markdown("**Risk and product items** · Triage gate, Item router")
    table = model_register()
    if table.empty:
        caption("No items yet: add risks and products in the register under the chart.")
        return
    implied = market_implied_probabilities(result)
    drawn = pd.DataFrame({
        "Item": table["Item"], "Status": table["Status"], "Current %": implied.reindex(table.index).to_numpy(),
        "Forward %": table["Probability %"], "Bull adj": table["Bull prob adj"], "Bear adj": table["Bear prob adj"],
        "EPS impact %": table["EPS impact %"], "P/E points": table["P/E points"]})
    edited = st.data_editor(
        drawn, hide_index=True, width="stretch", num_rows="fixed",
        key=f"model_forward_items_{st.session_state.get('model_register_version', 0)}_{forward_version()}_table",
        column_config={
            "Item": st.column_config.TextColumn("Item", disabled=True),
            "Status": st.column_config.SelectboxColumn("Status", options=["Modelled", "Parked"], required=True),
            "Current %": st.column_config.NumberColumn(
                "Current %", disabled=True, format="%.0f",
                help="Market-implied: the probability that on its own makes the risk-adjusted fair value equal today's close "
                     "(today's P/E), everything else as set. Blank: no probability does it alone, or the item has "
                     "no probability (a general item)."),
            "Forward %": st.column_config.NumberColumn("Forward %", min_value=0, max_value=100, format="%.0f",
                                                       help="Your probability for the next year (the base case)."),
            "Bull adj": st.column_config.NumberColumn("Bull adj", min_value=-100, max_value=100, format="%+.0f",
                                                      help="Points added to Forward % in the bull case."),
            "Bear adj": st.column_config.NumberColumn("Bear adj", min_value=-100, max_value=100, format="%+.0f",
                                                      help="Points added to Forward % in the bear case."),
            "EPS impact %": st.column_config.NumberColumn("EPS %", min_value=0, max_value=100, format="%.1f"),
            "P/E points": st.column_config.NumberColumn("P/E pts", min_value=0, max_value=50, format="%.1f"),
        })
    edited = pd.DataFrame(edited)
    after = table.copy()
    after["Status"] = edited["Status"].to_numpy()
    after["Probability %"] = edited["Forward %"].to_numpy()
    after["Bull prob adj"], after["Bear prob adj"] = edited["Bull adj"].to_numpy(), edited["Bear adj"].to_numpy()
    after["EPS impact %"], after["P/E points"] = edited["EPS impact %"].to_numpy(), edited["P/E points"].to_numpy()
    after = clean_register(after)
    if not after.astype(str).equals(table.astype(str)):
        log_model_change(register_changes(table, after) or ["Register edited"], st.session_state.get("model_last_price"))
        store_model_register(after)
        st.rerun()
    caption("An event item's EPS effect is worked out in each case at its own probability (Forward plus the "
               "adjustment); its P/E effect is weighted over the cases. Add, remove or describe items in the register "
               "under the chart.")


def model_settings():
    """The model's parameters, one settings group per block that owns them. Returns (ticker, years, peers, params)."""

    if "model_ticker" not in st.session_state:
        st.session_state["model_ticker"] = "ASMVY"
    if st.session_state.get("model_preset_for") is None:
        apply_model_preset(st.session_state["model_ticker"])

    def number(name, label, low, high, step, help=None):
        return st.number_input(label, min_value=float(low), max_value=float(high), step=float(step),
                               key=model_param_key(name), help=help)

    params = {}
    with settings_panel("Stock"):
        ticker = st.text_input("Ticker", key="model_ticker", on_change=model_ticker_changed,
                               help="Any Yahoo symbol. ASMVY loads the worked example; another ticker starts from "
                                    "the default parameters and an empty register.").strip().upper()
        # A new ticker gets its preset (or the defaults) here, before the parameter boxes below are drawn.
        if ticker != st.session_state.get("model_preset_for"):
            apply_model_preset(ticker)
        fill_missing_model_boxes(ticker)
        years = st.select_slider("History (years)", MODEL_YEARS, value=3, key="model_years")
        peers_text = st.text_input("Peers for the P/E anchor", key="model_peers",
                                   help="Yahoo symbols separated by commas. Their median P/E (trailing or forward) is one half of "
                                        "the anchor; leave empty to use only the stock's own past P/E. Filled in "
                                        "automatically for a new ticker; edit freely.")
        # Both buttons on one row, on phones too.
        st.html("<style>.st-key-model_peer_buttons [data-testid='stHorizontalBlock'] {flex-wrap: nowrap}"
                ".st-key-model_peer_buttons [data-testid='stColumn'] {min-width: 0; width: auto; flex: 0 0 auto}</style>")
        buttons = st.container(key="model_peer_buttons").columns(2)
        buttons[0].button("Find peers", on_click=fill_model_peers, key="model_find_peers_btn",
                          help="Replace the list with peers found automatically: the S&P 500 sub-industry, then "
                               "the Yahoo industry by closeness in size.")
        buttons[1].button("Reset parameters and register", on_click=apply_model_preset, key="model_reset_btn",
                          help="Back to the ticker's preset, or to the defaults when it has none.")
    with settings_panel("Forward assumptions"):
        caption("Everything the model assumes about the future, in one place. Beside each block of the diagram, "
                   "'model' is the last quarter's results at today's rate without these, and 'risk-adj' is with them; the "
                   "Model vs risk-adjusted table sums it up.")
        st.markdown("**Policy rate** · Rate model")
        params["use_forward_rate"] = st.checkbox(
            "Use a forward policy rate on the last day", key=model_param_key("use_forward_rate"),
            on_change=start_forward_rate,
            help="Off: every day uses the actual US policy rate (effective Fed funds, FRED). On: the last day uses "
                 "the rate below instead, e.g. the rate you expect after the next Fed meeting.")
        params["forward_rate"] = number("forward_rate", "Forward policy rate %", -1, 20, 0.25,
                                        "The policy rate you expect. Filled in with today's rate when you tick the box.")
        # The growth/margin and item tables need the model's current values, so they are drawn here after the run.
        global FORWARD_TABLES_BOX
        FORWARD_TABLES_BOX = st.container()
        for name in CASE_TABLE_PARAMS:
            params[name] = st.session_state.get(model_param_key(name), MODEL_DEFAULTS[name])
    with settings_panel("Earnings quality", expanded=False):
        show_model_equations("earnings_quality")
        params["eps_haircut_pct"] = number("eps_haircut_pct", "EPS haircut %", 0, 90, 1,
                                           "Share of reported EPS that is not real earnings to you.")
        haircut_for, haircut_source = st.session_state.get("model_haircut_source", (None, ""))
        if haircut_for == ticker and haircut_source:
            caption(f"Filled in from {haircut_source}; edit freely.")
        params["manual_eps"] = number("manual_eps", "Typed-in trailing EPS (0 = reported)", 0, 1e6, 0.01,
                                      "Per share, in the currency of the price. Use it when Yahoo has no reported EPS "
                                      "or reports it in another currency; the model then holds it flat.")
        params["quality_pe_pts"] = number("quality_pe_pts", "P/E deduction, points", 0, 50, 0.5)
    with settings_panel("Scenario engine", expanded=False):
        show_model_equations("scenario_engine")
        params["eps_model"] = st.radio(
            "Base EPS model", ["Build-up", "Scaled EPS"], key=model_param_key("eps_model"), horizontal=True,
            help="Build-up: EPS = ([revenue x (1 + g) x EBIT margin - net interest] x (1 - tax rate) - preferred "
                 "dividends) / (diluted shares + new shares from stock-based pay - buybacks / price), from the SEC "
                 "filings of every past quarter. Scaled EPS: reported EPS x (1 + g) x margin change. Stocks without "
                 "the build-up's inputs (foreign filers, ADRs) use Scaled EPS.")
        if params["eps_model"] == "Build-up":
            params["fallback_tax_rate"] = number("fallback_tax_rate", "Tax rate % when pre-tax income is not positive",
                                                 0, 50, 1)
            params["share_creep_cap"] = number(
                "share_creep_cap", "Highest yearly share creep % from stock-based pay", 0, 20, 0.5,
                "Share creep = the change in diluted shares over the last year plus the shares bought back, as % of "
                "shares. A bigger jump is usually an acquisition paid in shares, not stock-based pay.")
            params["exclude_one_offs"] = st.checkbox(
                "Leave one-time costs out of operating income", key=model_param_key("exclude_one_offs"),
                help="Adds back what the filings tag as amortization of acquired intangibles, impairments and "
                     "write-downs, acquired in-process R&D and deal costs (AMD's Xilinx amortization took its 2023 "
                     "operating margin to about 0). Restructuring stays in: some companies restructure every year.")
            params["one_off_floor"] = number(
                "one_off_floor", "Lowest EBIT margin, as a share of the reported EPS's margin", 0, 1, 0.05,
                "A backstop for one-time costs a company's filings do not tag (Salesforce, Ford): the margin used is "
                "at least this share of the margin that gives the reported EPS after the haircut. 0 = off.")
            params["growth_basis"] = st.radio(
                "Build-up growth from", ["Latest quarter", "4 quarters"], key=model_param_key("growth_basis"),
                horizontal=True,
                help="The revenue growth the auto rule starts from (total revenue). Latest quarter: the last quarter "
                     "against the same quarter a year ago. 4 quarters: the last 4 against the 4 before, smoother but "
                     "2-3 quarters later. On 132 stocks' past releases (2016-2025) the latest quarter forecast the EPS a "
                     "year later better: median error 16.8% vs 17.4%, better in 9 of 10 years.")
            caption("The build-up grows revenue, so its base growth is the auto rule on total revenue growth (or "
                       "your forward growth); analysts' EPS growth does not apply to it.")
        params["base_eps_source"] = st.radio(
            "Base case EPS (latest quarter)", ["Analysts", "Own rule"], key=model_param_key("base_eps_source"),
            horizontal=True,
            help="Analysts: base EPS = analysts' EPS for the next four quarters (Yahoo), less the haircut, with the net "
                 "margin held; bear and bull keep their gaps around it. Own rule: base growth from the auto rule or "
                 "your forward growth. Earlier quarters always use the auto rule, since today's estimates were not "
                 "known then. Falls back to the own rule when Yahoo has no estimates.")
        if params["base_eps_source"] == "Analysts":
            params["analyst_share"] = st.slider(
                "Analysts' share of the base growth", 0.0, 1.0, step=0.05, key=model_param_key("analyst_share"),
                help="Base growth on the latest release = this share x analysts' growth + the rest x the EPS trend "
                     "rule that every earlier release uses. 1 = analysts only (a big jump at the latest release when "
                     "they expect much more than the past trend); 0 = the rule only.")
        caption("Your forward growth and margin and the bull/bear adjustments are under Forward assumptions. "
                   "The auto rule below sets the forward values on every earlier quarter, and on the latest one "
                   "when you leave Forward blank.")
        params["case_spread"] = st.radio(
            "Bear and bull cases from", ["EPS volatility", "Fixed gaps"], key=model_param_key("case_spread"),
            horizontal=True,
            help="EPS volatility: bear and bull are the base EPS times exp(-k s) and exp(+k s), where s mixes how much "
                 "this company's trailing EPS has moved in a year with the typical company's. Fixed gaps: the bull/bear "
                 "growth and margin adjustments in the Forward table.")
        if params["case_spread"] == "EPS volatility":
            params["spread_k"] = number("spread_k", "k: spreads between base and bear or bull", 0, 6, 0.1)
            params["spread_own_share"] = number("spread_own_share", "w: share of the company's own EPS volatility", 0, 1, 0.05)
            params["spread_typical"] = st.number_input("Typical EPS volatility", min_value=0.0, max_value=2.0, step=0.005,
                                                       format="%.3f", key=model_param_key("spread_typical"))
            caption("Defaults from a forward test on 60 US stocks: set on 2010-2018 results, they scored better than "
                       "the fixed gaps in every year 2019-2025 (outcomes 4 quarters later). The bull/bear adjustments "
                       "in the Forward table are not used in this mode.")
        params["past_base"] = st.radio(
            "Base growth before the latest release", ["EPS trend", "Revenue rule"], key=model_param_key("past_base"),
            horizontal=True,
            help="EPS trend: the share of the past year's EPS growth below (the forward P/E history rule), net margin "
                 "held, so a company with widening margins is not cut to its revenue growth. Revenue rule: the auto "
                 "rule below on revenue growth and margin.")
        params["roll_forward_eps"] = st.checkbox(
            "Roll next year's EPS forward each day", key=model_param_key("roll_forward_eps"),
            help="Next year's EPS is the next 12 months from the release. Each day after it, the window covers later "
                 "months, so the EPS grows at the rate the release set instead of jumping once a quarter.")
        params["cycle_eps"] = st.radio(
            "Value on through-cycle EPS", ["Auto", "On", "Off"], key=model_param_key("cycle_eps"), horizontal=True,
            help="For a deep-cycle company one year's EPS says little: at the bottom the P/E looks huge, at the top "
                 "tiny. Through-cycle EPS is the mean of the past years' trailing EPS (after the haircut) and next "
                 "year's expected EPS, and the fundamental P/E rests on their trend growth. Auto turns it on when "
                 "the EPS fell deeply from an earlier high and has no strong trend.")
        if params["cycle_eps"] != "Off":
            params["cycle_years"] = st.select_slider("Years in the through-cycle mean", [3, 5, 7, 10],
                                                     key=model_param_key("cycle_years"))
            if params["cycle_eps"] == "Auto":
                params["cycle_fall"] = number("cycle_fall", "Auto: EPS fell at least this % from an earlier high", 10, 95, 5)
                params["cycle_trend_cap"] = number("cycle_trend_cap", "Auto: and its trend growth is below, % a year", 0, 50, 1)
        params["growth_follow"] = number("growth_follow", "Auto rule: base growth as a share of trailing growth", 0, 2, 0.05)
        params["growth_floor"] = number("growth_floor", "Auto rule: base growth floor % (-100 = no limit)", -100, 0, 1)
        params["growth_cap"] = number("growth_cap", "Auto rule: base growth cap % (1000 = no limit)", 0, 1000, 5)
        params["base_margin_pts"] = number("base_margin_pts", "Auto rule: base net margin change, points", -50, 50, 0.5)
        params["fallback_yoy"] = number("fallback_yoy", "Trailing growth % when there is no revenue history", -90, 300, 1)
        params["fallback_margin"] = number("fallback_margin", "Net margin % when there is no net income", 0.5, 90, 0.5)
    with settings_panel("Risk weighting", expanded=False):
        show_model_equations("risk_weighting")
        for name in MODEL_SCENARIOS:
            key = f"weight_{name.lower()}"
            params[key] = number(key, f"{name} weight", 0, 100, 5)
        caption("Weights are rescaled to add up to 100%.")
    with settings_panel("Rate model", expanded=False):
        show_model_equations("rate_model")
        params["yield_source"] = st.radio(
            "Yield the stock is discounted at", ["Market", "Policy model"], key=model_param_key("yield_source"),
            horizontal=True,
            help="Market: the actual N-year Treasury yield (FRED), as analysts and DCF tools use; a forward policy rate "
                 "moves it by the model's weight. Policy model: the yield built from the Fed funds rate, the neutral "
                 "rate and the term premium below.")
        caption("The forward policy rate is under Forward assumptions.")
        params["yield_years"] = st.select_slider("Yield maturity N (years)", YIELD_MATURITIES,
                                                 key=model_param_key("yield_years"),
                                                 help="The yield the stock is valued against; 10 is the usual choice.")
        params["neutral_rate"] = number("neutral_rate", "Neutral policy rate %", 0, 10, 0.25,
                                        "Where the policy rate settles in the long run.")
        params["rate_half_life"] = number("rate_half_life", "Rate half-life, years", 0.25, 30, 0.25,
                                          "Years for half of a rate's gap to neutral to fade. Longer: a rate change "
                                          "reaches long yields more.")
        params["term_premium"] = number("term_premium", "Term premium %", -2, 5, 0.1,
                                        "Added to the model yield so it can be compared with the market's; it "
                                        "cancels out of the yield changes that move the P/E.")
        params["rate_pass_through"] = number("rate_pass_through", "Share of a yield change passed to the P/E", 0, 2, 0.1,
                                             "1: the stock's required return moves point for point with the yield. "
                                             "0 switches the rate model's effect off.")
    with settings_panel("Multiple builder", expanded=False):
        show_model_equations("multiple_builder")
        params["pe_basis"] = st.radio(
            "P/E basis", MODEL_PE_BASES, key=model_param_key("pe_basis"), horizontal=True,
            help="Trailing: the anchor is the P/E on the last four quarters' EPS. Forward: the P/E on the next four "
                 "quarters' EPS, the one most quotes use. The model's EPS is next year's, so Forward compares like "
                 "with like; Trailing favours a fast grower.")
        params["pe_lookback_years"] = st.select_slider("Own P/E look-back (years)", MODEL_LOOKBACKS,
                                                       key=model_param_key("pe_lookback_years"))
        params["anchor_source"] = st.radio(
            "Outside view of the P/E", ["Fundamentals", "Peers"], key=model_param_key("anchor_source"), horizontal=True,
            help="Fundamentals: the P/E the company's own revenue growth and gross margin justify at the day's "
                 "yield. Peers: the median P/E of the peers in the Stock settings.")
        params["peer_weight"] = number("peer_weight", "Share of the anchor from the outside view", 0, 1, 0.05,
                                       "The rest comes from the stock's own P/E history.")
        if params["anchor_source"] == "Fundamentals":
            params["growth_history_quarters"] = st.select_slider(
                "Growth history (quarters)", list(range(4, 21)) + [24, 28, 32, 40],
                key=model_param_key("growth_history_quarters"),
                help="The yearly revenue growth per share between the last 4 quarters and the 4 quarters ending this "
                     "many quarters earlier. 4: the last 4 quarters vs the 4 before; 12: over 3 years.")
            params["pe_growth_latest"] = st.radio(
                "Latest growth", ["Latest quarter", "4 quarters"], key=model_param_key("pe_growth_latest"),
                horizontal=True,
                help="Latest quarter: the last quarter's revenue per share against the same quarter a year ago, the "
                     "figure the market reacts to (moves with the price). 4 quarters: the last four quarters against "
                     "the four before, smoother but 2-3 quarters later.")
            params["quarter_base_effect"] = st.checkbox(
                "Latest quarter: skip a dipped year-ago quarter", key=model_param_key("quarter_base_effect"),
                help="When the year-ago quarter was a one-off dip (its growth 15 points or more below both quarters "
                     "either side, e.g. a lockdown quarter), the latest quarter is compared with two years ago "
                     "instead, as a yearly rate: "
                     "(Q / Q two years ago)^(1/2) - 1. Stops the bounce-back from reading as a growth spurt.")
            params["use_guidance"] = True  # always on: guidance in force replaces the latest growth
            params["pe_growth_latest_share"] = number(
                "pe_growth_latest_share", "Growth for the P/E: share of the latest growth", 0, 1, 0.1,
                "0: the history's growth a year only; 1: the latest year only; 0.5: halfway (less swayed by one "
                "odd year, quicker to see a change of pace).")
            params["latest_growth_quarters"] = int(number(
                "latest_growth_quarters", "Latest growth: average over releases", 1, 8, 1,
                "The latest quarter's growth against a year ago, averaged over this many releases. One quarter swings "
                "with timing (a launch, a big order); 2 keeps the pace with less noise (fair value moved 1.75x as much "
                "as the price on 132 stocks, 2015-2026, against 1.96x with 1). 1 = the last release only."))
            params["half_life_quarters"] = int(number(
                "half_life_quarters", "Growth half-life: average over releases", 1, 12, 1,
                "The half-life from the rules below, averaged over this many releases, so it moves gradually instead "
                "of jumping (2 to 6 years) when growth turns steady or negative. 1 = the latest release's rule (the "
                "default: averaging over 4 made the fair value no steadier on 132 stocks, 2015-2026)."))
            params["half_life_from_steadiness"] = st.checkbox(
                "Half-life from growth steadiness too", key=model_param_key("half_life_from_steadiness"),
                help="Steady growth (yearly growth varying by 2 points or less over the last 12 releases) earns a "
                     "half-life of up to 6 years, even with a low gross margin; the longer of the two counts.")
            params["market_implied_erp"] = st.checkbox(
                "Risk premium the market usually asks of this stock", key=model_param_key("market_implied_erp"),
                help="Each month-end, find the premium at which the fundamental P/E equals the market's P/E (close / "
                     "expected EPS); use its median over the look-back below. The model then respects how the "
                     "market usually prices the stock: a change in the yield moves the P/E, and the gap to the close "
                     "shows how far today's premium strays from the usual one. Off: the premium from the rule below.")
            if params["market_implied_erp"]:
                params["erp_lookback_years"] = st.select_slider("Usual premium look-back (years)", [1, 2, 3, 5, 10],
                                                                key=model_param_key("erp_lookback_years"))
                params["implied_erp_cap"] = number(
                    "implied_erp_cap", "Implied premium warning level %", 5, 100, 1,
                    "A close that implies a premium above this is flagged: the market doubts the model's EPS or growth.")
                params["erp_cap_applies"] = st.checkbox(
                    "Stop the implied premium at that level (cap)", key=model_param_key("erp_cap_applies"),
                    help="On: a month beyond the level counts as the level (the model before Dec 2026). Off: the "
                         "premium is solved as high as the close needs and only flagged.")
                params["skip_bounded_erp"] = st.checkbox(
                    "Leave months at the premium floor or cap out of the usual premium",
                    key=model_param_key("skip_bounded_erp"),
                    help="A month whose close needs a premium beyond the floor (-2%) or, when applied, the cap is not "
                         "measured, only beyond the range, so it would pull the median to the bound. Such months sit out while at "
                         "least half the usual minimum of measured months (6) remains.")
            params["erp_from_beta"] = st.checkbox(
                "Risk premium from beta", key=model_param_key("erp_from_beta"),
                help="The risk premium times the stock's adjusted beta to the S&P 500 (0.67 x raw + 0.33; SPY, "
                     "weekly, 3 years, as known on each day), within 2.5% and 8%.")
            params["fund_growth_floor"] = number("fund_growth_floor", "Growth floor %", -90, 0, 5)
            params["fund_growth_cap"] = number("fund_growth_cap", "Growth cap %", 0, 1000, 25,
                                               "High on purpose: some companies grow over 100% a year. The fade "
                                               "below keeps the P/E sensible for any growth.")
            params["equity_premium"] = number("equity_premium", "Equity risk premium %", 0, 15, 0.25,
                                              "Required return = the Rate model's N-year yield + this.")
            params["base_yield"] = number("base_yield", "Yield without rate data %", 0, 15, 0.25)
            params["terminal_growth"] = number("terminal_growth", "Growth after the growth years %", 0, 6, 0.25)
            params["reinvest_return"] = number(
                "reinvest_return", "Return on reinvested earnings %", 0, 100, 5,
                "Growth has to be paid for: each year the owners get the earnings less what next year's growth needs, "
                "payout = 1 - growth / this (at least 0). 20%: growing 10% a year keeps half of the earnings. "
                "0 = every dollar is paid out and growth is free (the model before Dec 2026). On 132 stocks, 2015-2026, "
                "20% made the fair value steadier (1.85x the price's moves, not 1.96x) and halved the months where the "
                "implied premium hit its cap or floor; 15% and 30% gave about the same.")
            params["growth_half_life_min"] = number("growth_half_life_min", "Growth half-life at a low gross margin, years",
                                                    0.25, 10, 0.25)
            params["growth_half_life_max"] = number("growth_half_life_max", "Growth half-life at a high gross margin, years",
                                                    0.25, 10, 0.25, "Years for half of the growth above the terminal "
                                                    "rate to fade. Longer: the growth lasts and is worth more.")
            params["gm_low"] = number("gm_low", "Low gross margin %", 0, 100, 5)
            params["gm_high"] = number("gm_high", "High gross margin %", 0, 100, 5)
            caption("The growth above the terminal rate fades, halving every half-life; the higher the gross "
                       "margin, the longer the half-life (pricing power). Examples at a 4.3% yield and a 60%+ gross "
                       "margin: 8% growth ≈ 19x, 30% ≈ 28x, 100% ≈ 71x, 200% ≈ 177x, 300% ≈ 340x; at an 18% gross "
                       "margin 100% growth ≈ 21x.")
        params["pe_floor"] = number("pe_floor", "P/E floor", 1, 100, 1)
        params["pe_cap"] = number("pe_cap", "P/E cap", 1, 1000, 10)
        caption("Forward P/E history (Forward basis): before the latest report, the forward EPS is the trailing "
                   "EPS grown by a share of its past year's growth, within a floor and cap, so the past P/E does not "
                   "know the EPS reported later. The data note under the title compares the rule with today's "
                   "analyst estimates.")
        params["history_growth_follow"] = number("history_growth_follow", "Share of past EPS growth expected", 0, 2, 0.05)
        params["history_growth_floor"] = number("history_growth_floor", "Expected growth floor %", -90, 0, 5)
        params["history_growth_cap"] = number("history_growth_cap", "Expected growth cap %", 0, 1000, 10,
                                              "High enough for a fast grower: with 40% a share whose EPS doubled "
                                              "would be valued as if growth stopped at 40%.")
        params["history_recovery"] = number("history_recovery", "Share of a slump expected back", 0, 1, 0.05,
                                            "When trailing EPS is below its 3-year average, this share of the gap is "
                                            "expected back (if that beats the growth rule), as the market does for a "
                                            "cyclical in a downturn. 0 switches it off.")
    with settings_panel("Triage gate", expanded=False):
        show_model_equations("triage_gate")
        params["materiality_eps_pct"] = number("materiality_eps_pct", "Smallest expected EPS effect %", 0, 50, 0.5,
                                               "Probability x impact of an event item must reach this to count.")
        params["materiality_pe"] = number("materiality_pe", "Smallest P/E effect, points", 0, 20, 0.25)
    peers = [symbol for symbol in dict.fromkeys(part.strip().upper() for part in peers_text.split(",")) if symbol and symbol != ticker]
    return ticker, years, peers, model_params(params)


def daily_forward_pe(symbol, valuation, earnings, rule=(0.5, -20.0, 100.0, 0.5)):
    """(forward P/E with no hindsight, (analysts' expected EPS growth %, the rule's) on the latest report).

    Close / analyst estimates from the latest report on; before it, close / the trailing EPS grown by ``rule``
    (share of the past year's EPS growth, floor %, cap %), not the EPS reported later, which the market did not know.
    """

    fiscal_year_end = load_fundamental_snapshot(symbol).get("nextFiscalYearEnd")
    fiscal_year_end = pd.to_datetime(fiscal_year_end, unit="s") if fiscal_year_end else None
    forward = forward_valuation(valuation, forward_eps(earnings, load_earnings_estimates(symbol),
                                                       fiscal_year_end=fiscal_year_end))
    reported = earnings["Reported EPS"].dropna() if earnings is not None and "Reported EPS" in earnings else pd.Series(dtype=float)
    last_report = reported.index.max() if len(reported) else None
    follow, floor, cap, recovery = rule
    pe = no_hindsight_forward_pe(valuation, forward, last_report, follow=follow, floor=floor, cap=cap, recovery=recovery)
    return pe, expected_growth_check(valuation, forward, last_report, follow=follow, floor=floor, cap=cap,
                                     recovery=recovery)


# ADRs whose results Yahoo only has under the home listing: ADR -> (home ticker, home currency). Per-share figures are
# converted with the ADR ratio (read off the prices) and the day's exchange rate; growth, margins and P/E need no
# conversion.
ADR_HOME_LISTINGS = {"ASMVY": ("0522.HK", "HKD"), "BESIY": ("BESI.AS", "EUR")}


def home_listing_results(ticker, adr_close, load_start, end):
    """(earnings per ADR in US$, home prices, home earnings, home fundamentals, source, note) for an ADR in
    ``ADR_HOME_LISTINGS``, or None when the home listing has no reported EPS."""

    if ticker not in ADR_HOME_LISTINGS:
        return None
    home, currency = ADR_HOME_LISTINGS[ticker]
    home_prices = load_data(home, load_start, end, "Daily")
    rate = load_data(f"{currency}USD=X", load_start, end, "Daily")
    home_earnings = load_earnings_data(home, load_start, end)
    if (home_prices.empty or rate.empty or "Close" not in home_prices or "Close" not in rate
            or "Reported EPS" not in home_earnings or home_earnings["Reported EPS"].notna().sum() < 4):
        return None
    usd = rate["Close"].dropna()
    usd.index = pd.DatetimeIndex(usd.index).tz_localize(None).normalize() if getattr(usd.index, "tz", None) else pd.DatetimeIndex(usd.index).normalize()
    both = pd.concat([adr_close.rename("adr"), home_prices["Close"].rename("home"), usd.rename("fx")], axis=1,
                     join="inner").dropna()
    if len(both) < 20:
        return None
    ratio = float((both["adr"] / (both["home"] * both["fx"])).tail(60).median())
    # A whole number of home shares per ADR when the prices point to one (3 for ASMPT, 1 for BESI).
    ratio = float(round(ratio)) if round(ratio) >= 1 and abs(ratio / round(ratio) - 1) < 0.05 else ratio
    on_day = usd.reindex(usd.index.union(pd.DatetimeIndex(home_earnings.index).normalize())).ffill().bfill()
    factor = pd.Series(on_day.reindex(pd.DatetimeIndex(home_earnings.index).normalize()).to_numpy(),
                       index=home_earnings.index) * ratio
    earnings = home_earnings.copy()
    for column in ["Reported EPS", "EPS Estimate"]:
        if column in earnings:
            earnings[column] = pd.to_numeric(earnings[column], errors="coerce") * factor
    fundamentals, _, source = load_quarterly_fundamentals(home, load_start, end)
    note = (f"results from the home listing {home} ({currency}), {ratio:g} share{'s' if ratio != 1 else ''} per ADR, "
            f"converted at each day's {currency}/USD rate")
    return earnings, home_prices, home_earnings, fundamentals, source, note


GUIDANCE_LOG = "https://raw.githubusercontent.com/kelvindev2017/backtester/data-log/"  # written by log_guidance.py


@st.cache_data(ttl=86400, show_spinner=False)
def load_guidance_log():
    """Guidance read from 8-K filings by the daily log: ``(rows, tickers read)``; empty when not reachable."""

    try:
        rows = pd.read_csv(GUIDANCE_LOG + "guidance_numbers.csv")
        read = set(pd.read_csv(GUIDANCE_LOG + "guidance_read.csv")["ticker"].astype(str))
        return rows, read
    except Exception:
        return pd.DataFrame(columns=GUIDANCE_COLUMNS), set()


@st.cache_data(ttl=7 * 86400, show_spinner=False)
def read_company_guidance(ticker):
    """Guidance read straight from a company's 8-K filings since 2012 (for a ticker the log has not read yet)."""

    import requests

    cik = get_sec_cik(ticker)
    if not cik:
        return pd.DataFrame(columns=GUIDANCE_COLUMNS)
    rows, _ = company_guidance(ticker, cik, requests.Session(), get_sec_user_agent(), since="2012-01-01")
    return pd.DataFrame(rows, columns=GUIDANCE_COLUMNS)


def load_company_guidance(ticker):
    """Company guidance for the model's guidance interface: the daily log's rows, or a direct read of the filings
    when the log has not covered the ticker. Empty when there is none (the model then holds reported values)."""

    rows, read = load_guidance_log()
    ticker = str(ticker).upper()
    if ticker in read:
        return rows[rows["ticker"].astype(str) == ticker].reset_index(drop=True)
    try:
        return read_company_guidance(ticker)
    except Exception:
        return pd.DataFrame(columns=GUIDANCE_COLUMNS)


@st.cache_data(ttl=86400, show_spinner=False)
def load_splits(symbol):
    """The share's split history from Yahoo; None when it cannot be read. Cached: it was a live call on every rerun."""

    try:
        return yf.Ticker(symbol).splits
    except Exception:
        return None


def load_model_inputs(ticker, years, peers, lookback_years, pe_basis="Trailing", history_rule=(0.5, -20.0, 100.0, 0.5)):
    """Prices, results by release date and the share's and peers' P/E for the model, with a note on what was found.

    With ``pe_basis`` Forward, ``own_pe`` and ``peer_pe`` are forward P/Es; with Trailing, ``own_pe`` is None (the
    model works it out from the quarters) and ``peer_pe`` is trailing.
    """

    today = pd.Timestamp(date.today())
    start = today - pd.DateOffset(years=years)
    # Extra history so the trailing sums, the year-on-year growth and the P/E look-back exist on the first day shown.
    load_start = (start - pd.DateOffset(years=lookback_years + 2)).strftime("%Y-%m-%d")
    end = today.strftime("%Y-%m-%d")
    prices = load_data(ticker, load_start, end, "Daily")
    if prices.empty or "Close" not in prices:
        return None
    earnings = load_earnings_data(ticker, load_start, end)
    fundamentals, _, source = load_quarterly_fundamentals(ticker, load_start, end)
    home = None
    if "Reported EPS" not in earnings or earnings["Reported EPS"].notna().sum() < 4:
        home = home_listing_results(ticker, prices["Close"], load_start, end)
    if home is not None:
        earnings, home_prices, home_earnings, fundamentals, source, home_note = home
        source = f"{source}; {home_note}"
    released = fundamentals_by_release_date(fundamentals, earnings)
    eps = earnings["Reported EPS"].dropna() if "Reported EPS" in earnings else pd.Series(dtype=float)
    release_dates = pd.DatetimeIndex(released.index) if len(released) else pd.DatetimeIndex([])
    eps_dates = pd.DatetimeIndex(eps.index) if len(eps) else pd.DatetimeIndex([])
    quarters = pd.DataFrame(index=release_dates.union(eps_dates))
    for column in ["Revenue", "Net_Income", "Gross_Profit", "Shares", *BUILD_UP_COLUMNS]:
        if column in released:
            quarters[column] = released[column]
    quarters["EPS"] = eps
    if "Shares" in quarters and quarters["Shares"].notna().any():
        # EPS from Yahoo is on today's split basis; put the share counts on it too.
        splits = load_splits(ADR_HOME_LISTINGS[ticker][0] if home is not None else ticker)
        adjusted = split_adjusted_shares(quarters["Shares"], splits)
        quarters["Shares"] = adjusted.reindex(quarters.index)
    forward = pe_basis == "Forward"
    # Analysts' EPS growth (next four quarters over the last four) is needed for the base case on either basis.
    if home is not None:
        # P/E and growth do not depend on the currency: work them out on the home listing.
        own_pe, growth_check = daily_forward_pe(ADR_HOME_LISTINGS[ticker][0],
                                                build_valuation_data(home_prices, home_earnings)[0], home_earnings,
                                                history_rule)
        own_pe.index = pd.DatetimeIndex(own_pe.index).normalize()
    else:
        own_pe, growth_check = daily_forward_pe(ticker, build_valuation_data(prices, earnings)[0], earnings, history_rule)
    own_pe = own_pe if forward else None
    peer_pe = {}
    for peer in peers:
        peer_prices = load_data(peer, load_start, end, "Daily")
        if peer_prices.empty or "Close" not in peer_prices:
            continue
        peer_earnings = load_earnings_data(peer, load_start, end)
        valuation = build_valuation_data(peer_prices, peer_earnings)[0]
        ratio = daily_forward_pe(peer, valuation, peer_earnings, history_rule)[0] if forward else valuation["Trailing_PE"]
        # A forward P/E without analyst estimates stops a year back: no use for today's anchor.
        if ratio.tail(10).notna().any() if forward else ratio.notna().any():
            peer_pe[peer] = ratio
    found = dict(eps_quarters=int(eps.notna().sum()),
                 revenue_quarters=int(quarters["Revenue"].notna().sum()) if "Revenue" in quarters else 0,
                 source=source, peers_found=list(peer_pe), peers_missing=[peer for peer in peers if peer not in peer_pe],
                 growth_check=growth_check)
    market = load_data(MARKET_SYMBOL, load_start, end, "Daily")
    market_close = market["Close"] if not market.empty and "Close" in market else pd.Series(dtype=float)
    return SimpleNamespace(close=prices["Close"], quarters=quarters, peer_pe=pd.DataFrame(peer_pe), own_pe=own_pe,
                           start=start, found=found, market_close=market_close)


def build_up_note(values, params):
    """What the EPS build-up ran on at the latest release, or why it could not run."""

    if params.get("eps_model") != "Build-up" or params.get("manual_eps", 0) > 0:
        return ""
    if values.get("bu_on", 0) != 1:
        return (" The EPS build-up has no inputs for this stock (SEC filings without operating income or share "
                "counts, e.g. a foreign filer), so the base EPS is the scaled reported EPS.")
    money = lambda name: values.get(name, np.nan) / 1e9
    tax = values.get("bu_tax_rate", np.nan)
    tax_text = f"{tax:.1f}%" if np.isfinite(tax) else f"{params['fallback_tax_rate']:g}% (fallback)"
    gaap = values.get("ebit_margin_gaap", np.nan)
    margin = f"{values.get('ebit_margin', np.nan):.1f}%"
    one_offs = values.get("bu_one_offs", np.nan)
    if params.get("exclude_one_offs", True) and np.isfinite(one_offs) and one_offs > 0:
        margin += f" (one-time costs of {one_offs / 1e9:,.2f}B left out)"
    if np.isfinite(gaap) and gaap < values.get("ebit_margin", np.nan) - 0.05:
        margin += f" (lifted from {gaap:.1f}% to the floor from the reported EPS: an untagged one-time cost)"
    return (f" EPS build-up (SEC filings, last 4 quarters): revenue {money('bu_revenue'):,.1f}B, EBIT margin "
            f"{margin}, net interest {money('bu_net_interest'):,.2f}B, tax {tax_text}, "
            f"preferred dividends {money('bu_preferred'):,.2f}B, diluted shares {values.get('bu_shares', np.nan) / 1e6:,.0f}M, "
            f"share creep {values.get('bu_creep_pct', np.nan):.1f}%, buybacks {money('bu_buybacks'):,.2f}B.")


def model_data_note(found, params):
    eps = (f"a typed-in trailing EPS of {params['manual_eps']:g}, held flat" if params["manual_eps"] > 0
           else f"{found['eps_quarters']} quarters of reported EPS")
    revenue = (f"{found['revenue_quarters']} quarters of revenue ({found['source']})" if found["revenue_quarters"]
               else f"no revenue history, so trailing growth is taken as {params['fallback_yoy']:g}% and the net margin "
                    f"as {params['fallback_margin']:g}%")
    basis = params["pe_basis"].lower()
    if params.get("anchor_source") == "Fundamentals":
        peers, missing = "the outside P/E from the company's growth and gross margin (no peers)", ""
    else:
        peers = (f"{basis} peer P/E from {', '.join(found['peers_found'])}" if found["peers_found"] else f"no {basis} peer P/E")
        missing = f" (nothing for {', '.join(found['peers_missing'])})" if found["peers_missing"] else ""
    note = f"Inputs found: {eps}; {revenue}; {peers}{missing}."
    analysts, rule = found.get("growth_check", (np.nan, np.nan))
    if np.isfinite(analysts) and np.isfinite(rule):
        note += (f" At the latest report analysts expect EPS growth of {analysts:+.0f}% over the next four quarters; "
                 f"the forward P/E history rule gives {rule:+.0f}%.")
    return note


def render_peer_pe(result):
    """Each peer's P/E against the anchor, so an odd anchor can be traced to the peer behind it."""

    peers = result.get("peer_pe")
    if peers is None or peers.empty or not len(peers.columns):
        return
    cap = result["params"]["peer_pe_max"]
    st.markdown("Peers' P/E")
    chart = peers.clip(upper=cap * 1.2).copy()
    chart["Median used (anchor)"] = result["daily"]["peer_anchor"]
    st.line_chart(chart, height=260)
    latest = peers.iloc[-1]
    caption(f"Each peer's P/E as the model sees it (shown up to {cap * 1.2:g}). A P/E above the cap "
               f"({cap:g}) rests on earnings near zero and sits out the median that day, like a loss. Today: "
               + ", ".join(f"{name} {value:.1f}x" if np.isfinite(value) else f"{name} n/a" for name, value in latest.items())
               + ".")


def render_model_inspector(result, block):
    """One block opened up: what it does, the parameters it owns and its input and output signals over time."""

    spec = MODEL_BLOCKS[block]
    values = latest_values(result)
    rate = "each earnings release" if spec["rate"] == "quarterly" else "each close"
    st.markdown(f"**{spec['title']}** · runs {rate}")
    caption(MODEL_BLOCK_NOTES[block])
    show_model_equations(block)
    worked = worked_equations(result, block)
    if worked:
        st.markdown("With the latest numbers:")
        for equation in worked:
            st.latex(r"\small " + equation)
    table = parameter_table(result, block)
    signals = pd.DataFrame(
        [{"Signal": MODEL_SIGNALS[name][1], "Direction": direction, "Latest": signal_text(values, name),
          "Updated": "quarterly" if MODEL_SIGNALS[name][0] == "quarterly" else "daily"}
         for direction, names in [("In", spec["inputs"]), ("Out", spec["outputs"])] for name in names])
    columns = st.columns(2)
    with columns[0]:
        st.markdown("Parameters")
        if table.empty:
            caption("This block has no parameters: it is logic only.")
        else:
            st.dataframe(table, hide_index=True, width="stretch",
                         column_config={"Value": st.column_config.NumberColumn(format="%.2f")})
    with columns[1]:
        st.markdown("Signals, latest value")
        if signals.empty:
            caption("No signals.")
        else:
            st.dataframe(signals, hide_index=True, width="stretch")
    fig = block_signals_figure(result, block, mobile=MOBILE)
    if fig is not None:
        show_chart(fig, width="stretch")
        caption("Inputs in the upper panels, outputs in the lower ones. A stepped line is a quarterly signal, "
                   "held between updates; a smooth line is recomputed every day.")
    if block == "multiple_builder":
        render_peer_pe(result)
    if block == "item_tracker":
        caption("The register itself, the stories and the parked items are under 'Risk and product register' below.")


def render_market_check(result):
    """What the close implies for each dial, and how far one step of the main dials moves the risk-adjusted fair value."""

    st.markdown("**Market check: what the price implies**")
    dials = implied_dials(result)
    if dials.empty:
        caption("No risk-adjusted fair value yet, so there is nothing to compare with the close.")
        return
    values = latest_values(result)
    above = values["model_price"] > values["close"]
    caption(
        f"The risk-adjusted fair value is {abs(values['residual_pct']):.0f}% {'above' if above else 'below'} the close. Each row "
        "holds everything else as it is and finds the value of that one dial that would make the risk-adjusted fair value equal "
        "the close. 'Plausible' means the needed value is inside the range such a dial normally takes. Dials that no "
        "value can match are named under the table, and a dial that does not move the price for this stock (the EPS "
        "haircut when the EPS is built up from GAAP profit) is left out. The P/E is plausible within a third below to half above the stock's "
        "own usual P/E, and is searched past your P/E cap ('Beyond your cap'). With through-cycle EPS, bear weight, "
        "growth and margin only move next year's share of the cycle average ('Little effect'). A parked item is "
        "tried too: a risk can only explain a risk-adjusted fair value that is too high, a product one that is too low.")
    # A dial with no needed value says nothing in the table's numbers: it is named under the table instead.
    unmatched = dials[dials["Needed"].isna()]
    matched = dials[dials["Needed"].notna()]
    if not matched.empty:
        st.dataframe(matched, hide_index=True, width="stretch", column_config={
            column: st.column_config.NumberColumn(format="%.1f") for column in ["Current", "Needed", "Change"]})
    if not unmatched.empty:
        caption("No value of these dials closes the gap on its own: "
                   + "; ".join(f"{row['Dial']} ({row['Read'][0].lower() + row['Read'][1:]})"
                               for row in unmatched.to_dict("records")) + ".")
    implied, applied = values.get("implied_premium_pct", np.nan), values.get("premium_pct", 0.0)
    if np.isfinite(implied):
        caption(f"Market premium: before any premium of yours, the close is {implied:+.0f}% from the model. "
                   + (f"You accept {applied:+.0f}% (Forward assumptions, P/E table). " if applied else
                      "You accept none (Forward assumptions, P/E table). ")
                   + "That premium is what the market pays for what the fundamentals and your forward guesses "
                     "do not explain; keep it apart rather than stretching growth to fit it.")
    steps = sensitivities(result)
    if steps:
        caption("One step of each main dial moves the risk-adjusted fair value by: "
                   + "; ".join(f"{name} {value:+,.2f}" for name, value in steps.items() if np.isfinite(value))
                   + ". Use the table to decide which assumption to look at again, not to fit the model to the "
                     "price: a model tuned until the gap is zero can only ever say the stock is fairly priced.")


def render_premium_model(result, ticker):
    """Part 1: the market premium calibrated on the stock's history (walk-forward). Part 2: today's close against
    it (a 2-3 year signal) and next quarter's price with a bear and a bull case. Returns the calibration ({} without)."""

    st.markdown(f"**Market premium model** · calibrated on {ticker}'s history")
    if result["params"]["anchor_source"] != "Fundamentals":
        caption("Needs the fundamental P/E: set the outside view to Fundamentals in the Multiple builder.")
        return {}
    calibration = calibrate(result)
    if not calibration:
        caption("Not enough history with reported EPS and revenue (about 2.5 years of month-ends with a "
                   "positive trailing EPS) to calibrate the premium.")
        return {}
    today, quality, record = calibration["today"], calibration["quality"], calibration["record"]
    tiles = st.columns(2 if MOBILE else 4)
    tiles[0].metric("Market trailing P/E", f"{today['actual_pe']:.1f}x")
    tiles[1].metric("Justified by fundamentals", f"{today['justified_pe']:.1f}x")
    tiles[2 % len(tiles)].metric("Premium: market / explained",
                                 f"{today['premium_pct']:+.0f}% / {today['explained_premium_pct']:+.0f}%")
    tiles[3 % len(tiles)].metric("Valuation, 2-3 year signal", today["side"].capitalize(),
                                 f"{today['gap_pct']:+.0f}% vs fair {today['fair_price']:,.2f}", delta_color="inverse")
    horizon = today["horizon"].strftime("%d %b %Y")
    st.markdown(f"**Next quarter** · to {horizon}")
    cases = st.columns(3)
    for column, (label, key) in zip(cases, [("Bear", "bear"), ("Base", "base"), ("Bull", "bull")]):
        value = today[key]
        column.metric(label, f"{value:,.2f}" if np.isfinite(value) else "n/a",
                      f"{(value / today['close'] - 1) * 100:+.1f}%" if np.isfinite(value) else None)
    caption(
        f"Base: today's close grown by a quarter of the {today['growth']:.1f}% yearly growth; the premium is assumed "
        "to stay where it is (in a check on 39 large US stocks it did not drift back within a quarter, and forecasts "
        "that assumed it would were worse than 'no change'). Bear and bull: the 20th and 80th percentile of this "
        f"forecast's past errors for {ticker}. Walk-forward over {quality['months']} month-ends: off by a median "
        f"{quality['price_error_pct']:.1f}% against {quality['naive_error_pct']:.1f}% for 'no change'; direction "
        f"right {quality['direction_hit']:.0%}; the band, set each month from errors already known then, held "
        f"{quality['band_coverage']:.0%} of {quality['band_months']} outcomes (60% if it is honest).")
    caption(
        "Valuation: today's premium against the one the fundamentals explain (revenue growth, its change of pace, the "
        f"gross-margin trend, the net margin, EPS growth; explained to within a median {quality['premium_error_pct']:.0f}% "
        "walk-forward). Across 39 large US stocks (2016-2026) the gap said nothing about the next quarter or year; over "
        "2-3 years the cheapest fifth of months beat the richest by 4-6 points. Read it as a slow signal, and check "
        "its record for this stock below.")
    show_chart(premium_figure(calibration, ticker, mobile=MOBILE), width="stretch")
    with st.expander(f"Has rich or cheap worked for {ticker}?"):
        if record.empty:
            caption("Too little history to tell.")
        else:
            st.dataframe(record, hide_index=True, width="stretch", column_config={
                "Cheapness vs return (corr)": st.column_config.NumberColumn(format="%+.2f"),
                "Cheapest fifth %": st.column_config.NumberColumn(format="%+.1f"),
                "Richest fifth %": st.column_config.NumberColumn(format="%+.1f"),
                "All months %": st.column_config.NumberColumn(format="%+.1f")})
            caption("For each horizon: how the cheapness (market premium below the explained one) went with the "
                       "return that followed, and the average return after the cheapest and the richest fifth of "
                       "month-ends. A positive correlation and cheap beating rich mean the signal has worked here; "
                       "overlapping months make the numbers look surer than they are.")
    if not calibration["coefficients"].empty:
        with st.expander("What explains the premium"):
            st.dataframe(calibration["coefficients"], hide_index=True, width="stretch",
                         column_config={"Today": st.column_config.NumberColumn(format="%.1f"),
                                        "Effect of +1 st. dev. on premium %": st.column_config.NumberColumn(format="%+.1f")})
            caption("A ridge regression on the stock's own history, refitted with all months. Effects are per "
                       "standard deviation of each feature; features that never moved are left out.")
    return calibration


@st.cache_data(ttl=86400, show_spinner=False)
def load_owner_states(ticker):
    """Results for the owner-earnings value: (states, source). ``source`` is "SEC" (every 10-Q and 10-K as it stood on
    its filing date, share counts on today's split basis) or "Yahoo" (the last 4-5 fiscal years, for a foreign filer;
    per share of the listing the results belong to). Raises when neither has them, so a failure is not cached."""

    try:
        cik = get_sec_cik(ticker)
        states = filing_states(sec_request_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")) if cik else None
    except Exception:
        states = None
    if states is not None and known_row(states, pd.Timestamp(date.today())) is not None and states["Net_Income"].notna().any():
        states["Shares"] = current_shares(states, load_splits(ticker))
        return states, "SEC"
    stock = yf.Ticker(ADR_HOME_LISTINGS[ticker][0] if ticker in ADR_HOME_LISTINGS else ticker)
    info = {}
    for _ in range(2):  # Yahoo's quote now and then fails with "Invalid Crumb": try once more
        try:
            info = stock.info or {}
        except Exception:
            info = {}
        if info.get("marketCap"):
            break
    price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose")
    if not info.get("marketCap") or not price:
        raise ValueError(f"no market value for {ticker}")
    currency = info.get("currency") or "USD"
    reporting = info.get("financialCurrency") or currency
    fx = 1.0
    if reporting.upper() != currency.upper():
        fx = float(yf.Ticker(f"{reporting.upper()}{currency.upper()}=X").history(period="10d")["Close"].dropna().iloc[-1])
    states = statement_states(first_available_statement(stock, ["income_stmt", "financials"]),
                              first_available_statement(stock, ["cashflow", "cash_flow"]),
                              first_available_statement(stock, ["balance_sheet", "balancesheet"]),
                              # The share count the price is per (an ADR can stand for several shares).
                              fx, float(info["marketCap"]) / float(price))
    if states.empty:
        raise ValueError(f"no yearly statements for {ticker}")
    states.attrs["home_price"] = float(price) if ticker in ADR_HOME_LISTINGS else None
    return states, "Yahoo"


def owner_settings(ticker):
    """The owner-earnings value's settings for the ticker (own boxes per ticker, like the model's)."""

    for name, value in OWNER_DEFAULTS.items():
        st.session_state.setdefault(model_param_key(name, ticker), value)

    def number(name, label, low, high, step, help=None):
        return st.number_input(label, min_value=float(low), max_value=float(high), step=float(step),
                               key=model_param_key(name, ticker), help=help)

    with settings_panel("Owner-earnings value", expanded=False):
        caption("The second opinion next to the market premium model. These settings do not change the other model. The "
                "backtest used the defaults; other values are untested.")
        number("ov_equity_premium", "Return asked above the yield, points", 0, 15, 0.25)
        number("ov_min_return", "Lowest return to accept %", 0, 20, 0.5,
               "Keeps a near-zero interest rate from making everything look cheap.")
        number("ov_inflation", "Inflation and growth for ever %", 0, 6, 0.25,
               "Raises what it costs to replace old assets, and is how fast earnings grow in the end.")
        number("ov_growth_cap", "Starting growth at most %", 0, 100, 5)
        number("ov_growth_swing", "Bear / bull: growth less / more by % of itself", 0, 100, 10)
        number("ov_margin_swing", "Bear / bull: owner margin, standard deviations", 0, 3, 0.25,
               "The swing of the company's own yearly margins. Higher: a wider range and a lower price before it counts as cheap.")
        number("ov_roic_cap", "Return on new capital at most %", 5, 200, 5)
        number("ov_roic_half_life", "Years until half of the extra return is gone", 1, 50, 1,
               "Competition pulls the return on capital towards the return owners ask.")
    return owner_params({name: st.session_state[model_param_key(name, ticker)] for name in OWNER_DEFAULTS})


def render_owner_value(result, ticker, market_yield, calibration, params):
    """The owner-earnings value beside the market premium model: value range, what the price asks for, whether the two
    models agree, and the backtest of that agreement."""

    st.markdown("**Owner-earnings value** · a second opinion that never looks at the price")
    try:
        with st.spinner("Reading the filings for the owner earnings..."):
            states, source = load_owner_states(ticker)
    except Exception:
        caption("No cash flow and balance sheet history for this ticker from the SEC or Yahoo just now, so there is no "
                "owner-earnings value.")
        return
    inputs = value_inputs(states, params)
    inputs["shares"] = states["Shares"]
    close = result["daily"]["close"].dropna()
    if close.empty:
        return
    today = close.index[-1]
    if states.attrs.get("home_price"):
        # Results and price of the home listing; the value is carried over to the ADR by the ratio of the two prices.
        inputs["shares"] = inputs["shares"] * states.attrs["home_price"] / float(close.iloc[-1])
    age = 200 if source == "SEC" else 550
    row = known_row(inputs, today + pd.Timedelta(days=1), age)
    yields = market_yield if market_yield is not None else pd.Series(dtype=float)
    month_ends = close.groupby(close.index.to_period("M")).tail(1).index
    history = value_history(inputs, month_ends, close, yields, params, age)
    now = history.iloc[-1]
    if row is None or not np.isfinite(now["base"]):
        caption(f"The owner-earnings value needs {('the last three years of filings with' if source == 'SEC' else 'four fiscal years of')} "
                "revenue, profit, depreciation and assets; some are missing here (banks and insurers do not have them).")
        return
    price = float(close.iloc[-1])
    asked = required_return(float(yields.dropna().iloc[-1]) if len(yields.dropna()) else np.nan, params)
    earned, needed = expected_return(row, price, params), implied_growth(row, price, asked - params["ov_equity_premium"], params)
    tiles = st.columns(2 if MOBILE else 4)
    tiles[0].metric("Base value per share", f"{now['base']:,.2f}", f"{(now['base'] / price - 1) * 100:+.0f}% vs close {price:,.2f}")
    tiles[1].metric("Cheap below / expensive above", f"{now['bear']:,.2f} / {now['bull']:,.2f}")
    tiles[2 % len(tiles)].metric("Return at this price", f"{earned:.1f}% a year" if np.isfinite(earned) else "under 4% a year",
                                 f"{earned - asked:+.1f} points vs the {asked:.1f}% asked" if np.isfinite(earned) else
                                 f"-{asked:.1f}% asked", delta_color="normal")
    tiles[3 % len(tiles)].metric("Growth this price needs", f"{needed:+.0f}% a year" if np.isfinite(needed) else "n/a",
                                 f"has grown {row['growth']:+.0f}% a year", delta_color="off", delta_arrow="off")
    market = calibration.get("today") if calibration else None
    owner_text = f"owner value **{OWNER_ZONES[now['zone']].lower()}**"
    if market is None:
        st.markdown(f"The market premium model has no opinion; {owner_text}.")
    else:
        both = market["side"] == "cheap" and now["zone"] == "cheap"
        agree = both or (market["side"] == "rich" and now["zone"] in ("full", "expensive"))
        st.markdown(f"Market model **{market['side']}**, {owner_text}: "
                    + ("**both say cheap.** That has no proven edge: see the backtest below." if both else "both say it is not cheap." if agree else "**they disagree.**"))
    caption("What owners could take out each year, valued without ever using the share price, so it can say the whole "
            "market is dear. The market premium model above only says whether this stock is cheap against how it is usually priced. "
            "The range is as wide as the company's own margin swings: an unpredictable business needs a lower price to count as cheap. "
            + ("Growth cannot explain this price: new investment earns too little, or no growth is enough. " if not np.isfinite(needed) and price > now["base"] else "")
            + ("" if source == "SEC" else f"**The results end on {states.at[row.name, 'Period_End']:%d %b %Y}**: Yahoo's last fiscal year, as "
               "there are no SEC quarterly filings. A recovery or slump since then is not in this value. There is no filing-date "
               "history to backtest either. ") + "An estimate from stated assumptions, not investment advice.")
    if source == "SEC" and history["base"].notna().sum() >= 6:
        gap = calibration["history"]["premium"] - calibration["history"]["explained_premium"] if calibration else pd.Series(dtype=float)
        gap = gap.reindex(history.index)
        history["group"] = signal_group((gap < 0).astype(object).where(gap.notna(), None),
                                        history["zone"].eq("cheap").astype(object).where(history["zone"].notna(), None))
        st.markdown(f"**{ticker} close against its owner-earnings value**")
        show_chart(owner_value_figure(history, mobile=MOBILE), width="stretch")
        caption("Each month uses only the figures filed by then, and that month's interest rate. Green dots: months in "
                "which both models said cheap.")
    with st.expander("How the owner earnings are worked out"):
        st.dataframe(breakdown_table(row), hide_index=True, width="stretch",
                     column_config={"Per share": st.column_config.NumberColumn(format="%.2f")})
        caption(f"Twelve months to {states.at[row.name, 'Period_End']:%d %b %Y}, filed {row.name:%d %b %Y}." if source == "SEC" else "Last fiscal year.")
        st.markdown("\n".join([
            f"- **Upkeep:** the assets are about {row['asset_age']:.0f} years old on average, so replacing them costs more than "
            f"their depreciation at {params['ov_inflation']:g}% inflation. Never more than the company really spends."
            if np.isfinite(row["asset_age"]) else "- **Upkeep:** depreciation raised for inflation, never more than the company really spends.",
            f"- **Normal margin:** {row['margin_normal']:.1f}% of revenue, halfway between the last year ({row['owner_margin']:.1f}%) and "
            f"the average of {row['margin_years']:.0f} years ({row['margin_average']:.1f}%). Its swing is ±{row['margin_swing']:.1f} points.",
            f"- **Return on capital:** {row['roic']:.0f}% on the owners' share of plant and working capital. "
            f"{'Above' if row['roic'] > asked else 'Below'} the {asked:.1f}% asked, so growth {'adds' if row['roic'] > asked else 'destroys'} value.",
            f"- **Net debt:** {row['net_debt'] / (row['revenue'] * row['margin_normal'] / 100):.1f} years of owner earnings."
            if row["net_debt"] > 0 and row["margin_normal"] > 0 else "- **Net debt:** more cash than debt." if row["net_debt"] <= 0 else
            "- **Net debt:** there are no owner earnings to pay it from."]))
    with st.expander("Backtest: is it better when both say cheap?"):
        render_owner_backtest(history if "group" in history else None, close, ticker, params)


def render_owner_backtest(history, close, ticker, params):
    """The result on many stocks, then this stock's own months."""

    st.markdown(STUDY["headline"])
    st.dataframe(study_table(), hide_index=True, width="stretch",
                 column_config={"Group": st.column_config.TextColumn("Group", pinned=True)})
    caption(STUDY["notes"])
    if params != owner_params():
        caption("You changed the settings of the owner-earnings value: the result above is for the defaults.")
    if history is None or history["group"].notna().sum() == 0:
        caption(f"{ticker} has no months here in which both models had an opinion. Raise History (years) in the settings.")
        return
    record = own_record(history.join(later_returns(close, history.index)))
    st.markdown(f"**{ticker}'s own months**")
    st.dataframe(record, hide_index=True, width="stretch", column_config={
        column: st.column_config.NumberColumn(format="%+.1f") for column in record.columns if "later" in column})
    caption(f"Average price change after each month-end, without dividends, over the {len(history)} months shown. One stock has too "
            "few separate periods to prove anything; overlapping months make it look surer than it is.")


RULE_PARAMS = ("half_life_from_steadiness", "erp_from_beta")


def render_model_check(result, inputs, rerun_with):
    """Where the model is likely off for this stock, and settings worked out from its data, ready to apply.

    ``rerun_with(params)`` runs the model again with other parameters, to preview what the suggestions do.
    """

    beta = market_beta(inputs.close, getattr(inputs, "market_close", None))
    analysts = inputs.found.get("growth_check", (np.nan, np.nan))[0]
    checks = model_checks(result, beta, analysts)
    proposed = suggestions(result, beta, analysts)
    fixes = int((checks["Level"] == "Fix").sum()) if not checks.empty else 0
    label = (f"Model check: {len(checks)} thing{'s' if len(checks) != 1 else ''} to look at"
             + (f", {fixes} to fix" if fixes else "") if len(checks) else "Model check: nothing stands out")
    with st.expander(label, expanded=bool(fixes)):
        if not checks.empty:
            st.dataframe(checks, hide_index=True, width="stretch")
        if proposed.empty:
            caption("No suggestions: the settings already match what the data points to.")
            return
        st.markdown("**Suggestions** (from the stock's own data, never from its price)")
        st.dataframe(proposed[["Label", "Why"]], hide_index=True, width="stretch")

        def shown(row, value):
            return ("on" if value else "off") if row["Parameter"] in RULE_PARAMS else f"{value:g}"

        changes = pd.DataFrame([{"Setting": row["Label"], "From": shown(row, row["Current"]), "To": shown(row, row["Suggested"]),
                                 "Applies to": row["Applies to"]} for row in proposed.to_dict("records")])
        before, after = latest_values(result), latest_values(rerun_with(suggested_params(result["params"], proposed)))
        for name, label_text, digits in [("acceptable_pe", "Risk-adjusted P/E", 1), ("model_price", "Risk-adjusted fair value", 2)]:
            changes = pd.concat([changes, pd.DataFrame([{
                "Setting": f"= {label_text}", "From": f"{before.get(name, np.nan):,.{digits}f}",
                "To": f"{after.get(name, np.nan):,.{digits}f}", "Applies to": "result today"}])], ignore_index=True)
        st.markdown("**What Apply changes**")
        st.dataframe(changes, hide_index=True, width="stretch")
        if st.button("Apply the suggestions", key="model_apply_suggestions_btn",
                     help="Sets them in the settings (rules in the Multiple builder, forward values under Forward "
                          "assumptions), where you can still change or switch off each one."):
            for row in proposed.to_dict("records"):
                value = row["Suggested"]
                st.session_state[model_param_key(row["Parameter"])] = (
                    bool(value) if row["Parameter"] in RULE_PARAMS else float(value))
            log_model_change([f"{row['Label']}: {shown(row, row['Current'])} -> {shown(row, row['Suggested'])} (suggested)"
                              for row in proposed.to_dict("records")], st.session_state.get("model_last_price"))
            bump_forward_version()
            st.rerun()
        caption("Rules apply to every quarter, because they use only what was known at the time; forward guesses "
                   "apply from the latest release. Starting points, not answers: the market price is kept out on "
                   "purpose, so whatever gap is left shows up as the market premium.")


def render_now_and_forward(result):
    """What the forward assumptions do: each step now (today's data) and forward (with the assumptions)."""

    table = now_and_forward(result)
    if table.empty:
        return
    st.markdown("**Model vs risk-adjusted**")
    numbers = [column for column in table.columns if column != "Step"]
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={column: st.column_config.NumberColumn(format="%.2f") for column in numbers})
    caption("Read left to right, one change at a time. Model: the last four quarters' clean EPS with no growth or margin "
               "change, no register items, at today's policy rate. +Growth: the forward EPS (next four quarters from the growth "
               "and margin cases and their weights, plus register EPS items) swapped in; rates and P/E stay the model's. "
               "Risk-adjusted: the risk changes applied on top (forward rate and yield, risk premium, register P/E points, "
               "P/E cap). Growth change = +Growth - Model; Risk change = Risk-adjusted - +Growth; Total change = both.")
    lines = growth_step_equations(table)
    if lines:
        st.markdown("\n".join(f"- {line}" for line in lines))


def street_view_inputs(result, inputs, ticker):
    """(eps quarters, revenue quarters, model inputs, analyst inputs, note) for the model vs analysts table."""

    quarters = inputs.quarters
    eps_past = quarters["EPS"].dropna() if "EPS" in quarters else pd.Series(dtype=float)
    revenue_past = quarters["Revenue"].dropna() if "Revenue" in quarters else pd.Series(dtype=float)
    values = latest_values(result)
    required = values.get("model_yield", np.nan) + values.get("pe_erp", np.nan)
    model = {"expected_eps": values.get("held_eps", np.nan), "fair_value": values.get("model_price", np.nan),
             "required_return": required, "revenue_growth": values.get("growth_base", np.nan)}
    source, scale, note = ticker, 1.0, ""
    estimates = load_earnings_estimates(ticker)
    targets = load_price_targets(ticker)
    adr_scale = np.nan
    if ticker in ADR_HOME_LISTINGS:
        # ADR close / home close = home shares per ADR x exchange rate: turns a home figure per share into one per ADR.
        home = ADR_HOME_LISTINGS[ticker][0]
        end = pd.Timestamp(date.today())
        home_close = load_data(home, (end - pd.Timedelta(days=30)).strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"), "Daily")
        both = pd.concat([inputs.close.rename("adr"), home_close["Close"].rename("home")] if "Close" in home_close
                         else [inputs.close.rename("adr")], axis=1, join="inner").dropna()
        if "home" in both and len(both):
            adr_scale = float(both["adr"].iloc[-1] / both["home"].iloc[-1])
        if np.isfinite(adr_scale) and (estimates.empty or "avg" not in estimates or estimates["avg"].isna().all()
                                       or not targets):
            # Yahoo keeps the analysts under the home listing: per home share in its currency.
            source, scale = home, adr_scale
            estimates, targets = load_earnings_estimates(home), load_price_targets(home)
            note = f" Analysts' EPS and price targets are {home}'s, converted per ADR at today's prices (x{scale:.3f})."
    fiscal_year_end = load_fundamental_snapshot(source).get("nextFiscalYearEnd")
    fiscal_year_end = pd.to_datetime(fiscal_year_end, unit="s") if fiscal_year_end else None
    revenue_estimates = load_revenue_estimates(ticker)
    if revenue_estimates.empty and source != ticker:
        revenue_estimates = load_revenue_estimates(source)
    analysts = {"eps": analyst_quarters(estimates, eps_past, fiscal_year_end, scale),
                "revenue": analyst_quarters(revenue_estimates, revenue_past, fiscal_year_end),
                "target_mean": float(targets["mean"]) * scale if targets.get("mean") else np.nan,
                "target_low": float(targets["low"]) * scale if targets.get("low") else np.nan,
                "target_high": float(targets["high"]) * scale if targets.get("high") else np.nan}
    counts = estimates["numberOfAnalysts"] if "numberOfAnalysts" in estimates else pd.Series(dtype=float)
    analysts["count"] = int(counts.max()) if len(counts) and counts.notna().any() else None
    # Net profit = EPS x shares in the revenue's currency (an ADR's EPS is per ADR in US$; its results are the home's).
    shares = quarters["Shares"].dropna() if "Shares" in quarters else pd.Series(dtype=float)
    net_income = quarters["Net_Income"].dropna() if "Net_Income" in quarters else pd.Series(dtype=float)
    units = 1 / adr_scale if np.isfinite(adr_scale) else 1.0
    if not len(shares) and len(net_income) >= 4 and len(eps_past) >= 4 and eps_past.tail(4).sum() > 0:
        # No share count (e.g. a home listing's results): the shares the reported profit and EPS imply.
        shares = pd.Series([net_income.tail(4).sum() / (eps_past.tail(4).sum() * units)])
    profit = {"shares": float(shares.iloc[-1]) if len(shares) else np.nan,
              "eps_to_revenue_units": units, "net_income": list(net_income),
              "gross_profit": list(quarters["Gross_Profit"].dropna()) if "Gross_Profit" in quarters else []}
    return list(eps_past), list(revenue_past), model, analysts, note, profit


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_textbook_statements(symbol):
    """Yahoo's cash flow and balance sheet figures for the textbook models, in the reporting currency, with the
    exchange rate to the price's currency and the share count the price is per; raises when Yahoo has nothing (so a
    failure is not cached)."""

    stock = yf.Ticker(symbol)
    quarterly_cash = first_available_statement(stock, ["quarterly_cashflow", "quarterly_cash_flow"])
    yearly_cash = first_available_statement(stock, ["cashflow", "cash_flow"])
    balance = first_available_statement(stock, ["quarterly_balance_sheet", "quarterly_balancesheet"])
    if balance.empty:
        balance = first_available_statement(stock, ["balance_sheet", "balancesheet"])
    income = first_available_statement(stock, ["quarterly_income_stmt", "quarterly_financials"])
    yearly_income = first_available_statement(stock, ["income_stmt", "financials"])

    def fcf(statement):
        free = extract_statement_row(statement, ["Free Cash Flow"])
        operating = extract_statement_row(statement, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
        capex = extract_statement_row(statement, ["Capital Expenditure", "Purchase Of PPE"]).abs()
        return free.combine_first(operating - capex.reindex(operating.index)).dropna()

    def last(statement, names):
        row = extract_statement_row(statement, names).dropna()
        return float(row.iloc[-1]) if len(row) else np.nan

    quarterly_fcf, yearly_fcf = fcf(quarterly_cash), fcf(yearly_cash)
    if balance.empty and quarterly_fcf.empty and yearly_fcf.empty:
        raise ValueError(f"Yahoo returned no statements for {symbol}")
    dividends_q = extract_statement_row(quarterly_cash, ["Cash Dividends Paid", "Common Stock Dividend Paid"]).dropna()
    income_q = extract_statement_row(income, ["Net Income Common Stockholders", "Net Income"]).dropna()
    if len(dividends_q) >= 4 and len(income_q) >= 4:
        dividends, net_income, payout_basis = float(dividends_q.tail(4).sum()), float(income_q.tail(4).sum()), "last 4 quarters"
    else:
        dividends = last(yearly_cash, ["Cash Dividends Paid", "Common Stock Dividend Paid"])
        net_income = last(yearly_income, ["Net Income Common Stockholders", "Net Income"])
        payout_basis = "last fiscal year"
    info = {}
    for _ in range(2):  # Yahoo's quote now and then fails with "Invalid Crumb": try once more
        try:
            info = stock.info or {}
        except Exception:
            info = {}
        if info.get("sharesOutstanding") or info.get("impliedSharesOutstanding"):
            break
    if not (info.get("sharesOutstanding") or info.get("impliedSharesOutstanding")):
        raise ValueError(f"Yahoo returned no share count for {symbol}")
    currency, reporting = info.get("currency") or "USD", info.get("financialCurrency") or info.get("currency") or "USD"
    fx = 1.0
    if reporting.upper() != currency.upper():
        rates = yf.Ticker(f"{reporting.upper()}{currency.upper()}=X").history(period="10d")
        fx = float(rates["Close"].dropna().iloc[-1]) if not rates.empty else np.nan
    shares = info.get("sharesOutstanding") or info.get("impliedSharesOutstanding")
    return {
        "quarterly_fcf": quarterly_fcf, "yearly_fcf": yearly_fcf,
        "equity": last(balance, ["Common Stock Equity", "Stockholders Equity"]),
        "debt": last(balance, ["Total Debt"]),
        "cash": last(balance, ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"]),
        "dividends": dividends, "net_income": net_income, "payout_basis": payout_basis,
        "currency": currency, "reporting_currency": reporting, "fx": fx,
        "shares": float(shares) if shares else np.nan,
    }


def textbook_settings(ticker):
    """The textbook models' settings for the ticker (own boxes per ticker, like the model's)."""

    for name, value in textbook.TEXTBOOK_DEFAULTS.items():
        st.session_state.setdefault(model_param_key(name, ticker), value)
    key = lambda name: model_param_key(name, ticker)
    with settings_panel("Textbook models", expanded=False):
        caption("Settings of the textbook DCF and residual income models shown under Model vs analysts. They do not "
                "change this app's own model.")
        st.selectbox("Stage-1 growth from", textbook.GROWTH_SOURCES, key=key("tb_growth_source"))
        st.number_input("Typed-in stage-1 growth %", -50.0, 100.0, step=0.5, key=key("tb_growth"))
        st.number_input("Growth cap ± %", 0.0, 100.0, step=1.0, key=key("tb_growth_cap"))
        st.number_input("Years at stage-1 growth", 0, 20, step=1, key=key("tb_high_years"))
        st.number_input("Years fading to terminal growth", 0, 20, step=1, key=key("tb_fade_years"))
        st.number_input("Terminal growth %", -2.0, 6.0, step=0.25, key=key("tb_terminal_growth"))
        st.selectbox("Free cash flow base", textbook.FCF_BASES, key=key("tb_fcf_base"))
        st.number_input("Cost of debt spread over the yield %", 0.0, 15.0, step=0.25, key=key("tb_debt_spread"))
        st.number_input("Tax rate %", 0.0, 50.0, step=1.0, key=key("tb_tax_rate"))
        st.number_input("Residual income persistence (0-1)", 0.0, 1.0, step=0.05, key=key("tb_persistence"))
    return {name: st.session_state[key(name)] for name in textbook.TEXTBOOK_DEFAULTS}


def textbook_inputs_table(rows):
    """Inputs as text with the colour code: brown from the company's reports, grey analysts', default the model's."""

    colors = {textbook.REPORT: REPORT_COLOR, textbook.ANALYST: ANALYST_COLOR}
    table = pd.DataFrame([{"Input": name, "Value": value} for name, value, _ in rows])
    styles = pd.DataFrame("", index=table.index, columns=table.columns)
    for at, (_, _, kind) in enumerate(rows):
        styles.at[at, "Value"] = f"color: {colors[kind]}" if kind in colors else ""
    st.dataframe(table.style.apply(lambda _: styles, axis=None), hide_index=True, width="stretch",
                 column_config={"Input": st.column_config.TextColumn("Input", pinned=True),
                                "Value": st.column_config.TextColumn("Value", alignment="right")})


def render_textbook_models(result, ticker, settings):
    """Textbook DCF and residual income fair values beside the model's, each with its equations and numbers."""

    values = latest_values(result)
    close = values.get("close", np.nan)
    model_price = values.get("model_price", np.nan)
    yield_pct, erp = values.get("model_yield", np.nan), values.get("pe_erp", np.nan)
    st.markdown("**Textbook models for comparison**")
    try:
        data = load_textbook_statements(ticker)
    except Exception:
        data = None
    if data is None or not np.isfinite(yield_pct) or not np.isfinite(erp):
        caption("Yahoo returned no cash flow, balance sheet or share count for this ticker just now, or the model has no yield "
                "and risk premium, so the textbook models cannot run. Reload the page later to try again.")
        return
    fx, shares = data["fx"], data["shares"]
    if not np.isfinite(shares) or shares <= 0 or not np.isfinite(fx):
        caption("Yahoo has no share count or exchange rate for this ticker, so the textbook models cannot be put per share.")
        return
    growth_source = settings["tb_growth_source"]
    analyst = next_year_eps_growth(ticker) if growth_source == textbook.GROWTH_SOURCES[1] else None
    stage1, growth_kind, growth_note = textbook.stage1_growth(
        growth_source, values.get("growth_base", np.nan), analyst * 100 if analyst is not None else np.nan,
        float(settings["tb_growth"]), float(settings["tb_growth_cap"]))
    high, fade = int(settings["tb_high_years"]), int(settings["tb_fade_years"])
    terminal = float(settings["tb_terminal_growth"])
    path = textbook.growth_path(stage1, terminal, high, fade)
    if not path:
        caption("Set at least one forecast year in the Textbook models settings.")
        return

    # DCF on free cash flow to the firm, discounted at the WACC.
    fcf_total, fcf_basis = textbook.base_fcf(data["quarterly_fcf"], data["yearly_fcf"], settings["tb_fcf_base"])
    fcf0 = textbook.per_share(fcf_total, fx, shares)
    debt = textbook.per_share(data["debt"], fx, shares)
    cash = textbook.per_share(data["cash"], fx, shares)
    net_debt = (debt if np.isfinite(debt) else 0.0) - (cash if np.isfinite(cash) else 0.0)
    cost_equity = textbook.cost_of_equity(yield_pct, erp)
    rate, cost_debt, we, wd = textbook.wacc(close, debt, cost_equity, yield_pct, float(settings["tb_debt_spread"]),
                                            float(settings["tb_tax_rate"]))
    dcf = textbook.dcf_value(fcf0, path, rate, terminal, net_debt)
    common = {"yield": yield_pct, "erp": erp, "cost_equity": cost_equity, "high_years": high, "fade_years": fade,
              "stage1": stage1, "terminal": terminal}
    dcf_inputs = {**common, "debt_spread": float(settings["tb_debt_spread"]), "cost_debt": cost_debt, "we": we, "wd": wd,
                  "tax_rate": float(settings["tb_tax_rate"]), "wacc": rate, "fcf0": fcf0, "fcf_basis": fcf_basis}

    # Residual income on book value, with next year's EPS from the model.
    book0 = textbook.per_share(data["equity"], fx, shares)
    eps1 = values.get("held_eps", np.nan)
    payout = textbook.payout_ratio(data["dividends"], data["net_income"])
    ri = textbook.residual_income_value(book0, eps1, path, payout if np.isfinite(payout) else 0.0, cost_equity,
                                        float(settings["tb_persistence"]))
    ri_inputs = {**common, "persistence": float(settings["tb_persistence"])}

    summary = textbook.summary_table(close, [
        ("This app", model_price),
        ("DCF", dcf.get("value", np.nan)),
        ("Residual income", ri.get("value", np.nan)),
    ])
    shown = summary.copy()
    shown["Fair value"] = [f"{value:,.2f}" if np.isfinite(value) else MISSING for value in summary["Fair value"]]
    shown["vs close %"] = [f"{value:+.1f}%" if np.isfinite(value) else MISSING for value in summary["vs close %"]]
    st.dataframe(shown, hide_index=True, width="stretch",
                 column_config={"Model": st.column_config.TextColumn("Model", pinned=True),
                                "Fair value": st.column_config.TextColumn("Fair value", alignment="right"),
                                "vs close %": st.column_config.TextColumn("vs close %", alignment="right")})
    currency_note = (f" Statements are in {data['reporting_currency']}, converted at 1 {data['reporting_currency']} = "
                     f"{fx:.4f} {data['currency']} and divided by Yahoo's {shares:,.0f} shares."
                     if data["reporting_currency"].upper() != data["currency"].upper() else "")
    caption(f"Close {close:,.2f}. This app: its risk-adjusted fair value. DCF: free cash flow discounted at the WACC. "
            "Residual income: book value + earnings above what shareholders require. The last two are models from finance textbooks, worked out on the same yield and risk premium as "
            "this app's model, so the gap between them comes from the method, not the discount rate. "
            "Brown: from the company's reports (Yahoo). Grey: analysts' estimates. Default colour: the model or this app. "
            "Change the growth, years and terminal growth under Textbook models in the settings." + currency_note
            + (" " + growth_note if growth_note else "")
            + (f" No DCF: {dcf['error']}" + (" Try the 3 fiscal years' average as the free cash flow base."
                                              if settings["tb_fcf_base"] == textbook.FCF_BASES[0] and "free cash flow" in dcf["error"] else "")
               if "error" in dcf else "")
            + (f" No residual income: {ri['error']}" if "error" in ri else "") + " Not investment advice.")

    with st.expander("Textbook DCF: equations and inputs", expanded=False):
        textbook_inputs_table([
            ("Free cash flow per share (" + fcf_basis + ")", f"{fcf0:,.2f}" if np.isfinite(fcf0) else MISSING, textbook.REPORT),
            ("Debt per share", f"{debt:,.2f}" if np.isfinite(debt) else MISSING, textbook.REPORT),
            ("Cash and short-term investments per share", f"{cash:,.2f}" if np.isfinite(cash) else MISSING, textbook.REPORT),
            ("N-year yield %", f"{yield_pct:.2f}", textbook.MODEL),
            ("Equity risk premium %", f"{erp:.2f}", textbook.MODEL),
            ("Stage-1 growth % (" + growth_source.lower() + ")", f"{stage1:+.1f}", growth_kind),
            ("Terminal growth %", f"{terminal:.2f}", textbook.MODEL),
            ("WACC %", f"{rate:.2f}", textbook.MODEL),
        ])
        st.markdown("\n".join(f"- {line}" for line in textbook.dcf_equations(dcf, dcf_inputs)))
        if "table" in dcf:
            st.dataframe(dcf["table"], hide_index=True, width="stretch",
                         column_config={"Year": st.column_config.NumberColumn(format="%d"),
                                        "Growth %": st.column_config.NumberColumn(format="%.1f"),
                                        "FCF": st.column_config.NumberColumn(format="%.2f"),
                                        "Discount factor": st.column_config.NumberColumn(format="%.3f"),
                                        "PV": st.column_config.NumberColumn(format="%.2f")})
        caption("Free cash flow is operating cash flow less capital spending, discounted at the WACC, and net debt comes off. "
                "Reported operating cash flow is already after interest, which is not added back here, so the DCF runs "
                "low for a company with much debt. "
                "Debt is weighted at book value, the shares at the close. "
                "Stock-based pay is not taken off the cash flow, as in most textbooks; it makes the DCF run high for "
                "a big payer. "
                "Most of the value usually sits in the terminal value, so the terminal growth and the WACC matter most.")

    with st.expander("Textbook residual income: equations and inputs", expanded=False):
        textbook_inputs_table([
            ("Book value per share", f"{book0:,.2f}" if np.isfinite(book0) else MISSING, textbook.REPORT),
            ("Next year's EPS (model's expected EPS)", f"{eps1:,.2f}" if np.isfinite(eps1) else MISSING, textbook.MODEL),
            ("Payout ratio % (" + data["payout_basis"] + ")", f"{payout * 100:.0f}" if np.isfinite(payout) else MISSING,
             textbook.REPORT),
            ("Cost of equity %", f"{cost_equity:.2f}", textbook.MODEL),
            ("Stage-1 growth % (" + growth_source.lower() + ")", f"{stage1:+.1f}", growth_kind),
            ("Persistence", f"{float(settings['tb_persistence']):.2f}", textbook.MODEL),
        ])
        st.markdown("\n".join(f"- {line}" for line in textbook.residual_income_equations(ri, ri_inputs)))
        if "table" in ri:
            st.dataframe(ri["table"], hide_index=True, width="stretch",
                         column_config={"Year": st.column_config.NumberColumn(format="%d"),
                                        **{column: st.column_config.NumberColumn(format="%.2f")
                                           for column in ["Book start", "EPS", "Required", "Residual income", "PV"]},
                                        "Discount factor": st.column_config.NumberColumn(format="%.3f")})
        caption("Residual income is the profit above what shareholders require on the money they have in the "
                "company (cost of equity x book value). "
                "A company earning exactly its cost of equity is worth its book value. "
                "Buybacks shrink the book, so a big buyer (low or negative book) gets a low value here even when "
                "it earns well. "
                "Year 1 uses this app's expected EPS, so its earnings-quality haircut carries over.")


def render_street_view(result, inputs, ticker):
    """The model's and the analysts' EPS, revenue, P/E and price at 3, 6 and 12 months, side by side."""

    eps_past, revenue_past, model, analysts, note, profit = street_view_inputs(result, inputs, ticker)
    close = latest_values(result).get("close", np.nan)
    table = street_view(close, eps_past, revenue_past, model, analysts, profit)
    st.markdown("**Model vs analysts: 3, 6 and 12 months**")
    for source, title in [("Analysts", "Analysts (Yahoo consensus)"), ("Model", "Model")]:
        shown = source_view(table, source)
        if not shown.drop(columns=["Metric", "Last"]).notna().any(axis=None):
            continue  # nothing from this source at all (e.g. Yahoo gave no estimates): the note below says so
        # Every row stays, with "-" where there is no figure, so the tables always read the same.
        st.markdown(title)
        # As text: "-" where there is no figure, ▲ / ▼ against Last; colour by where the value comes from.
        colors = source_styles(shown, source)
        marks = direction_marks(shown)
        text = shown.copy()
        for column in text.columns.drop("Metric"):
            text[column] = [f"{value:,.2f} {mark}".strip() if pd.notna(value) else MISSING
                            for value, mark in zip(shown[column], marks[column])]
        st.dataframe(text.style.apply(lambda _, colors=colors: colors, axis=None), hide_index=True, width="stretch",
                     column_config={"Metric": st.column_config.TextColumn("Metric", pinned=True),
                                    **{column: st.column_config.TextColumn(column, alignment="right")
                                       for column in text.columns.drop("Metric")}})
    if not (analysts["eps"] or analysts["revenue"] or np.isfinite(analysts["target_mean"])):
        caption(f"Yahoo returned no analyst estimates or price targets for {ticker} just now, so only the model is "
                   "shown. Reload the page later to try again.")
    lines = gap_lines(table, "12 months")
    if lines:
        st.markdown("\n".join(f"- {line}" for line in lines))
    target_range = (f" Analysts' 12-month targets range {analysts['target_low']:,.2f} to {analysts['target_high']:,.2f}."
                    if np.isfinite(analysts.get("target_low", np.nan)) and np.isfinite(analysts.get("target_high", np.nan))
                    else "")
    count = f" ({analysts['count']} analysts at most)" if analysts.get("count") else ""
    caption(
        "Brown: from the company's reports. Grey: analysts' estimates (Yahoo). Default colour: the model, the market "
        "price, and what this app works out (the analysts' 3 and 6 month price and the P/E on it). '-': no figure. "
        "▲ / ▼: above or below Last. 4Q: the last four quarters; quarter: the latest quarter reported. A horizon "
        "counts reported quarters: 3 months is after the next report, 6 after two, 12 after four; 4Q is what the "
        "trailing figure will be then. Analysts: Yahoo's "
        f"consensus mean{count}, for the current and next quarter; the two after come from the fiscal-year "
        "estimates. Their price targets are 12-month targets, so 3 and 6 months are a straight line from today's "
        "close. Model: each coming quarter is the same quarter a year earlier times the model's yearly change, so "
        "EPS at 12 months is the model's expected EPS and revenue grows at its base growth"
        + (f" ({model['revenue_growth']:+.1f}%)" if np.isfinite(model.get("revenue_growth", np.nan)) else "")
        + ". Its price is today's risk-adjusted fair value grown at its required return (yield + risk premium"
        + (f", {model['required_return']:.1f}% a year" if np.isfinite(model.get("required_return", np.nan)) else "")
        + "; dividends are ignored, so it runs a little high for a payer). P/E = price / the last four quarters' EPS at that point. Net profit = EPS x the latest diluted shares (analysts "
        "give EPS, not profit), so it is on the adjusted EPS basis; net margin = net profit / revenue. Gross margin is "
        "the reported last four quarters only: Yahoo has no analyst forecast of it and the model forecasts the net "
        "margin. The model's EPS is after "
        "its earnings-quality haircut, the analysts' is their adjusted EPS." + target_range + note
        + " Not investment advice.")


def render_rate_cases(result):
    """The risk-adjusted fair value in a few policy rate cases and their probability-weighted expected value."""

    st.markdown("**Rate cases: expected value**")
    if not has_rates(result):
        caption("No policy rate loaded, so there are no rate cases.")
        return
    today = float(result["daily"]["policy_rate"].iloc[-1])
    stored = st.session_state.get("model_rate_cases")
    if stored is None or stored.get("base") != round(today, 2):
        # New cases around today's rate whenever the actual rate moves.
        stored = {"base": round(today, 2), "table": default_rate_cases(round(today, 2)), "version": 0}
        st.session_state["model_rate_cases"] = stored
    caption(
        f"Today's policy rate is {today:.2f}%. Each row reruns the rate model and the multiple builder with that "
        "rate on the last day, everything else held. Use the market's odds for the next meeting (e.g. CME "
        "FedWatch) as probabilities; they are rescaled to add up to 100%. Only a rate that differs from what the "
        "market expects should move the price, so the hold case is not 'no news'.")
    edited = st.data_editor(
        stored["table"], hide_index=True, width="stretch", num_rows="dynamic",
        key=f"model_rate_cases_{stored['version']}_table",
        column_config={"Case": st.column_config.TextColumn("Case", required=True),
                       "Policy rate %": st.column_config.NumberColumn("Policy rate %", min_value=-1.0, max_value=20.0,
                                                                      format="%.2f", required=True),
                       "Probability %": st.column_config.NumberColumn("Probability %", min_value=0.0, max_value=100.0,
                                                                      format="%.0f")})
    edited = pd.DataFrame(edited, columns=RATE_CASE_COLUMNS)
    table, expected = rate_cases(result, edited)
    if table.empty:
        caption("No risk-adjusted fair value yet, so there is nothing to weigh.")
        return
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        column: st.column_config.NumberColumn(format="%.2f")
        for column in ["Policy rate %", "N-year yield %", "P/E anchor", "Risk-adjusted fair value", "vs close %"]})
    close = latest_values(result).get("close", np.nan)
    if np.isfinite(expected):
        st.metric("Expected risk-adjusted fair value", f"{expected:,.2f}",
                  f"{(expected / close - 1) * 100:+.1f}% vs close" if np.isfinite(close) else None)


def add_model_candidate(title, url):
    table = model_register()
    row = {**REGISTER_DEFAULTS, "Item": title[:80], "Source": url, "Since": f"{pd.Timestamp(date.today()):%Y-%m-%d}"}
    store_model_register(pd.concat([table, pd.DataFrame([row])], ignore_index=True))
    log_model_change([f"Parked from a story: {title[:80]}"], st.session_state.get("model_last_price"))


def log_model_change(changes, price_before):
    log = list(st.session_state.get("model_log", []))
    when = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    log += [{"When": when, "Change": change, "Risk-adjusted fair value before": price_before, "Risk-adjusted fair value after": None}
            for change in changes]
    st.session_state["model_log"] = log


def load_model_register_upload(upload):
    """Replace the register with an uploaded CSV (once per file)."""

    if upload is None:
        return
    file_id = f"{upload.name}:{upload.size}"
    if st.session_state.get("model_register_file") == file_id:
        return
    try:
        loaded = clean_register(pd.read_csv(upload))
    except Exception as error:
        st.error(f"Could not read a register from {upload.name}: {error}")
        return
    st.session_state["model_register_file"] = file_id
    log_model_change(register_changes(model_register(), loaded) or ["Register loaded from a file"],
                     st.session_state.get("model_last_price"))
    store_model_register(loaded)
    st.rerun()


def render_model_register(result, tracked, candidates, ticker):
    """The register editor, the items after the gate and router, the stories no item explains and the change log."""

    st.markdown("**Risk and product register**")
    caption(
        "One row per risk or product. An **Event** that is **In horizon** changes earnings by probability x EPS "
        "impact; a **General** item, or anything **Beyond horizon**, changes the P/E by its points (times the "
        "probability for an event). Risks subtract, products add; type the sizes as positive numbers. Only rows with "
        "status **Modelled** that clear the materiality bar count; a **Parked** row is visible but has no effect. "
        "**Since** (YYYY-MM-DD) is the day an item starts to apply in the history; empty means always. **Keywords** "
        "are what the item tracker looks for in the stories.")
    table = model_register()
    edited = st.data_editor(
        table, hide_index=True, width="stretch", num_rows="dynamic",
        key=f"model_register_{st.session_state.get('model_register_version', 0)}_table",
        column_config={
            "Item": st.column_config.TextColumn("Item", width="large", required=True),
            "Type": st.column_config.SelectboxColumn("Type", options=["Risk", "Product"], required=True),
            "Kind": st.column_config.SelectboxColumn("Kind", options=["Event", "General"], required=True),
            "Timing": st.column_config.SelectboxColumn("Timing", options=["In horizon", "Beyond horizon"], required=True),
            "Probability %": st.column_config.NumberColumn("Probability %", min_value=0, max_value=100, format="%.0f"),
            "EPS impact %": st.column_config.NumberColumn("EPS impact %", min_value=0, max_value=100, format="%.1f"),
            "P/E points": st.column_config.NumberColumn("P/E points", min_value=0, max_value=50, format="%.1f"),
            "Status": st.column_config.SelectboxColumn("Status", options=["Modelled", "Parked"], required=True),
            "Since": st.column_config.TextColumn("Since"),
            "Keywords": st.column_config.TextColumn("Keywords"),
            "Source": st.column_config.TextColumn("Source"),
            "Bull prob adj": st.column_config.NumberColumn("Bull prob adj", min_value=-100, max_value=100, format="%+.0f"),
            "Bear prob adj": st.column_config.NumberColumn("Bear prob adj", min_value=-100, max_value=100, format="%+.0f"),
        })
    after = clean_register(edited)
    if not after.astype(str).equals(table.astype(str)):
        log_model_change(register_changes(table, after) or ["Register text edited"], st.session_state.get("model_last_price"))
        store_model_register(after)
        st.rerun()
    columns = st.columns(2)
    columns[0].download_button("Download register (CSV)", table.to_csv(index=False).encode("utf-8"),
                               file_name=f"register_{ticker}.csv", mime="text/csv", key="model_register_download_btn")
    with columns[1]:
        load_model_register_upload(st.file_uploader("Load a register (CSV)", type="csv", key="model_register_upload"))

    shown = items_table(result, tracked)
    if not shown.empty:
        st.markdown("After the triage gate and the item router")
        st.dataframe(shown, hide_index=True, width="stretch")
        stale = shown.loc[shown["Stale"] != "", "Item"].tolist() if "Stale" in shown else []
        if stale:
            caption("Not mentioned in the latest stories: " + "; ".join(stale) + ". Check whether these still "
                       "apply before removing them: companies often stop talking about a risk before it has gone.")

    st.markdown("Stories no item explains")
    if candidates.empty:
        caption("No story with a clear positive or negative tone is left unexplained by the register's keywords "
                   "(or Yahoo returned no stories).")
    else:
        view = candidates.copy()
        view["published"] = pd.to_datetime(view["published"]).dt.strftime("%d %b %H:%M")
        st.dataframe(view[["published", "tone", "title", "publisher"]], hide_index=True, width="stretch")
        caption("Possible new risks or products. The match is on keywords in Yahoo's latest headlines for the "
                   "ticker, so it finds mentions, not meaning. Parking one adds a row to the register with no effect "
                   "on the price until you size it and mark it Modelled.")
        titles = list(candidates["title"])
        if st.session_state.get("model_candidate") not in titles:
            st.session_state["model_candidate"] = titles[0]
        choice = st.selectbox("Park a story as an item", titles, key="model_candidate")
        url = candidates.loc[candidates["title"] == choice, "url"].iloc[0] if choice else ""
        st.button("Park it", on_click=add_model_candidate, args=(choice or "", url), key="model_candidate_btn",
                  disabled=not choice)

    log = pd.DataFrame(st.session_state.get("model_log", []))
    with st.expander(f"Change log ({len(log)})"):
        if log.empty:
            caption("Changes to the register are listed here with the risk-adjusted fair value before and after.")
        else:
            st.dataframe(log.iloc[::-1], hide_index=True, width="stretch", column_config={
                column: st.column_config.NumberColumn(format="%.2f")
                for column in ["Risk-adjusted fair value before", "Risk-adjusted fair value after"]})


def render_surprise_log(result):
    """Each release's surprise against what the model expected before it, newest first."""

    table = surprise_table(result)
    if table.empty:
        return
    with st.expander("Surprise log: reported vs what the model expected", expanded=False):
        caption("Growth surprise: the revenue growth reported (latest quarter vs a year ago) minus the base growth "
                   "the model expected at the release before. EPS a year on: the EPS reported now against the base "
                   "EPS the model forecast four releases ago. Large or repeated surprises in one direction mean the "
                   "business is moving faster or slower than the rule assumes: worth a forward growth of your own or a "
                   "risk item.")
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            column: st.column_config.NumberColumn(format="%+.1f") for column in table.columns if column != "Release"})


def render_guidance_table(result):
    """The company guidance the model used, so each figure can be checked against its sentence."""

    guided = result.get("guidance")
    if not result["params"].get("use_guidance", True):
        return
    with st.expander("Company guidance read from filings", expanded=False):
        if guided is None or guided.empty:
            caption("No revenue guidance found in this company's 8-K press releases (companies that guide only on "
                       "the call, or file on 6-K, give none). The model holds the last reported quarter.")
            return
        table = guided.reset_index().rename(columns={"date": "Date", "period": "Period", "metric": "Figure",
                                                     "growth": "Growth used %", "text": "Sentence"})
        scale = lambda v: v / 1e9 if abs(v) >= 1e6 else v
        table["Guided"] = [f"{scale(lo):,.2f} to {scale(hi):,.2f}" + ("B" if abs(lo) >= 1e6 else "%")
                           if lo != hi else f"{scale(lo):,.2f}" + ("B" if abs(lo) >= 1e6 else "%")
                           for lo, hi in zip(table["low"].astype(float), table["high"].astype(float))]
        table["Date"] = pd.to_datetime(table["Date"]).dt.date
        st.dataframe(table.sort_values("Date", ascending=False)[["Date", "Period", "Figure", "Guided", "Growth used %",
                                                                 "Sentence"]],
                     hide_index=True, width="stretch",
                     column_config={"Growth used %": st.column_config.NumberColumn(format="%.1f")})
        caption("Read by rules from the press release text, so a figure can be misread: check the sentence. "
                   "Amounts are compared with the reported revenue a year earlier; growth is per share.")


@st.cache_resource(max_entries=16, show_spinner=False)
def cached_model_run(quarters, close, register, params, peer_pe, start, own_pe, policy_rate, market_yield, market_close,
                     analyst_growth, guidance):
    """``run_model`` kept between reruns: a tap or a setting elsewhere on the page no longer reruns the whole model,
    and the market check's dials (seconds of root searches) are kept with the result. Shared, not copied: callers
    only read the result."""

    return run_model(quarters, close, register, params, peer_pe, start=start, own_pe=own_pe, policy_rate=policy_rate,
                     market_yield=market_yield, market_close=market_close, analyst_growth=analyst_growth,
                     guidance=guidance)


def render_valuation_model():
    """The block model of a share's fair price: diagram, signals between the blocks, parameters and market check."""

    ticker, years, peers, params = model_settings()
    # Asked for here, not where they are used, so that on a phone the boxes sit with the other settings.
    owner_choices = owner_settings(ticker) if ticker else {}
    textbook_choices = textbook_settings(ticker) if ticker else {}
    caption(
        "A block model of what a share is worth: results and prices go in, a price per share comes out. The upper "
        "blocks run on each earnings release, the lower ones on each close. Tap a block to see its parameters and "
        "the signals going in and out of it.")
    if not ticker:
        st.info("Enter a ticker in the settings.")
        return
    name = load_fundamental_snapshot(ticker).get("shortName")
    st.subheader(f"{ticker} · {name}" if name else ticker)
    preset = MODEL_PRESETS.get(ticker)
    if preset:
        caption(preset["note"])
    with st.spinner("Loading results, prices and peers..."):
        inputs = load_model_inputs(ticker, years, peers if params["anchor_source"] == "Peers" else [],
                                   params["pe_lookback_years"], params["pe_basis"],
                                   (params["history_growth_follow"], params["history_growth_floor"],
                                    params["history_growth_cap"], params["history_recovery"]))
    if inputs is None:
        st.warning(f"Yahoo Finance has no price history for {ticker}. Check the symbol: it must be the ticker "
                   "Yahoo uses, e.g. a US listing or an OTC ADR such as ASMVY.")
        return
    try:
        news = add_tone(load_news((ticker,)))
    except Exception:
        news = None
    tracked, candidates = track_items(model_register(), news)
    # A story already parked as an item is no longer unexplained.
    candidates = candidates[~candidates["title"].str[:80].isin(set(model_register()["Item"]))].reset_index(drop=True)
    policy, market_yield, rate_note = load_model_rates(params["yield_years"])
    guidance = None
    if params.get("use_guidance", False):
        with st.spinner("Reading company guidance from SEC filings (the first time for a ticker takes about a minute)..."):
            guidance = load_company_guidance(ticker)

    def rerun_with(other_params):
        return cached_model_run(inputs.quarters, inputs.close, model_register(), other_params, inputs.peer_pe,
                                inputs.start, inputs.own_pe, policy, market_yield, getattr(inputs, "market_close", None),
                                inputs.found.get("growth_check", (np.nan, np.nan))[0], guidance)

    result = rerun_with(params)
    values = latest_values(result)
    render_forward_tables(result)
    caption(model_data_note(inputs.found, params) + (" " + rate_note if rate_note else "") + build_up_note(values, params))

    price = values.get("model_price", np.nan)
    # The change log's "after" price is the first risk-adjusted fair value computed after the change.
    log = st.session_state.get("model_log", [])
    if log and np.isfinite(price):
        for entry in log:
            if entry["Risk-adjusted fair value after"] is None:
                entry["Risk-adjusted fair value after"] = float(price)
    st.session_state["model_last_price"] = float(price) if np.isfinite(price) else None
    if not np.isfinite(price):
        held = values.get("held_eps", np.nan)
        st.warning(
            f"The model has no price for {ticker}: " + (
                "there is no P/E anchor yet (add peers, or wait for more price history)."
                if np.isfinite(held) and held > 0 else
                "its expected EPS is a loss, and a P/E cannot value a loss."
                if np.isfinite(held) else
                "it needs four quarters of reported EPS, and Yahoo has fewer. Type a trailing EPS under Earnings "
                "quality in the settings to run it."))
    flip = growth_flip_warning(result["quarterly"])
    if flip:
        st.warning(flip)
    warning = premium_warning(values, result["params"])
    if warning:
        st.warning("⚠️ " + warning)
    # The headline gap is the risk-adjusted fair value's: its P/E is calibrated on next year's EPS and applied to next
    # year's EPS. The model fair value puts the same P/E on the last four quarters' EPS (no growth next year), so it
    # sits below the close by about a year's growth even at the stock's usual premium.
    tiles = st.columns(5)
    tiles[0].metric("Risk-adjusted fair value per share", f"{price:,.2f}" if np.isfinite(price) else "n/a",
                    f"{values['residual_pct']:+.1f}% vs close" if np.isfinite(values.get("residual_pct", np.nan)) else None)
    model_value = float(values.get("now_price", np.nan))
    tiles[1].metric("Model fair value, no growth next year", f"{model_value:,.2f}" if np.isfinite(model_value) else "n/a",
                    f"{values['now_residual_pct']:+.1f}% vs close" if np.isfinite(values.get("now_residual_pct", np.nan)) else None)
    tiles[2].metric("Close", f"{values['close']:,.2f}" if np.isfinite(values.get("close", np.nan)) else "n/a")
    tiles[3].metric("Expected EPS", signal_text(values, "risk_adjusted_eps"))
    tiles[4].metric("Risk-adjusted P/E", signal_text(values, "acceptable_pe"))
    calibration = render_premium_model(result, ticker)
    render_owner_value(result, ticker, market_yield, calibration, owner_choices)
    render_now_and_forward(result)
    render_street_view(result, inputs, ticker)
    render_textbook_models(result, ticker, textbook_choices)
    render_model_check(result, inputs, rerun_with)

    blocks = list(MODEL_BLOCKS)
    if st.session_state.get("model_block") not in blocks:
        st.session_state["model_block"] = "risk_weighting"
    block = st.session_state["model_block"]
    show_chart(model_diagram(result, selected=block, mobile=MOBILE), width="stretch", key=model_graph_key(),
               on_select=focus_model_block, selection_mode="points", config={"displayModeBar": False})
    caption("Each block shows its latest output and each wire the value it carries. The dashed wire carries the "
               "parked items to the market check without touching the price. Hover a block for its inputs, outputs "
               "and parameters.")
    st.selectbox("Open a block", blocks, key="model_block", format_func=lambda key: MODEL_BLOCKS[key]["title"])
    render_model_inspector(result, block)

    st.markdown(f"**{ticker} risk-adjusted fair value against the close, last {years} years**")
    show_chart(model_price_figure(result, ticker, mobile=MOBILE), width="stretch")
    caption(
        "Every day uses only the results released by then, and the P/E anchor of a day ends the day before. The "
        "parameters and the register are today's, applied to the whole history, so the past line shows what this "
        "model would have said, not what you would have assumed at the time; an item with a Since date starts on "
        "that date. Solid lines are the risk-adjusted fair value and P/E (next year's expected EPS at the risk-adjusted P/E): the P/E is set on next year's EPS, so this is the like-for-like gap with the close. Dashed lines are the model fair value and model P/E with no growth next year (last four quarters' clean EPS at today's rate, no forward assumptions or risk items): it sits below the close by about a year's growth even when the stock is at its usual premium. The shaded band runs from the bear to the bull case. Dotted lines are the "
        "updates of the quarterly part. " + (
            "The P/E anchors are forward P/Es (price / next four quarters' EPS), the same footing as the model's next-"
            "year EPS. Past forward P/Es use only what was known on the day (trailing EPS grown by the history "
            "rule), the latest uses analyst estimates. "
            if params["pe_basis"] == "Forward" else
            "The P/E anchors are trailing P/Es applied to next year's EPS, which favours a growing company: size the "
            "P/E deductions with that in mind, or switch the P/E basis to Forward under Multiple builder. ")
        + "An estimate from stated assumptions, not investment advice.")
    render_fair_value_change(result, ticker)
    st.markdown(f"**{ticker} price against growth, gross margin and earnings**")
    show_chart(price_and_fundamentals_figure(result, ticker, mobile=MOBILE), width="stretch")
    guidance_chart = guidance_figure(guidance, inputs.quarters, ticker, mobile=MOBILE)
    if guidance_chart is not None:
        show_chart(guidance_chart, width="stretch")
        caption("Company guidance (pink, middle of the range with its low and high) against what was then reported "
                "(brown). Faded diamonds are earlier guidance for the same period, left to right in the order given. "
                "Growth guidance is turned into an amount from the year-earlier figure; organic or constant-currency "
                "growth can differ from reported.")
    caption("Close, risk-adjusted fair value and model fair value with no growth next year (dashed) on the left axis; on the right, the revenue growth a year over the growth "
               "history and the gross margin that feed the fundamental P/E, the latest quarter's revenue growth against "
               "the same quarter a year earlier (red: the figure the market reacts to, so it turns 2-3 quarters before "
               "the averages; per share; against two years ago, as a yearly rate, when the year-ago quarter was a "
               "one-off dip), the company's guided revenue growth (red dots, while in force), and the clean "
               "trailing earnings as an "
               "index (highest = 100) on the far right, each held from the release it came from. "
               "Without revenue or gross profit (e.g. an ADR reporting in another currency) those lines are missing.")
    render_surprise_log(result)
    render_guidance_table(result)
    render_market_check(result)
    render_rate_cases(result)
    render_model_register(result, tracked, candidates, ticker)


def render_fair_value_change(result, ticker):
    """The fair value's change over a rolling window, earnings part first, against the close's change."""

    months = int(st.number_input("Fair value change window (months)", min_value=1, max_value=24,
                                 value=FAIR_VALUE_CHANGE_MONTHS, step=1, key="model_fv_change_months"))
    st.markdown(f"**{ticker} fair value change over {months} months against the close**")
    change = fair_value_change(result["daily"], months).dropna(how="all")
    if change.empty:
        st.info(f"Not enough history for a {months}-month change yet.")
        return
    last = change.iloc[-1]
    tiles = st.columns(4)
    for tile, column, label in [(tiles[0], "from_earnings_pct", "From earnings"), (tiles[1], "from_pe_pct", "From P/E"),
                                (tiles[2], "fair_value_change_pct", f"Fair value change {months}m"),
                                (tiles[3], "close_change_pct", f"Close change {months}m")]:
        value = float(last[column])
        tile.metric(label, f"{value:+.1f}%" if np.isfinite(value) else "n/a")
    show_chart(fair_value_change_figure(result, ticker, months, mobile=MOBILE), width="stretch")
    caption(
        f"Each day compares the risk-adjusted fair value and the close with their values {months} months earlier "
        "(the last trading day on or before that date). "
        "The fair value is the EPS basis times the risk-adjusted P/E, so its change splits exactly into two parts that add up. "
        "From earnings = EPS now / EPS then - 1, the change at the old P/E (it includes the EPS rolling forward day by day). "
        "From P/E = (EPS now / EPS then) x (P/E now / P/E then - 1), the rest, from rates, growth and the usual premium. "
        "The usual premium follows the stock's own price, so part of the P/E part is the price moving the fair value. "
        "In a 2026-12-29 study of 253 stocks, the level of the fair value told nothing about the later price, while the earnings part of its change did a little (about +3% over the next 6 months between the top and bottom ranks). "
        "The P/E part told nothing. "
        "An estimate from stated assumptions, not investment advice.")


def quoted_next_earnings(symbol):
    """The next earnings date from Yahoo's quote (one cached call), or None when Yahoo has none in the future."""

    try:
        _, upcoming = past_and_next(yahoo_releases(None), pd.Timestamp.now(tz=EASTERN).tz_localize(None),
                                    load_fundamental_snapshot(symbol))
    except Exception:
        return None
    return upcoming[0] if upcoming else None


def render_company_detail(chain, ticker, table, prices, index_prices):
    name, role = SUPPLY_COMPANIES[ticker]
    st.subheader(f"{ticker} · {name}")
    caption(f"{table.at[ticker, 'Level']}. {role}")
    tiles = st.columns(4)
    close = table.at[ticker, "Close"]
    tiles[0].metric("Close", f"{close:.2f}" if pd.notna(close) else "n/a")
    for tile, column in zip(tiles[1:3], ["Return 3m %", "% from 52w high"]):
        value = table.at[ticker, column]
        tile.metric(column.replace(" %", ""), f"{value:+.1f}%" if pd.notna(value) else "n/a")
    tiles[3].metric("Trend", table.at[ticker, "Trend"])
    _, upcoming = next_earnings(ticker)
    st.markdown(f"**{next_release_text(upcoming, date.today())}**" if upcoming else next_release_text(upcoming, date.today()))

    suppliers, customers = neighbors(chain, ticker)
    # One at a time: Yahoo rejects parallel quote requests ("Invalid Crumb"). Each is cached for an hour.
    reports = {other: quoted_next_earnings(other) for other in sorted({other for other, _ in suppliers + customers})}
    columns = st.columns(2)
    for column, title, links in [(columns[0], "Buys from", suppliers), (columns[1], "Sells to", customers)]:
        with column:
            st.markdown(f"**{title}**")
            st.markdown("\n".join(f"- **{other}** ({SUPPLY_COMPANIES[other][0]}): {note}"
                                   + (f" · _reports {reports[other]:%d %b}_" if reports.get(other) is not None else "")
                                   for other, note in links)
                        if links else "_None in this chain._")
    if any(when is not None for when in reports.values()):
        caption("\"Reports\" is the next earnings date Yahoo lists for each supplier and customer, so you can see "
                   "who reports first in the chain.")

    if ticker in prices:
        lines = {ticker: prices[ticker]}
        if "^SOX" in index_prices:
            lines["^SOX"] = index_prices["^SOX"]
        rebased = overlay_frame(lines, start=period_start(prices[ticker].index[-1], "1Y"))
        fig = go.Figure([go.Scatter(x=rebased.index, y=rebased[column], name=column,
                                    line=dict(width=1.2, dash="dot") if column == "^SOX" else dict(width=1.8))
                         for column in rebased.columns])
        fig.add_hline(y=100, line=dict(color="gray", width=1, dash="dot"))
        fig.update_layout(title=f"{ticker} vs the semiconductor index, last year (rebased to 100)", height=320,
                          margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified")
        show_chart(fig, width="stretch")

    render_fundamentals(ticker, next_note=False)


def render_supply_chain(index_prices):
    """Bottom-up supply chain of one end market as a graph: hover a company for details, tap or click it to focus."""

    with settings_panel("Supply chain"):
        chain = st.selectbox("End market", list(SUPPLY_CHAINS), key="supply_chain")
        metric = st.selectbox("Node metric", SUPPLY_NODE_METRICS, index=1, key="supply_metric",
                              help="Shown on each company and used for its color.")
        highlight = st.checkbox("Highlight the focused company's chain", value=True, key="supply_highlight",
                                help="Dims everything that is not upstream or downstream of the focused company.")

    tickers = chain_tickers(chain)
    if st.session_state.get("supply_focus") not in [NO_FOCUS] + tickers:
        st.session_state["supply_focus"] = NO_FOCUS
    focus = st.session_state.get("supply_focus", NO_FOCUS)
    focus = None if focus == NO_FOCUS else focus

    caption(
        f"**{chain}**: traced back from the end market, US-listed companies only. A line means the "
        "left company buys from the right one. Hover a company or a line for details, or tap a company to focus it. "
        "Links are curated from public reporting and show the main relationships, not every one."
    )
    with st.spinner("Loading prices..."):
        prices = load_price_panel(tickers)
    if not prices:
        st.warning("No price data was returned. Yahoo Finance may be rate-limiting; try again in a few minutes.")
    table = node_table(chain, prices)

    show_chart(supply_chain_figure(chain, table, metric, focus, highlight), width="stretch", key=supply_graph_key(),
               on_select=focus_from_graph, selection_mode="points", config={"displayModeBar": False})
    st.selectbox("Focused company", [NO_FOCUS] + tickers, key="supply_focus",
                 format_func=lambda t: t if t == NO_FOCUS else f"{t} · {SUPPLY_COMPANIES[t][0]}")

    if focus:
        render_company_detail(chain, focus, table, prices, index_prices)

    with st.expander("All companies", expanded=not focus):
        columns = ["Company", "Level", "Trend", "Close"] + SUPPLY_NODE_METRICS
        st.dataframe(table[columns].style.format(precision=2), width="stretch")


# ============================================================
# News: page
# ============================================================

NEWS_UNIVERSES = ["Sector leaders", "S&P 500", "Semicon supply chain", "My tickers"]
NEWS_GROUPINGS = ["Sector", "Industry"]
NEWS_LEVEL_GROUPING = "Supply chain level"


@st.cache_data(ttl=900, show_spinner=False)
def load_news(tickers):
    """Latest Yahoo stories for each ticker, merged into one table. Cached for 15 minutes."""

    return collect_news(list(tickers))


def news_companies(universe, custom_text):
    """(tickers, Sector map, Industry map, note) for the companies whose news the tab reads."""

    members, _ = load_universe_members("US", "S&P 500")
    gics = members.drop_duplicates("Ticker").set_index("Ticker") if not members.empty else pd.DataFrame(columns=["Sector", "Industry"])
    note = ""
    if universe == "Sector leaders":
        sectors = {ticker: sector for sector, tickers in SECTOR_LEADERS.items() for ticker in tickers}
        tickers = list(sectors)
    elif universe == "S&P 500":
        tickers = list(gics.index)
        sectors = {}
        if not tickers:
            note = "The S&P 500 member list could not be loaded, so the sector leaders are shown instead."
            sectors = {ticker: sector for sector, tickers in SECTOR_LEADERS.items() for ticker in tickers}
            tickers = list(sectors)
    elif universe == "Semicon supply chain":
        tickers, sectors = chain_tickers(ALL_SUPPLY_CHAINS), {}
    else:
        tickers, sectors = parse_ticker_list(custom_text), {}
    industries = {ticker: gics.at[ticker, "Industry"] for ticker in tickers
                  if ticker in gics.index and str(gics.at[ticker, "Industry"] or "") not in ("", "nan")}
    for ticker in tickers:
        if ticker not in sectors and ticker in gics.index and str(gics.at[ticker, "Sector"] or "") not in ("", "nan"):
            sectors[ticker] = gics.at[ticker, "Sector"]
    # Companies outside the S&P 500 (ADRs, smaller stocks): Yahoo's own sector and industry.
    unknown = [ticker for ticker in tickers if ticker not in sectors or ticker not in industries]
    if unknown and len(unknown) <= 150:
        with st.spinner("Looking up sectors on Yahoo..."):
            yahoo = load_fundamental_table(unknown)
        for ticker in unknown:
            if ticker in yahoo.index:
                if ticker not in sectors and yahoo.at[ticker, "Yahoo sector"]:
                    sectors[ticker] = yahoo.at[ticker, "Yahoo sector"]
                if ticker not in industries and yahoo.at[ticker, "Yahoo industry"]:
                    industries[ticker] = yahoo.at[ticker, "Yahoo industry"]
    for ticker in tickers:
        sectors.setdefault(ticker, "Other")
        industries.setdefault(ticker, sectors[ticker])
    return tickers, with_semi_ai_sector(sectors, industries), industries, note


def supply_chain_levels():
    """{ticker: supply chain level} over every end market."""

    return {ticker: SUPPLY_LEVELS[index]
            for index, level in enumerate(SUPPLY_CHAINS[ALL_SUPPLY_CHAINS]["levels"]) for ticker in level}


def reset_news_grouping():
    # A new list of companies starts on its own first grouping (supply chain level for the semicon chain).
    st.session_state.pop("news_group_by", None)
    st.session_state.pop("news_pick", None)


def refresh_news():
    load_news.clear()


def render_news_group(group, stories, limit, expanded, now, split_tone=False):
    """One industry: a collapsible list of its stories, newest first (positive, then negative, then neutral when split)."""

    latest = stories["published"].max()
    label = f"{group} · {len(stories)} {'story' if len(stories) == 1 else 'stories'}"
    tones = stories["tone"].value_counts()
    label += f" · :green[▲{tones.get('Positive', 0)}] :red[▼{tones.get('Negative', 0)}]"
    if pd.notna(latest):
        label += f" · latest {time_ago(latest, now)}"
    with st.expander(label, expanded=expanded):
        counts = pd.Series([ticker for tickers in stories["tickers"] for ticker in tickers]).value_counts()
        if len(counts) > 1:
            caption("Most covered: " + ", ".join(f"{ticker} ({count})" for ticker, count in counts.head(6).items()))
        if split_tone:
            parts = []
            for tone in NEWS_TONES:
                part = stories[stories["tone"] == tone]
                if part.empty:
                    continue
                parts.append(f"<div class='news-tone-head news-{tone.lower()}'>{tone} ({len(part)})</div>")
                parts += [story_card_html(row, now) for _, row in part.head(limit).iterrows()]
            cards = "".join(parts)
            hidden = int((stories["tone"].value_counts() - limit).clip(lower=0).sum())
        else:
            cards = "".join(story_card_html(row, now) for _, row in stories.head(limit).iterrows())
            hidden = max(0, len(stories) - limit)
        st.markdown(cards, unsafe_allow_html=True)
        if hidden:
            caption(f"{hidden} older stories not shown. Raise **Stories per industry** in the settings, "
                       "or narrow the list with **Search**.")


def render_news():
    """Latest stock news from Yahoo Finance, filed under the industry of each company it is about."""

    with settings_panel("News"):
        universe = st.selectbox("Companies", NEWS_UNIVERSES, key="news_universe", on_change=reset_news_grouping,
                                help="Whose news to read. Sector leaders: about 6 of the largest S&P 500 companies "
                                     "in each sector. S&P 500: every member (the first load takes about a minute).")
        custom_text = ""
        if universe == "My tickers":
            custom_text = st.text_area("Tickers", value="NVDA, TSM, ASML, BESIY, AAPL, JPM, XOM", key="news_tickers",
                                       help="Comma or space separated Yahoo symbols.")
        groupings = ([NEWS_LEVEL_GROUPING] if universe == "Semicon supply chain" else []) + NEWS_GROUPINGS
        if st.session_state.get("news_group_by") not in groupings:
            st.session_state["news_group_by"] = groupings[0]
        group_by = st.radio("Group by", groupings, horizontal=True, key="news_group_by",
                            help="Industry is the GICS sub-industry for S&P 500 members (Yahoo's industry otherwise).")
        period = st.select_slider("Published in the last", list(NEWS_PERIODS), value="3 days", key="news_period")
        search = st.text_input("Search", key="news_search", placeholder="e.g. earnings, tariff, NVDA")
        tone_pick = st.radio("Tone", ["All"] + NEWS_TONES, horizontal=True, key="news_tone",
                             help="Positive (green headline) or negative (red) from the words in the headline and "
                                  "summary: a finance word list, so a story can be misjudged.")
        split_tone = st.checkbox("Separate positive and negative", value=True, key="news_split_tone",
                                 help="Within each group: positive stories first, then negative, then neutral.")
        include_market = st.checkbox("Add whole-market news", value=True, key="news_market",
                                     help="Stories Yahoo files under the S&P 500 and Nasdaq that are not about "
                                          "one of the companies above.")
        limit = st.select_slider("Stories per industry", [5, 10, 20, 50], value=10, key="news_limit")
        st.button("Refresh news", key="news_refresh_btn", on_click=refresh_news,
                  help="News is kept for 15 minutes; this fetches it again now.")

    tickers, sectors, industries, note = news_companies(universe, custom_text)
    if note:
        st.warning(note)
    if not tickers:
        st.info("Enter at least one ticker in the settings.")
        return
    groups = {"Sector": sectors, "Industry": industries}.get(group_by)
    if groups is None:
        groups = supply_chain_levels()
    fetch_list = tickers + (NEWS_MARKET_SYMBOLS if include_market else [])
    with st.spinner(f"Loading news for {len(fetch_list)} symbols..."):
        news = load_news(tuple(fetch_list))
    now = pd.Timestamp.now(tz="UTC")
    shown = add_tone(filter_news(news, days=NEWS_PERIODS[period], search=search, now=now))
    if tone_pick != "All":
        shown = shown[shown["tone"] == tone_pick]
    grouped = group_news(shown, groups, market_symbols=NEWS_MARKET_SYMBOLS if include_market else [])
    if NEWS_MARKET_GROUP in grouped and not include_market:
        grouped.pop(NEWS_MARKET_GROUP)
    total = len({story_id for part in grouped.values() for story_id in part["id"]})
    plural = {"Industry": "industries", "Sector": "sectors"}.get(group_by, "levels")
    caption(
        f"Latest stories from Yahoo Finance for {len(tickers)} companies, filed under the {group_by.lower()} of each "
        f"company a story is about (a story about companies in two {plural} shows in both). "
        f"{total} stories in the last {period}. Green headlines read positive, red negative (from a finance word "
        "list). Tap a headline to open it."
    )
    if news.empty:
        st.warning("Yahoo Finance returned no news. It may be rate-limiting; try **Refresh news** in a few minutes.")
        return
    if not grouped:
        st.info("No stories match. Widen **Published in the last** or clear **Search**.")
        return
    st.markdown(NEWS_CSS, unsafe_allow_html=True)
    names = list(grouped)
    every = f"All {plural}"
    if st.session_state.get("news_pick") not in [every] + names:
        st.session_state["news_pick"] = every
    picked = st.selectbox("Show", [every] + names, key="news_pick",
                          format_func=lambda name: name if name == every else f"{name} ({len(grouped[name])})",
                          help="Pick one to show only its news.")
    picked = None if picked == every else picked
    for position, group in enumerate([picked] if picked else names):
        render_news_group(group, grouped[group], limit, expanded=bool(picked) or position < 2, now=now,
                          split_tone=split_tone and tone_pick == "All")


# ============================================================
# Stock Screener tab
# ============================================================

def condition_table():
    """The screen's conditions, one row each (see analysis.condition_table)."""

    if "screen_table" not in st.session_state:
        st.session_state["screen_table"] = default_condition_table()
        st.session_state["screen_table_version"] = 0
    return st.session_state["screen_table"]


def store_condition_table(table):
    st.session_state["screen_table"] = table.reset_index(drop=True)
    # A new editor key each time, so the grid starts from the stored table rather than replaying old edits.
    st.session_state["screen_table_version"] = st.session_state.get("screen_table_version", 0) + 1


def add_condition_row():
    table = condition_table()
    store_condition_table(pd.concat([table, pd.DataFrame([condition_default_row(MOVING_AVERAGE)])], ignore_index=True))


def render_condition_editor(category_options):
    """The conditions as one editable table: a row of inputs per condition, a ✕ to tick for removing it,
    and a "Reads as" column that spells out each condition (or what it still needs). Returns the complete
    conditions."""

    table = condition_table()
    checks = [row_condition(row, category_options) for row in table.to_dict("records")]
    view = table.copy()
    view["Reads as"] = [condition_label(condition) if condition else f"⚠ {problem}" for condition, problem in checks]
    edited = st.data_editor(
        view, hide_index=True, width="stretch", num_rows="fixed",
        key=f"screen_conditions_{st.session_state.get('screen_table_version', 0)}_table",
        column_config={
            "Remove": st.column_config.CheckboxColumn("✕", width=36, help="Tick to remove this condition"),
            "Signal": st.column_config.SelectboxColumn("Signal", options=CONDITION_SIGNALS, required=True, width=120),
            "Line": st.column_config.TextColumn("Line", width=70,
                                                help="Close, SMA 50, EMA 20 (moving average, rate of change); "
                                                     "1W, 1M, 3M, 6M, YTD, 1Y (Perf %)"),
            "Op": st.column_config.SelectboxColumn("Op", options=CONDITION_OPERATORS, width=55),
            "Value": st.column_config.TextColumn("Value", width=80,
                                                 help="SMA 200, Close or a number; '0 to 30' with Between; a list "
                                                      "such as 'Tech, Energy' for sector, industry, index, rating"),
            "Days": st.column_config.NumberColumn("Days", min_value=1, max_value=365, step=1, format="%d", width=56,
                                                  help="Rate of change look-back, or the earnings-date window"),
            "Reads as": st.column_config.TextColumn("Reads as", disabled=True, width="large"),
        },
    )
    after = edited[CONDITION_COLUMNS].reset_index(drop=True)
    if not after.astype(str).equals(table[CONDITION_COLUMNS].astype(str)):
        store_condition_table(normalize_condition_table(table, after))
        st.rerun()
    st.button("+ Add condition", on_click=add_condition_row, key="screen_add_row_btn")
    return [condition for condition, _ in checks if condition]


def open_in_signal_analysis(ticker):
    """Send a screener result to the ticker box and switch to the Signal Analysis tab."""

    st.session_state["ticker_input"] = ticker
    st.session_state["main_tab"] = SIGNAL_TAB


def set_screener_page(page):
    st.session_state["screener_page"] = page
    st.session_state["screener_picked"] = None


def render_screener_pager(page, pages, count):
    """Previous / next buttons under the results table, with where you are."""

    st.html("<style>.st-key-screener_pager [data-testid='stHorizontalBlock'] {flex-wrap: nowrap}"
            ".st-key-screener_pager [data-testid='stColumn'] {min-width: 0}</style>")
    cells = st.container(key="screener_pager").columns([1, 2, 1], vertical_alignment="center")
    cells[0].button("‹ Prev", key="screener_prev_btn", disabled=page <= 1, on_click=set_screener_page, args=(page - 1,),
                    width="stretch")
    first = (page - 1) * SCREENER_PAGE_SIZE + 1
    cells[1].markdown(f"<div style='text-align:center'>{first}-{min(count, first + SCREENER_PAGE_SIZE - 1)} of {count} "
                      f"· page {page}/{pages}</div>", unsafe_allow_html=True)
    cells[2].button("Next ›", key="screener_next_btn", disabled=page >= pages, on_click=set_screener_page,
                    args=(page + 1,), width="stretch")


def render_screener_pick(picked, shown, prices, ma_periods):
    """Daily candle chart of the picked stock, shown right under its row in the results table."""

    # Keep the Analyze and close buttons on one line on phones too.
    st.html("<style>.st-key-screener_pick_box [data-testid='stHorizontalBlock'] {flex-wrap: nowrap}"
            ".st-key-screener_pick_box [data-testid='stColumn'] {min-width: 0}"
            ".st-key-screener_pick_box [data-testid='stColumn']:last-child {flex: 0 0 3rem}</style>")
    with st.container(border=True, key="screener_pick_box"):
        show_chart(screener_candles_figure(prices[picked], picked, ma_periods), width="stretch",
                   key="screener_candles_chart")
        buttons = st.columns([4, 1], vertical_alignment="center")
        buttons[0].button(f"Analyze {picked} in Signal Analysis", type="primary", key="screener_open_btn",
                          on_click=open_in_signal_analysis, args=(picked,))
        buttons[1].button("✕", key="screener_close_chart_btn", help="Close the chart",
                          on_click=lambda: st.session_state.update(screener_picked=None))
    if st.session_state.pop("screener_scroll_to_chart", False):
        # Bring the picked row and its chart into view (the old chart above may have moved them up).
        components.html(f"""<script>
            const doc = window.parent.document;
            const box = doc.querySelector('.st-key-screener_pick_box');
            // Leave the picked row (just above the chart) in view.
            if (box) {{ box.style.scrollMarginTop = "160px"; box.scrollIntoView({{block: "start"}}); }}
            // {picked} {time.time()}
            </script>""", height=0)


def render_stock_screener():
    """Stock screen over a US index's members, with conditions picked by signal group."""

    market = "US"
    with settings_panel("Stocks to scan"):
        universe = st.selectbox("Universe", SCREENER_MARKETS[market]["universes"], key="screener_universe")
        if universe == "Custom list":
            custom_text = st.text_area("Tickers (comma or space separated)", value="AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA",
                                       key="screener_custom")
            members = pd.DataFrame({"Ticker": parse_ticker_list(custom_text), "Name": "", "Sector": "", "Industry": ""})
            members_error = ""
        else:
            members, members_error = load_universe_members(market, universe)
        market_caps = st.multiselect("Market cap", list(MARKET_CAP_BUCKETS), key="screener_market_caps",
                                     placeholder="Any size",
                                     help="Only list stocks of these sizes (market cap from Yahoo Finance). Empty = any size.")
        load_clicked = st.button(f"Load data for {len(members)} stocks", type="primary", key="screener_load_btn",
                                 disabled=members.empty)

    tickers = members["Ticker"].tolist()
    data_key = json.dumps([market, universe, tickers])
    loaded = st.session_state.get("screener_data")
    if load_clicked:
        progress = st.progress(0.0, text="Downloading prices...")
        prices = load_price_panel(tickers, progress=lambda value: progress.progress(value, text="Downloading prices..."))
        progress.empty()
        loaded = {"key": data_key, "prices": prices}
        st.session_state["screener_data"] = loaded
    is_loaded = loaded is not None and loaded["key"] == data_key
    prices = loaded["prices"] if is_loaded else {}

    # Per-ticker columns the signal groups read, beyond the price snapshot.
    groups_in_use = set(condition_table()["Signal"])
    scanned = [ticker for ticker in tickers if ticker in prices] if is_loaded else tickers
    extra = members.drop_duplicates("Ticker").set_index("Ticker")[["Name", "Sector", "Industry"]].reindex(scanned)
    extra = extra.fillna("").replace("nan", "")
    fundamentals_note = fundamentals_warning = ""
    if is_loaded and prices:
        # The results table leads with each stock's sector; fill missing ones from Yahoo for short lists.
        sectors_missing = extra["Sector"].eq("").any() and len(scanned) <= 150
        wants_yahoo = bool(market_caps) or sectors_missing or any(SIGNAL_GROUPS.get(group, {}).get("fundamental") for group in groups_in_use) or (
            bool(groups_in_use & {"Sector", "Industry"}) and (extra["Sector"].eq("") | extra["Industry"].eq("")).any())
        if wants_yahoo:
            progress = st.progress(0.0, text="Loading fundamentals from Yahoo...")
            fundamentals = load_fundamental_table(scanned, progress=lambda value: progress.progress(value, text="Loading fundamentals from Yahoo..."))
            progress.empty()
            # Yahoo can rate-limit or block quote lookups; the columns must exist anyway so the conditions
            # simply fail for stocks without data instead of crashing the table.
            fundamentals = fundamentals.reindex(index=scanned, columns=FUNDAMENTAL_COLUMNS)
            extra = extra.join(fundamentals, how="left")
            extra["Sector"] = extra["Sector"].where(extra["Sector"] != "", extra["Yahoo sector"].fillna(""))
            extra["Industry"] = extra["Industry"].where(extra["Industry"] != "", extra["Yahoo industry"].fillna(""))
            found = int(fundamentals.notna().any(axis=1).sum())
            fundamentals_note = f"Fundamentals for {found} of {len(scanned)} stocks (Yahoo Finance, refreshed every 12 hours)."
            if found < len(scanned) / 2:
                fundamentals_warning = (f"Yahoo Finance returned fundamentals for only {found} of {len(scanned)} stocks, "
                                        "so conditions on them fail for the rest. Yahoo may be rate-limiting; it retries "
                                        "the missing ones after 15 minutes.")
        if "Index" in groups_in_use:
            membership = index_membership(market, scanned)
            extra["Index"] = [membership.get(ticker, []) for ticker in extra.index]
    category_options = {
        "Index": [name for name in SCREENER_MARKETS[market]["universes"] if name != "Custom list"],
        "Sector": sorted(set(GICS_SECTORS) | {value for value in extra["Sector"] if value}),
        "Industry": sorted({value for value in extra["Industry"] if value}),
        "Analyst rating": ANALYST_RATINGS,
    }

    with settings_panel("Conditions"):
        caption("A stock must meet every condition. Tap a cell to change it; tick ✕ to remove a row. "
                   "\"Reads as\" shows how each row is read.")
        conditions = render_condition_editor(category_options)
    with settings_panel("More filters", expanded=False):
        use_high = st.checkbox("Within % of 52w high", value=True, key="screener_use_high")
        max_from_high = st.number_input("Max % below 52w high", 0.0, 100.0, 25.0, 1.0,
                                        key="screener_max_from_high", disabled=not use_high)
        min_price = st.number_input("Min price", 0.0, value=5.0, step=1.0, key="screener_min_price")
        min_volume = st.number_input("Min avg daily volume (shares)", 0.0, value=0.0, step=100000.0, key="screener_min_volume")
        cross_window = int(st.number_input("Cross window (bars)", 1, 60, 5, 1, key="screener_cross_window",
                                           help="Cross Above / Below counts when the cross happened within this many bars and still holds."))
        recent_days = int(st.number_input("New-high window (days)", min_value=1, max_value=120, value=20, step=1,
                                          key="screener_recent_days",
                                          help="The results show whether each stock made a new 52-week high in this many trading days."))
        ma_columns = st.columns(3)
        ma_fast = int(ma_columns[0].number_input("Short MA", min_value=2, max_value=400, value=20, step=1, key="screener_ma_fast"))
        ma_mid = int(ma_columns[1].number_input("Medium MA", min_value=2, max_value=400, value=50, step=1, key="screener_ma_mid"))
        ma_slow = int(ma_columns[2].number_input("Long MA", min_value=2, max_value=400, value=200, step=1, key="screener_ma_slow"))
        require_market = st.checkbox("Only list stocks when the Market Analysis filter passes", value=False,
                                     key="screener_require_gates")
    ma_periods = tuple(dict.fromkeys([ma_fast, ma_mid, ma_slow]))

    caption(
        "Scan an index's members for stocks that meet every condition. Each condition starts with a **signal group** "
        "(moving averages, price, valuation, growth, sector, analyst rating, earnings dates ...). Prices come from "
        "Yahoo Finance (cached for 6 hours); fundamentals are fetched only when a condition needs them."
    )
    if members.empty:
        st.error(f"Could not load the members of {universe}. {members_error} Try **Custom list** instead.")
        return
    if not is_loaded:
        st.info(f"Press **Load data for {len(tickers)} stocks** in the settings to download prices. A full index takes "
                "about a minute the first time, then it is cached.")
        return
    missing = [ticker for ticker in tickers if ticker not in prices]
    if missing:
        caption(f"No price data for {len(missing)} ticker(s): {', '.join(missing[:20])}{' ...' if len(missing) > 20 else ''}")
    if not prices:
        st.error("No price data was returned. Yahoo Finance may be rate-limiting; try again in a few minutes.")
        return
    if fundamentals_warning:
        st.warning(fundamentals_warning)
    elif fundamentals_note:
        caption(fundamentals_note)

    screen_settings = dict(
        max_pct_from_high=float(max_from_high) if use_high else None,
        min_price=float(min_price) if min_price > 0 else None,
        min_avg_volume=float(min_volume) if min_volume > 0 else None,
        cross_window=cross_window,
        ma_periods=ma_periods,
        recent_days=recent_days,
        market_caps=market_caps,
    )
    # Screening a full index takes a couple of seconds; a tap on the table, a sort or a page turn reruns the
    # page with the same screen, so the last result is kept and reused until the data or a setting changes.
    screen_key = json.dumps([data_key, conditions, screen_settings, date.today().isoformat(),
                             int(pd.util.hash_pandas_object(extra.astype(str), index=True).sum())], default=str)
    cached = st.session_state.get("screener_results_cache")
    if cached and cached[0] == screen_key:
        results = cached[1]
    else:
        results = screen_stocks(prices, conditions, extra=extra, **screen_settings)
        st.session_state["screener_results_cache"] = (screen_key, results)
    if results.empty:
        st.warning("No stocks to screen.")
        return
    passing = results[results["Pass"]]
    if require_market:
        market_ok = st.session_state.get("market_filter_ok")
        if market_ok is None:
            st.info("Open the **Market Analysis** tab once to evaluate the market filter; it is ignored for now.")
        elif not market_ok:
            st.error(f"{len(passing)} stock(s) meet the conditions, but they are hidden because the market filter fails "
                     "(see Market Analysis).")
            return
    st.success(f"**{len(passing)} of {len(results)} stocks pass** "
               + ", ".join(condition_label(condition) for condition in conditions)
               + (f", within {max_from_high:g}% of the 52w high" if use_high else "")
               # "$" starts LaTeX in Markdown.
               + (f", market cap {', '.join(market_caps)}".replace("$", "\\$") if market_caps else ""))
    shown = passing.copy()
    if "Index" in shown:
        shown["Index"] = shown["Index"].apply(lambda value: ", ".join(value) if isinstance(value, list) else "")
    # A small chart of the last 3 months of daily closes takes the place of the Pass column.
    shown["Last 3 months"] = [close_sparkline(prices.get(ticker)) for ticker in shown.index]
    # The columns after Close / Change % follow the signal groups in use.
    group_columns = [condition_column(condition) for condition in conditions if condition["group"] not in (MOVING_AVERAGE, RATE_OF_CHANGE)]
    base_columns = ["Last 3 months", "Name", "Close", "Change %"] + (["Mkt cap ($B)"] if market_caps else [])
    display_columns = list(dict.fromkeys(base_columns + group_columns + [f"Close vs SMA {p} %" for p in ma_periods] + [
        "% from 52w high", f"New 52w high in last {recent_days}d", "Volume / avg", "Return 1m %", "Return 3m %"]))
    display_columns = [column for column in display_columns if column in shown.columns]
    caption("Tap a stock to see its daily chart right under it; tap it again to close the chart.")
    number_columns = [column for column in display_columns if pd.api.types.is_float_dtype(shown[column])]
    column_config = {column: st.column_config.NumberColumn(format="%.2f") for column in number_columns}
    column_config["Last 3 months"] = st.column_config.LineChartColumn("3 months", width="small", color="auto",
                                                                      help="Daily close over the last 3 months; green when "
                                                                           "it ended higher than it started, red when lower.")
    column_config["Sector"] = st.column_config.TextColumn("Sector", width="small")
    # The sector leads each row, where a row checkbox used to be; a tap on any cell picks the stock.
    sectors = shown["Sector"] if "Sector" in shown else pd.Series("", index=shown.index)
    table_rows = shown[[column for column in display_columns if column != "Sector"]].copy()
    table_rows.insert(0, "Ticker", table_rows.index)
    table_rows.insert(0, "Sector", sectors.fillna("").map(lambda value: SHORT_SECTORS.get(value, value)))
    all_shown = shown
    # Sorting happens here, not in the table's own headers: a header sort would only reorder one half of a
    # table split around an open chart.
    sort_options = ["Sector", "Ticker"] + [column for column in display_columns
                                           if column in number_columns or column in ("Name",)]
    st.html("<style>.st-key-screener_sort [data-testid='stHorizontalBlock'] {flex-wrap: nowrap}"
            ".st-key-screener_sort [data-testid='stColumn'] {min-width: 0}</style>")
    sort_cells = st.container(key="screener_sort").columns([1, 1], vertical_alignment="bottom")
    sort_by = sort_cells[0].selectbox("Sort by", sort_options,
                                      index=sort_options.index("% from 52w high") if "% from 52w high" in sort_options else 0,
                                      key="screener_sort_by", on_change=set_screener_page, args=(1,))
    direction = sort_cells[1].segmented_control("Order", ["↑ Low", "↓ High"],
                                                default="↑ Low" if sort_by in ("Sector", "Ticker", "Name") else "↓ High",
                                                key=f"screener_sort_order_{sort_by}", on_change=set_screener_page,
                                                args=(1,)) or "↓ High"
    ascending = direction.startswith("↑")
    # Ties (e.g. stocks in one sector) keep the screen's own order, nearest the 52-week high first.
    table_rows = table_rows.iloc[np.lexsort([np.arange(len(table_rows)),
                                             table_rows[sort_by].rank(method="dense", ascending=ascending,
                                                                      na_option="bottom").to_numpy()])]
    shown = shown.loc[table_rows.index]
    # 10 stocks a page keeps the page quick on phones.
    pages = max(1, -(-len(table_rows) // SCREENER_PAGE_SIZE))
    page = min(max(1, int(st.session_state.get("screener_page", 1))), pages)
    st.session_state["screener_page"] = page
    first = (page - 1) * SCREENER_PAGE_SIZE
    table_rows = table_rows.iloc[first:first + SCREENER_PAGE_SIZE]
    shown = shown.loc[table_rows.index]
    picked = st.session_state.get("screener_picked")
    if picked not in shown.index or picked not in prices:
        picked = None
    # The chart opens under the picked row: the table is split into the rows down to it and the rows after.
    # Tables are full height (no scrolling inside them), so the page scrolls and the chart stays next to its row.
    # Their keys follow the pick, so each new layout starts with nothing selected; the picked row is highlighted.
    if picked is None:
        parts = [("all", table_rows)]
    else:
        position = shown.index.get_loc(picked)
        parts = [("top", table_rows.iloc[:position + 1]), ("bottom", table_rows.iloc[position + 1:])]
    for part, rows in parts:
        if rows.empty:
            continue
        table = rows
        if picked is not None and part == "top":
            table = table.style.apply(
                lambda row: ["background-color: rgba(255, 196, 0, 0.25)" if row["Ticker"] == picked else "" for _ in row],
                axis=1)
        event = st.dataframe(table, width="stretch", height=38 + 35 * len(rows), column_config=column_config,
                             hide_index=True, on_select="rerun", selection_mode="single-cell",
                             key=f"screener_{part}_{picked}_table")
        selection = getattr(event, "selection", None) if event is not None else None
        cells = list(getattr(selection, "cells", None) or (selection or {}).get("cells", []) or [])
        row_number = cells[0][0] if cells else None
        if row_number is not None and row_number < len(rows):
            ticker = rows["Ticker"].iloc[row_number]
            st.session_state["screener_picked"] = None if ticker == picked else ticker
            st.session_state["screener_scroll_to_chart"] = ticker != picked
            st.rerun()
        if part != "bottom" and picked is not None:
            render_screener_pick(picked, shown, prices, ma_periods)
    if pages > 1:
        render_screener_pager(page, pages, len(passing))
    st.download_button(
        "Download results (CSV)",
        all_shown.drop(columns="Last 3 months").to_csv().encode("utf-8"),
        file_name=f"screener_{market}_{pd.Timestamp(date.today()):%Y%m%d}.csv",
        mime="text/csv",
    )


# ============================================================
# Backtest / Signal Analysis / Validate: strategy settings
# ============================================================

SETUP_OPTIONS = {
    "Moving-average rule": "ma_rule",
    "Breakout (new high/low on volume)": "breakout",
    "Pullback in trend (dip to the EMA, then reversal)": "pullback",
    "Reversal (buy a breakdown in an uptrend)": "reversal",
    "Day breakout (above the N-day high, hold on a top-third close)": "day_breakout",
    "MACD + Bollinger breakout (MACD turns up, bands widen, above a rising SMA)": "macd_bollinger",
    "Early MACD golden cross (buy a bullish divergence after a dead cross)": "macd_divergence",
    "First-bar day trade (the first five-minute bar decides the day)": "opening_bar",
}
OPENING_BAR_RULE = next(label for label, setup in SETUP_OPTIONS.items() if setup == "opening_bar")
INTRADAY_TIMEFRAMES = {"1 min": 1, "5 min": 5, "15 min": 15}


def strategy_settings(tab="Backtest"):
    """Ticker, dates, signal rule and risk settings shared by Backtest, Signal Analysis and Validate.

    Returns a namespace of the settings, or None (after saying why) when the ticker or dates are not usable.
    """

    # The first-bar day trade runs on the ~60 days of 5-minute bars Yahoo keeps, so timeframe and dates do not apply.
    intraday = st.session_state.get("signal_rule") == OPENING_BAR_RULE
    bar_minutes = 5
    timeframe = st.session_state.get("timeframe", "Daily")
    date_range = st.session_state.get("date_range", (date(2022, 1, 1), date.today()))
    with settings_panel("Ticker & dates"):
        ticker = normalize_symbol(st.text_input("Ticker Symbol", value="AAPL", key="ticker_input"))
        if intraday:
            date_range = (date.today() - timedelta(days=60), date.today())
            intraday_label = st.selectbox(
                "Timeframe", list(INTRADAY_TIMEFRAMES), index=1, key="intraday_timeframe",
                help="Bar length of the day trade. Yahoo keeps about 60 days of 5- and 15-minute bars and about "
                "30 days of 1-minute bars, so that is the period tested.")
            bar_minutes = INTRADAY_TIMEFRAMES[intraday_label]
        else:
            timeframe = st.selectbox("Timeframe", ["Daily", "Weekly", "Monthly"], index=0, key="timeframe")
            date_range = st.date_input(
                "Date Range",
                value=(date(2022, 1, 1), date.today()),
                max_value=date.today(),
                format="YYYY-MM-DD",
                key="date_range",
            )
        account_size = st.session_state.get("account_size", 100000.0)
        if tab != "Validate":  # Validate reports results in R, so the account size does not change them.
            account_size = st.number_input(
                "Account size ($)",
                min_value=1000.0,
                value=100000.0,
                step=5000.0,
                key="account_size",
                help="Starting equity for the Backtest tab and the equity used for position sizing. The first-bar "
                "day trade uses it as the capital allocated to the stock.",
            )

    # Moving-average rule defaults (also used for the Backtest chart's MA lines).
    fast_type, fast_period, slow_type, slow_period = "SMA", 50, "SMA", 200
    buy_left, buy_operator, buy_right = "Fast_MA", "Cross Above", "Slow_MA"
    sell_left, sell_operator, sell_right = "Fast_MA", "Cross Below", "Slow_MA"
    breakout_lookback, volume_multiple = 20, 1.5
    pullback_ema, trend_mid, trend_slow = 20, 50, 200
    swing_bars, pullback_bars, min_depth_atr = 20, 5, 1.5
    keep_fraction = 2 / 3
    exit_ma, max_hold_bars = 200, 0
    macd_ma, macd_stop_pct, macd_exit_on_ma_down, macd_cooldown = 20, 3.0, False, 1
    day_stop_pct, day_breakeven_pct, day_intraday_stop = 3.0, 2.0, False
    macd_widen_days, macd_widen_pct, macd_bb_std = 5, 10.0, 2.0
    macd_rise_days, macd_low_days, macd_wait_days = 2, 3, 15
    opening_bar = None

    with settings_panel("Signal"):
        setup_label = st.selectbox(
            "Signal rule",
            list(SETUP_OPTIONS),
            index=0,
            key="signal_rule",
            help="Used by every tab: the Backtest buys and sells on it, Signal Analysis builds a trade plan from it, "
            "and Validate replays it.",
        )
        setup = SETUP_OPTIONS[setup_label]

        if setup == "ma_rule":
            ma_columns = st.columns(2)
            fast_type = ma_columns[0].selectbox("Fast MA Type", ["EMA", "SMA"], index=1, key="fast_type")
            fast_period = int(ma_columns[1].number_input("Fast MA Period", min_value=1, value=50, step=1, key="fast_period"))
            slow_type = ma_columns[0].selectbox("Slow MA Type", ["EMA", "SMA"], index=1, key="slow_type")
            slow_period = int(ma_columns[1].number_input("Slow MA Period", min_value=1, value=200, step=1, key="slow_period"))

            st.markdown("**Buy when**")
            buy_left = st.selectbox("Buy left signal", MA_RULE_SERIES, index=1, key="buy_left", label_visibility="collapsed")
            buy_operator = st.selectbox("Buy operator", MA_RULE_OPERATORS, index=4, key="buy_operator", label_visibility="collapsed")
            buy_right = st.selectbox("Buy right signal", MA_RULE_SERIES, index=2, key="buy_right", label_visibility="collapsed")

            st.markdown("**Sell / exit when**")
            sell_left = st.selectbox("Sell left signal", MA_RULE_SERIES, index=1, key="sell_left", label_visibility="collapsed")
            sell_operator = st.selectbox("Sell operator", MA_RULE_OPERATORS, index=5, key="sell_operator", label_visibility="collapsed")
            sell_right = st.selectbox("Sell right signal", MA_RULE_SERIES, index=2, key="sell_right", label_visibility="collapsed")
        elif setup == "breakout":
            breakout_lookback = int(st.number_input("Breakout lookback (bars)", min_value=2, max_value=250, value=20, step=1,
                                                    key="breakout_lookback"))
            volume_multiple = st.number_input("Breakout volume (x 50-bar average)", min_value=1.0, max_value=5.0, value=1.5, step=0.1,
                                              key="volume_multiple")
            exit_ma = int(st.number_input("Sell when the close is below this SMA (bars)", min_value=5, max_value=400,
                                          value=200, step=10, key="breakout_exit_ma"))
            caption(
                f"Buy: the first close above the prior {breakout_lookback}-bar high. Signal Analysis also needs "
                f"{volume_multiple:g}x average volume for a BUY (otherwise WATCH); the Backtest takes every breakout, "
                f"since the volume filter did not improve results in testing. Sell / exit (Backtest): the first close "
                f"below the {exit_ma}-bar SMA. A breakdown below the prior {breakout_lookback}-bar low is the bearish signal."
            )
        elif setup == "day_breakout":
            breakout_lookback = int(st.number_input("Breakout above the prior N-day high", min_value=1, max_value=250,
                                                    value=10, step=1, key="signal_day_breakout_lookback"))
            keep_fraction = exit_pct_slider("signal_day_breakout_exit_pct")
            stop_columns = st.columns(2)
            day_stop_pct = float(stop_columns[0].number_input(
                "Stop: sell this % below the entry (0 = off)", min_value=0.0, max_value=30.0,
                value=3.0, step=0.5, key="day_breakout_stop_pct"))
            day_breakeven_pct = float(stop_columns[1].number_input(
                "Move the stop to the entry once the price is this % above it (0 = off)", min_value=0.0,
                max_value=30.0, value=2.0, step=0.5, key="day_breakout_breakeven_pct",
                help="Once a day's high after the entry reaches this % above the entry, the first close at or "
                "below the entry sells, so a winner is not allowed to turn into a loss."))
            if day_stop_pct or day_breakeven_pct:
                day_intraday_stop = st.checkbox(
                    "Stops trigger during the day (like a resting stop order)", value=False,
                    key="day_breakout_intraday_stop",
                    help="Off: the stops only sell on a close at or below them. On: any day whose low reaches the "
                    "stop sells at the stop price, or at the open when the stock gaps below it, as a live stop "
                    "order at IBKR would.")
            caption(
                f"Buy: price trades above the prior {breakout_lookback}-day high (buy-stop at that level) and closes "
                f"within {(1 - keep_fraction) * 100:.0f}% of the day's range from its high. Sell / exit: the first close "
                "further below the high than that"
                + (f", or a close {day_stop_pct:g}% below the entry" if day_stop_pct else "")
                + (f", or, once the price has been {day_breakeven_pct:g}% above the entry, a close back at the entry"
                   if day_breakeven_pct else "")
                + (" (stops trigger during the day: sold at the stop, or at the open on a gap)"
                   if day_intraday_stop else "")
                + ". Long only."
            )
        elif setup == "macd_bollinger":
            macd_ma = int(st.number_input("Moving average and Bollinger period (days)", min_value=5, max_value=100,
                                          value=20, step=1, key="macd_ma"))
            macd_bb_std = float(st.number_input(
                "Bollinger band width (standard deviations)", min_value=0.5, max_value=5.0, value=2.0, step=0.1,
                key="macd_bb_std",
                help="The bands sit this many standard deviations of the close above and below the SMA. 2 is the "
                "usual setting. Wider bands are drawn further out, but the widening test compares band width with "
                "itself N days before, so it gives the same buys at any setting."))
            widen_columns = st.columns(2)
            macd_widen_pct = float(widen_columns[0].number_input(
                "Bands at least this % wider", min_value=0.0, max_value=200.0, value=10.0, step=5.0,
                key="macd_widen_pct", help="Band width = (upper - lower) / SMA. 0% means just wider."))
            macd_widen_days = int(widen_columns[1].number_input(
                "than this many days before", min_value=1, max_value=20, value=5, step=1, key="macd_widen_days",
                help="1 day and 0% is the loosest reading: any uptick in width, even while the bands are still "
                "narrowing overall."))
            macd_stop_pct = float(st.number_input("Stop: sell when the close is this % below the entry (0 = off)",
                                                  min_value=0.0, max_value=30.0, value=3.0, step=0.5,
                                                  key="macd_stop_pct"))
            macd_exit_on_ma_down = st.checkbox(f"Also sell when the SMA {macd_ma} turns down", value=False,
                                               key="macd_exit_on_ma_down")
            macd_cooldown = int(st.number_input("Days to wait after a sell before buying again", min_value=0,
                                                max_value=20, value=1, step=1, key="macd_cooldown"))
            caption(
                f"Buy at the close when, on the same day, the MACD (12, 26, 9) histogram turns from negative to "
                f"positive, the Bollinger Bands ({macd_ma}, {macd_bb_std:g}) are at least {macd_widen_pct:g}% wider than {macd_widen_days} "
                f"day(s) before, and the close is above "
                f"the SMA {macd_ma}, which is rising. Sell / exit: the first close below the SMA {macd_ma}"
                + (f", or a close {macd_stop_pct:g}% below the entry" if macd_stop_pct else "")
                + (f", or the SMA {macd_ma} turning down" if macd_exit_on_ma_down else "")
                + f". Then wait {macd_cooldown} day(s) before the next buy. Long only, full position (the post's KD "
                "add-on and 20% sizing are not simulated here)."
            )
        elif setup == "macd_divergence":
            div_columns = st.columns(2)
            macd_rise_days = int(div_columns[0].number_input(
                "MACD histogram rising this many days in a row", min_value=1, max_value=10, value=2, step=1,
                key="macd_rise_days",
                help="After a dead cross the histogram (MACD minus its signal line) is negative. Rising means the gap "
                "is closing, so a golden cross may follow."))
            macd_low_days = int(div_columns[1].number_input(
                "Price's new low within this many days", min_value=0, max_value=20, value=3, step=1,
                key="macd_low_days",
                help="Price must have made its lowest low since the dead cross after the histogram's lowest point, "
                "this recently: the bullish divergence. In testing this filter is what made the early buy pay."))
            macd_wait_days = int(div_columns[0].number_input(
                "Sell if no golden cross within this many days", min_value=1, max_value=60, value=15, step=1,
                key="macd_wait_days"))
            macd_stop_pct = float(div_columns[1].number_input(
                "Stop: sell when the close is this % below the entry (0 = off)", min_value=0.0, max_value=30.0,
                value=0.0, step=0.5, key="macd_div_stop_pct",
                help="Off by default: in testing a stop made results worse."))
            macd_cooldown = 0
            caption(
                f"Buy at the close, before the golden cross: after a MACD (12, 26, 9) dead cross, the histogram has "
                f"risen {macd_rise_days} day(s) in a row and price made a new low since the dead cross after the "
                f"histogram's low, within the last {macd_low_days} day(s). Sell / exit: the next dead cross; before "
                f"the golden cross, sell if the histogram makes a new low or no golden cross comes within "
                f"{macd_wait_days} days"
                + (f", or a close {macd_stop_pct:g}% below the entry" if macd_stop_pct else "")
                + ". Long only, full position."
            )
        elif setup == "opening_bar":
            opening_bar = opening_bar_settings(account_size, bar_minutes)
        elif setup == "pullback":
            trend_columns = st.columns(2)
            trend_mid = int(trend_columns[0].number_input("Trend fast MA (bars)", min_value=5, max_value=250, value=50, step=1, key="trend_mid"))
            trend_slow = int(trend_columns[1].number_input("Trend slow MA (bars)", min_value=10, max_value=400, value=200, step=1, key="trend_slow"))
            pullback_columns = st.columns(2)
            pullback_ema = int(pullback_columns[0].number_input("Pullback EMA (bars)", min_value=2, max_value=100, value=20, step=1, key="pullback_ema"))
            swing_bars = int(pullback_columns[1].number_input("Swing high lookback (bars)", min_value=2, max_value=120, value=20, step=1, key="swing_bars"))
            pullback_bars = int(pullback_columns[0].number_input("Pullback window (bars)", min_value=2, max_value=30, value=5, step=1, key="pullback_bars"))
            min_depth_atr = float(pullback_columns[1].number_input("Min dip depth (ATR)", min_value=0.0, max_value=10.0, value=1.5, step=0.1, key="min_depth_atr"))
            caption(
                f"Buy: {trend_mid}-bar MA rising and above the {trend_slow}-bar MA, a dip of at least {min_depth_atr:g} ATR "
                f"from the {swing_bars}-bar high reaching the {pullback_ema} EMA within the last {pullback_bars} bars, then a "
                "close above the prior high. Sell / exit: the mirror image in a downtrend."
            )
        else:
            breakout_lookback = int(st.number_input("Breakdown lookback (bars)", min_value=2, max_value=250, value=20, step=1,
                                                    key="breakdown_lookback"))
            trend_columns = st.columns(2)
            trend_mid = int(trend_columns[0].number_input("Trend fast MA (bars)", min_value=5, max_value=250, value=50, step=1, key="trend_mid"))
            trend_slow = int(trend_columns[1].number_input("Trend slow MA (bars)", min_value=10, max_value=400, value=200, step=1, key="trend_slow"))
            max_hold_bars = int(st.number_input("Sell after at most this many bars", min_value=1, max_value=60,
                                                value=10, step=1, key="reversal_max_hold"))
            caption(
                f"Buy: the first close below the prior {breakout_lookback}-bar low while the close is above the "
                f"{trend_slow}-bar MA and the {trend_mid}-bar MA is above it. Sell / exit (Backtest): the first close "
                f"above the prior bar's high, the bounce, or after {max_hold_bars} bars."
            )

        if setup == "ma_rule":
            preview = {"fast_type": fast_type, "fast_period": fast_period, "slow_type": slow_type,
                       "slow_period": slow_period, "buy": (buy_left, buy_operator, buy_right),
                       "sell": (sell_left, sell_operator, sell_right)}
            diagram = ma_rule_figure(f"{fast_type} {fast_period}", f"{slow_type} {slow_period}",
                                     describe_ma_rule(preview, "buy"), describe_ma_rule(preview, "sell"))
        elif setup == "breakout":
            diagram = breakout_figure(breakout_lookback, volume_multiple, exit_ma)
        elif setup == "pullback":
            diagram = pullback_figure(pullback_ema, trend_mid, trend_slow, min_depth_atr, swing_bars, pullback_bars)
        elif setup == "reversal":
            diagram = reversal_figure(breakout_lookback, trend_mid, trend_slow, max_hold_bars)
        elif setup == "macd_bollinger":
            diagram = macd_bollinger_figure(macd_ma, macd_stop_pct, macd_exit_on_ma_down, macd_widen_pct, macd_widen_days)
        elif setup == "macd_divergence":
            diagram = macd_divergence_figure(macd_rise_days, macd_low_days, macd_wait_days, macd_stop_pct)
        elif setup == "opening_bar":
            diagram = opening_bar_figure(opening_bar.min_move, opening_bar.skip_bars, opening_bar.exit_mode,
                                         opening_bar.bar_minutes, opening_bar.custom_exit)
        else:
            diagram = day_breakout_figure(breakout_lookback, "top_range", keep_fraction)
        show_rule_diagram(diagram)

        # The Backtest is long only and the reversal and day-breakout rules have no short side. The first-bar day
        # trade has its own short setting.
        allow_short = bool(st.session_state.get("allow_short", False))
        if tab != "Backtest" and setup not in ("reversal", "day_breakout", "macd_bollinger", "macd_divergence",
                                                    "opening_bar"):
            allow_short = st.checkbox("Allow short trades (otherwise sell signals mean exit)", value=False,
                                      key="allow_short")
        elif setup in ("reversal", "day_breakout", "macd_bollinger", "macd_divergence", "opening_bar"):
            allow_short = False

    commission_plan, slippage = "tiered", 0.01
    sizing, pyramid_first_pct, pyramid_add_pct, pyramid_step_pct = pyramid.SIZING_FULL, 25.0, 25.0, 5.0
    if tab == "Backtest":
        commission_plan, slippage = trading_cost_settings()
        if setup != "opening_bar":
            sizing, pyramid_first_pct, pyramid_add_pct, pyramid_step_pct = position_building_settings()
        if opening_bar is not None:
            opening_bar.commission_plan, opening_bar.slippage = commission_plan, slippage

    if setup == "opening_bar" and tab != "Backtest":
        st.info("The first-bar day trade trades on 5-minute bars, so it runs in the Backtest tab only.")
        return None

    # Sizing and confidence only shape the trade plan (Signal Analysis) and which replayed trades are taken
    # (Validate); the Backtest holds a full position on every signal. The intraday trigger cannot be replayed.
    risk_pct = float(st.session_state.get("risk_pct", 1.0))
    max_position_pct = float(st.session_state.get("max_position_pct", 25.0))
    full_size_confidence = st.session_state.get("full_size_confidence", 75)
    half_size_confidence = st.session_state.get("half_size_confidence", 60)
    opening_range_minutes = st.session_state.get("opening_range_minutes", 30)
    if tab != "Backtest":
        with settings_panel("Risk & sizing", expanded=False):
            if tab == SIGNAL_TAB:
                risk_pct = st.number_input("Risk per trade (% of equity)", min_value=0.1, max_value=5.0, value=1.0,
                                           step=0.1, key="risk_pct")
                max_position_pct = st.number_input("Max position (% of equity)", min_value=1.0, max_value=100.0,
                                                   value=25.0, step=1.0, key="max_position_pct")
            full_size_confidence = slider_with_input(
                "Full-size confidence threshold", 50, 95, 75, key="full_size_confidence",
                help="Confidence = 50 + 50 x the weighted score of signal quality, "
                "trend, volume, intraday, fundamentals and historical edge.")
            half_size_confidence = slider_with_input("Half-size confidence threshold", 40, 90, 60, key="half_size_confidence")
            if tab == SIGNAL_TAB:
                opening_range_minutes = st.selectbox(
                    "Intraday opening range (minutes)", [15, 30, 60], index=1, key="opening_range_minutes",
                    help="On the session after the daily signal, the entry is the first 5-minute close above this "
                    "opening range, the daily trigger and VWAP.")

    ma_rule = {
        "fast_type": fast_type,
        "fast_period": int(fast_period),
        "slow_type": slow_type,
        "slow_period": int(slow_period),
        "buy": (buy_left, buy_operator, buy_right),
        "sell": (sell_left, sell_operator, sell_right),
    }
    signal_settings = AnalysisSettings(
        setup=setup,
        allow_short=allow_short,
        breakout_lookback=breakout_lookback,
        volume_multiple=float(volume_multiple),
        opening_range_minutes=int(opening_range_minutes),
        ma_rule=ma_rule if setup == "ma_rule" else None,
        pullback_ema=pullback_ema,
        trend_mid=trend_mid,
        trend_slow=trend_slow,
        swing_bars=swing_bars,
        pullback_bars=pullback_bars,
        min_depth_atr=min_depth_atr,
        keep_fraction=keep_fraction,
        exit_ma=exit_ma,
        macd_ma=macd_ma,
        macd_stop_pct=macd_stop_pct,
        macd_exit_on_ma_down=macd_exit_on_ma_down,
        macd_widen_days=macd_widen_days,
        macd_widen_pct=macd_widen_pct,
        macd_bb_std=macd_bb_std,
        macd_rise_days=macd_rise_days,
        macd_low_days=macd_low_days,
        macd_wait_days=macd_wait_days,
    )
    risk_settings = RiskSettings(
        account_equity=float(account_size),
        risk_pct=float(risk_pct),
        max_position_pct=float(max_position_pct),
        full_size_confidence=float(max(full_size_confidence, half_size_confidence)),
        half_size_confidence=float(min(full_size_confidence, half_size_confidence)),
    )

    if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
        st.info("Please select both a start date and an end date.")
        return None
    start_date, end_date = date_range
    if start_date > end_date:
        st.error("The start date must be earlier than the end date.")
        return None
    ticker = ticker.strip().upper()
    if not ticker:
        st.error("Please enter a ticker symbol.")
        return None

    return SimpleNamespace(
        ticker=ticker, timeframe=timeframe, start_date=start_date, end_date=end_date, account_size=account_size,
        setup=setup, setup_label=setup_label, fast_type=fast_type, fast_period=fast_period, slow_type=slow_type,
        slow_period=slow_period, buy_left=buy_left, buy_operator=buy_operator, buy_right=buy_right,
        sell_left=sell_left, sell_operator=sell_operator, sell_right=sell_right, breakout_lookback=breakout_lookback,
        volume_multiple=volume_multiple, ma_rule=ma_rule, signal_settings=signal_settings, risk_settings=risk_settings,
        max_hold_bars=max_hold_bars, opening_bar=opening_bar, macd_ma=macd_ma, macd_stop_pct=macd_stop_pct,
        macd_cooldown=macd_cooldown, macd_bb_std=macd_bb_std, commission_plan=commission_plan, slippage=slippage,
        day_stop_pct=day_stop_pct, day_breakeven_pct=day_breakeven_pct, day_intraday_stop=day_intraday_stop,
        sizing=sizing, pyramid_first_pct=pyramid_first_pct, pyramid_add_pct=pyramid_add_pct,
        pyramid_step_pct=pyramid_step_pct,
    )


# ============================================================
# Backtest tab
# ============================================================

# Seven stacked panels, each with its legend under it.
BACKTEST_CHART_HEIGHT = 2200
BACKTEST_PANEL_GAP_PX = 120


def rule_conditions(df, s):
    """Buy and sell conditions of the Backtest's signal rule (any rule but the first-bar day trade)."""

    if s.setup == "ma_rule":
        _, _, buy_condition, sell_condition = ma_rule_conditions(df, s.ma_rule)
        return buy_condition, sell_condition
    signals = detect_signals(df, s.setup, s.breakout_lookback, float(s.volume_multiple),
                             **s.signal_settings.detector_kwargs())
    buy_condition = signals["Signal_Up"].fillna(False).astype(bool)
    sell_column = "Exit_Long" if "Exit_Long" in signals else "Signal_Down"
    return buy_condition, signals[sell_column].fillna(False).astype(bool)


def run_rule_positions(df, buy_condition, sell_condition, s):
    """The position engine with the rule's own time exit, stop and wait after a sell."""

    macd_rule = s.setup in ("macd_bollinger", "macd_divergence")
    day_rule = s.setup == "day_breakout"
    stop_pct = s.macd_stop_pct if macd_rule else getattr(s, "day_stop_pct", 0.0) if day_rule else 0.0
    result = run_position_engine(df, buy_condition, sell_condition,
                                 max_hold=s.max_hold_bars if s.setup == "reversal" else 0,
                                 stop_pct=stop_pct,
                                 cooldown=s.macd_cooldown if macd_rule else 0,
                                 breakeven_pct=getattr(s, "day_breakeven_pct", 0.0) if day_rule else 0.0,
                                 intraday_stop=bool(getattr(s, "day_intraday_stop", False)) if day_rule else False)
    if getattr(s, "sizing", pyramid.SIZING_FULL) == pyramid.SIZING_PYRAMID:
        result["Units"], result["Add_Signal"] = pyramid.pyramid_units(
            result["Close"], result["Raw_Position"], s.pyramid_first_pct, s.pyramid_add_pct, s.pyramid_step_pct)
        result["Position"] = result["Units"].shift(1).fillna(0.0)
    return result


def strategy_with_params(s, params):
    """A copy of the strategy settings ``s`` with searched values (keyed by their Session State keys) in place."""

    s = SimpleNamespace(**vars(s))
    settings = {}
    for key, value in params.items():
        if key in ("fast_period", "slow_period", "fast_type", "slow_type"):
            setattr(s, key, value)
            s.ma_rule = {**s.ma_rule, key: value}
            settings["ma_rule"] = s.ma_rule
        elif key in ("breakout_lookback", "breakdown_lookback", "signal_day_breakout_lookback"):
            s.breakout_lookback = int(value)
            settings["breakout_lookback"] = int(value)
        elif key == "breakout_exit_ma":
            settings["exit_ma"] = int(value)
        elif key == "signal_day_breakout_exit_pct":
            settings["keep_fraction"] = 1 - value / 100
        elif key == "reversal_max_hold":
            s.max_hold_bars = int(value)
        elif key == "macd_cooldown":
            s.macd_cooldown = int(value)
        elif key == "macd_div_stop_pct":
            s.macd_stop_pct = float(value)
            settings["macd_stop_pct"] = float(value)
        elif key in ("day_breakout_stop_pct", "day_breakout_breakeven_pct"):
            setattr(s, "day_stop_pct" if key == "day_breakout_stop_pct" else "day_breakeven_pct", float(value))
        else:
            if key == "macd_stop_pct":
                s.macd_stop_pct = float(value)
            if key == "macd_ma":
                s.macd_ma = int(value)
            settings[key] = value
    s.signal_settings = dataclasses.replace(s.signal_settings, **settings)
    return s


def rule_backtest(price_df, s, params=None):
    """Equity (with costs) and buy markers of the signal rule over ``price_df``, optionally with searched values."""

    if params:
        s = strategy_with_params(s, params)
    buy_condition, sell_condition = rule_conditions(price_df, s)
    result = run_rule_positions(price_df, buy_condition, sell_condition, s)
    result["Equity"], _, _ = equity_with_costs(result, s.account_size, s.commission_plan, s.slippage)
    return result[["Close", "Equity", "Buy_Signal"]]


def describe_params(params, space):
    labels = {param.key: param.label for param in space.params}
    return ", ".join(f"{labels.get(key, key)} {value:g}" if isinstance(value, (int, float)) else f"{labels.get(key, key)} {value}"
                     for key, value in params.items())


def apply_params(params):
    """Button callback: put searched values into the rule's settings (and a slider's number box)."""

    for key, value in params.items():
        st.session_state[key] = value
        if f"{key}_input" in st.session_state:
            st.session_state[f"{key}_input"] = value


def optimizer_chart(trials, space, searched, picks):
    """Tuning score against each searched parameter: a broad band of high dots is a plateau, a lone dot a spike."""

    params = [param for param in space.params if param.key in searched]
    scored = trials.loc[trials["status"].eq("ok")]
    columns = 1 if MOBILE or len(params) == 1 else 2
    rows = -(-len(params) // columns)
    fig = make_subplots(rows=rows, cols=columns, subplot_titles=[param.label for param in params],
                        vertical_spacing=min(0.5 / max(rows, 1), 0.12), horizontal_spacing=0.08)
    for number, param in enumerate(params):
        row, col = number // columns + 1, number % columns + 1
        fig.add_trace(go.Scatter(
            x=scored[param.key], y=scored["score"], mode="markers", name="Trial", showlegend=number == 0,
            marker=dict(color=scored["trial"], colorscale="Blues", cmin=0, cmax=max(scored["trial"].max(), 1),
                        size=8, line=dict(color="gray", width=0.5)),
            customdata=scored["trial"],
            hovertemplate=f"{param.label}: %{{x}}<br>Tuning score: %{{y:.2f}}<br>Trial %{{customdata}}<extra></extra>",
        ), row=row, col=col)
        for label, pick, color, symbol in picks:
            if pick is None:
                continue
            fig.add_trace(go.Scatter(
                x=[pick[param.key]], y=[pick["score"]], mode="markers", name=label, showlegend=number == 0,
                marker=dict(color=color, size=19 if symbol == "diamond" else 14, symbol=symbol,
                            line=dict(color="black", width=1)),
                hovertemplate=f"{label}<br>{param.label}: %{{x}}<br>Tuning score: %{{y:.2f}}<extra></extra>",
            ), row=row, col=col)
        fig.update_yaxes(title_text="Tuning score" if col == 1 else None, row=row, col=col)
    # On phones the chart toolbar sits over the top, so leave room above the first panel's title.
    fig.update_layout(height=max(320, 260 * rows) + (40 if MOBILE else 0),
                      margin=dict(t=80 if MOBILE else 40, b=60, l=50, r=20), hovermode="closest",
                      legend=dict(orientation="h", y=-0.08 if rows > 1 else -0.2, x=0))
    return fig


def optimizer_frames(price_df, s, tickers):
    """Daily bars for each stock to tune on (the Backtest's own prices for its stock), and the stocks with none."""

    frames, failed = {}, []
    start_str = pd.Timestamp(s.start_date).strftime("%Y-%m-%d")
    end_str = pd.Timestamp(s.end_date).strftime("%Y-%m-%d")
    for ticker in tickers:
        if ticker == s.ticker:
            frames[ticker] = price_df
            continue
        prices = load_data(ticker, start_str, end_str, s.timeframe)
        if prices.empty or len(prices) < 50:
            failed.append(ticker)
            continue
        frames[ticker] = prices[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return frames, failed


def render_optimizer(price_df, s):
    """Bayesian search for the rule's settings on the first part of the dates, forward-tested on the rest."""

    space = SEARCH_SPACES.get(s.setup)
    if space is None:
        caption("The parameter search works on the daily signal rules, not the first-bar day trade.")
        return
    caption(
        "Optuna's TPE sampler (a form of Bayesian optimization) tries settings, learns which areas score well and "
        "tries more there. It sees only the **tuning period** (the first part of the date range). The **forward "
        "period** after it is scored once, after the search, as a test of the settings it picked. Costs are included.")
    labels = {param.label: param.key for param in space.params}
    # Stocks to tune on: the Backtest stock by default (follows it until the user types other stocks).
    previous = st.session_state.get("optimizer_tickers_for")
    if previous != s.ticker:
        if str(st.session_state.get("optimizer_tickers") or "").strip().upper() in ("", str(previous or "").upper()):
            st.session_state["optimizer_tickers"] = s.ticker
        st.session_state["optimizer_tickers_for"] = s.ticker
    stock_columns = st.columns([3, 1], vertical_alignment="bottom")
    tickers_text = stock_columns[0].text_input(
        "Stocks to tune on (comma-separated)", key="optimizer_tickers",
        help="One stock: settings tuned to that stock. Several: each setting is scored on every stock and the "
        "median score counts, so the search looks for settings that work across them, not on one stock's history.")
    stock_columns[1].button("Add similar stocks", on_click=fill_similar_stocks, args=(s.ticker, "optimizer_tickers", 5),
                            key="optimizer_fill_btn",
                            help=f"{s.ticker} plus up to 5 S&P 500 stocks in its sub-industry, largest by trading.")
    error = st.session_state.pop("optimizer_peers_error", None)
    if error:
        st.warning(error)
    tune_tickers = list(dict.fromkeys(t.strip().upper() for t in tickers_text.replace(";", ",").split(",") if t.strip()))
    tune_tickers = tune_tickers or [s.ticker]
    with st.form("optimizer_form"):
        chosen = st.multiselect("Settings to search (the others stay as set)", list(labels), default=list(labels),
                                key=f"optimizer_params_{s.setup}")
        columns = st.columns(2)
        objective_label = columns[0].selectbox(
            "Score to maximise", list(OBJECTIVES), key="optimizer_objective",
            help="Sharpe: return per unit of volatility. Sortino: the same, counting only falls. Return / max "
            "drawdown: annual return divided by the worst fall from a peak. Custom: your own weighted mix, set under "
            "Custom score weights.")
        n_trials = int(columns[1].number_input("Trials", min_value=10, max_value=300, value=60, step=10,
                                               key="optimizer_trials",
                                               help="Each trial is one backtest. More trials search better but "
                                               "also make a lucky result more likely."))
        tune_pct = int(columns[0].number_input("Tuning period (% of the dates)", min_value=40, max_value=90, value=70,
                                               step=5, key="optimizer_tune_pct"))
        min_trades = int(columns[1].number_input("Min trades in the tuning period", min_value=1, max_value=100,
                                                 value=5, step=1, key="optimizer_min_trades",
                                                 help="Settings with fewer trades are skipped: a handful of trades "
                                                 "says little."))
        start_label = columns[0].selectbox(
            "Starting points", ["Latin hypercube", "Random"], key="optimizer_start",
            help=f"The first {N_STARTUP_TRIALS} trials map the ground before the model guides the search. Latin "
            "hypercube cuts each setting's range into equal slices and uses every slice once, so the start covers "
            "each range evenly; random picks can clump by chance.")
        max_dd_limit = float(columns[1].number_input(
            "Skip settings with drawdown over (%, 0 = off)", min_value=0.0, max_value=100.0, value=0.0, step=5.0,
            key="optimizer_max_dd", help="A hard limit: settings whose tuning-period drawdown is deeper are not "
            "scored, whatever their return."))
        with st.expander("Custom score weights (used when the score is Custom)"):
            caption("Score = the sum of weight x term over the tuning period; max drawdown is subtracted. "
                       "Ratios are around 0-3 and percentages around 0-50, so weight percentages lightly "
                       "(e.g. 0.02 x max drawdown % costs 0.4 for a 20% drawdown).")
            weight_columns = st.columns(2)
            custom_weights = {}
            defaults = {"sharpe": 1.0, "sortino": 0.0, "calmar": 0.0, "cagr_pct": 0.0, "max_dd_pct": 0.02}
            for number, (term, name) in enumerate(SCORE_TERMS.items()):
                custom_weights[term] = float(weight_columns[number % 2].number_input(
                    f"{name}{' (penalty)' if term in PENALTY_TERMS else ''}", min_value=0.0, max_value=100.0,
                    value=defaults[term], step=0.01 if term in ("cagr_pct", "max_dd_pct") else 0.1,
                    format="%.2f", key=f"optimizer_weight_{term}"))
        submitted = st.form_submit_button("Run search", type="primary", key="optimizer_run_btn")
    weights = OBJECTIVES[objective_label] or custom_weights
    st.latex(objective_latex(weights))

    searched = [labels[label] for label in chosen]
    signature = json.dumps([s.ticker, s.timeframe, str(s.start_date), str(s.end_date), s.setup, tune_tickers],
                           default=str)
    if submitted:
        if not searched:
            st.warning("Pick at least one setting to search.")
            return
        current = current_param_values(s, space)
        fixed = {key: value for key, value in current.items() if key not in searched}
        tune_end = split_date(price_df.index, tune_pct / 100)
        periods = PERIODS_PER_YEAR.get(s.timeframe, 252)
        frames, failed = optimizer_frames(price_df, s, tune_tickers)
        if failed:
            st.warning("No prices for: " + ", ".join(failed) + ". Tuning on the others.")
        if not frames:
            st.warning("No prices for any of the stocks to tune on.")
            return
        progress = st.progress(0.0, text="Searching...")
        trials = run_search(
            lambda params: [rule_backtest(frame, s, params) for frame in frames.values()], space, price_df.index[0],
            tune_end,
            objective=weights, n_trials=n_trials, min_trades=min_trades, fixed=fixed, periods_per_year=periods,
            start="lhs" if start_label == "Latin hypercube" else "random", max_dd_limit=max_dd_limit or None,
            progress=lambda done, total: progress.progress(done / total, text=f"Trial {done} of {total}"))
        progress.empty()
        st.session_state["optimizer_result"] = {
            "signature": signature, "trials": trials, "searched": searched, "current": current,
            "weights": weights, "objective_label": objective_label, "tune_end": tune_end,
            "periods": periods, "fixed": fixed, "tune_pct": tune_pct, "min_trades": min_trades,
            "n_startup": N_STARTUP_TRIALS, "seed": 0, "start": start_label, "max_dd_limit": max_dd_limit,
            "tickers": list(frames),
        }

    result = st.session_state.get("optimizer_result")
    if not result or result["signature"] != signature or "weights" not in result:
        return
    trials, weights, tune_end, periods = result["trials"], result["weights"], result["tune_end"], result["periods"]
    forward = price_df.index[price_df.index > tune_end]
    if forward.empty:
        st.warning("The forward period is empty; use a longer date range or a smaller tuning share.")
        return
    tune_window = (price_df.index[0], tune_end)
    forward_window = (forward[0], price_df.index[-1])
    best, stable = pick_settings(trials, space)
    scored = int(trials["status"].eq("ok").sum())
    st.markdown(
        f"**{len(trials)} trials, {scored} scored** on {result['objective_label']}. Tuning period "
        f"{tune_window[0]:%Y-%m-%d} to {tune_window[1]:%Y-%m-%d}; forward period {forward_window[0]:%Y-%m-%d} to "
        f"{forward_window[1]:%Y-%m-%d}.")
    if stable is None:
        st.warning("No trial had enough trades to score. Lower the minimum trades or widen the dates.")
        return

    tickers = result.get("tickers") or [s.ticker]
    frames = optimizer_frames(price_df, s, tickers)[0] if len(tickers) > 1 else {s.ticker: price_df}
    if len(frames) > 1:
        st.markdown(f"Tuned on **{len(frames)} stocks** ({', '.join(frames)}): each score below is the median "
                    "across them (the middle stock).")
    candidates = [
        ("Most stable (plateau)", params_of(stable, space)),
        ("Best single trial", params_of(best, space)),
        ("Your current settings", result["current"]),
    ]
    runs = [(label, describe_params({key: params[key] for key in result["searched"]}, space), params)
            for label, params in candidates] + [("Buy & hold", "", None)]
    per_stock = []
    for ticker, frame in frames.items():
        for label, text, params in runs:
            backtest = (rule_backtest(frame, s, params) if params is not None
                        else frame[["Close"]].assign(Equity=frame["Close"] / frame["Close"].iloc[0], Buy_Signal=False))
            tune = period_metrics(backtest, *tune_window, periods)
            ahead = period_metrics(backtest, *forward_window, periods)
            whole = period_metrics(backtest, tune_window[0], forward_window[1], periods)
            # Total gain first (what the setting made over all the dates), then tuning and forward side by side, so
            # the drop from one to the other reads at a glance.
            per_stock.append({
                "Stock": ticker, "": label, "Total gain %": whole["return"] * 100,
                "Tuning score": objective_score(tune, weights), "Forward score": objective_score(ahead, weights),
                "Tuning return %": tune["return"] * 100, "Forward return %": ahead["return"] * 100,
                "Tuning max DD %": tune["max_dd"] * 100, "Forward max DD %": ahead["max_dd"] * 100,
                "Tuning trades": tune["trades"], "Forward trades": ahead["trades"], "Settings": text,
            })
    per_stock = pd.DataFrame(per_stock)
    for column in ("Tuning trades", "Forward trades"):
        per_stock[column] = per_stock[column].astype(float)
        per_stock.loc[per_stock[""].eq("Buy & hold"), column] = np.nan
    numbers = [column for column in per_stock.columns if column not in ("Stock", "", "Settings")]
    table = per_stock.groupby("", sort=False)[numbers].median().reset_index()
    table["Settings"] = [text for _, text, _ in runs]
    st.dataframe(table, hide_index=True, width="stretch", key="optimizer_results_table", column_config={
        column: st.column_config.NumberColumn(format="%.2f") for column in table.columns
        if column.endswith("score") or column.endswith("%")})
    caption(
        "**Most stable** is the trial whose own score and its 5 nearest neighbours' scores average highest: a "
        "setting on a plateau, where nearby values also work. **Best single trial** is the top score, often a lucky "
        "spike. Trust a setting only if its forward score holds up against your current settings and buy & hold. "
        f"With {len(trials)} trials, the best tuning score is flattered by luck, so expect the forward score to be lower.")
    if len(frames) > 1:
        with st.expander("Every stock"):
            st.dataframe(per_stock, hide_index=True, width="stretch", key="optimizer_per_stock_table", column_config={
                column: st.column_config.NumberColumn(format="%.2f") for column in per_stock.columns
                if column.endswith("score") or column.endswith("%")})
    buttons = st.columns(2)
    buttons[0].button("Use the most stable settings", on_click=apply_params, args=(params_of(stable, space),),
                      key="optimizer_apply_stable_btn")
    buttons[1].button("Use the best single trial", on_click=apply_params, args=(params_of(best, space),),
                      key="optimizer_apply_best_btn")
    # Best first and larger, so the star stays visible on top when both picks are the same trial.
    picks = [("Best single trial", best, "crimson", "diamond"), ("Most stable", stable, "gold", "star")]
    searched = result["searched"]
    if len(searched) >= 2:
        labels = {param.key: param.label for param in space.params}
        # Default axes: the two settings that mattered most, when that can be told.
        importance = param_importance(trials, space, searched)
        ranked = sorted(searched, key=lambda key: -importance.get(key, 0)) if importance else searched
        axis_columns = st.columns(2)
        x_key = axis_columns[0].selectbox("Heat map across", ranked, index=0, format_func=labels.get,
                                          key="optimizer_heat_x")
        y_options = [key for key in ranked if key != x_key]
        y_key = axis_columns[1].selectbox("and", y_options, index=0, format_func=labels.get, key="optimizer_heat_y")
        show_chart(optimizer_heatmap(trials, space, x_key, y_key, picks), width="stretch", key="optimizer_heatmap")
        caption(
            "Each cell is the average tuning score of the trials that landed in it (blank: none tried there). The "
            "dots are the trials; where they bunch is where the search spent its time, the area it found "
            "promising. Trust a broad block of good colour, not a lone bright cell. The other searched settings vary "
            "between the trials in a cell.")
    else:
        show_chart(optimizer_chart(trials, space, searched, picks), width="stretch", key="optimizer_chart")
    with st.expander("Advanced: how the search ran"):
        render_optimizer_details(result, space, stable, best, tune_window, forward_window, picks)


def _heatmap_bins(param, values):
    """Cell labels and the cell of each value along one heat-map axis (at most 10 cells for a numeric setting)."""

    if param.kind == "choice":
        labels = list(param.choices)
        return labels, np.array([labels.index(value) for value in values]), labels
    steps = int(round((param.high - param.low) / param.step)) + 1
    count = min(10, steps)
    edges = np.linspace(param.low - param.step / 2, param.high + param.step / 2, count + 1)
    cells = np.clip(np.searchsorted(edges, np.asarray(values, dtype=float), side="right") - 1, 0, count - 1)
    centers = (edges[:-1] + edges[1:]) / 2
    ranges = [f"{max(lo, param.low):g} to {min(hi, param.high):g}" for lo, hi in zip(edges[:-1], edges[1:])]
    return list(centers), cells, ranges


def optimizer_heatmap(trials, space, x_key, y_key, picks):
    """Average tuning score per cell of two settings, with every trial as a dot and the two picks marked."""

    params = {param.key: param for param in space.params}
    scored = unique_scored(trials)
    x_param, y_param = params[x_key], params[y_key]
    x_centers, x_cells, x_ranges = _heatmap_bins(x_param, scored[x_key])
    y_centers, y_cells, y_ranges = _heatmap_bins(y_param, scored[y_key])
    total = np.zeros((len(y_centers), len(x_centers)))
    count = np.zeros_like(total)
    for xi, yi, score in zip(x_cells, y_cells, scored["score"].to_numpy(dtype=float)):
        total[yi, xi] += score
        count[yi, xi] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, total / count, np.nan)
    hover = [[f"{x_param.label}: {x_ranges[xi]}<br>{y_param.label}: {y_ranges[yi]}<br>"
              + (f"Average score {mean[yi, xi]:.2f} over {int(count[yi, xi])} trial(s)" if count[yi, xi] else
                 "No trials here")
              for xi in range(len(x_centers))] for yi in range(len(y_centers))]
    fig = go.Figure(go.Heatmap(
        x=x_centers, y=y_centers, z=mean, text=hover, hoverinfo="text", colorscale="Viridis", hoverongaps=True,
        colorbar=dict(title=dict(text="Score", side="right"), thickness=12)))
    fig.add_trace(go.Scatter(
        x=scored[x_key], y=scored[y_key], mode="markers", name="Trial",
        marker=dict(color="white", size=7, line=dict(color="black", width=1), opacity=0.85),
        customdata=np.column_stack([scored["trial"], scored["score"]]),
        hovertemplate=f"Trial %{{customdata[0]}}<br>{x_param.label}: %{{x}}<br>{y_param.label}: %{{y}}<br>"
                      "Score %{customdata[1]:.2f}<extra></extra>"))
    for label, pick, color, symbol in picks:
        if pick is None:
            continue
        fig.add_trace(go.Scatter(
            x=[pick[x_key]], y=[pick[y_key]], mode="markers", name=label,
            marker=dict(color=color, size=19 if symbol == "diamond" else 14, symbol=symbol,
                        line=dict(color="black", width=1)),
            hovertemplate=f"{label}<br>{x_param.label}: %{{x}}<br>{y_param.label}: %{{y}}<extra></extra>"))
    fig.update_layout(height=470 if MOBILE else 440, margin=dict(t=60 if MOBILE else 20, b=50, l=60, r=20),
                      hovermode="closest", yaxis=dict(title=y_param.label),
                      # Phones: show_chart puts the legend right under the axis, so the x title (the "Heat map
                      # across" choice above) is left off there.
                      xaxis=dict(title=None if MOBILE else x_param.label), legend=dict(orientation="h", y=-0.2, x=0))
    return fig


def render_optimizer_details(result, space, stable, best, tune_window, forward_window, picks):
    """How the score is defined, the search's setup, its progress trial by trial, which settings mattered, and why
    the stable pick won."""

    trials, searched, weights = result["trials"], result["searched"], result["weights"]
    st.markdown("**How the score is defined**")
    st.latex(objective_latex(weights))
    for term, weight in weights.items():
        if weight:
            st.latex(TERM_FORMULAS[term])
    limit = result.get("max_dd_limit")
    caption(
        f"All terms are measured on the strategy's equity over the tuning period only, after costs; r = its "
        f"{'daily' if result['periods'] == 252 else 'bar'} returns, N = {result['periods']} bars a year, E = equity. "
        f"A setting gets no score (and the search is steered away) if it trades fewer than {result['min_trades']} "
        "times" + (f" or falls more than {limit:g}% from a peak" if limit else "") + ". Change the score under "
        "Score to maximise; Custom lets you weight the terms yourself.")
    st.markdown("**Setup**")
    setup_rows = []
    for param in space.params:
        if param.kind == "choice":
            values = " / ".join(param.choices)
        else:
            values = f"{param.low:g} to {param.high:g}, step {param.step:g}"
        setup_rows.append({"Setting": param.label, "Searched": "Yes" if param.key in searched else "No (held)",
                           "Range tried": values if param.key in searched else "",
                           "Held at": "" if param.key in searched else str(result["fixed"].get(param.key, ""))})
    st.dataframe(pd.DataFrame(setup_rows), hide_index=True, width="stretch", key="optimizer_setup_table")
    repeats = int(trials["repeat_of"].notna().sum()) if "repeat_of" in trials else 0
    skipped = trials.loc[trials["status"].ne("ok"), "status"].value_counts()
    skipped_text = ("; skipped: " + ", ".join(f"{count} {reason}" for reason, count in skipped.items())
                    if not skipped.empty else "; none skipped")
    caption(
        f"{len(trials)} trials tried {len(trials) - repeats} distinct settings ({repeats} repeated an earlier trial; "
        "TPE re-proposes settings it likes, and a repeat is not backtested again or counted twice when picking). "
        f"Sampler: Optuna TPE, {result.get('start', 'Random')} start, seed {result['seed']}. Score: "
        f"{result['objective_label']} over the tuning period "
        f"({tune_window[0]:%Y-%m-%d} to {tune_window[1]:%Y-%m-%d}, {result['tune_pct']}% of the bars), costs "
        f"included. Trials need at least {result['min_trades']} trades to count{skipped_text}. Forward period "
        f"{forward_window[0]:%Y-%m-%d} to {forward_window[1]:%Y-%m-%d}, scored only after the search.")

    st.markdown("**How the search moved, trial by trial**")
    start = result.get("start", "Random")
    start_text = ("are a Latin hypercube: each setting's range is cut into equal slices and every slice is used "
                  "once, so the ground is mapped evenly" if start == "Latin hypercube" else
                  "pick values at random, to map the ground")
    caption(
        f"The first {result['n_startup']} trials {start_text}. After that TPE splits "
        "the trials so far into the best ~10% and the rest, and picks the next values where the best trials are "
        "common and the rest are rare. Dots bunching up near the top as the trials go on means it found an area "
        "worth exploring. A best-so-far line that stops rising early means more trials would add little.")
    show_chart(optimizer_history_chart(trials, result["n_startup"]), width="stretch", key="optimizer_history_chart")

    importance = param_importance(trials, space, searched)
    if importance:
        st.markdown("**Which settings mattered**")
        caption("Share of the score's variation explained by each setting (Optuna's PED-ANOVA importance, "
                   "measured on the better trials). A setting near 0 barely changed the result; you could hold it "
                   "fixed and search the others more closely.")
        labels = {param.key: param.label for param in space.params}
        ordered = sorted(importance.items(), key=lambda item: item[1])
        fig = go.Figure(go.Bar(x=[value for _, value in ordered], y=[labels[key] for key, _ in ordered],
                               orientation="h", marker_color="steelblue",
                               hovertemplate="%{y}: %{x:.0%}<extra></extra>"))
        fig.update_layout(height=80 + 45 * len(ordered) + (40 if MOBILE else 0),
                          margin=dict(t=60 if MOBILE else 20, b=40, l=10, r=20),
                          xaxis=dict(tickformat=".0%", title="Importance"))
        show_chart(fig, width="stretch", key="optimizer_importance_chart")
    elif len(searched) >= 2:
        caption("Too few scored trials to say which settings mattered; run at least 10.")

    if len(searched) >= 2:
        st.markdown("**Score against each setting**")
        caption("Every trial's tuning score against one setting at a time. A broad band of high dots is a "
                   "plateau; a lone high dot is a spike.")
        show_chart(optimizer_chart(trials, space, searched, picks), width="stretch", key="optimizer_chart")

    st.markdown("**Why the most stable pick**")
    neighbours = nearest_trials(trials, space, stable)
    labels = {param.key: param.label for param in space.params}
    # The pick itself first (distance 0), then its neighbours.
    itself = stable.to_frame().T.assign(distance=0.0)
    table = pd.concat([itself, neighbours])[["trial", *searched, "score", "distance"]]
    table["trial"] = table["trial"].astype(int).astype(str)
    table.iloc[0, 0] = f"{table.iloc[0, 0]} (pick)"
    table = table.rename(
        columns={"trial": "Trial", "score": "Tuning score", "distance": "Distance", **labels})
    caption(
        f"Trial {int(stable['trial'])} scored {stable['score']:.2f}. Its {len(neighbours)} nearest trials (distance "
        "0 = the same values, 1 = one setting across its whole range) average with it to "
        f"{stable['neighbourhood']:.2f}, the highest of any trial. The best single trial, {int(best['trial'])}, "
        f"scored {best['score']:.2f} with a neighbourhood average of {best['neighbourhood']:.2f}.")
    st.dataframe(table, hide_index=True, width="stretch", key="optimizer_neighbours_table",
                 column_config={"Tuning score": st.column_config.NumberColumn(format="%.2f"),
                                "Distance": st.column_config.NumberColumn(format="%.2f")})

    st.markdown("**All trials**")
    shown = trials.copy()
    for column in ("return", "cagr", "max_dd"):
        if column in shown:
            shown[column] = shown[column] * 100
    shown = shown.rename(columns={"trial": "Trial", "phase": "Phase", "score": "Tuning score",
                                  "best_so_far": "Best so far", "return": "Return %", "cagr": "CAGR %",
                                  "max_dd": "Max DD %", "sharpe": "Sharpe", "calmar": "Return / max DD",
                                  "trades": "Trades", "status": "Status", "repeat_of": "Repeat of trial"})
    shown = shown.rename(columns=labels)
    two_decimals = ["Tuning score", "Best so far", "Return %", "CAGR %", "Max DD %", "Sharpe", "Return / max DD"]
    st.dataframe(shown, hide_index=True, width="stretch", key="optimizer_trials_table", column_config={
        **{column: st.column_config.NumberColumn(format="%.2f") for column in two_decimals},
        "Repeat of trial": st.column_config.NumberColumn(format="%d")})


def optimizer_history_chart(trials, n_startup):
    """Tuning score of each trial in order, with the best score so far as a step line."""

    scored = trials.loc[trials["status"].eq("ok")]
    fig = go.Figure()
    if n_startup:
        fig.add_vrect(x0=0.5, x1=min(n_startup, len(trials)) + 0.5, fillcolor="lightgray", opacity=0.3,
                      line_width=0, annotation_text="start", annotation_position="top left")
    repeat = scored["repeat_of"].notna() if "repeat_of" in scored else pd.Series(False, index=scored.index)
    for phase, color in (("Latin hypercube start", "gray"), ("random start", "gray"), ("guided", "steelblue")):
        points = scored.loc[scored["phase"].eq(phase) & ~repeat]
        if points.empty:
            continue
        fig.add_trace(go.Scatter(x=points["trial"], y=points["score"], mode="markers", name=phase.capitalize(),
                                 marker=dict(color=color, size=8),
                                 hovertemplate="Trial %{x}<br>Tuning score %{y:.2f}<extra></extra>"))
    repeats = scored.loc[repeat]
    if not repeats.empty:
        fig.add_trace(go.Scatter(x=repeats["trial"], y=repeats["score"], mode="markers", name="Repeat of an earlier trial",
                                 marker=dict(color="white", size=8, line=dict(color="steelblue", width=1.5)),
                                 customdata=repeats["repeat_of"],
                                 hovertemplate="Trial %{x} repeats trial %{customdata}<br>Tuning score %{y:.2f}"
                                 "<extra></extra>"))
    best = trials[["trial", "best_so_far"]].dropna()
    fig.add_trace(go.Scatter(x=best["trial"], y=best["best_so_far"], mode="lines", name="Best so far",
                             line=dict(color="crimson", width=2, shape="hv"),
                             hovertemplate="After trial %{x}: best %{y:.2f}<extra></extra>"))
    # Phones: room above for the chart toolbar and below for the legend, which wraps to two lines.
    # Phones: room above for the chart toolbar; show_chart puts the legend right under the axis there, so the
    # axis gets no title (the hover box says "Trial").
    fig.update_layout(height=430 if MOBILE else 360, margin=dict(t=60 if MOBILE else 30, b=50, l=50, r=20),
                      hovermode="closest", xaxis=dict(title=None if MOBILE else "Trial"),
                      yaxis=dict(title="Tuning score"), legend=dict(orientation="h", y=-0.25, x=0))
    return fig


def current_param_values(s, space):
    """The rule's present settings, keyed like the search space."""

    settings = s.signal_settings
    values = {
        "fast_period": s.fast_period, "slow_period": s.slow_period, "fast_type": s.fast_type, "slow_type": s.slow_type,
        "breakout_lookback": s.breakout_lookback, "breakdown_lookback": s.breakout_lookback,
        "signal_day_breakout_lookback": s.breakout_lookback, "breakout_exit_ma": settings.exit_ma,
        "signal_day_breakout_exit_pct": int(round((1 - settings.keep_fraction) * 100)),
        "reversal_max_hold": s.max_hold_bars, "trend_mid": settings.trend_mid, "trend_slow": settings.trend_slow,
        "pullback_ema": settings.pullback_ema, "swing_bars": settings.swing_bars,
        "pullback_bars": settings.pullback_bars, "min_depth_atr": settings.min_depth_atr,
        "macd_ma": s.macd_ma, "macd_widen_pct": settings.macd_widen_pct, "macd_widen_days": settings.macd_widen_days,
        "macd_stop_pct": s.macd_stop_pct, "macd_cooldown": s.macd_cooldown,
        "macd_rise_days": settings.macd_rise_days, "macd_low_days": settings.macd_low_days,
        "macd_wait_days": settings.macd_wait_days, "macd_div_stop_pct": s.macd_stop_pct,
        "day_breakout_stop_pct": getattr(s, "day_stop_pct", 0.0),
        "day_breakout_breakeven_pct": getattr(s, "day_breakeven_pct", 0.0),
    }
    return {param.key: values[param.key] for param in space.params}


def render_backtest(s):
    """Moving-average / signal-rule backtest of the chosen ticker with EPS, fundamentals, P/E and benchmark panels."""

    ticker, timeframe, start_date, end_date = s.ticker, s.timeframe, s.start_date, s.end_date
    account_size, setup, setup_label, ma_rule = s.account_size, s.setup, s.setup_label, s.ma_rule
    fast_type, fast_period, slow_type, slow_period = s.fast_type, s.fast_period, s.slow_type, s.slow_period
    buy_left, buy_operator, buy_right = s.buy_left, s.buy_operator, s.buy_right
    sell_left, sell_operator, sell_right = s.sell_left, s.sell_operator, s.sell_right
    breakout_lookback, volume_multiple, signal_settings = s.breakout_lookback, s.volume_multiple, s.signal_settings
    intraday_bars = None
    if setup == "opening_bar":
        # The day trade runs on intraday bars; the daily data below only feeds the EPS, fundamentals and benchmark
        # panels over the same days.
        timeframe = "Daily"
        with st.spinner(f"Loading {ticker} {s.opening_bar.bar_minutes}-minute bars..."):
            intraday_bars = load_opening_bar_bars(ticker, s.opening_bar.bar_minutes)
        if intraday_bars.empty:
            st.error(f"No {s.opening_bar.bar_minutes}-minute bars were returned for {ticker}.")
            return
        start_date = intraday_bars.index.min().date()
        end_date = intraday_bars.index.max().date() + timedelta(days=1)

    start_date_str = pd.Timestamp(start_date).strftime("%Y-%m-%d")
    end_date_str = pd.Timestamp(end_date).strftime("%Y-%m-%d")
    earnings_lookback_start = (
        pd.Timestamp(start_date) - pd.DateOffset(years=2)
    ).strftime("%Y-%m-%d")

    with st.spinner(f"Loading {ticker} data from {start_date_str} to {end_date_str}..."):
        df = load_data(ticker, start_date_str, end_date_str, timeframe)
        earnings_history_df = load_earnings_data(ticker, earnings_lookback_start, end_date_str)
        fundamentals_df, fundamentals_sec_error, fundamentals_source = load_quarterly_fundamentals(
            ticker,
            start_date_str,
            end_date_str,
        )
        benchmark_df = load_benchmark_data(start_date_str, end_date_str, timeframe)

    if df.empty:
        st.error(f"No price data was returned for {ticker} between {start_date_str} and {end_date_str}.")
        return

    caption(
        f"Loaded {len(df):,} {timeframe.lower()} bars: "
        f"{df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d}"
    )


    if fundamentals_df.empty:
        st.warning(
            "No quarterly fundamentals were available for the selected period. "
            f"SEC diagnostic: {fundamentals_sec_error or 'No SEC error reported.'}"
        )
    else:
        caption(
            f"Quarterly fundamentals source: {fundamentals_source}. "
            f"Loaded {len(fundamentals_df)} quarter-end records from "
            f"{fundamentals_df.index.min():%Y-%m-%d} to "
            f"{fundamentals_df.index.max():%Y-%m-%d}."
        )
        if fundamentals_sec_error:
            caption(f"SEC fallback diagnostic: {fundamentals_sec_error}")

    # The plain bars, before the chart's columns are added: the parameter search backtests on these.
    price_df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df["Fast_MA"] = compute_ma(df["Close"], fast_type, fast_period)
    df["Slow_MA"] = compute_ma(df["Close"], slow_type, slow_period)

    if setup == "ma_rule" and len(df) < max(fast_period, slow_period):
        st.warning(
            f"The selected period contains only {len(df)} bars, but the longest "
            f"moving average requires {max(fast_period, slow_period)} bars."
        )

    valuation_df, earnings_calculated_df = build_valuation_data(df, earnings_history_df)

    if earnings_calculated_df.empty:
        earnings_display_df = pd.DataFrame()
    else:
        display_start = pd.Timestamp(start_date).normalize()
        display_end = pd.Timestamp(end_date).normalize() + pd.Timedelta(days=1)
        earnings_display_df = earnings_calculated_df.loc[
            (earnings_calculated_df.index >= display_start)
            & (earnings_calculated_df.index < display_end)
        ].copy()

    # --------------------------------------------------------
    # Align quarterly fundamentals with EPS announcement dates
    # --------------------------------------------------------
    fundamentals_plot_df = (
        align_fundamentals_to_earnings_dates(
            fundamentals_df=fundamentals_df,
            earnings_df=earnings_calculated_df,
            maximum_days=120,
        )
    )

    pe_error = valuation_df["PE_Reconstruction_Error"].dropna()
    if not pe_error.empty:
        caption(f"Maximum internal P/E calculation error: ${pe_error.max():.8f}")

    if setup == "opening_bar":
        trades, days = run_opening_bar({ticker: intraday_bars}, s.opening_bar)
        df, rule_text = opening_bar_equity(intraday_bars, trades, s.opening_bar, account_size), opening_bar_rule_text(s.opening_bar)
    elif setup == "ma_rule":
        buy_condition, sell_condition = rule_conditions(df, s)
        rule_text = (
            f"**BUY:** `{buy_left} {buy_operator} {buy_right}`\n\n"
            f"**SELL:** `{sell_left} {sell_operator} {sell_right}`"
        )
    else:
        buy_condition, sell_condition = rule_conditions(df, s)
        rule_text = (
            f"**BUY / SELL:** {setup_label} signals on {timeframe.lower()} bars. The position is held until "
            "its exit (see the rule's settings). Stops and targets are not simulated here; the **Validate** tab replays the "
            "full trade plan."
        )
        if setup == "macd_bollinger":
            rule_text = (
                f"**BUY / SELL:** {setup_label} on {timeframe.lower()} bars, buying and selling at the close. "
                f"Sells on the first close below the SMA {s.macd_ma}"
                + (f" or a close {s.macd_stop_pct:g}% below the entry" if s.macd_stop_pct else "")
                + f", then waits {s.macd_cooldown} day(s). Full position."
            )
        elif setup == "macd_divergence":
            settings = s.signal_settings
            rule_text = (
                f"**BUY / SELL:** {setup_label} on {timeframe.lower()} bars, buying and selling at the close. "
                f"Sells at the next MACD dead cross; before the golden cross, sells if the histogram makes a new low "
                f"or no golden cross comes within {settings.macd_wait_days} days"
                + (f", or on a close {s.macd_stop_pct:g}% below the entry" if s.macd_stop_pct else "")
                + ". Full position."
            )
        elif setup == "day_breakout":
            rule_text = (
                f"**BUY / SELL:** {setup_label} on {timeframe.lower()} bars, buying and selling at the close. "
                f"Sells on the first close outside the top {(1 - s.signal_settings.keep_fraction) * 100:.0f}% of the day's range"
                + (f", a close {s.day_stop_pct:g}% below the entry" if s.day_stop_pct else "")
                + (f", or a close back at the entry once the price has been {s.day_breakeven_pct:g}% above it"
                   if s.day_breakeven_pct else "")
                + (". Stops trigger during the day: sold at the stop, or at the open on a gap."
                   if s.day_intraday_stop and (s.day_stop_pct or s.day_breakeven_pct) else ".")
                + " Full position."
            )
    pyramid_on = setup != "opening_bar" and getattr(s, "sizing", pyramid.SIZING_FULL) == pyramid.SIZING_PYRAMID
    if pyramid_on:
        rule_text = rule_text.replace(" Full position.", "")
        rule_text += "\n\n**Entry:** " + pyramid.describe(s.pyramid_first_pct, s.pyramid_add_pct, s.pyramid_step_pct)
    if setup != "opening_bar":
        df = run_rule_positions(df, buy_condition, sell_condition, s)

        df["Returns"] = df["Close"].pct_change().fillna(0.0)
        df["Equity"], total_costs, orders = equity_with_costs(df, account_size, s.commission_plan, s.slippage)
        df["Strat_Returns"] = df["Equity"].pct_change().fillna(0.0).where(df["Position"].gt(0) | df["Sell_Signal"]
                                                                           | df["Buy_Signal"], 0.0)
        rule_text += (f"\n\n**Costs:** ${total_costs:,.2f} over {orders} orders (broker fees + "
                      f"${s.slippage:.2f} a share slippage on each buy and sell).")
        df["Peak"] = df["Equity"].cummax()
        df["Drawdown"] = df["Equity"] / df["Peak"] - 1.0

    final_equity = df["Equity"].iloc[-1]
    total_return = (final_equity / float(account_size) - 1.0) * 100.0
    max_drawdown = df["Drawdown"].min() * 100.0
    active_returns = df.loc[df["Strat_Returns"] != 0, "Strat_Returns"]
    positive_active_bars = 0.0 if active_returns.empty else active_returns.gt(0).mean() * 100.0

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("Final Equity", f"${final_equity:,.2f}", f"{total_return:.2f}%")
    metric_col2.metric("Max Drawdown", f"{max_drawdown:.2f}%")
    if setup == "opening_bar":
        win_rate = (trades["P&L"] > 0).mean() * 100 if len(trades) else 0.0
        metric_col3.metric("Win rate", f"{win_rate:.0f}%", f"{len(trades)} trades", delta_color="off")
    else:
        metric_col3.metric("Positive Active Bars", f"{positive_active_bars:.1f}%")
    st.info(rule_text)
    if setup != "opening_bar":
        with st.expander("Optimization"):
            render_optimizer(price_df, s)

    # Panels under the price: the rule's MACD (MACD rules), then the open trade's close versus its entry.
    macd_panel = setup in ("macd_bollinger", "macd_divergence")
    entry_panel = setup != "opening_bar"
    extra_titles = ([f"{ticker} MACD (12, 26, 9)"] if macd_panel else []) + (
        ["Open trade: close vs entry (%)"] if entry_panel else [])
    extra = len(extra_titles)
    ROW = {row: row + extra for row in range(2, 8)}
    rows_total = 7 + extra
    chart_height = BACKTEST_CHART_HEIGHT + 300 * extra
    base_heights = [0.27, 0.11, 0.07, 0.14, 0.16, 0.13, 0.12]
    row_heights = [base_heights[0]] + [0.09] * extra + base_heights[1:]
    fig = make_subplots(
        rows=rows_total,
        cols=1,
        shared_xaxes=True,
        # Room under each panel for its legend and the next title; the day trade's price panel also has its
        # own time labels.
        vertical_spacing=BACKTEST_PANEL_GAP_PX / chart_height,
        subplot_titles=(
            f"{ticker} Price, Indicators and Trade Signals",
            *extra_titles,
            "Portfolio Equity Curve ($)",
            "Drawdown Profile (%)",
            f"{ticker} Quarterly and TTM EPS",
            f"{ticker} Quarterly Revenue, OpEx, Total Expense, CapEx and Net Income",
            f"{ticker} Trailing P/E and Estimate-Based P/E Proxy",
            "Market Benchmark Performance, Normalized to 100",
        ),
        row_heights=row_heights,
        specs=[
            [{"secondary_y": False}],
            *[[{"secondary_y": False}] for _ in range(extra)],
            [{"secondary_y": False}],
            [{"secondary_y": False}],
            [{"secondary_y": True}],
            [{"secondary_y": False}],
            [{"secondary_y": False}],
            [{"secondary_y": False}],
        ],
    )

    # Row 1: price, moving averages and signals
    if setup == "opening_bar":
        # Every intraday bar as a candle, so the signals can be read against the bars they came from.
        fig.add_trace(go.Candlestick(
            x=bar_labels(df.index), open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
            name=f"{s.opening_bar.bar_minutes}-min bars", increasing_line_color="seagreen",
            decreasing_line_color="indianred", increasing_line_width=1, decreasing_line_width=1,
        ), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Close", line=dict(color="gray", width=1)), row=1, col=1)
    if setup == "macd_bollinger":
        rule_sma = df["Close"].rolling(s.macd_ma).mean()
        rule_band = s.macd_bb_std * df["Close"].rolling(s.macd_ma).std()
        fig.add_trace(go.Scatter(x=df.index, y=rule_sma, name=f"SMA {s.macd_ma}", line=dict(color="orange", width=1.5)), row=1, col=1)
        for band, label in [(rule_sma + rule_band, "Upper band"), (rule_sma - rule_band, "Lower band")]:
            fig.add_trace(go.Scatter(x=df.index, y=band, name=label, line=dict(color="royalblue", width=1, dash="dot")), row=1, col=1)
    if setup == "macd_divergence":
        divergence = detect_signals(df, "macd_divergence", **s.signal_settings.detector_kwargs())
        fig.add_trace(go.Scatter(x=df.index, y=divergence["Low_Since_Cross"], name="Lowest low since the dead cross",
                                 line=dict(color="indianred", width=1, dash="dot"), connectgaps=False,
                                 hovertemplate="Low since dead cross %{y:.2f}<extra></extra>"), row=1, col=1)
    if setup == "ma_rule":
        fig.add_trace(go.Scatter(x=df.index, y=df["Fast_MA"], name=f"{fast_type} {fast_period}", line=dict(color="orange", width=1.5)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["Slow_MA"], name=f"{slow_type} {slow_period}", line=dict(color="blue", width=1.5)), row=1, col=1)

    if setup == "opening_bar":
        for trace in opening_bar_signal_traces(trades, s.opening_bar.bar_minutes):
            fig.add_trace(trace, row=1, col=1)
    else:
        buy_points = df.loc[df["Buy_Signal"]]
        sell_points = df.loc[df["Sell_Signal"]]
        fig.add_trace(
            go.Scatter(
                x=buy_points.index, y=buy_points["Close"], mode="markers", name="BUY signal",
                marker=dict(symbol="triangle-up", size=12, color="lime", line=dict(color="darkgreen", width=1)),
                hovertemplate="BUY signal<br>Date: %{x|%Y-%m-%d}<br>Price: %{y:.2f}<extra></extra>",
            ), row=1, col=1
        )
        fig.add_trace(
            go.Scatter(
                x=sell_points.index,
                y=sell_points["Exit_Price"].fillna(sell_points["Close"]) if "Exit_Price" in sell_points
                else sell_points["Close"], mode="markers", name="SELL signal",
                marker=dict(symbol="triangle-down", size=12, color="red", line=dict(color="darkred", width=1)),
                hovertemplate="SELL signal<br>Date: %{x|%Y-%m-%d}<br>Price: %{y:.2f}<extra></extra>",
            ), row=1, col=1
        )
        if "Add_Signal" in df:
            add_points = df.loc[df["Add_Signal"]]
            fig.add_trace(go.Scatter(
                x=add_points.index, y=add_points["Close"], mode="markers", name="Add (pyramid)",
                marker=dict(symbol="triangle-up", size=8, color="deepskyblue", line=dict(color="navy", width=1)),
                customdata=add_points["Units"] * 100,
                hovertemplate="Add<br>Date: %{x|%Y-%m-%d}<br>Price: %{y:.2f}<br>Now %{customdata:.0f}% of the "
                "position<extra></extra>",
            ), row=1, col=1)

    # Rows under the price: the rule's MACD and the open trade's close versus its entry.
    panel_row = 2
    if macd_panel:
        rule_close = df["Close"]
        macd_line = rule_close.ewm(span=12, adjust=False).mean() - rule_close.ewm(span=26, adjust=False).mean()
        macd_signal = macd_line.ewm(span=9, adjust=False).mean()
        macd_hist = macd_line - macd_signal
        fig.add_trace(go.Bar(x=df.index, y=macd_hist, name="Histogram (MACD - signal)",
                             marker_color=np.where(macd_hist >= 0, "seagreen", "indianred"), opacity=0.6,
                             hovertemplate="Histogram %{y:.3f}<extra></extra>"), row=panel_row, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=macd_line, name="MACD", line=dict(color="royalblue", width=1.5),
                                 hovertemplate="MACD %{y:.3f}<extra></extra>"), row=panel_row, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=macd_signal, name="Signal line", line=dict(color="darkorange", width=1.5),
                                 hovertemplate="Signal %{y:.3f}<extra></extra>"), row=panel_row, col=1)
        for marked, label, symbol, color in [(df["Buy_Signal"], "BUY", "triangle-up", "lime"),
                                             (df["Sell_Signal"], "SELL", "triangle-down", "red")]:
            points = macd_hist[marked.astype(bool)]
            fig.add_trace(go.Scatter(x=points.index, y=points, mode="markers", name=f"{label} on the histogram",
                                     marker=dict(symbol=symbol, size=10, color=color, line=dict(color="black", width=1)),
                                     hovertemplate=f"{label}<br>Histogram %{{y:.3f}}<extra></extra>"),
                          row=panel_row, col=1)
        fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="gray", row=panel_row, col=1)
        fig.update_yaxes(title_text="MACD", row=panel_row, col=1)
        panel_row += 1
    if entry_panel:
        entry_close = df["Close"].where(df["Buy_Signal"].astype(bool)).ffill()
        holding = df["Raw_Position"].astype(bool) | df["Sell_Signal"].astype(bool)
        exit_close = df["Exit_Price"].fillna(df["Close"]) if "Exit_Price" in df else df["Close"]
        vs_entry = ((exit_close / entry_close - 1) * 100).where(holding)
        fig.add_trace(go.Scatter(x=df.index, y=vs_entry, name="Close vs entry (%)", fill="tozeroy", connectgaps=False,
                                 line=dict(color="slategray", width=1.2),
                                 hovertemplate="Close vs entry %{y:+.2f}%<extra></extra>"), row=panel_row, col=1)
        exits = vs_entry[df["Sell_Signal"].astype(bool)]
        fig.add_trace(go.Scatter(x=exits.index, y=exits, mode="markers+text", name="Result at the sell (%)",
                                 text=[f"{value:+.1f}%" for value in exits], textposition="top center",
                                 textfont=dict(size=9), marker=dict(symbol="triangle-down", size=9, color="red"),
                                 hovertemplate="Sold at %{y:+.2f}% vs entry<extra></extra>"), row=panel_row, col=1)
        rule_stop = (s.macd_stop_pct if setup in ("macd_bollinger", "macd_divergence")
                     else getattr(s, "day_stop_pct", 0.0) if setup == "day_breakout" else 0.0)
        if rule_stop:
            fig.add_hline(y=-rule_stop, line_width=1, line_dash="dash", line_color="indianred", row=panel_row, col=1,
                          annotation_text=f"Stop -{rule_stop:g}%", annotation_position="bottom left")
        fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="gray", row=panel_row, col=1)
        fig.update_yaxes(title_text="vs entry (%)", row=panel_row, col=1)

    # Row 4: quarterly and TTM EPS
    eps_trace_added = False
    eps_trace_definitions = [
        ("Reported EPS", "Quarterly Reported EPS", "bar", "royalblue", False),
        ("EPS Estimate", "Quarterly EPS Estimate", "scatter", "orange", False),
        ("TTM_Reported_EPS", "TTM Reported EPS", "scatter", "limegreen", True),
        ("TTM_Estimated_EPS", "TTM EPS Estimate Proxy", "scatter", "cyan", True),
    ]

    for column, trace_name, trace_type, color, use_secondary in eps_trace_definitions:
        if not earnings_display_df.empty and column in earnings_display_df.columns:
            series = earnings_display_df[column].dropna()
            if series.empty:
                continue
            eps_trace_added = True
            if trace_type == "bar":
                trace = go.Bar(x=series.index, y=series, name=trace_name, marker_color=color, opacity=0.75)
            else:
                trace = go.Scatter(
                    x=series.index,
                    y=series,
                    mode="lines+markers",
                    name=trace_name,
                    line=dict(color=color, width=2, dash="dot" if "Estimate" in trace_name else "solid"),
                    marker=dict(size=7, color=color),
                )
            fig.add_trace(trace, row=ROW[4], col=1, secondary_y=use_secondary)

    if not eps_trace_added:
        fig.add_annotation(
            x=0.5, y=0.5, xref="x domain", yref="y domain", row=ROW[4], col=1,
            text="No quarterly EPS event falls within the selected display period",
            showarrow=False, font=dict(color="gray", size=12)
        )
    fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="gray", row=ROW[4], col=1, secondary_y=False)

    # Row 5: quarterly fundamentals   
    fundamentals_trace_added = False

    scale_divisor, fundamentals_axis_title = (
        choose_fundamental_scale(
            fundamentals_plot_df
        )
    )

    fundamental_definitions = [
        (
            "Revenue",
            "Revenue",
            "royalblue",
        ),
        (
            "Total_Expense",
            "Total expenses",
            "crimson",
        ),
        (
            "Net_Income",
            "Net income",
            "limegreen",
        ),
        (
            "Operating_Expense",
            "Operating expenses",
            "orange",
        ),
        (
            "CapEx",
            "CapEx spending",
            "purple",
        ),
    ]


    for (
        column,
        trace_name,
        color,
    ) in fundamental_definitions:

        if (
            fundamentals_plot_df.empty
            or column not in fundamentals_plot_df.columns
        ):
            continue

        trace_data = fundamentals_plot_df[
            [
                column,
                "Fiscal_Quarter_End",
            ]
        ].dropna(
            subset=[column]
        )

        if trace_data.empty:
            continue

        fundamentals_trace_added = True

        scaled_values = (
            trace_data[column]
            / scale_divisor
        )

        fiscal_quarter_end_text = (
            trace_data["Fiscal_Quarter_End"]
            .dt.strftime("%Y-%m-%d")
        )

        fig.add_trace(
            go.Bar(
                x=trace_data.index,
                y=scaled_values,
                name=trace_name,
                marker_color=color,
                opacity=0.78,
                customdata=np.column_stack(
                    [
                        fiscal_quarter_end_text,
                    ]
                ),
                hovertemplate=(
                    f"{trace_name}<br>"
                    "Earnings date: "
                    "%{x|%Y-%m-%d}<br>"
                    "Fiscal quarter end: "
                    "%{customdata[0]}<br>"
                    "Value: "
                    f"%{{y:,.2f}} "
                    f"{fundamentals_axis_title}"
                    "<extra></extra>"
                ),
            ),
            row=ROW[5],
            col=1,
        )


    if not fundamentals_trace_added:
        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="x domain",
            yref="y domain",
            row=ROW[5],
            col=1,
            text=(
                "Quarterly revenue, total expenses, "
                "net income, operating expenses and "
                "CapEx data are unavailable"
            ),
            showarrow=False,
            font=dict(
                color="gray",
                size=12,
            ),
        )


    fig.add_hline(
        y=0,
        line_width=1,
        line_dash="dot",
        line_color="gray",
        row=ROW[5],
        col=1,
    )

    # Row 6: P/E
    trailing_pe = valuation_df["Trailing_PE"].dropna()
    estimate_based_pe = valuation_df["Estimate_Based_PE_Proxy"].dropna()

    if not trailing_pe.empty:
        fig.add_trace(
            go.Scatter(x=trailing_pe.index, y=trailing_pe, mode="lines", name="Trailing P/E", line=dict(color="gold", width=2)),
            row=ROW[6], col=1
        )
        median_value = trailing_pe.median()
        fig.add_hline(
            y=median_value, line_width=1, line_dash="dash", line_color="goldenrod",
            annotation_text=f"Median trailing P/E: {median_value:.1f}x",
            annotation_position="top left", row=ROW[6], col=1
        )

    if not estimate_based_pe.empty:
        fig.add_trace(
            go.Scatter(x=estimate_based_pe.index, y=estimate_based_pe, mode="lines", name="Estimate-Based P/E Proxy", line=dict(color="cyan", width=2, dash="dot")),
            row=ROW[6], col=1
        )
        median_value = estimate_based_pe.median()
        fig.add_hline(
            y=median_value, line_width=1, line_dash="dash", line_color="darkcyan",
            annotation_text=f"Median estimate-based P/E: {median_value:.1f}x",
            annotation_position="bottom left", row=ROW[6], col=1
        )

    if trailing_pe.empty and estimate_based_pe.empty:
        fig.add_annotation(
            x=0.5, y=0.5, xref="x domain", yref="y domain", row=ROW[6], col=1,
            text="Insufficient historical EPS data to calculate P/E",
            showarrow=False, font=dict(color="gray", size=12)
        )

    # Row 7: benchmarks
    benchmark_trace_added = False
    for column, color in [("S&P 500", "deepskyblue"), ("Nasdaq-100", "magenta")]:
        if not benchmark_df.empty and column in benchmark_df.columns:
            series = benchmark_df[column].dropna()
            if not series.empty:
                benchmark_trace_added = True
                fig.add_trace(
                    go.Scatter(x=series.index, y=series, name=column, line=dict(color=color, width=2)),
                    row=ROW[7], col=1
                )

    if not benchmark_trace_added:
        fig.add_annotation(
            x=0.5, y=0.5, xref="x domain", yref="y domain", row=ROW[7], col=1,
            text="Benchmark data is unavailable", showarrow=False,
            font=dict(color="gray", size=12)
        )
    fig.add_hline(y=100, line_width=1, line_dash="dot", line_color="gray", row=ROW[7], col=1)

    # Row 2: equity
    fig.add_trace(
        go.Scatter(
            x=df.index, y=df["Equity"], name="Strategy Equity", line=dict(color="green", width=2),
            hovertemplate="Strategy Equity<br>Date: %{x|%Y-%m-%d}<br>Equity: $%{y:,.2f}<extra></extra>",
        ), row=ROW[2], col=1
    )

    # Row 3: drawdown
    fig.add_trace(
        go.Scatter(
            x=df.index, y=df["Drawdown"] * 100, name="Drawdown %", fill="tozeroy",
            line=dict(color="red", width=1),
            hovertemplate="Drawdown<br>Date: %{x|%Y-%m-%d}<br>Drawdown: %{y:.2f}%<extra></extra>",
        ), row=ROW[3], col=1
    )

    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Quarterly EPS", row=ROW[4], col=1, secondary_y=False)
    fig.update_yaxes(title_text="TTM EPS", row=ROW[4], col=1, secondary_y=True)
    fig.update_yaxes(title_text=fundamentals_axis_title, row=ROW[5], col=1)
    fig.update_yaxes(title_text="P/E (x)", row=ROW[6], col=1)
    fig.update_yaxes(title_text="Indexed", row=ROW[7], col=1)
    fig.update_yaxes(title_text="Equity ($)", row=ROW[2], col=1)
    fig.update_yaxes(title_text="DD (%)", row=ROW[3], col=1)

    # Apply the exact same time range to every subplot.
    common_x_start = pd.Timestamp(df.index.min())
    common_x_end = pd.Timestamp(df.index.max())
    for subplot_row in range(1, rows_total + 1):
        fig.update_xaxes(
            range=[
                common_x_start,
                common_x_end,
            ],
            autorange=False,
            rangeslider_visible=False,
            row=subplot_row,
            col=1,
        )

    if setup == "opening_bar":
        # The price panel gets its own axis with one slot per bar, so nights and weekends take no room; it opens on
        # every bar of the period. Plotly's date rangebreaks did this before, but a pinch or drag on them snapped
        # back on phones.
        pad = (df["High"].max() - df["Low"].min()) * 0.05
        fig.update_xaxes(
            matches=None, type="category", showticklabels=True, autorange=False, nticks=4 if MOBILE else 8,
            tickangle=0, showgrid=False, range=[-0.5, len(df) - 0.5], row=1, col=1,
        )
        fig.update_yaxes(range=[df["Low"].min() - pad, df["High"].max() + pad], row=1, col=1)
        fig.update_layout(meta=dict(axis_hover=True))
        caption(f"The price panel shows every {s.opening_bar.bar_minutes}-minute bar. Pinch with two fingers "
                   "to zoom the time, drag with two fingers to move (double-tap resets); the price scale fits "
                   "the bars in view.")

    chart_state_text = "|".join(
        [
            ticker, start_date_str, end_date_str, timeframe, setup,
            fast_type, str(fast_period), slow_type, str(slow_period),
            buy_left, buy_operator, buy_right,
            sell_left, sell_operator, sell_right, str(account_size), str(s.opening_bar),
        ]
    )
    chart_revision = hashlib.sha256(chart_state_text.encode("utf-8")).hexdigest()[:16]

    fig.update_layout(
        height=chart_height,
        margin=dict(l=20, r=70, t=50, b=20),
        showlegend=True,
        hovermode="x unified",
        barmode="group",
    )
    legends_under_panels(fig, rows_total, chart_height, dated_rows=(1,) if setup == "opening_bar" else ())

    show_chart(
        fig,
        use_container_width=True,
        key=f"backtest_chart_{chart_revision}",
        config={"responsive": True, "displaylogo": False},
    )
    if setup == "opening_bar":
        render_opening_bar_details(trades, days, s.opening_bar)


# ============================================================
# Day Breakout Rule tab
# ============================================================

def show_rule_diagram(fig):
    """A rule's illustration under its settings, static so it reads like a picture on a phone."""

    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "staticPlot": True})


def exit_pct_slider(key):
    """The day-breakout exit as the user reads it: sell when the close is more than X% of the range below the high.

    Returns the hold threshold the rule uses, (close - low) / (high - low) >= 1 - X/100.
    """

    exit_pct = slider_with_input("Exit when the close is more than this far below the day's high (% of the day's range)",
                                 0, 100, 33, 1, key=key, format="%d%%",
                                 help="33% is the top third: a close in the top third of the day's range is held overnight.")
    return 1 - exit_pct / 100


# ============================================================
# First-bar day trade (a Backtest signal rule)
# ============================================================

def opening_bar_settings(capital, bar_minutes=5):
    """Settings of the first-bar day trade, shown in the Signal panel; ``capital`` is the Account size."""

    caption(
        f"If the first {bar_minutes}-minute bar closes at least N points above its open, the day is a long day: buy "
        "at that bar's close with the stop at its low, sized so a stop-out loses at most the chosen % of the Account "
        "size (the capital allocated to the stock). Other days the rule stays out, or, with shorting on, shorts a "
        "first bar that closes at least N points below its open (the mirror image: stop at its high, exits on "
        "bounces and higher lows). After skipping the next M bars, sell everything on the chosen exit; anything still "
        "held is sold 5 minutes before the close."
    )
    risk_pct = float(st.number_input("Max loss per trade (% of capital)", min_value=0.1, max_value=100.0, value=10.0,
                                     step=0.5, key="opening_bar_risk"))
    cap_at_capital = st.checkbox("Never buy more than the capital", value=True, key="opening_bar_cap",
                                 help="Off lets the stop distance alone set the size, which can mean margin when the "
                                 "first bar is narrow.")
    min_move = float(st.number_input("Long day: first bar closes at least N points above its open", min_value=0.0,
                                     value=0.0, step=0.05, format="%.2f", key="opening_bar_min_move",
                                     help="In dollars. 0 means any first bar that closes above its open."))
    allow_short = st.checkbox("Short on short days", value=False, key="opening_bar_short",
                              help="Short when the first bar closes at least N points below its open: sell at its "
                              "close, stop at its high, and the exits turned upside down (a close above the last "
                              "bounce, or a bar whose low is above the previous bar's low, buys back). Borrow "
                              "costs are not included.")
    exit_label = st.selectbox("Exit", list(OPENING_BAR_EXITS), key="opening_bar_exit")
    exit_mode = OPENING_BAR_EXITS[exit_label]
    skip_bars = int(slider_with_input("Ignore the next M bars before the exit applies", 0, 30, 2,
                                      key="opening_bar_skip",
                                      help="The stop at the first bar's low still applies to these bars."))
    exit_fill = "close"
    custom_exit = CustomExit()
    if exit_mode == "custom":
        value_labels = list(OPENING_BAR_VALUES)
        left = st.selectbox("Sell when", value_labels, index=value_labels.index("Close"), key="opening_bar_custom_left",
                            help="Checked on every bar after the ignored ones; the sale is at that bar's close. "
                            "On a short day everything is turned upside down (below becomes above, a high becomes "
                            "a low).")
        operator = st.selectbox("is", OPENING_BAR_OPERATORS, key="opening_bar_custom_operator",
                                help="Crosses below: it was at or above on the previous bar and is below now.")
        right = st.selectbox("Compared with", value_labels, index=value_labels.index("Previous low"),
                             key="opening_bar_custom_right")
        offset = float(st.number_input("Plus ($, negative to subtract)", value=0.0, step=0.01, format="%.2f",
                                       key="opening_bar_custom_offset",
                                       help="Added to the right-hand value, e.g. -0.05 for 5 cents below the "
                                       "previous low."))
        ema_period = 9
        if "ema" in (OPENING_BAR_VALUES[left], OPENING_BAR_VALUES[right]):
            ema_period = int(st.number_input("EMA period (bars)", min_value=2, max_value=200, value=9, step=1,
                                             key="opening_bar_custom_ema"))
        custom_exit = CustomExit(OPENING_BAR_VALUES[left], operator, OPENING_BAR_VALUES[right], offset, ema_period)
        caption(f"Exit: **{custom_exit.describe()}**")
    if exit_mode == "pullback":
        fill_label = st.selectbox(
            "Pullback exit fill", list(OPENING_BAR_FILLS), key="opening_bar_fill",
            help="The close below the pullback is only known when its bar ends, so a market order fills near "
            "that close. Filling at the pullback price itself is the rule as written but is optimistic.")
        exit_fill = OPENING_BAR_FILLS[fill_label]
    # Commissions and slippage come from the Trading costs section (see trading_cost_settings).
    return OpeningBarSettings(min_move=min_move, skip_bars=skip_bars, exit_mode=exit_mode, risk_pct=risk_pct,
                              capital=float(capital), cap_at_capital=cap_at_capital, exit_fill=exit_fill,
                              allow_short=allow_short, bar_minutes=int(bar_minutes), custom_exit=custom_exit)


def load_opening_bar_bars(ticker, bar_minutes=5):
    """Intraday bars for the day trade: ~60 days of 5- or 15-minute bars, or ~30 days of 1-minute bars.

    Yahoo serves 1-minute bars 7 days per request, so they are fetched in weekly pieces. Today's session is left out
    until the market closes: its last bar so far is not the end-of-day exit.
    """

    if bar_minutes == 1:
        end = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
        pieces = []
        for _ in range(4):
            start = end - pd.Timedelta(days=7)
            pieces.append(load_intraday_data(ticker, "1m", start=f"{start:%Y-%m-%d}", end=f"{end:%Y-%m-%d}"))
            end = start
        pieces = [piece for piece in pieces if not piece.empty]
        bars = pd.concat(pieces).sort_index() if pieces else pd.DataFrame()
        bars = bars.loc[~bars.index.duplicated(keep="last")] if len(bars) else bars
    else:
        bars = load_intraday_data(ticker, f"{bar_minutes}m", "60d")
    if bars.empty:
        return bars
    now = pd.Timestamp.now(tz="America/New_York")
    if now.hour < 16:
        bars = bars[bars.index.normalize() < now.tz_localize(None).normalize()]
    return bars


def opening_bar_equity(bars, trades, settings, account_size):
    """The intraday bars with the account's equity and drawdown, booking each trade's P&L on its exit bar."""

    frame = bars[["Open", "High", "Low", "Close"]].copy()
    equity = pd.Series(0.0, index=frame.index)
    if len(trades):
        bar_length = pd.Timedelta(minutes=settings.bar_minutes)
        exit_bar = trades["Exit time"].where(trades["Exit reason"] == "End of day", trades["Exit time"] - bar_length)
        booked = trades.groupby(exit_bar.to_numpy())["P&L"].sum()
        equity = booked.reindex(frame.index, fill_value=0.0).cumsum()
    frame["Equity"] = float(account_size) + equity
    frame["Peak"] = frame["Equity"].cummax()
    frame["Drawdown"] = frame["Equity"] / frame["Peak"] - 1.0
    frame["Strat_Returns"] = frame["Equity"].pct_change().fillna(0.0)
    return frame


def opening_bar_rule_text(settings):
    exit_text = {"pullback": "the next close below the last pullback close",
                 "lower_high": "the first bar whose high is below the previous bar's high",
                 "custom": f"the close of the first bar where {settings.custom_exit.describe()}"}[settings.exit_mode]
    side_text = " Short days are shorted, the mirror image." if settings.allow_short else ""
    return (f"**BUY / SELL:** on a long day (first {settings.bar_minutes}-minute bar closes at least "
            f"{settings.min_move:g} points above its open) buy at that bar's close, stop at its low, then after "
            f"{settings.skip_bars} bars sell on {exit_text}, or 5 minutes before the close.{side_text} Each trade risks "
            f"at most {settings.risk_pct:g}% of the Account size, after IBKR commissions and "
            f"${settings.slippage:.2f} a share of slippage.")


def bar_labels(times):
    """The price panel's bar names (one category per bar): "Oct 28 09:35"."""

    return pd.DatetimeIndex(times).strftime("%b %d %H:%M")


def opening_bar_signal_traces(trades, bar_minutes=5):
    """Entry and exit markers of the day trades for the price panel, each on the bar whose price it is."""

    marks = [
        ("BUY", trades[trades["Side"] == "Long"], "Entry", "triangle-up", "lime", "darkgreen"),
        ("SELL", trades[trades["Side"] == "Long"], "Exit", "triangle-down", "red", "darkred"),
        ("SHORT", trades[trades["Side"] == "Short"], "Entry", "triangle-down", "orange", "darkorange"),
        ("COVER", trades[trades["Side"] == "Short"], "Exit", "triangle-up", "deepskyblue", "steelblue"),
    ]
    traces = []
    for name, rows, column, symbol, color, edge in marks:
        if rows.empty:
            continue
        reason = rows["Exit reason"] if column == "Exit" else pd.Series("", index=rows.index)
        # Entries and exits are timed at the end of their bar; an end-of-day sale at the open of its bar.
        bar_start = rows[f"{column} time"].where(reason == "End of day",
                                                 rows[f"{column} time"] - pd.Timedelta(minutes=bar_minutes))
        traces.append(go.Scatter(
            x=bar_labels(bar_start), y=rows[column], mode="markers", name=name, customdata=reason,
            marker=dict(symbol=symbol, size=10, color=color, line=dict(color=edge, width=1)),
            hovertemplate=f"{name} %{{customdata}}<br>%{{x}}<br>Price: %{{y:.2f}}<extra></extra>",
        ))
    return traces


def render_opening_bar_details(trades, days, settings):
    """Trade statistics and the trade list under the Backtest chart for the first-bar day trade."""

    allow_short, exit_mode = settings.allow_short, settings.exit_mode
    if days.empty:
        st.info("No complete sessions to test.")
        return
    summary = summarize_opening_bar(trades, days)
    first_day, last_day = days["Date"].min(), days["Date"].max()
    st.markdown(f"**{first_day:%b %d} to {last_day:%b %d, %Y}**: {summary['Days']} days of "
                f"{settings.bar_minutes}-minute bars, {summary['Long days %']:.0f}% long days"
                + (f", {days['Short day'].mean() * 100:.0f}% short days." if allow_short else "."))
    if trades.empty:
        st.info("No long or short days in this period." if allow_short else "No long days in this period.")
        return

    tiles = st.columns(2 if MOBILE else 4)
    tiles[0].metric("Net P&L", f"${summary['Net P&L']:+,.0f}", f"{summary['Trades']} trades", delta_color="off")
    tiles[1].metric("Avg win / loss", f"${summary['Avg win']:,.0f} / ${-summary['Avg loss']:,.0f}")
    tiles[2 % len(tiles)].metric("Profit factor", f"{summary['Profit factor']:.2f}",
                                 f"avg {summary['Avg R']:+.2f} R", delta_color="off")
    tiles[3 % len(tiles)].metric("Costs", f"${summary['Costs']:,.0f}",
                                 f"${summary['Costs'] / summary['Trades']:.2f} a trade", delta_color="off")
    caption(f"Exits: {summary['Stopped out %']:.0f}% stopped out, "
               f"{summary['Pullback exit %'] + summary['Lower high exit %'] + summary['Custom exit %']:.0f}% on the "
               f"{exit_mode.replace('_', '-')} exit, "
               f"{summary['End of day %']:.0f}% sold before the close. Costs are commissions and fees; slippage is "
               "already in the fill prices.")
    if allow_short:
        sides = pd.DataFrame({side: summarize_opening_bar(trades[trades["Side"] == side])
                              for side in ("Long", "Short")}).T[["Trades", "Win rate %", "Net P&L", "Avg R",
                                                                 "Profit factor"]]
        st.dataframe(sides.style.format({"Trades": "{:.0f}", "Win rate %": "{:.0f}", "Net P&L": "${:+,.0f}",
                                         "Avg R": "{:+.2f}", "Profit factor": "{:.2f}"}, na_rep="-"),
                     width="stretch")
    with st.expander(f"All {len(trades):,} trades"):
        st.dataframe(
            trades.drop(columns=["Ticker"]).sort_values("Entry time", ascending=False).style.format(
                {"Entry": "{:.2f}", "Stop": "{:.2f}", "Exit": "{:.2f}", "Risk $": "${:,.0f}", "Costs $": "${:,.2f}",
                 "P&L": "${:+,.0f}", "Return %": "{:+.2f}", "R": "{:+.2f}", "Date": "{:%Y-%m-%d}",
                 "Entry time": "{:%H:%M}", "Exit time": "{:%H:%M}"}, na_rep="-"),
            hide_index=True, width="stretch",
        )
    st.download_button("Download trades (CSV)", trades.to_csv(index=False), file_name="first_bar_day_trades.csv",
                       mime="text/csv")
    caption(
        "Yahoo keeps about 60 days of 5- and 15-minute bars and 30 days of 1-minute bars, so this is a short sample: "
        "treat it as a first look, not proof. The stop is checked before the exit on every bar and fills at the stop "
        "(or the open on a gap past it). Return % is P&L over the capital."
    )


# ============================================================
# Trade Journal: import IBKR trades, see where the P&L comes from, replay them with other rules
# ============================================================

JOURNAL_BAR_CHOICES = {
    "Hourly bars (cover about two years)": "hourly",
    "5-minute bars where Yahoo has them (last ~60 days), hourly before": "fine",
}
JOURNAL_TABLE_COLUMNS = ["Trip", "Side", "Entry date", "Exit date", "Days held", "Shares", "Avg entry", "Avg exit",
                         "Cost $", "Net P&L", "Return %", "Last exit type", "Entry orders", "Added to loser"]
JOURNAL_WHATIF_COLUMNS = ["What-if P&L", "What-if exit", "What-if exit date", "Change", "Skipped buys"]
JOURNAL_NOTE_COLUMNS = ["Action", "Comment", "Estimate $"]
JOURNAL_FORMATS = {"Entry date": "{:%Y-%m-%d}", "Exit date": "{:%Y-%m-%d}", "What-if exit date": "{:%Y-%m-%d}",
                   "Days held": "{:.0f}", "Shares": "{:,.0f}", "Avg entry": "{:,.2f}", "Avg exit": "{:,.2f}",
                   "Cost $": "${:,.0f}", "Net P&L": "${:+,.0f}", "Return %": "{:+.2f}", "What-if P&L": "${:+,.0f}",
                   "Change": "${:+,.0f}", "Skipped buys": "{:.0f}", "Trades": "{:,.0f}", "Win rate %": "{:.0f}",
                   "Avg win": "${:,.0f}", "Avg loss": "${:,.0f}", "Profit factor": "{:.2f}",
                   "What-if net P&L": "${:+,.0f}", "Estimate $": "${:+,.0f}", "Your P&L": "${:+,.0f}",
                   "P&L with the action": "${:+,.0f}", "Improvement": "${:+,.0f}"}
JOURNAL_ACTUAL_COLOR, JOURNAL_WHATIF_COLOR = "gray", "royalblue"


def journal_symbol(symbol):
    """Yahoo symbol for an IBKR one: ``BRK B`` -> ``BRK-B``."""

    return normalize_symbol(str(symbol).strip().replace(" ", "."))


@st.cache_data(ttl=21600, show_spinner=False)
def load_journal_bars(symbols, start_str, end_str, interval):
    """Regular-session bars for the traded stocks as {IBKR symbol: frame}, in New York time. Cached for 6 hours.

    Yahoo keeps about two years of hourly ("60m") bars and about 60 days of 5-minute bars.
    """

    yahoo_to_ibkr = {journal_symbol(symbol): symbol for symbol in symbols}
    tickers = list(yahoo_to_ibkr)
    bars = {}
    for first in range(0, len(tickers), 40):
        chunk = tickers[first:first + 40]
        try:
            data = yf.download(chunk, start=start_str, end=end_str, interval=interval, auto_adjust=False,
                               prepost=False, progress=False, threads=True)
        except Exception:
            continue
        if data is None or data.empty:
            continue
        if getattr(data.index, "tz", None) is not None:
            data.index = data.index.tz_convert("America/New_York").tz_localize(None)
        for ticker, frame in split_download(data, chunk).items():
            bars[yahoo_to_ibkr[ticker]] = frame
    return bars


def journal_bars(trips, choice):
    """Price bars for every traded stock: hourly, or [5-minute, hourly] per stock for the "fine" choice."""

    symbols = tuple(sorted(trips["Symbol"].unique()))
    start = trips["Entry date"].min() - pd.Timedelta(days=3)
    end = trips["Exit date"].max() + pd.Timedelta(days=3)
    hourly = load_journal_bars(symbols, f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}", "60m")
    if choice != "fine":
        return hourly
    fine_start = max(start, pd.Timestamp(date.today()) - pd.Timedelta(days=58))
    recent = tuple(sorted(trips.loc[trips["Exit date"] >= fine_start, "Symbol"].unique()))
    fine = load_journal_bars(recent, f"{fine_start:%Y-%m-%d}", f"{end:%Y-%m-%d}", "5m") if recent else {}
    return {symbol: [fine.get(symbol), hourly.get(symbol)] for symbol in symbols}


def journal_prepared(data, bar_choice):
    """Fills placed on price bars, once per file and bar choice (kept in Session State). Returns (prepared, bars)."""

    key = [data["id"], bar_choice]
    cached = st.session_state.get("journal_prepared")
    if cached and cached["key"] == key:
        return cached["value"], cached["bars"]
    closed = data["trips"][data["trips"]["Status"] == "Closed"]
    with st.spinner(f"Loading price bars for {closed['Symbol'].nunique()} stocks..."):
        bars = journal_bars(closed, JOURNAL_BAR_CHOICES[bar_choice])
        prepared = journal_prepare(data["fills"], closed, bars)
    if any(value is not None for value in prepared.values()):  # do not keep an empty result from a failed download
        st.session_state["journal_prepared"] = {"key": key, "value": prepared, "bars": bars}
    return prepared, bars


def journal_load_upload(upload, data):
    """Read a newly uploaded file into Session State and reset the filters for it. Returns the journal data."""

    file_id = f"{upload.name}:{upload.size}"
    if data is not None and data["id"] == file_id:
        return data
    try:
        with st.spinner(f"Reading {upload.name}..."):
            trades, notes = load_ibkr_trades(upload, name=upload.name)
            fills, trips = round_trips(trades)
    except Exception as error:
        st.error(f"Could not read {upload.name}: {error}")
        return data
    if trips.empty:
        st.error(f"{upload.name} has no US-dollar stock trades.")
        return data
    data = {"id": file_id, "name": upload.name, "notes": notes, "fills": fills, "trips": trips}
    st.session_state["journal_data"] = data
    st.session_state.pop("journal_prepared", None)
    st.session_state["journal_symbols"] = []
    st.session_state["journal_exclude"] = sorted(set(JOURNAL_CASH_LIKE) & set(trips["Symbol"]))
    st.session_state["journal_dates"] = (trips["Entry date"].min().date(), trips["Entry date"].max().date())
    return data


def journal_rules():
    """What-if rule settings. Returns a WhatIfRules and the price-bar choice."""

    with settings_panel("What-if rules"):
        caption("Your own buys and sells, replayed on Yahoo price bars with these changes.")
        use_stop = st.checkbox("Stop loss, placed with the first buy", key="journal_use_stop")
        stop_pct = st.number_input("Stop distance from the first buy (%)", 0.25, 50.0, 3.0, 0.25,
                                   key="journal_stop_pct", disabled=not use_stop)
        use_target = st.checkbox("Profit target", key="journal_use_target")
        target_pct = st.number_input("Target above the first buy (%)", 0.25, 100.0, 6.0, 0.25,
                                     key="journal_target_pct", disabled=not use_target)
        no_adds = st.checkbox("Don't add to a losing position", key="journal_no_adds",
                              help="Skips any buy more than 0.2% below the first buy (for a short, a sale above it). "
                              "Your later sells then close only the shares still held.")
        use_size = st.checkbox("Same dollar amount on every trade", key="journal_use_size",
                               help="Scales every fill of a trade so the first order is worth this amount.")
        size = st.number_input("Dollars per trade", 500.0, 1_000_000.0, 10_000.0, 500.0, key="journal_size",
                               disabled=not use_size)
        use_days = st.checkbox("Time limit", key="journal_use_days")
        max_days = st.number_input("Sell at the close after this many trading days (0 = the entry day)", 0, 250, 1, 1,
                                   key="journal_max_days", disabled=not use_days)
        slippage = st.number_input("Slippage on stop fills (basis points)", 0.0, 200.0, 5.0, 1.0,
                                   key="journal_slippage",
                                   help="1 bp = 0.01%. A triggered stop is a market order and usually fills a little "
                                   "worse than the stop price.")
        bar_choice = st.radio("Price bars", list(JOURNAL_BAR_CHOICES), key="journal_bars",
                              help="Finer bars place stops more precisely. Yahoo keeps about 60 days of 5-minute bars, "
                              "so older trades use hourly bars either way.")
    rules = WhatIfRules(
        stop_pct=float(stop_pct) if use_stop else None,
        target_pct=float(target_pct) if use_target else None,
        no_averaging_down=bool(no_adds),
        fixed_size=float(size) if use_size else None,
        max_days=int(max_days) if use_days else None,
        slippage_bps=float(slippage),
    )
    return rules, bar_choice


def journal_money(value, signed=True):
    """Dollars with the sign in front: -$1,234, +$56 (``signed=False``: $1,234)."""

    if value is None or pd.isna(value):
        return "-"
    if not signed:
        return f"${value:,.0f}"
    return f"{'-' if value < 0 else '+'}${abs(value):,.0f}"


def journal_tiles(stats, compare=None):
    """Four headline tiles; with ``compare`` (the actual stats), the what-if tiles show the change."""

    tiles = st.columns(2 if MOBILE else 4)

    def change(name, money=True):
        if compare is None or pd.isna(stats[name]) or pd.isna(compare[name]):
            return None
        delta = stats[name] - compare[name]
        return f"{journal_money(delta)} vs yours" if money else f"{delta:+.1f}"

    win = stats["Win rate %"]
    tiles[0].metric("Net P&L", journal_money(stats["Net P&L"]),
                    change("Net P&L") if compare else f"{stats['Trades']:,} trades",
                    delta_color="normal" if compare else "off")
    tiles[1].metric("Win rate", "-" if pd.isna(win) else f"{win:.0f}%",
                    f"break-even needs {stats['Breakeven win rate %']:.0f}%"
                    if pd.notna(stats["Breakeven win rate %"]) else None, delta_color="off")
    tiles[2 % len(tiles)].metric("Avg win / loss", f"{journal_money(stats['Avg win'], False)} / "
                                 f"{journal_money(-stats['Avg loss'] if pd.notna(stats['Avg loss']) else None, False)}",
                                 f"win is {stats['Payoff']:.2f}x the loss" if pd.notna(stats["Payoff"]) else None,
                                 delta_color="off")
    pf = stats["Profit factor"]
    tiles[3 % len(tiles)].metric("Profit factor", "-" if pd.isna(pf) else f"{pf:.2f}",
                                 f"fees {journal_money(stats['Fees'], False)}", delta_color="off")


def journal_equity_chart(curves):
    """Cumulative P&L lines: {name: (series, color)}."""

    fig = go.Figure()
    for name, (series, color) in curves.items():
        fig.add_trace(go.Scatter(x=series.index, y=series.values, name=name, mode="lines",
                                 line=dict(color=color, width=2 if name != "Your trades" else 1.5),
                                 hovertemplate=f"{name}<br>%{{x|%Y-%m-%d}}<br>$%{{y:+,.0f}}<extra></extra>"))
    fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="gray")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      title="Cumulative P&L after fees", yaxis_title="$", legend=dict(orientation="h", y=1.12))
    show_chart(fig, width="stretch", key="journal_equity_chart")


def journal_breakdown_chart(table, has_whatif, title):
    fig = go.Figure()
    labels = [str(label) for label in table.index]
    fig.add_trace(go.Bar(x=labels, y=table["Net P&L"], name="Your trades", marker_color=JOURNAL_ACTUAL_COLOR,
                         hovertemplate="%{x}<br>$%{y:+,.0f}<extra>Your trades</extra>"))
    if has_whatif:
        fig.add_trace(go.Bar(x=labels, y=table["What-if net P&L"], name="What-if", marker_color=JOURNAL_WHATIF_COLOR,
                             hovertemplate="%{x}<br>$%{y:+,.0f}<extra>What-if</extra>"))
    fig.add_hline(y=0, line_width=1, line_color="gray")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), barmode="group", title=title,
                      yaxis_title="Net P&L ($)", legend=dict(orientation="h", y=1.12))
    show_chart(fig, width="stretch", key="journal_breakdown_chart")


def journal_chart_ticks(index, interval):
    """Short x-axis labels for a category axis: the date at the first bar of each day for intraday bars, about six
    dates for daily bars and six months for weekly bars."""

    index = pd.DatetimeIndex(index)
    if interval in INTRADAY_CHART_INTERVALS:
        labels = bar_labels(index)
        starts = np.flatnonzero(np.r_[True, index.normalize()[1:] != index.normalize()[:-1]])
        step = max(1, int(np.ceil(len(starts) / 8)))
        starts = starts[::step]
        return [labels[i] for i in starts], [f"{index[i]:%b %d}" for i in starts]
    labels = list(index.strftime("%Y-%m-%d"))
    picks = np.unique(np.linspace(0, len(index) - 1, min(6, len(index))).round().astype(int))
    text_format = "%b %d" if interval == "1d" else "%b %Y"
    return [labels[i] for i in picks], [f"{index[i]:{text_format}}" for i in picks]


def render_journal_trip(trip, fills, rules):
    """One round trip: its fills, and its price bars (a choice of bar lengths) with the buys, sells and what-if
    stop/target."""

    trip_fills = fills[fills["Trip"] == trip["Trip"]].reset_index(drop=True)
    line = (f"**{trip['Trip']}** - {trip['Side'].lower()}, {trip['Entry date']:%Y-%m-%d} to {trip['Exit date']:%Y-%m-%d}: "
            f"{journal_money(trip['Net P&L'])} ({trip['Return %']:+.2f}%)")
    if "What-if P&L" in trip and pd.notna(trip.get("What-if P&L")):
        line += f"; what-if {journal_money(trip['What-if P&L'])} ({trip['What-if exit']})"
    st.markdown(line)
    table = trip_fills[["Date", "Time", "Quantity", "Price", "OrderType", "Cost"]].rename(
        columns={"OrderType": "Order type", "Cost": "Fees"})
    table.insert(2, "Action", np.where(trip_fills["Quantity"] > 0, "BUY", "SELL"))
    if table["Time"].isna().all():
        table = table.drop(columns="Time")
    st.dataframe(table.style.format({"Date": "{:%Y-%m-%d}", "Quantity": "{:+,.0f}", "Price": "{:,.2f}",
                                     "Fees": "${:,.2f}"}, na_rep="-"), hide_index=True, width="stretch")

    # Only the bar lengths Yahoo still keeps for this trade's dates are offered; the last choice is remembered.
    options = chart_timeframes(trip["Entry date"], trip["Exit date"], date.today())
    preferred = st.session_state.get("journal_trip_timeframe_pref", "1 hour")
    if preferred not in options:
        preferred = "1 hour" if "1 hour" in options else "1 day"
    timeframe = st.radio("Bars", options, index=options.index(preferred), horizontal=True,
                         help="Yahoo keeps about 30 days of 1-minute bars, 60 days of 5- to 30-minute bars and two "
                         "years of hourly bars, so older trades offer fewer choices.")
    st.session_state["journal_trip_timeframe_pref"] = timeframe
    interval = CHART_TIMEFRAMES[timeframe][0]
    start, end = chart_request(trip["Entry date"], trip["Exit date"], interval)
    end = min(end, pd.Timestamp(date.today()) + pd.Timedelta(days=1))
    bars = load_journal_bars((trip["Symbol"],), f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}", interval).get(trip["Symbol"])
    window = chart_window(bars, trip["Entry date"], trip["Exit date"], interval)
    if window is None or window.empty:
        caption(f"Yahoo has no {timeframe} bars for {trip['Symbol']} around this trade.")
        return

    intraday = interval in INTRADAY_CHART_INTERVALS
    labels = list(bar_labels(window.index)) if intraday else list(window.index.strftime("%Y-%m-%d"))
    positions = fill_bar_positions(trip_fills, window)
    fig = go.Figure(go.Candlestick(x=labels, open=window["Open"], high=window["High"], low=window["Low"],
                                   close=window["Close"], name=trip["Symbol"], showlegend=False))
    if positions is not None:
        buys = trip_fills["Quantity"] > 0
        for name, mask, symbol, color in [("BUY", buys, "triangle-up", "lime"), ("SELL", ~buys, "triangle-down", "red")]:
            if mask.any():
                fig.add_trace(go.Scatter(
                    x=[labels[p] for p, keep in zip(positions, mask) if keep], y=trip_fills.loc[mask, "Price"],
                    mode="markers", name=name, marker=dict(symbol=symbol, size=11, color=color,
                                                           line=dict(color="black", width=1)),
                    hovertemplate=f"{name} %{{y:.2f}}<br>%{{x}}<extra></extra>"))
    first_price, sign = trip_fills["Price"].iloc[0], 1 if trip["Side"] == "Long" else -1
    if rules.stop_pct:
        fig.add_hline(y=first_price * (1 - sign * rules.stop_pct / 100), line_dash="dash", line_color="red",
                      annotation_text=f"stop {rules.stop_pct:g}%", annotation_position="bottom left")
    if rules.target_pct:
        fig.add_hline(y=first_price * (1 + sign * rules.target_pct / 100), line_dash="dash", line_color="green",
                      annotation_text=f"target {rules.target_pct:g}%", annotation_position="top left")
    tick_values, tick_text = journal_chart_ticks(window.index, interval)
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), xaxis_rangeslider_visible=False,
                      title=f"{trip['Symbol']}, {timeframe} bars", legend=dict(orientation="h", y=1.1),
                      xaxis=dict(type="category", tickmode="array", tickvals=tick_values, ticktext=tick_text,
                                 tickangle=0))
    show_chart(fig, width="stretch", key="journal_trip_chart")
    if trip_fills["Time"].isna().all() and intraday:
        caption("The export has no trade times, so each marker sits on the first bar of its day that traded at "
                   "its price.")
    elif not intraday:
        caption(f"Each marker sits on the {'day' if interval == '1d' else 'week'} of its fill.")


def journal_load_notes(upload):
    """Merge notes from an uploaded CSV into Session State (once per file)."""

    if upload is None:
        return
    file_id = f"{upload.name}:{upload.size}"
    if st.session_state.get("journal_notes_file") == file_id:
        return
    try:
        loaded = notes_from_csv(upload)
    except Exception as error:
        st.error(f"Could not read notes from {upload.name}: {error}")
        return
    notes = dict(st.session_state.get("journal_notes", {}))
    notes.update(loaded)
    st.session_state["journal_notes"] = notes
    st.session_state["journal_notes_file"] = file_id
    st.session_state["journal_notes_version"] = st.session_state.get("journal_notes_version", 0) + 1
    caption(f"Loaded {len(loaded)} notes from {upload.name}.")


def with_notes(trips, notes):
    """``trips`` with the Action, Comment and Estimate $ of each trade's note as its last columns."""

    out = trips.copy()
    out["Action"] = out["Key"].map(lambda key: notes.get(key, {}).get("Action", "")).replace(NO_ACTION, "")
    out["Comment"] = out["Key"].map(lambda key: notes.get(key, {}).get("Comment", ""))
    out["Estimate $"] = pd.to_numeric(out["Key"].map(lambda key: notes.get(key, {}).get("Estimate $")), errors="coerce")
    return out


def render_journal_note(trip):
    """The note form under a trade's chart: what would have improved it, a comment and, for actions the replay
    cannot test, an estimate of the gain."""

    notes = st.session_state.get("journal_notes", {})
    note = notes.get(trip["Key"], {})
    # Keys carry the trade and the notes version, so each trade (and freshly loaded notes) starts from its saved note.
    suffix = f"{trip['Key']}_{st.session_state.get('journal_notes_version', 0)}_draft"
    with st.form(f"journal_note_form_{suffix}", border=True):
        st.markdown(f"**Your note on {trip['Trip']}**")
        action = st.selectbox("What would have improved it?", IMPROVEMENT_ACTIONS,
                              index=IMPROVEMENT_ACTIONS.index(note.get("Action", NO_ACTION)),
                              key=f"journal_note_action_{suffix}",
                              help="Stops, targets, sizes and time limits are tested with the values under What-if "
                              "rules when the improvement summary is worked out.")
        comment = st.text_area("Comment", value=note.get("Comment", ""), key=f"journal_note_comment_{suffix}",
                               placeholder="What happened, and what you would do differently")
        saved_estimate = note.get("Estimate $")
        estimate = st.number_input(
            "Your estimate of the improvement ($), used for \"Hold the winner longer\" and \"Other\"",
            value=None if saved_estimate is None or pd.isna(saved_estimate) else float(saved_estimate),
            step=50.0, key=f"journal_note_estimate_{suffix}", placeholder="optional")
        saved = st.form_submit_button("Save note", type="primary")
    if saved:
        notes = dict(notes)
        if action == NO_ACTION and not comment.strip() and estimate is None:
            notes.pop(trip["Key"], None)
        else:
            notes[trip["Key"]] = {"Action": action, "Comment": comment.strip(),
                                  "Estimate $": np.nan if estimate is None else float(estimate)}
        st.session_state["journal_notes"] = notes
        st.rerun()
    if note:
        caption("Saved. Notes are kept while the app is open; use **Download notes** below to keep them.")


def render_journal_improvements(data, closed, fills, rules, bar_choice):
    """Summary of the notes: how much each kind of change would have improved the trades noted with it."""

    notes = st.session_state.get("journal_notes", {})
    if not notes:
        return
    st.subheader("Improvement notes")
    noted = closed[closed["Key"].isin(notes)]
    actions = {notes[key].get("Action") for key in noted["Key"]}
    prepared = None
    if any(action_rules(action, rules) is not None for action in actions):
        prepared, _ = journal_prepared(data, bar_choice)
    summary = improvement_summary(closed, notes, fills, prepared, rules)
    if summary.empty:
        caption("None of the trades shown has a note with an action yet.")
    else:
        st.dataframe(summary.style.format(JOURNAL_FORMATS, na_rep="-"), hide_index=True, width="stretch")
        caption(
            "Each action is tested only on the trades you noted with it: stops, targets, sizes and time limits are "
            "replayed with the values under What-if rules (even when the rule is not ticked there); \"Skip the trade\" "
            "removes the trade's P&L; \"Hold the winner longer\" and \"Other\" add up your own estimates.")
    table = notes_frame(notes, data["trips"])
    with st.expander(f"All {len(table)} notes"):
        st.dataframe(table.drop(columns="Key").style.format(JOURNAL_FORMATS, na_rep="-"), hide_index=True,
                     width="stretch")
    st.download_button("Download notes (CSV)", table.to_csv(index=False).encode("utf-8"),
                       file_name=f"trade_notes_{pd.Timestamp(date.today()):%Y%m%d}.csv", mime="text/csv")


def render_trade_journal():
    """Trade Journal tab: import IBKR trades (US dollars), see where the P&L comes from, replay with other rules."""

    data = st.session_state.get("journal_data")
    with settings_panel("Trade history"):
        upload = st.file_uploader(
            "IBKR trade export (.xlsx or .csv)", type=["xlsx", "xls", "csv"], key="journal_file_upload",
            help="An IBKR Flex Query trade export with Symbol, TradeDate, Buy/Sell, Quantity, Price, Commission, "
            "OrderType and CurrencyPrimary. Add Date/Time for exact fill times.")
        if upload is not None:
            data = journal_load_upload(upload, data)
        elif data is not None:
            caption(f"Using **{data['name']}**. Upload another file to replace it.")
        if data is not None:
            journal_load_notes(st.file_uploader(
                "Saved trade notes (.csv), optional", type=["csv"], key="journal_notes_upload",
                help="The trades or notes CSV downloaded from this tab. Notes are kept while the app is open; "
                "download them to keep them and load them here next time."))

    caption("Import your IBKR trades, see where the profit and loss comes from, then replay the same trades with "
               "different rules (a stop, a target, no adding to losers, a fixed size or a time limit). US-dollar trades "
               "only for now.")
    if data is None:
        st.info("Upload an IBKR trade export in the settings to start.")
        with st.expander("Which file to export from IBKR"):
            st.markdown(as_points(
                "In the IBKR Portal, **Performance & Reports > Flex Queries**: create an Activity Flex Query with the "
                "**Trades** section (executions), these fields: *CurrencyPrimary, Symbol, TradeID, OrderID, TradeDate, "
                "Date/Time, Buy/Sell, Quantity, TradePrice, IBCommission, OrderType*, and save it as CSV (an Excel "
                "copy works too). *Date/Time* is optional but lets the what-if replay place each fill in the right bar. "
                "Trades in other currencies and currency conversions are left out."))
        return

    trips_all, fills, notes = data["trips"], data["fills"], data["notes"]
    symbols_all = sorted(trips_all["Symbol"].unique())
    first_day, last_day = trips_all["Entry date"].min().date(), trips_all["Entry date"].max().date()
    with settings_panel("Filter trades"):
        dates = st.date_input("Entry dates", value=(first_day, last_day), key="journal_dates", format="YYYY-MM-DD")
        only = st.multiselect("Only these stocks (empty = all)", symbols_all, key="journal_symbols")
        exclude = st.multiselect("Leave out", symbols_all, key="journal_exclude",
                                 help="Cash-like funds such as SGOV are left out when a file is loaded.")
        side = st.radio("Side", ["All", "Long", "Short"], horizontal=True, key="journal_side")
    rules, bar_choice = journal_rules()

    start, end = (dates if isinstance(dates, (tuple, list)) and len(dates) == 2 else (first_day, last_day))
    trips = journal_filter(trips_all, start, end, only, exclude, side)
    closed = trips[trips["Status"] == "Closed"]
    still_open = trips_all[trips_all["Status"] == "Open"]
    dropped = []
    if notes.get("other_currency"):
        dropped.append(f"{notes['other_currency']:,} rows in {', '.join(notes['other_currencies'])}")
    if notes.get("forex"):
        dropped.append(f"{notes['forex']:,} currency conversions")
    caption(
        f"**{data['name']}**: {notes['kept']:,} US-dollar executions, {len(trips_all[trips_all['Status'] == 'Closed']):,} "
        f"round trips from {first_day:%d %b} to {trips_all['Exit date'].max():%d %b %Y}"
        + (f"; {len(still_open)} still open and not counted ({', '.join(still_open['Symbol'])})" if len(still_open) else "")
        + (f"; left out: {'; '.join(dropped)}" if dropped else "") + ".")
    if closed.empty:
        st.info("No closed trades match the filters.")
        return

    whatif, prepared = None, None
    if rules.active():
        prepared, _ = journal_prepared(data, bar_choice)
        whatif = journal_simulate(fills, closed, None, rules, prepared=prepared)

    st.subheader("Your results")
    actual = journal_summary(closed)
    journal_tiles(actual)
    caption(f"A round trip runs from the first buy (or short sale) to the sale that leaves no shares. Average "
               f"{journal_money(actual['Per trade'])} a trade; largest loss {journal_money(actual['Largest loss'])}. "
               "Fees are IBKR's commissions and fees.")

    if whatif is not None:
        valid = whatif.dropna(subset=["What-if P&L"])
        missing = len(whatif) - len(valid)
        st.subheader("What-if: " + rules.describe())
        if valid.empty:
            st.warning("No price bars could be loaded for these stocks, so the trades cannot be replayed. Try again later.")
        else:
            base = journal_summary(valid)
            tested = journal_summary(valid, "What-if P&L")
            journal_tiles(tested, compare=base)
            reasons = valid["What-if exit"].value_counts()
            caption(
                f"Compared on the same {len(valid):,} trades"
                + (f" ({missing} without Yahoo price bars are left out of both)" if missing else "")
                + f": your result {journal_money(base['Net P&L'])}, what-if {journal_money(tested['Net P&L'])}. Exits: "
                + ", ".join(f"{count:,} {reason.lower()}" for reason, count in reasons.items())
                + (f"; {int(valid['Skipped buys'].sum()):,} buys skipped" if valid["Skipped buys"].sum() else "")
                + ". Stops are checked before your own fills in the same bar; on the buy's own bar a stop counts only "
                "if the bar closes beyond it.")
            journal_equity_chart({"Your trades": (journal_equity(valid), JOURNAL_ACTUAL_COLOR),
                                  "What-if": (journal_equity(valid, "What-if P&L", "What-if exit date"),
                                              JOURNAL_WHATIF_COLOR)})
            sweep = stop_sweep(fills, closed.loc[valid.index], None, rules, prepared=prepared)
            fig = go.Figure(go.Bar(
                x=sweep["Stop %"], y=sweep["Net P&L"],
                marker_color=[JOURNAL_ACTUAL_COLOR if label == "None" else JOURNAL_WHATIF_COLOR for label in sweep["Stop %"]],
                customdata=np.column_stack([sweep["Win rate %"], sweep["Stopped %"]]),
                hovertemplate="Stop %{x}<br>Net $%{y:+,.0f}<br>Win rate %{customdata[0]:.0f}%"
                              "<br>Stopped out %{customdata[1]:.0f}%<extra></extra>"))
            fig.add_hline(y=0, line_width=1, line_color="gray")
            fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Net P&L ($)",
                              xaxis_title="Stop distance from the first buy",
                              title="Net P&L for each stop distance (the other rules as set)")
            show_chart(fig, width="stretch", key="journal_sweep_chart")
            caption("A tight stop cuts the big losses but also sells trades that dip and recover. The best stop on "
                       "past trades is a guide, not a promise: check it again on trades made after you chose it.")
    else:
        journal_equity_chart({"Your trades": (journal_equity(closed), JOURNAL_ACTUAL_COLOR)})
        st.info("Turn on a rule under **What-if rules** to replay these trades with it.")

    st.subheader("Where the P&L comes from")
    by_label = st.selectbox("Break down by", list(JOURNAL_BREAKDOWNS), key="journal_breakdown")
    column = JOURNAL_BREAKDOWNS[by_label]
    source = valid if whatif is not None and not valid.empty else closed
    table = journal_breakdown(source, column)
    has_whatif = source is not closed
    if has_whatif:
        table["What-if net P&L"] = journal_breakdown(source, column, "What-if P&L")["Net P&L"]
    chart_table = table
    if column == "Symbol" and len(table) > 24:
        chart_table = pd.concat([table.head(12), table.tail(12)])
        title = "12 worst and 12 best stocks"
    else:
        title = by_label
    journal_breakdown_chart(chart_table, has_whatif, title)
    st.dataframe(table.style.format(JOURNAL_FORMATS, na_rep="-"), width="stretch",
                 height=min(420, 38 + 35 * len(table)))

    st.subheader("Trades")
    notes = st.session_state.get("journal_notes", {})
    shown = with_notes((valid if has_whatif else closed).sort_values("Entry date", ascending=False), notes)
    columns = JOURNAL_TABLE_COLUMNS + (JOURNAL_WHATIF_COLUMNS if has_whatif else []) + JOURNAL_NOTE_COLUMNS
    caption("Click a column header to sort; select a row to see that trade's fills and chart.")
    event = st.dataframe(shown[columns].style.format(JOURNAL_FORMATS, na_rep="-"), hide_index=True, width="stretch",
                         height=420, on_select="rerun", selection_mode="single-row", key="journal_trades_table")
    selected = event.selection.rows if event is not None and hasattr(event, "selection") else []
    st.download_button("Download trades (CSV)", shown[columns + ["Key"]].to_csv(index=False).encode("utf-8"),
                       file_name=f"round_trips_{pd.Timestamp(date.today()):%Y%m%d}.csv", mime="text/csv")
    if selected and selected[0] < len(shown):
        trip = shown.iloc[selected[0]]
        render_journal_trip(trip, fills, rules)
        render_journal_note(trip)

    render_journal_improvements(data, closed, fills, rules, bar_choice)


# ============================================================
# Portfolio tab: check a mix of funds with optional trend and volatility rules against buy & hold
# ============================================================

PORTFOLIO_TAB = "Portfolio"
PORTFOLIO_DEFAULT_PRESET = "Low drawdown (study): QQQ trend + risk parity"
PORTFOLIO_HISTORY = {"All": None, "20y": 20, "10y": 10, "5y": 5, "3y": 3}
PORTFOLIO_DEFAULTS = {"portfolio_cost": 0.1, "portfolio_history": "All", "portfolio_benchmark": "SPY",
                      "portfolio_account": 100_000, "portfolio_target_return": 10.0, "portfolio_target_dd": 10.0,
                      "portfolio_target_year_dd": 15.0}


def portfolio_version():
    return st.session_state.get("portfolio_version", 0)


def load_portfolio_preset(name=None):
    """Put a preset's holdings, rebalance and leverage into the settings."""

    name = name or st.session_state.get("portfolio_preset", PORTFOLIO_DEFAULT_PRESET)
    data = portfolio.PRESETS[name]
    st.session_state["portfolio_holdings"] = pd.DataFrame(portfolio.preset_rows(name), columns=portfolio.COLUMNS)
    st.session_state["portfolio_rebalance"] = data["rebalance"]
    st.session_state["portfolio_leverage"] = float(data.get("leverage", 1.0))
    st.session_state["portfolio_band"] = float(data.get("band", 0.0)) * 100
    st.session_state["portfolio_version"] = portfolio_version() + 1


def portfolio_spec_from_table(holdings):
    """A PortfolioSpec from the holdings table and the settings, and the rows left out or changed (and why)."""

    rows = [row for row in holdings.to_dict("records")]
    return portfolio.spec_from_rows(
        rows, rebalance=portfolio.REBALANCE_CHOICES[st.session_state.get("portfolio_rebalance", "Weekly (Friday)")],
        leverage=float(st.session_state.get("portfolio_leverage", 1.0)),
        cost=float(st.session_state.get("portfolio_cost", 0.1)) / 100,
        band=float(st.session_state.get("portfolio_band", 0.0)) / 100)


def render_portfolio_table():
    """The holdings editor; returns the table as it now stands."""

    # Tables saved before the column was renamed keep their values.
    holdings = st.session_state["portfolio_holdings"].rename(columns={"Vol target %": "Vola target %", "Weighting": "Sizing"}) \
        .reindex(columns=portfolio.COLUMNS)
    # Tables from before the Buy column: the pyramid was a sizing; a blank Buy means above trend line.
    for column in ("Sizing", "Buy"):
        holdings[column] = holdings[column].astype(object)
    was_pyramid = holdings["Sizing"].eq(portfolio.PYRAMID)
    holdings.loc[was_pyramid, "Buy"] = portfolio.PYRAMID
    holdings.loc[was_pyramid, "Sizing"] = "Fixed"
    holdings["Buy"] = holdings["Buy"].fillna(portfolio.BUY_TREND)
    st.markdown("**Holdings**")
    # In a form: typing in the table changes nothing until Update is pressed, so a half-typed row is not run.
    form = st.form("portfolio_holdings_form", border=False)
    edited = form.data_editor(
        holdings, hide_index=True, width="stretch", num_rows="dynamic",
        key=f"portfolio_holdings_{portfolio_version()}_table",
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker", required=True, pinned=True, help="Yahoo Finance symbol."),
            "Weight %": st.column_config.NumberColumn(
                "Weight %", min_value=0.0, max_value=300.0, format="%.1f",
                help="Share of the portfolio. Under 100% in total leaves the rest in cash; above 100% is borrowed."),
            "Note": st.column_config.TextColumn("Note"),
            "Sizing": st.column_config.SelectboxColumn(
                "Sizing", options=portfolio.SIZINGS, default="Fixed",
                help="How much of the portfolio the row gets, and so how much is bought or sold as it changes. "
                     "Fixed: the Weight % as typed. Inverse volatility: all "
                     "rows set to it form one group; their weights add up to the group's share, which is split by "
                     "1 / each one's volatility (63-day), so calmer assets get more (risk parity)."),
            "Buy": st.column_config.SelectboxColumn(
                "Buy", options=portfolio.BUY_OPTIONS, default=portfolio.BUY_TREND,
                help="Above trend line: the whole weight when the trend lines turn on (blank Trend lines = always "
                     "held). Pyramid (Livermore): a first part when they turn on, more each time the close is "
                     "another step above that day's close, never below it; set First buy %, Each add % and Add "
                     "every +% in this row (needs Trend lines)."),
            "Trend lines": st.column_config.TextColumn(
                "Trend lines",
                help="Moving averages in trading days, each owning a slice of the holding; a slice is held while "
                     "the close is above its line and sits in cash below it. '200' = all on or all off around the "
                     "200-day line. '20, 50, 100, 200' = 25% per line, so the position steps down as the shorter "
                     "trends turn first. '50:40, 200:60' = unequal slices. Blank = always held."),
            "First buy %": st.column_config.NumberColumn(
                "First buy %", min_value=5.0, max_value=100.0, format="%.0f",
                help="Pyramid rows: share of the Weight % bought when the trend turns on. Blank = 25."),
            "Each add %": st.column_config.NumberColumn(
                "Each add %", min_value=5.0, max_value=100.0, format="%.0f",
                help="Pyramid rows: share of the Weight % added at each step, until full. Blank = 25."),
            "Add every +%": st.column_config.NumberColumn(
                "Add every +%", min_value=0.5, max_value=50.0, format="%.1f",
                help="Pyramid rows: gain above the close on the day the trend turned on, for each add "
                     "(1st at +step, 2nd at +2 x step, ...). Never adds below it. Blank = 5."),
            "Vola target %": st.column_config.NumberColumn(
                "Vola target %", min_value=0.0, max_value=100.0, format="%.1f",
                help="Scale the holding so its recent volatility (20-day) is this much a year; the rest sits in cash. "
                     "0 = off. The Inverse volatility group shares one target: the first one given on its rows."),
            "Max exposure %": st.column_config.NumberColumn(
                "Max exposure %", min_value=0.0, max_value=300.0, format="%.0f",
                help="With a volatility target: the most of the Weight % it may hold (100 = no borrowing)."),
        })
    form.form_submit_button("Update", type="primary", key="portfolio_update_btn", width="stretch" if MOBILE else "content",
                            help="Apply the table's changes and run the portfolio again.")
    edited = pd.DataFrame(edited, columns=portfolio.COLUMNS).reset_index(drop=True)
    # A row switched to Pyramid shows the default steps, ready to change.
    on_pyramid = edited["Buy"].eq(portfolio.PYRAMID)
    for column, default in zip(portfolio.PYRAMID_COLUMNS, portfolio.PYRAMID_DEFAULTS):
        edited[column] = pd.to_numeric(edited[column], errors="coerce").astype(float)
        edited.loc[on_pyramid & edited[column].isna(), column] = default
    if not edited.equals(holdings.reset_index(drop=True)):
        st.session_state["portfolio_holdings"] = edited
        st.session_state["portfolio_version"] = portfolio_version() + 1
        st.rerun()
    total = pd.to_numeric(edited["Weight %"], errors="coerce").fillna(0).sum()
    note = "" if abs(total - 100) < 0.05 else (" The rest sits in cash." if total < 100 else " Above 100% is borrowed.")
    caption(f"Weights add up to {total:.1f}%.{note}")
    return edited


def portfolio_cash_returns(index):
    """Daily return of cash: the 3-month T-bill (FRED DTB3), or 0 with a note when FRED cannot be reached."""

    rates, error = load_fred("DTB3")
    if rates.empty:
        return pd.Series(0.0, index=index), "Cash earns 0% here: the T-bill rate could not be loaded from FRED."
    daily = rates.reindex(rates.index.union(index)).ffill().reindex(index) / 100 / portfolio.TRADING_DAYS
    return daily.fillna(0.0), ""


def run_portfolio(spec, closes, cash, start=None):
    prices, sources = portfolio.build_prices(closes, spec)
    returns, held, targets, begin = portfolio.simulate(prices, cash, spec, start=start)
    return SimpleNamespace(prices=prices, sources=sources, returns=returns, held=held, targets=targets, begin=begin)


def portfolio_stats_table(series_by_name, targets):
    rows = []
    for name, returns in series_by_name.items():
        row = portfolio.stats(returns)
        if not row:
            continue
        checks = portfolio.target_check(row, *targets)
        rows.append({"": name, "From": f"{row['From']:%b %Y}", "Return %/yr": row["Return %/yr"],
                     "Max drawdown %": row["Max drawdown %"], "Worst year's drawdown %": row["Worst year's drawdown %"],
                     "Worst year %": row["Worst year %"], "Volatility %/yr": row["Volatility %/yr"],
                     "Sharpe": row["Sharpe"],
                     **{f"{label} target": "✓" if ok else "✗" for label, ok in checks.items()}})
    return pd.DataFrame(rows)


PORTFOLIO_TABLE_FORMATS = {"Return %/yr": "{:+.1f}", "Max drawdown %": "{:.1f}", "Worst year's drawdown %": "{:.1f}",
                           "Worst year %": "{:+.1f}", "Volatility %/yr": "{:.1f}", "Sharpe": "{:.2f}"}


def portfolio_figure(returns, bench, bench_name, max_dd):
    equity = (1 + returns).cumprod() * 100
    bench_equity = (1 + bench).cumprod() * 100
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.06,
                        subplot_titles=("Growth of 100 (log scale)", "Drawdown from the high %"))
    fig.add_trace(go.Scatter(x=equity.index, y=equity, name="Portfolio", line=dict(color="#1f77b4", width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=bench_equity.index, y=bench_equity, name=bench_name,
                             line=dict(color="#7f7f7f", width=1.5)), 1, 1)
    fig.add_trace(go.Scatter(x=returns.index, y=portfolio.drawdown(returns) * 100, name="Portfolio drawdown",
                             line=dict(color="#1f77b4", width=1.5), fill="tozeroy", showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=bench.index, y=portfolio.drawdown(bench) * 100, name=f"{bench_name} drawdown",
                             line=dict(color="#7f7f7f", width=1), showlegend=False), 2, 1)
    fig.add_hline(y=-max_dd, line=dict(color="#d62728", dash="dash", width=1), row=2, col=1)
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_layout(height=560, hovermode="x unified", margin=dict(t=70 if MOBILE else 40, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0))
    return fig


def portfolio_trend_text(series, lines):
    """'Above 200-day (+3.2%)' for one line; 'Held 75%: above 50, 100, 200; below 20 (-1.2%)' for several."""

    if not lines:
        return ""
    gaps = {}
    for days, _ in lines:
        average = series.rolling(days).mean().iloc[-1] if len(series) >= days else np.nan
        gaps[days] = (series.iloc[-1] / average - 1) * 100 if pd.notna(average) else np.nan
    if len(lines) == 1:
        days = lines[0][0]
        gap = gaps[days]
        return "" if pd.isna(gap) else f"{'Above' if gap > 0 else 'Below'} {days}-day avg ({gap:+.1f}%)"
    held = sum(share for days, share in lines if gaps[days] > 0)
    above = [str(days) for days, _ in lines if gaps[days] > 0]
    below = [f"{days} ({gaps[days]:+.1f}%)" for days, _ in lines if not gaps[days] > 0]
    parts = ([f"above {', '.join(above)}"] if above else []) + ([f"below {', '.join(below)}"] if below else [])
    return f"Held {held * 100:.0f}%: " + "; ".join(parts)


def portfolio_weights_table(spec, result, closes, account):
    """What to hold from the next rebalance: target weights decided at the last close, next to what is held now."""

    last = result.returns.index[-1]
    target = result.targets.loc[last]
    held = result.held.iloc[-1]
    rows = []
    notes = {h.ticker: h.note for h in spec.holdings}
    for h in spec.holdings:
        if any(row["Ticker"] == h.ticker for row in rows):
            continue
        price = closes[h.ticker].dropna() if h.ticker in closes else pd.Series(dtype=float)
        price_now = float(price.iloc[-1]) if not price.empty else np.nan
        lines = next((x.trend_lines for x in spec.holdings if x.ticker == h.ticker and x.trend_lines), ())
        trend = portfolio_trend_text(result.prices[h.ticker].dropna(), lines)
        dollars = target[h.ticker] * account
        rows.append({"Ticker": h.ticker, "Note": notes.get(h.ticker, ""),
                     "Target %": target[h.ticker] * 100, "Held now %": held[h.ticker] * 100,
                     "Target $": dollars, "Shares": dollars / price_now if price_now > 0 else np.nan,
                     "Last close": price_now, "Trend": trend})
    gross = float(target.sum())
    rows.append({"Ticker": "Cash" if gross <= 1 else "Borrowed", "Note": "T-bills" if gross <= 1 else "margin",
                 "Target %": (1 - gross) * 100, "Held now %": (1 - float(held.sum())) * 100,
                 "Target $": (1 - gross) * account, "Shares": np.nan, "Last close": np.nan, "Trend": ""})
    table = pd.DataFrame(rows)
    for column in ["Target %", "Held now %", "Target $", "Shares", "Last close"]:
        table[column] = pd.to_numeric(table[column], errors="coerce").astype(float)
    return table


def render_portfolio():
    """Portfolio tab: build a mix, see its history against buy & hold and what to hold at the next rebalance."""

    if "portfolio_holdings" not in st.session_state:
        st.session_state.setdefault("portfolio_preset", PORTFOLIO_DEFAULT_PRESET)
        load_portfolio_preset()
    for key, value in PORTFOLIO_DEFAULTS.items():
        st.session_state.setdefault(key, value)
    with settings_panel("Portfolio"):
        st.selectbox("Start from", list(portfolio.PRESETS), key="portfolio_preset", on_change=load_portfolio_preset,
                     help="Loads a preset into the tables below; then change anything.")
        st.selectbox("Rebalance", list(portfolio.REBALANCE_CHOICES), key="portfolio_rebalance",
                     help="Weights are decided at a close and traded at the close of the next rebalance day (the "
                          "last trading day of the week, month, quarter or year). In between, holdings drift.")
        st.slider("Leverage", 1.0, 2.0, step=0.05, key="portfolio_leverage",
                  help="Every weight times this. Borrowing costs the T-bill rate + 0.5% a year.")
        st.number_input("Trading cost % of each trade", 0.0, 1.0, step=0.05, key="portfolio_cost")
        st.number_input("Skip a rebalance when no weight is this far off (points)", 0.0, 10.0, step=0.5,
                        key="portfolio_band",
                        help="0 = always trade back to the targets on rebalance days. 2 trades only when some "
                             "holding is more than 2 points away from its target.")
        st.select_slider("History", list(PORTFOLIO_HISTORY), key="portfolio_history")
        st.text_input("Compare with (buy & hold)", key="portfolio_benchmark")
        st.number_input("Account size ($)", 0, 100_000_000, step=10_000, key="portfolio_account")
    with settings_panel("Targets", expanded=False):
        min_return = st.number_input("Return above (%/yr)", -50.0, 100.0, step=0.5, key="portfolio_target_return")
        max_dd = st.number_input("Max drawdown under (%)", 1.0, 100.0, step=0.5, key="portfolio_target_dd")
        max_year_dd = st.number_input("Every year's drawdown under (%)", 1.0, 100.0, step=0.5,
                                      key="portfolio_target_year_dd")

    caption("Build a mix of funds or stocks, with optional trend lines and a volatility rule per holding, and see "
               "how it would have done against buy & hold. Prices include dividends; cash earns the 3-month T-bill; costs are included. Past results, not a forecast or a recommendation.")
    holdings = render_portfolio_table()
    spec, skipped = portfolio_spec_from_table(holdings)
    if skipped:
        caption("Left out: " + ", ".join(skipped) + ".")
    if not spec.holdings:
        st.info("Add at least one ticker with a weight.")
        return
    bench_name = (st.session_state.get("portfolio_benchmark") or "SPY").strip().upper() or "SPY"
    symbols = tuple(sorted(set(spec.all_symbols()) | {bench_name}))
    with st.spinner("Loading prices..."):
        closes = load_asset_closes(symbols)
    if closes.empty:
        st.warning("No prices were returned. Yahoo Finance may be rate-limiting; try again in a few minutes.")
        return
    missing = [t for t in spec.tickers() if t not in closes or closes[t].dropna().empty]
    if missing:
        st.warning(f"No prices for {', '.join(missing)}. Check the ticker (Yahoo Finance symbol).")
        return
    closes = closes.dropna(how="all")
    cash, cash_note = portfolio_cash_returns(closes.index)
    years = PORTFOLIO_HISTORY[st.session_state.get("portfolio_history", "All")]
    start = closes.index[-1] - pd.DateOffset(years=years) if years else None
    result = run_portfolio(spec, closes, cash, start=start)
    if result.returns.empty:
        st.info("Not enough history for these tickers and rules yet.")
        return
    returns = result.returns
    bench = (portfolio.buy_and_hold(closes[bench_name], returns.index)
             if bench_name in closes and closes[bench_name].dropna().size else pd.Series(0.0, index=returns.index))
    targets = (float(min_return), float(max_dd), float(max_year_dd))

    sources = result.sources.set_index("Ticker")
    limiter = sources["With stand-ins from"].idxmax()
    caption(f"From {result.begin:%d %b %Y} (the first day every ticker has a price, {limiter} being the latest, "
               f"plus the rules' look-back) to {returns.index[-1]:%d %b %Y}. {cash_note}")

    st.subheader("Result")
    periods = {"Portfolio": returns, f"{bench_name} buy & hold": bench}
    for span in (10, 5):
        cut = returns.index[-1] - pd.DateOffset(years=span)
        if returns.index[0] < cut - pd.Timedelta(days=180):
            periods[f"Portfolio, last {span}y"] = returns.loc[cut:]
            periods[f"{bench_name}, last {span}y"] = bench.loc[cut:]
    table = portfolio_stats_table(periods, targets)
    st.dataframe(table.style.format(PORTFOLIO_TABLE_FORMATS, na_rep="-"), hide_index=True, width="stretch",
                 column_config={"": st.column_config.TextColumn("", pinned=True)})
    caption(f"Targets: return above {min_return:g}% a year, worst fall under {max_dd:g}%, and no calendar year "
               f"with a fall over {max_year_dd:g}% (counted from the year's start or a later high).")
    show_chart(portfolio_figure(returns, bench, bench_name, max_dd), width="stretch")

    st.subheader("Calendar years")
    years_table = portfolio.yearly(returns).join(portfolio.yearly(bench), rsuffix=" bench")
    years_table.columns = ["Return %", "Worst fall in the year %", f"{bench_name} return %", f"{bench_name} worst fall %"]
    years_table.index.name = "Year"
    years_table = years_table.reset_index()
    years_table["Year"] = years_table["Year"].astype(str)
    st.dataframe(years_table.style.format({c: "{:+.1f}" for c in years_table.columns if c != "Year"}),
                 hide_index=True, width="stretch", height=35 * (len(years_table) + 1) + 3, column_config={"Year": st.column_config.TextColumn("Year", pinned=True)})

    st.subheader("What to hold")
    next_day = portfolio.next_rebalance_day(returns.index[-1], spec.rebalance)
    account = float(st.session_state.get("portfolio_account") or 0)
    weights = portfolio_weights_table(spec, result, closes, account)
    caption(f"Targets from the close of {returns.index[-1]:%a %d %b %Y}, to trade at the close of the next "
               f"rebalance day ({next_day:%a %d %b %Y}"
               f"{'' if spec.band == 0 else f', if any holding is more than {spec.band * 100:g} points off'}). "
               "Held now = the weights after drifting since the last rebalance.")
    st.dataframe(weights.style.format({"Target %": "{:.1f}", "Held now %": "{:.1f}", "Target $": "{:,.0f}",
                                       "Shares": "{:,.1f}", "Last close": "{:,.2f}"}, na_rep="-"),
                 hide_index=True, width="stretch", column_config={"Ticker": st.column_config.TextColumn("Ticker", pinned=True)})

    render_portfolio_robustness(spec, result, bench, bench_name, cash, targets)
    render_portfolio_tuning(spec, result, closes, cash, targets, start)

    with st.expander("Where each ticker's history comes from"):
        shown = result.sources.copy()
        for column in ["Own prices from", "With stand-ins from"]:
            shown[column] = pd.to_datetime(shown[column]).dt.strftime("%d %b %Y")
        st.dataframe(shown, hide_index=True, width="stretch")
        caption("A stand-in lends its daily returns for the years before the ticker existed; it is not the same "
                   "fund, so those years are an estimate. Built in: "
                   + "; ".join(f"{k} <- {', '.join(v)}" for k, v in portfolio.STAND_INS.items())
                   + ". SPYM was called SPLG until 2025; Yahoo keeps its history under SPYM.")

    with st.expander("All presets compared"):
        if st.toggle("Run every preset", key="portfolio_compare_btn"):
            render_portfolio_presets(cash, targets, start)


def render_portfolio_robustness(spec, result, bench, bench_name, cash, targets):
    """Tests that ask whether the result is luck or fitting: Monte Carlo histories, nearby settings, two halves."""

    st.subheader("Robustness checks")
    caption("A backtest is one history and one set of settings. These checks ask how much of the result could be "
               "luck of the order of events or of the exact settings chosen.")
    returns = result.returns
    min_return, max_dd, max_year_dd = targets
    summaries = {}
    for name, series in (("Portfolio", returns), (f"{bench_name} buy & hold", bench)):
        summaries[name] = portfolio.monte_carlo_summary(portfolio.monte_carlo(series), *targets)
    if all(summaries.values()):
        st.markdown("**Monte Carlo: 500 reshuffled histories**")
        table = pd.DataFrame(summaries).T
        shown = pd.DataFrame({
            "Return %/yr (median)": table["Return %/yr, median"],
            "Return %/yr (bad 5%)": table["Return %/yr, bad 5%"],
            "Max drawdown % (median)": table["Max drawdown %, median"],
            "Max drawdown % (bad 5%)": table["Max drawdown %, bad 5%"],
            "Worst year's drawdown % (median)": table["Worst year's drawdown %, median"],
            "Worst year's drawdown % (bad 5%)": table["Worst year's drawdown %, bad 5%"],
            "Return target met % of paths": table["Return target met %"],
            "Max drawdown target met % of paths": table["Max drawdown target met %"],
            "Yearly drawdown target met % of paths": table["Yearly drawdown target met %"],
            "All three met % of paths": table["All three met %"],
        }).reset_index(names="")
        st.dataframe(shown.style.format({c: "{:+.1f}" if "Return" in c and "met" not in c else "{:.1f}"
                                         if "met" not in c else "{:.0f}" for c in shown.columns if c}),
                     hide_index=True, width="stretch", column_config={"": st.column_config.TextColumn("", pinned=True)})
        real = portfolio.stats(returns)
        caption(
            f"Each path is the same days cut into 1-month pieces and put back in a random order, so calm and wild "
            f"spells land differently. Bad 5% = the 25th worst of 500. The real history had a worst fall of "
            f"{real['Max drawdown %']:.1f}%; half the reshuffled ones fell more than "
            f"{-summaries['Portfolio']['Max drawdown %, median']:.1f}%. Plan for the bad-5% numbers, not the backtest's.")

    rows = {"As set": returns}
    for label, variant in portfolio.nearby_specs(spec):
        rows[label] = portfolio.simulate(result.prices, cash, variant, start=returns.index[0])[0]
    # Trades that did not happen: 10% of rebalance days missed at random, 20 tries.
    missed = [portfolio.simulate(result.prices, cash, spec, start=returns.index[0], skip_share=0.1, seed=seed)[0]
              for seed in range(20)]
    missed_stats = [portfolio.stats(r) for r in missed]
    by_return = np.argsort([row["Return %/yr"] for row in missed_stats])
    rows["10% of trades missed (typical)"] = missed[by_return[len(by_return) // 2]]
    rows["10% of trades missed (worst)"] = missed[int(np.argmin([row["Max drawdown %"]
                                                                                for row in missed_stats]))]
    middle = returns.index[len(returns) // 2]
    rows[f"First half (to {middle:%b %Y})"] = returns.loc[:middle]
    rows[f"Second half (from {middle:%b %Y})"] = returns.loc[middle:]
    st.markdown("**Nearby settings and the two halves**")
    nearby = portfolio_stats_table(rows, targets).drop(columns=["From"], errors="ignore")
    st.dataframe(nearby.style.format(PORTFOLIO_TABLE_FORMATS, na_rep="-"), hide_index=True, width="stretch",
                 height=35 * (len(nearby) + 1) + 3,
                 column_config={"": st.column_config.TextColumn("", pinned=True)})
    caption("Trades missed: 10% of rebalance days skipped at random, 20 tries; the typical and the worst-falling "
               "try are shown. If small changes to the rules or a slower or faster rebalance change the result a lot, the settings "
               "were probably fitted to the past. The two halves should both look acceptable; a result that comes "
               "from one half only is weaker.")


def portfolio_signature(spec, start):
    return json.dumps([dataclasses.asdict(h) for h in spec.holdings] + [
        {k: dataclasses.asdict(v) for k, v in spec.sleeves.items()}, spec.rebalance, spec.leverage, spec.cost,
        spec.band, str(start)], default=str)


def render_portfolio_tuning(spec, result, closes, cash, targets, start):
    """Optimization with a forward check, walk-forward and the swap test: the slower checks, run on request."""

    st.subheader("Tuning, walk-forward and other funds")
    caption(
        "Optimization: tries every mix of trend lines 0.5-2x as long, volatility targets 0.5-1.5x and a daily, "
        "weekly or monthly rebalance (only the rules this portfolio uses). Walk-forward: each year it picks the best "
        "of those using only the years before, then trades that year with it. Other funds: the same rules with one "
        "holding swapped for a similar fund, over the years that fund has prices.")
    columns = st.columns(2)
    objective = columns[0].selectbox("Score", list(portfolio.OBJECTIVES), key="portfolio_tune_objective")
    st.session_state.setdefault("portfolio_tune_share", 70)
    tune_share = columns[1].slider("Tuning part of the history (%)", 50, 90, step=5, key="portfolio_tune_share")
    swap_key = f"portfolio_swaps_{portfolio_version()}"
    st.session_state.setdefault(swap_key, portfolio.swap_suggestions(spec))
    swaps_text = st.text_input("Swaps to test (old>new, comma-separated)", key=swap_key,
                               help="Similar funds filled in from a short built-in list; edit freely.")
    key = json.dumps([portfolio_signature(spec, start), objective, tune_share, swaps_text])
    if st.button("Run tuning, walk-forward and swaps", key="portfolio_tune_btn"):
        returns = result.returns
        with st.spinner("Running every setting..."):
            grid = portfolio.grid_returns(result.prices, cash, spec, start=returns.index[0])
            tune_end = returns.index[int(len(returns) * tune_share / 100)]
            table = portfolio.tune_and_forward(grid, spec, tune_end, objective)
            walked, picks = portfolio.walk_forward(grid, objective)
        swaps = portfolio.parse_swaps(swaps_text)
        swap_rows = {}
        if swaps:
            with st.spinner("Loading the other funds..."):
                extra = load_asset_closes(tuple(sorted({new for _, new in swaps})))
            prices = closes.join(extra[[c for c in extra.columns if c not in closes.columns]], how="outer") \
                if not extra.empty else closes
            day_cash = cash.reindex(prices.index).ffill().fillna(0)
            for old, new in swaps:
                if old not in spec.tickers() or new not in prices or prices[new].dropna().empty:
                    continue
                swapped = portfolio.swapped_spec(spec, old, new)
                swapped_returns = run_portfolio(swapped, prices, day_cash, start=start).returns
                if swapped_returns.empty:
                    continue
                same = run_portfolio(spec, prices, day_cash, start=swapped_returns.index[0]).returns
                swap_rows[f"{old} > {new}"] = swapped_returns
                swap_rows[f"As set, same years as {old} > {new}"] = same
        st.session_state["portfolio_tuning_result"] = {
            "key": key, "table": table, "tune_end": tune_end, "walked": walked, "picks": picks,
            "as_set": returns, "swaps": swap_rows}
    stored = st.session_state.get("portfolio_tuning_result")
    if not stored or stored["key"] != key:
        return

    table = stored["table"]
    if not table.empty:
        st.markdown(f"**Optimization: tuned to {stored['tune_end']:%d %b %Y}, checked after it**")
        top = pd.concat([table.head(5), table[table["As set"] & (table.index >= 5)]])
        shown = top.drop(columns=["As set"]).assign(**{"": np.where(top["As set"], "As set", "")})
        shown = shown[[""] + [c for c in shown.columns if c != ""]]
        st.dataframe(shown.style.format({c: "{:.2f}" for c in ["Tuning score", "Forward score"]}
                                        | {c: "{:+.1f}" for c in shown.columns if "%" in c}
                                        | {c: "{:g}" for c in ["Trend lines x", "Vola target x", "Tuning rank",
                                                                "Forward rank"]}),
                     hide_index=True, width="stretch")
        correlation = table["Tuning score"].rank().corr(table["Forward score"].rank())
        best_forward_rank = int(table["Forward rank"].iloc[0])
        caption(
            f"{len(table)} settings. The best on the tuning part ranked {best_forward_rank} of {len(table)} after it; "
            f"tuning rank vs forward rank correlation {correlation:+.2f} (near 0 or below: the tuning picked noise, "
            "so the article's curve-fitting warning applies and a reasonable round setting is as good as the best).")
    walked, picks = stored["walked"], stored["picks"]
    if not walked.empty:
        st.markdown("**Walk-forward: settings re-chosen each year from earlier years only**")
        as_set = stored["as_set"].loc[walked.index[0]:]
        st.dataframe(portfolio_stats_table({"Walk-forward": walked, "As set, same years": as_set}, targets)
                     .style.format(PORTFOLIO_TABLE_FORMATS, na_rep="-"), hide_index=True, width="stretch",
                     column_config={"": st.column_config.TextColumn("", pinned=True)})
        with st.expander("Settings picked each year"):
            st.dataframe(picks.style.format({"Return %": "{:+.1f}", "Trend lines x": "{:g}", "Vola target x": "{:g}"}),
                         hide_index=True, width="stretch")
        caption("If re-choosing each year does no better than keeping the settings as set, tuning adds nothing "
                   "you can use in real time.")
    if stored["swaps"]:
        st.markdown("**Other funds: one holding swapped for a similar fund**")
        swap_table = portfolio_stats_table(stored["swaps"], targets)
        st.dataframe(swap_table.style.format(PORTFOLIO_TABLE_FORMATS, na_rep="-"), height=35 * (len(swap_table) + 1) + 3,
                     hide_index=True, width="stretch", column_config={"": st.column_config.TextColumn("", pinned=True)})
        caption("Each swap is next to the portfolio as set over the same years. Rules that only work on the exact "
                   "funds chosen are more likely fitted to them.")


def render_portfolio_presets(cash, targets, start):
    specs = {name: portfolio.preset_spec(name) for name in portfolio.PRESETS}
    symbols = tuple(sorted({s for spec in specs.values() for s in spec.all_symbols()} | {"SPY"}))
    closes = load_asset_closes(symbols).dropna(how="all")
    if closes.empty:
        st.warning("No prices were returned.")
        return
    cash = cash.reindex(closes.index).ffill().fillna(0)
    rows = {}
    for name, spec in specs.items():
        returns = run_portfolio(spec, closes, cash, start=start).returns
        if not returns.empty:
            rows[name] = returns
            rows[f"SPY, same years as {name}"] = portfolio.buy_and_hold(closes["SPY"], returns.index)
    st.dataframe(portfolio_stats_table(rows, targets).style.format(PORTFOLIO_TABLE_FORMATS, na_rep="-"),
                 hide_index=True, width="stretch", column_config={"": st.column_config.TextColumn("", pinned=True)})
    caption("Each preset over its own history with its own rebalance and leverage, next to SPY over the same days.")


# ============================================================
# Saved settings
# ============================================================

# The settings are kept in a private GitHub repository when the app's Secrets have [settings_github] (the same
# settings on every device; analysis/cloud_settings.py), and always in the browser (localStorage) as well, so they
# come back after the app reboots: see analysis/settings_store.py. The hidden component below stores this run's
# settings in the browser and, on a session's first run, hands back what it stored last time.
_settings_component = components.declare_component("settings_store", path=str(settings_store.FRONTEND_DIR))


def settings_cloud():
    """The GitHub settings store, or None when the app's Secrets do not set one up (kept for the session)."""

    state = st.session_state
    if "_settings_cloud" not in state:
        try:
            state["_settings_cloud"] = CloudSettings.from_secrets(st.secrets)
        except Exception as error:
            logging.getLogger(__name__).warning("Settings store in GitHub not usable: %s", error)
            state["_settings_cloud"] = None
    return state["_settings_cloud"]


def utc_timestamp(value):
    stamp = pd.to_datetime(value or None, errors="coerce", utc=True)
    return None if pd.isna(stamp) else stamp


def restore_saved_settings(text, source, saved_at=None):
    """Put saved settings back into Session State (before any setting box is drawn)."""

    state = st.session_state
    saved = settings_store.unpack(text)
    for key, value in saved.items():
        state[key] = value
    state["_settings_loaded"] = True
    state["_settings_restored"] = len(saved)
    state["_settings_source"] = source
    state["_settings_sent"] = text or None
    state["_settings_saved_at"] = utc_timestamp(saved_at)


def save_settings_to_cloud(text):
    """Store the settings in the cloud; failures are shown in the Saved settings box, not raised."""

    store = settings_cloud()
    if store is None:
        return
    try:
        saved_at = store.save(text)
        st.session_state["_settings_cloud_error"] = ""
        days = st.session_state.get("_settings_cloud_days")
        if days is not None and store.last_commit:  # today's entry is now this save
            today = f"{saved_at:%Y-%m-%d}"
            st.session_state["_settings_cloud_days"] = [(today, store.last_commit)] + [
                (day, commit) for day, commit in days if day != today]
    except Exception as error:
        st.session_state["_settings_cloud_error"] = f"{type(error).__name__}: {error}"


def sync_saved_settings():
    """Hand this run's settings to the browser (and the cloud) to keep; keep what the browser hands back."""

    state = st.session_state
    save = None
    if state.get("_settings_loaded"):
        save = settings_store.pack(settings_store.settings_snapshot(state))
        if save != state.get("_settings_sent"):
            state["_settings_sent"] = save
            state["_settings_saved_at"] = pd.Timestamp.now(tz="UTC")
            save_settings_to_cloud(save)
    with st.container(key="settings_store_box"):
        st.html("<style>.st-key-settings_store_box {display: none}</style>")
        stored = _settings_component(save=save, clear=state.get("_settings_clear"), key="settings_store",
                                     default=None)
    if isinstance(stored, dict) and "_settings_browser" not in state:
        state["_settings_browser"] = stored
        state["_settings_available"] = bool(stored.get("available", True))


def skip_saved_settings():
    st.session_state["_settings_loaded"] = True
    st.session_state["_settings_restored"] = 0


def clear_settings_state():
    state = st.session_state
    for key in [key for key in list(state.keys()) if settings_store.is_setting_key(key)]:
        del state[key]
    # The industry list also has its own older cookie; write the defaults there too.
    state["industry_indexes"], state["industry_added"] = list(DEFAULT_INDUSTRIES), {}


def reset_saved_settings():
    """Every setting back to its default, here, in the browser and (on the next save) in the cloud."""

    state = st.session_state
    clear_settings_state()
    state["_settings_clear"] = str(time.time())
    state["_settings_sent"] = None
    state["_settings_restored"] = 0


def load_daily_settings():
    """Replace the settings with the copy saved in the cloud on the chosen day."""

    state = st.session_state
    day = state.get("settings_day_pick")
    store = settings_cloud()
    commit = dict(state.get("_settings_cloud_days") or []).get(day)
    if store is None or not commit:
        return
    try:
        text, saved_at = store.load_daily(commit)
    except Exception as error:
        state["_settings_cloud_error"] = f"{type(error).__name__}: {error}"
        return
    if not text:
        return
    clear_settings_state()
    restore_saved_settings(text, f"your GitHub copy of {day}", saved_at)
    state["_settings_sent"] = None  # saved as the latest copy on the next run


def wait_for_saved_settings():
    """Put the saved settings back before anything is drawn: from the cloud when it is set up, else the browser.

    The browser normally answers in a fraction of a second; until it does, the app holds.
    """

    state = st.session_state
    if state.get("_settings_loaded"):
        return
    store = settings_cloud()
    if store is not None and not state.get("_settings_cloud_tried"):
        state["_settings_cloud_tried"] = True
        try:
            with st.spinner("Loading your saved settings..."):
                text, saved_at = store.load()
            if text:
                restore_saved_settings(text, "your GitHub repository", saved_at)
                return
        except Exception as error:
            state["_settings_cloud_error"] = f"{type(error).__name__}: {error}"
    stored = state.get("_settings_browser")
    if stored is not None:
        restore_saved_settings(stored.get("text"), "this browser", stored.get("saved_at"))
        return
    st.info("Loading your saved settings...")
    st.button("Start without saved settings", key="settings_skip_btn", on_click=skip_saved_settings,
              help="Use the defaults this time. Your saved settings are kept until you change something.")
    st.stop()


def local_time(stamp):
    try:
        return stamp.tz_convert(st.context.timezone or "UTC").strftime("%Y-%m-%d %H:%M")
    except Exception:
        return stamp.strftime("%Y-%m-%d %H:%M UTC")


# ============================================================
# Trend Lab: BOCPD next to SMA and EMA
# ============================================================

TREND_MODEL = "Trend (daily returns)"
RANGE_MODEL = "Ranges (price level)"
TREND_LAB_DEFAULTS = {
    "lab_ticker": "SPY", "lab_from": date(2000, 1, 1), "lab_check": "Monthly", "lab_cost": 0.1, "lab_cash": True,
    "lab_model": TREND_MODEL,
    "lab_lam": 1000, "lab_a0": 3.0, "lab_k0": 1.0, "lab_span": 252, "lab_max_run": 1500, "lab_enter": 0.5,
    "lab_leave": 0.5, "lab_jump": 20, "lab_view": "All",
    "lab_r_lam": 60, "lab_r_spread": 5.0, "lab_r_k0": 0.05, "lab_r_a0": 2.0, "lab_r_vol_span": 60,
    "lab_r_max_run": 300, "lab_r_jump": 5, "lab_r_view": "1y",
    "lab_sma_fast": 50, "lab_sma_slow": 200, "lab_ema_fast": 50, "lab_ema_slow": 200,
}
LAB_COLORS = {"BOCPD": "#d62728", "SMA": "#1f77b4", "EMA": "#2ca02c", "Buy & hold": "#7f7f7f"}
LAB_SWEEPS = {
    TREND_MODEL: {
        "Expected days between changes (λ)": ("lab_lam", [20, 50, 100, 250, 500, 1000, 2500, 5000]),
        "Prior variance weight (a0)": ("lab_a0", [1.0, 2.0, 3.0, 5.0, 10.0, 20.0]),
        "Prior days at zero mean (k0)": ("lab_k0", [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0]),
        "Prior variance span (days)": ("lab_span", [21, 63, 126, 252, 504, 1008]),
        "Get in at P(up) ≥": ("lab_enter", [0.5, 0.55, 0.6, 0.65, 0.7, 0.8]),
        "Get out at P(up) <": ("lab_leave", [0.2, 0.3, 0.4, 0.45, 0.5]),
        "Check signals": ("lab_check", list(trend_lab.CHECK_CHOICES)),
    },
    RANGE_MODEL: {
        "Expected days between changes (λ)": ("lab_r_lam", [10, 20, 40, 60, 120, 250, 500]),
        "Prior spread (x daily variance)": ("lab_r_spread", [1.0, 2.0, 5.0, 10.0, 20.0, 50.0]),
        "Prior days at the start price (k0)": ("lab_r_k0", [0.01, 0.05, 0.2, 1.0, 5.0]),
        "New range after a start jump of (days)": ("lab_r_jump", [1, 3, 5, 10, 20]),
        "Check signals": ("lab_check", list(trend_lab.CHECK_CHOICES)),
    },
}
LAB_MA_SWEEP = [20, 50, 100, 150, 200, 250, 300]
LAB_VIEWS = {"6m": 0.5, "1y": 1, "2y": 2, "5y": 5, "10y": 10, "All": None}


@st.cache_data(ttl=21600, show_spinner=False, max_entries=64)
def lab_trend_run(close, lam, a0, k0, span, max_run, jump, keep_from):
    return trend_lab.bocpd_trend(close.pct_change(fill_method=None), lam, a0, k0, span, max_run, jump,
                                 keep_from=keep_from, heat_max_run=max_run)


@st.cache_data(ttl=21600, show_spinner=False, max_entries=64)
def lab_range_run(close, lam, spread, k0, a0, vol_span, max_run, jump, keep_from):
    return trend_lab.bocpd_ranges(close, lam, spread, k0, a0, vol_span, max_run, jump, keep_from=keep_from,
                                  heat_max_run=max_run)


def lab_settings():
    """Current Trend Lab settings as a plain dict (session values, defaults where unset)."""

    return {key: st.session_state.get(key, value) for key, value in TREND_LAB_DEFAULTS.items()}


def lab_heat_from(close, s, start):
    """First day of the run-length heat map: where the chart opens, so a short view gets one column a day."""

    years = LAB_VIEWS.get(s["lab_view"] if s["lab_model"] == TREND_MODEL else s["lab_r_view"])
    if years is None:
        return start
    return max(start, close.index[-1] - pd.DateOffset(months=int(years * 12)))


def lab_bocpd(close, s, keep_from):
    """(BOCPD run, held series) for settings ``s``; ``keep_from`` = first day of the heat map."""

    check = trend_lab.CHECK_CHOICES[s["lab_check"]]
    if s["lab_model"] == TREND_MODEL:
        run = lab_trend_run(close, int(s["lab_lam"]), float(s["lab_a0"]), float(s["lab_k0"]), int(s["lab_span"]),
                            int(s["lab_max_run"]), int(s["lab_jump"]), keep_from)
        held = trend_lab.hold_with_bands(run.daily["p_up"], float(s["lab_enter"]),
                                         min(float(s["lab_leave"]), float(s["lab_enter"])), check)
    else:
        run = lab_range_run(close, int(s["lab_r_lam"]), float(s["lab_r_spread"]), float(s["lab_r_k0"]),
                            float(s["lab_r_a0"]), int(s["lab_r_vol_span"]), int(s["lab_r_max_run"]),
                            int(s["lab_r_jump"]), keep_from)
        held = trend_lab.range_breakout_signal(close, run.daily, check)
    return run, held


def lab_averages(close, s):
    check = trend_lab.CHECK_CHOICES[s["lab_check"]]
    return {kind: trend_lab.average_signal(close, int(s[f"lab_{kind.lower()}_fast"]),
                                           int(s[f"lab_{kind.lower()}_slow"]), kind, check)
            for kind in ("SMA", "EMA")}


def lab_ma_name(s, kind):
    fast, slow = int(s[f"lab_{kind.lower()}_fast"]), int(s[f"lab_{kind.lower()}_slow"])
    return f"{kind} close > {slow}" if fast <= 1 else f"{kind} {fast} > {slow}"


def lab_results(close, helds, cash, start, cost):
    """{name: (returns, held)} from ``start``, for every method."""

    out = {}
    for name, held in helds.items():
        returns = trend_lab.strategy_returns(close, held.fillna(0.0), cost, cash).loc[start:]
        if len(returns):
            returns.iloc[0] = 0.0
        out[name] = (returns, held.reindex(returns.index).fillna(0.0))
    return out


def lab_stats_table(results):
    rows = []
    for name, (returns, held) in results.items():
        row = trend_lab.summary(returns, held)
        if row:
            rows.append({"Method": name, **row, "Held now": "In" if held.iloc[-1] > 0 else "Out"})
    return pd.DataFrame(rows)


LAB_TABLE_FORMATS = {"Return %/yr": "{:.1f}", "Max drawdown %": "{:.1f}", "Return / max drawdown": "{:.2f}",
                     "Sharpe": "{:.2f}", "Time held %": "{:.0f}", "Switches/yr": "{:.1f}", "Growth of 100": "{:,.0f}"}


def lab_settings_panels():
    for key, value in TREND_LAB_DEFAULTS.items():
        st.session_state.setdefault(key, value)
    with settings_panel("Trend Lab"):
        st.text_input("Ticker", key="lab_ticker", help="Yahoo Finance symbol. Prices include dividends.")
        st.date_input("Test from", key="lab_from", min_value=date(1950, 1, 1),
                      help="The methods use all the history before this date to warm up; results start here.")
        st.selectbox("Check signals", list(trend_lab.CHECK_CHOICES), key="lab_check",
                     help="Every method is read only at this close (last trading day of the week or month) and "
                          "traded at the next close. In the study, BOCPD read daily whipsawed; read monthly it helped.")
        st.number_input("Trading cost % of each switch", 0.0, 1.0, step=0.05, key="lab_cost")
        st.toggle("Cash earns the T-bill rate", key="lab_cash")
    with settings_panel("BOCPD"):
        st.radio("Model", [TREND_MODEL, RANGE_MODEL], key="lab_model",
                 help="Trend: is the average daily return since the last change above 0? Ranges: price holding "
                      "around a level; buy a close above the last range's high, sell a close below its low.")
        if st.session_state["lab_model"] == TREND_MODEL:
            slider_with_input("Expected days between changes (λ)", 10, 5000, TREND_LAB_DEFAULTS["lab_lam"], step=10,
                              key="lab_lam", help="Hazard = 1/λ, the chance of a change on any day. Higher = "
                                                  "fewer, later changes; 1000 was picked on the S&P 1955-99.")
            slider_with_input("Prior variance weight (a0)", 0.5, 30.0, TREND_LAB_DEFAULTS["lab_a0"], step=0.5,
                              key="lab_a0", help="How many half-days of evidence the starting variance guess is "
                                                 "worth. Higher = a new run trusts the long-run volatility longer.")
            slider_with_input("Prior days at zero mean (k0)", 0.1, 50.0, TREND_LAB_DEFAULTS["lab_k0"], step=0.1,
                              key="lab_k0", help="Each new run starts as if it had seen k0 days of 0% return. "
                                                 "Higher = slower to call a new up or down trend.")
            slider_with_input("Prior variance span (days)", 10, 1000, TREND_LAB_DEFAULTS["lab_span"], step=1,
                              key="lab_span", help="EWMA span of squared returns that sets each new run's starting "
                                                   "variance (known up to the day before).")
            slider_with_input("Longest run kept (days)", 100, 3000, TREND_LAB_DEFAULTS["lab_max_run"], step=50,
                              key="lab_max_run", help="Run lengths past this are folded into the last one.")
            slider_with_input("Get in at P(up) ≥", 0.5, 0.95, TREND_LAB_DEFAULTS["lab_enter"], step=0.01,
                              key="lab_enter")
            slider_with_input("Get out at P(up) <", 0.05, 0.5, TREND_LAB_DEFAULTS["lab_leave"], step=0.01,
                              key="lab_leave", help="Below the get-in level, the gap is a band that cuts whipsaws.")
            slider_with_input("Change mark after a start jump of (days)", 1, 120, TREND_LAB_DEFAULTS["lab_jump"],
                              key="lab_jump", help="Only for the change marks on the chart: a mark when the most "
                                                   "likely start of the current run moves this many days later.")
            st.select_slider("Chart opens on the last", list(LAB_VIEWS), key="lab_view",
                             help="Zoom out or in on the chart itself too; this is where it opens.")
        else:
            slider_with_input("Expected days between changes (λ)", 5, 1000, TREND_LAB_DEFAULTS["lab_r_lam"], step=5,
                              key="lab_r_lam", help="Hazard = 1/λ. In the study 60 and 250 gave similar ranges.")
            slider_with_input("Prior spread (x daily variance)", 0.5, 100.0, TREND_LAB_DEFAULTS["lab_r_spread"],
                              step=0.5, key="lab_r_spread",
                              help="A new range's expected spread around its level, in multiples of the 60-day "
                                   "EWMA daily variance. Higher = wider ranges that last longer.")
            slider_with_input("Prior days at the start price (k0)", 0.01, 10.0, TREND_LAB_DEFAULTS["lab_r_k0"],
                              step=0.01, key="lab_r_k0",
                              help="How firmly a new range's level is tied to the price it starts at.")
            slider_with_input("Prior variance weight (a0)", 0.5, 20.0, TREND_LAB_DEFAULTS["lab_r_a0"], step=0.5,
                              key="lab_r_a0")
            slider_with_input("Volatility span (days)", 10, 250, TREND_LAB_DEFAULTS["lab_r_vol_span"], step=5,
                              key="lab_r_vol_span")
            slider_with_input("Longest range kept (days)", 50, 1500, TREND_LAB_DEFAULTS["lab_r_max_run"], step=10,
                              key="lab_r_max_run")
            slider_with_input("New range after a start jump of (days)", 1, 60, TREND_LAB_DEFAULTS["lab_r_jump"],
                              key="lab_r_jump", help="A new range counts only when the most likely start of the "
                                                     "current range moves more than this many days later.")
            st.select_slider("Chart opens on the last", list(LAB_VIEWS), key="lab_r_view",
                             help="Ranges last a few weeks, so the chart opens on a short span; zoom out on the "
                                  "chart to see more.")
    with settings_panel("SMA and EMA"):
        for kind in ("SMA", "EMA"):
            left, right = st.columns(2)
            left.number_input(f"{kind} fast (1 = close)", 1, 400, step=1, key=f"lab_{kind.lower()}_fast")
            right.number_input(f"{kind} slow", 2, 500, step=1, key=f"lab_{kind.lower()}_slow")
        caption("Held while the fast line is above the slow line, read on the same days as BOCPD.")


def lab_figure(close, run, s, results, start, ticker):
    """Price, run-length heat map, signal, holdings, growth and drawdown, each with its legend under it."""

    trend = s["lab_model"] == TREND_MODEL
    shown = close.loc[start:]
    daily = run.daily.loc[start:]
    titles = (f"{ticker} (log scale)", "Run length: days since the last change (darker = likelier)",
              "P(up): chance the run's mean return is above 0" if trend else
              f"Chance of a change in the last {trend_lab.RECENT_DAYS} days",
              "Held (1) or out (0)", "Growth of 100 (log scale)", "Drawdown from the high %")
    heights = [0.26, 0.18, 0.13, 0.1, 0.19, 0.14]
    rows = len(heights)
    height = 1350
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, row_heights=heights, vertical_spacing=0.045,
                        subplot_titles=titles)
    fig.add_trace(go.Scatter(x=shown.index, y=shown, name=ticker, line=dict(color="#222", width=1.3)), 1, 1)
    for kind in ("SMA", "EMA"):
        for which, dash in (("fast", "dot"), ("slow", "solid")):
            days = int(s[f"lab_{kind.lower()}_{which}"])
            if days <= 1:
                continue
            line = trend_lab.moving_average(close, days, kind).loc[start:]
            fig.add_trace(go.Scatter(x=line.index, y=line, name=f"{kind} {days}",
                                     line=dict(color=LAB_COLORS[kind], width=1, dash=dash)), 1, 1)
    shapes = []
    if trend:
        marks = daily.index[daily["change"]]
        fig.add_trace(go.Scatter(x=marks, y=shown.reindex(marks), mode="markers", name="BOCPD change found",
                                 marker=dict(symbol="diamond", size=7, color=LAB_COLORS["BOCPD"])), 1, 1)
        # Where each found change says the new run began.
        begun = daily.loc[daily["change"], "run_start"]
        fig.add_trace(go.Scatter(x=begun, y=shown.reindex(begun), mode="markers", name="... run began here",
                                 marker=dict(symbol="circle-open", size=8, color=LAB_COLORS["BOCPD"])), 1, 1)
    else:
        ranges = run.ranges
        ranges = ranges[ranges["end"] >= shown.index[0]]
        for row in ranges.itertuples():
            shapes.append(dict(type="rect", xref="x", yref="y", x0=max(row.start, shown.index[0]), x1=row.end,
                               y0=row.low, y1=row.high, line=dict(width=0.6, color="rgba(214,39,40,0.6)"),
                               fillcolor="rgba(214,39,40,0.07)", layer="below"))
        for column, name, dash in (("resistance", "Last range high", "dash"), ("support", "Last range low", "dot")):
            fig.add_trace(go.Scatter(x=daily.index, y=daily[column], name=name, line_shape="hv",
                                     line=dict(color=LAB_COLORS["BOCPD"], width=1, dash=dash)), 1, 1)
        fig.add_trace(go.Scatter(x=daily.index, y=daily["level"], name="Range level (model)",
                                 line=dict(color="#ff7f0e", width=1)), 1, 1)
    # Run-length posterior as a heat map: log10 of the probability, run lengths binned.
    if run.heat.size:
        keep = run.heat_days >= shown.index[0]
        heat = run.heat[:, keep]
        runs = (np.arange(heat.shape[0]) + 0.5) * run.heat_bin
        fig.add_trace(go.Heatmap(x=run.heat_days[keep], y=runs, z=np.log10(np.maximum(heat, 1e-6)), zmin=-4, zmax=0,
                                 colorscale="Greys", showscale=False, name="Run-length probability",
                                 customdata=heat, hovertemplate="run %{y:.0f}d: %{customdata:.1%}<extra></extra>"),
                      2, 1)
    fig.add_trace(go.Scatter(x=daily.index, y=daily["map_run"], name="Most likely run length",
                             line=dict(color=LAB_COLORS["BOCPD"], width=1.2)), 2, 1)
    fig.add_trace(go.Scatter(x=daily.index, y=daily["expected_run"], name="Average run length",
                             line=dict(color="#ff7f0e", width=1, dash="dot")), 2, 1)
    longest = int(s["lab_max_run"] if trend else s["lab_r_max_run"])
    typical = float(daily["map_run"].quantile(0.99)) if daily["map_run"].notna().any() else longest
    fig.update_yaxes(range=[0, min(longest, max(60.0, 1.3 * typical))], row=2, col=1)
    if trend:
        fig.add_trace(go.Scatter(x=daily.index, y=daily["p_up"], name="P(up)",
                                 line=dict(color=LAB_COLORS["BOCPD"], width=1.3)), 3, 1)
        for level, label in ((float(s["lab_enter"]), "get in"), (min(float(s["lab_leave"]), float(s["lab_enter"])),
                                                                  "get out")):
            fig.add_trace(go.Scatter(x=[daily.index[0], daily.index[-1]], y=[level, level], mode="lines",
                                     name=f"{label} {level:.2f}", line=dict(color="#555", width=1, dash="dash")), 3, 1)
        fig.update_yaxes(range=[0, 1], row=3, col=1)
    else:
        fig.add_trace(go.Scatter(x=daily.index, y=daily["p_recent"], name="P(change in last 20 days)",
                                 line=dict(color=LAB_COLORS["BOCPD"], width=1.3)), 3, 1)
        fig.update_yaxes(range=[0, 1], row=3, col=1)
    for offset, (name, (returns, held)) in enumerate(reversed([kv for kv in results.items()
                                                                if kv[0] != "Buy & hold"])):
        color = LAB_COLORS[name.split()[0]] if name.split()[0] in LAB_COLORS else "#555"
        fig.add_trace(go.Scatter(x=held.index, y=held * 0.8 + offset, name=name, line_shape="hv",
                                 line=dict(color=color, width=1.3), customdata=held,
                                 hovertemplate="%{customdata:.0f}"), 4, 1)
    fig.update_yaxes(range=[-0.1, 2.9], showticklabels=False, row=4, col=1)
    for name, (returns, _) in results.items():
        color = LAB_COLORS[name.split()[0]] if name.split()[0] in LAB_COLORS else LAB_COLORS["Buy & hold"]
        equity = (1 + returns).cumprod() * 100
        fig.add_trace(go.Scatter(x=equity.index, y=equity, name=name, line=dict(color=color, width=1.5)), 5, 1)
        fig.add_trace(go.Scatter(x=returns.index, y=trend_lab.drawdown(returns) * 100, name=name, showlegend=False,
                                 line=dict(color=color, width=1)), 6, 1)
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(type="log", row=5, col=1)
    fig.update_layout(height=height, hovermode="x unified", margin=dict(t=40, b=10), shapes=shapes)
    years = LAB_VIEWS.get(s["lab_view"] if trend else s["lab_r_view"])
    if years is not None:
        opens = max(shown.index[-1] - pd.DateOffset(months=int(years * 12)), shown.index[0])
        fig.update_xaxes(range=[opens, shown.index[-1] + pd.Timedelta(days=3)])
    legends_under_panels(fig, rows, height)
    return fig


def lab_equations(close, run, s, ticker):
    """The update rule written out, with the ticker's numbers at the last close."""

    last = run.daily.iloc[-1]
    day = run.daily.index[-1]
    if s["lab_model"] == TREND_MODEL:
        lam, a0, k0 = int(s["lab_lam"]), float(s["lab_a0"]), float(s["lab_k0"])
        prior_sd = math.sqrt(float(run.prior_var.iloc[-1])) * 100
        st.markdown(as_points(
            f"Each day's return x is treated as drawn from a Normal with a mean μ and variance σ² that stay fixed "
            f"until a change. The model keeps a probability for every possible run length r (days since the last "
            f"change). Each day it scores how well each run's past predicts today's return, then grows every run by "
            f"one day or restarts at 0."))
        st.latex(r"h = \frac{1}{\lambda} = \frac{1}{%d} = %.4f" % (lam, 1 / lam))
        st.latex(r"P(r_t = r+1) \propto P(r_{t-1} = r)\,\pi_r(x_t)\,(1-h) \qquad "
                 r"P(r_t = 0) \propto \sum_r P(r_{t-1} = r)\,\pi_r(x_t)\,h")
        st.latex(r"\pi_r(x) = \text{Student-}t\Big(x;\ \nu = 2a_r,\ m_r,\ \tfrac{b_r (k_r+1)}{a_r k_r}\Big)")
        st.latex(r"\text{new run: } m_0 = 0,\ k_0 = %.2g,\ a_0 = %.2g,\ b_0 = a_0 \cdot \text{EWMA}_{%d}(x^2) "
                 r"= %.2g \times (%.2f\%%)^2" % (k0, a0, int(s["lab_span"]), a0, prior_sd))
        st.latex(r"\text{each day: } m \leftarrow \frac{k m + x}{k+1},\ k \leftarrow k+1,\ a \leftarrow a + \tfrac12,"
                 r"\ b \leftarrow b + \frac{k (x-m)^2}{2(k+1)}")
        st.latex(r"P(\text{up}) = \sum_r P(r_t = r)\ \Phi\!\Big(\frac{m_r}{\text{sd}(\mu \mid r)}\Big) = %.3f"
                 % last["p_up"])
        caption(f"{ticker} at the close of {day:%d %b %Y}: most likely run length {last['map_run']:.0f} days "
                f"(began {last['run_start']:%d %b %Y}), average run length {last['expected_run']:.0f} days, mean "
                f"return of the run {last['mean_pct_yr']:+.1f}% a year, P(up) {last['p_up']:.2f}.")
    else:
        lam = int(s["lab_r_lam"])
        st.markdown(as_points(
            "Each day's log price is treated as drawn from a Normal around a level that stays fixed until a change "
            "(a trading range). The run-length update is the same as the trend model, with log price in place of "
            "the return. A new range's level starts at that day's price."))
        st.latex(r"h = \frac{1}{\lambda} = \frac{1}{%d} = %.4f" % (lam, 1 / lam))
        st.latex(r"\text{new range: } m_0 = \log P_t,\ k_0 = %.2g,\ a_0 = %.2g,\ b_0 = a_0 \cdot %.2g \cdot "
                 r"\text{EWMA}_{%d}(\sigma^2_{day}) = %.3g"
                 % (float(s["lab_r_k0"]), float(s["lab_r_a0"]), float(s["lab_r_spread"]), int(s["lab_r_vol_span"]),
                    float(s["lab_r_a0"]) * float(run.prior_var.iloc[-1])))
        st.latex(r"\text{new range counted when } t - \arg\max_r P(r_t = r) > \text{start} + %d"
                 % int(s["lab_r_jump"]))
        res, sup = last["resistance"], last["support"]
        caption(f"{ticker} at the close of {day:%d %b %Y}: this range began {last['run_start']:%d %b %Y}, level "
                f"{last['level']:,.2f}; the last finished range's high {res:,.2f} and low {sup:,.2f}.")


def lab_sweep(close, s, keep_from, start, cash, cost, label):
    """Results of BOCPD (or SMA/EMA) as one setting takes each of a list of values."""

    rows = []
    if label in ("SMA slow period", "EMA slow period"):
        kind = label.split()[0]
        check = trend_lab.CHECK_CHOICES[s["lab_check"]]
        fast = int(s[f"lab_{kind.lower()}_fast"])
        for slow in LAB_MA_SWEEP:
            if slow <= fast:
                continue
            held = trend_lab.average_signal(close, fast, slow, kind, check)
            (returns, held_shown), = lab_results(close, {kind: held}, cash, start, cost).values()
            rows.append({"Value": slow, **trend_lab.summary(returns, held_shown)})
        return pd.DataFrame(rows)
    key, values = LAB_SWEEPS[s["lab_model"]][label]
    progress = st.progress(0.0, text=f"Running BOCPD for each {label}...")
    for n, value in enumerate(values):
        trial = {**s, key: value}
        _, held = lab_bocpd(close, trial, keep_from)
        (returns, held_shown), = lab_results(close, {"BOCPD": held}, cash, start, cost).values()
        rows.append({"Value": value, **trend_lab.summary(returns, held_shown)})
        progress.progress((n + 1) / len(values))
    progress.empty()
    return pd.DataFrame(rows)


def lab_sweep_figure(table, label, current):
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Return %/yr", "Max drawdown %"))
    x = table["Value"].astype(str)
    for col, column in ((1, "Return %/yr"), (2, "Max drawdown %")):
        colors = ["#d62728" if str(v) == str(current) else "#1f77b4" for v in table["Value"]]
        fig.add_trace(go.Bar(x=x, y=table[column], marker_color=colors, name=column, showlegend=False,
                             hovertemplate=f"{label} %{{x}}: %{{y:.1f}}<extra></extra>"), 1, col)
    fig.update_xaxes(type="category", title_text=label)
    fig.update_layout(height=320, margin=dict(t=40, b=10), dragmode=False)
    return fig


def render_trend_lab():
    """See how BOCPD finds changes, what its settings do, and how it trades next to SMA and EMA lines."""

    lab_settings_panels()
    s = lab_settings()
    ticker = (s["lab_ticker"] or "SPY").strip().upper() or "SPY"
    caption("Bayesian Online Changepoint Detection (BOCPD) asks each day how long ago the price's behaviour last "
            "changed, and lets the data since then decide the trend. Here it runs next to simple (SMA) and "
            "exponential (EMA) moving-average rules on one ticker, all read on the same days. Change a setting in "
            "the sidebar to see the run lengths, the signal and the results move. Past results, not a forecast or a "
            "recommendation.")
    with st.spinner("Loading prices..."):
        closes = load_asset_closes((ticker,))
    close = closes[ticker].dropna() if ticker in closes else pd.Series(dtype=float)
    if len(close) < 300:
        st.warning(f"Not enough prices for {ticker} (need over a year). Check the Yahoo Finance symbol.")
        return
    start = max(pd.Timestamp(s["lab_from"]), close.index[0] + pd.Timedelta(days=400))
    start = close.index[close.index.searchsorted(start)] if start <= close.index[-1] else close.index[-300]
    keep_from = lab_heat_from(close, s, start)
    cash, cash_note = portfolio_cash_returns(close.index) if s["lab_cash"] else (pd.Series(0.0, index=close.index),
                                                                                  "Cash earns 0%.")
    cost = float(s["lab_cost"])
    with st.spinner("Running BOCPD..."):
        run, held = lab_bocpd(close, s, keep_from)
    averages = lab_averages(close, s)
    method = "BOCPD trend" if s["lab_model"] == TREND_MODEL else "BOCPD range breakout"
    helds = {method: held, lab_ma_name(s, "SMA"): averages["SMA"], lab_ma_name(s, "EMA"): averages["EMA"],
             "Buy & hold": pd.Series(1.0, index=close.index)}
    results = lab_results(close, helds, cash, start, cost)
    first = results[method][0].index[0]

    st.subheader("Result")
    table = lab_stats_table(results)
    st.dataframe(table.style.format(LAB_TABLE_FORMATS, na_rep="-"), hide_index=True, width="stretch",
                 column_config={"Method": st.column_config.TextColumn("Method", pinned=True, width="medium")})
    caption(f"{first:%d %b %Y} to {close.index[-1]:%d %b %Y}, read {s['lab_check'].lower()} and traded at the next "
            f"close, {cost:g}% per switch. {cash_note or 'Cash earns the 3-month T-bill.'}")
    show_chart(lab_figure(close, run, s, results, first, ticker), width="stretch", key="lab_main_chart")
    if s["lab_model"] == TREND_MODEL:
        caption("Diamonds mark the day BOCPD became sure enough of a change; the open circle before each is the day "
                "it says the new run began, so the gap is how late it noticed. The heat map shows every run length's "
                "probability each day: a dark line climbing at 45° is a run growing, a drop to the bottom is a "
                "change.")
    else:
        caption("Boxes are the ranges the model found (highest and lowest close of each). The strategy buys a "
                "close above the last finished range's high and sells a close below its low. Ranges use closes "
                "only, not intraday highs and lows as in the 16 Dec study.")

    st.subheader("How it works, with today's numbers")
    lab_equations(close, run, s, ticker)

    st.subheader("Effect of one setting")
    labels = list(LAB_SWEEPS[s["lab_model"]]) + ["SMA slow period", "EMA slow period"]
    label = st.selectbox("Setting to vary", labels, key="lab_sweep_setting")
    if st.toggle("Run with each value", key="lab_sweep_btn",
                 help="Re-runs the test once for each value; everything else stays as set."):
        sweep = lab_sweep(close, s, keep_from, first, cash, cost, label)
        if sweep.empty:
            st.info("No values to try with these settings.")
        else:
            if label.endswith("slow period"):
                current = int(s[f"lab_{label.split()[0].lower()}_slow"])
            else:
                current = s[LAB_SWEEPS[s["lab_model"]][label][0]]
            show_chart(lab_sweep_figure(sweep, label, current), width="stretch", key="lab_sweep_chart")
            st.dataframe(sweep.rename(columns={"Value": label}).style.format(LAB_TABLE_FORMATS, na_rep="-"),
                         hide_index=True, width="stretch")
            caption("Red is the value now set. A setting whose neighbours give similar results is more trustworthy "
                    "than one lone peak, which is more likely luck.")


def render_saved_settings_box():
    """Says where the settings are kept and when they were last saved, with buttons to go back or reset."""

    state = st.session_state
    store = settings_cloud()
    with settings_panel("Saved settings", expanded=False):
        if store is not None:
            caption(
                f"Every setting you change is saved in your private GitHub repository {store.repo} (and in this "
                "browser as a backup), so every phone and computer gets the same settings, also after the app "
                "reboots. Not saved: "
                "downloaded data, results, uploaded files (Trade Journal) and the password.")
        else:
            caption(
                "Every setting you change is saved in this browser and comes back the next time you open the app, "
                "also after the app reboots. Each phone or computer (and the home-screen app vs the browser) keeps "
                "its own. Not saved: downloaded data, results, uploaded files (Trade Journal) and the password.")
        if store is not None and state.get("_settings_cloud_error"):
            st.warning(f"Your GitHub settings repository could not be reached, so the last changes are only in this "
                       f"browser: "
                       f"{state['_settings_cloud_error']}")
        if not state.get("_settings_available", True):
            st.warning("This browser does not let the app store anything (private window or blocked site data).")
        lines = []
        saved_at = state.get("_settings_saved_at")
        if saved_at is not None:
            lines.append(f"Last saved: {local_time(saved_at)} ({len(state.get('_settings_sent') or '') / 1024:.1f} KB).")
        if state.get("_settings_restored"):
            lines.append(f"{state['_settings_restored']} settings were put back from "
                         f"{state.get('_settings_source', 'this browser')} when this session started.")
        if lines:
            caption(" ".join(lines))
        if store is not None:
            if "_settings_cloud_days" not in state:
                try:
                    state["_settings_cloud_days"] = store.daily_copies()
                except Exception as error:
                    state["_settings_cloud_days"] = []
                    state["_settings_cloud_error"] = f"{type(error).__name__}: {error}"
            days = [day for day, _ in state["_settings_cloud_days"]]
            if days:
                st.selectbox("Go back to the settings of", days, key="settings_day_pick",
                             help="The last save of each day, from the repository's history (up to 60 days).")
                st.button("Load that day's settings", key="settings_load_day_btn", on_click=load_daily_settings)
        st.button("Reset all settings to defaults", key="settings_reset_btn", on_click=reset_saved_settings,
                  help="Every tab's settings, tables and presets go back to the defaults.")


def show_saved_setting_error(error):
    """A saved value this version of the app no longer accepts (e.g. above a new maximum)."""

    st.error(f"A saved setting does not fit this version of the app: {error}")
    st.button("Reset all settings to defaults", key="settings_error_reset_btn", on_click=reset_saved_settings,
              type="primary")


# ============================================================
# Main application
# ============================================================

def render_tab(label, main_index_prices):
    """Draw one tab's settings and contents."""

    if label == ECONOMY_TAB:
        render_economic_analysis()
    elif label == "Stock Screener":
        render_stock_screener()
    elif label == "Market Analysis":
        render_market_analysis(main_index_prices)
    elif label == "Industry Analysis":
        render_industry_analysis(main_index_prices)
    elif label == NEWS_TAB:
        render_news()
    elif label == FUNDAMENTALS_TAB:
        render_stock_fundamentals()
    elif label == MODEL_TAB:
        render_valuation_model()
    elif label == SUPPLY_CHAIN_TAB:
        render_supply_chain(main_index_prices)
    elif label == JOURNAL_TAB:
        render_trade_journal()
    elif label == PORTFOLIO_TAB:
        render_portfolio()
    elif label == TREND_LAB_TAB:
        render_trend_lab()
    else:
        strategy = strategy_settings(label)
        if strategy is None:
            return
        if label == "Backtest":
            render_backtest(strategy)
        elif label == SIGNAL_TAB:
            render_signal_analysis(strategy.ticker, strategy.end_date, strategy.signal_settings, strategy.risk_settings)
        else:
            render_robustness(strategy)
            render_validation(strategy.signal_settings, strategy.risk_settings, strategy.end_date)


sync_saved_settings()
if check_password():
    wait_for_saved_settings()
    st.write("Welcome to the protected app!")
    keep_settings_across_tabs()
    MOBILE = detect_mobile()

    with st.spinner("Loading the main indexes..."):
        main_index_prices = load_main_indexes()

    # on_change="rerun" makes the tabs lazy: only the open tab runs, and its settings fill the sidebar.
    tabs = st.tabs(TAB_NAMES, key="main_tab", on_change="rerun")
    active_tab = st.session_state.get("main_tab") or TAB_NAMES[0]

    def tab_is_open(tab, label):
        return tab.open if tab.open is not None else label == active_tab

    if not MOBILE:
        st.sidebar.header(active_tab)
    for tab, label in zip(tabs, TAB_NAMES):
        with tab:
            if not tab_is_open(tab, label):
                continue
            try:
                render_tab(label, main_index_prices)
            except StreamlitAPIException as error:
                if not st.session_state.get("_settings_restored"):
                    raise
                show_saved_setting_error(error)
    # Below the open tab on a phone, at the bottom of the sidebar on a computer.
    render_saved_settings_box()
