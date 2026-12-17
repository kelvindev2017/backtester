"""Trend Lab: Bayesian Online Changepoint Detection (BOCPD) next to simple and exponential moving averages.

Two BOCPD models, both Adams & MacKay (2007) with a constant hazard (a chance 1 / ``expected_days`` of a change
each day) and a Normal-Gamma prior (unknown mean and variance, so the predictive is a Student-t):

- **Trend model** on daily returns (/mnt/project-files/analysis/bocpd-study-2026-12-01.md). Each run's mean
  return starts at 0 with ``prior_days`` pseudo-days behind it; the prior variance is the long EWMA of squared
  returns known up to the day before. Signal: ``p_up``, the chance that the current run's mean return is above 0.
- **Range model** on log price (/mnt/project-files/analysis/bocpd-support-breakouts-2026-12-16.md). Each run is
  price holding around a level; a new run's prior is centred on that day's price with a spread of
  ``prior_spread`` x the 60-day EWMA daily variance. When the most likely start of the current run jumps more than
  ``min_jump`` days later, the old range closes and its highest and lowest close are resistance and support.

The signals are read at the close and traded at the next close; nothing from the future is used.
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252
RECENT_DAYS = 20          # "chance of a change in the last 20 days"
CHECK_CHOICES = {"Daily": "D", "Weekly": "W", "Monthly": "M"}


def _normal_cdf(z):
    """Standard normal CDF (Abramowitz & Stegun 7.1.26, error < 1.5e-7), vectorised without scipy."""

    x = np.abs(z) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * x)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = 1.0 - poly * np.exp(-x * x)
    return 0.5 * (1.0 + np.sign(z) * erf)


def _lgamma_half_step(a):
    """lgamma(a + 0.5) - lgamma(a) for an array ``a`` > 0, vectorised (asymptotic series after shifting a >= 2)."""

    a = np.asarray(a, dtype=float)
    shift = np.zeros_like(a)
    z = a.copy()
    for _ in range(4):
        small = z < 4.0
        if not small.any():
            break
        # lgamma(z + .5) - lgamma(z) = lgamma(z + 1.5) - lgamma(z + 1) - log(z + .5) + log(z)
        shift = shift + np.where(small, np.log(z) - np.log(z + 0.5), 0.0)
        z = np.where(small, z + 1.0, z)
    series = 0.5 * np.log(z) - 1 / (8 * z) + 1 / (192 * z ** 3) - 1 / (640 * z ** 5)
    return series + shift


@dataclass
class BocpdResult:
    """Daily outputs of a BOCPD run plus a thinned copy of the run-length probabilities for a heat map."""

    daily: pd.DataFrame            # p_up, mean_pct_yr, map_run, expected_run, p_recent, run_start, change, level
    heat: np.ndarray               # probability per (run-length bin, kept day)
    heat_days: pd.DatetimeIndex    # the kept days (columns of ``heat``)
    heat_bin: int                  # days per run-length bin (rows of ``heat``)
    prior_var: pd.Series           # the prior's daily variance each day (trend: long EWMA; range: spread x EWMA)
    ranges: pd.DataFrame = None    # range model only: start, end, high, low of each range found


def _heat_plan(index, keep_from, heat_max_run, max_columns):
    keep = np.asarray(index >= keep_from) if keep_from is not None else np.ones(len(index), bool)
    first = int(np.argmax(keep)) if keep.any() else len(index)
    stride = max(1, math.ceil((len(index) - first) / max_columns))
    take = np.zeros(len(index), bool)
    take[first::stride] = True
    heat_bin = max(1, math.ceil(heat_max_run / 150))
    return take, heat_bin


def _bin_runs(w, heat_max_run, heat_bin):
    rows = math.ceil(heat_max_run / heat_bin)
    padded = np.zeros(rows * heat_bin)
    n = min(len(w), len(padded))
    padded[:n] = w[:n]
    return padded.reshape(rows, heat_bin).sum(axis=1)


def bocpd_trend(returns, expected_days=1000, prior_shape=3.0, prior_days=1.0, prior_var_span=252, max_run=1500,
                min_jump=5, keep_from=None, heat_max_run=750, max_columns=1500):
    """Trend model on daily ``returns`` (a Series). See the module notes; settings match PR #151's Portfolio line.

    - ``expected_days`` (lambda): average days between changes; the hazard is 1 / lambda.
    - ``prior_shape`` (a0): how many half-days of evidence the prior variance is worth (higher = steadier).
    - ``prior_days`` (k0): pseudo-days of "mean return = 0" each new run starts with (higher = slower to call a trend).
    - ``prior_var_span``: EWMA span (days) of the squared returns that set each new run's prior variance.
    - ``max_run``: run lengths beyond this are folded into the last one.
    """

    x = pd.Series(returns, dtype=float)
    index = x.index
    valid = x.notna().to_numpy()
    values = x.fillna(0.0).to_numpy()
    n = len(values)
    prior_var = pd.Series(values ** 2).ewm(span=prior_var_span, min_periods=20).mean().shift(1).to_numpy()
    first = float(np.mean(values[valid][:20] ** 2)) if valid.any() else 1e-4
    prior_var = np.maximum(np.where(np.isnan(prior_var), first, prior_var), 1e-10)
    hazard = 1.0 / max(float(expected_days), 1.0)
    a0, k0 = float(prior_shape), float(prior_days)
    max_run = int(max_run)
    shapes = a0 + np.arange(max_run + 1) / 2.0
    lg_ratio = np.array([math.lgamma(a + 0.5) - math.lgamma(a) for a in shapes])
    take, heat_bin = _heat_plan(index, keep_from, heat_max_run, max_columns)
    heat_cols = []
    w = np.array([1.0]); b = np.array([a0 * prior_var[0]]); m = np.array([0.0]); k = np.array([k0])
    out = {name: np.full(n, np.nan) for name in ["p_up", "mean", "map_run", "expected_run", "p_recent"]}
    change = np.zeros(n, bool)
    run_start = np.full(n, -1)
    current_start = 0
    for t in range(n):
        if valid[t]:
            xt = values[t]
            size = len(w)
            a = shapes[:size]
            scale2 = b * (k + 1) / (a * k)
            df = 2 * a
            log_pred = lg_ratio[:size] - 0.5 * np.log(df * np.pi * scale2) - (df + 1) / 2 * np.log1p(
                (xt - m) ** 2 / (scale2 * df))
            pred = w * np.exp(log_pred - log_pred.max())
            w = np.concatenate([[pred.sum() * hazard], pred * (1 - hazard)])
            w /= w.sum()
            m_new = (k * m + xt) / (k + 1)
            b = np.concatenate([[a0 * prior_var[t]], b + k * (xt - m) ** 2 / (2 * (k + 1))])
            m = np.concatenate([[0.0], m_new])
            k = np.concatenate([[k0], k + 1])
            if len(w) > max_run:
                w[max_run - 1] += w[max_run:].sum()
                w, b, m, k = w[:max_run], b[:max_run], m[:max_run], k[:max_run]
            a = shapes[:len(w)]
            df = 2 * a
            sd = np.sqrt(b / (a * k) * df / np.maximum(df - 2, 1e-9))
            runs = np.arange(len(w))
            out["p_up"][t] = float((w * _normal_cdf(m / sd)).sum())
            out["mean"][t] = float((w * m).sum())
            map_run = int(np.argmax(w))
            out["map_run"][t] = map_run
            out["expected_run"][t] = float((w * runs).sum())
            out["p_recent"][t] = float(w[:RECENT_DAYS + 1].sum())
            start = min(t - map_run + 1, t)              # run length r = the last r returns
            if start > current_start + min_jump:
                change[t] = True
                current_start = start
        run_start[t] = current_start
        if take[t]:
            heat_cols.append(_bin_runs(w, heat_max_run, heat_bin))
    daily = pd.DataFrame({
        "p_up": out["p_up"], "mean_pct_yr": out["mean"] * TRADING_DAYS * 100, "map_run": out["map_run"],
        "expected_run": out["expected_run"], "p_recent": out["p_recent"], "change": change,
        "run_start": [index[i] if i >= 0 else pd.NaT for i in run_start],
    }, index=index)
    heat = np.array(heat_cols).T if heat_cols else np.zeros((0, 0))
    return BocpdResult(daily, heat, index[take], heat_bin, pd.Series(prior_var, index=index))


def bocpd_ranges(close, expected_days=60, prior_spread=5.0, prior_days=0.05, prior_shape=2.0, vol_span=60,
                 max_run=300, min_jump=5, keep_from=None, heat_max_run=300, max_columns=1500):
    """Range (level) model on log ``close`` (a Series), as in the competition-winners study's seg.py.

    - ``prior_spread``: a new range's prior variance, in multiples of the 60-day EWMA daily return variance
      (5 = a spread of about 2.2 daily moves).
    - ``prior_days`` (k0): how firmly a new range is tied to the price it starts at (low = the level follows the
      data quickly).
    - ``min_jump``: a new range is counted only when the most likely start jumps more than this many days later.

    Output ``daily`` also has ``level`` (the current range's centre), ``resistance`` / ``support`` (highest and
    lowest close of the last finished range); ``ranges`` lists every range (start, end, high, low).
    """

    c = pd.Series(close, dtype=float)
    index = c.index
    x = np.log(c.to_numpy())
    r = np.diff(x, prepend=np.nan)
    vol = pd.Series(r).ewm(span=vol_span, min_periods=20).std().shift(1).to_numpy()
    n = len(x)
    hazard = 1.0 / max(float(expected_days), 1.0)
    a0, k0, max_run = float(prior_shape), float(prior_days), int(max_run)
    take, heat_bin = _heat_plan(index, keep_from, heat_max_run, max_columns)
    heat_cols = []
    out = {name: np.full(n, np.nan) for name in ["map_run", "expected_run", "p_recent", "level", "resistance",
                                                 "support", "prior_var"]}
    change = np.zeros(n, bool)
    run_start = np.full(n, -1)
    ranges = []
    w = None
    current_start = None
    resistance = support = np.nan
    for t in range(n):
        if not (np.isfinite(x[t]) and np.isfinite(vol[t])):
            if take[t]:
                heat_cols.append(np.zeros(math.ceil(heat_max_run / heat_bin)))
            continue
        spread = prior_spread * vol[t] ** 2
        out["prior_var"][t] = spread
        if w is None:
            w = np.array([1.0]); m = np.array([x[t]]); k = np.array([k0]); a = np.array([a0])
            b = np.array([a0 * spread]); current_start = t
        else:
            scale2 = b * (k + 1) / (a * k)
            df = 2 * a
            log_pred = (_lgamma_half_step(a) - 0.5 * np.log(df * np.pi * scale2) - (df + 1) / 2 * np.log1p((x[t] - m) ** 2 / (scale2 * df)))
            pred = w * np.exp(log_pred - log_pred.max())
            w = np.concatenate([[pred.sum() * hazard], pred * (1 - hazard)])
            w /= w.sum()
            m_new = (k * m + x[t]) / (k + 1)
            b_new = b + k * (x[t] - m) ** 2 / (2 * (k + 1))
            # A range starting tomorrow is centred on today's price; its first price is tomorrow's. (The study's
            # seg.py also fed it today's price, which dated every range one day early.)
            m = np.concatenate([[x[t]], m_new]); k = np.concatenate([[k0], k + 1])
            a = np.concatenate([[a0], a + 0.5]); b = np.concatenate([[a0 * spread], b_new])
            if len(w) > max_run:
                w[max_run - 1] += w[max_run:].sum()
                w, m, k, a, b = w[:max_run], m[:max_run], k[:max_run], a[:max_run], b[:max_run]
            start = min(t - int(np.argmax(w)) + 1, t)    # run length r = the last r prices
            if start > current_start + min_jump:
                old = c.iloc[current_start:start]
                resistance, support = float(old.max()), float(old.min())
                ranges.append((index[current_start], index[start - 1], resistance, support))
                change[t] = True
                current_start = start
        map_run = int(np.argmax(w))
        out["map_run"][t] = map_run
        out["expected_run"][t] = float((w * np.arange(len(w))).sum())
        out["p_recent"][t] = float(w[:RECENT_DAYS + 1].sum())
        out["level"][t] = math.exp(float(m[map_run]))
        out["resistance"][t], out["support"][t] = resistance, support
        run_start[t] = current_start
        if take[t]:
            heat_cols.append(_bin_runs(w, heat_max_run, heat_bin))
    if current_start is not None:
        tail = c.iloc[current_start:]
        ranges.append((index[current_start], index[-1], float(tail.max()), float(tail.min())))
    daily = pd.DataFrame({
        "map_run": out["map_run"], "expected_run": out["expected_run"], "p_recent": out["p_recent"],
        "level": out["level"], "resistance": out["resistance"], "support": out["support"], "change": change,
        "run_start": [index[i] if i >= 0 else pd.NaT for i in run_start],
    }, index=index)
    heat = np.array(heat_cols).T if heat_cols else np.zeros((0, 0))
    return BocpdResult(daily, heat, index[take], heat_bin, pd.Series(out["prior_var"], index=index),
                       pd.DataFrame(ranges, columns=["start", "end", "high", "low"]))


# ------------------------------------------------------------------ signals
def decision_days(index, check):
    """True on the closes where a signal is read: every day, the last trading day of each week, or of each month."""

    if check == "D" or len(index) == 0:
        return np.ones(len(index), bool)
    period = index.to_period("W-FRI" if check == "W" else "M")
    last = pd.Series(np.arange(len(index)), index=index).groupby(period).transform("max").to_numpy()
    return np.arange(len(index)) == last


def hold_with_bands(score, enter, leave, check):
    """1 while held, 0 while out: get in when ``score`` >= ``enter``, get out when it drops below ``leave``.

    ``score`` is only read on decision days (see ``decision_days``); in between the position is kept. NaN scores
    (before the method has enough history) count as out.
    """

    score = pd.Series(score, dtype=float)
    reads = decision_days(score.index, check)
    values = score.to_numpy()
    held = np.zeros(len(values))
    state = 0.0
    for t, v in enumerate(values):
        if reads[t] and np.isfinite(v):
            if state == 0.0 and v >= enter:
                state = 1.0
            elif state == 1.0 and v < leave:
                state = 0.0
        elif reads[t]:
            state = 0.0
        held[t] = state
    return pd.Series(held, index=score.index)


def moving_average(close, days, kind):
    """Simple or exponential moving average of ``close``; ``days`` = 1 is the close itself."""

    close = pd.Series(close, dtype=float)
    if days <= 1:
        return close
    if kind == "EMA":
        return close.ewm(span=days, adjust=False, min_periods=days).mean()
    return close.rolling(days).mean()


def average_signal(close, fast, slow, kind, check):
    """1 while the fast line (1 = the close) is above the slow line, read on decision days."""

    fast_line, slow_line = moving_average(close, fast, kind), moving_average(close, slow, kind)
    gap = (fast_line / slow_line - 1).where(slow_line.notna() & fast_line.notna())
    return hold_with_bands(gap, 0.0, 0.0, check).where(slow_line.notna())


def range_breakout_signal(close, daily, check):
    """In after a close above the last finished range's high; out after a close below its low."""

    close = pd.Series(close, dtype=float)
    score = pd.Series(np.nan, index=close.index)
    above = close > daily["resistance"]
    below = close < daily["support"]
    score[above] = 1.0
    score[below] = -1.0
    score = score.ffill()
    return hold_with_bands(score, 1.0, 0.0, check).where(daily["support"].notna())


# ------------------------------------------------------------------ results
def strategy_returns(close, held, cost_pct=0.1, cash=None):
    """Daily returns: decided at the close, traded at the next close; ``cost_pct`` % of each switch; cash earns
    ``cash`` (a daily-rate Series, 0 if None) while out."""

    close = pd.Series(close, dtype=float)
    asset = close.pct_change(fill_method=None).fillna(0.0)
    position = pd.Series(held, dtype=float).reindex(close.index).fillna(0.0).shift(1).fillna(0.0)
    cash = pd.Series(0.0, index=close.index) if cash is None else pd.Series(cash).reindex(close.index).fillna(0.0)
    trades = position.diff().abs().fillna(position.abs())
    return position * asset + (1 - position) * cash - trades * cost_pct / 100


def drawdown(returns):
    equity = (1 + returns).cumprod()
    return equity / equity.cummax().clip(lower=1) - 1


def summary(returns, held):
    """Headline numbers: return, worst fall, Sharpe, time held and switches a year."""

    returns = returns.dropna()
    if len(returns) < 20:
        return {}
    years = len(returns) / TRADING_DAYS
    equity = float((1 + returns).prod())
    held = pd.Series(held, dtype=float).reindex(returns.index).fillna(0.0)
    std = returns.std()
    dd = drawdown(returns).min()
    cagr = equity ** (1 / years) - 1 if equity > 0 else -1.0
    return {
        "Return %/yr": cagr * 100,
        "Max drawdown %": dd * 100,
        "Return / max drawdown": cagr / -dd if dd < 0 else np.nan,
        "Sharpe": returns.mean() / std * math.sqrt(TRADING_DAYS) if std > 0 else np.nan,
        "Time held %": held.mean() * 100,
        "Switches/yr": float(held.diff().abs().sum()) / years,
        "Growth of 100": equity * 100,
    }
