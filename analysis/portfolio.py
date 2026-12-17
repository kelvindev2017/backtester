"""Portfolio checker: a mix of funds or stocks in sleeves, with optional trend and volatility rules, rebalanced on a
schedule and compared with buy & hold.

A portfolio is a list of holdings (ticker, sleeve, share of the portfolio, trend filter, stand-ins for the years
before the ticker existed) and a rule per sleeve:

- Sizing "Fixed": the sleeve's holdings keep the shares typed in.
- Sizing "Inverse volatility": the sleeve's total share is split by 1 / each holding's recent volatility
  (63-day EWMA), so calmer assets get more (risk parity).
- Buy "Above trend line": the whole share while the trend lines are on. Buy "Pyramid (Livermore)": the share built
  in steps (analysis/pyramid.py) each time the trend lines turn it on: a first part, then more each time the close is
  another step above that day's close; never added below it. Each row has its own First buy % / Each add % /
  Add every +%.
  The holding is sold when its trend lines turn off; Sizing (and a Vola target) trims it as volatility changes.

In the app the table has no sleeves: each Fixed row is its own sleeve and all Inverse volatility rows form one
(spec_from_rows).
- Trend line (per holding): a method (SMA, EMA or BOCPD), a Trend period and a Period type (Day, Week, Month,
  Quarter, Year). SMA / EMA: the average of the last N closes of that period type (10 Month = the average of the
  last 10 month-end closes), checked at the end of each period; the holding is on while the close is above it.
  BOCPD (analysis/bocpd.py): changepoint detection on daily returns, on while the chance that returns since the
  last change average above zero is over 50%; the period is the expected time between changes (48 Month = about
  1000 trading days) and it is checked at the end of each period. Several periods split the holding into slices,
  each owned by one line: "20, 50, 100, 200" holds 25% per line that is on, so the position steps down as the
  shorter trends turn first; "50:40, 200:60" gives the lines unequal slices. Blank = always held.
- Volatility target (per sleeve, % a year, 0 = off): the sleeve is scaled so its recent volatility (20-day EWMA of
  the sleeve as held) is the target, at most "Max exposure" of its share. The rest sits in cash.

Target weights are decided at a close and traded at the next rebalance day's close (Daily, Weekly = last trading
day of the week, Monthly, Quarterly, Yearly = last trading day of the period). Between trades holdings drift with
prices. Cash earns the 3-month T-bill; leverage borrows at the T-bill + a spread. Costs are a share of turnover.

Prices are total-return closes (dividends in). A ticker with a short history can borrow the returns of one or more
stand-ins (for example IJS before AVUV existed) for the years before it started.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from analysis.pyramid import pyramid_units

TRADING_DAYS = 252
INVERSE_VOL_SPAN = 63
VOL_TARGET_SPAN = 20
REBALANCE_CHOICES = {"Daily": "D", "Weekly (Friday)": "W", "Monthly": "M", "Quarterly": "Q", "Yearly": "Y"}
PYRAMID = "Pyramid (Livermore)"
SIZINGS = ["Fixed", "Inverse volatility"]
WEIGHTINGS = SIZINGS
BUY_TREND = "Above trend line"
BUY_OPTIONS = [BUY_TREND, PYRAMID]
TREND_METHODS = ["SMA", "EMA", "BOCPD"]
PERIOD_TYPES = ["Day", "Week", "Month", "Quarter", "Year"]
DAYS_PER_PERIOD = {"Day": 1, "Week": 5, "Month": 21, "Quarter": 63, "Year": 252}
_PERIOD_CODES = {"Week": "W", "Month": "M", "Quarter": "Q", "Year": "Y"}
BOCPD_WARMUP = 252



@dataclass
class Holding:
    ticker: str
    weight: float                 # share of the portfolio, 0..1
    sleeve: str = ""
    trend_lines: tuple = ()       # ((days, slice), ...), slices adding up to 1; () = always held
    stand_ins: tuple = ()
    note: str = ""
    pyramid: tuple = ()           # (first %, each add %, add every +%) on its trend lines; () = all in at once
    trend_method: str = "SMA"     # SMA, EMA or BOCPD
    trend_unit: str = "Day"       # period type of the trend periods: Day, Week, Month, Quarter, Year


@dataclass
class SleeveRule:
    weighting: str = "Fixed"
    vol_target: float = 0.0       # a year, 0..1; 0 = off
    max_exposure: float = 1.0     # of the sleeve's share


@dataclass
class PortfolioSpec:
    holdings: list
    sleeves: dict = field(default_factory=dict)
    rebalance: str = "W"
    leverage: float = 1.0
    cost: float = 0.001
    borrow_spread: float = 0.005
    band: float = 0.0             # skip a rebalance when no weight is further than this from its target

    def sleeve_of(self, holding):
        return holding.sleeve or holding.ticker

    def rule(self, sleeve):
        return self.sleeves.get(sleeve) or SleeveRule()

    def tickers(self):
        return list(dict.fromkeys(h.ticker for h in self.holdings))

    def all_symbols(self):
        symbols = []
        for h in self.holdings:
            symbols += [h.ticker, *h.stand_ins]
        return list(dict.fromkeys(s for s in symbols if s))


# Older funds whose daily returns fill the years before a ticker existed (first one with a price wins). Applied
# automatically by ticker; the "Where each ticker's history comes from" table shows what was used.
STAND_INS = {
    "SPYM": ("SPY",),           # SPDR Portfolio S&P 500 (was SPLG)
    "SPMO": ("MTUM",),          # S&P 500 momentum
    "AVUV": ("IJS",),           # US small-cap value
    "VXUS": ("VEU", "EFA"),     # world ex-US
    "GLD": ("GC=F",),           # gold futures before the ETF
}


def parse_stand_ins(text):
    """'IJS, VBR' -> ('IJS', 'VBR')."""

    return tuple(part.strip().upper() for part in str(text or "").replace(";", ",").split(",") if part.strip())


def parse_trend_lines(text):
    """'200' -> ((200, 1.0),); '20, 50, 100, 200' -> four lines of 0.25; '50:40, 200:60' -> ((50, 0.4), (200, 0.6)).

    Blank or 0 -> () (always held). Raises ValueError with a readable message on anything else.
    """

    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ()
    if isinstance(text, (int, float, np.integer, np.floating)):
        text = f"{int(text)}"
    lines = []
    for part in str(text).replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        days, _, share = part.partition(":")
        try:
            days = int(float(days))
            share = float(share) if share.strip() else None
        except ValueError:
            raise ValueError(f"'{part}' is not a number of days (or days:slice)") from None
        if days < 0 or days > 1000 or (share is not None and share < 0):
            raise ValueError(f"'{part}' is out of range")
        if days > 0:
            lines.append((days, share))
    if not lines:
        return ()
    given = [share for _, share in lines if share is not None]
    if given and len(given) != len(lines):
        raise ValueError("give every line a slice (50:40, 200:60) or none of them")
    total = sum(given) if given else len(lines)
    if total <= 0:
        raise ValueError("the slices add up to 0")
    return tuple((days, (share if given else 1.0) / total) for days, share in lines)


def trend_lines_text(lines):
    if not lines:
        return ""
    equal = all(abs(share - lines[0][1]) < 1e-9 for _, share in lines)
    return ", ".join(f"{days}" if equal else f"{days}:{share * 100:g}" for days, share in lines)


def trend_share(price, lines, method="SMA", unit="Day"):
    """Share of the holding to keep at each close: the sum of the slices whose line is on.

    ``unit`` Day: checked every close. Week / Month / Quarter / Year: the line is worked out on the closes at the end
    of each period and checked only then (the period not over yet keeps the last finished period's answer).
    """

    if not lines:
        return pd.Series(1.0, index=price.index)
    method = method if method in TREND_METHODS else "SMA"
    unit = unit if unit in DAYS_PER_PERIOD else "Day"
    kept = pd.Series(0.0, index=price.index)
    clean = price.dropna()
    if clean.empty:
        return kept
    ends = np.ones(len(clean), bool) if unit == "Day" else rebalance_flags(clean.index, _PERIOD_CODES[unit])
    bars = clean[ends]
    for periods, share in lines:
        if method == "BOCPD":
            from analysis import bocpd
            chance = bocpd.p_up(clean.pct_change(fill_method=None).iloc[1:], periods * DAYS_PER_PERIOD[unit],
                                check=ends[1:])
            on = (chance > 0.5).astype(float).where(chance.notna())[ends[1:]]
        else:
            line = (bars.rolling(periods, min_periods=periods).mean() if method == "SMA"
                    else bars.ewm(span=periods, min_periods=periods, adjust=False).mean())
            on = (bars > line).astype(float)
        on = on.reindex(clean.index).ffill().fillna(0.0)
        kept += share * on.reindex(price.index).fillna(0.0)
    return kept


def trend_now(price, holding):
    """Each trend line's state at the last close: [(periods, slice, on, detail)], detail like '+3.2%' (close vs an
    SMA/EMA as of its last check) or '62% up' (BOCPD chance)."""

    clean = price.dropna()
    unit = holding.trend_unit if holding.trend_unit in DAYS_PER_PERIOD else "Day"
    out = []
    if clean.empty:
        return out
    ends = np.ones(len(clean), bool) if unit == "Day" else rebalance_flags(clean.index, _PERIOD_CODES[unit])
    bars = clean[ends]
    for periods, share in holding.trend_lines:
        on = bool(trend_share(clean, ((periods, 1.0),), holding.trend_method, unit).iloc[-1] > 0)
        if holding.trend_method == "BOCPD":
            from analysis import bocpd
            chance = bocpd.p_up(clean.pct_change(fill_method=None).iloc[1:], periods * DAYS_PER_PERIOD[unit],
                                check=ends[1:]).dropna()
            detail = f"{chance.iloc[-1] * 100:.0f}% up" if len(chance) else ""
        else:
            line = (bars.rolling(periods, min_periods=periods).mean() if holding.trend_method != "EMA"
                    else bars.ewm(span=periods, min_periods=periods, adjust=False).mean())
            value = line.iloc[-1] if len(line) else np.nan
            detail = f"{(clean.iloc[-1] / value - 1) * 100:+.1f}%" if pd.notna(value) and value > 0 else ""
        out.append((periods, share, on, detail))
    return out


def trend_label(holding, periods=None):
    """'200-day SMA', '10-month EMA', 'BOCPD 48-month'."""

    unit = (holding.trend_unit or "Day").lower()
    periods = periods if periods is not None else ", ".join(str(d) for d, _ in holding.trend_lines)
    if holding.trend_method == "BOCPD":
        return f"BOCPD {periods}-{unit}"
    return f"{periods}-{unit} {holding.trend_method}"


def trend_warmup(holding):
    """Trading days of history a holding's trend lines need before their first answer."""

    if not holding.trend_lines:
        return 0
    if holding.trend_method == "BOCPD":
        return BOCPD_WARMUP
    unit = DAYS_PER_PERIOD.get(holding.trend_unit, 1)
    return max(days for days, _ in holding.trend_lines) * unit + (unit if unit > 1 else 0)


def pyramid_share(price, kept, steps):
    """Livermore entry on a trend-line holding: the share of its weight built up so far (1 when ``steps`` is off).

    Each time the holding turns on (``kept`` goes from 0 to above 0) is an entry at that close: ``first`` % of the
    weight, then ``add`` % more each time the close is another ``step`` % above that entry close, never below it.
    It drops to 0 when every trend line is off.
    """

    if not steps:
        return pd.Series(1.0, index=price.index)
    units, _ = pyramid_units(price.to_numpy(dtype=float), (kept > 0).to_numpy(), *steps)
    return pd.Series(units, index=price.index)


# ------------------------------------------------------------------ prices
def _filled(series):
    """Prices carried over days the series did not trade (a holiday on its exchange), only inside its history."""

    first, last = series.first_valid_index(), series.last_valid_index()
    if first is None:
        return series
    inside = (series.index >= first) & (series.index <= last)
    return series.ffill(limit=5).where(inside)


def splice(primary, stand_ins):
    """``primary``'s daily returns where it has prices, and before that the first stand-in that has a return that
    day. Returns (price index starting at 1 the day before the first return, Series naming each day's source)."""

    index = primary.index
    primary = _filled(primary)
    returns = primary.pct_change(fill_method=None)
    source = pd.Series(np.where(returns.notna(), primary.name, None), index=index, dtype=object)
    first = primary.first_valid_index()
    # The first day of its own prices has no return of its own yet, so the stand-in covers that day too.
    before = (index <= first) if first is not None else np.ones(len(index), bool)
    for stand in stand_ins:
        if stand is None or stand.dropna().empty:
            continue
        r = _filled(stand.reindex(index)).pct_change(fill_method=None)
        fill = before & returns.isna().to_numpy() & r.notna().to_numpy()
        returns = returns.where(~fill, r)
        source = source.where(~fill, stand.name)
    start = returns.first_valid_index()
    if start is None:
        return pd.Series(np.nan, index=index), source
    position = index.get_loc(start)
    level = (1 + returns.fillna(0)).cumprod()
    level.iloc[:max(position - 1, 0)] = np.nan
    if position == 0:
        level = level / (1 + returns.iloc[0])
    last = primary.last_valid_index()
    return (level.where(index <= last) if last is not None else level), source


def build_prices(closes, spec):
    """Spliced price index per holding ticker, plus a table of where each ticker's history comes from."""

    prices, rows = {}, []
    for holding in spec.holdings:
        if holding.ticker in prices:
            continue
        own = closes[holding.ticker] if holding.ticker in closes else pd.Series(np.nan, index=closes.index)
        own = own.rename(holding.ticker)
        stands = [closes[s].rename(s) for s in holding.stand_ins if s in closes]
        level, source = splice(own, stands)
        prices[holding.ticker] = level
        own_start = own.first_valid_index()
        start = level.first_valid_index()
        used = [s for s in holding.stand_ins if (source == s).any()]
        rows.append({"Ticker": holding.ticker, "Own prices from": own_start, "With stand-ins from": start,
                     "Stand-ins used": ", ".join(used)})
    table = pd.DataFrame(prices, index=closes.index)
    # A day only a stand-in traded (gold futures on a day the ETFs have no close yet) is not a day of the
    # portfolio: left in, every holding would read as "no price" and the last targets would all be cash.
    own = [h.ticker for h in spec.holdings if h.ticker in closes]
    if own:
        last = closes[own].dropna(how="all").index.max()
        if pd.notna(last):
            table = table.loc[:last]
    return table, pd.DataFrame(rows)


# ------------------------------------------------------------------ rules
def ewma_vol(returns, span):
    return np.sqrt((returns ** 2).ewm(span=span, min_periods=span).mean() * TRADING_DAYS)


def warmup_days(spec):
    days = [trend_warmup(h) for h in spec.holdings]
    for sleeve in {spec.sleeve_of(h) for h in spec.holdings}:
        rule = spec.rule(sleeve)
        if rule.weighting == "Inverse volatility":
            days.append(INVERSE_VOL_SPAN)
        if rule.vol_target > 0:
            days.append(VOL_TARGET_SPAN + (INVERSE_VOL_SPAN if rule.weighting == "Inverse volatility" else 0))
    return max(days + [0])


def target_weights(prices, spec):
    """Target weight of each ticker decided at each close (the leverage applied), one column per ticker.

    Two rows of the same ticker in one sleeve add up; the same ticker in two sleeves adds up too.
    """

    returns = prices.pct_change(fill_method=None)
    total = pd.DataFrame(0.0, index=prices.index, columns=spec.tickers())
    sleeves = {}
    for holding in spec.holdings:
        sleeves.setdefault(spec.sleeve_of(holding), []).append(holding)
    for name, members in sleeves.items():
        rule = spec.rule(name)
        share = sum(h.weight for h in members)
        if share <= 0:
            continue
        tickers = [h.ticker for h in members]
        if rule.weighting == "Inverse volatility":
            vols = ewma_vol(returns[list(dict.fromkeys(tickers))], INVERSE_VOL_SPAN)
            inverse = (1 / vols).replace([np.inf], np.nan)
            base = pd.DataFrame({i: inverse[h.ticker] for i, h in enumerate(members)})
            base = base.div(base.sum(axis=1), axis=0)
        else:
            base = pd.DataFrame({i: pd.Series(h.weight / share, index=prices.index) for i, h in enumerate(members)})
        # Trend lines: each slice is kept only while the close is above its line; the rest goes to cash.
        for i, h in enumerate(members):
            if h.trend_lines:
                kept = trend_share(prices[h.ticker], h.trend_lines, h.trend_method, h.trend_unit)
                base[i] = base[i] * kept * pyramid_share(prices[h.ticker], kept, h.pyramid)
        base = base.fillna(0.0)
        if rule.vol_target > 0:
            book = sum((base[i].shift(1) * returns[h.ticker]).fillna(0) for i, h in enumerate(members))
            book = book.where(returns[tickers].notna().all(axis=1))
            book_vol = ewma_vol(book.to_frame("b"), VOL_TARGET_SPAN)["b"]
            scale = (rule.vol_target / book_vol).replace([np.inf], np.nan)
            cap = rule.max_exposure / base.sum(axis=1).replace(0, np.nan)
            base = base.mul(np.minimum(scale, cap).fillna(0), axis=0)
        for i, h in enumerate(members):
            total[h.ticker] += base[i] * share
    return total * spec.leverage


def rebalance_flags(index, freq):
    """True on the trading days the portfolio trades: every day, or the last trading day of each week/month/..."""

    if freq == "D":
        return np.ones(len(index), bool)
    period = {"W": "W-FRI", "M": "M", "Q": "Q", "Y": "Y"}[freq]
    days = pd.Series(index, index=index)
    last = days.groupby(index.to_period(period)).transform("max")
    flags = (days == last).to_numpy().copy()
    # The newest period may not be over yet: its last day so far trades only if the next weekday starts a new one.
    if len(index):
        flags[-1] = (index[-1] + pd.offsets.BDay(1)).to_period(period) != index[-1].to_period(period)
    return flags


def simulate(prices, cash, spec, start=None, skip_share=0.0, seed=0):
    """Daily returns of the portfolio, the weights held at each close (after trading) and the targets.

    ``skip_share``: miss that share of the rebalance days at random (a robustness test: trades that did not
    happen); ``seed`` picks which.

    ``cash``: daily T-bill return (a fraction per day) by date. ``start``: first day to hold anything; by
    default the first day every ticker has a price and every rule has its look-back.
    """

    targets = target_weights(prices, spec)
    ready = prices[spec.tickers()].notna().all(axis=1)
    if not ready.any():
        return pd.Series(dtype=float), pd.DataFrame(), targets, None
    first = ready.idxmax()
    position = prices.index.get_loc(first) + warmup_days(spec)
    if position >= len(prices.index) - 1:
        return pd.Series(dtype=float), pd.DataFrame(), targets, None
    begin = prices.index[position]
    if start is not None and pd.Timestamp(start) > begin:
        begin = prices.index[prices.index.searchsorted(pd.Timestamp(start))] if pd.Timestamp(start) <= prices.index[-1] else None
        if begin is None:
            return pd.Series(dtype=float), pd.DataFrame(), targets, None
    index = prices.index[prices.index >= begin]
    r = prices[targets.columns].pct_change(fill_method=None).reindex(index).fillna(0).to_numpy()
    c = cash.reindex(index).ffill().fillna(0).to_numpy()
    T = targets.reindex(index).fillna(0).to_numpy()
    flags = rebalance_flags(index, spec.rebalance)
    if skip_share > 0:
        flags = flags & (np.random.default_rng(seed).random(len(flags)) >= skip_share)
    held = np.zeros_like(T)
    out = np.zeros(len(index))
    h = T[0].copy()                                          # bought at the first day's close
    out[0] = -spec.cost * np.abs(h).sum()
    held[0] = h
    spread = spec.borrow_spread / TRADING_DAYS
    for t in range(1, len(index)):
        gross = h.sum()
        ret = (h * r[t]).sum() + max(1 - gross, 0) * c[t] - max(gross - 1, 0) * (c[t] + spread)
        value = 1 + ret
        h = h * (1 + r[t]) / value if value > 0 else h * 0
        cost = 0.0
        if flags[t]:
            target = T[t - 1]                                # decided at the previous close
            if np.abs(target - h).max() > spec.band:
                cost = spec.cost * np.abs(target - h).sum()
                h = target.copy()
        out[t] = ret - cost
        held[t] = h
    return (pd.Series(out, index=index), pd.DataFrame(held, index=index, columns=targets.columns), targets, begin)


def buy_and_hold(price, index):
    """Daily returns of holding ``price`` over ``index`` (0 on the first day)."""

    r = price.reindex(index).pct_change(fill_method=None).fillna(0)
    if len(r):
        r.iloc[0] = 0.0
    return r


# ------------------------------------------------------------------ results
def drawdown(returns):
    equity = (1 + returns).cumprod()
    return equity / equity.cummax().clip(lower=1) - 1


def yearly(returns):
    """Return and worst drawdown inside each calendar year (from the year's start or a later high), in %."""

    groups = returns.groupby(returns.index.year)
    return pd.DataFrame({
        "Return %": groups.apply(lambda s: (1 + s).prod() - 1) * 100,
        "Worst drawdown in the year %": groups.apply(lambda s: drawdown(s).min()) * 100,
    })


def stats(returns):
    """Headline numbers of a daily return series, or {} when it is too short."""

    returns = returns.dropna()
    if len(returns) < 20:
        return {}
    equity = (1 + returns).cumprod()
    years = len(returns) / TRADING_DAYS
    cagr = equity.iloc[-1] ** (1 / years) - 1 if equity.iloc[-1] > 0 else -1.0
    dd = drawdown(returns)
    by_year = yearly(returns)
    vol = returns.std() * np.sqrt(TRADING_DAYS)
    return {
        "From": returns.index[0], "To": returns.index[-1], "Years": years,
        "Return %/yr": cagr * 100, "Total return %": (equity.iloc[-1] - 1) * 100,
        "Max drawdown %": dd.min() * 100,
        "Worst year's drawdown %": by_year["Worst drawdown in the year %"].min(),
        "Worst year %": by_year["Return %"].min(),
        "Volatility %/yr": vol * 100,
        "Sharpe": returns.mean() / returns.std() * np.sqrt(TRADING_DAYS) if returns.std() > 0 else np.nan,
        "Return / max drawdown": cagr / -dd.min() if dd.min() < 0 else np.nan,
    }


def target_check(row, min_return, max_dd, max_year_dd):
    """Which of Kelvin's three targets a stats row meets: return above, both drawdowns smaller than the limits."""

    return {
        "Return": row.get("Return %/yr", np.nan) > min_return,
        "Max drawdown": row.get("Max drawdown %", np.nan) > -max_dd,
        "Yearly drawdown": row.get("Worst year's drawdown %", np.nan) > -max_year_dd,
    }


def next_rebalance_day(last_day, freq):
    """The calendar day of the next scheduled trade after ``last_day`` (a weekday; holidays not known)."""

    last_day = pd.Timestamp(last_day)
    if freq == "D":
        return last_day + pd.offsets.BDay(1)
    offset = {"W": pd.offsets.Week(weekday=4), "M": pd.offsets.BMonthEnd(), "Q": pd.offsets.BQuarterEnd(),
              "Y": pd.offsets.BYearEnd()}[freq]
    return offset.rollforward(last_day + pd.Timedelta(days=1))


# ------------------------------------------------------------------ presets
PYRAMID_COLUMNS = ["First buy %", "Each add %", "Add every +%"]
PYRAMID_DEFAULTS = (25.0, 25.0, 5.0)
TREND_COLUMNS = ["Trend line", "Trend period", "Period type"]
COLUMNS = ["Ticker", "Weight %", "Note", "Sizing", "Buy", *TREND_COLUMNS, *PYRAMID_COLUMNS, "Vola target %",
           "Max exposure %"]


def _blank(value):
    return value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() in ("", "None", "nan")


def trend_columns(row):
    """(method, period text, period type) of a row; tables from before the split ('Trend lines' = '200') read as SMA
    in days."""

    method, period, unit = row.get("Trend line"), row.get("Trend period"), row.get("Period type")
    if _blank(period) and not _blank(row.get("Trend lines")):
        period, unit = row.get("Trend lines"), "Day"
        method = "SMA" if _blank(method) else method
    method = None if _blank(method) else str(method).strip().upper()
    if not _blank(period) and method is None:
        method = "SMA"
    unit = str(unit).strip().title() if not _blank(unit) else "Day"
    return method, ("" if _blank(period) else period), unit
INVERSE_GROUP = "Inverse volatility"


def pyramid_steps(row):
    """A Pyramid row's (first %, each add %, add every +%), blanks and out-of-range values taking the defaults."""

    limits = [(5.0, 100.0), (5.0, 100.0), (0.5, 50.0)]
    steps = []
    for column, default, (low, high) in zip(PYRAMID_COLUMNS, PYRAMID_DEFAULTS, limits):
        value = pd.to_numeric(row.get(column), errors="coerce")
        steps.append(float(min(max(value, low), high)) if pd.notna(value) and value > 0 else default)
    return tuple(steps)


def spec_from_rows(rows, rebalance="W", leverage=1.0, cost=0.001, band=0.0):
    """A PortfolioSpec from one table of holdings (dicts with COLUMNS), and the rows left out or changed, and why.

    A "Fixed" row is a holding on its own: its weight as typed, its own volatility target. All "Inverse volatility"
    rows form one group: their weights add up to the group's share, which is split by 1 / each one's volatility;
    the group shares one volatility target (the first one given on those rows).
    """

    holdings, sleeves, notes = [], {}, []
    for i, row in enumerate(rows):
        ticker = str(row.get("Ticker") or "").strip().upper()
        if not ticker:
            continue
        weight = pd.to_numeric(row.get("Weight %"), errors="coerce")
        if pd.isna(weight) or weight <= 0:
            notes.append(f"{ticker} (no weight)")
            continue
        method, period, unit = trend_columns(row)
        try:
            lines = parse_trend_lines(period) if method else ()
        except ValueError as error:
            notes.append(f"{ticker} trend period ({error}; held without a trend line)")
            lines = ()
        if method and method not in TREND_METHODS:
            notes.append(f"{ticker} trend line '{method}' (use SMA, EMA or BOCPD; held without it)")
            lines = ()
        elif method and not lines and _blank(period):
            notes.append(f"{ticker} {method} (needs a Trend period; held without a trend line)")
        if unit not in DAYS_PER_PERIOD:
            notes.append(f"{ticker} period type '{unit}' (use Day, Week, Month, Quarter or Year; Day used)")
            unit = "Day"
        target = pd.to_numeric(row.get("Vola target %"), errors="coerce")
        cap = pd.to_numeric(row.get("Max exposure %"), errors="coerce")
        rule = SleeveRule(vol_target=float(target) / 100 if pd.notna(target) and target > 0 else 0.0,
                          max_exposure=float(cap) / 100 if pd.notna(cap) and cap > 0 else 1.0)
        sizing = row.get("Sizing", row.get("Weighting"))
        # Tables from before the Buy column had the pyramid as a sizing.
        buy = PYRAMID if sizing == PYRAMID else row.get("Buy")
        sizing = "Fixed" if sizing == PYRAMID else sizing
        steps = ()
        if buy == PYRAMID and not lines:
            notes.append(f"{ticker} pyramid (needs a trend line: each entry is the trend line turning on; held in full)")
        elif buy == PYRAMID:
            steps = pyramid_steps(row)
        if sizing == INVERSE_GROUP:
            sleeve = INVERSE_GROUP
            group = sleeves.setdefault(sleeve, SleeveRule(weighting=INVERSE_GROUP))
            if rule.vol_target > 0 and group.vol_target == 0:
                group.vol_target, group.max_exposure = rule.vol_target, rule.max_exposure
        else:
            sleeve = f"#{i}"
            sleeves[sleeve] = rule
        holdings.append(Holding(ticker=ticker, weight=float(weight) / 100, sleeve=sleeve, trend_lines=lines,
                                stand_ins=parse_stand_ins(row.get("Stand-ins")) or STAND_INS.get(ticker, ()), note=str(row.get("Note") or ""),
                                pyramid=steps, trend_method=method or "SMA", trend_unit=unit))
    spec = PortfolioSpec(holdings=holdings, sleeves=sleeves, rebalance=rebalance, leverage=leverage, cost=cost,
                         band=band)
    return spec, notes


def preset_rows(name):
    """A preset's holdings as table rows, every column filled."""

    blank = {"Sizing": "Fixed", "Buy": BUY_TREND,
             **{column: None for column in PYRAMID_COLUMNS}, "Trend line": None, "Trend period": "",
             "Period type": "Day", "Vola target %": 0.0, "Max exposure %": 100.0, "Stand-ins": "",
             "Note": ""}
    return [{column: {**blank, **row}[column] for column in COLUMNS} for row in PRESETS[name]["holdings"]]


def preset_spec(name, rebalance=None, leverage=None):
    data = PRESETS[name]
    spec, _ = spec_from_rows(preset_rows(name), rebalance=REBALANCE_CHOICES[rebalance or data["rebalance"]],
                             leverage=leverage if leverage is not None else data.get("leverage", 1.0),
                             band=data.get("band", 0.0))
    return spec


def _sma(period, unit="Day", method="SMA"):
    return {"Trend line": method, "Trend period": period, "Period type": unit}


_TWO_SLEEVE = {
    "holdings": [
        {"Ticker": "QQQ", "Weight %": 50.0, **_sma("200"), "Vola target %": 10.0, "Note": "Nasdaq-100"},
        {"Sizing": INVERSE_GROUP, "Ticker": "SPY", "Weight %": 50 / 3, **_sma("100"), "Stand-ins": "",
         "Note": "S&P 500"},
        {"Sizing": INVERSE_GROUP, "Ticker": "TLT", "Weight %": 50 / 3, **_sma("100"), "Stand-ins": "",
         "Note": "Long Treasuries"},
        {"Sizing": INVERSE_GROUP, "Ticker": "GLD", "Weight %": 50 / 3, **_sma("100"), "Stand-ins": "GC=F",
         "Note": "Gold (gold futures before 2004)"},
    ],
    "rebalance": "Weekly (Friday)",
    "band": 0.02,
}

_FIVE_ETF = [
    {"Ticker": "SPYM", "Weight %": 45.0, "Stand-ins": "SPY", "Note": "Base"},
    {"Ticker": "SPMO", "Weight %": 15.0, "Stand-ins": "MTUM", "Note": "Momentum"},
    {"Ticker": "AVUV", "Weight %": 20.0, "Stand-ins": "IJS", "Note": "Non-semi/AI"},
    {"Ticker": "SOXX", "Weight %": 10.0, "Stand-ins": "", "Note": "Semi and AI"},
    {"Ticker": "VXUS", "Weight %": 10.0, "Stand-ins": "VEU, EFA", "Note": "Non-US"},
]

PRESETS = {
    "Low drawdown (study): QQQ trend + risk parity": {**_TWO_SLEEVE, "leverage": 1.0},
    "Low drawdown (study) at 1.5x": {**_TWO_SLEEVE, "leverage": 1.5},
    "5-ETF mix": {"holdings": _FIVE_ETF, "rebalance": "Quarterly"},
    "5-ETF mix, each with 200-day trend": {
        "holdings": [{**row, **_sma("200")} for row in _FIVE_ETF], "rebalance": "Weekly (Friday)",
        "band": 0.02},
    "5-ETF mix, stepped trend (25% per line)": {
        "holdings": [{**row, **_sma("20, 50, 100, 200")} for row in _FIVE_ETF],
        "rebalance": "Weekly (Friday)", "band": 0.02},
    # BOCPD study 2026-12-01: 2014-26 12.3%/yr, -18.1% vs 9.4%, -18.0% with the 200-day line (gain from 2020, 2022,
    # 2025 only).
    "5-ETF mix, BOCPD trend (48 months, checked monthly), inverse volatility": {
        "holdings": [{**row, **_sma("48", "Month", "BOCPD"), "Sizing": INVERSE_GROUP} for row in _FIVE_ETF],
        "rebalance": "Weekly (Friday)", "band": 0.02},
    "60/40 SPY / IEF": {
        "holdings": [{"Ticker": "SPY", "Weight %": 60.0, "Stand-ins": "", "Note": "S&P 500"},
                     {"Ticker": "IEF", "Weight %": 40.0, "Stand-ins": "",
                      "Note": "7-10y Treasuries"}],
        "rebalance": "Monthly"},
}


# ------------------------------------------------------------------ robustness checks
def _path_stats(paths):
    """Return a year, worst fall and worst fall inside a 252-day block, for each row of daily returns (in %)."""

    equity = np.cumprod(1 + paths, axis=1)
    years = paths.shape[1] / TRADING_DAYS
    cagr = (np.clip(equity[:, -1], 1e-9, None) ** (1 / years) - 1) * 100
    peak = np.maximum.accumulate(np.maximum(equity, 1.0), axis=1)
    max_dd = (equity / peak - 1).min(axis=1) * 100
    whole = paths.shape[1] // TRADING_DAYS
    year_dd = max_dd.copy()
    if whole:
        blocks = paths[:, :whole * TRADING_DAYS].reshape(len(paths), whole, TRADING_DAYS)
        eq = np.cumprod(1 + blocks, axis=2)
        pk = np.maximum.accumulate(np.maximum(eq, 1.0), axis=2)
        year_dd = (eq / pk - 1).min(axis=2).min(axis=1) * 100
    return cagr, max_dd, year_dd


def monte_carlo(returns, n_paths=500, block=21, seed=0):
    """Block bootstrap: ``n_paths`` new histories as long as the real one, made of random ``block``-day pieces of it.

    The pieces keep a month of the real day-to-day pattern (calm and wild spells stay together); their order is new,
    so each path is one way the same days could have come. Returns a DataFrame with a row per path.
    """

    r = returns.dropna().to_numpy()
    n = len(r)
    if n < block * 4:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    pieces = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_paths, pieces))
    index = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_paths, -1)[:, :n]
    cagr, max_dd, year_dd = _path_stats(r[index])
    return pd.DataFrame({"Return %/yr": cagr, "Max drawdown %": max_dd, "Worst year's drawdown %": year_dd})


def monte_carlo_summary(paths, min_return, max_dd, max_year_dd):
    """Typical and bad-luck outcomes of the paths, and how often each target (and all three) was met."""

    if paths.empty:
        return {}
    meets = pd.DataFrame({
        "Return": paths["Return %/yr"] > min_return,
        "Max drawdown": paths["Max drawdown %"] > -max_dd,
        "Yearly drawdown": paths["Worst year's drawdown %"] > -max_year_dd,
    })
    return {
        "Return %/yr, median": paths["Return %/yr"].median(),
        "Return %/yr, bad 5%": paths["Return %/yr"].quantile(0.05),
        "Max drawdown %, median": paths["Max drawdown %"].median(),
        "Max drawdown %, bad 5%": paths["Max drawdown %"].quantile(0.05),
        "Worst year's drawdown %, median": paths["Worst year's drawdown %"].median(),
        "Worst year's drawdown %, bad 5%": paths["Worst year's drawdown %"].quantile(0.05),
        "Return target met %": meets["Return"].mean() * 100,
        "Max drawdown target met %": meets["Max drawdown"].mean() * 100,
        "Yearly drawdown target met %": meets["Yearly drawdown"].mean() * 100,
        "All three met %": meets.all(axis=1).mean() * 100,
    }


_REBALANCE_ORDER = ["D", "W", "M", "Q", "Y"]
_REBALANCE_NAMES = {code: name for name, code in REBALANCE_CHOICES.items()}


def _scaled_lines(lines, factor):
    return tuple((max(2, int(round(days * factor))), share) for days, share in lines)


def nearby_specs(spec):
    """Variants of ``spec`` a little away from the chosen settings: (name, spec) pairs; only rules the spec uses."""

    variants = []

    def clone(**changes):
        from copy import deepcopy
        new = deepcopy(spec)
        for key, value in changes.items():
            setattr(new, key, value)
        return new

    if any(h.trend_lines for h in spec.holdings):
        for factor, label in ((0.75, "Trend lines 25% shorter"), (1.25, "Trend lines 25% longer")):
            new = clone()
            for h in new.holdings:
                h.trend_lines = _scaled_lines(h.trend_lines, factor)
            variants.append((label, new))
        new = clone()
        for h in new.holdings:
            h.trend_lines = ()
        variants.append(("No trend lines", new))
    if any(rule.vol_target > 0 for rule in spec.sleeves.values()):
        for factor, label in ((0.75, "Vola targets 25% lower"), (1.25, "Vola targets 25% higher")):
            new = clone()
            for rule in new.sleeves.values():
                rule.vol_target *= factor
            variants.append((label, new))
    position = _REBALANCE_ORDER.index(spec.rebalance)
    for step in (-1, 1):
        if 0 <= position + step < len(_REBALANCE_ORDER):
            code = _REBALANCE_ORDER[position + step]
            variants.append((f"Rebalance {_REBALANCE_NAMES[code].split(' ')[0].lower()}", clone(rebalance=code)))
    variants.append(("Trading costs x3", clone(cost=spec.cost * 3 if spec.cost > 0 else 0.003)))
    return variants


# ------------------------------------------------------------------ tuning with a forward check, and swaps
TREND_FACTORS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
VOL_FACTORS = (0.5, 0.75, 1.0, 1.25, 1.5)
TUNE_REBALANCES = ("D", "W", "M")
OBJECTIVES = {
    "Return / max drawdown": lambda s: s["Return %/yr"] / -s["Max drawdown %"] if s["Max drawdown %"] < 0 else np.nan,
    "Sharpe": lambda s: s["Sharpe"],
    "Return %/yr": lambda s: s["Return %/yr"],
}


def adjusted_spec(spec, trend_factor=1.0, vol_factor=1.0, rebalance=None):
    """A copy of ``spec`` with every trend line's length and every volatility target scaled, and another schedule."""

    from copy import deepcopy
    new = deepcopy(spec)
    for h in new.holdings:
        h.trend_lines = _scaled_lines(h.trend_lines, trend_factor)
    for rule in new.sleeves.values():
        rule.vol_target *= vol_factor
    if rebalance:
        new.rebalance = rebalance
    return new


def tuning_grid(spec):
    """The settings the search tries: only the knobs this portfolio uses (trend lines, vol targets, schedule)."""

    trends = TREND_FACTORS if any(h.trend_lines for h in spec.holdings) else (1.0,)
    vols = VOL_FACTORS if any(rule.vol_target > 0 for rule in spec.sleeves.values()) else (1.0,)
    return [(t, v, r) for t in trends for v in vols for r in TUNE_REBALANCES]


def grid_returns(prices, cash, spec, start=None):
    """Daily returns of every grid setting over the whole history: {(trend x, vol x, rebalance): returns}."""

    out = {}
    for trend_factor, vol_factor, rebalance in tuning_grid(spec):
        returns = simulate(prices, cash, adjusted_spec(spec, trend_factor, vol_factor, rebalance), start=start)[0]
        if not returns.empty:
            out[(trend_factor, vol_factor, rebalance)] = returns
    return out


def _score(returns, objective):
    """The objective from the few numbers it needs (a fast stand-in for ``stats``)."""

    r = returns.dropna().to_numpy()
    if len(r) < 20:
        return np.nan
    equity = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.maximum(equity, 1.0))
    row = {"Return %/yr": (max(equity[-1], 1e-9) ** (TRADING_DAYS / len(r)) - 1) * 100,
           "Max drawdown %": (equity / peak - 1).min() * 100,
           "Sharpe": r.mean() / r.std() * np.sqrt(TRADING_DAYS) if r.std() > 0 else np.nan}
    return OBJECTIVES[objective](row)


def tune_and_forward(grid, spec, tune_end, objective="Return / max drawdown"):
    """Each grid setting scored on the tuning part (to ``tune_end``) and, separately, on the forward part after it,
    which the choice never saw. One row per setting, best tuning score first."""

    rows = []
    for (trend_factor, vol_factor, rebalance), returns in grid.items():
        tune, forward = returns.loc[:tune_end], returns.loc[tune_end:].iloc[1:]
        st, sf = stats(tune), stats(forward)
        if not st or not sf:
            continue
        rows.append({
            "Trend lines x": trend_factor, "Vola target x": vol_factor, "Rebalance": _REBALANCE_NAMES[rebalance],
            "As set": trend_factor == 1.0 and vol_factor == 1.0 and rebalance == spec.rebalance,
            "Tuning score": OBJECTIVES[objective](st), "Tuning return %/yr": st["Return %/yr"],
            "Tuning max drawdown %": st["Max drawdown %"],
            "Forward score": OBJECTIVES[objective](sf), "Forward return %/yr": sf["Return %/yr"],
            "Forward max drawdown %": sf["Max drawdown %"],
            "Forward worst year's drawdown %": sf["Worst year's drawdown %"],
        })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table["Tuning rank"] = table["Tuning score"].rank(ascending=False, method="min")
    table["Forward rank"] = table["Forward score"].rank(ascending=False, method="min")
    return table.sort_values("Tuning score", ascending=False).reset_index(drop=True)


def walk_forward(grid, objective="Return / max drawdown", min_years=5):
    """Anchored walk-forward: at the start of each calendar year, pick the grid setting with the best score on
    every earlier day, and take its returns for that year only. Returns (stitched daily returns, picks by year).

    The first ``min_years`` years are only for choosing. Switching settings at a year's start is not charged a
    trade of its own (the picked setting's own trades are).
    """

    if not grid:
        return pd.Series(dtype=float), pd.DataFrame()
    first = min(r.index[0] for r in grid.values())
    years = sorted({d.year for r in grid.values() for d in r.index})
    pieces, picks = [], []
    for year in years:
        if year < first.year + min_years:
            continue
        cutoff = pd.Timestamp(f"{year}-01-01")
        scores = {key: _score(r.loc[:cutoff - pd.Timedelta(days=1)], objective) for key, r in grid.items()}
        scores = {key: value for key, value in scores.items() if pd.notna(value)}
        if not scores:
            continue
        best = max(scores, key=scores.get)
        piece = grid[best].loc[str(year)]
        if piece.empty:
            continue
        pieces.append(piece)
        picks.append({"Year": str(year), "Trend lines x": best[0], "Vola target x": best[1],
                      "Rebalance": _REBALANCE_NAMES[best[2]], "Return %": ((1 + piece).prod() - 1) * 100})
    if not pieces:
        return pd.Series(dtype=float), pd.DataFrame()
    return pd.concat(pieces), pd.DataFrame(picks)


SIMILAR_FUNDS = {
    "QQQ": ["SPY", "VGT", "IWM"], "SPY": ["VTI", "RSP", "IWM"], "SPYM": ["VTI", "RSP"], "VOO": ["VTI", "RSP"],
    "IVV": ["VTI", "RSP"], "TLT": ["IEF", "EDV"], "IEF": ["TLT", "SHY"], "GLD": ["IAU", "SLV", "GC=F"],
    "SPMO": ["MTUM", "QQQ"], "MTUM": ["SPMO", "QQQ"], "AVUV": ["IJS", "VBR", "IWN"], "SOXX": ["SMH", "XSD"],
    "SMH": ["SOXX", "XSD"], "VXUS": ["VEU", "EFA", "ACWX"], "EFA": ["VEA", "VXUS"], "IWM": ["IJR", "VB"],
}


def swap_suggestions(spec):
    """'QQQ>SPY, QQQ>VGT, ...': similar funds to try in place of each holding (from a small built-in list)."""

    pairs = [f"{h.ticker}>{alt}" for h in spec.holdings for alt in SIMILAR_FUNDS.get(h.ticker, [])[:2]]
    return ", ".join(dict.fromkeys(pairs))


def parse_swaps(text):
    """'QQQ>SPY, TLT>IEF' -> [('QQQ', 'SPY'), ('TLT', 'IEF')]; '=' or '->' also work."""

    swaps = []
    for part in str(text or "").replace(";", ",").split(","):
        part = part.replace("->", ">").replace("=", ">")
        if ">" not in part:
            continue
        old, new = (side.strip().upper() for side in part.split(">", 1))
        if old and new and old != new:
            swaps.append((old, new))
    return list(dict.fromkeys(swaps))


def swapped_spec(spec, old, new):
    """A copy of ``spec`` with ``old`` replaced by ``new`` everywhere (no stand-ins: the new fund's own history)."""

    from copy import deepcopy
    out = deepcopy(spec)
    for h in out.holdings:
        if h.ticker == old:
            h.ticker, h.stand_ins = new, STAND_INS.get(new, ())
    return out
