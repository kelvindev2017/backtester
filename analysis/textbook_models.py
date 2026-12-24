"""Textbook fair values to set beside the Valuation Model: a two-stage discounted cash flow (DCF) and a residual
income model, both as taught in corporate finance and CFA texts.

Everything here is plain arithmetic on numbers passed in, so it can be tested without the internet. Money is per
share in the price's currency; rates and growth are in % a year.

- DCF (free cash flow to the firm): FCF = operating cash flow - capital spending + interest x (1 - tax), so it is the
  cash for lenders and shareholders together, as the WACC and the net debt taken off at the end assume. It grows at the stage-1 rate, fades in a straight line to the terminal rate,
  then grows at the terminal rate forever (Gordon growth). Each year is discounted at the WACC; the sum is the
  enterprise value, less net debt gives the equity value.
- Residual income (Edwards-Bell-Ohlson): value = book value today + the present value of the earnings above what
  shareholders require on the book (EPS - r x book), with book growing by retained earnings. After the forecast the
  residual income shrinks each year by the persistence factor (0 = gone, 1 = kept forever).
"""

import numpy as np
import pandas as pd

# Settings of the textbook models (Valuation Model tab, Textbook models settings). Growth sources: where stage-1
# growth comes from.
GROWTH_SOURCES = ["Model base growth", "Analysts' next-year EPS growth", "Typed in"]
TEXTBOOK_DEFAULTS = {
    "tb_growth_source": "Model base growth",
    "tb_growth": 10.0,            # typed-in stage-1 growth, % a year
    "tb_growth_cap": 25.0,        # stage-1 growth is held within +/- this, % a year
    "tb_high_years": 5,           # years at the stage-1 growth
    "tb_fade_years": 5,           # years fading in a straight line to the terminal growth
    "tb_terminal_growth": 2.5,    # long-run growth, % a year (textbooks: at most the economy's nominal growth)
    "tb_fcf_base": "Last 4 quarters",
    "tb_debt_spread": 1.5,        # cost of debt = N-year yield + this, % a year
    "tb_tax_rate": 21.0,          # tax rate for the debt's tax shield, %
    "tb_persistence": 0.6,        # residual income kept from one year to the next after the forecast (CFA: ~0.6)
}
FCF_BASES = ["Last 4 quarters", "Last 3 fiscal years' average"]

# Where each input comes from, for the colour code: report = brown, analyst = grey, model = default colour.
REPORT, ANALYST, MODEL = "report", "analyst", "model"


def growth_path(stage1, terminal, high_years, fade_years):
    """Growth in % for each forecast year: ``high_years`` at ``stage1``, then ``fade_years`` stepping in a straight
    line down (or up) to ``terminal``; the last year of the fade is at the terminal rate."""

    high_years, fade_years = int(max(high_years, 0)), int(max(fade_years, 0))
    path = [float(stage1)] * high_years
    for step in range(1, fade_years + 1):
        path.append(float(stage1) + (float(terminal) - float(stage1)) * step / fade_years)
    return path


def stage1_growth(source, model_growth, analyst_growth, typed, cap):
    """(stage-1 growth %, its colour kind, note): from the model's base growth, the analysts' next-year EPS growth or
    the typed-in figure, held within +/- ``cap``; falls back to the typed figure when the chosen one is missing."""

    chosen = {"Model base growth": (model_growth, MODEL), "Analysts' next-year EPS growth": (analyst_growth, ANALYST),
              "Typed in": (typed, MODEL)}.get(source, (typed, MODEL))
    value, kind = chosen
    note = ""
    if value is None or not np.isfinite(value):
        value, kind = typed, MODEL
        note = f"{source} is not available, so the typed-in growth is used."
    capped = float(np.clip(value, -cap, cap))
    if capped != value:
        note = (note + " " if note else "") + f"{value:+.1f}% is held at {capped:+.1f}% (growth cap)."
    return capped, kind, note


def cost_of_equity(yield_pct, erp_pct):
    """CAPM-style required return on the shares: the N-year yield + the stock's equity risk premium (the app's own,
    already scaled by beta), in %."""

    return float(yield_pct) + float(erp_pct)


def wacc(equity_value, debt, cost_equity, yield_pct, debt_spread, tax_rate):
    """(WACC %, cost of debt %, equity weight, debt weight): the market value of the shares and the book value of the
    debt weighted by size; debt costs the yield + a spread and its interest saves tax."""

    debt = max(float(debt), 0.0) if np.isfinite(debt) else 0.0
    total = float(equity_value) + debt
    cost_debt = float(yield_pct) + float(debt_spread)
    if not np.isfinite(total) or total <= 0:
        return float(cost_equity), cost_debt, 1.0, 0.0
    we, wd = float(equity_value) / total, debt / total
    return we * cost_equity + wd * cost_debt * (1 - tax_rate / 100), cost_debt, we, wd


def dcf_value(fcf0, growth, rate, terminal, net_debt):
    """Two-stage DCF per share. ``fcf0``: free cash flow per share over the last year; ``growth``: % per forecast year
    (growth_path); ``rate``: WACC %; ``terminal``: % growth after the forecast; ``net_debt``: per share.

    Returns a dict with the yearly table (Year, Growth %, FCF, Discount factor, PV), the terminal value, its present
    value, the enterprise value, the equity value per share and the share of the value from the terminal value, or
    a dict with ``error`` when the model cannot run (no positive FCF, WACC not above terminal growth).
    """

    if not np.isfinite(fcf0) or fcf0 <= 0:
        return {"error": "The free cash flow over the last year is not positive, so a DCF has nothing to grow."}
    if not np.isfinite(rate) or rate <= terminal + 0.5:
        return {"error": f"The WACC ({rate:.1f}%) must be above the terminal growth ({terminal:.1f}%) by at least 0.5 "
                         "points, or the terminal value is infinite."}
    r, rows, fcf = rate / 100, [], float(fcf0)
    for year, g in enumerate(growth, start=1):
        fcf *= 1 + g / 100
        factor = 1 / (1 + r) ** year
        rows.append({"Year": year, "Growth %": g, "FCF": fcf, "Discount factor": factor, "PV": fcf * factor})
    years = len(rows)
    tv = fcf * (1 + terminal / 100) / (r - terminal / 100)
    pv_tv = tv / (1 + r) ** years
    pv_sum = float(sum(row["PV"] for row in rows))
    ev = pv_sum + pv_tv
    net = float(net_debt) if np.isfinite(net_debt) else 0.0
    return {"table": pd.DataFrame(rows), "pv_sum": pv_sum, "terminal_value": tv, "pv_terminal": pv_tv,
            "enterprise": ev, "net_debt": net, "value": ev - net, "terminal_share": pv_tv / ev if ev > 0 else np.nan,
            "years": years, "last_fcf": fcf}


def residual_income_value(book0, eps1, growth, payout, rate, persistence):
    """Residual income value per share. ``book0``: book value per share today; ``eps1``: next year's EPS; ``growth``:
    % EPS growth for each later forecast year (the first entry is unused: year 1 is ``eps1``); ``payout``: share of
    EPS paid out (0-1); ``rate``: cost of equity %; ``persistence``: share of the last year's residual income kept
    each later year (0-1).

    Returns a dict with the yearly table (Year, Book start, EPS, Required, Residual income, Discount factor, PV), the
    present value of the fade after the forecast and the value per share, or ``error``.
    """

    if not np.isfinite(book0):
        return {"error": "No book value per share."}
    if not np.isfinite(eps1):
        return {"error": "No expected EPS for next year."}
    if not np.isfinite(rate) or rate <= 0:
        return {"error": "No cost of equity."}
    r, w = rate / 100, float(np.clip(persistence, 0.0, 1.0))
    keep = 1 - float(np.clip(payout, 0.0, 1.0)) if np.isfinite(payout) else 1.0
    rows, book, eps = [], float(book0), float(eps1)
    for year, g in enumerate(growth, start=1):
        if year > 1:
            eps *= 1 + g / 100
        required = r * book
        factor = 1 / (1 + r) ** year
        rows.append({"Year": year, "Book start": book, "EPS": eps, "Required": required,
                     "Residual income": eps - required, "Discount factor": factor, "PV": (eps - required) * factor})
        book += eps * keep
    if not rows:
        return {"error": "No forecast years."}
    years, last_ri = len(rows), rows[-1]["Residual income"]
    # RI_{T+1} = w RI_T, shrinking by w each year: worth w RI_T / (1 + r - w) at T.
    fade = w * last_ri / (1 + r - w) / (1 + r) ** years
    pv_sum = float(sum(row["PV"] for row in rows))
    return {"table": pd.DataFrame(rows), "book0": float(book0), "pv_sum": pv_sum, "pv_fade": fade,
            "value": float(book0) + pv_sum + fade, "years": years, "last_ri": last_ri, "payout": 1 - keep}


def per_share(amount, fx, shares):
    """A company total in its reporting currency as an amount per share in the price's currency."""

    if not (np.isfinite(amount) and np.isfinite(fx) and np.isfinite(shares)) or shares <= 0:
        return np.nan
    return float(amount) * float(fx) / float(shares)


def base_fcf(quarterly_fcf, yearly_fcf, choice):
    """(free cash flow over a year in the reporting currency, what it is): the last four quarters, or the average of
    the last three fiscal years; either falls back to the other when it lacks the data."""

    quarterly = pd.Series(quarterly_fcf, dtype=float).dropna().sort_index()
    yearly = pd.Series(yearly_fcf, dtype=float).dropna().sort_index()
    last4 = (float(quarterly.tail(4).sum()), "last 4 quarters") if len(quarterly) >= 4 else None
    avg3 = (float(yearly.tail(3).mean()), f"average of the last {min(len(yearly), 3)} fiscal years") if len(yearly) else None
    if choice == FCF_BASES[1]:
        return avg3 or last4 or (np.nan, "no free cash flow")
    if last4:
        return last4
    if len(yearly):
        return float(yearly.iloc[-1]), "last fiscal year (no quarterly cash flow)"
    return np.nan, "no free cash flow"


def base_interest(quarterly_fcf, yearly_fcf, quarterly_interest, yearly_interest, fcf_basis):
    """(interest a year inside the cash flow of ``base_fcf``, what it is): over the same quarters or fiscal years as the
    cash flow, else the last fiscal year that has it; 0 when no interest is reported."""

    clean = lambda series: pd.Series(series, dtype=float).dropna().sort_index().abs()
    quarterly, yearly = clean(quarterly_interest), clean(yearly_interest)
    if fcf_basis.startswith("last 4 quarters"):
        periods = pd.Series(quarterly_fcf, dtype=float).dropna().sort_index().tail(4).index
        same = quarterly[quarterly.index.isin(periods)]
        if len(same) == 4:
            return float(same.sum()), "last 4 quarters"
    elif fcf_basis.startswith("average"):
        periods = pd.Series(yearly_fcf, dtype=float).dropna().sort_index().tail(3).index
        same = yearly[yearly.index.isin(periods)]
        if len(same):
            return float(same.mean()), f"average of {len(same)} fiscal years"
    if len(yearly):
        return float(yearly.iloc[-1]), "last fiscal year"
    return 0.0, "none reported"


def payout_ratio(dividends, net_income):
    """Dividends paid / net income over the same period, held within 0-1; NaN when net income is not positive."""

    if not (np.isfinite(dividends) and np.isfinite(net_income)) or net_income <= 0:
        return np.nan
    return float(np.clip(abs(dividends) / net_income, 0.0, 1.0))


def _money(value, digits=2):
    return f"{value:,.{digits}f}" if np.isfinite(value) else "-"


def _signed(value):
    return f"({_money(value)})" if np.isfinite(value) and value < 0 else _money(value)


def dcf_equations(result, inputs):
    """The DCF as equations with the ticker's numbers, one line each."""

    if "error" in result:
        return [result["error"]]
    table, i = result["table"], inputs
    first = table.iloc[0]
    lines = [
        f"Cost of equity = yield + risk premium = {i['yield']:.2f}% + {i['erp']:.2f}% = {i['cost_equity']:.2f}%.",
        f"Cost of debt = yield + spread = {i['yield']:.2f}% + {i['debt_spread']:.2f}% = {i['cost_debt']:.2f}%.",
        f"WACC = E/(D+E) x cost of equity + D/(D+E) x cost of debt x (1 - tax) = {i['we']:.2f} x {i['cost_equity']:.2f}% "
        f"+ {i['wd']:.2f} x {i['cost_debt']:.2f}% x (1 - {i['tax_rate'] / 100:.2f}) = {i['wacc']:.2f}%.",
        f"FCF per share = (operating cash flow - capital spending) / shares + interest per share x (1 - tax) = "
        f"{_signed(i['fcf_after_interest'])} + {_money(i['interest'])} x (1 - {i['tax_rate'] / 100:.2f}) = {_money(i['fcf0'])} "
        f"({i['fcf_basis']}).",
        f"Year 1 FCF = {_money(i['fcf0'])} x (1 + {first['Growth %']:.1f}%) = {_money(first['FCF'])}; "
        f"PV = {_money(first['FCF'])} / (1 + {i['wacc']:.2f}%)^1 = {_money(first['PV'])}.",
        f"Growth: {i['high_years']} years at {i['stage1']:.1f}%, then {i['fade_years']} years fading to "
        f"{i['terminal']:.1f}%; the sum of the {result['years']} yearly PVs = {_money(result['pv_sum'])}.",
        f"Terminal value = FCF year {result['years']} x (1 + g) / (WACC - g) = {_money(result['last_fcf'])} x "
        f"(1 + {i['terminal']:.1f}%) / ({i['wacc']:.2f}% - {i['terminal']:.1f}%) = {_money(result['terminal_value'])}.",
        f"PV of terminal value = {_money(result['terminal_value'])} / (1 + {i['wacc']:.2f}%)^{result['years']} = "
        f"{_money(result['pv_terminal'])} ({result['terminal_share'] * 100:.0f}% of the enterprise value).",
        f"Enterprise value = {_money(result['pv_sum'])} + {_money(result['pv_terminal'])} = {_money(result['enterprise'])}.",
        f"Fair value = enterprise value - net debt = {_money(result['enterprise'])} - {_signed(result['net_debt'])} = "
        f"{_money(result['value'])}" + (" (negative net debt = more cash than debt)." if result['net_debt'] < 0 else "."),
    ]
    return lines


def residual_income_equations(result, inputs):
    """The residual income model as equations with the ticker's numbers, one line each."""

    if "error" in result:
        return [result["error"]]
    table, i = result["table"], inputs
    first = table.iloc[0]
    w = i["persistence"]
    lines = [
        f"Cost of equity r = yield + risk premium = {i['yield']:.2f}% + {i['erp']:.2f}% = {i['cost_equity']:.2f}%.",
        f"Book value today B0 = shareholders' equity / shares = {_money(result['book0'])}.",
        f"Year 1 residual income = EPS1 - r x B0 = {_money(first['EPS'])} - {i['cost_equity']:.2f}% x "
        f"{_money(first['Book start'])} = {_money(first['Residual income'])}; PV = {_money(first['PV'])}.",
        f"Book grows by retained EPS: B(t) = B(t-1) + EPS(t) x (1 - payout {result['payout'] * 100:.0f}%).",
        f"EPS grows {i['high_years']} years at {i['stage1']:.1f}%, then fades to {i['terminal']:.1f}%; the sum of the "
        f"{result['years']} yearly PVs = {_money(result['pv_sum'])}.",
        f"After year {result['years']}: residual income shrinks by the persistence w each year, worth w x RI / "
        f"(1 + r - w) = {w:.2f} x {_money(result['last_ri'])} / (1 + {i['cost_equity']:.2f}% - {w:.2f}), "
        f"PV = {_money(result['pv_fade'])}.",
        f"Fair value = B0 + PV of residual income + PV after the forecast = {_money(result['book0'])} + "
        f"{_money(result['pv_sum'])} + {_money(result['pv_fade'])} = {_money(result['value'])}.",
    ]
    return lines


def summary_table(close, rows):
    """Fair value and gap to the close per model. ``rows``: (name, value) pairs."""

    out = []
    for name, value in rows:
        gap = (value / close - 1) * 100 if np.isfinite(value) and np.isfinite(close) and close > 0 else np.nan
        out.append({"Model": name, "Fair value": value, "vs close %": gap})
    return pd.DataFrame(out)
