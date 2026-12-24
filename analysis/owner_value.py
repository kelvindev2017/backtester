"""Owner-earnings value: what a share is worth from the cash its owners could take out, never calibrated to its price.

The market premium model asks whether a stock is cheap against how the market usually prices it; if the market
overpaid for years, it learns that as normal. This model is the second opinion. It never sees the price:

    owner earnings = net income + depreciation and other non-cash charges
                     - upkeep spending - extra working capital that inflation needs

(Buffett's definition, Berkshire Hathaway's 1986 letter.) Upkeep is not reported, so it is estimated: depreciation is
what the assets once cost, and replacing them costs more by the inflation over their age,

    upkeep = depreciation x (1 + inflation) ^ average age,   average age = accumulated depreciation / depreciation

and never more than the company really spends (3-year average). Stock pay is not added back: it is a cost.

The value is the payouts to owners, discounted. Growth has to be paid for: payout = 1 - growth / return on capital, so
growth adds value only while the return beats the required one. Growth fades with the app's half-life rule and the
return on capital drifts towards the required return (competition).

The bear and bull cases move the owner margin by its own past swings, so an unpredictable business gets a wide range
and needs a lower price to count as cheap. Cheap = the close is below the bear value.

Data. ``filing_states`` reads SEC Company Facts as they stood on each filing date: a figure counts from the day after
it was filed, and a later restatement only from its own filing. That is what makes the history testable.
"""

import numpy as np
import pandas as pd

from analysis.valuation_model import growth_half_life

OWNER_DEFAULTS = {
    "ov_equity_premium": 4.5,      # required return = N-year yield + this, points
    "ov_min_return": 8.0,          # but never below this, %: a near-zero yield must not make everything look cheap
    "ov_inflation": 2.5,           # expected inflation, % a year; also the growth for ever
    "ov_growth_cap": 25.0,         # starting growth at most this, % a year
    "ov_growth_swing": 50.0,       # bear / bull: growth less / more by this share of itself, %
    "ov_margin_swing": 1.0,        # bear / bull: owner margin less / more by this many standard deviations
    "ov_roic_cap": 40.0,           # return on new capital at most this, %
    "ov_roic_half_life": 10.0,     # years for half of the return above the required one to be competed away
}
YEARS = 20                         # explicit forecast years before the steady state
CASES = ("bear", "base", "bull")
ZONES = {"cheap": "Cheap", "fair": "Fair", "full": "Full price", "expensive": "Expensive"}
MIN_MARGIN_YEARS = 3               # yearly owner margins needed before a range can be set
TOLERANCE_DAYS = 12                # 52/53-week years: a year-ago period may start or end this many days off

FLOWS = {
    "Net_Income": ["NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss"],
    "Revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "RevenueFromContractWithCustomerIncludingAssessedTax",
                "Revenues", "SalesRevenueNet", "SalesRevenueGoodsNet", "RegulatedAndUnregulatedOperatingRevenue",
                # Labels of one kind of business, from before the 2018 revenue rules.
                "SalesRevenueServicesNet", "HealthCareOrganizationRevenue", "RefiningAndMarketingRevenue",
                "FoodAndBeverageRevenue", "OilAndGasRevenue", "UtilityRevenue", "ElectricUtilityRevenue"],
    "DA": ["DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet",
           "DepreciationAndAmortization", "DepreciationAmortizationAndOther"],
    "Depreciation": ["Depreciation", "DepreciationNonproduction"],
    "Amortization": ["AmortizationOfIntangibleAssets", "AmortizationOfAcquiredIntangibleAssets"],
    "CapEx": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsForAdditionsToPropertyPlantAndEquipment",
              "PaymentsToAcquireOtherPropertyPlantAndEquipment"],
    # One figure for everything, software included (some companies give it instead of the parts).
    "All_CapEx": ["PaymentsToAcquireProductiveAssets", "PaymentsForCapitalImprovements"],
    "Software": ["PaymentsForSoftware", "PaymentsToDevelopSoftware", "PaymentsToAcquireSoftware"],
    # Oil and gas producers report drilling apart from other plant; it is added to CapEx.
    "Drilling": ["PaymentsToExploreAndDevelopOilAndGasProperties", "PaymentsToAcquireOilAndGasPropertyAndEquipment",
                 "PaymentsToAcquireOilAndGasProperty"],
    "Impairment": ["GoodwillImpairmentLoss", "GoodwillAndIntangibleAssetImpairment"],
    "Gross_Profit": ["GrossProfit"],
    "Cost": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
}
BALANCES = {
    "PPE": ["PropertyPlantAndEquipmentNet",
            "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAfterAccumulatedDepreciationAndAmortization",
            "PublicUtilitiesPropertyPlantAndEquipmentNet", "OilAndGasPropertySuccessfulEffortMethodNet",
            "OilAndGasPropertyFullCostMethodNet"],
    "Accumulated_Depreciation": [
        "AccumulatedDepreciationDepletionAndAmortizationPropertyPlantAndEquipment",
        "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAccumulatedDepreciationAndAmortization",
        "PublicUtilitiesPropertyPlantAndEquipmentAccumulatedDepreciation"],
    "Receivables": ["AccountsReceivableNetCurrent", "ReceivablesNetCurrent"],
    "Inventory": ["InventoryNet"],
    "Payables": ["AccountsPayableCurrent", "AccountsPayableAndAccruedLiabilitiesCurrent"],
    "Cash": ["CashCashEquivalentsAndShortTermInvestments", "CashAndCashEquivalentsAtCarryingValue"],
    "Debt": ["DebtLongtermAndShorttermCombinedAmount", "LongTermDebt", "LongTermDebtNoncurrent"],
}
# Labels nest (a total and its parts can both be tagged): for these fields the largest is the total. For the others
# the first label that has a figure is used.
LARGEST = {"Revenue", "DA", "CapEx", "All_CapEx", "Drilling", "Cost", "PPE", "Accumulated_Depreciation", "Debt"}
SHARES = ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]
EPS = ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted", "EarningsPerShareBasic"]
FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A", "10-KT", "10-QT"}
FIELDS = [*FLOWS, *BALANCES, "Shares"]


def owner_params(overrides=None):
    """The default settings with ``overrides`` on top; unknown keys are ignored."""

    params = dict(OWNER_DEFAULTS)
    params.update({key: value for key, value in (overrides or {}).items() if key in params and value is not None})
    return params


# --- Results as they stood on each filing date -----------------------------------------------------------------------

def _entries(company_facts, tag, unit, spans):
    """Usable facts of one tag; ``spans``: whether they cover a period (a few filings tag one without its start)."""

    rows = company_facts.get("facts", {}).get("us-gaap", {}).get(tag, {}).get("units", {}).get(unit, [])
    for row in rows:
        if row.get("form") not in FORMS or row.get("val") is None or not row.get("end") or not row.get("filed"):
            continue
        if bool(row.get("start")) != spans:
            continue
        start = pd.Timestamp(row["start"]) if spans else None
        yield row["filed"], start, pd.Timestamp(row["end"]), float(row["val"])


def _near(a, b):
    return abs((a - b).days) <= TOLERANCE_DAYS


def trailing_year(periods, end):
    """The twelve months to ``end`` from the reported ``periods`` ({(start, end): value}): the fiscal year itself, or
    last fiscal year + this year to date - last year to date, or four single quarters. NaN when it cannot be built."""

    ending = {start: value for (start, stop), value in periods.items() if stop == end}
    for start, value in ending.items():
        if 340 <= (end - start).days <= 385:
            return value
    year = pd.DateOffset(years=1)
    for start in sorted(ending):  # the longest year-to-date period first
        if (end - start).days > 300:
            continue
        before = [value for (s, e), value in periods.items() if _near(s, start - year) and _near(e, end - year)]
        full = [value for (s, e), value in periods.items()
                if 340 <= (e - s).days <= 385 and _near(e, start - pd.Timedelta(days=1))]
        if before and full:
            return full[-1] + ending[start] - before[-1]
    total, stop = 0.0, end
    for _ in range(4):
        found = [(s, value) for (s, e), value in periods.items() if _near(e, stop) and 75 <= (e - s).days <= 100]
        if not found:
            return np.nan
        start, value = found[-1]
        total, stop = total + value, start - pd.Timedelta(days=1)
    return total


def _latest_year(periods, end, max_days=460):
    """The last full fiscal year ending at most ``max_days`` before ``end`` (a figure only given once a year)."""

    years = [(e, value) for (s, e), value in periods.items()
             if 340 <= (e - s).days <= 385 and 0 <= (end - e).days <= max_days]
    return max(years)[1] if years else np.nan


def filing_states(company_facts):
    """One row per 10-Q or 10-K, indexed by filing date: the twelve months to its period end and the balance sheet,
    from the figures filed by that date only. Columns: Period_End, FIELDS."""

    filed_on = {}
    for group, unit in [(FLOWS, "USD"), (BALANCES, "USD"), ({"Shares": SHARES}, "shares"),
                        ({"EPS": EPS}, "USD/shares")]:
        for field, tags in group.items():
            for tag in tags:
                for filed, start, end, value in _entries(company_facts, tag, unit, group is not BALANCES):
                    filed_on.setdefault(filed, []).append((field, tag, start, end, value))
    known = {}
    rows, last_end = {}, None
    for filed in sorted(filed_on):
        for field, tag, start, end, value in filed_on[filed]:
            known.setdefault((field, tag), {})[(start, end)] = value
        ends = [end for (field, _), periods in known.items() if field == "Net_Income" for (_, end) in periods]
        if not ends:
            continue
        end = max(ends)
        # An amendment of an old period changes what is known, but the state is still the latest period's.
        if last_end is not None and end < last_end:
            continue
        last_end = end
        rows[pd.Timestamp(filed)] = {"Period_End": end, **_state(known, end)}
    if not rows:
        return pd.DataFrame(columns=["Period_End", *FIELDS])
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def _shares(known, end):
    """Diluted shares of the period ending ``end``: as reported, else net income / earnings per share, else the last
    count of the half year before."""

    for tag in SHARES:
        # The shortest period ending there: a quarter's average is closer to today's count than a year's.
        dated = [((e - s).days, value) for (s, e), value in known.get(("Shares", tag), {}).items()
                 if _near(e, end) and value > 0]
        if dated:
            return min(dated)[1]
    for tag in EPS:
        for (s, e), eps in sorted(known.get(("EPS", tag), {}).items(), key=lambda item: item[0][0], reverse=True):
            income = [known[("Net_Income", t)][(s, e)] for t in FLOWS["Net_Income"] if (s, e) in known.get(("Net_Income", t), {})]
            if e == end and abs(eps) >= 0.05 and income and income[0] / eps > 0:
                return income[0] / eps
    for tag in SHARES:
        dated = [(e, value) for (s, e), value in known.get(("Shares", tag), {}).items()
                 if 0 <= (end - e).days <= 200 and (e - s).days <= 100 and value > 0]
        if dated:
            return max(dated)[1]
    return np.nan


def _state(known, end):
    state = {}
    pick = lambda field, values: (max(values) if field in LARGEST else values[0]) if values else np.nan
    for field, tags in FLOWS.items():
        found = []
        for read in (trailing_year, _latest_year):
            values = [read(known[(field, tag)], end) for tag in tags if (field, tag) in known]
            found = [value for value in values if np.isfinite(value)]
            if found:
                break
        state[field] = pick(field, found)
    for field, tags in BALANCES.items():
        dated = {tag: [(e, value) for (_, e), value in known.get((field, tag), {}).items() if 0 <= (end - e).days <= 460]
                 for tag in tags}
        latest = [max(rows) for rows in dated.values() if rows]
        newest = max((day for day, _ in latest), default=None)
        state[field] = pick(field, [value for day, value in latest if day == newest])
    state["Shares"] = _shares(known, end)
    return state


STATEMENT_ROWS = {
    "Net_Income": ("income", ["Net Income Common Stockholders", "Net Income"]),
    "Revenue": ("income", ["Total Revenue", "Operating Revenue"]),
    "Gross_Profit": ("income", ["Gross Profit"]),
    "Cost": ("income", ["Cost Of Revenue", "Reconciled Cost Of Revenue"]),
    "DA": ("cash", ["Depreciation And Amortization", "Depreciation Amortization Depletion"]),
    "Amortization": ("cash", ["Amortization Of Intangibles", "Amortization Cash Flow"]),
    "CapEx": ("cash", ["Purchase Of PPE", "Capital Expenditure"]),
    "PPE": ("balance", ["Net PPE"]),
    "Accumulated_Depreciation": ("balance", ["Accumulated Depreciation"]),
    "Receivables": ("balance", ["Accounts Receivable", "Receivables"]),
    "Inventory": ("balance", ["Inventory"]),
    "Payables": ("balance", ["Accounts Payable", "Payables"]),
    "Cash": ("balance", ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"]),
    "Debt": ("balance", ["Total Debt"]),
}


def statement_states(income, cash, balance, fx, shares, filed_after=90):
    """The same table from Yahoo's yearly statements (one row per item, one column per fiscal year), for a company
    without SEC quarterly filings. ``fx`` turns the reporting currency into the price's; ``shares``: the count the
    price is per. The filing date is not known: ``filed_after`` days after the year end are assumed."""

    frames = {"income": income, "cash": cash, "balance": balance}
    columns = {}
    for field, (name, labels) in STATEMENT_ROWS.items():
        frame = frames[name]
        for label in labels:
            if frame is not None and label in frame.index:
                line = frame.loc[label]
                line = pd.to_numeric(line.iloc[0] if isinstance(line, pd.DataFrame) else line, errors="coerce").dropna()
                if len(line):
                    columns[field] = pd.Series(line.to_numpy(dtype=float) * fx, index=pd.to_datetime(line.index))
                    break
    if "Net_Income" not in columns or "Revenue" not in columns:
        return pd.DataFrame(columns=["Period_End", *FIELDS])
    out = pd.DataFrame(columns).reindex(columns=FIELDS).sort_index().dropna(subset=["Net_Income", "Revenue"])
    out["Shares"] = float(shares)
    out.insert(0, "Period_End", out.index)
    out.index = out.index + pd.Timedelta(days=filed_after)
    return out


def current_shares(states, splits):
    """Share counts on today's split basis: a count filed before a split is multiplied by it. Counts filed in
    thousands or millions are put on the scale of the typical one."""

    shares = pd.to_numeric(states["Shares"], errors="coerce").astype(float)
    if splits is not None:
        for day, ratio in pd.Series(splits, dtype=float).items():
            day = pd.Timestamp(day)
            day = (day.tz_localize(None) if day.tzinfo else day).normalize()
            if np.isfinite(ratio) and ratio > 0:
                shares = shares.where(states.index >= day, shares * ratio)
    typical = shares.median()
    if np.isfinite(typical) and typical > 0:
        gap = np.log10(typical / shares)
        shares = shares * 1000.0 ** np.trunc((gap + np.sign(gap) * 0.5) / 3)
    return shares


# --- Owner earnings --------------------------------------------------------------------------------------------------

def owner_earnings(states, params=None):
    """Owner earnings and what they rest on, per row of ``states`` (totals in the reporting currency)."""

    inflation = owner_params(params)["ov_inflation"] / 100
    out = pd.DataFrame(index=states.index)
    column = lambda name: pd.to_numeric(states[name], errors="coerce").astype(float) if name in states else pd.Series(np.nan, index=states.index)
    amortization = column("Amortization").fillna(0)
    depreciation = column("Depreciation")
    charges = column("DA").combine_first(depreciation + amortization)
    # The wear of the physical assets; the amortization of bought brands and patents needs no replacing.
    depreciation = depreciation.combine_first((charges - amortization).where(lambda left: left > 0, charges))
    age = (column("Accumulated_Depreciation").abs() / depreciation.where(depreciation > 0)).clip(0, 25)
    replacement = depreciation * (1 + inflation) ** age.fillna(8)
    parts = pd.concat([column(name).abs() for name in ("CapEx", "Drilling", "Software")], axis=1).sum(axis=1, min_count=1)
    capex = pd.concat([parts, column("All_CapEx").abs()], axis=1).max(axis=1)
    normal_capex = _yearly_mean(capex, states, 3)
    # Spending far below the wear means part of it sits under a label this reader does not know: trust the wear.
    normal_capex = normal_capex.where(~(normal_capex < 0.4 * depreciation))
    upkeep = pd.concat([replacement, normal_capex], axis=1).min(axis=1)
    working = column("Receivables").fillna(0) + column("Inventory").fillna(0) - column("Payables").fillna(0)
    out["revenue"] = column("Revenue")
    out["net_income"] = column("Net_Income")
    out["charges"] = charges + column("Impairment").fillna(0).clip(lower=0)
    out["depreciation"], out["asset_age"], out["replacement"] = depreciation, age, replacement
    out["capex"], out["upkeep"] = capex, upkeep
    out["working_capital"] = working
    out["inflation_working"] = inflation * working.clip(lower=0)
    out["owner_earnings"] = out["net_income"] + out["charges"] - upkeep - out["inflation_working"]
    out["owner_margin"] = (out["owner_earnings"] / out["revenue"].where(out["revenue"] > 0)) * 100
    gross = column("Gross_Profit").combine_first(out["revenue"] - column("Cost"))
    out["gross_margin"] = gross / out["revenue"].where(out["revenue"] > 0) * 100
    # Owners' return on the plant and working capital in use. Lenders pay for part of it, up to half here, as they
    # would for new plant; bought goodwill stays out: growing does not need it again (Buffett's 1983 letter).
    out["net_debt"] = column("Debt").fillna(0) - column("Cash").fillna(0)
    capital = column("PPE") + working
    owners = pd.concat([capital - out["net_debt"].clip(lower=0), capital * 0.5], axis=1).max(axis=1)
    floor = 0.02 * out["revenue"]  # next to no capital: the return is capped anyway
    out["capital"] = pd.concat([owners, floor], axis=1).max(axis=1).where(capital.notna())
    out["roic"] = out["owner_earnings"] / out["capital"] * 100
    return out.replace([np.inf, -np.inf], np.nan)


def _year_back(states, position, years):
    """The row of ``states`` whose period ended ``years`` years before row ``position``'s, or None."""

    ends = pd.DatetimeIndex(states["Period_End"])
    target = ends[position] - pd.DateOffset(years=years)
    gaps = np.abs((ends[:position + 1] - target).days)
    nearest = np.flatnonzero(gaps == gaps.min())[-1]
    return int(nearest) if gaps[nearest] <= 25 else None


def _yearly_mean(series, states, years):
    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    for position in range(len(values)):
        back = [_year_back(states, position, k) for k in range(years)]
        found = [values[b] for b in back if b is not None and np.isfinite(values[b])]
        out[position] = np.mean(found) if found else np.nan
    return pd.Series(out, index=series.index)


def value_inputs(states, params=None):
    """What the valuation needs on each filing date, from that filing and the ones before it: owner earnings, their
    normal margin and its past swing, revenue growth, the return on capital and the growth half-life."""

    params = owner_params(params)
    out = owner_earnings(states, params)
    margins, revenue = out["owner_margin"].to_numpy(dtype=float), out["revenue"].to_numpy(dtype=float)
    average, swing, count, growth = (np.full(len(out), np.nan) for _ in range(4))
    for position in range(len(out)):
        back = {k: _year_back(states, position, k) for k in range(6)}
        past = [margins[b] for b in back.values() if b is not None and np.isfinite(margins[b])]
        count[position] = len(past)
        if len(past) >= MIN_MARGIN_YEARS:
            average[position], swing[position] = np.mean(past), np.std(past, ddof=1)
        for k in (5, 4, 3):  # the longest span up to five years
            if back[k] is not None and revenue[back[k]] > 0 and revenue[position] > 0:
                growth[position] = ((revenue[position] / revenue[back[k]]) ** (1 / k) - 1) * 100
                break
    out["margin_average"], out["margin_swing"], out["margin_years"], out["growth"] = average, swing, count, growth
    # Halfway between today and the last years: a peak or a slump is not taken as normal, nor is a real change ignored.
    out["margin_normal"] = (out["owner_margin"] + out["margin_average"]) / 2
    out["half_life"] = [growth_half_life(margin, {}) for margin in out["gross_margin"]]
    return out


# --- Value -----------------------------------------------------------------------------------------------------------

def required_return(yield_pct, params=None):
    """What owners ask, % a year: the long yield plus the risk premium, never below the floor."""

    params = owner_params(params)
    base = yield_pct if yield_pct is not None and np.isfinite(yield_pct) else 0.0
    return max(base + params["ov_equity_premium"], params["ov_min_return"])


def multiple(growth, roic, required, half_life, params=None, years=YEARS):
    """Value per 1 of owner earnings before growth spending (all rates in % a year).

    Each year the earnings grow, and growth / return on capital of them goes back into the business. Growth above the
    long-run rate halves every ``half_life`` years; the return on capital drifts to the required return.
    """

    params = owner_params(params)
    r, end = required / 100, min(params["ov_inflation"], required - 1.0) / 100
    start = growth / 100
    top = min(roic, params["ov_roic_cap"]) / 100
    top = max(top, 0.01)
    growth_in = lambda year: end + (start - end) * 0.5 ** (max(year - 1, 0) / max(half_life, 0.05))
    return_in = lambda year: r + (top - r) * 0.5 ** (year / max(params["ov_roic_half_life"], 0.05))
    # Below -1 (raising more than a year's earnings to grow) says more about a bad input than about the business.
    payout = lambda year: float(np.clip(1 - growth_in(year + 1) / max(return_in(year), 0.01), -1.0, 1.5))
    value, earnings = 0.0, 1.0
    for year in range(1, years + 1):
        earnings *= 1 + growth_in(year)
        value += earnings * payout(year) / (1 + r) ** year
    steady = earnings * (1 + end) * (1 - end / max(return_in(years), end + 0.01)) / (r - end)
    return max(value + steady / (1 + r) ** years, 0.0)


def _cases(row, params):
    swing = max(row["margin_swing"], 0.05 * abs(row["margin_normal"])) * params["ov_margin_swing"]
    growth = float(np.clip(row["growth"], -20.0, params["ov_growth_cap"]))
    step = max(abs(growth), 2.0) * params["ov_growth_swing"] / 100
    for name, sign in zip(CASES, (-1, 0, 1)):
        yield name, row["margin_normal"] + sign * swing, growth + sign * step


def value_point(row, yield_pct, params=None, required=None):
    """Bear, base and bull value per share for one row of ``value_inputs`` (with ``shares``) at a long yield; NaN when
    an input is missing. A case that loses money is worth 0."""

    params = owner_params(params)
    needed = ["revenue", "margin_normal", "margin_swing", "growth", "roic", "shares"]
    if any(not np.isfinite(row.get(name, np.nan)) for name in needed) or row["shares"] <= 0:
        return {name: np.nan for name in CASES}
    required = required_return(yield_pct, params) if required is None else required
    out = {}
    for name, margin, growth in _cases(row, params):
        earnings = row["revenue"] * margin / 100 / row["shares"]
        # The return on capital moves with the margin it is earned from.
        roic = row["roic"] * margin / row["owner_margin"] if row["owner_margin"] > 0 else row["roic"]
        out[name] = earnings * multiple(growth, roic, required, row["half_life"], params) if earnings > 0 else 0.0
    out["bear"], out["base"], out["bull"] = sorted(out.values())  # growth below its cost of capital turns the order round
    return out


def zone(close, values):
    """Where the close sits: cheap (below bear), fair (bear to base), full (base to bull) or expensive (above bull)."""

    if not all(np.isfinite(value) for value in [close, *(values[name] for name in CASES)]):
        return None
    return ("cheap" if close < values["bear"] else "fair" if close <= values["base"]
            else "full" if close <= values["bull"] else "expensive")


def expected_return(row, close, params=None):
    """The yearly return at which the base value equals the close, in % (1 to 40), or NaN."""

    if not (np.isfinite(close) and close > 0):
        return np.nan
    price_at = lambda rate: value_point(row, None, params, required=rate)["base"]
    low, high = owner_params(params)["ov_inflation"] + 1.5, 40.0
    if not np.isfinite(price_at(low)) or price_at(low) < close:
        return np.nan
    if price_at(high) > close:
        return high
    for _ in range(50):
        middle = (low + high) / 2
        low, high = (middle, high) if price_at(middle) > close else (low, middle)
    return (low + high) / 2


def implied_growth(row, close, yield_pct, params=None):
    """The starting growth the close needs in the base case, % a year (up to 100); NaN when growth cannot do it (the
    business earns less on new capital than owners ask, so growing adds nothing, or no growth is enough)."""

    params = owner_params(params)
    if not np.isfinite(value_point(row, yield_pct, params)["base"]) or not close > 0:
        return np.nan
    earnings = row["revenue"] * row["margin_normal"] / 100 / row["shares"]
    if earnings <= 0:
        return np.nan
    roic = row["roic"] * row["margin_normal"] / row["owner_margin"] if row["owner_margin"] > 0 else row["roic"]
    required = required_return(yield_pct, params)
    worth = lambda growth: earnings * multiple(growth, roic, required, row["half_life"], params)
    grid = np.arange(-20.0, 100.5, 0.5)
    values = np.array([worth(growth) for growth in grid])
    above = np.flatnonzero(values >= close)
    if not len(above) or values[0] >= close:
        return np.nan
    at = above[0]
    return float(np.interp(close, values[at - 1:at + 1], grid[at - 1:at + 1]))


def known_row(inputs, day, max_age=200):
    """The row of ``inputs`` in force on ``day``: the last one filed before it (a filing can come after the close).

    None when that is more than ``max_age`` days old: a filing is missing or unreadable, so there is no opinion."""

    if not len(inputs):
        return None
    known = inputs.loc[inputs.index < pd.Timestamp(day)]
    if known.empty or (pd.Timestamp(day) - known.index[-1]).days > max_age:
        return None
    return known.iloc[-1]


def value_history(inputs, days, close, yields=None, params=None, max_age=200):
    """Bear, base and bull value, owner earnings and the zone on each of ``days``, each from what was filed by then."""

    rows = {}
    for day in pd.DatetimeIndex(days):
        row = known_row(inputs, day, max_age)
        price = float(close.loc[:day].iloc[-1]) if len(close.loc[:day]) else np.nan
        if row is None:
            rows[day] = {"close": price}
            continue
        known_yield = yields.loc[:day].dropna() if yields is not None and len(yields) else pd.Series(dtype=float)
        values = value_point(row, float(known_yield.iloc[-1]) if len(known_yield) else np.nan, params)
        rows[day] = {"close": price, **values, "zone": zone(price, values),
                     "owner_eps": row["revenue"] * row["margin_normal"] / 100 / row["shares"] if row["shares"] > 0 else np.nan,
                     "value_to_price": values["base"] / price if price > 0 else np.nan}
    columns = ["close", *CASES, "zone", "owner_eps", "value_to_price"]
    return pd.DataFrame.from_dict(rows, orient="index").reindex(columns=columns) if rows else pd.DataFrame(columns=columns)
