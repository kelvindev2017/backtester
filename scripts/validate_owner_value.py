"""Backtest: does 'cheap' pay more when the market premium model and the owner-earnings value both say it?
(Run in CI, which has the network: Actions > Validate the valuation model on real stocks > check = owner.)

The rules were fixed before the first run and nothing here is fitted to returns:

* Universe: the S&P 500 as it stood on 1 January 2014, from Wikipedia's page of that day, less financials
  (owner earnings mean little for a bank). Not today's members, which would test only the winners. Companies since
  taken over or gone have no Yahoo prices; they are counted and named, because what is left still leans to survivors.
* Each month-end from 2014: the owner value from SEC filings as they stood that day (restatements only from their own
  filing) and the 10-year yield of that day; the market model as the app runs it, fitted on earlier months only.
* Bought at the next trading day's close, dividends included, held 3, 12, 24 and 36 months; measured against the
  average of all stocks in the test over the same months.
* Main question, main horizons: 'both' against 'market model only' at 24 and 36 months.
* With an argument (a pilot) only the data check is printed, no returns, so faults are fixed without seeing the outcome.
* Checked on halves: earlier and later months, and two random halves of the stocks.
"""

import json
import sys
import time
import warnings
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
warnings.filterwarnings("ignore")

from analysis.cheap_signals import (HORIZONS, add_excess, difference_table, group_table, later_returns, monthly_rank,  # noqa: E402
                                    signal_group)
from analysis.owner_value import current_shares, filing_states, value_history, value_inputs, value_point, zone  # noqa: E402

UNIVERSE_DAY = pd.Timestamp("2014-01-01")
# The same company under a new symbol.
RENAMED = {"FB": "META", "ANTM": "ELV", "WLP": "ELV", "PCLN": "BKNG", "CBG": "CBRE", "KORS": "CPRI", "COH": "TPR",
           "HRS": "LHX", "SYMC": "GEN", "TMK": "GL", "WYN": "TNL", "BLL": "BALL", "PKI": "RVTY", "ABC": "COR",
           "FLT": "CPAY", "WLTW": "WTW", "DISCA": "WBD", "HCP": "DOC", "LUK": "JEF", "JEC": "J",
           "ADS": "BFH", "LB": "BBWI", "GPS": "GAP", "RE": "EG", "PX": "LIN",
           "CTL": "LUMN", "MMC": "MRSH", "FI": "FISV"}


def universe():
    """Tickers in the S&P 500 on UNIVERSE_DAY: the table in Wikipedia's page as it stood that day."""

    import requests
    from io import StringIO

    wiki, agent = "https://en.wikipedia.org/w/", {"User-Agent": "StreamlitBacktester/1.0 kelvin@example.com"}
    query = requests.get(wiki + "api.php", headers=agent, timeout=30, params={
        "action": "query", "prop": "revisions", "titles": "List of S&P 500 companies", "rvlimit": 1, "redirects": 1,
        "rvstart": f"{UNIVERSE_DAY:%Y-%m-%dT00:00:00Z}", "rvdir": "older", "rvprop": "ids|timestamp", "format": "json"}).json()
    revision = next(iter(query["query"]["pages"].values()))["revisions"][0]
    page = requests.get(wiki + "index.php", params={"oldid": revision["revid"]}, headers=agent, timeout=60).text
    table = max(pd.read_html(StringIO(page)), key=len)
    column = next(c for c in table.columns if "ticker" in str(c).lower() or "symbol" in str(c).lower())
    symbols = {str(symbol).strip() for symbol in table[column].dropna()}
    print(f"Wikipedia's page as of {revision['timestamp']}: {len(symbols)} symbols")
    if not 450 <= len(symbols) <= 520:
        raise RuntimeError("that does not look like the S&P 500")
    return sorted({RENAMED.get(symbol, symbol).replace(".", "-") for symbol in symbols})


def split_history(yf, ticker):
    try:
        return yf.Ticker(ticker).splits
    except Exception:
        return None


def held_on(series, days):
    """``series`` as last known on each of ``days``."""

    series = series[~series.index.duplicated(keep="last")]
    return series.reindex(series.index.union(days)).ffill().reindex(days)


def explain(ticker, states, owner, splits, inputs):
    """What was read for one stock, one filing a year, to trace a fault."""

    print(f"\n##### {ticker}: splits {None if splits is None else {f'{day:%Y-%m-%d}': ratio for day, ratio in splits.items() if day.year > 2009}}")
    yearly = states.iloc[::-1].iloc[::4].iloc[::-1]
    table = yearly.drop(columns=["Period_End"]) / 1e6
    table.insert(0, "Period_End", yearly["Period_End"].dt.strftime("%Y-%m-%d"))
    table["shares_now"] = owner["shares"].loc[yearly.index].to_numpy() / 1e6 if owner.index.is_unique else np.nan
    print(table.round(1).to_string())
    print("Reported EPS:", {f"{day:%Y-%m-%d}": eps for day, eps in inputs.quarters["EPS"].dropna().iloc[::6].items()})


def as_the_app_shows(app, ticker, ten_year):
    """Today's owner value through the app's own loader (a foreign filer reads Yahoo's yearly statements)."""

    try:
        states, source = app["load_owner_states"](ticker)
        close = float(yf_close(ticker))
        inputs = value_inputs(states)
        inputs["shares"] = states["Shares"] * (states.attrs["home_price"] / close if states.attrs.get("home_price") else 1)
        row = inputs.iloc[-1]
        values = value_point(row, float(ten_year.iloc[-1]))
        print(f"\n>>>>> {ticker} in the app: source {source}, close {close:.2f}, {zone(close, values)}, "
              + ", ".join(f"{name} {value:.2f}" for name, value in values.items()))
        print(states.drop(columns=["Period_End"]).div(1e6).round(2).dropna(axis=1, how="all").to_string())
        print(row.astype(float).round(2).to_dict())
    except Exception as error:
        print(f"\n>>>>> {ticker} in the app: {type(error).__name__}: {error}")


def dcf_cash_flow(app, ticker):
    """The textbook DCF's yearly cash flow and the interest added back to it, in millions."""

    from analysis.textbook_models import FCF_BASES, base_fcf, base_interest

    try:
        data = app["load_textbook_statements"](ticker)
        for choice in FCF_BASES:
            fcf, basis = base_fcf(data["quarterly_fcf"], data["yearly_fcf"], choice)
            interest, covers = base_interest(data["quarterly_fcf"], data["yearly_fcf"], data["quarterly_interest"],
                                             data["yearly_interest"], basis)
            added = interest * 0.79 * data["fx"] / data["shares"]
            print(f"+++++ {ticker}: {data['reporting_currency']} fcf {fcf / 1e6:,.0f} ({basis}), interest {interest / 1e6:,.0f} "
                  f"({covers}), debt {data['debt'] / 1e6:,.0f}; per share {fcf * data['fx'] / data['shares']:.2f} + {added:.2f}")
    except Exception as error:
        print(f"+++++ {ticker}: {type(error).__name__}: {error}")


def yf_close(ticker):
    import yfinance as yf

    return yf.Ticker(ticker).history(period="5d", auto_adjust=False)["Close"].dropna().iloc[-1]


def labels(facts):
    """The company's own labels for the figures the model needs, with the full-year amounts (in millions)."""

    words = {"revenue": ("Revenue", "SalesRevenue"), "wear": ("Depreci", "Amortiz"), "spending": ("PaymentsTo", "PaymentsFor", "CapitalExp"),
             "plant": ("PropertyPlant",)}
    for kind, parts in words.items():
        found = {}
        for tag, body in facts["facts"].get("us-gaap", {}).items():
            if not any(part in tag for part in parts):
                continue
            for row in body.get("units", {}).get("USD", []):
                year = row["end"][:4]
                if row.get("form") == "10-K" and year in ("2015", "2024") and (
                        not row.get("start") or (pd.Timestamp(row["end"]) - pd.Timestamp(row["start"])).days > 340):
                    found.setdefault(tag, {})[year] = round(row["val"] / 1e6)
        top = sorted(found.items(), key=lambda item: -max(abs(v) for v in item[1].values()))[:9]
        print(f"  {kind}: " + "; ".join(f"{tag} {values}" for tag, values in top))


def data_check(samples):
    """What the owner values rest on, without a word about returns: used to find faults before the test is run."""

    samples = samples.assign(eps_ratio=samples["filed_eps"] / samples["ttm_eps"].where(samples["ttm_eps"].abs() > 0.2))
    show("Data check: each stock's latest month", samples.groupby("ticker").tail(1)[
        ["ticker", "month", "close", "bear", "base", "bull", "zone", "owner_eps", "filed_eps", "ttm_eps", "net_margin", "owner_margin",
         "margin_swing", "growth", "roic", "asset_age", "upkeep_share"]])
    per = samples.groupby("ticker").agg(months=("month", "size"), valued=("base", "count"), eps_ratio=("eps_ratio", "median"),
                                        eps_low=("eps_ratio", lambda x: x.quantile(0.05)), eps_high=("eps_ratio", lambda x: x.quantile(0.95)))
    show("Data check: few months valued", per[per["valued"] < 0.6 * per["months"]].reset_index())
    show("Data check: filed EPS far from reported EPS (share count or split fault?)",
         per[(per["eps_ratio"] < 0.6) | (per["eps_ratio"] > 1.5) | (per["eps_high"] > 4)].reset_index())


def show(title, table):
    print(f"\n=== {title} ===")
    print(table.round(2).to_string(index=False))


def main():
    import yfinance as yf
    from validate_premium_model import app_functions

    from analysis.premium_model import calibrate
    from analysis.valuation_model import model_params, run_model

    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 400)
    # An argument makes a pilot: a number of stocks picked at random, or tickers to look into (A,B,C).
    pilot = sys.argv[1] if len(sys.argv) > 1 else ""
    app = app_functions()
    policy, _ = app["load_fred"]("DFF")
    ten_year, _ = app["load_fred"]("DGS10")
    # Both models read the same Company Facts file: download it once per stock.
    fetch, cache = app["sec_request_json"], {}

    def fetch_once(url):
        if "companyfacts" not in url:
            return fetch(url)
        if url not in cache:
            cache.clear()
            time.sleep(0.12)
            cache[url] = fetch(url)
        return cache[url]

    app["sec_request_json"] = fetch_once
    tickers = pilot.split(",") if pilot and not pilot.isdigit() else universe()
    print(f"S&P 500 on {UNIVERSE_DAY:%d %b %Y}: {len(tickers)} symbols")
    if pilot.isdigit():
        tickers = sorted(tickers, key=lambda t: zlib.crc32(t.encode()))[:int(pilot)]
    params = model_params({"anchor_source": "Fundamentals", "peer_weight": 1.0})
    frames, left_out = [], {}
    skip = lambda why, ticker: left_out.setdefault(why, []).append(ticker)
    started = time.time()
    for number, ticker in enumerate(tickers):
        try:
            if pilot and not pilot.isdigit():
                as_the_app_shows(app, ticker, ten_year)
                dcf_cash_flow(app, ticker)
            cik = app["get_sec_cik"](ticker)
            if cik is None:
                skip("no longer listed (taken over, merged or gone)", ticker)
                continue
            sic = int(app["fetch_sec_submissions"](cik).get("sic") or 0)
            if 6000 <= sic < 6800:
                skip("financial", ticker)
                continue
            facts = fetch_once(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
            states = filing_states(facts)
            if len(states) < 12:
                skip("too few filings under this SEC number (e.g. re-registered)", ticker)
                continue
            inputs = app["load_model_inputs"](ticker, 13, [], 5, "Trailing")
            total = yf.download(ticker, start="2013-06-01", auto_adjust=True, progress=False, threads=False)
            if inputs is None or total.empty:
                skip("no prices", ticker)
                continue
            total = total["Close"]
            total = total.iloc[:, 0] if isinstance(total, pd.DataFrame) else total
            total.index = pd.DatetimeIndex(total.index).tz_localize(None)
            owner = value_inputs(states)
            splits = split_history(yf, ticker)
            owner["shares"] = current_shares(states, splits)
            if pilot and not pilot.isdigit():
                explain(ticker, states, owner, splits, inputs)
                labels(facts)
            close = inputs.close
            ends = close.loc["2013-12-31":].groupby(close.loc["2013-12-31":].index.to_period("M")).tail(1).index
            ends = ends[ends < pd.Timestamp.today().normalize() - pd.Timedelta(days=1)]
            frame = value_history(owner, ends, close, ten_year)
            frame["ticker"], frame["month"] = ticker, ends.to_period("M")
            frame["gap"] = np.nan
            result = run_model(inputs.quarters, close, None, params, None, start=inputs.start, policy_rate=policy,
                               market_yield=ten_year, market_close=inputs.market_close)
            calibration = calibrate(result)
            if calibration:
                history = calibration["history"]
                frame["gap"] = (history["premium"] - history["explained_premium"]).reindex(frame.index)
                frame["model_to_price"] = (result["daily"]["model_price"] / result["daily"]["close"]).reindex(frame.index)
            for column in ["owner_margin", "margin_swing", "growth", "roic", "asset_age"]:
                frame[column] = held_on(owner[column], frame.index)
            # Data check: the filings' earnings per share against the reported EPS the app uses.
            ttm = inputs.quarters["EPS"].dropna().rolling(4).sum()
            filed_eps = owner["net_income"] / owner["shares"]
            frame["ttm_eps"], frame["filed_eps"] = held_on(ttm, frame.index), held_on(filed_eps, frame.index)
            frame["net_margin"] = held_on(owner["net_income"] / owner["revenue"] * 100, frame.index)
            frame["upkeep_share"] = held_on(owner["upkeep"] / owner["capex"] * 100, frame.index)
            frame = frame.join(later_returns(total, frame.index))
            frames.append(frame)
        except Exception as error:
            skip(f"error {type(error).__name__}", ticker)
            print(f"{ticker}: {type(error).__name__}: {error}")
        if number % 25 == 24:
            print(f"{number + 1} of {len(tickers)} read, {len(frames)} usable, {time.time() - started:.0f}s", flush=True)
    samples = pd.concat(frames)
    samples.index.name = "date"
    samples = samples.reset_index()
    samples.to_csv("validation_owner_samples.csv", index=False)
    for why, names in left_out.items():
        print(f"Left out, {why}: {len(names)}: {' '.join(names)}")
    data_check(samples)
    if not pilot:
        report(samples)


def report(samples):
    samples = add_excess(samples)
    has_owner = samples["base"].notna()
    samples["owner_cheap"] = (samples["close"] < samples["bear"]).where(has_owner)
    samples["market_cheap"] = (samples["gap"] < 0).where(samples["gap"].notna())
    samples["group"] = signal_group(samples["market_cheap"], samples["owner_cheap"]).to_numpy()
    known = samples["group"].notna()
    print(f"\n{samples['ticker'].nunique()} stocks, {len(samples)} stock-months; owner value on {has_owner.sum()} "
          f"({samples.loc[has_owner, 'month'].min()} to {samples.loc[has_owner, 'month'].max()}), both models on "
          f"{known.sum()} ({samples.loc[known, 'month'].min()} to {samples.loc[known, 'month'].max()}), "
          f"{samples.loc[known, 'ticker'].nunique()} stocks")
    print("Owner value zones, % of stock-months:",
          (samples.loc[has_owner, "zone"].value_counts(normalize=True) * 100).round(1).to_dict())
    print("Base value / price, percentiles 5 25 50 75 95:",
          samples.loc[has_owner, "value_to_price"].quantile([.05, .25, .5, .75, .95]).round(2).tolist())
    is_group = lambda key: samples["group"] == key
    masks = {"both": is_group("both"), "market only": is_group("market"), "owner only": is_group("owner"),
             "neither": is_group("neither")}
    pairs = {"both - market only": (masks["both"], masks["market only"]),
             "both - owner only": (masks["both"], masks["owner only"]),
             "both - all others": (masks["both"], known & ~masks["both"])}
    show("MAIN: four groups, return less the average stock's over the same months", group_table(samples, masks))
    show("MAIN: does agreement add anything?", difference_table(samples, pairs))
    alone = {"owner cheap (below bear)": samples["owner_cheap"] == True, "owner below base": has_owner & (samples["close"] < samples["base"]),  # noqa: E712
             "owner expensive (above bull)": samples["zone"] == "expensive",
             "market model cheap": samples["market_cheap"] == True, "market model rich": samples["market_cheap"] == False}  # noqa: E712
    show("Each model on its own", group_table(samples, alone))
    # Ranks compare stocks within a month, so they do not depend on how strict 'below bear' is.
    ranked = samples[known].copy()
    ranked["owner_rank"], ranked["market_rank"] = monthly_rank(ranked, "value_to_price"), 1 - monthly_rank(ranked, "gap")
    ranked["mean_rank"] = (ranked["owner_rank"] + ranked["market_rank"]) / 2
    ranked["mean_rank"] = monthly_rank(ranked, "mean_rank")
    fifths = {}
    for name, column in [("owner", "owner_rank"), ("market", "market_rank"), ("combined", "mean_rank")]:
        fifths[f"{name}: cheapest less richest fifth"] = (ranked[column] > 0.8, ranked[column] <= 0.2)
    third = 2 / 3
    both_third = (ranked["owner_rank"] > third) & (ranked["market_rank"] > third)
    fifths["cheapest third on both less the rest"] = (both_third, ~both_third)
    show("Ranked within each month", difference_table(ranked, fifths))
    middle = samples.loc[known, "month"].sort_values().iloc[known.sum() // 2]
    half = samples["ticker"].map(lambda t: zlib.crc32(t.encode()) % 2)
    parts = {f"up to {middle}": samples["month"] <= middle, f"after {middle}": samples["month"] > middle,
             "stocks, half A": half == 0, "stocks, half B": half == 1}
    for name, mask in parts.items():
        part = samples[mask]
        cut = {key: (a[mask], b[mask]) for key, (a, b) in pairs.items()}
        table = pd.concat([group_table(part, {"both": masks["both"][mask]})[["Group", "Horizon", "Months", "Excess %", "t"]]
                           .rename(columns={"Group": "Comparison", "Excess %": "Difference %"}),
                           difference_table(part, cut)[["Comparison", "Horizon", "Months", "Difference %", "t"]]])
        show(f"Half: {name}", table)
    share = samples[masks["both"]]["ticker"].value_counts(normalize=True)
    print("\nStocks that make up most of 'both':", (share.head(12) * 100).round(1).to_dict())
    table = group_table(samples, masks)
    print("\nJSON " + json.dumps(table.round(2).to_dict("records")))


if __name__ == "__main__":
    main()
