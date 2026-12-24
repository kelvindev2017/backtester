"""Backtest: does 'cheap' pay more when the market premium model and the owner-earnings value both say it?
(Run in CI, which has the network: Actions > Validate the valuation model on real stocks > check = owner.)

The rules were fixed before the first run and nothing here is fitted to returns:

* Universe: the S&P 500 as it stood on 1 January 2014, rebuilt from Wikipedia's list of changes, less financials
  (owner earnings mean little for a bank). Not today's members, which would test only the winners. Companies since
  taken over or gone have no Yahoo prices; they are counted and named, because what is left still leans to survivors.
* Each month-end from 2014: the owner value from SEC filings as they stood that day (restatements only from their own
  filing) and the 10-year yield of that day; the market model as the app runs it, fitted on earlier months only.
* Bought at the next trading day's close, dividends included, held 3, 12, 24 and 36 months; measured against the
  average of all stocks in the test over the same months.
* Main question, main horizons: 'both' against 'market model only' at 24 and 36 months.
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
from analysis.owner_value import current_shares, filing_states, value_history, value_inputs  # noqa: E402

UNIVERSE_DAY = pd.Timestamp("2014-01-01")
# The same company under a new symbol (Wikipedia lists the change as a removal and an addition, or not at all).
RENAMED = {"FB": "META", "ANTM": "ELV", "WLP": "ELV", "PCLN": "BKNG", "CBG": "CBRE", "KORS": "CPRI", "COH": "TPR",
           "HRS": "LHX", "SYMC": "GEN", "TMK": "GL", "WYN": "TNL", "BLL": "BALL", "PKI": "RVTY", "ABC": "COR",
           "FLT": "CPAY", "WLTW": "WTW", "DISCA": "WBD", "HCP": "DOC", "LUK": "JEF", "JEC": "J",
           "ADS": "BFH", "LB": "BBWI", "GPS": "GAP", "RE": "EG", "PX": "LIN", "BRK.B": "BRK-B",
           "BF.B": "BF-B", "CTL": "LUMN", "MMC": "MRSH", "FI": "FISV"}


def universe():
    """Tickers in the S&P 500 on UNIVERSE_DAY: today's list with every later change undone, newest first."""

    import requests
    from io import StringIO

    page = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                        headers={"User-Agent": "StreamlitBacktester/1.0 kelvin@example.com"}, timeout=30).text
    tables = pd.read_html(StringIO(page))
    members = set(tables[0]["Symbol"].astype(str))
    changes = next(table for table in tables[1:] if any("Removed" in str(column) for column in table.columns))
    changes.columns = [" ".join(dict.fromkeys(str(part) for part in column)) if isinstance(column, tuple) else str(column)
                       for column in changes.columns]
    column = lambda *words: next(c for c in changes.columns if all(word in c for word in words))
    dates = pd.to_datetime(changes[column("Date")], errors="coerce")
    added, removed = changes[column("Added", "Ticker")], changes[column("Removed", "Ticker")]
    for at in dates.sort_values(ascending=False, kind="stable").index:
        if pd.isna(dates[at]) or dates[at] <= UNIVERSE_DAY:
            continue
        if isinstance(added[at], str):
            members.discard(added[at].strip())
        if isinstance(removed[at], str):
            members.add(removed[at].strip())
    return sorted({RENAMED.get(symbol, symbol).replace(".", "-") for symbol in members})


def split_history(yf, ticker):
    try:
        return yf.Ticker(ticker).splits
    except Exception:
        return None


def show(title, table):
    print(f"\n=== {title} ===")
    print(table.round(2).to_string(index=False))


def main():
    import yfinance as yf
    from validate_premium_model import app_functions

    from analysis.premium_model import calibrate
    from analysis.valuation_model import model_params, run_model

    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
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
    tickers = universe()
    print(f"S&P 500 on {UNIVERSE_DAY:%d %b %Y}: {len(tickers)} symbols")
    if limit:
        tickers = sorted(tickers, key=lambda t: zlib.crc32(t.encode()))[:limit]
    params = model_params({"anchor_source": "Fundamentals", "peer_weight": 1.0})
    frames, left_out = [], {}
    skip = lambda why, ticker: left_out.setdefault(why, []).append(ticker)
    started = time.time()
    for number, ticker in enumerate(tickers):
        try:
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
            owner["shares"] = current_shares(states, split_history(yf, ticker))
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
                held = owner[column][~owner.index.duplicated(keep="last")]
                frame[column] = held.reindex(held.index.union(frame.index)).ffill().reindex(frame.index)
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
    report(samples, left_out)


def report(samples, left_out):
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    for why, names in left_out.items():
        print(f"Left out, {why}: {len(names)}: {' '.join(names)}")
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
