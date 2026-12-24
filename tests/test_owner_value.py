import numpy as np
import pandas as pd
import pytest

from analysis.owner_value import (expected_return, filing_states, current_shares, implied_growth, known_row, multiple,
                                  owner_earnings, owner_params, required_return, statement_states, trailing_year, value_history,
                                  value_inputs, value_point, zone)

STEADY = {"ov_inflation": 0.0, "ov_equity_premium": 6.0, "ov_min_return": 0.0}


def fact(start, end, filed, value, form="10-Q"):
    row = {"end": end, "filed": filed, "val": value, "form": form}
    return {**row, "start": start} if start else row


def company(years=range(2012, 2024), growth=1.05, margin=0.10, capex=0.04, restate=None, shares=100e6, wobble=0.0):
    """Company Facts of a calendar-year company: year-to-date figures in each 10-Q, the full year in the 10-K."""

    tags = {tag: [] for tag in ["Revenues", "NetIncomeLoss", "DepreciationDepletionAndAmortization",
                                "PaymentsToAcquirePropertyPlantAndEquipment"]}
    balances = {tag: [] for tag in ["PropertyPlantAndEquipmentNet", "AccountsReceivableNetCurrent",
                                    "AccumulatedDepreciationDepletionAndAmortizationPropertyPlantAndEquipment"]}
    counts = []
    for number, year in enumerate(years):
        revenue = 1000e6 * growth ** number
        earned = margin + wobble * (-1) ** number
        amounts = dict(zip(tags, [revenue, revenue * earned, revenue * 0.04, revenue * capex]))
        for quarter, (end, filed, form) in enumerate([("03-31", "05-05", "10-Q"), ("06-30", "08-05", "10-Q"),
                                                      ("09-30", "11-05", "10-Q"), ("12-31", None, "10-K")], 1):
            filed = f"{year}-{filed}" if filed else f"{year + 1}-02-20"
            for tag, amount in amounts.items():
                tags[tag].append(fact(f"{year}-01-01", f"{year}-{end}", filed, amount * quarter / 4, form))
            for tag, share in zip(balances, [0.30, 0.10, 0.20]):
                balances[tag].append(fact(None, f"{year}-{end}", filed, revenue * share, form))
            counts.append(fact(f"{year}-{3 * quarter - 2:02d}-01", f"{year}-{end}", filed, shares, form))
    for tag, start, end, filed, value in restate or []:
        tags[tag].append(fact(start, end, filed, value, "10-K"))
    gaap = {tag: {"units": {"USD": rows}} for tag, rows in {**tags, **balances}.items()}
    gaap["WeightedAverageNumberOfDilutedSharesOutstanding"] = {"units": {"shares": counts}}
    return {"facts": {"us-gaap": gaap}}


def ready(**kwargs):
    states = filing_states(company(**kwargs))
    inputs = value_inputs(states)
    inputs["shares"] = current_shares(states, None)
    return inputs


# --- Data as it stood on the day ---

def test_trailing_year_adds_this_year_to_date_and_drops_last_years():
    d = pd.Timestamp
    periods = {(d("2022-01-01"), d("2022-12-31")): 100.0, (d("2022-01-01"), d("2022-06-30")): 40.0,
               (d("2023-01-01"), d("2023-06-30")): 55.0}
    assert trailing_year(periods, d("2023-06-30")) == pytest.approx(115)
    assert trailing_year(periods, d("2022-12-31")) == pytest.approx(100)
    assert np.isnan(trailing_year({(d("2023-01-01"), d("2023-06-30")): 55.0}, d("2023-06-30")))


def test_states_are_indexed_by_filing_date_and_hold_the_last_twelve_months():
    states = filing_states(company())
    row = states.loc["2020-02-20"]
    assert row["Period_End"] == pd.Timestamp("2019-12-31")
    assert row["Revenue"] == pytest.approx(1000e6 * 1.05 ** 7)
    # A quarter later: three quarters of 2019 and one of 2020.
    assert states.loc["2020-05-05", "Revenue"] == pytest.approx(1000e6 * (0.75 * 1.05 ** 7 + 0.25 * 1.05 ** 8))


def test_a_restatement_counts_only_from_the_day_it_was_filed():
    restated = [("NetIncomeLoss", "2019-01-01", "2019-12-31", "2021-02-20", 1.0)]
    before, after = filing_states(company()), filing_states(company(restate=restated))
    pd.testing.assert_frame_equal(before.loc[:"2021-02-19"], after.loc[:"2021-02-19"])


def test_later_filings_never_change_an_earlier_value():
    facts = company(wobble=0.02)
    whole = value_inputs(filing_states(facts))
    cut = {"facts": {"us-gaap": {tag: {"units": {unit: [r for r in rows if r["filed"] <= "2019-06-30"]
                                                 for unit, rows in body["units"].items()}}
                                 for tag, body in facts["facts"]["us-gaap"].items()}}}
    early = value_inputs(filing_states(cut))
    pd.testing.assert_frame_equal(whole.loc[:"2019-06-30"], early)


def test_a_fact_without_its_start_date_is_skipped():
    facts = company()
    facts["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"].append(fact(None, "2019-12-31", "2020-02-20", 5.0, "10-K"))
    pd.testing.assert_frame_equal(filing_states(facts), filing_states(company()))


def test_a_filing_counts_from_the_next_day():
    inputs = ready()
    assert known_row(inputs, "2020-05-05").name == pd.Timestamp("2020-02-20")
    assert known_row(inputs, "2020-05-06").name == pd.Timestamp("2020-05-05")
    assert known_row(inputs, "2026-01-01") is None  # nothing filed for over half a year


def test_shares_filed_before_a_split_are_put_on_todays_basis():
    states = filing_states(company())
    shares = current_shares(states, pd.Series({pd.Timestamp("2020-08-31"): 4.0}))
    assert shares.loc["2020-08-05"] == pytest.approx(400e6) and shares.loc["2020-11-05"] == pytest.approx(100e6)


# --- Owner earnings ---

def test_owner_earnings_take_off_what_replacing_the_assets_costs_today():
    row = owner_earnings(filing_states(company(growth=1.0, capex=0.10))).iloc[-1]
    # Depreciation 40, assets 5 years old on average (200 / 40): replacing them costs 40 x 1.025^5.
    assert row["asset_age"] == pytest.approx(5)
    assert row["upkeep"] == pytest.approx(40e6 * 1.025 ** 5)
    # Receivables of 100 need 2.5 more each year just to keep up with prices.
    assert row["owner_earnings"] == pytest.approx(100e6 + 40e6 - 40e6 * 1.025 ** 5 - 2.5e6)


def test_upkeep_is_never_more_than_the_company_spends():
    row = owner_earnings(filing_states(company(growth=1.0, capex=0.03))).iloc[-1]
    assert row["upkeep"] == pytest.approx(30e6)


def test_spending_far_below_the_wear_is_taken_as_a_reading_fault():
    row = owner_earnings(filing_states(company(growth=1.0, capex=0.004))).iloc[-1]
    assert row["upkeep"] == pytest.approx(40e6 * 1.025 ** 5)


def test_drilling_counts_as_capital_spending():
    facts = company(growth=1.0, capex=0.01)
    gaap = facts["facts"]["us-gaap"]
    gaap["PaymentsToExploreAndDevelopOilAndGasProperties"] = {"units": {"USD": [
        {**r, "val": r["val"] * 9} for r in gaap["PaymentsToAcquirePropertyPlantAndEquipment"]["units"]["USD"]]}}
    assert owner_earnings(filing_states(facts))["capex"].iloc[-1] == pytest.approx(100e6)


def test_the_total_is_used_where_a_company_labels_a_total_and_its_part():
    facts = company()
    gaap = facts["facts"]["us-gaap"]
    gaap["RevenueFromContractWithCustomerExcludingAssessedTax"] = {"units": {"USD": [
        {**r, "val": r["val"] * 0.1} for r in gaap["Revenues"]["units"]["USD"]]}}
    pd.testing.assert_series_equal(filing_states(facts)["Revenue"], filing_states(company())["Revenue"])


def test_a_company_that_changed_its_revenue_label_keeps_its_history():
    facts = company()
    gaap = facts["facts"]["us-gaap"]
    rows = gaap["Revenues"]["units"]["USD"]
    gaap["SalesRevenueServicesNet"] = {"units": {"USD": [r for r in rows if r["end"] < "2018-01-01"]}}
    gaap["Revenues"] = {"units": {"USD": [r for r in rows if r["end"] >= "2017-01-01"]}}  # comparatives overlap
    pd.testing.assert_series_equal(filing_states(facts)["Revenue"], filing_states(company())["Revenue"])


def test_debt_lifts_the_owners_return_but_only_up_to_half_the_capital():
    facts = company(growth=1.0, capex=0.10)
    plain = owner_earnings(filing_states(facts)).iloc[-1]
    assert plain["roic"] == pytest.approx(plain["owner_earnings"] / 400e6 * 100)  # plant 300 + receivables 100
    for debt, capital in [(0.10, 300e6), (3.0, 200e6)]:
        rows = [{**r, "val": r["val"] / 0.30 * debt} for r in facts["facts"]["us-gaap"]["PropertyPlantAndEquipmentNet"]["units"]["USD"]]
        facts["facts"]["us-gaap"]["LongTermDebt"] = {"units": {"USD": rows}}
        assert owner_earnings(filing_states(facts))["capital"].iloc[-1] == pytest.approx(capital)


def test_a_missing_share_count_comes_from_earnings_per_share():
    facts = company()
    gaap = facts["facts"]["us-gaap"]
    gaap["EarningsPerShareDiluted"] = {"units": {"USD/shares": [
        {**r, "val": r["val"] / 100e6} for r in gaap["NetIncomeLoss"]["units"]["USD"]]}}
    del gaap["WeightedAverageNumberOfDilutedSharesOutstanding"]
    assert filing_states(facts)["Shares"].iloc[-1] == pytest.approx(100e6)


def test_yearly_statements_give_the_same_table():
    years = pd.to_datetime(["2025-12-31", "2024-12-31", "2023-12-31", "2022-12-31"])
    frame = lambda rows: pd.DataFrame(rows, index=years).T
    income = frame({"Net Income": [13., 12, 11, 10], "Total Revenue": [130., 120, 110, 100], "Gross Profit": [65., 60, 55, 50]})
    cash = frame({"Depreciation And Amortization": [5.] * 4, "Capital Expenditure": [-6.] * 4})
    balance = frame({"Net PPE": [40.] * 4, "Accumulated Depreciation": [-25.] * 4, "Accounts Receivable": [10.] * 4})
    states = statement_states(income, cash, balance, 0.5, 10)
    assert states["Revenue"].tolist() == [50, 55, 60, 65] and states.index[-1] == pd.Timestamp("2026-03-31")
    inputs = value_inputs(states)
    inputs["shares"] = states["Shares"]
    values = value_point(inputs.iloc[-1], 4.0)
    assert 0 < values["bear"] < values["base"] < values["bull"]


def test_higher_inflation_costs_a_company_with_old_assets_more():
    states = filing_states(company(growth=1.0, capex=0.10))
    low, high = (owner_earnings(states, {"ov_inflation": rate})["owner_earnings"].iloc[-1] for rate in (2, 6))
    assert high < low


# --- Value ---

def test_no_growth_is_worth_earnings_over_the_required_return():
    assert multiple(0.0, 30.0, 10.0, 1.0, STEADY) == pytest.approx(10.0, rel=1e-6)


def test_growth_adds_value_only_above_the_required_return():
    params = {**STEADY, "ov_roic_half_life": 1e9}
    # Next year's growth was paid for out of last year's earnings, so it comes on top; all later growth is paid for.
    flat = multiple(0.0, 10.0, 10.0, 3.0, params) * 1.08
    assert multiple(8.0, 10.0, 10.0, 3.0, params) == pytest.approx(flat, rel=1e-3)
    assert multiple(8.0, 30.0, 10.0, 3.0, params) > flat * 1.05
    assert multiple(8.0, 6.0, 10.0, 3.0, params) < flat * 0.97


def test_steady_growth_matches_the_formula():
    # Value = (1 - g / ROIC) / (r - g) on next year's earnings, for growth that never fades.
    params = {"ov_inflation": 4.0, "ov_roic_half_life": 1e9}
    assert multiple(4.0, 20.0, 9.0, 1.0, params) == pytest.approx(1.04 * (1 - 4 / 20) / 0.05, rel=1e-6)


def test_the_required_return_has_a_floor():
    assert required_return(6.0) == pytest.approx(10.5)
    assert required_return(0.6) == pytest.approx(owner_params()["ov_min_return"])


def test_an_unpredictable_business_gets_a_wider_range():
    calm, wild = ready().iloc[-1], ready(wobble=0.03).iloc[-1]
    steady, wide = value_point(calm, 4.0), value_point(wild, 4.0)
    assert 0 < steady["bear"] < steady["base"] < steady["bull"]
    assert wide["bear"] / wide["base"] < steady["bear"] / steady["base"]


def test_zones():
    values = {"bear": 50, "base": 80, "bull": 110}
    assert [zone(price, values) for price in (40, 60, 100, 120)] == ["cheap", "fair", "full", "expensive"]
    assert zone(40, {"bear": np.nan, "base": 80, "bull": 110}) is None


def test_expected_return_and_implied_growth_give_the_price_back():
    row = ready(growth=1.08, margin=0.15).iloc[-1]
    base = value_point(row, 4.5)["base"]
    assert expected_return(row, base) == pytest.approx(required_return(4.5), abs=1e-3)
    assert implied_growth(row, base, 4.5) == pytest.approx(row["growth"], abs=0.1)
    assert expected_return(row, base * 0.7) > required_return(4.5)
    assert implied_growth(row, base * 1.1, 4.5) > row["growth"]


def test_history_never_uses_the_price_to_set_the_value():
    inputs = ready()
    days = pd.date_range("2018-01-31", "2023-06-30", freq="ME")
    close = pd.Series(np.linspace(10, 30, 2500), index=pd.bdate_range("2016-01-01", periods=2500))
    yields = pd.Series(3.0, index=close.index)
    one, other = (value_history(inputs, days, price, yields) for price in (close, close * 3))
    assert one["base"].notna().all()
    pd.testing.assert_series_equal(one["base"], other["base"])
    assert (one["zone"] != other["zone"]).any()


def test_missing_data_gives_no_opinion():
    assert filing_states({"facts": {}}).empty
    assert known_row(filing_states({"facts": {}}), "2026-01-01") is None  # a foreign filer: SEC has no quarterly dollars
    facts = company(years=range(2020, 2022))
    states = filing_states(facts)
    inputs = value_inputs(states)
    inputs["shares"] = current_shares(states, None)
    assert np.isnan(value_point(inputs.iloc[-1], 4.0)["base"])  # two years of margins say nothing about a range
