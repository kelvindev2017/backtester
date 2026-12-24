import numpy as np
import pandas as pd
import pytest

from analysis.cheap_signals import (add_excess, difference_table, group_table, later_returns, monthly_rank, newey_west_t,
                                    own_record, signal_group)


def test_groups_need_both_opinions():
    groups = signal_group(pd.Series([True, True, False, False, None, True]), pd.Series([True, False, True, False, True, None]))
    assert groups.tolist() == ["both", "market", "owner", "neither", None, None]


def test_later_returns_buy_the_next_day_and_wait_for_the_end():
    days = pd.bdate_range("2020-01-01", "2021-12-31")
    prices = pd.Series(100.0, index=days)
    prices.loc["2020-02-03":] = 200.0  # jumps the day after the signal: that jump is not earned
    out = later_returns(prices, [pd.Timestamp("2020-01-31"), pd.Timestamp("2021-11-30")], (3,))
    assert out["return_3"].iloc[0] == pytest.approx(0)
    assert np.isnan(out["return_3"].iloc[1])


def panel(edge=0.0, months=96, stocks=40, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for month in pd.period_range("2014-01", periods=months, freq="M"):
        market = rng.normal(1, 4)
        for stock in range(stocks):
            cheap = stock < stocks // 4
            rows.append({"ticker": f"S{stock}", "month": month, "cheap": cheap,
                         "return_3": market + rng.normal(0, 6) + (edge if cheap else 0)})
    return add_excess(pd.DataFrame(rows), (3,))


def test_excess_takes_the_market_out():
    samples = panel()
    assert samples.groupby("month")["excess_3"].mean().abs().max() < 1e-9


def test_a_real_edge_is_found_and_no_edge_is_not():
    for edge, found in [(4.0, True), (0.0, False)]:
        samples = panel(edge)
        table = group_table(samples, {"cheap": samples["cheap"]}, (3,)).iloc[0]
        assert (table["t"] > 3) == found
        gap = difference_table(samples, {"cheap - rest": (samples["cheap"], ~samples["cheap"])}, (3,)).iloc[0]
        assert gap["Difference %"] == pytest.approx(edge, abs=0.9)


def test_overlap_lowers_the_t_statistic():
    rng = np.random.default_rng(3)
    overlapping = pd.Series(rng.normal(0.3, 1, 200)).rolling(24).mean().dropna()
    naive = overlapping.mean() / (overlapping.std() / np.sqrt(len(overlapping)))
    assert abs(newey_west_t(overlapping, 24)[1]) < abs(naive) / 2


def test_rank_is_within_the_month():
    samples = pd.DataFrame({"month": [1, 1, 2, 2], "x": [1, 2, 200, 100]})
    assert monthly_rank(samples, "x").tolist() == [0.5, 1.0, 1.0, 0.5]


def test_own_record_counts_every_group():
    frame = pd.DataFrame({"group": ["both", "both", "neither", None], "return_3": [10.0, 20.0, 0.0, 2.0]})
    record = own_record(frame, (3,)).set_index("Group")
    assert record.loc["Both say cheap", "3 months later %"] == pytest.approx(15)
    assert record.loc["All months", "Months"] == 4 and record.loc["Owner value only", "Months"] == 0
