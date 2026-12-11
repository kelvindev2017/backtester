import numpy as np
import pandas as pd

from analysis.street_view import (analyst_quarters, direction_marks, gap_lines, model_quarters, source_styles, source_view,
                                  street_view)


def estimates(q0, q1, y0, y1):
    return pd.DataFrame({"avg": [q0, q1, y0, y1]}, index=["0q", "+1q", "0y", "+1y"])


def test_analyst_quarters_fill_four_from_the_year_estimates():
    reported = pd.Series([1.0, 1.0, 1.0, 1.0], index=pd.date_range("2025-02-15", periods=4, freq="91D"))
    ahead = analyst_quarters(estimates(1.1, 1.2, 4.5, 5.6), reported, scale=2.0)
    assert len(ahead) == 4
    assert ahead[:2] == [2.2, 2.4]
    assert all(np.isfinite(ahead))


def test_analyst_quarters_empty_without_estimates():
    assert analyst_quarters(pd.DataFrame(), pd.Series(dtype=float)) == []


def test_model_quarters_grow_the_year_ago_quarters():
    assert model_quarters([9, 1, 2, 3, 4], 1.5) == [1.5, 3.0, 4.5, 6.0]
    assert model_quarters([1, 2], 1.5) == []


def test_street_view_windows_and_prices():
    model = {"expected_eps": 15.0, "fair_value": 100.0, "required_return": 10.0, "revenue_growth": 20.0}
    analysts = {"eps": [3, 4, 5, 6], "revenue": [30e9, 30e9, 30e9, 30e9], "target_mean": 120.0}
    table = street_view(80.0, [2, 2, 3, 3], [25e9] * 4, model, analysts).set_index("Metric")
    assert table.loc["EPS 4Q", "Last"] == 10
    assert np.isclose(table.loc["EPS 4Q", "12 months Model"], 15)  # the model's expected EPS
    assert table.loc["EPS 4Q", "3 months Analysts"] == 2 + 3 + 3 + 3
    assert table.loc["EPS 4Q", "12 months Analysts"] == 18
    assert table.loc["EPS quarter", "6 months Analysts"] == 4
    assert np.isclose(table.loc["Revenue 4Q (B)", "12 months Model"], 120)
    assert np.isclose(table.loc["Fair value / target", "12 months Model"], 110)
    assert np.isclose(table.loc["Fair value / target", "6 months Analysts"], 100)  # straight line to the target
    assert np.isclose(table.loc["vs close %", "12 months Analysts"], 50)
    assert np.isclose(table.loc["P/E", "12 months Analysts"], 120 / 18)


def test_street_view_drops_estimates_in_another_unit():
    analysts = {"eps": [300, 300, 300, 300], "revenue": [], "target_mean": np.nan}
    table = street_view(80.0, [2, 2, 3, 3], [], {"expected_eps": 12.0}, analysts).set_index("Metric")
    assert np.isnan(table.loc["EPS 4Q", "12 months Analysts"])
    assert np.isclose(table.loc["EPS 4Q", "12 months Model"], 12)


def test_gap_lines_horizon_view_and_colors():
    model = {"expected_eps": 10.0, "fair_value": 50.0, "required_return": 0.0}
    analysts = {"eps": [3, 3, 3, 3], "target_mean": 100.0}
    table = street_view(80.0, [2, 2, 3, 3], [], model, analysts)
    lines = gap_lines(table)
    assert any(line.startswith("Fair value / target at 12 months: the model is 50% below") for line in lines)
    view = source_view(table, "Analysts")
    assert list(view.columns) == ["Metric", "Last", "3 months", "6 months", "12 months"]
    assert view["Metric"].iloc[0] == "Price target"
    assert source_view(table, "Model")["Metric"].iloc[0] == "Fair value"
    marks = direction_marks(view)
    eps_row = view.index[view["Metric"] == "EPS 4Q"][0]
    assert marks.loc[eps_row, "12 months"] == "▲"  # 12 > 10
    model = source_view(table, "Model")
    assert direction_marks(model).loc[0, "12 months"] == "▼"  # 50 < 80
    styles = source_styles(view, "Analysts")
    brown, grey = "8b5a2b", "8a8a8a"
    assert styles.loc[0, "Last"] == ""  # the close: market price
    assert brown in styles.loc[eps_row, "Last"]
    assert grey in styles.loc[0, "12 months"] and styles.loc[0, "3 months"] == ""  # target vs interpolated
    assert grey in styles.loc[eps_row, "6 months"] and grey in styles.loc[eps_row, "12 months"]
    assert source_styles(model, "Model").loc[eps_row, "3 months"] == ""


def test_net_profit_margin_and_gross_margin_rows():
    model = {"expected_eps": 12.0}
    analysts = {"eps": [3, 3, 3, 3], "revenue": [30e9] * 4}
    profit = {"shares": 1e9, "net_income": [2.4e9] * 4, "gross_profit": [12.5e9] * 4}
    table = street_view(80.0, [2.5] * 4, [25e9] * 4, model, analysts, profit).set_index("Metric")
    assert np.isclose(table.loc["Net profit 4Q (B)", "Last"], 10)
    assert np.isclose(table.loc["Net margin %", "Last"], 10)
    assert np.isclose(table.loc["Gross margin %", "Last"], 50)
    assert np.isclose(table.loc["Net profit 4Q (B)", "12 months Analysts"], 12)
    assert np.isclose(table.loc["Net margin %", "12 months Analysts"], 10)
    assert np.isnan(table.loc["Gross margin %", "12 months Model"])
    # Shares that do not match the reported profit (another currency or unit): no net profit rows.
    wrong = street_view(80.0, [2.5] * 4, [25e9] * 4, model, analysts, {**profit, "shares": 30e9}).set_index("Metric")
    assert np.isnan(wrong.loc["Net profit 4Q (B)", "Last"])
