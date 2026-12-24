import numpy as np
import pandas as pd

import analysis.textbook_models as tb


def test_growth_path_fades_to_terminal():
    assert tb.growth_path(10, 2, 2, 4) == [10, 10, 8, 6, 4, 2]
    assert tb.growth_path(5, 2, 0, 0) == []


def test_stage1_growth_cap_and_fallback():
    assert tb.stage1_growth("Model base growth", 40, np.nan, 10, 25)[:2] == (25, tb.MODEL)
    value, kind, note = tb.stage1_growth("Analysts' next-year EPS growth", 8, np.nan, 10, 25)
    assert (value, kind) == (10, tb.MODEL) and "not available" in note
    assert tb.stage1_growth("Analysts' next-year EPS growth", 8, 12, 10, 25)[:2] == (12, tb.ANALYST)


def test_wacc_weights():
    rate, cost_debt, we, wd = tb.wacc(75, 25, 10, 4, 2, 20)
    assert cost_debt == 6 and we == 0.75 and wd == 0.25
    assert np.isclose(rate, 0.75 * 10 + 0.25 * 6 * 0.8)
    assert tb.wacc(100, np.nan, 9, 4, 2, 20)[0] == 9


def test_dcf_matches_hand_calculation():
    result = tb.dcf_value(10, [5, 5], 10, 2, -3)
    f1, f2 = 10.5, 11.025
    tv = f2 * 1.02 / 0.08
    expected = f1 / 1.1 + f2 / 1.1 ** 2 + tv / 1.1 ** 2 + 3
    assert np.isclose(result["value"], expected)
    assert np.isclose(result["terminal_value"], tv)


def test_dcf_errors():
    assert "error" in tb.dcf_value(-1, [5], 10, 2, 0)
    assert "error" in tb.dcf_value(10, [5], 2.2, 2, 0)


def test_residual_income_book_when_earning_cost_of_equity():
    # EPS = r x book every year and no payout: residual income is zero, value = book.
    result = tb.residual_income_value(100, 10, [0, 10, 10], 0.0, 10, 0.6)
    assert np.isclose(result["value"], 100)


def test_residual_income_hand_calculation():
    result = tb.residual_income_value(50, 10, [0, 0], 0.5, 10, 0.0)
    ri1 = 10 - 5
    ri2 = 10 - 0.1 * 55
    assert np.isclose(result["value"], 50 + ri1 / 1.1 + ri2 / 1.21)
    full = tb.residual_income_value(50, 10, [0, 0], 0.5, 10, 1.0)
    assert np.isclose(full["pv_fade"], ri2 / 0.1 / 1.21)


def test_base_fcf_and_payout():
    quarters = pd.Series([1, 2, 3, 4, 5.0])
    assert tb.base_fcf(quarters, [10, 20, 30, 40], tb.FCF_BASES[0]) == (14.0, "last 4 quarters")
    assert tb.base_fcf(quarters, [10, 20, 30, 40], tb.FCF_BASES[1])[0] == 30
    assert tb.base_fcf([], [7.0], tb.FCF_BASES[0])[0] == 7
    assert np.isclose(tb.payout_ratio(-30, 100), 0.3)
    assert np.isnan(tb.payout_ratio(-30, -5))
    assert np.isclose(tb.per_share(1000, 0.5, 100), 5)


def test_equations_name_the_numbers():
    dcf = tb.dcf_value(10, [5, 5], 10, 2, -3)
    inputs = {"yield": 4, "erp": 6, "cost_equity": 10, "debt_spread": 1.5, "cost_debt": 5.5, "we": 1, "wd": 0,
              "tax_rate": 21, "wacc": 10, "fcf0": 10, "fcf_basis": "last 4 quarters", "high_years": 2, "fade_years": 0,
              "stage1": 5, "terminal": 2}
    lines = tb.dcf_equations(dcf, inputs)
    assert any("(-3.00)" in line and f"{dcf['value']:,.2f}" in line for line in lines)
    ri = tb.residual_income_value(50, 10, [0, 0], 0.5, 10, 0.6)
    assert tb.residual_income_equations(ri, {**inputs, "persistence": 0.6})[-1].endswith(f"{ri['value']:,.2f}.")
