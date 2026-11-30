import numpy as np
import pandas as pd
import pytest

from analysis.pyramid import SIZING_FULL, SIZING_PYRAMID, describe, pyramid_units


def test_adds_only_above_entry_and_never_on_a_loss():
    closes = [100, 98, 104, 106, 111, 95, 120, 121]
    raw = [1, 1, 1, 1, 1, 1, 1, 0]
    units, adds = pyramid_units(closes, raw, 25, 25, 5)
    # 98 is below the entry: hold. 106 passes +5%, 111 passes +10%, 120 passes +15% (full), 121 is the sell bar.
    assert units.tolist() == [0.25, 0.25, 0.25, 0.5, 0.75, 0.75, 1.0, 0.0]
    assert adds.tolist() == [False, False, False, True, True, False, True, False]


def test_big_jump_passes_several_levels():
    units, adds = pyramid_units([100, 116], [1, 1], 25, 25, 5)
    assert units[-1] == 1.0 and adds[-1]


def test_new_trade_starts_from_its_own_entry():
    closes = [100, 120, 120, 50, 56, 50]
    raw = [1, 1, 0, 1, 1, 1]
    units, _ = pyramid_units(closes, raw, 50, 50, 10)
    assert units.tolist() == [0.5, 1.0, 0.0, 0.5, 1.0, 1.0]


def test_describe_counts_adds():
    assert "up to 3 adds, full at +15%" in describe(25, 25, 5)
    assert SIZING_FULL != SIZING_PYRAMID


def _bars(closes):
    return pd.DataFrame({"Close": closes}, index=pd.bdate_range("2021-01-01", periods=len(closes)))


def test_pyramid_with_100_first_buy_matches_full_position():
    from types import SimpleNamespace

    from App import equity_with_costs, run_rule_positions

    rng = np.random.default_rng(3)
    df = _bars(100 * np.exp(np.cumsum(rng.normal(0.001, 0.02, 120))))
    buy = pd.Series(False, index=df.index)
    sell = pd.Series(False, index=df.index)
    buy.iloc[[5, 60]] = True
    sell.iloc[[40, 100]] = True
    base = dict(setup="ma_rule", max_hold_bars=0, pyramid_first_pct=100.0, pyramid_add_pct=25.0, pyramid_step_pct=5.0)
    full = run_rule_positions(df, buy, sell, SimpleNamespace(**base, sizing=SIZING_FULL))
    pyr = run_rule_positions(df, buy, sell, SimpleNamespace(**base, sizing=SIZING_PYRAMID))
    full_equity, full_costs, _ = equity_with_costs(full, 10_000, "tiered", 0.01)
    pyr_equity, pyr_costs, _ = equity_with_costs(pyr, 10_000, "tiered", 0.01)
    assert pyr_equity.iloc[-1] == pytest.approx(full_equity.iloc[-1], rel=1e-3)
    assert pyr_costs == pytest.approx(full_costs, rel=0.05)


def test_pyramid_equity_holds_cash_until_adds():
    from types import SimpleNamespace

    from App import equity_with_costs, run_rule_positions

    df = _bars([100.0, 100.0, 110.0, 110.0, 110.0])
    buy = pd.Series([True, False, False, False, False], index=df.index)
    sell = pd.Series([False, False, False, True, False], index=df.index)
    s = SimpleNamespace(setup="ma_rule", max_hold_bars=0, sizing=SIZING_PYRAMID,
                        pyramid_first_pct=50.0, pyramid_add_pct=50.0, pyramid_step_pct=5.0)
    traded = run_rule_positions(df, buy, sell, s)
    equity, _, orders = equity_with_costs(traded, 10_000, "none", 0.0)
    # $5,000 at 100 (50 shares), $5,000 at 110 (45.45 shares): sold at 110 -> 50 x 10 = $500 gain.
    assert equity.iloc[-1] == pytest.approx(10_500, abs=1)
    assert orders == 3


def test_stop_sells_all_until_next_entry():
    closes = [100, 95, 91, 120, 130, 100, 140]
    raw = [1, 1, 1, 1, 1, 0, 1]
    units, _ = pyramid_units(closes, raw, 25, 25, 5, 8)
    # 91 is 9% under the entry: out, and no buying back on the rise until the trend re-enters (last bar).
    assert units.tolist() == [0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.25]
