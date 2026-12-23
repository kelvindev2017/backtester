import numpy as np
import pandas as pd

from analysis import trend_lab


def regime_prices(seed=1):
    """Two years up, one year down, two years up: daily returns with a clear change in the mean."""

    rng = np.random.default_rng(seed)
    means = [0.0015] * 504 + [-0.002] * 252 + [0.0015] * 504
    returns = rng.normal(means, 0.01)
    index = pd.bdate_range("2010-01-01", periods=len(returns))
    return pd.Series(100 * np.cumprod(1 + returns), index=index)


def test_trend_model_finds_the_down_year():
    close = regime_prices()
    run = trend_lab.bocpd_trend(close.pct_change(), expected_days=250, heat_max_run=1500)
    p_up = run.daily["p_up"]
    assert p_up.iloc[400:500].mean() > 0.7
    assert p_up.iloc[650:750].mean() < 0.3
    # The run restarts near the turn (day 504), not long before it.
    changes = run.daily.index[run.daily["change"]]
    assert any(close.index[480] <= day <= close.index[620] for day in changes)
    assert run.heat.shape[1] > 0 and np.allclose(run.heat.sum(axis=0)[5:], 1.0, atol=1e-6)


def test_hold_with_bands_reads_only_on_decision_days():
    index = pd.bdate_range("2024-01-01", "2024-03-29")
    score = pd.Series(0.3, index=index)
    score[index > "2024-01-15"] = 0.9
    held = trend_lab.hold_with_bands(score, 0.6, 0.4, "M")
    assert held[:"2024-01-30"].eq(0).all()          # January's last close is the first read above 0.6
    assert held["2024-01-31":].eq(1).all()
    daily = trend_lab.hold_with_bands(score, 0.6, 0.4, "D")
    assert daily["2024-01-16"] == 1


def test_band_keeps_position_between_levels():
    index = pd.bdate_range("2024-01-01", periods=5)
    held = trend_lab.hold_with_bands(pd.Series([0.7, 0.5, 0.45, 0.3, 0.5], index=index), 0.6, 0.4, "D")
    assert list(held) == [1, 1, 1, 0, 0]


def test_strategy_trades_at_next_close_with_cost():
    index = pd.bdate_range("2024-01-01", periods=4)
    close = pd.Series([100, 110, 121, 121], index=index, dtype=float)
    held = pd.Series([1, 1, 0, 0], index=index, dtype=float)
    returns = trend_lab.strategy_returns(close, held, cost_pct=1.0)
    assert np.allclose(returns, [0, 0.1 - 0.01, 0.1, -0.01])


def test_range_model_finds_ranges_and_breakouts():
    rng = np.random.default_rng(3)
    levels = [100] * 120 + [130] * 120 + [110] * 120
    close = pd.Series(np.array(levels) * np.exp(rng.normal(0, 0.008, len(levels))),
                      index=pd.bdate_range("2020-01-01", periods=len(levels)))
    run = trend_lab.bocpd_ranges(close, expected_days=60)
    assert 2 <= len(run.ranges) <= 12
    held = trend_lab.range_breakout_signal(close, run.daily, "D")
    assert held.iloc[230] == 1                       # above the first range's high
    assert held.iloc[255:270].eq(0).all()            # fell below the 130 range's low


def test_moving_average_signal():
    close = regime_prices(2)
    held = trend_lab.average_signal(close, 20, 50, "EMA", "D")
    assert held.iloc[:49].isna().all()
    assert held.iloc[400:500].mean() > 0.7 and held.iloc[650:750].mean() < 0.3
