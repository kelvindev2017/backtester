import numpy as np
import pandas as pd
import pytest

from analysis import portfolio as pf


def closes(n=800, seed=1):
    index = pd.bdate_range("2015-01-01", periods=n)
    rng = np.random.default_rng(seed)
    data = {
        "UP": 100 * np.exp(np.cumsum(np.full(n, 0.0005))),
        "CALM": 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.003, n))),
        "WILD": 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.03, n))),
    }
    frame = pd.DataFrame(data, index=index)
    frame["NEW"] = frame["UP"].where(frame.index >= index[400])    # starts later
    frame["OLD"] = frame["UP"]
    return frame


def test_fixed_mix_without_rules_tracks_its_assets():
    px = closes()
    spec = pf.PortfolioSpec([pf.Holding("UP", 1.0)], rebalance="M", cost=0.0)
    returns, held, _, begin = pf.simulate(px[["UP"]], pd.Series(0.0, index=px.index), spec)
    assert begin == px.index[0]
    assert np.isclose((1 + returns).prod(), px["UP"].iloc[-1] / px["UP"].iloc[0])
    assert np.allclose(held["UP"], 1.0)


def test_stand_in_fills_the_years_before_a_ticker_existed():
    px = closes()
    level, source = pf.splice(px["NEW"], [px["OLD"]])
    assert level.first_valid_index() == px.index[0]
    assert source.iloc[100] == "OLD" and source.iloc[500] == "NEW"
    assert np.isclose(level.iloc[-1] / level.iloc[0], px["UP"].iloc[-1] / px["UP"].iloc[0])
    spec = pf.PortfolioSpec([pf.Holding("NEW", 1.0, stand_ins=("OLD",))])
    prices, table = pf.build_prices(px, spec)
    assert table.loc[0, "Stand-ins used"] == "OLD"
    assert prices["NEW"].first_valid_index() == px.index[0]


def test_inverse_volatility_gives_the_calm_asset_more():
    px = closes()
    spec = pf.PortfolioSpec([pf.Holding("CALM", 0.5, sleeve="rp"), pf.Holding("WILD", 0.5, sleeve="rp")],
                            sleeves={"rp": pf.SleeveRule(weighting="Inverse volatility")})
    targets = pf.target_weights(px, spec).iloc[-1]
    assert targets["CALM"] > 0.8 and np.isclose(targets.sum(), 1.0)


def test_trend_filter_moves_to_cash_below_the_average():
    px = closes()
    falling = px["UP"].iloc[::-1].to_numpy()
    px["DOWN"] = falling
    spec = pf.PortfolioSpec([pf.Holding("DOWN", 1.0, trend_lines=pf.parse_trend_lines("50"))])
    targets = pf.target_weights(px, spec)
    assert targets["DOWN"].iloc[100:].eq(0).all()
    cash = pd.Series(0.0001, index=px.index)
    returns, *_ = pf.simulate(px[["DOWN"]], cash, spec)
    assert returns.iloc[5:].gt(0).all()          # earns cash every day, never holds the falling asset


def test_volatility_target_scales_down_a_wild_asset():
    px = closes()
    spec = pf.PortfolioSpec([pf.Holding("WILD", 1.0, sleeve="v")], sleeves={"v": pf.SleeveRule(vol_target=0.10)})
    weight = pf.target_weights(px, spec)["WILD"].iloc[100:]
    assert weight.max() <= 1.0 and weight.median() < 0.4


def test_leverage_and_rebalance_days():
    px = closes()
    spec = pf.PortfolioSpec([pf.Holding("UP", 1.0)], leverage=1.5, rebalance="W")
    assert np.isclose(pf.target_weights(px, spec)["UP"].iloc[-1], 1.5)
    flags = pf.rebalance_flags(px.index, "W")
    assert all(day.weekday() == 4 for day in px.index[flags][:-1])
    assert pf.next_rebalance_day(pd.Timestamp("2026-11-24"), "W") == pd.Timestamp("2026-11-27")
    assert pf.next_rebalance_day(pd.Timestamp("2026-11-27"), "W") == pd.Timestamp("2026-12-04")


def test_stats_and_targets():
    index = pd.bdate_range("2020-01-01", periods=504)
    returns = pd.Series(0.0004, index=index)
    returns.iloc[300:310] = -0.012                     # about an 11% fall in 2021
    row = pf.stats(returns)
    assert row["Max drawdown %"] == pytest.approx(-11.4, abs=0.3)
    checks = pf.target_check(row, 10, 10, 15)
    assert checks == {"Return": row["Return %/yr"] > 10, "Max drawdown": False, "Yearly drawdown": True}


@pytest.mark.parametrize("name", list(pf.PRESETS))
def test_presets_build(name):
    spec = pf.preset_spec(name)
    assert spec.holdings and abs(sum(h.weight for h in spec.holdings) - 1) < 1e-9


def test_trend_lines_parse():
    assert pf.parse_trend_lines("200") == ((200, 1.0),)
    assert pf.parse_trend_lines(200.0) == ((200, 1.0),)
    assert pf.parse_trend_lines("") == () and pf.parse_trend_lines("0") == () and pf.parse_trend_lines(None) == ()
    assert pf.parse_trend_lines("20, 50, 100, 200") == ((20, 0.25), (50, 0.25), (100, 0.25), (200, 0.25))
    assert pf.parse_trend_lines("50:40, 200:60") == ((50, 0.4), (200, 0.6))
    assert pf.trend_lines_text(pf.parse_trend_lines("50:40, 200:60")) == "50:40, 200:60"
    for bad in ("abc", "50:40, 200", "-5"):
        with pytest.raises(ValueError):
            pf.parse_trend_lines(bad)


def test_stepped_trend_sizes_down_line_by_line():
    # Up for 300 days, then down: the 20-day line breaks first, then 50, then 200.
    index = pd.bdate_range("2015-01-01", periods=420)
    price = pd.Series(np.r_[np.linspace(100, 200, 300), np.linspace(200, 150, 120)], index=index)
    kept = pf.trend_share(price, pf.parse_trend_lines("20, 50, 200"))
    assert np.isclose(kept.iloc[299], 1.0)
    steps = kept.iloc[300:].round(6).drop_duplicates().tolist()
    assert steps == [1.0, pytest.approx(2 / 3), pytest.approx(1 / 3), 0.0]
    assert pf.trend_share(price, pf.parse_trend_lines("50:40, 200:60")).iloc[-1] == 0.0


def test_one_table_rows_build_the_study_strategy():
    spec = pf.preset_spec("Low drawdown (study): QQQ trend + risk parity")
    qqq = next(h for h in spec.holdings if h.ticker == "QQQ")
    assert spec.rule(qqq.sleeve).vol_target == 0.10 and spec.rule(qqq.sleeve).weighting == "Fixed"
    group = {h.sleeve for h in spec.holdings if h.ticker != "QQQ"}
    assert group == {pf.INVERSE_GROUP} and spec.rule(pf.INVERSE_GROUP).weighting == pf.INVERSE_GROUP


def test_fixed_rows_are_separate_and_inverse_rows_share_a_target():
    rows = [{"Ticker": "A", "Weight %": 30, "Vola target %": 10},
            {"Ticker": "A", "Weight %": 20},
            {"Ticker": "B", "Weight %": 25, "Sizing": "Inverse volatility"},
            {"Ticker": "C", "Weight %": 25, "Sizing": "Inverse volatility", "Vola target %": 8, "Max exposure %": 150},
            {"Ticker": "D", "Weight %": 0},
            {"Ticker": "E", "Weight %": 5, "Trend lines": "abc"}]
    spec, notes = pf.spec_from_rows(rows)
    a1, a2 = [h for h in spec.holdings if h.ticker == "A"]
    assert a1.sleeve != a2.sleeve and spec.rule(a1.sleeve).vol_target == 0.10 and spec.rule(a2.sleeve).vol_target == 0
    group = spec.rule(pf.INVERSE_GROUP)
    assert group.vol_target == 0.08 and group.max_exposure == 1.5
    assert any("D" in n for n in notes) and any("E trend period" in n for n in notes)
    assert [h.ticker for h in spec.holdings] == ["A", "A", "B", "C", "E"]


def test_monte_carlo_keeps_the_days_and_varies_the_order():
    px = closes()
    returns = px["WILD"].pct_change().dropna()
    paths = pf.monte_carlo(returns, n_paths=200, seed=3)
    assert len(paths) == 200
    real = pf.stats(returns)
    assert paths["Max drawdown %"].min() < paths["Max drawdown %"].max()
    assert paths["Return %/yr"].median() == pytest.approx(real["Return %/yr"], abs=15)
    summary = pf.monte_carlo_summary(paths, 10, 10, 15)
    assert 0 <= summary["All three met %"] <= summary["Return target met %"] <= 100
    assert summary["Max drawdown %, bad 5%"] <= summary["Max drawdown %, median"]


def test_nearby_settings_only_vary_rules_in_use():
    plain = pf.preset_spec("5-ETF mix")
    labels = [label for label, _ in pf.nearby_specs(plain)]
    assert labels == ["Rebalance monthly", "Rebalance yearly", "Trading costs x3"]
    study = pf.preset_spec("Low drawdown (study): QQQ trend + risk parity")
    variants = dict(pf.nearby_specs(study))
    assert variants["Trend lines 25% longer"].holdings[0].trend_lines == ((250, 1.0),)
    assert study.holdings[0].trend_lines == ((200, 1.0),)          # the original is untouched
    assert variants["Rebalance daily"].rebalance == "D"


def test_tuning_forward_and_walk_forward():
    px = closes(n=1600)
    spec = pf.PortfolioSpec([pf.Holding("WILD", 0.5, trend_lines=((50, 1.0),)), pf.Holding("CALM", 0.5)])
    cash = pd.Series(0.0, index=px.index)
    grid = pf.grid_returns(px, cash, spec)
    assert len(grid) == len(pf.TREND_FACTORS) * len(pf.TUNE_REBALANCES)      # no vol target: not varied
    table = pf.tune_and_forward(grid, spec, px.index[1000])
    assert table["As set"].sum() == 1 and table["Tuning rank"].iloc[0] == 1
    walked, picks = pf.walk_forward(grid, min_years=2)
    assert walked.index[0].year == min(r.index[0] for r in grid.values()).year + 2
    assert walked.index.is_unique and len(picks) == walked.index.year.nunique()


def test_missed_rebalances_and_swaps():
    px = closes()
    spec = pf.PortfolioSpec([pf.Holding("WILD", 0.5), pf.Holding("CALM", 0.5)], rebalance="D")
    cash = pd.Series(0.0, index=px.index)
    full = pf.simulate(px, cash, spec)[0]
    missed = pf.simulate(px, cash, spec, skip_share=0.5, seed=1)[0]
    assert not np.allclose(full, missed)
    assert pf.parse_swaps("QQQ>SPY; tlt=ief, GLD->IAU, junk") == [("QQQ", "SPY"), ("TLT", "IEF"), ("GLD", "IAU")]
    swapped = pf.swapped_spec(pf.preset_spec("5-ETF mix"), "VXUS", "EFA")
    assert "EFA" in swapped.tickers() and "VXUS" not in swapped.tickers()
    assert "QQQ>SPY" in pf.swap_suggestions(pf.preset_spec("Low drawdown (study): QQQ trend + risk parity"))


def test_pyramid_entry_builds_trend_holdings_in_steps():
    import numpy as np
    import pandas as pd
    from analysis import portfolio as pf

    index = pd.bdate_range("2020-01-01", periods=60)
    # Flat at 100 under its 5-day line, then a steady climb: the trend turns on, then the close passes +5%, +10%.
    price = pd.Series(np.r_[np.linspace(105, 100, 20), 100 * 1.01 ** np.arange(1, 41)], index=index)
    prices = pd.DataFrame({"AAA": price})
    holding = pf.Holding("AAA", 1.0, trend_lines=((5, 1.0),), pyramid=(25, 25, 5))
    plain = pf.target_weights(prices, pf.PortfolioSpec([pf.Holding("AAA", 1.0, trend_lines=((5, 1.0),))]))["AAA"]
    built = pf.target_weights(prices, pf.PortfolioSpec([holding]))["AAA"]
    on = plain.gt(0).idxmax()
    assert plain[on] == 1.0 and built[on] == 0.25
    entry = price[on]
    first_add = price.index[(price >= entry * 1.05) & (price.index > on)][0]
    assert built[first_add] == 0.5 and built[:first_add].iloc[:-1].max() == 0.25
    assert built.iloc[-1] == 1.0
    # No trend lines: always held in full, the pyramid does nothing.
    flat = pf.target_weights(prices, pf.PortfolioSpec([pf.Holding("AAA", 1.0)]))["AAA"]
    assert (flat.dropna() == 1.0).all()


def test_spec_from_rows_buy_per_row():
    from analysis import portfolio as pf

    rows = [{"Ticker": "QQQ", "Weight %": 40, "Buy": pf.PYRAMID, "Trend lines": "200",
             "First buy %": 50, "Each add %": 25, "Add every +%": 3},
            {"Ticker": "SMH", "Weight %": 20, "Buy": pf.PYRAMID, "Trend lines": "100"},
            {"Ticker": "SPY", "Weight %": 20, "Buy": pf.BUY_TREND, "Trend lines": "200", "First buy %": 50},
            {"Ticker": "IEF", "Weight %": 10, "Sizing": "Inverse volatility", "Buy": pf.PYRAMID, "Trend lines": "50"},
            {"Ticker": "TLT", "Weight %": 10, "Buy": pf.PYRAMID}]
    spec, notes = pf.spec_from_rows(rows)
    assert [h.pyramid for h in spec.holdings] == [(50.0, 25.0, 3.0), pf.PYRAMID_DEFAULTS, (), pf.PYRAMID_DEFAULTS, ()]
    # Pyramid buying works inside the inverse volatility group too.
    assert spec.holdings[3].sleeve == pf.INVERSE_GROUP
    assert any("TLT pyramid" in note for note in notes)
    # Old tables: "Weighting" column, and the pyramid as a sizing.
    spec, _ = pf.spec_from_rows([{"Ticker": "SPY", "Weight %": 100, "Weighting": "Inverse volatility"}])
    assert spec.holdings[0].sleeve == pf.INVERSE_GROUP and pf.COLUMNS[3:5] == ["Sizing", "Buy"]
    spec, _ = pf.spec_from_rows([{"Ticker": "SPY", "Weight %": 100, "Sizing": pf.PYRAMID, "Trend lines": "200"}])
    assert spec.holdings[0].pyramid == pf.PYRAMID_DEFAULTS and spec.holdings[0].sleeve != pf.INVERSE_GROUP


def test_built_in_stand_ins_without_a_column():
    from analysis import portfolio as pf

    assert "Stand-ins" not in pf.COLUMNS
    rows = pf.preset_rows("5-ETF mix")
    assert all("Stand-ins" not in row for row in rows)
    spec, _ = pf.spec_from_rows(rows)
    stands = {h.ticker: h.stand_ins for h in spec.holdings}
    assert stands["SPYM"] == ("SPY",) and stands["VXUS"] == ("VEU", "EFA") and stands["SOXX"] == ()
    spec, _ = pf.spec_from_rows(pf.preset_rows("Low drawdown (study): QQQ trend + risk parity"))
    assert {h.ticker: h.stand_ins for h in spec.holdings}["GLD"] == ("GC=F",)


def test_trend_columns_method_period_and_type():
    # Old tables ('Trend lines' = '200') read as a 200-day SMA; new ones name the method, period and period type.
    assert pf.trend_columns({"Trend lines": "200"}) == ("SMA", "200", "Day")
    assert pf.trend_columns({"Trend line": "ema", "Trend period": 10, "Period type": "month"}) == ("EMA", 10, "Month")
    assert pf.trend_columns({"Trend period": "50"}) == ("SMA", "50", "Day")
    assert pf.trend_columns({"Trend line": None, "Trend period": ""})[0] is None
    spec, notes = pf.spec_from_rows([
        {"Ticker": "A", "Weight %": 50, "Trend line": "EMA", "Trend period": "10", "Period type": "Month"},
        {"Ticker": "B", "Weight %": 50, "Trend line": "SMA", "Trend period": ""}])
    a, b = spec.holdings
    assert (a.trend_method, a.trend_unit, a.trend_lines) == ("EMA", "Month", ((10, 1.0),))
    assert b.trend_lines == () and any("B SMA (needs a Trend period" in n for n in notes)
    assert pf.warmup_days(spec) == 10 * 21 + 21


def test_monthly_sma_checks_only_at_month_end():
    index = pd.bdate_range("2020-01-01", "2021-12-31")
    price = pd.Series(np.linspace(100, 200, len(index)), index=index)
    price[index >= "2021-06-10"] = 50.0                        # a crash in the middle of June
    kept = pf.trend_share(price, ((3, 1.0),), "SMA", "Month")
    assert kept["2021-06-15"] == 1.0                           # still on until June's close is checked
    assert kept["2021-07-01"] == 0.0
    daily = pf.trend_share(price, ((3, 1.0),), "SMA", "Day")
    assert daily["2021-06-15"] == 0.0
    ema = pf.trend_share(price, ((3, 1.0),), "EMA", "Week")
    assert ema["2021-05-03"] == 1.0 and ema["2021-07-01"] == 0.0


def test_bocpd_trend_turns_off_after_a_fall_and_on_after_a_rise():
    rng = np.random.default_rng(0)
    index = pd.bdate_range("2015-01-01", periods=1500)
    drift = np.where(np.arange(1500) < 800, 0.001, -0.003)
    drift[1200:] = 0.003
    price = pd.Series(100 * np.cumprod(1 + drift + rng.normal(0, 0.01, 1500)), index=index)
    kept = pf.trend_share(price, ((12, 1.0),), "BOCPD", "Month")
    assert kept.iloc[700] == 1.0 and kept.iloc[1000] == 0.0 and kept.iloc[-1] == 1.0
    assert set(kept.unique()) <= {0.0, 1.0}
    holding = pf.Holding("X", 1.0, trend_lines=((12, 1.0),), trend_method="BOCPD", trend_unit="Month")
    (periods, share, on, detail), = pf.trend_now(price, holding)
    assert on and detail.endswith("% up") and pf.trend_label(holding) == "BOCPD 12-month"


def test_bocpd_preset_builds():
    spec = pf.preset_spec("5-ETF mix, BOCPD trend (48 months, checked monthly), inverse volatility")
    assert all(h.trend_method == "BOCPD" and h.trend_unit == "Month" and h.trend_lines == ((48, 1.0),)
               for h in spec.holdings)
    assert pf.warmup_days(spec) >= pf.BOCPD_WARMUP


def test_a_day_only_a_stand_in_traded_is_dropped():
    index = pd.bdate_range("2024-01-01", periods=5)
    closes = pd.DataFrame({"GLD": [1.0, 1.1, 1.2, 1.3, np.nan], "GC=F": [10.0, 11, 12, 13, 14]}, index=index)
    spec = pf.PortfolioSpec([pf.Holding("GLD", 1.0, stand_ins=("GC=F",))])
    prices, _ = pf.build_prices(closes, spec)
    assert prices.index[-1] == index[3]
