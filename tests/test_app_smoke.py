"""Run App.py headlessly with Yahoo Finance and SEC calls replaced by synthetic data."""

import json
from types import SimpleNamespace
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
import yfinance as yf

from tests.conftest import make_bars

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP_PATH = str(Path(__file__).resolve().parents[1] / "App.py")


def fake_daily(start, end):
    index = pd.bdate_range(start, pd.Timestamp(end) - pd.Timedelta(days=1))
    rng = np.random.default_rng(5)
    n = len(index)
    closes = np.linspace(80, 140, n) + 6 * np.sin(np.arange(n) / 15) + rng.normal(0, 0.8, n)
    volumes = rng.uniform(0.8e6, 1.2e6, n)
    # Breakout on the second-to-last bar, held on the last one, so the signal
    # survives whether or not the app drops today's in-progress bar.
    closes[-2] = closes[-26:-2].max() * 1.03
    closes[-1] = closes[-2] * 1.003
    volumes[-2] = 3.5e6
    return make_bars(closes, volumes, index=index, seed=5)


def fake_intraday():
    frames = []
    # Sessions up to yesterday: before the US open, today's session would still be in the future.
    for day in pd.bdate_range(end=pd.Timestamp.today().normalize() - pd.Timedelta(days=1), periods=3):
        index = pd.date_range(f"{day:%Y-%m-%d} 09:30", periods=78, freq="5min", tz="America/New_York")
        frames.append(make_bars(np.linspace(140, 146, 78), index=index, spread=0.001, seed=day.day))
    return pd.concat(frames)


def fake_download(tickers, start=None, end=None, interval="1d", **kwargs):
    if interval in ("1m", "5m", "15m"):
        return fake_intraday()
    if isinstance(tickers, list):
        frames = {symbol: fake_daily(start, end) for symbol in tickers}
        return pd.concat(frames, axis=1).swaplevel(0, 1, axis=1)
    return fake_daily(start, end)


class FakeTicker:
    def __init__(self, symbol):
        self.symbol = symbol
        self.info = {"forwardPE": 25.0, "trailingPegRatio": 1.4, "sector": "Technology"}
        self.quarterly_income_stmt = pd.DataFrame()
        self.quarterly_cashflow = pd.DataFrame()
        self.revenue_estimate = pd.DataFrame({"avg": [12e9, 13e9]}, index=pd.Index(["0q", "+1q"], name="period"))
        self.earnings_estimate = pd.DataFrame({"avg": [2.1, 9.0], "growth": [0.2, 0.25]}, index=["0q", "+1y"])

    def get_news(self, count=10, tab="news"):
        now = pd.Timestamp.now(tz="UTC")
        return [{"id": f"{self.symbol}-{n}", "content": {
            "contentType": "STORY", "title": f"{self.symbol} story {n} costs $5", "summary": "A <b>short</b> summary.",
            "pubDate": f"{now - pd.Timedelta(hours=5 * n + 1):%Y-%m-%dT%H:%M:%SZ}",
            "provider": {"displayName": "Wire"}, "canonicalUrl": {"url": f"https://example.com/{self.symbol}/{n}"},
            "finance": {"stockTickers": [{"symbol": self.symbol}]}}} for n in range(3)]

    def get_earnings_dates(self, limit=100):
        # Midnight dates: a time of day between 1 and 2 am lands in the ambiguous hour when DST ends on Nov 1.
        dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=28, freq="QS-FEB", tz="America/New_York")
        eps = np.linspace(0.8, 2.0, len(dates))
        return pd.DataFrame(
            {"EPS Estimate": eps * 0.97, "Reported EPS": eps, "Surprise(%)": 3.0},
            index=pd.Index(dates, name="Earnings Date"),
        )


def offline_urlopen(*args, **kwargs):
    raise OSError("network disabled in tests")


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(yf, "download", fake_download)
    monkeypatch.setattr(yf, "Ticker", FakeTicker)
    monkeypatch.setattr(urllib.request, "urlopen", offline_urlopen)


def start_app(timeout=180):
    app = AppTest.from_file(APP_PATH, default_timeout=timeout)
    app.secrets["password"] = "pw"
    # The browser hands back the saved settings; AppTest has no browser, so start as if nothing was saved.
    app.session_state["_settings_loaded"] = True
    app.run()
    app.text_input[0].input("pw").run()
    return app


def open_tab(app, label):
    # AppTest cannot click a tab, and each run resets the tabs to the first one, so set the open tab every run.
    app.session_state["main_tab"] = label
    app.run()
    assert not app.exception, app.exception
    return app


def test_app_runs_both_tabs(offline):
    app = start_app()
    assert [tab.label for tab in app.tabs] == ["News", "Stock Screener", "Economic analysis", "Market Analysis",
                                               "Industry Analysis", "Stock Fundamentals", "Valuation Model",
                                               "Semicon Supply Chain", "Backtest", "Portfolio", "Trend Lab",
                                               "Signal Analysis & Trade Plan", "Validate", "Trade Journal"]
    open_tab(app, "Signal Analysis & Trade Plan")
    next(box for box in app.selectbox if box.label == "Signal rule").select("Breakout (new high/low on volume)")
    open_tab(app, "Signal Analysis & Trade Plan")
    assert not app.exception, app.exception
    rendered = " ".join(
        [element.value for element in app.success] + [element.value for element in app.warning]
        + [element.value for element in app.info] + [element.value for element in app.error]
    )
    assert "AAPL" in rendered
    assert any("Trade plan" in element.value for element in app.subheader)


def test_economic_analysis_tab(offline, monkeypatch):
    import analysis.economy
    fred = {
        "CPIAUCSL": pd.Series(np.linspace(250, 320, 120), index=pd.date_range("2016-01-01", periods=120, freq="MS")),
        "UNRATE": pd.Series(np.linspace(5, 4, 120), index=pd.date_range("2016-01-01", periods=120, freq="MS")),
        "USREC": pd.Series([0] * 50 + [1] * 3 + [0] * 67, index=pd.date_range("2016-01-01", periods=120, freq="MS")),
    }

    def fake_fred(series_id, timeout=30):
        if series_id not in fred:
            raise OSError("not in the test data")
        return fred[series_id]

    monkeypatch.setattr(analysis.economy, "fred_series", fake_fred)
    app = start_app()
    assert not app.exception, app.exception
    # News opens first.
    assert app.sidebar.header[0].value == "News"
    app = open_tab(app, "Economic analysis")
    assert app.sidebar.header[0].value == "Economic analysis"
    assert [element.value for element in app.subheader] == ["Asset classes compared", "S&P 500 vs the US economy"]
    assert any("Correlation with Stock (S&P 500)" in str(frame.value.columns) for frame in app.dataframe)
    # FEDFUNDS is missing from the fake data: a warning, and the other panels still draw.
    assert any("FEDFUNDS" in element.value for element in app.warning)
    assert any("Unemployment rate: 4.00%" in element.value for element in app.markdown)

    # Each asset against its own high.
    next(radio for radio in app.radio if radio.key == "economy_asset_scale").set_value("Highest = 100%")
    app = open_tab(app, "Economic analysis")
    assert any("highest value" in chart.proto.spec for chart in app.get("plotly_chart"))

    # Stock (S&P 500) can be removed like any other asset; the correlation panel and column go with it.
    next(box for box in app.multiselect if box.key == "economy_assets").unselect("Stock (S&P 500)")
    app = open_tab(app, "Economic analysis")
    assert not any("Correlation" in str(frame.value.columns) for frame in app.dataframe)
    assert any("Gold (GLD)" in str(frame.value.index) for frame in app.dataframe)


def test_validate_tab_runs(offline):
    app = open_tab(start_app(300), "Validate")
    next(box for box in app.text_input if box.label.startswith("Tickers")).input("AAA, BBB")
    open_tab(app, "Validate")
    next(button for button in app.button if button.label == "Run validation").click()
    open_tab(app, "Validate")
    assert not app.exception, app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    assert int(metrics["Signals replayed"].replace(",", "")) > 0
    assert any("Does the confidence score mean anything?" in element.value for element in app.subheader)


def test_one_signal_rule_drives_every_tab(offline):
    app = open_tab(start_app(), "Backtest")
    rule = next(box for box in app.selectbox if box.label == "Signal rule")
    assert rule.value == "Moving-average rule"
    assert any(box.label == "Fast MA Type" for box in app.selectbox)
    assert [box.label for box in app.number_input].count("Account size ($)") == 1

    rule.select("Breakout (new high/low on volume)")

    open_tab(app, "Backtest")
    assert not app.exception, app.exception
    assert not any(box.label == "Fast MA Type" for box in app.selectbox)
    assert any("Breakout (new high/low on volume) signals" in element.value for element in app.info)

    # The setting survives a visit to another tab and is shared by the strategy tabs.
    open_tab(app, "Market Analysis")
    assert not any(box.label == "Signal rule" for box in app.selectbox)
    open_tab(app, "Signal Analysis & Trade Plan")
    assert next(box for box in app.selectbox if box.label == "Signal rule").value == "Breakout (new high/low on volume)"


def test_setup_periods_are_editable(offline):
    app = open_tab(start_app(), "Backtest")
    rule = next(box for box in app.selectbox if box.label == "Signal rule")
    assert not any(char.isdigit() for option in rule.options for char in option)

    rule.select("Pullback in trend (dip to the EMA, then reversal)")

    open_tab(app, "Backtest")
    labels = [box.label for box in app.number_input]
    for label in ["Trend fast MA (bars)", "Trend slow MA (bars)", "Pullback EMA (bars)", "Swing high lookback (bars)",
                  "Pullback window (bars)", "Min dip depth (ATR)"]:
        assert label in labels
    next(box for box in app.number_input if box.label == "Pullback EMA (bars)").set_value(12)
    open_tab(app, "Backtest")
    assert not app.exception, app.exception

    next(box for box in app.selectbox if box.label == "Signal rule").select("Reversal (buy a breakdown in an uptrend)")

    open_tab(app, "Backtest")
    next(box for box in app.number_input if box.label == "Breakdown lookback (bars)").set_value(10)
    open_tab(app, "Backtest")
    assert not app.exception, app.exception
    assert any("prior 10-bar low" in element.value for element in app.caption)


def result_tables(app):
    """The screener's results tables (the conditions table is a dataframe too)."""

    return [frame for frame in app.dataframe if "Ticker" in frame.value.columns]


def test_screener_tab_scans_a_custom_list(offline):
    app = open_tab(start_app(), "Stock Screener")
    assert app.sidebar.header[0].value == "Stock Screener"
    next(box for box in app.selectbox if box.label == "Universe").select("Custom list").run()
    next(button for button in app.button if button.key == "screener_load_btn").click().run()
    assert not app.exception, app.exception
    assert "stocks pass" in " ".join(element.value for element in app.success)
    conditions = condition_editor(app)
    assert list(conditions["Reads as"]) == ["Close > SMA 50", "SMA 50 > SMA 200", "Close > SMA 200"]

    # Any signal, including the rate of change of a moving average, is one row of the table.
    set_conditions(app, [{"Signal": "Rate of change", "Line": "SMA 200", "Op": ">", "Value": "0", "Days": 20},
                         {"Signal": "P/E", "Op": "Between", "Value": "0 to 30"},
                         {"Signal": "Moving average", "Line": "Close", "Op": ">", "Value": "nonsense"}])
    assert not app.exception, app.exception
    assert list(condition_editor(app)["Reads as"]) == ["SMA 200 change over 20d > 0%", "P/E 0 to 30",
                                                       "⚠ Value: Close, SMA 200, EMA 20 or a number"]
    assert "SMA 200 change over 20d > 0%" in " ".join(element.value for element in app.success)

    next(button for button in app.button if button.label == "+ Add condition").click().run()
    assert len(condition_editor(app)) == 4

    # Conditions and loaded data survive a visit to another tab.
    open_tab(app, "Industry Analysis")
    open_tab(app, "Stock Screener")
    assert len(condition_editor(app)) == 4
    assert "stocks pass" in " ".join(element.value for element in app.success)


def condition_editor(app):
    """The conditions table (a data editor) as a DataFrame."""

    return next(frame.value for frame in app.dataframe if "Reads as" in frame.value.columns)


def set_conditions(app, rows):
    """Replace the screen's conditions, as if typed into the table."""

    from analysis.condition_table import COLUMNS, default_row

    app.session_state["screen_table"] = pd.DataFrame([{**default_row(row["Signal"]), **row} for row in rows],
                                                     columns=COLUMNS)
    app.session_state["screen_table_version"] = app.session_state["screen_table_version"] + 1
    app.run()


def test_market_and_industry_tabs(offline, monkeypatch):
    import analysis.universe
    # Only the Dow list is built in; the others come from the web, so give Nasdaq-100 a small fake list.
    real_members = analysis.universe.load_us_index_members
    monkeypatch.setattr(analysis.universe, "load_us_index_members",
                        lambda name: real_members("Dow Jones 30").head(8) if name == "Nasdaq-100" else real_members(name))
    app = open_tab(start_app(), "Market Analysis")
    assert app.sidebar.header[0].value == "Market Analysis"
    # Index trends come from the data preloaded at start; breadth waits for its button.
    assert any("Market filter" in element.value for element in list(app.success) + list(app.error))
    assert any(header.value == "Volatility (VIX)" for header in app.subheader)
    assert any(metric.label == "VIX" for metric in app.metric)
    assert any("VIX, last year" in chart.proto.spec for chart in app.get("plotly_chart"))
    next(box for box in app.selectbox if box.key == "market_index").select("Dow Jones")
    open_tab(app, "Market Analysis")
    next(button for button in app.button if button.key == "market_load_btn").click()
    open_tab(app, "Market Analysis")
    assert not app.exception, app.exception
    assert any(metric.label.startswith("Above SMA") for metric in app.metric)
    assert any(header.value == "Market breadth: Dow Jones" for header in app.subheader)
    # Once breadth was loaded, switching index loads and shows that index's breadth without the button.
    next(box for box in app.selectbox if box.key == "market_index").select("Nasdaq-100")
    open_tab(app, "Market Analysis")
    assert not app.exception, app.exception
    assert any(header.value == "Market breadth: Nasdaq-100" for header in app.subheader)
    assert any(metric.label.startswith("Above SMA") for metric in app.metric)
    next(box for box in app.selectbox if box.key == "market_index").select("Russell 2000")
    open_tab(app, "Market Analysis")
    assert not app.exception, app.exception
    assert not any(metric.label.startswith("Above SMA") for metric in app.metric)

    open_tab(app, "Industry Analysis")
    assert any("Industry indexes" in chart.proto.spec for chart in app.get("plotly_chart"))
    # Time charts get the TradingView-style value labels, as in Economic analysis.
    chart = next(chart for chart in app.get("plotly_chart") if "Industry indexes" in chart.proto.spec)
    assert json.loads(chart.proto.spec)["layout"]["meta"]["axis_hover"] is True
    next(toggle for toggle in app.toggle if toggle.key == "industry_normalize").set_value(False)
    open_tab(app, "Industry Analysis")
    assert not app.exception, app.exception


def test_industry_indexes_can_be_added_and_removed(offline):
    app = open_tab(start_app(), "Industry Analysis")
    chosen = lambda: next(box for box in app.multiselect if box.key == "industry_indexes").value
    assert "Software (IGV)" in chosen()

    next(box for box in app.text_input if box.key == "industry_add_symbol").input("smh")
    next(box for box in app.text_input if box.key == "industry_add_name").input("Semiconductor ETF")
    next(button for button in app.button if button.key == "industry_add_btn").click()
    app = open_tab(app, "Industry Analysis")
    assert "Semiconductor ETF (SMH)" in chosen()
    assert next(box for box in app.text_input if box.key == "industry_add_symbol").value == ""
    # A built-in index typed by its symbol is just chosen, not added twice.
    next(box for box in app.text_input if box.key == "industry_add_symbol").input("XLK")
    next(button for button in app.button if button.key == "industry_add_btn").click()
    app = open_tab(app, "Industry Analysis")
    assert "Technology (XLK)" in chosen()

    next(box for box in app.multiselect if box.key == "industry_indexes").unselect("Software (IGV)")
    app = open_tab(app, "Industry Analysis")
    assert "Software (IGV)" not in chosen()
    assert json.loads(app.session_state["industry_saved"])["added"] == {"Semiconductor ETF (SMH)": "SMH"}

    next(button for button in app.button if button.key == "industry_reset_btn").click()
    app = open_tab(app, "Industry Analysis")
    assert "Software (IGV)" in chosen() and "Semiconductor ETF (SMH)" not in chosen()


def test_leading_companies_are_found_for_a_fund_and_for_a_stock(offline, monkeypatch):
    class Ticker(FakeTicker):
        @property
        def funds_data(self):
            if self.symbol != "SOXX":
                raise ValueError("not a fund")
            holdings = pd.DataFrame({"Holding Percent": [0.1, 0.09, 0.08, 0.07]}, index=["INTC", "AMD", "MU", "NVDA"])
            return SimpleNamespace(top_holdings=holdings)

        @property
        def info(self):
            return {**FakeTicker(self.symbol).info, "industryKey": "space"}

        @info.setter
        def info(self, value):
            pass

    monkeypatch.setattr(yf, "Ticker", Ticker)
    monkeypatch.setattr(yf, "Industry", lambda key: SimpleNamespace(
        top_companies=pd.DataFrame({"market weight": [0.4, 0.3, 0.2]}, index=["LMT", "RKLB", "NOC"])), raising=False)
    app = open_tab(start_app(), "Industry Analysis")
    leaders = lambda: next(box for box in app.text_input if box.key == "industry_leaders").value

    # An index stands in for the ETF that tracks it.
    next(box for box in app.selectbox if box.key == "industry_leaders_of").select("Semiconductors (PHLX ^SOX)")
    app = open_tab(app, "Industry Analysis")
    assert leaders() == "INTC, AMD, MU"
    assert any(header.value == "Leading companies: Semiconductors (PHLX ^SOX)" for header in app.subheader)

    # A stock: itself and the two largest others in its industry.
    next(box for box in app.text_input if box.key == "industry_add_symbol").input("RKLB")
    next(button for button in app.button if button.key == "industry_add_btn").click()
    app = open_tab(app, "Industry Analysis")
    next(box for box in app.selectbox if box.key == "industry_leaders_of").select("RKLB")
    app = open_tab(app, "Industry Analysis")
    assert leaders() == "RKLB, LMT, NOC"


def test_leading_companies_fall_back_to_the_built_in_list(offline):
    # Yahoo gives no holdings (FakeTicker has none): the built-in list for the built-in industries.
    app = open_tab(start_app(), "Industry Analysis")
    next(box for box in app.selectbox if box.key == "industry_leaders_of").select("Financials (XLF)")
    app = open_tab(app, "Industry Analysis")
    assert next(box for box in app.text_input if box.key == "industry_leaders").value == "BRK-B, JPM, V"


def test_industry_index_without_history_is_refused(offline, monkeypatch):
    # Yahoo has only today's quote for some indexes, such as ^SPACE.
    def download(tickers, *args, **kwargs):
        prices = fake_download(tickers, *args, **kwargs)
        return prices.tail(1) if "^SPACE" in tickers else prices
    monkeypatch.setattr(yf, "download", download)
    app = open_tab(start_app(), "Industry Analysis")
    next(box for box in app.text_input if box.key == "industry_add_symbol").input("^SPACE")
    next(button for button in app.button if button.key == "industry_add_btn").click()
    app = open_tab(app, "Industry Analysis")
    assert "^SPACE" not in next(box for box in app.multiselect if box.key == "industry_indexes").value
    assert any("no daily price history for ^SPACE" in element.value for element in app.warning)

    # One saved before this check is listed as not charted.
    app.session_state["industry_added"] = {"^SPACE": "^SPACE"}
    app.session_state["industry_indexes"] = ["Software (IGV)", "^SPACE"]
    app = open_tab(app, "Industry Analysis")
    assert any("Not charted" in element.value and "^SPACE" in element.value for element in app.warning)


class FakeTickerWithRevenue(FakeTicker):
    def __init__(self, symbol):
        super().__init__(symbol)
        quarters = pd.date_range(end=pd.Timestamp.today(), periods=8, freq="QE")
        self.quarterly_income_stmt = pd.DataFrame(
            [np.linspace(8e9, 11e9, 8), np.linspace(2e9, 3e9, 8)], index=["Total Revenue", "Net Income"], columns=quarters
        )


def test_supply_chain_tab(offline, monkeypatch):
    monkeypatch.setattr(yf, "Ticker", FakeTickerWithRevenue)
    app = open_tab(start_app(), "Semicon Supply Chain")
    assert app.sidebar.header[0].value == "Semicon Supply Chain"
    assert any("End market" in box.label for box in app.selectbox)
    assert any('"AAPL"' in chart.proto.spec for chart in app.get("plotly_chart"))

    # Focusing a company opens its detail panel with the companies it buys from and sells to.
    next(box for box in app.selectbox if box.key == "supply_focus").select("TSM")
    open_tab(app, "Semicon Supply Chain")
    assert any(element.value.startswith("TSM") for element in app.subheader)
    rendered = " ".join(element.value for element in app.markdown)
    assert "Buys from" in rendered and "ASML" in rendered and "Sells to" in rendered
    # Revenue and trailing P/E share a date axis; analyst estimates are drawn as their own, labelled bars.
    assert any("Revenue (reported)" in chart.proto.spec and "analyst estimate" in chart.proto.spec
               for chart in app.get("plotly_chart"))
    assert any("percentile" in element.value for element in app.caption)
    assert any("Forward PEG 1.00" in element.value for element in app.caption)
    assert any("EPS (reported)" in chart.proto.spec and "Price YoY" in chart.proto.spec
               for chart in app.get("plotly_chart"))

    next(box for box in app.selectbox if box.key == "supply_metric").select("% from 52w high")
    open_tab(app, "Semicon Supply Chain")
    assert not app.exception, app.exception

    for chain in ["AI / data center", "Automotive", "All end markets"]:
        next(box for box in app.selectbox if box.key == "supply_chain").select(chain)
        open_tab(app, "Semicon Supply Chain")
        assert not app.exception, app.exception
        assert any('"NVDA"' in chart.proto.spec for chart in app.get("plotly_chart"))


def test_stock_fundamentals_tab(offline, monkeypatch):
    monkeypatch.setattr(yf, "Ticker", FakeTickerWithRevenue)
    app = open_tab(start_app(), "Stock Fundamentals")
    assert app.sidebar.header[0].value == "Stock Fundamentals"
    assert app.subheader[0].value == "NVDA"
    assert any("Price YoY" in chart.proto.spec and "Daily OHLC" in chart.proto.spec and "Trailing P" in chart.proto.spec
               for chart in app.get("plotly_chart"))
    # Earnings releases: a next-date note, markers on the chart and the table of the latest 8.
    assert any(element.value.startswith(("Next earnings", "**Next earnings")) for element in app.markdown)
    assert any('"earnings":true' in chart.proto.spec.replace(" ", "") for chart in app.get("plotly_chart"))
    assert any("NVDA earnings releases: surprise and P/E change" in element.value for element in app.markdown)
    assert any("EPS surprise %" in chart.proto.spec and "% since release" in chart.proto.spec
               for chart in app.get("plotly_chart"))
    assert any(list(frame.value.columns[:3]) == ["Date", "When", "Quarter to"] and len(frame.value) == 8
               for frame in app.dataframe)

    # Any ticker and history length.
    next(box for box in app.text_input if box.key == "fundamentals_ticker").input(" msft ")
    next(slider for slider in app.select_slider if slider.key == "fundamentals_years").set_value(3)
    next(box for box in app.checkbox if box.key == "fundamentals_log_price").check()
    open_tab(app, "Stock Fundamentals")
    assert app.subheader[0].value == "MSFT"
    assert any("last 3 years" in element.value for element in app.markdown)

    next(box for box in app.text_input if box.key == "fundamentals_ticker").input("")
    open_tab(app, "Stock Fundamentals")
    assert any("Enter a ticker" in element.value for element in app.info)

    # A symbol Yahoo doesn't know returns no prices: a warning, not a crash.
    monkeypatch.setattr(yf, "download", lambda tickers, *args, **kwargs: (
        pd.DataFrame() if tickers == "SKNX" else fake_download(tickers, *args, **kwargs)))
    next(box for box in app.text_input if box.key == "fundamentals_ticker").input("SKNX")
    open_tab(app, "Stock Fundamentals")
    assert any("no price history for SKNX" in element.value for element in app.warning)


def test_mobile_layout_has_no_sidebar(offline):
    app = start_app()
    app.session_state["layout_mode"] = "Mobile"
    open_tab(app, "Stock Screener")
    assert not app.exception, app.exception
    assert len(app.sidebar.children) == 0
    expanders = [element.label for element in app.get("expander")]
    assert any("Conditions" in label for label in expanders)


def test_mobile_charts_keep_their_zoom_for_touch_gestures(offline):
    # Swipes scroll the page and two fingers zoom in the browser (CHART_TOUCH_JS), which needs Plotly's
    # scroll zoom; the charts themselves keep Plotly's zoom and pan, and there is no Display setting for it.
    app = start_app()
    app.session_state["layout_mode"] = "Mobile"
    app = open_tab(app, "Industry Analysis")
    chart = app.get("plotly_chart")[0].proto
    layout = json.loads(chart.spec)["layout"]
    assert "dragmode" not in layout and not layout.get("xaxis", {}).get("fixedrange")
    assert json.loads(chart.config)["scrollZoom"] is True
    assert not any(radio.key == "chart_touch" for radio in app.radio)

    # On desktop a mouse wheel still scrolls the page.
    app.session_state["layout_mode"] = "Desktop"
    app = open_tab(app, "Industry Analysis")
    assert not json.loads(app.get("plotly_chart")[0].proto.config or "{}").get("scrollZoom")


def test_screener_market_cap_filter_and_sparklines(offline, monkeypatch):
    class SizedTicker(FakeTicker):
        def __init__(self, symbol):
            super().__init__(symbol)
            self.info = {**self.info, "marketCap": 3e12 if symbol == "AAPL" else 5e9}

    monkeypatch.setattr(yf, "Ticker", SizedTicker)
    st.cache_resource.clear()
    app = open_tab(start_app(), "Stock Screener")
    assert not any(box.label == "Show stocks that fail too" for box in app.checkbox)
    next(box for box in app.selectbox if box.label == "Universe").select("Custom list").run()
    next(button for button in app.button if button.key == "screener_load_btn").click().run()
    table = result_tables(app)[0].value
    assert "Pass" not in table.columns and "Last 3 months" in table.columns
    # The sector leads each row (from Yahoo for a custom list), then the ticker.
    assert list(table.columns[:2]) == ["Sector", "Ticker"] and set(table["Sector"]) == {"Tech"}
    assert all(len(line) > 0 for line in table["Last 3 months"])
    next(box for box in app.multiselect if box.label == "Market cap").set_value(["Mega (over $200B)"]).run()
    assert not app.exception, app.exception
    table = result_tables(app)[0].value
    assert list(table.index) == ["AAPL"] and "Mkt cap ($B)" in table.columns

    # Sort by any column, either way.
    next(box for box in app.selectbox if box.label == "Sort by").select("Ticker").run()
    tickers = list(result_tables(app)[0].value["Ticker"])
    assert tickers == sorted(tickers)
    app.session_state["screener_sort_order_Ticker"] = "↓ High"
    app.run()
    assert list(result_tables(app)[0].value["Ticker"]) == sorted(tickers, reverse=True)

    # A picked stock splits the table: its chart sits right under its row, the rows after it below the chart.
    next(box for box in app.multiselect if box.label == "Market cap").set_value([]).run()
    rows = list(result_tables(app)[0].value.index)
    app.session_state["screener_picked"] = rows[1]
    app.run()
    assert not app.exception, app.exception
    assert [len(frame.value.index) for frame in result_tables(app)] == [2, len(rows) - 2]
    assert any(button.key == "screener_close_chart_btn" for button in app.button)
    assert any(f"Analyze {rows[1]}" in button.label for button in app.button)
    next(button for button in app.button if button.key == "screener_close_chart_btn").click().run()
    assert len(result_tables(app)) == 1
    st.cache_resource.clear()


def test_screener_pages_of_ten(offline):
    app = open_tab(start_app(), "Stock Screener")
    next(box for box in app.selectbox if box.label == "Universe").select("Custom list").run()
    tickers = [f"T{number:02d}" for number in range(23)]
    next(area for area in app.text_area if area.key == "screener_custom").set_value(" ".join(tickers)).run()
    set_conditions(app, [{"Signal": "Price", "Op": ">", "Value": "5"}])
    next(button for button in app.button if button.key == "screener_load_btn").click().run()
    assert not app.exception, app.exception
    passing = int(next(element.value for element in app.success).split("**")[1].split(" of ")[0])
    assert passing > 10
    assert len(result_tables(app)[0].value) == 10
    next(button for button in app.button if button.key == "screener_next_btn").click().run()
    assert len(result_tables(app)[0].value) == min(10, passing - 10)
    assert any("page 2/" in element.value for element in app.markdown)


def test_screener_candles_figure():
    from App import screener_candles_figure
    from tests.conftest import make_bars

    bars = make_bars(np.linspace(50, 150, 400))
    fig = screener_candles_figure(bars, "TEST", (20, 50), bars=126)
    kinds = [trace.type for trace in fig.data]
    # The whole history is there to zoom out to; the chart opens on the last 126 days, prices fitted to them.
    assert kinds[0] == "candlestick" and kinds.count("bar") == 1 and len(fig.data[0].x) == 400
    start, end = (pd.Timestamp(value) for value in fig.layout.xaxis.range)
    assert bars.index[-127] < start < bars.index[-126] and end > bars.index[-1]
    low, high = fig.layout.yaxis.range
    view = bars.iloc[-126:]
    assert low < view["Low"].min() and high > view["High"].max() and low > bars["Low"].min()


def test_screener_survives_yahoo_blocking_fundamentals(offline, monkeypatch):
    class BlockedTicker(FakeTicker):
        @property
        def info(self):
            raise RuntimeError("Too Many Requests")

        @info.setter
        def info(self, value):
            pass

    monkeypatch.setattr(yf, "Ticker", BlockedTicker)
    st.cache_resource.clear()
    app = open_tab(start_app(), "Stock Screener")
    next(box for box in app.selectbox if box.label == "Universe").select("Custom list").run()
    next(button for button in app.button if button.key == "screener_load_btn").click().run()
    set_conditions(app, [{"Signal": "Mkt cap", "Op": ">", "Value": "10"}])
    assert not app.exception, app.exception
    assert any("only 0 of" in element.value for element in app.warning)
    st.cache_resource.clear()


def test_what_happened_next_settings(offline, monkeypatch):
    monkeypatch.setattr(yf, "Ticker", FakeTickerWithRevenue)
    app = open_tab(start_app(), "Stock Fundamentals")
    assert any("What happened next" in element.value for element in app.markdown)
    assert any("P/E percentile" in element.value for element in app.caption)
    assert any("How one dot is calculated" in chart.proto.spec for chart in app.get("plotly_chart"))

    for frequency, look_ahead in [("Week", "1 month"), ("Day", "1 week")]:
        next(radio for radio in app.radio if radio.key == "next_frequency").set_value(frequency)
        next(slider for slider in app.select_slider if slider.key == "next_look_ahead").set_value(look_ahead)
        open_tab(app, "Stock Fundamentals")
        assert not app.exception, app.exception
        assert any(f"in the {look_ahead} after each check" in chart.proto.spec for chart in app.get("plotly_chart"))


def test_day_breakout_signal_rule(offline):
    app = open_tab(start_app(), "Backtest")
    next(box for box in app.selectbox if box.label == "Signal rule").select(
        "Day breakout (above the N-day high, hold on a top-third close)")
    open_tab(app, "Backtest")
    assert any(box.key == "signal_day_breakout_lookback" for box in app.number_input)
    assert any("Day breakout" in element.value for element in app.info)
    open_tab(app, "Signal Analysis & Trade Plan")
    open_tab(app, "Validate")


def test_settings_show_only_what_the_tab_and_rule_use(offline):
    app = open_tab(start_app(), "Backtest")
    labels = lambda: [w.label for w in list(app.number_input) + list(app.slider) + list(app.selectbox) + list(app.checkbox)]
    assert "Risk per trade (% of equity)" not in labels()
    assert "Allow short trades (otherwise sell signals mean exit)" not in labels()

    open_tab(app, "Signal Analysis & Trade Plan")
    assert {"Risk per trade (% of equity)", "Full-size confidence threshold", "Intraday opening range (minutes)",
            "Allow short trades (otherwise sell signals mean exit)"} <= set(labels())

    open_tab(app, "Validate")
    assert "Full-size confidence threshold" in labels()
    assert "Intraday opening range (minutes)" not in labels() and "Account size ($)" not in labels()

    next(box for box in app.selectbox if box.label == "Signal rule").select(
        "Day breakout (above the N-day high, hold on a top-third close)")
    open_tab(app, "Signal Analysis & Trade Plan")
    assert "Allow short trades (otherwise sell signals mean exit)" not in labels()
    assert any("How the rule trades" in chart.proto.spec for chart in app.get("plotly_chart"))
    for rule in ["Moving-average rule", "Breakout (new high/low on volume)",
                 "Pullback in trend (dip to the EMA, then reversal)", "Reversal (buy a breakdown in an uptrend)"]:
        next(box for box in app.selectbox if box.label == "Signal rule").select(rule)
        open_tab(app, "Signal Analysis & Trade Plan")
        assert any("How the rule trades" in chart.proto.spec for chart in app.get("plotly_chart")), rule


def test_sliders_have_a_number_box_in_sync(offline):
    app = open_tab(start_app(), "Backtest")
    next(box for box in app.selectbox if box.label == "Signal rule").select(
        "Day breakout (above the N-day high, hold on a top-third close)")
    open_tab(app, "Backtest")
    slider = lambda: next(widget for widget in app.slider if widget.key == "signal_day_breakout_exit_pct")
    box = lambda: next(widget for widget in app.number_input if widget.key == "signal_day_breakout_exit_pct_input")
    assert slider().value == box().value == 33

    box().set_value(40)
    open_tab(app, "Backtest")
    assert slider().value == 40 and not app.exception

    slider().set_value(20)
    open_tab(app, "Backtest")
    assert box().value == 20

    open_tab(app, "Signal Analysis & Trade Plan")
    full = next(widget for widget in app.number_input if widget.key == "full_size_confidence_input")
    full.set_value(80)
    open_tab(app, "Signal Analysis & Trade Plan")
    assert next(widget for widget in app.slider if widget.key == "full_size_confidence").value == 80


def test_first_bar_day_trade_is_a_backtest_rule(offline):
    app = open_tab(start_app(), "Backtest")
    next(box for box in app.selectbox if box.label == "Signal rule").select(
        "First-bar day trade (the first five-minute bar decides the day)")
    open_tab(app, "Backtest")
    labels = lambda: [w.label for w in list(app.selectbox) + list(app.date_input)]
    # The timeframe offers intraday bars and the dates do not apply; the Account size is its capital.
    assert next(box for box in app.selectbox if box.label == "Timeframe").options == ["1 min", "5 min", "15 min"]
    assert "Date Range" not in labels()
    assert any(box.label == "Account size ($)" for box in app.number_input)
    assert any(box.key == "opening_bar_fill" for box in app.selectbox)
    assert any(box.key == "cost_commissions" for box in app.selectbox)
    assert any("long days" in block.value for block in app.markdown)
    # The usual Backtest chart, with the day trades as its signals.
    spec = next(chart.proto.spec for chart in app.get("plotly_chart") if "Price, Indicators and Trade Signals" in chart.proto.spec)
    # Every intraday bar is drawn as a candle.
    assert '"candlestick"' in spec and "5-min bars" in spec
    next(box for box in app.selectbox if box.label == "Timeframe").select("15 min")
    open_tab(app, "Backtest")
    assert any("15-minute bars" in block.value for block in app.markdown)
    next(box for box in app.selectbox if box.key == "opening_bar_exit").select(
        "Lower high: a bar's high below the previous bar's high")
    open_tab(app, "Backtest")
    # The fill choice belongs to the pullback exit only.
    assert not any(box.key == "opening_bar_fill" for box in app.selectbox)
    next(box for box in app.checkbox if box.key == "opening_bar_short").check()
    open_tab(app, "Backtest")
    assert any("short days" in block.value for block in app.markdown)
    # A custom exit: two values and how they compare.
    next(box for box in app.selectbox if box.key == "opening_bar_exit").select(
        "Custom: compare two values")
    open_tab(app, "Backtest")
    assert any("Close < Previous low" in block.value for block in app.caption)
    assert not any(box.key == "opening_bar_custom_ema" for box in app.number_input)
    next(box for box in app.selectbox if box.key == "opening_bar_custom_operator").select("crosses below")
    next(box for box in app.selectbox if box.key == "opening_bar_custom_right").select("EMA of closes (this session)")
    open_tab(app, "Backtest")
    assert any(box.key == "opening_bar_custom_ema" for box in app.number_input)
    assert any("Close crosses below EMA 9 of closes" in block.value for block in app.caption)
    # The other strategy tabs cannot replay it and say so.
    open_tab(app, "Validate")
    assert any("Backtest tab only" in element.value for element in app.info)
    open_tab(app, "Signal Analysis & Trade Plan")
    assert any("Backtest tab only" in element.value for element in app.info)
    next(box for box in app.selectbox if box.label == "Signal rule").select("Moving-average rule")
    open_tab(app, "Backtest")
    assert next(box for box in app.selectbox if box.label == "Timeframe").value == "Daily"


def journal_export():
    """A small IBKR export: two AAPL round trips, an MSFT loser that was added to, and an HKD row to leave out."""

    rows = [
        ("AAPL", 20260504, "BUY", 20, 100.0, -1.0, "LMT", "USD"), ("AAPL", 20260505, "SELL", 20, 104.0, -1.0, "LMT", "USD"),
        ("MSFT", 20260511, "BUY", 10, 120.0, -1.0, "LMT", "USD"), ("MSFT", 20260512, "BUY", 10, 112.0, -1.0, "LMT", "USD"),
        ("MSFT", 20260514, "SELL", 20, 100.0, -1.5, "STP", "USD"),
        ("AAPL", 20260518, "BUY", 20, 110.0, -1.0, "LMT", "USD"), ("AAPL", 20260518, "SELL", 20, 111.0, -1.0, "TRAIL", "USD"),
        ("1347", 20260504, "BUY", 1000, 50.0, -40.0, "LMT", "HKD"),
    ]
    return pd.DataFrame([{"CurrencyPrimary": cur, "Symbol": sym, "TradeID": 100 + i, "OrderID": 200 + i, "TradeDate": day,
                          "Buy/Sell": side, "Quantity": qty if side == "BUY" else -qty, "Price": price,
                          "Commission": fee, "OrderType": kind}
                         for i, (sym, day, side, qty, price, fee, kind, cur) in enumerate(rows)])


def test_trade_journal_tab(offline):
    from analysis.trade_journal import load_ibkr_trades, round_trips

    app = open_tab(start_app(), "Trade Journal")
    assert any("Upload an IBKR trade export" in element.value for element in app.info)
    # AppTest cannot upload a file, so put the parsed export where the uploader would.
    trades, notes = load_ibkr_trades(journal_export())
    fills, trips = round_trips(trades)
    app.session_state["journal_data"] = {"id": "test", "name": "test.csv", "notes": notes, "fills": fills, "trips": trips}
    app = open_tab(app, "Trade Journal")
    assert [element.value for element in app.subheader] == ["Your results", "Where the P&L comes from", "Trades"]
    assert any("3 round trips" in element.value and "1 rows in HKD" in element.value for element in app.caption)
    assert any("Turn on a rule" in element.value for element in app.info)

    # A stop replays the trades on the (fake) price bars and adds the comparison and the stop sweep.
    next(box for box in app.checkbox if box.key == "journal_use_stop").check()
    app = open_tab(app, "Trade Journal")
    assert any(element.value.startswith("What-if: stop 3% from the first buy") for element in app.subheader)
    specs = [chart.proto.spec for chart in app.get("plotly_chart")]
    assert any("Net P&L for each stop distance" in spec for spec in specs)
    assert any("Cumulative P&L after fees" in spec for spec in specs)

    next(box for box in app.selectbox if box.key == "journal_breakdown").select("Symbol")
    next(box for box in app.checkbox if box.key == "journal_no_adds").check()
    next(box for box in app.checkbox if box.key == "journal_use_days").check()
    app = open_tab(app, "Trade Journal")
    assert any("no adding to a losing position" in element.value for element in app.subheader)
    assert any(set(frame.value.index) == {"AAPL", "MSFT"} for frame in app.dataframe)


def test_trade_journal_notes_and_improvement_summary(offline):
    from analysis.trade_journal import SKIP_ACTION, STOP_ACTION, load_ibkr_trades, round_trips

    trades, notes = load_ibkr_trades(journal_export())
    fills, trips = round_trips(trades)
    keys = dict(zip(trips["Trip"], trips["Key"]))
    app = start_app()
    app.session_state["journal_data"] = {"id": "test", "name": "test.csv", "notes": notes, "fills": fills, "trips": trips}
    app.session_state["journal_notes"] = {
        keys["MSFT #1"]: {"Action": STOP_ACTION, "Comment": "added to a loser, no stop", "Estimate $": float("nan")},
        keys["AAPL #2"]: {"Action": SKIP_ACTION, "Comment": "chased the open", "Estimate $": float("nan")},
    }
    app = open_tab(app, "Trade Journal")
    assert "Improvement notes" in [element.value for element in app.subheader]
    trades_table = next(frame.value for frame in app.dataframe if "Comment" in frame.value.columns
                        and "Trip" in frame.value.columns and "Net P&L" in frame.value.columns)
    assert trades_table.columns[-3:].tolist() == ["Action", "Comment", "Estimate $"]
    assert trades_table.set_index("Trip").loc["MSFT #1", "Comment"] == "added to a loser, no stop"
    summary = next(frame.value for frame in app.dataframe if "Improvement" in frame.value.columns)
    assert summary["Action"].tolist()[-1] == "All noted trades" and summary["Trades"].tolist()[-1] == 2
    assert set(summary["Action"]) >= {STOP_ACTION, SKIP_ACTION}


def test_time_charts_get_axis_value_labels():
    import ast
    import re
    from datetime import date

    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go

    source = open("App.py").read()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "has_date_axis")
    scope = {"pd": pd, "np": np, "re": re, "date": date}
    exec(compile(ast.Module([node], []), "App.py", "exec"), scope)
    has_date_axis = scope["has_date_axis"]
    assert has_date_axis(go.Figure(go.Scatter(x=pd.date_range("2025-01-01", periods=3), y=[1, 2, 3])))
    assert not has_date_axis(go.Figure(go.Bar(x=["a", "b"], y=[1, 2])))
    assert not has_date_axis(go.Figure(go.Scatter(x=[0.1, 0.2], y=[1, 2])))


def test_macd_bollinger_signal_rule(offline):
    app = open_tab(start_app(), "Backtest")
    next(box for box in app.selectbox if box.label == "Signal rule").select(
        "MACD + Bollinger breakout (MACD turns up, bands widen, above a rising SMA)")
    open_tab(app, "Backtest")
    assert not app.exception, app.exception
    assert any(box.key == "macd_stop_pct" for box in app.number_input)
    next(box for box in app.number_input if box.key == "macd_bb_std").set_value(2.5).run()
    assert not app.exception, app.exception
    assert any("Bollinger Bands (20, 2.5)" in caption.value for caption in app.caption)
    assert any("MACD + Bollinger" in element.value for element in app.info)
    assert any(box.key == "cost_commissions" for box in app.selectbox)
    assert any("**Costs:**" in element.value for element in app.info)
    open_tab(app, "Signal Analysis & Trade Plan")
    assert not app.exception, app.exception
    open_tab(app, "Validate")
    assert not app.exception, app.exception


def test_macd_divergence_signal_rule(offline):
    app = open_tab(start_app(), "Backtest")
    next(box for box in app.selectbox if box.label == "Signal rule").select(
        "Early MACD golden cross (buy a bullish divergence after a dead cross)")
    open_tab(app, "Backtest")
    assert not app.exception, app.exception
    next(box for box in app.number_input if box.key == "macd_wait_days").set_value(20).run()
    assert not app.exception, app.exception
    assert any("within 20 days" in caption.value for caption in app.caption)
    assert any("Early MACD golden cross" in element.value for element in app.info)
    spec = next(chart.proto.spec for chart in app.get("plotly_chart") if "Price, Indicators" in chart.proto.spec)
    for label in ["MACD (12, 26, 9)", "Signal line", "Histogram (MACD - signal)", "Close vs entry (%)",
                  "Lowest low since the dead cross"]:
        assert label in spec, label
    open_tab(app, "Signal Analysis & Trade Plan")
    assert not app.exception, app.exception
    open_tab(app, "Validate")
    assert not app.exception, app.exception


def test_stock_fundamentals_without_earnings_dates(offline, monkeypatch):
    # Yahoo rate limits the earnings calendar and the SEC is unreachable: a note instead of a table, no crash.
    class NoEarningsDates(FakeTickerWithRevenue):
        def get_earnings_dates(self, limit=100):
            raise RuntimeError("Too Many Requests")

    monkeypatch.setattr(yf, "Ticker", NoEarningsDates)
    st.cache_data.clear()  # earlier tests cached NVDA's earnings dates
    app = open_tab(start_app(), "Stock Fundamentals")
    assert any("No earnings release dates were available" in element.value for element in app.caption)
    assert any("Next earnings: no date published yet." in element.value for element in app.markdown)


def test_backtest_parameter_search(offline):
    app = open_tab(start_app(), "Backtest")
    next(box for box in app.selectbox if box.label == "Signal rule").select("Breakout (new high/low on volume)")
    open_tab(app, "Backtest")
    next(box for box in app.number_input if box.label == "Trials").set_value(10)
    next(box for box in app.number_input if box.label == "Min trades in the tuning period").set_value(1)
    app.button(key="optimizer_run_btn").click()
    open_tab(app, "Backtest")
    tables = [frame.value for frame in app.dataframe if "Forward score" in frame.value.columns]
    assert tables, "no optimizer results table"
    assert list(tables[0][""]) == ["Most stable (plateau)", "Best single trial", "Your current settings", "Buy & hold"]
    assert list(tables[0].columns[:2]) == ["", "Total gain %"]
    trials = app.session_state["optimizer_result"]["trials"]
    assert len(trials) == 10
    setup = next(frame.value for frame in app.dataframe if "Range tried" in frame.value.columns)
    assert list(setup["Setting"]) == ["Breakout lookback (bars)", "Exit SMA (bars)"]
    assert any("Phase" in frame.value.columns for frame in app.dataframe)
    assert any("Distance" in frame.value.columns for frame in app.dataframe)
    assert any(r"\text{score} = \text{Sharpe}" in element.value for element in app.latex)
    assert app.session_state["optimizer_result"]["start"] == "Latin hypercube"

    app.button(key="optimizer_apply_stable_btn").click()
    open_tab(app, "Backtest")
    lookback = next(box for box in app.number_input if box.label == "Breakout lookback (bars)").value
    stable = trials.loc[trials["status"].eq("ok")]
    assert lookback in set(stable["breakout_lookback"])


def test_parameter_search_with_a_custom_score(offline):
    app = open_tab(start_app(), "Backtest")
    next(box for box in app.selectbox if box.label == "Signal rule").select("Breakout (new high/low on volume)")
    open_tab(app, "Backtest")
    next(box for box in app.number_input if box.label == "Trials").set_value(10)
    next(box for box in app.number_input if box.label == "Min trades in the tuning period").set_value(1)
    next(box for box in app.selectbox if box.label == "Score to maximise").select("Custom (weighted)")
    next(box for box in app.selectbox if box.label == "Starting points").select("Random")
    app.button(key="optimizer_run_btn").click()
    open_tab(app, "Backtest")
    result = app.session_state["optimizer_result"]
    assert result["weights"] == {"sharpe": 1.0, "sortino": 0.0, "calmar": 0.0, "cagr_pct": 0.0, "max_dd_pct": 0.02}
    assert result["start"] == "Random"
    assert any("max DD" in element.value for element in app.latex)
    assert any(box.label == "Heat map across" for box in app.selectbox)


def test_optimized_settings_tested_on_other_stocks(offline):
    app = open_tab(start_app(), "Backtest")
    next(box for box in app.selectbox if box.label == "Signal rule").select("Breakout (new high/low on volume)")
    open_tab(app, "Backtest")
    next(box for box in app.number_input if box.label == "Trials").set_value(10)
    next(box for box in app.number_input if box.label == "Min trades in the tuning period").set_value(1)
    app.button(key="optimizer_run_btn").click()
    open_tab(app, "Backtest")

    open_tab(app, "Validate")
    assert app.text_input(key="robustness_tickers").value == "AAPL"
    app.text_input(key="robustness_tickers").input("AAPL, MSFT, NVDA")
    app.button(key="robustness_run_btn").click()
    open_tab(app, "Validate")
    summary = next(frame.value for frame in app.dataframe if "Median forward score" in frame.value.columns)
    assert list(summary.columns[:2]) == ["Settings", "Median total gain %"]
    assert list(summary["Settings"]) == ["Most stable (plateau)", "Best single trial", "Your current settings",
                                         "Buy & hold"]
    rows = app.session_state["robustness_result"]["rows"]
    assert set(rows["Stock"]) == {"AAPL", "MSFT", "NVDA"}
    assert not app.session_state["robustness_result"]["yearly"].empty


def test_optimization_tunes_on_several_stocks(offline):
    app = open_tab(start_app(), "Backtest")
    next(box for box in app.selectbox if box.label == "Signal rule").select("Breakout (new high/low on volume)")
    open_tab(app, "Backtest")
    assert app.text_input(key="optimizer_tickers").value == "AAPL"
    app.text_input(key="optimizer_tickers").input("AAPL, MSFT, NVDA")
    open_tab(app, "Backtest")
    next(box for box in app.number_input if box.label == "Trials").set_value(10)
    next(box for box in app.number_input if box.label == "Min trades in the tuning period").set_value(1)
    app.button(key="optimizer_run_btn").click()
    open_tab(app, "Backtest")
    result = app.session_state["optimizer_result"]
    assert result["tickers"] == ["AAPL", "MSFT", "NVDA"]
    table = next(frame.value for frame in app.dataframe if "Forward score" in frame.value.columns
                 and "" in frame.value.columns and "Stock" not in frame.value.columns)
    assert list(table.columns[:2]) == ["", "Total gain %"]
    per_stock = next(frame.value for frame in app.dataframe if "Stock" in frame.value.columns
                     and "Forward score" in frame.value.columns)
    assert set(per_stock["Stock"]) == {"AAPL", "MSFT", "NVDA"}
    assert any("3 stocks" in element.value for element in app.markdown)

    open_tab(app, "Validate")
    assert app.text_input(key="robustness_tickers").value == "AAPL, MSFT, NVDA"


def test_validate_without_an_optimization_tests_current_settings(offline):
    app = open_tab(start_app(), "Validate")
    app.button(key="robustness_run_btn").click()
    open_tab(app, "Validate")
    summary = next(frame.value for frame in app.dataframe if "Median forward score" in frame.value.columns)
    assert list(summary["Settings"]) == ["Your current settings", "Buy & hold"]


def test_news_tab_groups_stories_by_industry(offline):
    app = open_tab(start_app(), "News")
    rendered = " ".join(element.value for element in app.markdown)
    assert "NVDA story 0" in rendered and "&#36;5" in rendered and "<b>" not in rendered
    labels = [expander.label for expander in app.expander if expander.label not in ("News", "Saved settings")]
    # Offline the S&P 500 list is unavailable, so sector leaders fall back to their sector as industry.
    # Chips and AI are a sector of their own: 8 leaders x 3 stories.
    assert any(label.startswith("Semiconductors & AI · 24 stories") for label in labels)
    assert any(label.startswith("Information Technology · 18 stories") for label in labels)
    # Each story's tone colours its headline; the fake stories say "costs", so they are neutral.
    assert "news-tone-head news-neutral" in rendered

    app.radio(key="news_tone").set_value("Positive")
    open_tab(app, "News")
    assert any("No stories match" in element.value for element in app.info)
    app.radio(key="news_tone").set_value("All")
    assert any(label.startswith("Whole market") for label in labels)

    app.radio(key="news_group_by").set_value("Sector")
    app.text_input(key="news_search").input("JPM")
    open_tab(app, "News")
    labels = [expander.label for expander in app.expander if expander.label not in ("News", "Saved settings")]
    assert labels and all(label.startswith("Financials") for label in labels)

    app.selectbox(key="news_universe").select("Semicon supply chain")
    app.text_input(key="news_search").input("")
    open_tab(app, "News")
    assert app.radio(key="news_group_by").value == "Supply chain level"
    assert any(expander.label.startswith("Chips & components") for expander in app.expander)


def test_valuation_model_tab(offline, monkeypatch):
    monkeypatch.setattr(yf, "Ticker", FakeTickerWithRevenue)
    st.cache_data.clear()  # an earlier test cached NVDA without earnings dates
    app = open_tab(start_app(), "Valuation Model")
    assert app.sidebar.header[0].value == "Valuation Model"
    # The tab opens on the worked example: its preset fills the parameters, the peers and the register.
    assert app.subheader[0].value == "ASMVY"
    assert app.session_state["model_ASMVY_growth_follow"] == pytest.approx(0.7)
    assert app.session_state["model_ASMVY_manual_eps"] == 0  # results come from the Hong Kong listing
    assert app.session_state["model_peers"] == "BESIY, KLIC, AMAT, COHU, CAMT"
    assert len(app.session_state["model_register"]) == 10
    rendered = " ".join(element.value for element in app.caption)
    assert "typed-in trailing EPS" not in rendered
    # The P/E's outside view is the company's own growth and gross margin, not the peers.
    assert "growth and gross margin (no peers)" in rendered
    app.radio(key="model_ASMVY_anchor_source").set_value("Peers")
    open_tab(app, "Valuation Model")
    rendered = " ".join(element.value for element in app.caption)
    assert "peer P/E from BESIY" in rendered
    app.radio(key="model_ASMVY_anchor_source").set_value("Fundamentals")
    open_tab(app, "Valuation Model")
    charts = [chart.proto.spec for chart in app.get("plotly_chart")]
    # The block diagram, the open block's signals and the risk-adjusted fair value against the close.
    assert any("Quarterly rate" in spec and "Risk weighting" in spec and "Price per share" in spec for spec in charts)
    assert any("Output: Expected EPS (scenario-weighted)" in spec for spec in charts)
    # A "/" is escaped in the chart's JSON, so "Risk-adjusted P/E" is matched up to the slash.
    assert any("Model fair value" in spec and "Risk-adjusted fair value" in spec and "Risk-adjusted P" in spec and "Bear case" in spec for spec in charts)
    labels = [metric.label for metric in app.metric]
    assert labels[:5] == ["Risk-adjusted fair value per share", "Model fair value, no growth next year", "Close", "Expected EPS", "Risk-adjusted P/E"]
    assert all(metric.value != "n/a" for metric in app.metric[:5])
    # Bear weight is a dial either way: in the table, or named under it when no weight alone closes the gap.
    assert any(list(frame.value.columns) == ["Dial", "Block", "Current", "Needed", "Change", "Unit", "Read"]
               and "Growth" in frame.value["Dial"].tolist() for frame in app.dataframe)
    assert any("Bear weight" in frame.value["Dial"].tolist() for frame in app.dataframe if "Dial" in frame.value.columns) \
        or any("Bear weight (cannot match alone)" in element.value for element in app.caption)
    assert any("Goes to" in frame.value.columns and frame.value["In the model"].sum() == 2 for frame in app.dataframe)

    # Opening another block shows its parameters and signals.
    app.selectbox(key="model_block").select("scenario_engine")
    open_tab(app, "Valuation Model")
    # Forward parameters keep their block and are marked as set under Forward assumptions.
    assert any("Bear: growth points below forward (forward)" in frame.value.get("Parameter", pd.Series(dtype=str)).tolist()
               for frame in app.dataframe)
    assert any("Output: Bear EPS" in chart.proto.spec for chart in app.get("plotly_chart"))

    # A parameter changes the risk-adjusted fair value.
    before = app.metric[0].value
    app.number_input(key="model_ASMVY_weight_bear").set_value(60.0)
    open_tab(app, "Valuation Model")
    assert app.metric[0].value != before

    # Another ticker starts from the defaults and runs on its reported quarters; the settings survive a tab switch.
    app.text_input(key="model_ticker").input("nvda")
    open_tab(app, "Valuation Model")
    assert app.subheader[0].value == "NVDA"
    assert app.session_state["model_NVDA_manual_eps"] == 0 and app.session_state["model_NVDA_weight_bear"] == 25
    assert len(app.session_state["model_register"]) == 0
    assert any("28 quarters of reported EPS" in element.value and "8 quarters of revenue" in element.value
               for element in app.caption)
    assert app.metric[0].value != "n/a"
    open_tab(app, "News")
    open_tab(app, "Valuation Model")
    assert app.subheader[0].value == "NVDA"

    app.text_input(key="model_ticker").input("")
    open_tab(app, "Valuation Model")
    assert any("Enter a ticker" in element.value for element in app.info)

    monkeypatch.setattr(yf, "download", lambda tickers, *args, **kwargs: (
        pd.DataFrame() if tickers == "SKNX" else fake_download(tickers, *args, **kwargs)))
    app.text_input(key="model_ticker").input("SKNX")
    open_tab(app, "Valuation Model")
    assert any("no price history for SKNX" in element.value for element in app.warning)


def test_valuation_model_finds_peers_automatically(offline, monkeypatch):
    class Ticker(FakeTickerWithRevenue):
        @property
        def info(self):
            caps = {"ASMVY": 5.4e9, "AMAT": 310e9}
            return {**FakeTicker(self.symbol).info, "industryKey": "semiconductor-equipment-materials",
                    "industry": "Semiconductor Equipment & Materials", "marketCap": caps.get(self.symbol, 1e9)}

        @info.setter
        def info(self, value):
            pass

    monkeypatch.setattr(yf, "Ticker", Ticker)
    monkeypatch.setattr(yf, "Industry", lambda key: SimpleNamespace(top_companies=pd.DataFrame(
        {"market weight": [0.31, 0.30, 0.21, 0.043, 0.024, 0.011]},
        index=["AMAT", "LRCX", "KLAC", "TER", "ENTG", "NVMI"])), raising=False)
    st.cache_data.clear()
    app = open_tab(start_app(), "Valuation Model")
    # The worked example keeps its own peers.
    assert app.session_state["model_peers"] == "BESIY, KLIC, AMAT, COHU, CAMT"

    # A ticker without a preset gets peers found automatically, closest in size first (not in the S&P 500 here).
    app.text_input(key="model_ticker").input("ACMR")
    open_tab(app, "Valuation Model")
    assert app.session_state["model_peers"] == "NVMI, ENTG, TER, KLAC, LRCX"

    # The list stays editable, and Find peers refills it.
    app.text_input(key="model_peers").input("ENTG, ONTO")
    open_tab(app, "Valuation Model")
    assert app.session_state["model_peers"] == "ENTG, ONTO"
    app.button(key="model_find_peers_btn").click()
    open_tab(app, "Valuation Model")
    assert app.session_state["model_peers"] == "NVMI, ENTG, TER, KLAC, LRCX"


def test_new_model_ticker_resets_the_preset_even_when_another_tab_opens_first(offline, monkeypatch):
    # Typed into the ticker box, then another tab tapped before Enter: the change lands on that tab's run.
    monkeypatch.setattr(yf, "Ticker", FakeTickerWithRevenue)
    st.cache_data.clear()
    app = open_tab(start_app(), "Valuation Model")
    assert app.session_state["model_ASMVY_growth_follow"] == pytest.approx(0.7)
    app.text_input(key="model_ticker").input("NVDA")
    open_tab(app, "News")
    open_tab(app, "Valuation Model")
    assert app.subheader[0].value == "NVDA"
    assert app.session_state["model_NVDA_manual_eps"] == 0
    assert app.session_state["model_NVDA_growth_follow"] == pytest.approx(0.5)
    assert not any("typed-in trailing EPS" in element.value for element in app.caption)


def test_valuation_model_switches_between_forward_and_trailing_pe(offline, monkeypatch):
    monkeypatch.setattr(yf, "Ticker", FakeTickerWithRevenue)
    st.cache_data.clear()
    app = open_tab(start_app(), "Valuation Model")
    app.text_input(key="model_ticker").input("NVDA")
    open_tab(app, "Valuation Model")
    # Trailing is the default basis (the MDT/BSX settings).
    assert app.session_state["model_NVDA_pe_basis"] == "Trailing"
    assert app.session_state["model_NVDA_pe_cap"] == 300
    assert any("trailing P/Es applied" in element.value for element in app.caption)
    # Guidance is always on: there is no switch for it.
    assert "model_NVDA_use_guidance" not in [box.key for box in app.checkbox]
    app.radio(key="model_NVDA_pe_basis").set_value("Forward")
    open_tab(app, "Valuation Model")
    assert any("forward P/Es" in element.value for element in app.caption)
    # A new ticker goes back to the default basis.
    app.text_input(key="model_ticker").input("AMD")
    open_tab(app, "Valuation Model")
    assert app.session_state["model_AMD_pe_basis"] == "Trailing"


def test_model_haircut_starts_at_stock_pay_and_equations_show(offline, monkeypatch):
    class Ticker(FakeTickerWithRevenue):
        def __init__(self, symbol):
            super().__init__(symbol)
            quarters = self.quarterly_income_stmt.columns
            # 0.25 of stock pay a share each quarter, 20% tax, GAAP EPS 1.00 a quarter (below the reported ~1.9).
            extra = pd.DataFrame([[1e9] * len(quarters), [1.0] * len(quarters), [0.2] * len(quarters)],
                                 index=["Diluted Average Shares", "Diluted EPS", "Tax Rate For Calcs"], columns=quarters)
            self.quarterly_income_stmt = pd.concat([self.quarterly_income_stmt, extra])
            self.quarterly_cashflow = pd.DataFrame([[0.25e9] * len(quarters)], index=["Stock Based Compensation"],
                                                   columns=quarters)

    monkeypatch.setattr(yf, "Ticker", Ticker)
    st.cache_data.clear()
    app = open_tab(start_app(), "Valuation Model")
    # The worked example keeps its own haircut.
    assert app.session_state["model_ASMVY_eps_haircut_pct"] == pytest.approx(11.0)
    app.text_input(key="model_ticker").input("NVDA")
    open_tab(app, "Valuation Model")
    # 4 x 0.25 x (1 - 20%) = 0.80 a share, over the last four reported EPS.
    reported = Ticker("NVDA").get_earnings_dates()["Reported EPS"].sort_index().iloc[-4:].sum()
    assert app.session_state["model_NVDA_eps_haircut_pct"] == pytest.approx(round(0.8 / reported * 100, 1))
    assert any("after 20% tax" in element.value for element in app.caption)
    formulas = [element.value for element in app.get("latex")]
    assert any("EPS}_{\\text{clean}}" in formula for formula in formulas)
    assert any("P/E}_{\\text{risk}}" in formula for formula in formulas)


def test_valuation_model_rate_model_and_rate_cases(offline, monkeypatch):
    import analysis.economy
    days = pd.bdate_range("2015-01-01", pd.Timestamp.today())
    fred = {"DFF": pd.Series(np.where(days < days[-300], 2.0, 4.0), index=days, dtype=float),
            "DGS10": pd.Series(4.3, index=days)}

    def fake_fred(series_id, timeout=30):
        if series_id not in fred:
            raise OSError("not in the test data")
        return fred[series_id]

    monkeypatch.setattr(analysis.economy, "fred_series", fake_fred)
    monkeypatch.setattr(yf, "Ticker", FakeTickerWithRevenue)
    st.cache_data.clear()
    app = open_tab(start_app(), "Valuation Model")
    charts = [chart.proto.spec for chart in app.get("plotly_chart")]
    assert any("Rate model" in spec and "Price per share" in spec for spec in charts)
    assert any("Policy rate" in frame.value.get("Dial", pd.Series(dtype=str)).tolist() for frame in app.dataframe)
    cases = next(frame.value for frame in app.dataframe if "N-year yield %" in frame.value.columns)
    assert cases["Policy rate %"].tolist() == [4.0, 4.25, 4.5]
    assert "Expected risk-adjusted fair value" in [metric.label for metric in app.metric]

    # Ticking the forward rate starts it at today's rate; a higher forward rate lowers the risk-adjusted fair value.
    before = app.metric[0].value
    app.checkbox(key="model_ASMVY_use_forward_rate").check()
    open_tab(app, "Valuation Model")
    assert app.session_state["model_ASMVY_forward_rate"] == pytest.approx(4.0)
    assert app.metric[0].value == before
    app.number_input(key="model_ASMVY_forward_rate").set_value(5.0)
    open_tab(app, "Valuation Model")
    assert app.metric[0].value != before
    # The forward assumptions sit together; the Now vs forward table shows what they do.
    assert any(expander.label == "Forward assumptions" for expander in app.expander)
    assert any(expander.label.startswith("Model check") for expander in app.expander)
    assert "**Market premium model** · calibrated on ASMVY's history" in [element.value for element in app.markdown]
    headings = [element.value for element in app.markdown]
    assert "**Growth and margin** · Scenario engine" in headings
    assert "**ASMVY price against growth, gross margin and earnings**" in headings
    assert "**P/E** · Multiple builder" in headings
    assert "**Risk and product items** · Triage gate, Item router" in headings
    from analysis.valuation_model import GROWTH_STEP_COLUMNS
    steps = next(frame.value for frame in app.dataframe if list(frame.value.columns) == GROWTH_STEP_COLUMNS)
    steps = steps.set_index("Step")
    assert steps.loc["Policy rate %", "Model"] == pytest.approx(4.0) and steps.loc["Policy rate %", "Risk-adjusted"] == pytest.approx(5.0)
    assert steps.loc["P/E", "Risk change"] < 0  # the higher forward rate lowers the P/E
    assert steps.loc["P/E", "Growth change"] == pytest.approx(0)  # growth swaps the EPS only
    assert any(element.value.startswith("- Model: fair value = EPS x P/E") for element in app.markdown)
    assert any("risk-adj " in spec and "model " in spec for spec in (chart.proto.spec for chart in app.get("plotly_chart")))
    app.selectbox(key="model_block").select("rate_model")
    open_tab(app, "Valuation Model")
    formulas = [element.value for element in app.get("latex")]
    assert any("y_N" in formula and "5.00" in formula for formula in formulas)


def test_portfolio_tab(offline):
    app = open_tab(start_app(), "Portfolio")
    assert any(header.value == "What to hold" for header in app.subheader)
    assert any("T-bill rate could not be loaded" in caption.value for caption in app.caption)
    # A table of your own (what an edit in the holdings grid stores), with a stand-in and a trend filter.
    app.session_state["portfolio_version"] = 99
    app.session_state["portfolio_holdings"] = pd.DataFrame(
        [{"Ticker": "SPYM", "Weight %": 60.0, "Note": "Base", "Sizing": "Pyramid (Livermore)", "Trend lines": "20, 200"},
         {"Ticker": "VXUS", "Weight %": 40.0, "Note": "Non-US", "Sizing": "Inverse volatility", "Trend lines": "",
          "Vola target %": 12.0}])
    app = open_tab(app, "Portfolio")
    assert not app.exception, app.exception
    # The split trend columns: method, period, period type (EMA on weekly closes; BOCPD checked monthly).
    app.session_state["portfolio_version"] = 100
    app.session_state["portfolio_holdings"] = pd.DataFrame(
        [{"Ticker": "SPYM", "Weight %": 60.0, "Note": "Base", "Trend line": "EMA", "Trend period": "20, 40",
          "Period type": "Week"},
         {"Ticker": "VXUS", "Weight %": 40.0, "Note": "Non-US", "Trend line": "BOCPD", "Trend period": "12",
          "Period type": "Month"}])
    app = open_tab(app, "Portfolio")
    assert any(header.value == "Calendar years" for header in app.subheader)
    assert any(header.value == "Robustness checks" for header in app.subheader)
    # A pyramid row (steps from the table's defaults); the result table has no all-at-once row.
    assert not any("All at once" in frame.value.iloc[:, 0].astype(str).tolist() for frame in app.dataframe)
    app.session_state["main_tab"] = "Portfolio"
    app.button(key="portfolio_tune_btn").click().run()
    assert not app.exception, app.exception
    shown = " ".join(element.value for element in app.markdown)
    assert "Optimization: tuned to" in shown and "Walk-forward" in shown


def test_trend_lab_tab(offline):
    app = start_app()
    open_tab(app, "Trend Lab")
    assert any("BOCPD" in str(row) for row in app.dataframe[0].value["Method"])
    app.session_state["lab_sweep_btn"] = True
    open_tab(app, "Trend Lab")
    assert len(app.dataframe) == 2
    app.session_state["lab_model"] = "Ranges (price level)"
    open_tab(app, "Trend Lab")
    assert "BOCPD range breakout" in list(app.dataframe[0].value["Method"])


def sec_urlopen(revenue=6000e6):
    """SEC's ticker list, filing index and Company Facts for a made-up NVDA filing through to today."""

    import io
    import json

    from tests.test_owner_value import company

    today = pd.Timestamp.today()
    facts = company(years=range(today.year - 14, today.year + 1), wobble=0.01)
    for body in facts["facts"]["us-gaap"].values():
        for unit, rows in body["units"].items():
            rows[:] = [{**row, "val": row["val"] * (revenue / 1000e6 if unit == "USD" else 1)}
                       for row in rows if row["filed"] <= f"{today:%Y-%m-%d}"]

    def urlopen(request, *args, **kwargs):
        url = request if isinstance(request, str) else request.full_url
        if "company_tickers" in url:
            body = {"0": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA"}}
        elif "companyfacts" in url:
            body = facts
        else:
            raise OSError("network disabled in tests")
        return io.BytesIO(json.dumps(body).encode())

    return urlopen


def test_owner_earnings_value_beside_the_model(offline, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", sec_urlopen())
    st.cache_data.clear()
    app = start_app()
    app.session_state["model_ticker"] = "NVDA"
    app.session_state["model_years"] = 5
    app = open_tab(app, "Valuation Model")
    metrics = {metric.label: metric.value for metric in app.metric}
    assert float(metrics["Base value per share"].replace(",", "")) > 0
    assert "% a year" in metrics["Return at this price"]
    text = " ".join(element.value for element in app.markdown)
    assert "Market model **" in text and "owner value **" in text
    assert any("Bear to bull value" in chart.proto.spec for chart in app.get("plotly_chart"))
    assert any("Both say cheap" in frame.value.get("Group", pd.Series(dtype=str)).tolist() for frame in app.dataframe)
    # A higher required return makes every share worth less, and does not touch the other model.
    before, model_price = metrics["Base value per share"], app.metric[0].value
    app.number_input(key="model_NVDA_ov_min_return").set_value(14.0)
    open_tab(app, "Valuation Model")
    metrics = {metric.label: metric.value for metric in app.metric}
    assert float(metrics["Base value per share"].replace(",", "")) < float(before.replace(",", ""))
    assert app.metric[0].value == model_price
    # Without SEC filings or yearly statements it says so and the rest of the tab still runs.
    st.cache_data.clear()
    monkeypatch.setattr(urllib.request, "urlopen", offline_urlopen)
    open_tab(app, "Valuation Model")
    assert any("no owner-earnings value" in element.value for element in app.caption)
    assert app.metric[0].value != "n/a"


def test_owner_earnings_value_of_a_foreign_filer(offline, monkeypatch):
    years = pd.to_datetime([f"{pd.Timestamp.today().year - back}-12-31" for back in (1, 2, 3, 4)])
    frame = lambda rows: pd.DataFrame(rows, index=years).T

    class Foreign(FakeTicker):
        def __init__(self, symbol):
            super().__init__(symbol)
            self.info = {**self.info, "marketCap": 14e9, "currentPrice": 140.0, "currency": "USD", "financialCurrency": "USD"}
            self.splits = pd.Series(dtype=float)
            self.income_stmt = frame({"Net Income": [1.3e9, 1.2e9, 1.1e9, 1e9], "Total Revenue": [13e9, 12e9, 11e9, 10e9]})
            self.cashflow = frame({"Depreciation And Amortization": [5e8] * 4, "Capital Expenditure": [-6e8] * 4})
            self.balance_sheet = frame({"Net PPE": [4e9] * 4, "Accumulated Depreciation": [-2.5e9] * 4, "Accounts Receivable": [1e9] * 4})

    monkeypatch.setattr(yf, "Ticker", Foreign)
    st.cache_data.clear()
    app = start_app()
    app.session_state["model_ticker"] = "ASML"
    app = open_tab(app, "Valuation Model")
    metrics = {metric.label: metric.value for metric in app.metric}
    assert float(metrics["Base value per share"].replace(",", "")) > 0
    assert any(f"The results end on {years[0]:%d %b %Y}" in element.value for element in app.caption)


def test_owner_value_and_textbook_dcf_side_by_side(offline, monkeypatch):
    quarters = pd.date_range(end=pd.Timestamp.today().normalize(), periods=5, freq="QE")[::-1]
    frame = lambda rows: pd.DataFrame(rows, index=quarters).T

    class WithStatements(FakeTicker):
        def __init__(self, symbol):
            super().__init__(symbol)
            self.info = {**self.info, "sharesOutstanding": 100e6, "currency": "USD", "financialCurrency": "USD"}
            self.quarterly_cashflow = frame({"Operating Cash Flow": [3e8] * 5, "Capital Expenditure": [-1e8] * 5})
            self.quarterly_balance_sheet = frame({"Common Stock Equity": [4e9] * 5, "Total Debt": [1e9] * 5,
                                                  "Cash And Cash Equivalents": [5e8] * 5})

    import analysis.economy

    days = pd.bdate_range("2010-01-01", pd.Timestamp.today())
    monkeypatch.setattr(analysis.economy, "fred_series", lambda series_id, timeout=30: pd.Series(4.0, index=days))
    monkeypatch.setattr(yf, "Ticker", WithStatements)
    monkeypatch.setattr(urllib.request, "urlopen", sec_urlopen())
    st.cache_data.clear()
    app = start_app()
    app.session_state["model_ticker"] = "NVDA"
    app = open_tab(app, "Valuation Model")

    def dcf():
        table = next(frame.value for frame in app.dataframe if "Model" in frame.value and "Fair value" in frame.value)
        return float(table.set_index("Model").loc["DCF", "Fair value"].replace(",", ""))

    owner = lambda: {metric.label: metric.value for metric in app.metric}["Base value per share"]
    before = dcf(), owner()
    assert before[0] > 0 and float(before[1].replace(",", "")) > 0
    # Each has its own settings: changing one leaves the other as it was.
    app.number_input(key="model_NVDA_tb_terminal_growth").set_value(0.5)
    open_tab(app, "Valuation Model")
    assert dcf() < before[0] and owner() == before[1]


def test_backtest_chart_shows_the_open_trade_vs_entry(offline):
    app = open_tab(start_app(), "Backtest")
    assert not app.exception, app.exception
    spec = next(chart.proto.spec for chart in app.get("plotly_chart") if "Price, Indicators" in chart.proto.spec)
    assert "Close vs entry (%)" in spec and "MACD (12, 26, 9)" not in spec
