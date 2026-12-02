from datetime import date, datetime

import numpy as np
import pandas as pd

from analysis.settings_store import is_setting_key, pack, settings_snapshot, unpack
from tests.test_app_smoke import AppTest, APP_PATH, offline, open_tab, start_app  # noqa: F401 (fixture)


def test_round_trip_keeps_types():
    holdings = pd.DataFrame({"Ticker": ["SPY", "TLT"], "Weight %": [60.0, np.nan], "Trend": [True, False],
                             "Days": [200, 50], "Since": pd.to_datetime(["2020-01-02", "2021-03-04"])})
    state = {
        "ticker_input": "NVDA", "risk_pct": 1.5, "fast_period": 20, "allow_short": False, "picked": None,
        "date_range": (date(2020, 1, 1), date(2024, 12, 31)), "stamp": datetime(2026, 1, 2, 3, 4),
        "economy_assets": ["Gold", "Oil"], "screen_rows": {0: {"Line": "SMA"}, 3: {"Line": "EMA"}},
        "numpy_value": np.float64(2.5), "numpy_int": np.int64(7), "portfolio_holdings": holdings,
        "model_rate_cases": {"base": 3.75, "table": holdings[["Ticker"]], "version": 2},
    }
    saved = unpack(pack(settings_snapshot(state)))
    for key in ["ticker_input", "risk_pct", "fast_period", "allow_short", "picked", "date_range", "stamp",
                "economy_assets", "screen_rows", "numpy_value", "numpy_int"]:
        assert saved[key] == state[key], key
    assert isinstance(saved["date_range"], tuple)
    pd.testing.assert_frame_equal(saved["portfolio_holdings"], holdings)
    pd.testing.assert_frame_equal(saved["model_rate_cases"]["table"], holdings[["Ticker"]])


def test_skips_actions_data_results_and_password():
    state = {"password_correct": True, "run_btn": True, "screen_conditions_1_table": {}, "journal_data": "x",
             "optimizer_result": {"a": 1}, "_settings_sent": "x", "industry_add_error": "x", "prices": object(),
             "risk_pct": 1.0, "huge": "x" * 300_000}
    assert set(settings_snapshot(state)) == {"risk_pct"}
    assert not is_setting_key(3)


def test_unreadable_text_gives_nothing():
    assert unpack("") == {}
    assert unpack(None) == {}
    assert unpack("not base64 at all!") == {}


def test_app_waits_for_the_browser_then_restores(offline):
    app = AppTest.from_file(APP_PATH, default_timeout=180)
    app.secrets["password"] = "pw"
    app.session_state["password_correct"] = True
    app.run()
    # No answer from the browser yet: the app holds and offers to go on without saved settings.
    assert [button.key for button in app.button] == ["settings_skip_btn"]
    app.button(key="settings_skip_btn").click().run()
    assert not app.exception
    assert app.session_state["main_tab"]


def test_settings_survive_a_new_session_and_reset_clears_them(offline):
    app = open_tab(start_app(), "Portfolio")
    app.session_state["portfolio_leverage"] = 1.35
    app.session_state["model_ticker"] = "NVDA"
    open_tab(app, "Valuation Model")
    app.session_state["model_NVDA_pe_cap"] = 77.0
    open_tab(app, "Valuation Model")
    saved = unpack(pack(settings_snapshot(app.session_state)))

    # A new session (e.g. after a reboot) with what the browser kept put back before anything is drawn.
    again = AppTest.from_file(APP_PATH, default_timeout=180)
    again.secrets["password"] = "pw"
    for key, value in saved.items():
        again.session_state[key] = value
    again.session_state["password_correct"] = True
    again.session_state["_settings_loaded"] = True
    again.session_state["_settings_restored"] = len(saved)
    again.run()
    assert not again.exception
    assert again.session_state["main_tab"] == "Valuation Model"
    assert again.session_state["model_ticker"] == "NVDA"
    assert again.session_state["model_NVDA_pe_cap"] == 77.0
    open_tab(again, "Portfolio")
    assert again.session_state["portfolio_leverage"] == 1.35

    again.button(key="settings_reset_btn").click().run()
    assert not again.exception
    assert "portfolio_leverage" not in again.session_state
    assert "model_ticker" not in again.session_state
    open_tab(again, "Portfolio")
    assert again.session_state["portfolio_leverage"] == 1.0
    assert open_tab(again, "Valuation Model").session_state["model_ticker"] == "ASMVY"
    assert again.session_state["_settings_clear"]
