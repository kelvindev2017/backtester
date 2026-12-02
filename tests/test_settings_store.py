import base64
import io
import json
from urllib.error import HTTPError
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

from analysis.cloud_settings import CloudSettings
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


class FakeGitHub:
    """Stands in for GitHub's contents and commits API (the urlopen the store calls)."""

    def __init__(self):
        self.text, self.sha, self.commits, self.clock = None, None, [], 0

    def __call__(self, request, timeout=None):
        url, method = request.full_url, request.get_method()
        if method == "GET" and "/contents/" in url:
            ref = url.split("ref=")[-1]
            text = next((text for sha, _, text in self.commits if sha == ref), self.text)
            if text is None:
                raise HTTPError(url, 404, "Not Found", {}, None)
            return self.reply({"sha": self.sha, "content": base64.b64encode(text.encode()).decode()})
        if method == "PUT":
            body = json.loads(request.data)
            if self.sha and body.get("sha") != self.sha:
                raise HTTPError(url, 409, "Conflict", {}, None)
            self.clock += 1
            self.text, self.sha = base64.b64decode(body["content"]).decode(), f"blob{self.clock}"
            day = f"2026-12-0{min(self.clock, 9)}"
            self.commits.insert(0, (f"commit{self.clock}", day, self.text))
            return self.reply({"content": {"sha": self.sha}, "commit": {"sha": f"commit{self.clock}"}})
        if method == "GET" and "/commits?" in url:
            return self.reply([{"sha": sha, "commit": {"committer": {"date": f"{day}T10:00:00Z"}}}
                               for sha, day, _ in self.commits])
        raise AssertionError(url)

    @staticmethod
    def reply(payload):
        return io.BytesIO(json.dumps(payload).encode())


def test_github_store_saves_and_goes_back_a_day():
    fake = FakeGitHub()
    store = CloudSettings("token", "kelvin/settings", opener=fake)
    assert store.load() == ("", None)
    store.save("abc")
    store.save("def")
    assert store.load()[0] == "def"
    days = store.daily_copies()
    assert [day for day, _ in days] == ["2026-12-02", "2026-12-01"]
    assert store.load_daily(dict(days)["2026-12-01"])[0] == "abc"
    # Another device saved meanwhile: the next save still goes through.
    other = CloudSettings("token", "kelvin/settings", opener=fake)
    other.save("ghi")
    store.save("jkl")
    assert fake.text == "jkl"
    assert CloudSettings.from_secrets({"settings_github": {"token": "t"}}) is None
    assert CloudSettings.from_secrets({}) is None


def test_app_uses_the_github_copy_on_every_device(offline, monkeypatch):
    import analysis.cloud_settings as cloud

    fake = FakeGitHub()
    monkeypatch.setattr(cloud, "urlopen", fake)

    def session():
        app = AppTest.from_file(APP_PATH, default_timeout=180)
        app.secrets["password"] = "pw"
        app.secrets["settings_github"] = {"token": "t", "repo": "kelvin/settings"}
        app.session_state["password_correct"] = True
        return app

    first = session()
    first.run()  # nothing saved yet and no browser: the app waits
    first.button(key="settings_skip_btn").click().run()
    open_tab(first, "Portfolio")
    first.session_state["portfolio_leverage"] = 1.4
    open_tab(first, "Portfolio")
    open_tab(first, "Portfolio")  # the change is saved at the start of the next run
    assert fake.text

    # Another device: no browser copy, settings come from GitHub without waiting.
    other = session()
    other.run()
    assert not other.exception
    assert other.session_state["main_tab"] == "Portfolio"
    assert other.session_state["portfolio_leverage"] == 1.4
    assert other.session_state["_settings_source"] == "your GitHub repository"
