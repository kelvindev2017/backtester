"""Save the app's settings in the browser so they come back after the app reboots.

The hosted app's disk is wiped when it reboots, so the settings live in the browser instead (its localStorage,
which keeps megabytes and is not sent with every request the way cookies are). Each run the settings in Session
State are packed into compressed JSON; the page stores the text, and hands it back when a new session starts.

What is saved: every keyed setting (text, numbers, on/off, dates, lists) and the edited tables (holdings,
conditions, the model register ...). What is not: loaded data, results, uploaded files, buttons and the password.
"""

import base64
import json
import math
import zlib
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

FRONTEND_DIR = Path(__file__).resolve().parent / "settings_store_frontend"

# Not settings: actions, display state, downloaded data, results, uploaded files and the password.
SKIP_KEYS = {
    "password_correct", "settings_store", "industry_saved", "market_data", "market_filter_ok", "model_last_price",
    "model_log", "settings_day_pick",
    "model_graph_round", "supply_graph_round", "model_policy_rate_now", "model_register_file", "journal_notes_file",
    "journal_prepared", "journal_data", "journal_dates", "journal_symbols", "screener_page", "screener_picked",
    "screener_scroll_to_chart", "screener_data", "screener_results_cache",
}
SKIP_SUFFIXES = ("_btn", "_table", "_chart", "_upload", "_draft", "_error", "_result", "_results", "_cache")
MAX_VALUE_CHARS = 200_000  # one setting bigger than this as JSON is data, not a setting


def is_setting_key(key):
    return (isinstance(key, str) and not key.startswith("_") and key not in SKIP_KEYS
            and not key.endswith(SKIP_SUFFIXES))


def _encode(value):
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return {"__f": str(value)} if not math.isfinite(value) else value
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else {"__ts": value.isoformat()}
    if isinstance(value, datetime):
        return {"__dt": value.isoformat()}
    if isinstance(value, date):
        return {"__d": value.isoformat()}
    if value is pd.NaT:
        return None
    if isinstance(value, tuple):
        return {"__t": [_encode(item) for item in value]}
    if isinstance(value, (list, set, frozenset)):
        return [_encode(item) for item in value]
    if isinstance(value, pd.DataFrame):
        index = [_encode(item) for item in value.index.tolist()]
        return {"__df": {
            "columns": [_encode(column) for column in value.columns],
            "dtypes": [str(dtype) for dtype in value.dtypes],
            "index": index,
            "data": [[_encode(item) for item in row] for row in value.itertuples(index=False, name=None)],
        }}
    if isinstance(value, dict):
        if all(isinstance(key, str) for key in value):
            return {key: _encode(item) for key, item in value.items()}
        if all(isinstance(key, (int, np.integer)) and not isinstance(key, bool) for key in value):
            return {"__i": [[int(key), _encode(item)] for key, item in value.items()]}
    raise TypeError(f"Cannot save a {type(value).__name__}")


def _frame(packed):
    columns = [_decode(column) for column in packed["columns"]]
    frame = pd.DataFrame([[_decode(item) for item in row] for row in packed["data"]], columns=columns,
                         index=[_decode(item) for item in packed["index"]])
    if frame.index.tolist() == list(range(len(frame))):
        frame = frame.reset_index(drop=True)
    for column, dtype in zip(columns, packed["dtypes"]):
        try:
            if dtype.startswith("datetime64"):
                frame[column] = pd.to_datetime(frame[column])
            elif dtype != "object":
                frame[column] = frame[column].astype(dtype)
        except (TypeError, ValueError):
            pass  # e.g. an int column that now holds a blank: keep what pandas made of it
    return frame


def _decode(value):
    if isinstance(value, list):
        return [_decode(item) for item in value]
    if isinstance(value, dict):
        if len(value) == 1:
            (tag, inner), = value.items()
            if tag == "__f":
                return float(inner)
            if tag == "__ts":
                return pd.Timestamp(inner)
            if tag == "__dt":
                return datetime.fromisoformat(inner)
            if tag == "__d":
                return date.fromisoformat(inner)
            if tag == "__t":
                return tuple(_decode(item) for item in inner)
            if tag == "__i":
                return {int(key): _decode(item) for key, item in inner}
            if tag == "__df":
                return _frame(inner)
        return {key: _decode(item) for key, item in value.items()}
    return value


def settings_snapshot(state):
    """The saveable part of ``state`` (a mapping) as JSON-ready values, by key."""

    snapshot = {}
    for key in sorted(key for key in list(state.keys()) if is_setting_key(key)):
        try:
            encoded = _encode(state[key])
        except (TypeError, KeyError):
            continue
        if len(json.dumps(encoded, separators=(",", ":"))) <= MAX_VALUE_CHARS:
            snapshot[key] = encoded
    return snapshot


def pack(snapshot):
    """Snapshot -> compact text for the browser to store."""

    raw = json.dumps(snapshot, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def unpack(text):
    """Stored text -> settings by key; {} when nothing is saved or the text cannot be read."""

    if not text:
        return {}
    try:
        settings = json.loads(zlib.decompress(base64.b64decode(text.encode("ascii"))))
    except Exception:
        return {}
    if not isinstance(settings, dict):
        return {}
    restored = {}
    for key, value in settings.items():
        if not is_setting_key(key):
            continue
        try:
            restored[key] = _decode(value)
        except Exception:
            continue  # one damaged value does not cost the others
    return restored
