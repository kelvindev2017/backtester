"""Livermore-style pyramiding: build a position in steps, adding only while the trade is in profit.

A trade starts with ``first_pct`` of the planned position at the buy signal. Each time the close reaches another
``step_pct`` above the entry close (entry x (1 + k x step)), ``add_pct`` more is bought at that close, until the
position is full. Nothing is ever added below the entry ("never average down, only average up"). The exit is the
rule's own and sells everything.

The planned (full) position is the equity at the entry, so each step is a fixed number of dollars.
"""

import numpy as np

SIZING_FULL = "All at once"
SIZING_PYRAMID = "Pyramid (Livermore)"
SIZING_OPTIONS = [SIZING_FULL, SIZING_PYRAMID]


def pyramid_units(closes, raw_position, first_pct=25.0, add_pct=25.0, step_pct=5.0, stop_pct=0.0):
    """Share of the planned position held after each bar's close, and the bars where a step was added.

    ``raw_position`` is the position engine's 0/1 in-trade flag (1 from the buy bar, 0 from the sell bar).
    ``stop_pct`` (0 = off): a close that far below the entry close sells everything; no new buys until the next
    entry (the in-trade flag going 0 then 1 again).
    Returns (units float array 0..1, adds bool array).
    """

    closes = np.asarray(closes, dtype=float)
    raw = np.asarray(raw_position) > 0
    first = min(max(float(first_pct), 0.0), 100.0) / 100.0
    add = min(max(float(add_pct), 0.0), 100.0) / 100.0
    step = max(float(step_pct), 0.0) / 100.0
    units = np.zeros(len(closes))
    adds = np.zeros(len(closes), dtype=bool)
    stop = max(float(stop_pct), 0.0) / 100.0
    held, entry, steps_done, stopped = 0.0, np.nan, 0, False
    for row in range(len(closes)):
        if not raw[row]:
            held, steps_done, stopped = 0.0, 0, False
        elif row == 0 or not raw[row - 1]:
            held, entry, steps_done, stopped = (first if first > 0 else 1.0), closes[row], 0, False
        elif stopped:
            held = 0.0
        elif stop > 0 and closes[row] <= entry * (1.0 - stop):
            # Livermore's stop: a close this far below the entry sells everything until the next entry.
            held, stopped = 0.0, True
        elif held < 1.0 - 1e-12 and add > 0 and step > 0 and np.isfinite(entry):
            before = held
            # A big up day can pass more than one level; each level passed adds one step.
            while held < 1.0 - 1e-12 and closes[row] >= entry * (1.0 + (steps_done + 1) * step):
                held = min(1.0, held + add)
                steps_done += 1
            adds[row] = held > before
        elif held < 1.0 - 1e-12 and add > 0 and step == 0:
            # No gain needed: add a step on each following bar above the entry.
            if closes[row] > entry:
                held = min(1.0, held + add)
                adds[row] = True
        units[row] = held
    return units, adds


def describe(first_pct, add_pct, step_pct):
    """One line saying what the pyramid does, for the rule text."""

    steps = int(np.ceil(max(100.0 - first_pct, 0.0) / add_pct)) if add_pct > 0 and first_pct < 100 else 0
    if steps == 0:
        return f"Buys {first_pct:g}% of the position at the signal and never adds."
    return (f"Buys {first_pct:g}% of the position at the signal, then {add_pct:g}% more each time the close is another "
            f"{step_pct:g}% above the entry (up to {steps} adds, full at +{steps * step_pct:g}%). Never adds below the "
            "entry. The exit sells everything.")
