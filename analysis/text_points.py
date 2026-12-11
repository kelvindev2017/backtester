"""Long explanation text as a bullet list, one sentence per point: easier to read on a phone than a paragraph."""

import re

# Abbreviations whose full stop does not end a sentence.
_NOT_AN_END = ("e.g.", "i.e.", "vs.", "etc.", "approx.", "U.S.", "Inc.", "Co.", "No.", "St.")
_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(*\"'_`$+\-σΔ])")
LONG_SENTENCE = 220  # a sentence longer than this is split at its semicolons too


def sentences(text):
    """``text`` split into sentences (abbreviations, decimals and numbered lists kept whole)."""

    pieces, current = [], ""
    for part in _BREAK.split(text.strip()):
        current = f"{current} {part}" if current else part
        if current.endswith(_NOT_AN_END):
            continue
        pieces.append(current)
        current = ""
    if current:
        pieces.append(current)
    return [piece.strip() for piece in pieces if piece.strip()]


def _split_long(sentence):
    """A very long sentence split at its top-level semicolons (outside brackets), else kept whole."""

    if len(sentence) <= LONG_SENTENCE or "; " not in sentence:
        return [sentence]
    parts, depth, start = [], 0, 0
    for at, char in enumerate(sentence):
        depth += {"(": 1, ")": -1}.get(char, 0)
        if char == ";" and depth == 0 and sentence[at + 1:at + 2] == " ":
            parts.append(sentence[start:at].strip())
            start = at + 2
    parts.append(sentence[start:].strip())
    return [part for part in parts if part]  # left as written: a part can start with a symbol such as g or h


def as_points(text, min_length=160):
    """Markdown bullets, one per sentence, for a text over ``min_length`` characters with two or more sentences;
    shorter text, text that is already a list or has line breaks, and non-text come back as they are."""

    if not isinstance(text, str) or len(text) < min_length or "\n" in text.strip():
        return text
    parts = [part for sentence in sentences(text) for part in _split_long(sentence)]
    if len(parts) < 2:
        return text
    return "\n".join(f"- {part}" for part in parts)
