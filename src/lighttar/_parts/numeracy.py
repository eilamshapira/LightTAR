"""Numeracy part: 20 label-free number and form features per text cell (NaN where undefined)."""

from __future__ import annotations

import re

import numpy as np

from .._encoder import MISSING_VALUE
from .._parallel import PROCESS_MIN_CHARS, process_map

NAMES = [
    "n_numbers",
    "first_number",
    "max_number",
    "min_number",
    "n_years",
    "max_year",
    "has_currency",
    "max_money",
    "n_percent",
    "n_chars",
    "n_words",
    "n_sentences",
    "mean_word_len",
    "upper_ratio",
    "digit_ratio",
    "punct_ratio",
    "n_exclaim",
    "n_question",
    "unique_word_ratio",
    "is_empty",
]

_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)*(?:\.\d+)?")
_YEAR = re.compile(r"(?<!\d)(19\d{2}|20[0-2]\d|2030)(?!\d)")
_MONEY = re.compile(r"[$€£¥₹]\s?(\d+(?:[.,]\d+)*)|(\d+(?:[.,]\d+)*)\s?(?:usd|eur|gbp|dollars?|euros?)\b", re.I)
_CURRENCY = re.compile(r"[$€£¥₹]")
_PCT = re.compile(r"\d\s?%|\bpercent\b", re.I)
_SENT = re.compile(r"[.!?]+(?:\s|$)")
_PUNCT = re.compile(r"[^\w\s]")


def _slog1p(x: float) -> float:
    return float(np.sign(x) * np.log1p(abs(x)))


def _to_float(s: str) -> float | None:
    """'1,500' -> 1500 and '12,345.6' -> 12345.6 (commas as thousands separators); with two or more dots, commas
    become dots. A comma-separated list of numbers read as one number ('1635882,1635883,...') overflows to inf: no
    number, as for text without one (some learners refuse inf)."""
    t = s.replace(",", "") if s.count(",") and s.count(".") <= 1 else s.replace(",", ".")
    try:
        v = float(t)
    except ValueError:
        return None
    return v if np.isfinite(v) else None


def cell_features(text) -> list[float]:
    t = "" if text is None or (isinstance(text, float) and np.isnan(text)) else str(text)
    empty = float(t.strip() == "" or t == MISSING_VALUE or t.lower() == "nan")
    if empty:
        t = ""
    nums = [v for v in (_to_float(m) for m in _NUM.findall(t)) if v is not None]
    years = [int(y) for y in _YEAR.findall(t)]
    money = [v for v in (_to_float(a or b) for a, b in _MONEY.findall(t)) if v is not None]
    words = t.split()
    n_chars = len(t)
    nan = float("nan")
    return [
        float(len(nums)),
        _slog1p(nums[0]) if nums else nan,
        _slog1p(max(nums)) if nums else nan,
        _slog1p(min(nums)) if nums else nan,
        float(len(years)),
        float(max(years)) if years else nan,
        float(bool(_CURRENCY.search(t))),
        _slog1p(max(money)) if money else nan,
        float(len(_PCT.findall(t))),
        float(n_chars),
        float(len(words)),
        float(len(_SENT.findall(t))) if t else 0.0,
        sum(map(len, words)) / len(words) if words else 0.0,
        sum(map(str.isupper, t)) / n_chars if n_chars else 0.0,
        sum(map(str.isdigit, t)) / n_chars if n_chars else 0.0,
        len(_PUNCT.findall(t)) / n_chars if n_chars else 0.0,
        float(t.count("!")),
        float(t.count("?")),
        len({w.lower() for w in words}) / len(words) if words else 0.0,
        empty,
    ]


CHUNK_CELLS = 2000


def _numeracy_rows(texts: list) -> list:
    """One row of cell_features per cell; a repeated cell is analysed once."""
    seen: dict = {}
    rows = []
    for t in texts:
        if t not in seen:
            seen[t] = cell_features(t)
        rows.append(seen[t])
    return rows


def numeracy_matrix(texts: list[str]) -> np.ndarray:
    """(n, 20). A large column is split into chunks of cells analysed in worker processes (_parallel.process_map): the
    same values, in order."""
    n_chars = sum(len(t) for t in texts if isinstance(t, str))
    chunks = [texts[i : i + CHUNK_CELLS] for i in range(0, len(texts), CHUNK_CELLS)]
    if len(chunks) > 1 and n_chars >= PROCESS_MIN_CHARS:
        rows = [r for part in process_map(_numeracy_rows, chunks, n_chars) for r in part]
    else:
        rows = _numeracy_rows(texts)
    return np.array(rows, dtype=float).reshape(len(texts), len(NAMES))


class Numeracy:
    name = "numeracy"

    def fit_transform(self, data) -> dict:
        return self.transform(data)

    def transform(self, data) -> dict:
        return {f"num:{col}": numeracy_matrix(data.texts[col]) for col in data.columns}
