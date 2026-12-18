"""GSM8K answer extraction and checking (S2.1). Identical rules for every model.

- strict:   the number on the line after the last "####"
- flexible: strict, else the last \\boxed{...}, else the last number in the response
Primary metric = flexible (fair to the untuned base model); strict is also reported.
"""
from __future__ import annotations

import re

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
_HASH_LINE = re.compile(r"####[ \t]*([^\n]*)")
_FRAC = re.compile(r"\\[dt]?frac\{(-?[\d.,]+)\}\{(-?[\d.,]+)\}")
_TOLERANCE = 1e-6


def _to_float(token: str) -> float | None:
    try:
        return float(token.replace(",", ""))
    except ValueError:
        return None


def first_number(text: str | None) -> float | None:
    if not text:
        return None
    match = _NUMBER.search(text)
    return _to_float(match.group()) if match else None


def last_number(text: str | None) -> float | None:
    if not text:
        return None
    matches = _NUMBER.findall(text)
    return _to_float(matches[-1]) if matches else None


def extract_strict(text: str) -> float | None:
    lines = _HASH_LINE.findall(text)
    return first_number(lines[-1]) if lines else None


def _last_boxed_content(text: str) -> str | None:
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i = start + len("\\boxed{")
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j]
    return None


def extract_boxed(text: str) -> float | None:
    content = _last_boxed_content(text)
    if content is None:
        return None
    frac = _FRAC.search(content)
    if frac:
        num, den = _to_float(frac.group(1)), _to_float(frac.group(2))
        if num is not None and den:
            return num / den
    return first_number(content)


def extract_flexible(text: str) -> float | None:
    for extractor in (extract_strict, extract_boxed, last_number):
        value = extractor(text)
        if value is not None:
            return value
    return None


def is_correct(pred: float | None, gold: float) -> bool:
    return pred is not None and abs(pred - gold) < _TOLERANCE


def gold_answer(gsm8k_answer: str) -> float:
    """The reference number from a GSM8K solution ("... #### 72")."""
    value = extract_strict(gsm8k_answer)
    if value is None:
        raise ValueError(f"No '#### <number>' in GSM8K answer: {gsm8k_answer[-80:]!r}")
    return value


def format_number(value: float) -> str:
    """72.0 -> '72', 0.5 -> '0.5', 1000000.0 -> '1000000'."""
    if value == int(value):
        return str(int(value))
    return f"{value:.10f}".rstrip("0").rstrip(".")
