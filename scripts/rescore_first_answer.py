"""Diagnostic re-scoring (plan §8, Dec 4): score only the model's FIRST answer, to separate "can it solve the
problem" from "does it stop". Not a registered metric. Rule: cut the response at the first blank line or the first
'Question:'; in that block take 'answer is X', else '#### X', else '\\boxed{X}', else the last number.
    PYTHONPATH=src .venv/bin/python scripts/rescore_first_answer.py <eval dir> [...]
"""
import json
import re
import sys

from adaptai.answer import extract_boxed, first_number, is_correct, last_number


def first_answer(text: str):
    block = re.split(r"\n\s*\n|Question:", text.strip(), maxsplit=1)[0]
    for pattern in (r"answer is[:\s]*\$?(-?[\d,]*\.?\d+)", r"####[ \t]*([^\n]*)"):
        m = re.search(pattern, block, flags=re.IGNORECASE)
        if m and first_number(m.group(1)) is not None:
            return first_number(m.group(1))
    return extract_boxed(block) if extract_boxed(block) is not None else last_number(block)


for d in sys.argv[1:]:
    rows = [json.loads(line) for line in open(f"{d}/predictions.jsonl")]
    registered = sum(r["correct_flexible"] for r in rows) / len(rows)
    first = sum(is_correct(first_answer(r["response"]), r["gold"]) for r in rows) / len(rows)
    print(f"{d.split('results/')[-1]:58s} registered {registered:6.1%}   first-answer {first:6.1%}")
