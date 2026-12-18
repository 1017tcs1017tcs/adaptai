"""Summarize variant pilot runs against the pre-specified rule (plan §8, Dec 3).
    ADAPTAI_VARIANT=fallback_a2 PYTHONPATH=src python3 scripts/summarize_pilots.py 2e-4 5e-5
"""
import json
import re
import sys

from adaptai.answer import first_number, is_correct
from adaptai.config import results_root

REF_4SHOT = json.load(open("results/variants/fallback_a/base_bf16/eval/gsm8k_val_4shot/metrics.json"))["accuracy_flexible"]
best = None
for lr in sys.argv[1:]:
    run = results_root() / f"lora_lr{lr}_s0"
    t = json.load(open(run / "train_log.json"))
    m = json.load(open(run / "eval/gsm8k_val/metrics.json"))
    rows = [json.loads(line) for line in open(run / "eval/gsm8k_val/predictions.jsonl")]
    first = sum(is_correct(first_number(re.search(r"####[ \t]*([^\n]*)", r["response"]).group(1))
                           if "####" in r["response"] else None, r["gold"]) for r in rows) / len(rows)
    print(f"lr {lr}: train_loss {t['train_loss']:.4f} val_loss {t['val_loss']:.4f} | GSM8K val flexible {m['accuracy_flexible']:.4f} "
          f"strict {m['accuracy_strict']:.4f} | first-#### {first:.4f} | hit 512 tokens {m['truncated_rate']:.1%} | "
          f"mean tokens {m['mean_output_tokens']:.0f} | #### {m['hash_format_rate']:.0%}")
    if best is None or m["accuracy_flexible"] > best[1]:
        best = (lr, m["accuracy_flexible"], m["truncated_rate"])
lr, acc, trunc = best
d = 100 * (acc - REF_4SHOT)
verdict = "ADDS MATH (>= +3)" if d >= 3 else ("SAME PROBLEM (<= -3)" if d <= -3 else "FORMAT ONLY (within +/-3)")
print(f"(1) stopping fixed? best-LR share hitting 512 tokens = {trunc:.1%} (was 100% with <|im_end|>)")
print(f"(2) best LR {lr}: val {acc:.4f} vs Base 4-shot {REF_4SHOT:.4f} = {d:+.1f} pt -> {verdict}")
