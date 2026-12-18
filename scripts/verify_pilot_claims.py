"""Independent check of the Dec 3 pilot conclusions. Run on the VM.

Scoring is re-implemented here, separately from adaptai.answer and the original verification scripts. Every predictions file is
paired with the registered validation split by question text; gains/losses, paired bootstrap intervals (10,000
resamples, seed 2026), training-log facts and the 13-word overlap screen are recomputed from raw files.
    PYTHONPATH=src .venv-train/bin/python scripts/verify_pilot_claims.py
"""
import json
import os
import re

import numpy as np

from adaptai.data import clean_solution, get_splits

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _num(s):
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def first_num(t):
    m = NUM.search(t or "")
    return _num(m.group()) if m else None


def last_num(t):
    ms = NUM.findall(t or "")
    return _num(ms[-1]) if ms else None


def boxed(t):
    i = t.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(t) and depth:
        depth += {"{": 1, "}": -1}.get(t[j], 0)
        j += 1
    return first_num(t[i + 7 : j - 1])


def strict(t):
    lines = re.findall(r"####[ \t]*([^\n]*)", t)
    return first_num(lines[-1]) if lines else None


def flexible(t):
    for f in (strict, boxed, last_num):
        v = f(t)
        if v is not None:
            return v
    return None


def first_answer(t):
    block = re.split(r"\n\s*\n|Question:", t.strip(), maxsplit=1)[0]
    m = re.search(r"answer is[:\s]*\$?(-?[\d,]*\.?\d+)", block, re.I)
    if m and _num(m.group(1)) is not None:
        return _num(m.group(1))
    m = re.search(r"####[ \t]*([^\n]*)", block)
    if m and first_num(m.group(1)) is not None:
        return first_num(m.group(1))
    b = boxed(block)
    return b if b is not None else last_num(block)


def ok(p, g):
    return p is not None and abs(p - g) < 1e-6


val = get_splits()["val"]
GOLD = [strict(a) for a in val["answer"]]
QUESTIONS = [q.strip() for q in val["question"]]


def score(path):
    rows = [json.loads(line) for line in open(os.path.join(path, "predictions.jsonl"))]
    assert len(rows) == 500, (path, len(rows))
    assert all(r["question"].strip() == q for r, q in zip(rows, QUESTIONS)), f"question order mismatch: {path}"
    flex = np.array([ok(flexible(r["response"]), g) for r, g in zip(rows, GOLD)])
    out = {
        "flex": flex,
        "strict": np.array([ok(strict(r["response"]), g) for r, g in zip(rows, GOLD)]),
        "first": np.array([ok(first_answer(r["response"]), g) for r, g in zip(rows, GOLD)]),
        "hit512": sum(r["n_output_tokens"] >= 512 for r in rows),
        "multi_hash": sum(r["response"].count("####") > 1 for r in rows),
        "stored_flex": sum(r["correct_flexible"] for r in rows),
        "stored_agrees": bool((flex == np.array([r["correct_flexible"] for r in rows])).all()),
    }
    return out


def paired(a, b, label):
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, len(a), (10000, len(a)))
    diffs = b[idx].mean(1) - a[idx].mean(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    gained, lost = int((~a & b).sum()), int((a & ~b).sum())
    print(f"  {label:62s} {int(a.sum())} -> {int(b.sum())}  gained {gained:3d} lost {lost:3d}  "
          f"change {100 * (b.mean() - a.mean()):+.1f} pt  95% CI [{100 * lo:+.1f}, {100 * hi:+.1f}]")


R = "results"
runs = {
    "Instruct untuned (chat, 0-shot)": f"{R}/base_bf16/eval/gsm8k_val",
    "Instruct LoRA 5e-5 (6,973)": f"{R}/lora_lr5e-5_s0/eval/gsm8k_val",
    "Instruct LoRA 1e-4 (6,973)": f"{R}/lora_lr1e-4_s0/eval/gsm8k_val",
    "Instruct LoRA 2e-4 (6,973)": f"{R}/lora_lr2e-4_s0/eval/gsm8k_val",
    "Instruct LoRA 5e-4 (6,973)": f"{R}/lora_lr5e-4_s0/eval/gsm8k_val",
    "Instruct LoRA 2e-4 Fallback B (26,962)": f"{R}/variants/fallback_b/lora_lr2e-4_s0/eval/gsm8k_val",
}
for lr in ["5e-6", "1e-5", "2e-5", "5e-5"]:
    path = f"{R}/variants/gsm8k_filtered/full_lr{lr}_s0/eval/gsm8k_val"
    if os.path.exists(os.path.join(path, "predictions.jsonl")):
        runs[f"Instruct FULL FT {lr} (6,962)"] = path
for setup in ["", "_4shot", "_plain0"]:
    runs[f"Base untuned{setup}"] = f"{R}/variants/fallback_a/base_bf16/eval/gsm8k_val{setup}"
    for lr in ["5e-5", "2e-4"]:
        runs[f"Base LoRA {lr}{setup}"] = f"{R}/variants/fallback_a2/lora_lr{lr}_s0/eval/gsm8k_val{setup}"

S = {}
print("=== 1. Re-scored counts (out of 500; same 500 val questions verified for every file)")
print(f"  {'run':40s} {'flex':>5s} {'strict':>6s} {'first':>5s} {'hit512':>6s} {'multi####':>9s}  stored flex / per-row agree")
for name, path in runs.items():
    if not os.path.exists(os.path.join(path, "predictions.jsonl")):
        print(f"  {name:40s} MISSING {path}")
        continue
    s = S[name] = score(path)
    print(f"  {name:40s} {s['flex'].sum():5d} {s['strict'].sum():6d} {s['first'].sum():5d} {s['hit512']:6d} {s['multi_hash']:9d}  "
          f"{s['stored_flex']:3d} / {s['stored_agrees']}")

print("=== 2. Paired comparisons (flexible unless noted)")
base = S["Instruct untuned (chat, 0-shot)"]["flex"]
for name in [n for n in S if n.startswith("Instruct") and "untuned" not in n]:
    paired(base, S[name]["flex"], f"Instruct untuned vs {name.replace('Instruct ', '')}")
for lr in ["5e-5", "2e-4"]:
    paired(S["Base untuned_4shot"]["flex"], S[f"Base LoRA {lr}_4shot"]["flex"], f"Base 4-shot: untuned vs LoRA {lr}")
    paired(S["Base untuned_plain0"]["first"], S[f"Base LoRA {lr}_plain0"]["first"], f"Base plain 0-shot, first-answer: untuned vs LoRA {lr}")

print("=== 3. Training logs")
for name, path in runs.items():
    log_path = path.split("/eval/")[0] + "/train_log.json"
    if "untuned" in name or not os.path.exists(log_path) or not (name.endswith(")")):
        continue
    t = json.load(open(log_path))
    print(f"  {name:40s} variant={t.get('variant')} method={t['method']} lr={t['lr']} seed={t['seed']} n_train={t['n_train']} "
          f"steps={t['optimizer_steps']} micro={t['micro_batch']}x{t['grad_accum']}={t['effective_batch']} rev={t['revision'][:7]} "
          f"resumed={'checkpoint-' + t['resumed_from'].split('-')[-1] if t['resumed_from'] else None} "
          f"peak={t['peak_memory_allocated_gib']:.1f}GiB smoke={t['smoke']}")

print("=== 4. 13-word overlap screen for the filtered GSM8K training split (lowercase, whitespace tokens)")
splits = get_splits()
manifest = json.load(open("data/splits/fallback_b.json"))
excluded = set(manifest["excluded_train_positions"])
train = splits["train"]


def grams(text, n=13):
    toks = text.lower().split()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


held = set()
for split in ("val", "test"):
    for ex in splits[split]:
        held |= grams(ex["question"]) | grams(clean_solution(ex["answer"]))
hits = [i for i, ex in enumerate(train) if (grams(ex["question"]) | grams(clean_solution(ex["answer"]))) & held]
kept = [i for i in range(len(train)) if i not in excluded]
print(f"  registered train rows: {len(train)}; excluded by overlap filter: {len(excluded)}; kept: {len(kept)}")
print(f"  rows sharing a 13-word sequence with val/test (question or cleaned solution): {len(hits)} -> "
      f"{sorted(hits) == sorted(excluded) and 'exactly the excluded rows' or 'DIFFERS from excluded: ' + str(sorted(set(hits) ^ excluded))}")
print(f"  overlap remaining in the kept rows: {len(set(hits) - excluded)}")
