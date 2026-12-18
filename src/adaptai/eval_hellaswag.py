"""S2.4: HellaSwag validation accuracy (all 10,042 items, HF log-prob scoring).

Preprocessing follows lm-evaluation-harness. Each ending is scored given the context, raw text
(no chat template). Primary score (proposal): mean per-token log-probability of the ending.
Also recorded: summed log-prob (harness `acc`) and log-prob / ending characters (harness `acc_norm`).

    python -m adaptai.eval_hellaswag --model base --out results/base_bf16/eval/hellaswag --baseline
    python -m adaptai.eval_hellaswag --model base --nf4 --adapter models/<run_id>/adapter --out results/<run_id>/eval/hellaswag
        (S3.5 fallback, plan §6: QLoRA as trained = NF4 base + unmerged adapter; --nf4 alone = the NF4 base)
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path
from typing import Any

from adaptai.config import load_base_config
from adaptai.runinfo import assert_final_eval_allowed, run_metadata, write_json, write_jsonl
from adaptai import scoring
from adaptai.scoring import (add_model_form_args, check_model_form_args, continuation_logprobs, dtype_name,
                              load_tokenizer, model_form, pick_device, resolve_model)


def preprocess(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def build_item(example: dict[str, Any]) -> tuple[str, list[str], int]:
    context = example["ctx_a"] + " " + example["ctx_b"].capitalize()
    query = preprocess(example["activity_label"] + ": " + context)
    endings = [preprocess(e) for e in example["endings"]]
    return query, endings, int(example["label"])


def argmax(values: list[float]) -> int:
    return max(range(len(values)), key=lambda k: values[k])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m adaptai.eval_hellaswag")
    p.add_argument("--model", required=True, help="'base', a local model dir, or a hub id")
    p.add_argument("--revision", default=None)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--baseline", action="store_true", help="untuned base model (exempt from the S5.3 guard)")
    p.add_argument("--limit", type=int, default=None, help="smoke tests only")
    p.add_argument("--device", default=None)
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--max-batch", type=int, default=64)
    add_model_form_args(p)
    args = p.parse_args(argv)
    check_model_form_args(p, args)

    if args.limit is None:
        assert_final_eval_allowed(args.baseline)
    from datasets import load_dataset

    hs = load_base_config()["hellaswag"]
    ds = load_dataset(hs["id"], split=hs["split"], revision=hs["revision"])
    if args.limit is None and len(ds) != hs["size"]:
        raise ValueError(f"Expected {hs['size']} HellaSwag items, got {len(ds)}.")
    if args.limit is not None:
        ds = ds.select(range(args.limit))

    model_ref, revision = resolve_model(args.model, args.revision)
    device = pick_device(args.device)
    tokenizer = load_tokenizer(model_ref, revision)
    lm = scoring.load_eval_model(model_ref, revision, device, nf4=args.nf4, adapter=args.adapter)

    start = time.time()
    items, contexts, continuations = [], [], []
    for index, example in enumerate(ds):
        query, endings, gold = build_item(example)
        ctx_ids = tokenizer(query, add_special_tokens=False)["input_ids"]
        items.append({"index": index, "gold": gold, "ending_chars": [len(e) for e in endings]})
        for ending in endings:
            contexts.append(ctx_ids)
            continuations.append(tokenizer(" " + ending, add_special_tokens=False)["input_ids"])

    token_lps = continuation_logprobs(
        lm, contexts, continuations, tokenizer.pad_token_id, args.max_tokens, args.max_batch
    )
    rows = []
    for j, item in enumerate(items):
        lps = token_lps[4 * j : 4 * j + 4]
        mean = [sum(t) / len(t) for t in lps]
        total = [sum(t) for t in lps]
        per_char = [s / c for s, c in zip(total, item["ending_chars"])]
        pred = argmax(mean)
        rows.append({
            "index": item["index"], "gold": item["gold"], "pred": pred, "correct": pred == item["gold"],
            "correct_sum": argmax(total) == item["gold"], "correct_char_norm": argmax(per_char) == item["gold"],
            "mean_token_logprob": mean, "sum_logprob": total,
        })

    n = len(rows)
    metrics = {
        "task": "hellaswag",
        "model": model_ref,
        "revision": revision,
        "baseline": args.baseline,
        **model_form(args.nf4, args.adapter, dtype_name(device)),
        "n": n,
        "accuracy": sum(r["correct"] for r in rows) / n,  # primary: mean per-token log-prob
        "accuracy_sum": sum(r["correct_sum"] for r in rows) / n,  # = harness acc
        "accuracy_char_norm": sum(r["correct_char_norm"] for r in rows) / n,  # = harness acc_norm
        "wall_time_s": round(time.time() - start, 1),
        "meta": run_metadata(device=device, limit=args.limit),
    }
    write_jsonl(args.out / "predictions.jsonl", rows)
    write_json(args.out / "metrics.json", metrics)
    print(f"HellaSwag: {metrics['accuracy']:.4f} (n={n}); harness acc={metrics['accuracy_sum']:.4f}, "
          f"acc_norm={metrics['accuracy_char_norm']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
