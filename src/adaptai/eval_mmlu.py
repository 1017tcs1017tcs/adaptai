"""S2.3: 5-shot MMLU accuracy on the pre-registered subjects (HF log-prob scoring).

Hendrycks format, raw text (no chat template). The prediction is the argmax of the next-token
log-probabilities of " A", " B", " C", " D" after the final "Answer:".

    python -m adaptai.eval_mmlu --model base --out results/base_bf16/eval/mmlu --baseline
    python -m adaptai.eval_mmlu --model base --nf4 --adapter models/<run_id>/adapter --out results/<run_id>/eval/mmlu
        (S3.5 fallback, plan §6: QLoRA as trained = NF4 base + unmerged adapter; --nf4 alone = the NF4 base)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from adaptai.config import REPO_ROOT, load_base_config, load_yaml
from adaptai.runinfo import assert_final_eval_allowed, run_metadata, write_json, write_jsonl
from adaptai import scoring
from adaptai.scoring import (add_model_form_args, check_model_form_args, dtype_name, load_tokenizer,
                              model_form, next_token_logprobs, pick_device, resolve_model)

LETTERS = "ABCD"


def format_subject(subject: str) -> str:
    return subject.replace("_", " ")


def format_question(question: str, choices: list[str], answer: int | None = None) -> str:
    text = question.strip() + "\n"
    text += "".join(f"{letter}. {choice}\n" for letter, choice in zip(LETTERS, choices))
    text += "Answer:"
    if answer is not None:
        text += f" {LETTERS[answer]}\n\n"
    return text


def build_prompt(subject: str, shots: list[dict[str, Any]], question: dict[str, Any]) -> str:
    header = f"The following are multiple choice questions (with answers) about {format_subject(subject)}.\n\n"
    examples = "".join(format_question(s["question"], s["choices"], s["answer"]) for s in shots)
    return header + examples + format_question(question["question"], question["choices"])


def fitting_shot_count(tokenizer, subject, shots, question, context: int) -> int:
    for k in range(len(shots), -1, -1):
        prompt = build_prompt(subject, shots[:k], question)
        if len(tokenizer(prompt, add_special_tokens=False, verbose=False)["input_ids"]) <= context:
            return k
    raise ValueError(f"MMLU {subject}: the question alone exceeds {context} tokens.")


def manifest_protocol(cfg):
    return {"model": cfg["model"], "dataset": cfg["mmlu"]["id"], "revision": cfg["mmlu"]["revision"],
            "num_shots": cfg["mmlu"]["num_shots"]}


def load_shot_counts(cfg):
    path = cfg["mmlu"].get("shot_manifest")
    if path is None:
        return None
    manifest = json.loads((REPO_ROOT / path).read_text())
    if manifest["protocol"] != manifest_protocol(cfg):
        raise ValueError(f"Frozen MMLU shot manifest {path} does not match the selected protocol.")
    return manifest["shots_by_subject"]


def answer_token_ids(tokenizer) -> list[int]:
    ids = []
    for letter in LETTERS:
        tokens = tokenizer(f" {letter}", add_special_tokens=False)["input_ids"]
        if len(tokens) != 1:
            raise ValueError(f"' {letter}' is not a single token: {tokens}")
        ids.append(tokens[0])
    return ids


def summarize(rows: list[dict[str, Any]], groups: dict[str, list[str]]) -> dict[str, Any]:
    by_subject: dict[str, list[bool]] = {}
    for r in rows:
        by_subject.setdefault(r["subject"], []).append(r["correct"])
    subjects = {s: {"n": len(v), "accuracy": sum(v) / len(v)} for s, v in by_subject.items()}
    summary: dict[str, Any] = {"subjects": subjects, "groups": {}}
    for name, members in groups.items():
        present = [s for s in members if s in subjects]
        if not present:
            continue
        n = sum(subjects[s]["n"] for s in present)
        correct = sum(subjects[s]["accuracy"] * subjects[s]["n"] for s in present)
        summary["groups"][name] = {
            "n": n,
            "accuracy": correct / n,  # primary: pooled over questions
            "macro_accuracy": sum(subjects[s]["accuracy"] for s in present) / len(present),
            "subjects": present,
        }
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m adaptai.eval_mmlu")
    p.add_argument("--model", required=True, help="'base', a local model dir, or a hub id")
    p.add_argument("--revision", default=None)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--baseline", action="store_true", help="untuned base model (exempt from the S5.3 guard)")
    p.add_argument("--limit-per-subject", type=int, default=None, help="smoke tests only")
    p.add_argument("--device", default=None)
    p.add_argument("--max-tokens", type=int, default=16384, help="tokens per forward batch")
    p.add_argument("--max-batch", type=int, default=32)
    add_model_form_args(p)
    args = p.parse_args(argv)
    check_model_form_args(p, args)

    if args.limit_per_subject is None:
        assert_final_eval_allowed(args.baseline)
    from datasets import load_dataset

    cfg = load_base_config()
    mmlu = cfg["mmlu"]
    groups = load_yaml(Path(mmlu["subjects_file"]).name)
    model_ref, revision = resolve_model(args.model, args.revision)
    device = pick_device(args.device)
    tokenizer = load_tokenizer(model_ref, revision)
    candidates = answer_token_ids(tokenizer)
    lm = scoring.load_eval_model(model_ref, revision, device, nf4=args.nf4, adapter=args.adapter)

    shot_counts = load_shot_counts(cfg)
    start = time.time()
    items, sequences = [], []
    for subject in [s for members in groups.values() for s in members]:
        ds = load_dataset(mmlu["id"], subject, revision=mmlu["revision"])
        shots = list(ds["dev"])[: mmlu["num_shots"]]
        test = ds["test"] if args.limit_per_subject is None else ds["test"].select(range(args.limit_per_subject))
        counts = shot_counts[subject] if shot_counts is not None else None
        if counts is not None and len(counts) != len(ds["test"]):
            raise ValueError(f"Frozen shot manifest has the wrong number of {subject} items.")
        for index, question in enumerate(test):
            k = counts[index] if counts is not None else len(shots)
            if not isinstance(k, int) or not 0 <= k <= len(shots):
                raise ValueError(f"Invalid frozen shot count for {subject} item {index}: {k}")
            prompt = build_prompt(subject, shots[:k], question)
            sequences.append(tokenizer(prompt, add_special_tokens=False)["input_ids"])
            items.append({"subject": subject, "index": index, "num_shots": k, "gold": int(question["answer"])})

    logprobs = next_token_logprobs(
        lm, sequences, candidates, tokenizer.pad_token_id, args.max_tokens, args.max_batch
    )
    rows = []
    for item, lp, seq in zip(items, logprobs, sequences):
        pred = max(range(4), key=lambda k: lp[k])
        rows.append({**item, "pred": pred, "correct": pred == item["gold"], "logprobs": lp, "n_tokens": len(seq)})

    summary = summarize(rows, groups)
    metrics = {
        "task": "mmlu",
        "model": model_ref,
        "revision": revision,
        "baseline": args.baseline,
        **model_form(args.nf4, args.adapter, dtype_name(device)),
        "num_shots": mmlu["num_shots"], "shot_manifest": mmlu.get("shot_manifest"),
        "reduced_shot_items": sum(r["num_shots"] < mmlu["num_shots"] for r in rows),
        "n": len(rows),
        "max_prompt_tokens": max(r["n_tokens"] for r in rows),
        "wall_time_s": round(time.time() - start, 1),
        **summary,
        "meta": run_metadata(device=device, limit_per_subject=args.limit_per_subject),
    }
    write_jsonl(args.out / "predictions.jsonl", rows)
    write_json(args.out / "metrics.json", metrics)
    for name, g in summary["groups"].items():
        print(f"MMLU {name}: {g['accuracy']:.4f} (n={g['n']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
