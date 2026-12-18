"""GSM8K loading, the fixed train/val split, target cleaning and masked tokenization (S1.1-S1.4).

CLI:
    python -m adaptai.data make-split    # S1.2: write (or verify) data/splits/gsm8k_seed42.json
    python -m adaptai.data token-stats   # S1.4: token-length distribution, asserts max <= 512
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from adaptai.answer import format_number, gold_answer
from adaptai.config import REPO_ROOT, load_base_config, results_root
from adaptai.prompts import END_OF_TURN, render_prompt

IGNORE_INDEX = -100
_CALCULATOR = re.compile(r"<<[^>]*>>")
SPLIT_METHOD = (
    "numpy.random.default_rng(seed).permutation(n_train_total); val = first n_val indices, "
    "train = the rest (identical to datasets.Dataset.train_test_split(test_size=n_val, seed=seed))"
)


# ----------------------------------------------------------------------------- loading
def load_gsm8k(cfg: dict[str, Any] | None = None):
    from datasets import load_dataset

    g = (cfg or load_base_config())["gsm8k"]
    return load_dataset(g["id"], g["subset"], revision=g["revision"])


def make_split_indices(n_total: int, n_val: int, seed: int) -> tuple[list[int], list[int]]:
    """Return (train_indices, val_indices) in permutation order."""
    perm = np.random.default_rng(seed).permutation(n_total)
    return perm[n_val:].tolist(), perm[:n_val].tolist()


def _questions_sha256(questions: list[str]) -> str:
    h = hashlib.sha256()
    for q in questions:
        h.update(q.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def split_path(cfg: dict[str, Any] | None = None) -> Path:
    return REPO_ROOT / (cfg or load_base_config())["gsm8k"]["split_file"]


def build_split_manifest(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_base_config()
    g = cfg["gsm8k"]
    ds = load_gsm8k(cfg)
    n_total = len(ds["train"])
    assert n_total == g["train_size"] + g["val_size"], n_total
    assert len(ds["test"]) == g["test_size"], len(ds["test"])
    train_idx, val_idx = make_split_indices(n_total, g["val_size"], g["split_seed"])
    questions = ds["train"]["question"]
    return {
        "dataset": g["id"],
        "subset": g["subset"],
        "revision": g["revision"],
        "split_seed": g["split_seed"],
        "method": SPLIT_METHOD,
        "sizes": {"train": len(train_idx), "val": len(val_idx), "test": len(ds["test"])},
        "questions_sha256": {
            "train": _questions_sha256([questions[i] for i in train_idx]),
            "val": _questions_sha256([questions[i] for i in val_idx]),
            "test": _questions_sha256(ds["test"]["question"]),
        },
        "train_indices": train_idx,
        "val_indices": val_idx,
    }


def load_split_manifest(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    return json.loads(split_path(cfg).read_text())


def get_splits(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """{"train", "val", "test"} GSM8K datasets, verified against the saved manifest hashes."""
    cfg = cfg or load_base_config()
    manifest = load_split_manifest(cfg)
    if manifest["revision"] != cfg["gsm8k"]["revision"]:
        raise ValueError("Split manifest was built from a different GSM8K revision.")
    ds = load_gsm8k(cfg)
    splits = {
        "train": ds["train"].select(manifest["train_indices"]),
        "val": ds["train"].select(manifest["val_indices"]),
        "test": ds["test"],
    }
    for name, split in splits.items():
        if _questions_sha256(split["question"]) != manifest["questions_sha256"][name]:
            raise ValueError(f"GSM8K {name} questions do not match the registered split.")
    return splits


# ----------------------------------------------------------------------------- targets
def clean_solution(answer: str) -> str:
    """Training target: GSM8K solution without <<calculator>> annotations, ending in '#### N'."""
    body, sep, _ = answer.rpartition("####")
    if not sep:
        raise ValueError(f"GSM8K answer has no '####': {answer[-80:]!r}")
    body = _CALCULATOR.sub("", body).rstrip()
    return f"{body}\n#### {format_number(gold_answer(answer))}"


# ----------------------------------------------------------------------------- tokenization
def end_of_turn_token(cfg: dict[str, Any] | None = None) -> str:
    """Token that ends every training target: <|im_end|> by default; a variant may override it (fallback_a2)."""
    return (cfg or load_base_config()).get("end_of_turn") or END_OF_TURN


def end_of_turn_id(tokenizer, cfg: dict[str, Any] | None = None) -> int:
    cfg = cfg or load_base_config()
    token = end_of_turn_token(cfg)
    if cfg.get("prompt_format") == "plain":
        from adaptai.scoring import native_eos_id

        if token != tokenizer.eos_token:
            raise ValueError(f"Expected native EOS {token!r}, got {tokenizer.eos_token!r}")
        return native_eos_id(tokenizer)
    token_id = tokenizer.convert_tokens_to_ids(token)
    if token_id is None or token_id == tokenizer.unk_token_id:
        raise ValueError(f"Tokenizer has no {token} token.")
    return token_id


def tokenize_example(tokenizer, question: str, answer: str, max_length: int,
                     cfg: dict[str, Any] | None = None) -> dict[str, list[int]]:
    """input_ids = prompt + target + end-of-turn token; labels mask the prompt with -100."""
    cfg = cfg or load_base_config()
    fmt = cfg.get("prompt_format", "chat")
    prompt = render_prompt(tokenizer, question, fmt)
    solution = clean_solution(answer)
    target = " " + solution.lstrip() if fmt == "plain" else solution
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
    if fmt == "plain" and prompt_ids + target_ids != tokenizer(prompt + target, add_special_tokens=False)["input_ids"]:
        raise ValueError("Plain prompt and target tokenize differently across the Answer: boundary.")
    target_ids.append(end_of_turn_id(tokenizer, cfg))
    input_ids = prompt_ids + target_ids
    if len(input_ids) > max_length:
        raise ValueError(f"Example has {len(input_ids)} tokens > max_length={max_length}.")
    return {"input_ids": input_ids, "labels": [IGNORE_INDEX] * len(prompt_ids) + target_ids}


def tokenize_split(tokenizer, split, max_length: int, cfg: dict[str, Any] | None = None):
    from datasets import Dataset

    cfg = cfg or load_base_config()
    rows = [tokenize_example(tokenizer, ex["question"], ex["answer"], max_length, cfg) for ex in split]
    return Dataset.from_list(rows)


@dataclass
class CausalLMCollator:
    """Right-pads a batch. `pad_to_length` fixes every sequence's length (S7.1 benchmark)."""

    pad_token_id: int
    pad_to_length: int | None = None

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        longest = max(len(f["input_ids"]) for f in features)
        length = self.pad_to_length or longest
        if longest > length:
            raise ValueError(f"Sequence of {longest} tokens exceeds pad_to_length={length}.")
        input_ids, labels, attention = [], [], []
        for f in features:
            pad = length - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            labels.append(f["labels"] + [IGNORE_INDEX] * pad)
            attention.append([1] * len(f["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def load_tokenizer(cfg: dict[str, Any] | None = None):
    from adaptai.scoring import load_tokenizer as load_model_tokenizer

    m = (cfg or load_base_config())["model"]
    tokenizer = load_model_tokenizer(m["id"], m["revision"])
    tokenizer.padding_side = "right"
    return tokenizer


# ----------------------------------------------------------------------------- CLI
def _cmd_make_split(force: bool) -> int:
    path = split_path()
    manifest = build_split_manifest()
    if path.exists() and not force:
        existing = json.loads(path.read_text())
        if existing != manifest:
            print(f"ERROR: {path} differs from a fresh rebuild. Use --force only if this is intended.")
            return 1
        print(f"OK: {path} matches a fresh rebuild.")
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"Wrote {path}: {manifest['sizes']}")
    return 0


def _cmd_token_stats() -> int:
    cfg = load_base_config()
    max_length = cfg["training"]["max_sequence_length"]
    tokenizer = load_tokenizer(cfg)
    splits = get_splits(cfg)
    if "gsm8k_filter" in cfg:
        from adaptai.metamath import filtered_gsm8k

        splits["train"] = filtered_gsm8k(cfg, splits)
    stats: dict[str, Any] = {"max_sequence_length": max_length}
    for name in ("train", "val"):
        lengths, target_lengths = [], []
        for ex in splits[name]:
            row = tokenize_example(tokenizer, ex["question"], ex["answer"], max_length=10**9, cfg=cfg)
            lengths.append(len(row["input_ids"]))
            target_lengths.append(sum(label != IGNORE_INDEX for label in row["labels"]))
        arr = np.array(lengths)
        stats[name] = {
            "n": int(arr.size),
            "max": int(arr.max()),
            "mean": round(float(arr.mean()), 1),
            "p50": int(np.percentile(arr, 50)),
            "p95": int(np.percentile(arr, 95)),
            "p99": int(np.percentile(arr, 99)),
            "over_max_length": int((arr > max_length).sum()),
            "target_tokens_total": int(sum(target_lengths)),
        }
    out = (results_root() if cfg["variant"] else split_path(cfg).parent) / "token_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    truncated = stats["train"]["over_max_length"] + stats["val"]["over_max_length"]
    if truncated:
        print(f"ERROR: {truncated} examples exceed max_sequence_length={max_length}.")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m adaptai.data")
    sub = parser.add_subparsers(dest="command", required=True)
    split = sub.add_parser("make-split", help="S1.2: write or verify the registered GSM8K split")
    split.add_argument("--force", action="store_true", help="overwrite an existing, different manifest")
    sub.add_parser("token-stats", help="S1.4: token lengths under the registered prompt")
    args = parser.parse_args(argv)
    if args.command == "make-split":
        return _cmd_make_split(args.force)
    return _cmd_token_stats()


if __name__ == "__main__":
    sys.exit(main())
