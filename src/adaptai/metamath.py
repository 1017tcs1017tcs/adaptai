"""Prepare the S4.3 fallback B training manifest and reproduce its verified mixture.

    ADAPTAI_VARIANT=fallback_b PYTHONPATH=src python -m adaptai.metamath
"""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from adaptai.config import REPO_ROOT, load_base_config
from adaptai.data import clean_solution, get_splits, load_tokenizer
from adaptai.prompts import render_prompt

NUMBER = r"-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
FINAL = re.compile(rf"####\s*({NUMBER})\s*(?:\n\s*The answer is:\s*({NUMBER})\s*\.?)?\s*$", re.I)


def normalized(text):
    return " ".join(text.lower().split())


def grams(text):
    words = text.lower().split()
    return zip(*(words[offset:] for offset in range(13)))


def heldout_index(splits):
    index = set()
    for name in ("val", "test"):
        for row in splits[name]:
            for answer in (row["answer"], clean_solution(row["answer"])):
                index.update(grams(row["question"] + " " + answer))
    return index


def overlaps(question, raw_answer, target, index):
    for answer in (raw_answer, target):
        if any(g in index for g in grams(question + " " + answer)):
            return True
    return False


def training_row(item):
    response = item["response"].strip()
    match = FINAL.search(response)
    if not match or (match[2] and float(match[1].replace(",", "")) != float(match[2].replace(",", ""))):
        return None
    # Preserve the worked solution, remove the duplicate answer trailer, use the registered final line.
    answer = clean_solution(response[:match.start()].rstrip() + "\n#### " + match[1])
    return {"question": item["query"].strip(), "answer": answer}


def source_rows(spec):
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(spec["id"], spec["filename"], revision=spec["revision"], repo_type="dataset"))
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError("MetaMathQA source checksum differs from the pinned file.")
        handle.seek(0)
        return json.load(handle)


def digest(rows):
    h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps([row["question"], row["answer"]], ensure_ascii=False).encode() + b"\n")
    return h.hexdigest()


def filtered_gsm8k(cfg, splits):
    spec = cfg["gsm8k_filter"]
    manifest = json.loads((REPO_ROOT / spec["manifest"]).read_text())
    excluded = set(manifest["excluded_train_positions"])
    train = splits["train"]
    retained = train.select([i for i in range(len(train)) if i not in excluded])
    if len(retained) != spec["size"] or digest(retained) != spec["training_sha256"]:
        raise ValueError("Filtered GSM8K training rows differ from the approved split.")
    return retained


def prepare(cfg, splits):
    spec = cfg["metamath"]
    source = source_rows(spec)
    tokenizer = load_tokenizer(cfg)
    index = heldout_index(splits)
    held_questions = {normalized(q) for split in ("val", "test") for q in splits[split]["question"]}
    excluded, original = [], []
    for i, row in enumerate(splits["train"]):
        if normalized(row["question"]) in held_questions or overlaps(row["question"], row["answer"], clean_solution(row["answer"]), index):
            excluded.append(i)
        else:
            original.append(row)
    parents = {normalized(row["question"]) for row in original}
    seen = {(normalized(row["question"]), normalized(clean_solution(row["answer"]))) for row in original}
    chosen, additions = [], []
    rejected, types = Counter(), Counter()
    candidates = [i for i, item in enumerate(source) if item["type"].startswith("GSM_")]
    for i in np.random.default_rng(spec["sample_seed"]).permutation(candidates).tolist():
        item = source[i]
        if normalized(item["original_question"]) not in parents:
            rejected["parent_outside_retained_train"] += 1
            continue
        row = training_row(item)
        if row is None:
            rejected["unusable_final_number"] += 1
            continue
        if normalized(row["question"]) in held_questions or overlaps(row["question"], item["response"], row["answer"], index):
            rejected["heldout_text_overlap"] += 1
            continue
        key = normalized(row["question"]), normalized(row["answer"])
        if key in seen:
            rejected["duplicate_question_solution"] += 1
            continue
        prompt = render_prompt(tokenizer, row["question"])
        length = len(tokenizer.encode(prompt, add_special_tokens=False)) + len(tokenizer.encode(row["answer"], add_special_tokens=False)) + 1
        if length > cfg["training"]["max_sequence_length"]:
            rejected["over_token_limit"] += 1
            continue
        seen.add(key)
        chosen.append(i)
        additions.append(row)
        types[item["type"]] += 1
        if len(chosen) == spec["sample_size"]:
            break
    if len(chosen) != spec["sample_size"]:
        raise ValueError("Insufficient eligible MetaMathQA rows.")
    return {"source_revision": spec["revision"], "source_sha256": spec["sha256"], "sample_seed": spec["sample_seed"],
            "excluded_train_positions": excluded, "source_positions": chosen, "n_original": len(original),
            "n_added": len(chosen), "gsm_candidates": len(candidates), "rejected_before_sample_filled": dict(rejected),
            "selected_types": dict(types), "training_sha256": digest(original + additions)}


def load_training_mixture(cfg, splits):
    from datasets import Dataset

    spec = cfg["metamath"]
    manifest = json.loads((REPO_ROOT / spec["manifest"]).read_text())
    positions = manifest["source_positions"]
    if (manifest["source_sha256"] != spec["sha256"] or manifest["source_revision"] != spec["revision"]
            or len(positions) != len(set(positions)) or len(positions) != spec["sample_size"]):
        raise ValueError("Fallback B source or sample size differs from the frozen manifest.")
    source = source_rows(spec)
    excluded = set(manifest["excluded_train_positions"])
    rows = [row for i, row in enumerate(splits["train"]) if i not in excluded]
    rows.extend(training_row(source[i]) for i in positions)
    if digest(rows) != manifest["training_sha256"]:
        raise ValueError("Fallback B training rows differ from the audited mixture.")
    return Dataset.from_list(rows)


if __name__ == "__main__":
    cfg = load_base_config()
    manifest = prepare(cfg, get_splits(cfg))
    path = REPO_ROOT / cfg["metamath"]["manifest"]
    path.write_text(json.dumps(manifest, indent=1) + "\n")
    print({k: v for k, v in manifest.items() if k != "source_positions"})
