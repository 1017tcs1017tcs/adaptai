"""Check fine-tuning data against the evaluation items on CPU (S8.3).

ADAPTAI_VARIANT=smollm2_1p7b PYTHONPATH=src python -m adaptai.contamination
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from adaptai.config import REPO_ROOT, load_base_config, load_yaml, results_root
from adaptai.data import clean_solution, get_splits
from adaptai.metamath import digest, filtered_gsm8k, grams, normalized
from adaptai.runinfo import write_json


def bigrams(text):
    words = re.findall(r"\w+", text.lower())
    return set(zip(words, words[1:]))


def gsm_texts(row):
    return {row["question"] + " " + a for a in (row["answer"], clean_solution(row["answer"]))}


class TrainingIndex:
    def __init__(self, rows):
        self.phrases = defaultdict(list)
        self.questions = defaultdict(list)
        self.pairs = defaultdict(list)
        self.sizes = []
        for i, row in enumerate(rows):
            self.questions[normalized(row["question"])].append(i)
            pairs = bigrams(row["question"])
            self.sizes.append(len(pairs))
            for pair in pairs:
                self.pairs[pair].append(i)
            for phrase in {g for text in gsm_texts(row) for g in grams(text)}:
                self.phrases[phrase].append(i)

    def matches(self, texts, question=None):
        hits = {i for text in texts for g in grams(text) for i in self.phrases.get(g, ())}
        found = {"shared_13gram": hits}
        if question is not None:
            exact = set(self.questions.get(normalized(question), ()))
            pairs = bigrams(question)
            counts = Counter(i for pair in pairs for i in self.pairs.get(pair, ()))
            near = {i for i, common in counts.items()
                    if common / (len(pairs) + self.sizes[i] - common) >= 0.8}
            found.update(exact_question=exact, near_question=near - exact)
        return found


def scan(index, rows, excluded, kind):
    from adaptai.eval_hellaswag import build_item

    flagged, removed = [], []
    for j, row in enumerate(rows):
        if kind == "gsm8k":
            hits = index.matches(gsm_texts(row), row["question"])
        elif kind == "mmlu":
            hits = index.matches([row["question"] + " " + c for c in row["choices"]])
        elif kind == "hellaswag":
            query, endings, _ = build_item(row)
            hits = index.matches([query + " " + e for e in endings])
        else:
            raise ValueError(kind)
        for target, was_excluded in ((flagged, False), (removed, True)):
            matches = {k: sorted(i for i in ids if (i in excluded) == was_excluded) for k, ids in hits.items()}
            if any(matches.values()):
                target.append({"index": j, **{k: v for k, v in matches.items() if v}})
    return {"n": len(rows), "flagged": flagged, "matches_to_excluded_rows": removed}


def main():
    from datasets import load_dataset

    cfg = load_base_config()
    if "gsm8k_filter" not in cfg:
        raise ValueError("Select the filtered training set with ADAPTAI_VARIANT=smollm2_1p7b")
    splits = get_splits(cfg)
    train = filtered_gsm8k(cfg, splits)
    manifest = json.loads((REPO_ROOT / cfg["gsm8k_filter"]["manifest"]).read_text())
    excluded = set(manifest["excluded_train_positions"])
    index = TrainingIndex(splits["train"])
    checks = {f"gsm8k_{split}": scan(index, splits[split], excluded, "gsm8k") for split in ("val", "test")}
    m, h = cfg["mmlu"], cfg["hellaswag"]
    groups = load_yaml(Path(m["subjects_file"]).name)
    for subjects in groups.values():
        for subject in subjects:
            rows = load_dataset(m["id"], subject, split="test", revision=m["revision"])
            checks[subject] = scan(index, rows, excluded, "mmlu")
    rows = load_dataset(h["id"], split=h["split"], revision=h["revision"])
    checks["hellaswag"] = scan(index, rows, excluded, "hellaswag")
    counts = {k: sum(checks[s]["n"] for s in subjects) for k, subjects in groups.items()}
    if counts != {"math": 1064, "non_math": 2676} or len(rows) != h["size"]:
        raise ValueError("Unexpected evaluation split sizes")
    report = {
        "variant": cfg["variant"], "training_rows": len(train), "training_sha256": digest(train),
        "excluded_train_positions": sorted(excluded), "positions": "zero-based in original train split",
        "eval_items": "test question plus each MMLU choice, preprocessed HellaSwag context plus each ending",
        "revisions": {k: cfg[k]["revision"] for k in ("gsm8k", "mmlu", "hellaswag")},
        "shared_13gram": "13 consecutive lowercase whitespace-separated words, raw and cleaned GSM8K answers",
        "near_question": "GSM8K only, Jaccard >= 0.80 on lowercase word bigram sets, excluding exact matches",
        "checks": checks,
    }
    write_json(results_root() / "contamination" / "overlap.json", report)
    for name, check in checks.items():
        print(f"{name}: {len(check['flagged'])}/{check['n']} flagged")


if __name__ == "__main__":
    main()
