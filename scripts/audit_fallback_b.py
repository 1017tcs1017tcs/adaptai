"""Check the actual fallback B mixture against each held-out split before training."""
import json

from adaptai.config import REPO_ROOT, load_base_config, results_root
from adaptai.data import clean_solution, get_splits, load_tokenizer
from adaptai.metamath import load_training_mixture, source_rows
from adaptai.prompts import render_prompt
from adaptai.runinfo import write_json


def windows(text):
    words = text.lower().split()
    for start in range(len(words) - 12):
        yield " ".join(words[start:start + 13])


def canonical(text):
    return " ".join(text.casefold().split())


def main():
    cfg = load_base_config()
    spec = cfg["metamath"]
    manifest = json.loads((REPO_ROOT / spec["manifest"]).read_text())
    splits = get_splits(cfg)
    mixture = load_training_mixture(cfg, splits)
    source = source_rows(spec)
    extras = [source[i] for i in manifest["source_positions"]]
    kept = {canonical(r["question"]) for r in mixture.select(range(manifest["n_original"]))}
    omitted = set(manifest["excluded_train_positions"])
    originals = [r for i, r in enumerate(splits["train"]) if i not in omitted]
    assert originals == list(mixture.select(range(manifest["n_original"])))
    assert all(x["type"].startswith("GSM_") and canonical(x["original_question"]) in kept for x in extras)
    assert list(mixture["question"])[manifest["n_original"]:] == [x["query"].strip() for x in extras]
    assert len(extras) == spec["sample_size"] and len(mixture) == manifest["n_original"] + len(extras)

    report = {"original_rows": manifest["n_original"], "added_rows": len(extras), "training_rows": len(mixture),
              "distinct_augmentation_parents": len({canonical(x["original_question"]) for x in extras}),
              "training_sha256": manifest["training_sha256"], "heldout": {}}
    for name in ("val", "test"):
        qs = {canonical(q) for q in splits[name]["question"]}
        reference = set()
        for row in splits[name]:
            for answer in (row["answer"], clean_solution(row["answer"])):
                reference.update(windows(row["question"] + " " + answer))
        matches = {"exact_training_questions": 0, "heldout_parents": 0, "overlapping_training_rows": 0}
        for i, row in enumerate(mixture):
            question = row["question"]
            texts = {question + " " + row["answer"], question + " " + clean_solution(row["answer"])}
            matches["exact_training_questions"] += canonical(question) in qs
            if i >= manifest["n_original"]:
                x = extras[i - manifest["n_original"]]
                matches["heldout_parents"] += canonical(x["original_question"]) in qs
                texts.update((x["original_question"], question + " " + x["response"]))
            matches["overlapping_training_rows"] += any(w in reference for t in texts for w in windows(t))
        if any(matches.values()):
            raise ValueError(f"Overlap with {name}: {matches}")
        report["heldout"][name] = {"questions": len(qs), **matches}

    tokenizer = load_tokenizer(cfg)
    max_observed = 0
    for batch in mixture.iter(batch_size=256):
        prompts = [render_prompt(tokenizer, q) for q in batch["question"]]
        targets = [clean_solution(a) for a in batch["answer"]]
        prompt_ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
        target_ids = tokenizer(targets, add_special_tokens=False)["input_ids"]
        max_observed = max(max_observed, max(len(p) + len(t) + 1 for p, t in zip(prompt_ids, target_ids)))
    if max_observed > cfg["training"]["max_sequence_length"]:
        raise ValueError(f"Training example exceeds the token budget: {max_observed}")
    report["max_training_tokens_including_terminator"] = max_observed
    write_json(results_root() / "data_audit.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
