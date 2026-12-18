"""Check the approved GSM8K-only rows against both held-out splits before training."""
import json

from adaptai.config import load_base_config, results_root
from adaptai.data import clean_solution, get_splits
from adaptai.metamath import digest, filtered_gsm8k
from adaptai.runinfo import write_json
from audit_fallback_b import canonical, windows


def main():
    cfg = load_base_config()
    splits = get_splits(cfg)
    train = filtered_gsm8k(cfg, splits)
    report = {"training_rows": len(train), "excluded_rows": len(splits["train"]) - len(train),
              "training_sha256": digest(train), "heldout": {}}
    for name in ("val", "test"):
        heldout = splits[name]
        qs = {canonical(q) for q in heldout["question"]}
        reference = {w for row in heldout for answer in (row["answer"], clean_solution(row["answer"]))
                     for w in windows(row["question"] + " " + answer)}
        exact = sum(canonical(q) in qs for q in train["question"])
        overlap = sum(any(w in reference for answer in (row["answer"], clean_solution(row["answer"]))
                          for w in windows(row["question"] + " " + answer)) for row in train)
        if exact or overlap:
            raise ValueError(f"{name} overlaps: {exact} exact questions, {overlap} training rows with a shared phrase")
        report["heldout"][name] = {"questions": len(heldout), "exact_training_questions": exact,
                                   "overlapping_training_rows": overlap}
    write_json(results_root() / "data_audit.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
