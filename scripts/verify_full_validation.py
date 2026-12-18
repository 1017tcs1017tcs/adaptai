"""Re-score raw validation responses against pinned GSM8K references and pair them with baseline."""
import argparse
import json

from adaptai.answer import extract_flexible, extract_strict, gold_answer, is_correct
from adaptai.config import REPO_ROOT, load_base_config, results_root
from adaptai.data import get_splits
from adaptai.runinfo import write_json


def recount(directory, references):
    metrics = json.loads((directory / "metrics.json").read_text())
    rows = [json.loads(line) for line in (directory / "predictions.jsonl").read_text().splitlines()]
    assert metrics["task"] == "gsm8k_val" and metrics["engine"] == "vllm" and metrics["decoding"] == "greedy"
    assert metrics["max_new_tokens"] == 512 and metrics["meta"]["limit"] is None
    assert metrics.get("prompt_format", "zero_shot_chat") == "zero_shot_chat"
    assert len(rows) == len(references) == metrics["n"] == 500
    correct, strict = [], []
    for i, (row, ref) in enumerate(zip(rows, references)):
        gold = gold_answer(ref["answer"])
        assert row["index"] == i and row["question"] == ref["question"] and row["gold"] == gold
        flexible = is_correct(extract_flexible(row["response"]), gold)
        marked = is_correct(extract_strict(row["response"]), gold)
        assert flexible == row["correct_flexible"] and marked == row["correct_strict"]
        correct.append(flexible)
        strict.append(marked)
    assert metrics["accuracy_flexible"] == sum(correct) / len(rows)
    assert metrics["accuracy_strict"] == sum(strict) / len(rows)
    return correct, sum(row["truncated"] for row in rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?")
    run = parser.parse_args().run
    cfg = load_base_config()
    references = get_splits(cfg)["val"]
    baseline, _ = recount(REPO_ROOT / "results/base_bf16/eval/gsm8k_val", references)
    if sum(baseline) != 422:
        raise ValueError("Untuned baseline differs from the recorded 422/500.")
    if not run:
        print("Verified baseline: 422/500.")
        return
    directory = results_root() / run
    train = json.loads((directory / "train_log.json").read_text())
    assert train["method"] == "full" and train["seed"] == cfg["training"]["search_seed"] and not train["smoke"]
    assert train["model"] == cfg["model"]["id"] and train["revision"] == cfg["model"]["revision"]
    assert train["n_train"] == cfg["gsm8k_filter"]["size"] and train["n_val"] == 500
    assert train["effective_batch"] == 32 and train["optimizer_steps"] == 654 and train["variant"] == cfg["variant"]
    tuned, truncated = recount(directory / "eval/gsm8k_val", references)
    gains = sum(b and not a for a, b in zip(baseline, tuned))
    losses = sum(a and not b for a, b in zip(baseline, tuned))
    report = {"run": run, "lr": train["lr"], "questions": len(tuned), "baseline_correct": sum(baseline),
              "tuned_correct": sum(tuned), "gained": gains, "lost": losses,
              "delta_pp": round(100 * (gains - losses) / len(tuned), 2), "truncated": truncated,
              "validation_loss": train["val_loss"]}
    write_json(directory / "validation_check.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
