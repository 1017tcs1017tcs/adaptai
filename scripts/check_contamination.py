"""Training-exposure probe for GSM8K questions (plan §8): Min-K% Prob (Shi et al., 2023).

A model assigns higher likelihood to text it was trained on. For each question we take the mean log-probability
of its lowest-scoring 20% of question tokens (raw text for Qwen, following the plain prefix for SmolLM).
We compare GSM8K train questions (our 500 val + 1,000 other train) against official test questions. AUC = P(train question scores higher
than test question); 0.5 means no difference.
    PYTHONPATH=src .venv-eval/bin/python scripts/check_contamination.py --model base --out results/contamination/instruct.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from adaptai.config import load_base_config, results_root
from adaptai.data import get_splits
from adaptai.prompts import plain_prompt
from adaptai.scoring import continuation_logprobs, load_causal_lm, load_tokenizer, pick_device, resolve_model


def min_k(lps, k=0.2):
    lps = sorted(lps)
    return float(np.mean(lps[: max(1, int(round(k * len(lps))))]))


def auc(a, b):
    """P(x > y) for x from a, y from b (ties count half), via ranks."""
    allv = np.concatenate([a, b])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):  # average ranks for ties
        idx = allv == v
        ranks[idx] = ranks[idx].mean()
    return float((ranks[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def auc_sorted(a, b_sorted):
    """Same AUC as auc() (Mann-Whitney U, ties count half), from a pre-sorted b; fast enough to bootstrap."""
    lt = np.searchsorted(b_sorted, a, "left")
    le = np.searchsorted(b_sorted, a, "right")
    return float((lt + 0.5 * (le - lt)).sum() / (len(a) * len(b_sorted)))


def auc_ci95(a, b, n_boot=1000, seed=2026):
    """Percentile bootstrap 95% CI, resampling each group independently (1,000 draws, RNG seed 2026)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    reps = [auc_sorted(a[rng.integers(0, len(a), len(a))], np.sort(b[rng.integers(0, len(b), len(b))]))
            for _ in range(n_boot)]
    return [float(x) for x in np.percentile(reps, [2.5, 97.5])]


p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--revision", default=None)
p.add_argument("--out", type=Path, default=None, help="default: contamination/min_k.json under the active results directory")
p.add_argument("--device", default=None)
p.add_argument("--limit", type=int, default=None, help="smoke test")
args = p.parse_args()

cfg = load_base_config()
out = args.out or results_root() / "contamination" / "min_k.json"
if cfg["variant"] and not out.resolve().is_relative_to(results_root().resolve()):
    p.error(f"--out must be under {results_root()} for the selected variant")
splits = get_splits(cfg)
rng = np.random.default_rng(2026)
other_train = rng.choice(len(splits["train"]), size=1000, replace=False)
groups = {
    "val (from GSM8K train)": list(splits["val"]["question"]),
    "other GSM8K train": [splits["train"][int(i)]["question"] for i in other_train],
    "GSM8K test": list(splits["test"]["question"]),
}
if args.limit:
    groups = {k: v[: args.limit] for k, v in groups.items()}
model_ref, revision = resolve_model(args.model, args.revision)
tok = load_tokenizer(model_ref, revision)
lm = load_causal_lm(model_ref, revision, pick_device(args.device))
scores = {}
for name, questions in groups.items():
    contexts, continuations = [], []
    for q in questions:
        question = q.strip()
        if cfg.get("prompt_format") == "plain":
            text = plain_prompt(question)
            encoded = tok(text, return_offsets_mapping=True, add_special_tokens=False)
            # Min-K covers only question tokens, conditioned on the same prefix as generation.
            end = len(text) - len("\nAnswer:")
            start = end - len(question)
            positions = [i for i, (a, b) in enumerate(encoded.offset_mapping) if b > start and a < end]
            ids = encoded.input_ids
            contexts.append(ids[:positions[0]])
            continuations.append(ids[positions[0]:positions[-1] + 1])
        else:
            ids = tok(question, add_special_tokens=False)["input_ids"]
            contexts.append(ids[:1])
            continuations.append(ids[1:])
    lps = continuation_logprobs(lm, contexts, continuations, tok.pad_token_id)
    scores[name] = {"min_k20": [min_k(t) for t in lps], "mean": [float(np.mean(t)) for t in lps]}
test = np.array(scores["GSM8K test"]["min_k20"])
result = {"model": model_ref, "revision": revision, "variant": cfg["variant"], "k": 0.2,
          "prompt_format": "plain" if cfg.get("prompt_format") == "plain" else "raw_question", "groups": {}}
for name, sc in scores.items():
    mk = np.array(sc["min_k20"])
    result["groups"][name] = {"n": len(mk), "min_k20_mean": float(mk.mean()), "token_logprob_mean": float(np.mean(sc["mean"])),
                              "question_weighted_ppl": float(np.exp(-np.mean(sc["mean"]))),
                              "auc_vs_test": None if name == "GSM8K test" else auc(mk, test),
                              "auc_vs_test_ci95": None if name == "GSM8K test" else auc_ci95(mk, test),
                              "per_question_min_k20": sc["min_k20"], "per_question_mean_logprob": sc["mean"]}
    if name != "GSM8K test":
        assert abs(auc_sorted(mk, np.sort(test)) - result["groups"][name]["auc_vs_test"]) < 1e-12
    g = result["groups"][name]
    print(f"{model_ref.split('/')[-1]:24s} {name:24s} n={g['n']:5d}  Min-20% logprob {g['min_k20_mean']:.3f}  "
          f"mean token logprob {g['token_logprob_mean']:.3f}  AUC vs test {g['auc_vs_test'] if g['auc_vs_test'] is None else round(g['auc_vs_test'], 3)} "
          f"{'' if g['auc_vs_test_ci95'] is None else [round(x, 3) for x in g['auc_vs_test_ci95']]}")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2) + "\n")
