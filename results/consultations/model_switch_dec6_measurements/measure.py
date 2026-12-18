"""Model-switch consultation (Dec 6): local measurements on candidate pre-GSM8K models.

Reuses the repo's scoring, data split, prompts and answer extraction (src/adaptai) without changing them.
Thin wrappers handle what the repo code assumes about Qwen: a pad token, the <|im_end|> stop token and long
MMLU prompts (models with a 2,048-token context).

    HF_HUB_DISABLE_XET=1 PYTHONPATH=src .venv/bin/python results/consultations/model_switch_dec6_measurements/measure.py \
        --model EleutherAI/pythia-1.4b --tasks probe,gsm8k,hellaswag,mmlu
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from adaptai.answer import gold_answer
from adaptai.config import load_base_config, load_yaml
from adaptai.data import get_splits
from adaptai.eval_gsm8k import build_fewshot_prefix, cut_at_stop_strings, fewshot_prompt, score
from adaptai.eval_hellaswag import build_item
from adaptai.eval_mmlu import answer_token_ids, build_prompt
from adaptai.scoring import continuation_logprobs, load_causal_lm, next_token_logprobs, pick_device

OUT = Path(__file__).resolve().parent / "outputs"
REVISIONS = {  # pinned for reproducibility (hub main at the time of the run)
    "EleutherAI/pythia-1.4b": "fedc38a16eea3bd36a96b906d78d11d2ce18ed79",
    "EleutherAI/gpt-neo-1.3B": "dbe59a7f4a88d01d1ba9798d78dbe3fe038792c8",
    "HuggingFaceTB/SmolLM2-1.7B": "effd688a12921b4cc83e3312b6feb579f70f9c71",
    "allenai/OLMo-2-0425-1B": "a1847dff35000b4271fa70afc5db10fd29fedbdf",
    "Qwen/Qwen2.5-1.5B": "8faed761d45a263340a0528343f099c05c9a4323",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "TinyLlama/TinyLlama_v1.1": "ff3c701f2424c7625fdefb9dd470f45ef18b02d6",
    "HuggingFaceTB/SmolLM-1.7B": "d7449ff7241c863f3e8accc475155f0f97afa011",
    "allenai/OLMo-1B-0724-hf": "d7cbab742d80589e714b1a2d7f838dcd21cbe143",
}


# ----------------------------------------------------------------------------- helpers
def min_k(lps, k=0.2):  # identical to scripts/check_contamination.py
    lps = sorted(lps)
    return float(np.mean(lps[: max(1, int(round(k * len(lps))))]))


def auc(a, b):
    """P(x > y), x from a, y from b, ties half (Mann-Whitney U / (n_a n_b)); same definition as the repo probe."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    allv = np.concatenate([a, b])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    sv = allv[order]
    i = 0
    while i < len(sv):  # average ranks over ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = ranks[order[i : j + 1]].mean()
        i = j + 1
    return float((ranks[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def auc_ci(a, b, n_boot=1000, seed=2026):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    reps = [auc(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]) for _ in range(n_boot)]
    return [float(x) for x in np.percentile(reps, [2.5, 97.5])]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def load(model: str, device: str):
    from transformers import AutoTokenizer

    rev = REVISIONS.get(model)
    tok = AutoTokenizer.from_pretrained(model, revision=rev)
    if tok.pad_token_id is None:  # Pythia / GPT-Neo have no pad token; padding is masked, any id works
        tok.pad_token = tok.eos_token
    lm = load_causal_lm(model, rev, device)
    ctx = getattr(lm.config, "max_position_embeddings", None) or getattr(lm.config, "n_positions", 2048)
    return tok, lm, rev, int(ctx)


def seq_scores(lm, tok, texts):
    ids = [tok(t.strip(), add_special_tokens=False)["input_ids"] for t in texts]
    lps = continuation_logprobs(lm, [x[:1] for x in ids], [x[1:] for x in ids], tok.pad_token_id)
    return [min_k(t) for t in lps], [float(np.mean(t)) for t in lps]


def compare(groups: dict[str, list[str]], ref: str, lm, tok) -> dict:
    scores = {name: seq_scores(lm, tok, texts) for name, texts in groups.items()}
    out = {}
    for name, (mk, mean) in scores.items():
        g = {"n": len(mk), "min_k20_mean": float(np.mean(mk)), "token_logprob_mean": float(np.mean(mean)),
             "perplexity_of_mean_logprob": float(np.exp(-np.mean(mean)))}
        if name != ref:
            g["auc_vs_" + ref] = auc(mk, scores[ref][0])
            g["auc_ci95"] = auc_ci(mk, scores[ref][0])
            g["auc_mean_logprob_vs_" + ref] = auc(mean, scores[ref][1])
        out[name] = g
    return out


# ----------------------------------------------------------------------------- tasks
def task_probe(lm, tok, args) -> dict:
    """GSM8K train vs test (same groups and RNG as scripts/check_contamination.py), plus HellaSwag and MMLU."""
    from datasets import load_dataset

    cfg = load_base_config()
    splits = get_splits(cfg)
    rng = np.random.default_rng(2026)
    other_train = rng.choice(len(splits["train"]), size=1000, replace=False)
    n = args.probe_n
    gsm = {
        "val (from GSM8K train)": list(splits["val"]["question"])[:n],
        "other GSM8K train": [splits["train"][int(i)]["question"] for i in other_train][:n],
        "GSM8K test": list(splits["test"]["question"])[: max(n, args.probe_test_n)],
    }
    result = {"gsm8k": compare(gsm, "GSM8K test", lm, tok)}
    if args.probe_other:
        hs = cfg["hellaswag"]
        ds = load_dataset(hs["id"], revision=hs["revision"])

        def hs_text(ex):
            q, endings, gold = build_item(ex)
            return q + " " + endings[gold]

        pick = lambda d, k: [d[int(i)] for i in np.random.default_rng(7).choice(len(d), k, replace=False)]
        hsg = {"HellaSwag train (ctx + gold ending)": [hs_text(e) for e in pick(ds["train"], 500)],
               "HellaSwag val (ctx + gold ending)": [hs_text(e) for e in pick(ds["validation"], 500)]}
        result["hellaswag"] = compare(hsg, "HellaSwag val (ctx + gold ending)", lm, tok)
        mm = cfg["mmlu"]
        groups = load_yaml("mmlu_subjects.yaml")
        dev_val, test = [], []
        for subject in [s for m in groups.values() for s in m]:
            d = load_dataset(mm["id"], subject, revision=mm["revision"])
            fmt = lambda e: e["question"].strip() + "\n" + "\n".join(e["choices"])
            dev_val += [fmt(e) for e in d["dev"]] + [fmt(e) for e in d["validation"]]
            test += [fmt(e) for e in d["test"]]
        r = np.random.default_rng(7)
        test = [test[int(i)] for i in r.choice(len(test), min(500, len(test)), replace=False)]
        result["mmlu"] = compare({"MMLU dev+val (14 registered subjects)": dev_val, "MMLU test (sample)": test},
                                 "MMLU test (sample)", lm, tok)
    for bench, res in result.items():
        for name, g in res.items():
            a = next((v for k, v in g.items() if k.startswith("auc_vs_")), None)
            print(f"[probe] {bench:9s} {name:40s} n={g['n']:5d} minK20={g['min_k20_mean']:.3f} "
                  f"meanLP={g['token_logprob_mean']:.3f} ppl={g['perplexity_of_mean_logprob']:.2f} "
                  f"AUC={'' if a is None else f'{a:.3f} {g['auc_ci95']}'}", flush=True)
    return result


def perturb_numbers(text: str, rng) -> str:
    """Replace every digit run by a different random number with the same number of digits."""
    import re

    def repl(m):
        s = m.group()
        while True:
            new = "".join(str(rng.integers(1 if (k == 0 and len(s) > 1) else 0, 10)) for k in range(len(s)))
            if new != s:
                return new

    return re.sub(r"\d+", repl, text)


def task_perturb(lm, tok, args) -> dict:
    """'Seen both splits' check: original GSM8K questions vs the same questions with their numbers changed.

    The train-vs-test AUC cannot see a model that trained on BOTH splits (e.g. a copy of the grade-school-math
    repo in a GitHub crawl). Verbatim exposure makes the original wording much more likely than a number-perturbed
    copy; the gap for a model that cannot have seen GSM8K (Pythia, data frozen Dec 2020) is the no-exposure level."""
    splits = get_splits(load_base_config())
    rng = np.random.default_rng(11)
    n = args.perturb_n
    out = {}
    for name, qs in {"val (from GSM8K train)": list(splits["val"]["question"])[:n],
                     "GSM8K test": list(splits["test"]["question"])[:n]}.items():
        qs = [q for q in qs if any(c.isdigit() for c in q)]
        orig_mk, orig_mean = seq_scores(lm, tok, qs)
        pert_mk, pert_mean = seq_scores(lm, tok, [perturb_numbers(q, rng) for q in qs])
        d_mk = np.array(orig_mk) - np.array(pert_mk)
        d_mean = np.array(orig_mean) - np.array(pert_mean)
        out[name] = {"n": len(qs), "orig_min_k20_mean": float(np.mean(orig_mk)), "pert_min_k20_mean": float(np.mean(pert_mk)),
                     "orig_logprob_mean": float(np.mean(orig_mean)), "pert_logprob_mean": float(np.mean(pert_mean)),
                     "paired_delta_min_k20_mean": float(d_mk.mean()), "paired_delta_logprob_mean": float(d_mean.mean()),
                     "share_orig_higher_min_k20": float((d_mk > 0).mean()),
                     "auc_orig_vs_pert_min_k20": auc(orig_mk, pert_mk)}
        g = out[name]
        print(f"[perturb] {name:24s} n={g['n']} Δmeanlogprob(orig-pert)={g['paired_delta_logprob_mean']:+.3f} "
              f"ΔminK={g['paired_delta_min_k20_mean']:+.3f} orig>pert {g['share_orig_higher_min_k20']:.2f} "
              f"AUC {g['auc_orig_vs_pert_min_k20']:.3f}", flush=True)
    return out


def generate(lm, tok, prompts, max_new_tokens, batch_size, stop_ids):
    """Greedy, repetition penalty 1.0, stop at EOS or the 'Question:' stop string (as vLLM's stop= does).

    Same output as adaptai.eval_gsm8k.generate_with_model followed by its stop-string cut, but each sequence
    stops being extended once it has emitted 'Question:' (saves time; greedy outputs are unchanged)."""
    from transformers import GenerationConfig

    lm.generation_config = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens, repetition_penalty=1.0,
                                            eos_token_id=stop_ids, pad_token_id=tok.pad_token_id,
                                            stop_strings=["Question:"])
    device = next(lm.parameters()).device
    ids_all = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    results = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: -len(ids_all[i]))
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        longest = max(len(ids_all[i]) for i in batch)
        ids = torch.full((len(batch), longest), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, i in enumerate(batch):
            ids[row, longest - len(ids_all[i]):] = torch.tensor(ids_all[i])
            mask[row, longest - len(ids_all[i]):] = 1
        with torch.no_grad():
            out = lm.generate(input_ids=ids.to(device), attention_mask=mask.to(device), tokenizer=tok)
        for row, i in enumerate(batch):
            new = out[row, longest:].tolist()
            ended = [k for k, t in enumerate(new) if t in stop_ids]
            new = new[: ended[0]] if ended else new
            text, stopped = cut_at_stop_strings(tok.decode(new, skip_special_tokens=True))
            n_tokens = len(tok(text, add_special_tokens=False)["input_ids"]) if stopped else len(new)
            results[i] = {"response": text, "n_output_tokens": n_tokens, "truncated": not (ended or stopped)}
        print(f"  gen {start + len(batch)}/{len(prompts)}", flush=True)
    return results


def task_gsm8k(lm, tok, args, shots: int) -> dict:
    cfg = load_base_config()
    splits = get_splits(cfg)
    test = splits["test"].select(range(args.gsm8k_n))  # first N official test questions (as eval_gsm8k --limit)
    questions, golds = list(test["question"]), [gold_answer(a) for a in test["answer"]]
    prefix = build_fewshot_prefix(splits["train"], shots)
    prompts = [fewshot_prompt(prefix, q) for q in questions]
    t = time.time()
    max_new = args.max_new_tokens or cfg["gsm8k_eval"]["max_new_tokens"]
    gens = generate(lm, tok, prompts, max_new, args.batch_size, [tok.eos_token_id])
    rows, summary = score(questions, golds, gens)
    k = sum(r["correct_flexible"] for r in rows)
    summary.update({"prompt_format": f"{shots}_shot_plain_text", "correct": k, "max_new_tokens": max_new,
                    "ci95_wilson_flexible": wilson(k, len(rows)), "wall_time_s": round(time.time() - t, 1)})
    (OUT / args.slug).mkdir(parents=True, exist_ok=True)
    with open(OUT / args.slug / f"gsm8k_test{args.gsm8k_n}_{shots}shot_predictions.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[gsm8k {shots}-shot] flexible={summary['accuracy_flexible']:.3f} ({k}/{len(rows)}) "
          f"strict={summary['accuracy_strict']:.3f} trunc={summary['truncated_rate']:.2f} "
          f"tokens={summary['mean_output_tokens']:.0f} {summary['wall_time_s']}s", flush=True)
    return summary


def task_hellaswag(lm, tok, args) -> dict:
    from datasets import load_dataset

    hs = load_base_config()["hellaswag"]
    ds = load_dataset(hs["id"], split=hs["split"], revision=hs["revision"]).select(range(args.hellaswag_n))
    items, contexts, conts = [], [], []
    for ex in ds:
        q, endings, gold = build_item(ex)
        c = tok(q, add_special_tokens=False)["input_ids"]
        items.append((gold, [len(e) for e in endings]))
        for e in endings:
            contexts.append(c)
            conts.append(tok(" " + e, add_special_tokens=False)["input_ids"])
    t = time.time()
    lps = continuation_logprobs(lm, contexts, conts, tok.pad_token_id)
    c_mean = c_sum = c_char = 0
    preds = []
    for j, (gold, chars) in enumerate(items):
        l4 = lps[4 * j : 4 * j + 4]
        mean, tot = [np.mean(x) for x in l4], [np.sum(x) for x in l4]
        pc = [s / c for s, c in zip(tot, chars)]
        c_mean += int(np.argmax(mean) == gold)
        c_sum += int(np.argmax(tot) == gold)
        c_char += int(np.argmax(pc) == gold)
        preds.append({"gold": gold, "pred_mean": int(np.argmax(mean))})
    n = len(items)
    out = {"n": n, "accuracy": c_mean / n, "ci95_wilson": wilson(c_mean, n), "accuracy_sum": c_sum / n,
           "accuracy_char_norm": c_char / n, "ci95_wilson_char_norm": wilson(c_char, n),
           "wall_time_s": round(time.time() - t, 1)}
    print(f"[hellaswag] primary(mean-token)={out['accuracy']:.3f} {out['ci95_wilson']} acc={out['accuracy_sum']:.3f} "
          f"acc_norm={out['accuracy_char_norm']:.3f} n={n} {out['wall_time_s']}s", flush=True)
    return out


def task_mmlu(lm, tok, args, ctx: int) -> dict:
    from datasets import load_dataset

    mm = load_base_config()["mmlu"]
    groups = load_yaml("mmlu_subjects.yaml")
    cands = answer_token_ids(tok)
    items, seqs, lengths_all = [], [], []
    for group, subjects in groups.items():
        for subject in subjects:
            d = load_dataset(mm["id"], subject, revision=mm["revision"])
            shots = list(d["dev"])[: mm["num_shots"]]
            for idx, q in enumerate(d["test"]):
                ids = tok(build_prompt(subject, shots, q), add_special_tokens=False)["input_ids"]
                lengths_all.append((group, subject, len(ids)))
                if idx < args.mmlu_per_subject:
                    items.append({"group": group, "subject": subject, "gold": int(q["answer"]), "n_tokens": len(ids)})
                    seqs.append(ids[-ctx:])  # left-truncate to the context window (lm-eval-harness convention)
    t = time.time()
    lps = next_token_logprobs(lm, seqs, cands, tok.pad_token_id, max_tokens=16384, max_batch=16)
    for it, lp in zip(items, lps):
        it["pred"] = int(np.argmax(lp))
        it["correct"] = it["pred"] == it["gold"]
    out = {"per_subject_limit": args.mmlu_per_subject, "context_window": ctx, "groups": {}}
    for group in list(groups) + ["all"]:
        sel = [it for it in items if group == "all" or it["group"] == group]
        k = sum(it["correct"] for it in sel)
        out["groups"][group] = {"n": len(sel), "accuracy": k / len(sel), "ci95_wilson": wilson(k, len(sel)),
                                "pred_letter_share": np.bincount([it["pred"] for it in sel], minlength=4).tolist()}
    full = [l for _, _, l in lengths_all]
    over = [(g, s) for g, s, l in lengths_all if l > ctx]
    out["prompt_lengths_all_registered_items"] = {
        "n": len(full), "max": int(max(full)), "p95": float(np.percentile(full, 95)),
        "n_over_context": len(over), "share_over_context": len(over) / len(full),
        "over_context_by_subject": {s: sum(1 for _, x in over if x == s) for s in sorted({x for _, x in over})}}
    out["sample_items_truncated"] = sum(1 for it in items if it["n_tokens"] > ctx)
    out["wall_time_s"] = round(time.time() - t, 1)
    for g, v in out["groups"].items():
        print(f"[mmlu] {g:8s} acc={v['accuracy']:.3f} {v['ci95_wilson']} n={v['n']} letters={v['pred_letter_share']}",
              flush=True)
    print(f"[mmlu] prompts over {ctx} tokens: {len(over)}/{len(full)} {out['prompt_lengths_all_registered_items']['over_context_by_subject']}",
          flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--tasks", default="probe")
    p.add_argument("--device", default=None)
    p.add_argument("--probe-n", type=int, default=500)
    p.add_argument("--probe-test-n", type=int, default=500)
    p.add_argument("--probe-other", action="store_true")
    p.add_argument("--perturb-n", type=int, default=300)
    p.add_argument("--gsm8k-n", type=int, default=100)
    p.add_argument("--max-new-tokens", type=int, default=None, help="default: the registered 512")
    p.add_argument("--batch-size", type=int, default=25)
    p.add_argument("--hellaswag-n", type=int, default=500)
    p.add_argument("--mmlu-per-subject", type=int, default=40)
    args = p.parse_args()
    args.slug = args.model.split("/")[-1]
    device = pick_device(args.device)
    t0 = time.time()
    tok, lm, rev, ctx = load(args.model, device)
    print(f"loaded {args.model}@{rev} on {device} ctx={ctx} in {time.time() - t0:.0f}s", flush=True)
    path = OUT / args.slug / "results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(path.read_text()) if path.exists() else {}
    res.update({"model": args.model, "revision": rev, "device": device, "dtype": str(next(lm.parameters()).dtype),
                "context_window": ctx})
    for task in args.tasks.split(","):
        t = time.time()
        if task == "probe":
            res["probe"] = task_probe(lm, tok, args)
        elif task == "perturb":
            res["perturb"] = task_perturb(lm, tok, args)
        elif task == "gsm8k":
            res.setdefault("gsm8k", {})["0shot_plain"] = task_gsm8k(lm, tok, args, 0)
        elif task == "gsm8k4":
            res.setdefault("gsm8k", {})["4shot_plain"] = task_gsm8k(lm, tok, args, 4)
        elif task == "hellaswag":
            res["hellaswag"] = task_hellaswag(lm, tok, args)
        elif task == "mmlu":
            res["mmlu"] = task_mmlu(lm, tok, args, ctx)
        res.setdefault("timings_s", {})[task] = round(time.time() - t, 1)
        path.write_text(json.dumps(res, indent=2) + "\n")
        print(f"== {task} done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
