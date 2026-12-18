"""Count prompt lengths under the pinned configs without loading model weights."""
from collections import Counter

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

from adaptai.config import load_base_config, load_yaml
from adaptai.data import clean_solution, get_splits
from adaptai.eval_gsm8k import build_fewshot_prefix, fewshot_prompt
from adaptai.eval_hellaswag import build_item
from adaptai.eval_mmlu import build_prompt

CANDIDATES = [
    ("EleutherAI/pythia-1.4b", "fedc38a16eea3bd36a96b906d78d11d2ce18ed79", 2048),
    ("EleutherAI/gpt-neo-1.3B", "dbe59a7f4a88d01d1ba9798d78dbe3fe038792c8", 2048),
    ("openai-community/gpt2-xl", "15ea56dee5df4983c59b2538573817e1667135e2", 1024),
]


def token_lengths(tokenizer, texts):
    return [len(ids) for ids in tokenizer(texts, add_special_tokens=False, verbose=False).input_ids]


def summarize(label, lengths, cap):
    print(label, {"n": len(lengths), "max": max(lengths), "over": sum(n > cap for n in lengths),
                  "mean": round(float(np.mean(lengths)), 1)})


def mmlu_examples(cfg):
    mmlu = cfg["mmlu"]
    rows = []
    for group in load_yaml("mmlu_subjects.yaml").values():
        for subject in group:
            ds = load_dataset(mmlu["id"], subject, revision=mmlu["revision"])
            shots = list(ds["dev"].select(range(5)))
            rows.extend((subject, shots, q) for q in ds["test"])
    return rows


def audit(tokenizer, context, gsm, mmlu, hellaswag):
    for split in ("train", "val"):
        ds = gsm[split]
        plen = token_lengths(tokenizer, [fewshot_prompt("", q) for q in ds["question"]])
        tlen = token_lengths(tokenizer, [" " + clean_solution(a) for a in ds["answer"]])
        sizes = [a + b + 1 for a, b in zip(plen, tlen)]
        summarize("SFT " + split, sizes, 512)
        if split == "train":
            shuffled = np.random.default_rng(0).permutation(sizes)
            print("illustrative padded batch length, micro 8", round(float(np.mean(
                [shuffled[i:i + 8].max() for i in range(0, len(shuffled), 8)])), 1))
    for k in (0, 2, 4):
        prefix = build_fewshot_prefix(gsm["train"], k)
        prompts = [fewshot_prompt(prefix, q) for s in ("val", "test") for q in gsm[s]["question"]]
        summarize(f"GSM8K {k}-shot", token_lengths(tokenizer, prompts), context - 512)

    prompts = [build_prompt(s, shots, q) for s, shots, q in mmlu]
    sizes = token_lengths(tokenizer, prompts)
    summarize("MMLU 5-shot", sizes, context)
    counts = Counter()
    groups = Counter()
    for (s, shots, q), n in zip(mmlu, sizes):
        k = 5
        if n > context:
            groups[s] += 1
        while k > 0 and n > context:
            k -= 1
            n = len(tokenizer(build_prompt(s, shots[:k], q), add_special_tokens=False, verbose=False).input_ids)
        assert n <= context
        counts[k] += 1
    print("MMLU over by subject", dict(groups), "by retained shots", dict(sorted(counts.items())))
    ctx = token_lengths(tokenizer, [q for q, _, _ in hellaswag])
    endings = token_lengths(tokenizer, [" " + e for _, es, _ in hellaswag for e in es])
    summarize("HellaSwag context+ending", [ctx[i // 4] + n for i, n in enumerate(endings)], context)


if __name__ == "__main__":
    cfg = load_base_config()
    gsm = get_splits(cfg)
    mmlu = mmlu_examples(cfg)
    hs = cfg["hellaswag"]
    hellaswag = [build_item(q) for q in load_dataset(hs["id"], split=hs["split"], revision=hs["revision"])]
    for mid, pin, cap in CANDIDATES:
        print(mid)
        audit(AutoTokenizer.from_pretrained(mid, revision=pin), cap, gsm, mmlu, hellaswag)
