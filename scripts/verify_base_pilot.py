"""Independent verification of the Base pilot readings (plan §8, Dec 3).
1) re-score GSM8K val from raw responses with independent code; 2) confirm the Base-variant training labels end
with <|im_end|>; 3) at the position right after the model's '#### N', report p(<|im_end|>), its rank and the top tokens.
    ADAPTAI_VARIANT=fallback_a PYTHONPATH=src .venv-train/bin/python scripts/verify_base_pilot.py
"""
import json
import re

import torch
from transformers import AutoModelForCausalLM

from adaptai.config import load_base_config
from adaptai.data import get_splits, load_tokenizer, tokenize_example
from adaptai.prompts import render_prompt


def nums(text):
    return [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)]


print("=== 1. independent re-scoring from raw responses")
for name, path in [("Base pilot", "results/variants/fallback_a/lora_lr2e-4_s0/eval/gsm8k_val"),
                   ("Base 4-shot", "results/variants/fallback_a/base_bf16/eval/gsm8k_val_4shot")]:
    rows = [json.loads(line) for line in open(path + "/predictions.jsonl")]
    last = first = hit_limit = 0
    for r in rows:
        hashes = re.findall(r"####[ \t]*([^\n]*)", r["response"])
        ok = lambda seg: bool(nums(seg)) and abs(nums(seg)[0] - r["gold"]) < 1e-6
        if hashes:
            last += ok(hashes[-1])
            first += ok(hashes[0])
        else:
            n = nums(r["response"])
            hit = bool(n) and abs(n[-1] - r["gold"]) < 1e-6
            last += hit
            first += hit
        hit_limit += r["n_output_tokens"] >= 512
    stored = json.load(open(path + "/metrics.json"))["accuracy_flexible"]
    n = len(rows)
    print(f"{name:12s} n={n}  last-#### {last / n:.3f} (stored {stored:.3f})  first-#### {first / n:.3f}  hit 512 tokens {hit_limit / n:.3f}")

print("=== 2. Base-variant training labels")
cfg = load_base_config()
tok = load_tokenizer(cfg)
ex = get_splits(cfg)["train"][0]
row = tokenize_example(tok, ex["question"], ex["answer"], 512)
print("model:", cfg["model"]["id"], "| last label:", row["labels"][-1], repr(tok.convert_ids_to_tokens(row["labels"][-1])),
      "| <|im_end|> id:", tok.convert_tokens_to_ids("<|im_end|>"))

print("=== 3. what the fine-tuned Base model predicts right after its answer")
lm = AutoModelForCausalLM.from_pretrained("models/variants/fallback_a/lora_lr2e-4_s0/model", dtype=torch.bfloat16,
                                          device_map={"": 0}).eval()
val = get_splits(cfg)["val"]
IM_END, EOT = tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")
ranks = []
for k in range(8):
    ids = tok(render_prompt(tok, val[k]["question"]), add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        out = lm.generate(torch.tensor([ids], device="cuda"), max_new_tokens=160, do_sample=False,
                          repetition_penalty=1.0, eos_token_id=[IM_END, EOT], pad_token_id=EOT)
    text = tok.decode(out[0, len(ids):].tolist())
    m = re.search(r"#### ?-?[\d,.]*\d", text)
    if not m:
        print(f"q{k}: no '####' in the first 160 tokens")
        continue
    prefix = tok(text[: m.end()], add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        probs = torch.softmax(lm(torch.tensor([ids + prefix], device="cuda")).logits[0, -1].float(), -1)
    top = torch.topk(probs, 3)
    rank = int((probs > probs[IM_END]).sum()) + 1
    ranks.append(rank)
    tops = ", ".join(f"{tok.convert_ids_to_tokens(i.item())!r}:{v:.2f}" for v, i in zip(top.values, top.indices))
    print(f"q{k}: after {m.group(0)!r}: p(<|im_end|>)={probs[IM_END]:.3f} (rank {rank}), p(<|endoftext|>)={probs[EOT]:.3f} | top-3: {tops}")
print("median rank of <|im_end|> at the stop position:", sorted(ranks)[len(ranks) // 2] if ranks else None)
