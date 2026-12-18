"""S3.5 diagnosis: where does the merged-vs-unmerged QLoRA disagreement come from?

Teacher-forced top-1 agreement, logit gaps and KL on the same 16 GSM8K val prompts + reference solutions
that `export.py --check` uses. Reference = the model as trained (NF4 base + unmerged adapter).
    PYTHONPATH=src .venv-train/bin/python scripts/diag_merge_precision.py smoke_qlora_lr2e-4_s0
"""
import gc
import json
import sys

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM

from adaptai.config import load_base_config
from adaptai.data import get_splits, load_tokenizer, tokenize_example
from adaptai.export import dequantized_nf4_base, load_nf4_base

run = sys.argv[1]
adapter = f"models/{run}/adapter"
cfg = load_base_config()
mid, rev = cfg["model"]["id"], cfg["model"]["revision"]
tok = load_tokenizer(cfg)
val = get_splits(cfg)["val"].select(range(16))
seqs = [tokenize_example(tok, ex["question"], ex["answer"], 512)["input_ids"] for ex in val]


def logits_of(model):
    out = []
    with torch.no_grad():
        for s in seqs:
            out.append(model(input_ids=torch.tensor([s], device="cuda")).logits[0].float().cpu())
    return out


def free(*models):
    for m in models:
        del m
    gc.collect()
    torch.cuda.empty_cache()


L = {}
q = load_nf4_base(mid, rev)
L["nf4"] = logits_of(q)
qa = PeftModel.from_pretrained(q, adapter).eval()
L["nf4+adapter"] = logits_of(qa)
free(qa, q)

d, _ = dequantized_nf4_base(mid, rev)
L["deq_bf16"] = logits_of(d)
da = PeftModel.from_pretrained(d, adapter).eval()
L["deq_bf16+adapter_unmerged"] = logits_of(da)
merged = da.merge_and_unload()
L["merged_bf16 (current export)"] = logits_of(merged)
free(merged, da, d)

d2, _ = dequantized_nf4_base(mid, rev)
m32 = PeftModel.from_pretrained(d2.float(), adapter).merge_and_unload().to(torch.bfloat16).eval()
L["merged_fp32_then_bf16"] = logits_of(m32)
free(m32, d2)

exp = AutoModelForCausalLM.from_pretrained(f"models/{run}/model", dtype=torch.bfloat16, device_map={"": 0}).eval()
L["exported_on_disk"] = logits_of(exp)
free(exp)

for name, kw in [("base_bf16_sdpa", dict(dtype=torch.bfloat16, attn_implementation="sdpa")),
                 ("base_bf16_eager", dict(dtype=torch.bfloat16, attn_implementation="eager")),
                 ("base_fp32", dict(dtype=torch.float32))]:
    b = AutoModelForCausalLM.from_pretrained(mid, revision=rev, device_map={"": 0}, **kw).eval()
    L[name] = logits_of(b)
    free(b)


def compare(a, b):
    A, B = L[a], L[b]
    total = sum(x.shape[0] for x in A)
    agree = sum((x.argmax(-1) == y.argmax(-1)).sum().item() for x, y in zip(A, B)) / total
    gap = max((x - y).abs().max().item() for x, y in zip(A, B))
    kl = sum(F.kl_div(F.log_softmax(y, -1), F.log_softmax(x, -1), log_target=True, reduction="sum").item()
             for x, y in zip(A, B)) / total
    return {"a": a, "b": b, "top1_agreement": round(agree, 4), "max_abs_gap": round(gap, 3), "mean_kl": kl}


rows = [
    ("noise floor: same bf16 model, two attention kernels", "base_bf16_sdpa", "base_bf16_eager"),
    ("precision floor: bf16 vs fp32 base", "base_fp32", "base_bf16_sdpa"),
    ("(a) dequantization only, no adapter", "nf4", "deq_bf16"),
    ("(b) + adapter, both unmerged", "nf4+adapter", "deq_bf16+adapter_unmerged"),
    ("(c) merged in bf16 (current export)", "nf4+adapter", "merged_bf16 (current export)"),
    ("(d) exported model on disk", "nf4+adapter", "exported_on_disk"),
    ("(e) merged in fp32, stored bf16", "nf4+adapter", "merged_fp32_then_bf16"),
]
results = []
for label, a, b in rows:
    r = compare(a, b)
    results.append({"label": label, **r})
    print(f"{label:55s} top1 {r['top1_agreement']:.4f}  max|gap| {r['max_abs_gap']:6.3f}  KL {r['mean_kl']:.2e}")
json.dump(results, open(f"results/{run}/merge_precision_diag.json", "w"), indent=2)
