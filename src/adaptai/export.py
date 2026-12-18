"""S3.3 / S3.5: turn every trained run into a plain bf16 HF directory that one eval path can load.

    python -m adaptai.export --run lora_lr2e-4_s1            # LoRA: merge the adapter into the bf16 base
    python -m adaptai.export --run qlora_lr2e-4_s1           # QLoRA: dequantize the NF4 base exactly, then merge
    python -m adaptai.export --nf4-base                      # 4-bit base before training -> models/base_nf4/model
    python -m adaptai.export --run qlora_lr2e-4_s1 --check   # S3.5: merged model vs NF4 + adapter (unmerged)
    python -m adaptai.export --nf4-base --check              # same check for the 4-bit baseline

Full fine-tuning runs need no export: train.py already writes models/<run_id>/model in bf16.
bitsandbytes dequantizes NF4 weights to bf16 before every matmul, so "dequantize, then merge"
is the same function as the NF4 model + adapter, up to kernel rounding (verified by --check).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from adaptai.config import REPO_ROOT, load_base_config, load_yaml, models_root, results_root
from adaptai.runinfo import run_metadata, write_json

N_CHECK_EXAMPLES = 16
# S3.5 criteria (revised Dec 3, plan §8): the merged export may lose at most TOP1_MARGIN of teacher-forced top-1
# agreement beyond the floor set by a second unmerged implementation, and GSM8K val accuracy on the first
# GSM8K_CHECK_N questions must match the as-trained model within GSM8K_TOLERANCE (both HF greedy).
TOP1_MARGIN = 0.005
GSM8K_CHECK_N = 100
GSM8K_TOLERANCE = 0.01


def nf4_config():
    import torch
    from transformers import BitsAndBytesConfig

    q = load_yaml("qlora.yaml")["quantization"]
    return BitsAndBytesConfig(
        load_in_4bit=q["load_in_4bit"], bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=getattr(torch, q["bnb_4bit_compute_dtype"]),
    )


def load_nf4_base(model_id: str, revision: str | None):
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16, device_map={"": 0}, quantization_config=nf4_config()
    ).eval()


def dequantized_nf4_base(model_id: str, revision: str | None):
    """bf16 model whose Linear weights are exactly the dequantized NF4 weights."""
    import bitsandbytes as bnb
    import torch
    from transformers import AutoModelForCausalLM

    quantized = load_nf4_base(model_id, revision)
    dense = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16, device_map={"": 0}
    ).eval()
    q_modules = dict(quantized.named_modules())
    replaced = 0
    for name, module in dense.named_modules():
        q_module = q_modules.get(name)
        if isinstance(q_module, bnb.nn.Linear4bit):
            w = q_module.weight
            module.weight.data.copy_(bnb.functional.dequantize_4bit(w.data, w.quant_state).to(torch.bfloat16))
            replaced += 1
    if replaced == 0:
        raise RuntimeError("No Linear4bit modules found; quantization did not happen.")
    del quantized
    torch.cuda.empty_cache()
    return dense, replaced


def save_model(model, tokenizer_source: str | Path, out_dir: Path, revision: str | None = None) -> None:
    from adaptai.scoring import load_tokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    load_tokenizer(tokenizer_source, revision).save_pretrained(out_dir)


def _teacher_forced_logits(model, sequences: list[list[int]]):
    import torch

    out = []
    with torch.no_grad():
        for seq in sequences:
            out.append(model(input_ids=torch.tensor([seq], device="cuda")).logits[0].float().cpu())
    return out


def compare_logits(reference, candidate) -> dict[str, float]:
    import torch.nn.functional as F

    total = sum(r.shape[0] for r in reference)
    agree = sum((r.argmax(-1) == c.argmax(-1)).sum().item() for r, c in zip(reference, candidate))
    gap = max((r - c).abs().max().item() for r, c in zip(reference, candidate))
    kl = sum(F.kl_div(F.log_softmax(c, -1), F.log_softmax(r, -1), log_target=True, reduction="sum").item()
             for r, c in zip(reference, candidate)) / total
    return {"top1_agreement": agree / total, "max_abs_logit_gap": gap, "mean_kl": kl, "n_positions": total}


def check_verdict(candidate_top1: float, floor_top1: float, acc_reference: float | None,
                  acc_candidate: float | None) -> dict[str, bool]:
    """Pure S3.5 decision rule (unit-tested). Accuracies are None when generation was skipped (identical logits)."""
    token_ok = candidate_top1 >= floor_top1 - TOP1_MARGIN - 1e-12
    gsm8k_ok = acc_reference is None or abs(acc_reference - acc_candidate) <= GSM8K_TOLERANCE + 1e-9
    return {"token_agreement_ok": token_ok, "gsm8k_ok": gsm8k_ok, "passed": token_ok and gsm8k_ok}


def run_check(cfg: dict[str, Any], base_id: str, base_revision: str | None, adapter_dir: Path | None,
              out_dir: Path) -> dict[str, Any]:
    """Merged bf16 export vs the model as trained (NF4 base + unmerged adapter)."""
    import gc

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from adaptai.answer import gold_answer
    from adaptai.data import get_splits, load_tokenizer, tokenize_example
    from adaptai.eval_gsm8k import PLAIN_STOPS, generate_with_model, score, stop_token_ids
    from adaptai.prompts import render_prompt

    tokenizer = load_tokenizer(cfg)
    val = get_splits(cfg)["val"]
    max_len = cfg["training"]["max_sequence_length"]
    sequences = [tokenize_example(tokenizer, ex["question"], ex["answer"], max_len, cfg)["input_ids"]
                 for ex in val.select(range(N_CHECK_EXAMPLES))]

    reference = load_nf4_base(base_id, base_revision)
    if adapter_dir is not None:
        reference = PeftModel.from_pretrained(reference, adapter_dir).eval()
    ref_logits = _teacher_forced_logits(reference, sequences)
    candidate = AutoModelForCausalLM.from_pretrained(out_dir, dtype=torch.bfloat16, device_map={"": 0}).eval()
    cand_stats = compare_logits(ref_logits, _teacher_forced_logits(candidate, sequences))

    if adapter_dir is None:  # NF4 vs its exact dequantization: the floor is identity
        floor_stats = {"top1_agreement": 1.0, "max_abs_logit_gap": 0.0, "mean_kl": 0.0, "note": "no adapter"}
    else:  # same adapter, unmerged, on the exactly dequantized bf16 base (a second correct implementation)
        floor_base, _ = dequantized_nf4_base(base_id, base_revision)
        floor_model = PeftModel.from_pretrained(floor_base, adapter_dir).eval()
        floor_stats = compare_logits(ref_logits, _teacher_forced_logits(floor_model, sequences))
        del floor_model, floor_base
        gc.collect()
        torch.cuda.empty_cache()

    gsm8k: dict[str, Any]
    if cand_stats["max_abs_logit_gap"] == 0.0:
        acc_ref = acc_cand = None
        gsm8k = {"skipped": "logits are bit-identical, so greedy outputs are identical"}
    else:
        subset = val.select(range(GSM8K_CHECK_N))
        questions = list(subset["question"])
        golds = [gold_answer(a) for a in subset["answer"]]
        fmt = cfg.get("prompt_format", "chat")
        stop_strings = PLAIN_STOPS if fmt == "plain" else None
        prompts = [tokenizer(render_prompt(tokenizer, q, fmt), add_special_tokens=False)["input_ids"] for q in questions]
        stops, max_new = stop_token_ids(tokenizer, fmt), cfg["gsm8k_eval"]["max_new_tokens"]
        def accuracy(model):
            generations = generate_with_model(model, tokenizer, prompts, stops, max_new, 32, stop_strings)
            return score(questions, golds, generations)[1]["accuracy_flexible"]

        acc_ref, acc_cand = accuracy(reference), accuracy(candidate)
        gsm8k = {"n": GSM8K_CHECK_N, "engine": "hf", "accuracy_as_trained": acc_ref, "accuracy_merged": acc_cand,
                 "difference": acc_cand - acc_ref, "tolerance": GSM8K_TOLERANCE}
    verdict = check_verdict(cand_stats["top1_agreement"], floor_stats["top1_agreement"], acc_ref, acc_cand)
    return {"n_examples": N_CHECK_EXAMPLES, "merged_vs_as_trained": cand_stats,
            "floor_unmerged_vs_as_trained": floor_stats, "top1_margin": TOP1_MARGIN, "gsm8k": gsm8k, **verdict}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m adaptai.export")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--run", help="run id under results/ and models/")
    target.add_argument("--nf4-base", action="store_true", help="export the 4-bit base model before training")
    p.add_argument("--check", action="store_true", help="S3.5: compare against the unmerged NF4 model")
    p.add_argument("--results-root", type=Path, default=None, help="default: results/ (or the variant's)")
    p.add_argument("--models-root", type=Path, default=None, help="default: models/ (or the variant's)")
    args = p.parse_args(argv)
    args.results_root = args.results_root or results_root()
    args.models_root = args.models_root or models_root()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    cfg = load_base_config()
    # The base is whatever the run was trained on (train_log), so a run is merged into exactly its base.
    base_id, base_revision = cfg["model"]["id"], cfg["model"]["revision"]
    if args.nf4_base:
        run_id, method, adapter_dir = "base_nf4", "nf4_base", None
    else:
        run_id = args.run
        train_log = json.loads((args.results_root / run_id / "train_log.json").read_text())
        method = train_log["method"]
        if method == "full":
            print(f"{run_id}: full fine-tuning is already exported at {train_log['weights_dir']}")
            return 0
        adapter_dir = Path(train_log["weights_dir"])
        base_id, base_revision = train_log["model"], train_log["revision"]
    out_dir = args.models_root / run_id / "model"
    info: dict[str, Any] = {"run_id": run_id, "method": method, "out_dir": str(out_dir),
                            "base_model": base_id, "base_revision": base_revision}

    if args.check:
        if method == "lora":
            raise SystemExit("--check applies to QLoRA runs and the NF4 base (LoRA merges in bf16 like the base).")
        result = run_check(cfg, base_id, base_revision, adapter_dir, out_dir)
        write_json(args.results_root / run_id / "export_check.json", {**result, "meta": run_metadata()})
        c, f, g = result["merged_vs_as_trained"], result["floor_unmerged_vs_as_trained"], result["gsm8k"]
        gsm = (f"GSM8K {g['accuracy_as_trained']:.2f} -> {g['accuracy_merged']:.2f}" if "skipped" not in g
               else "GSM8K skipped (identical logits)")
        print(f"{run_id}: top-1 {c['top1_agreement']:.4f} vs floor {f['top1_agreement']:.4f} "
              f"(margin {TOP1_MARGIN}); {gsm} -> {'PASS' if result['passed'] else 'FAIL'}")
        return 0 if result["passed"] else 1

    if method == "lora":
        base = AutoModelForCausalLM.from_pretrained(base_id, revision=base_revision, dtype=torch.bfloat16)
        info["base"] = "bf16"
    else:  # qlora or nf4_base
        base, replaced = dequantized_nf4_base(base_id, base_revision)
        info.update(base="nf4_dequantized_to_bf16", dequantized_linear_layers=replaced)
    model = base if adapter_dir is None else PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    save_model(model.to(torch.bfloat16), base_id, out_dir, base_revision)
    write_json(args.results_root / run_id / "export.json", {**info, "meta": run_metadata()})
    print(f"{run_id}: exported {info['base']} model -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
