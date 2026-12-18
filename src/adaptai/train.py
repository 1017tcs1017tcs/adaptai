"""S3.1-S3.2: one entry point for full fine-tuning, LoRA and QLoRA under the frozen protocol.

    python -m adaptai.train --method lora --lr 2e-4 --seed 1
    python -m adaptai.train --method lora --lr 2e-4 --seed 1 --rank 64 --targets all   # S8.1 ablation

Logs go to results/<run_id>/ (committed); weights and checkpoints go to models/<run_id>/ (GCS, not git):
    full        -> models/<run_id>/model     (bf16, ready to evaluate)
    lora/qlora  -> models/<run_id>/adapter   (merge with `python -m adaptai.export --run <run_id>`)
Re-running the same command resumes from the latest checkpoint (spot-VM preemption, S0.5).
"""
from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path
from typing import Any

from adaptai.config import REPO_ROOT, load_base_config, load_yaml, models_root, results_root
from adaptai.data import CausalLMCollator, get_splits, load_tokenizer, tokenize_split
from adaptai.runinfo import run_metadata, write_json

TARGET_SETS = {
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "mlp": ["gate_proj", "up_proj", "down_proj"],
}


def format_lr(lr: float) -> str:
    """Shortest exact scientific form: 2e-4, 1e-5, 2.5e-6 (never rounds 2.5e-6 to 3e-6)."""
    mantissa, exponent = f"{lr:.6e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exponent)}"


def make_run_id(method: str, lr: float, seed: int, rank: int | None, targets: str | None, default_rank: int) -> str:
    run_id = f"{method}_lr{format_lr(lr)}_s{seed}"
    if method != "full" and (rank not in (None, default_rank) or targets not in (None, "all")):
        run_id += f"_r{rank or default_rank}_{targets or 'all'}"
    return run_id


def total_optimizer_steps(n_examples: int, micro_batch: int, accum: int, epochs: int, max_steps: int) -> int:
    if max_steps > 0:
        return max_steps
    return math.ceil(math.ceil(n_examples / micro_batch) / accum) * epochs


def build_model(method: str, cfg: dict[str, Any], model_id: str, revision: str | None,
                rank: int, alpha: int, targets: list[str], on_cuda: bool):
    import torch
    from transformers import AutoModelForCausalLM

    if method == "full":
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32)
    else:
        from peft import LoraConfig, get_peft_model

        if method == "lora":
            model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16)
            model.enable_input_require_grads()
        else:  # qlora
            from peft import prepare_model_for_kbit_training
            from transformers import BitsAndBytesConfig

            if not on_cuda:
                raise SystemExit("QLoRA needs a CUDA GPU (bitsandbytes).")
            q = load_yaml("qlora.yaml")["quantization"]
            model = AutoModelForCausalLM.from_pretrained(
                model_id, revision=revision, dtype=torch.bfloat16, device_map={"": 0},
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=q["load_in_4bit"], bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
                    bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"],
                    bnb_4bit_compute_dtype=getattr(torch, q["bnb_4bit_compute_dtype"]),
                ),
            )
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs=cfg["training"]["gradient_checkpointing_kwargs"],
            )
        adapter = cfg["adapter"]
        model = get_peft_model(model, LoraConfig(
            r=rank, lora_alpha=alpha, lora_dropout=adapter["dropout"], target_modules=targets,
            bias="none", task_type="CAUSAL_LM",
        ))  # autocast_adapter_dtype=True (default) keeps adapter weights in fp32
        verify_lora_targets(model, targets, rank)
    model.config.use_cache = False
    return model


def verify_lora_targets(model, targets: list[str], rank: int) -> None:
    """Require one adapter per selected projection in every decoder layer, and no other trainable tensors."""
    decoder = model.get_base_model().get_decoder()
    expected = {(i, name) for i in range(model.config.num_hidden_layers) for name in targets}
    matched = set()
    trainable = 0
    for i, layer in enumerate(decoder.layers):
        for path, module in layer.named_modules():
            if hasattr(module, "lora_A"):
                key = (i, path.rsplit(".", 1)[-1])
                if key in matched:
                    raise ValueError(f"Duplicate adapter for layer and projection {key}")
                matched.add(key)
                trainable += rank * (module.in_features + module.out_features)
    if matched != expected or count_parameters(model)[0] != trainable:
        raise ValueError(f"Unexpected LoRA placement or parameter count ({len(matched)} projections, "
                         f"{trainable} expected trainable parameters).")


def count_parameters(model) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m adaptai.train")
    p.add_argument("--method", choices=["full", "lora", "qlora"], required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--rank", type=int, default=None, help="LoRA rank (default: configs/base.yaml)")
    p.add_argument("--alpha", type=int, default=None, help="LoRA alpha (default: 2 x rank)")
    p.add_argument("--targets", choices=sorted(TARGET_SETS), default=None, help="LoRA placement (default: all)")
    p.add_argument("--save-steps", type=int, default=100, help="set from the S4.2 pilot to about 30 minutes")
    p.add_argument("--run-id", default=None)
    p.add_argument("--full-memory-fallback", action="store_true", help="registered full FT fallback: micro 4, effective 32")
    # Smoke-test switches: any of these marks the run as a smoke test, never used in the analysis.
    p.add_argument("--model-path", default=None, help="override the pinned model (smoke tests only)")
    p.add_argument("--limit", type=int, default=None, help="use only the first N train/val examples")
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--micro-batch", type=int, default=None)
    p.add_argument("--results-root", type=Path, default=None, help="default: results/ (or the variant's)")
    p.add_argument("--models-root", type=Path, default=None, help="default: models/ (or the variant's)")
    args = p.parse_args(argv)
    if args.full_memory_fallback and (args.method != "full" or args.micro_batch):
        p.error("--full-memory-fallback applies only to full FT without a smoke micro-batch override")
    args.results_root = args.results_root or results_root()
    args.models_root = args.models_root or models_root()

    import torch
    from transformers import Trainer, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from transformers.utils.generic import strtobool

    cfg = load_base_config()
    tr, adapter_cfg = cfg["training"], cfg["adapter"]
    use_cpu = bool(strtobool(os.getenv("ACCELERATE_USE_CPU", "false")))
    on_cuda = torch.cuda.is_available() and not use_cpu
    smoke = any([args.model_path, args.limit, args.max_steps > 0, args.micro_batch])
    rank = args.rank or adapter_cfg["rank"]
    alpha = args.alpha or 2 * rank
    targets = adapter_cfg["target_modules"] if args.targets in (None, "all") else TARGET_SETS[args.targets]
    run_id = args.run_id or make_run_id(args.method, args.lr, args.seed, args.rank, args.targets, adapter_cfg["rank"])
    if smoke and not args.run_id:
        run_id = "smoke_" + run_id
    results_dir, models_dir = args.results_root / run_id, args.models_root / run_id
    set_seed(args.seed)

    # Data (S1.4): registered split, shared prompt, prompt tokens masked.
    tokenizer = load_tokenizer(cfg)
    splits = get_splits(cfg)
    train_split, val_split = splits["train"], splits["val"]
    if "metamath" in cfg:
        from adaptai.metamath import load_training_mixture

        train_split = load_training_mixture(cfg, splits)
    elif "gsm8k_filter" in cfg:
        from adaptai.metamath import filtered_gsm8k

        train_split = filtered_gsm8k(cfg, splits)
    if args.limit:
        train_split, val_split = train_split.select(range(args.limit)), val_split.select(range(args.limit))
    max_len = tr["max_sequence_length"]
    train_ds = tokenize_split(tokenizer, train_split, max_len, cfg)
    val_ds = tokenize_split(tokenizer, val_split, max_len, cfg)

    model_id = args.model_path or cfg["model"]["id"]
    revision = None if args.model_path else cfg["model"]["revision"]
    model = build_model(args.method, cfg, model_id, revision, rank, alpha, targets, on_cuda)
    trainable, total = count_parameters(model)
    print(f"{run_id}: trainable {trainable:,} / {total:,} parameters ({100 * trainable / total:.2f}%)")

    micro = 4 if args.full_memory_fallback else (args.micro_batch or tr["micro_batch_size"])
    accum = tr["effective_batch_size"] // micro
    steps = total_optimizer_steps(len(train_ds), micro, accum, tr["epochs"], args.max_steps)
    training_args = TrainingArguments(
        output_dir=str(models_dir / "checkpoints"),
        num_train_epochs=tr["epochs"],
        max_steps=args.max_steps,
        per_device_train_batch_size=micro,
        per_device_eval_batch_size=micro,
        gradient_accumulation_steps=accum,
        learning_rate=args.lr,
        lr_scheduler_type=tr["lr_scheduler_type"],
        warmup_steps=math.ceil(tr["warmup_ratio"] * steps),
        optim=tr["optimizer"] if on_cuda else "adamw_torch",
        adam_beta1=tr["betas"][0],
        adam_beta2=tr["betas"][1],
        adam_epsilon=tr["epsilon"],
        weight_decay=tr["weight_decay"],
        max_grad_norm=tr["max_grad_norm"],
        use_cpu=use_cpu,
        bf16=tr["bf16"] and on_cuda,
        gradient_checkpointing=tr["gradient_checkpointing"],
        gradient_checkpointing_kwargs=tr["gradient_checkpointing_kwargs"],
        logging_steps=1 if smoke else 10,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=1,
        eval_strategy="no",
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
        report_to="none",
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=train_ds,
        data_collator=CausalLMCollator(pad_token_id=tokenizer.pad_token_id),
    )
    last_checkpoint = get_last_checkpoint(training_args.output_dir) if Path(training_args.output_dir).exists() else None
    start_step = int(Path(last_checkpoint).name.split("-")[-1]) if last_checkpoint else 0
    if on_cuda:
        torch.cuda.reset_peak_memory_stats()
    wall_start = time.time()
    result = trainer.train(resume_from_checkpoint=last_checkpoint)
    val_loss = trainer.evaluate(eval_dataset=val_ds)["eval_loss"]  # tie-break for the S5.3 LR choice

    if args.method == "full":
        weights_dir = models_dir / "model"
        model.to(torch.bfloat16).save_pretrained(weights_dir)
    else:
        weights_dir = models_dir / "adapter"
        model.save_pretrained(weights_dir)
    tokenizer.save_pretrained(weights_dir)

    gib = 1024 ** 3
    log = {
        "run_id": run_id, "variant": cfg["variant"], "method": args.method, "lr": args.lr, "seed": args.seed, "smoke": smoke,
        "model": model_id, "revision": revision,
        "adapter": None if args.method == "full" else {"rank": rank, "alpha": alpha, "targets": targets,
                                                        "dropout": adapter_cfg["dropout"]},
        "n_train": len(train_ds), "n_val": len(val_ds),
        "micro_batch": micro, "grad_accum": accum, "effective_batch": micro * accum,
        "optimizer_steps": result.global_step, "warmup_steps": training_args.warmup_steps,
        "train_loss": result.training_loss, "val_loss": val_loss,
        "train_runtime_s": result.metrics.get("train_runtime"),
        # train_runtime covers only this process; after a resume, divide by the steps actually run here.
        "steps_this_process": result.global_step - start_step,
        "sec_per_step": result.metrics.get("train_runtime", 0) / max(result.global_step - start_step, 1),
        "wall_time_s": round(time.time() - wall_start, 1),
        "resumed_from": last_checkpoint,
        "trainable_params": trainable, "total_params": total,
        "peak_memory_allocated_gib": torch.cuda.max_memory_allocated() / gib if on_cuda else None,
        "peak_memory_reserved_gib": torch.cuda.max_memory_reserved() / gib if on_cuda else None,
        "weights_dir": str(weights_dir),
        "meta": run_metadata(),
        "log_history": trainer.state.log_history,
    }
    write_json(results_dir / "train_log.json", log)
    print(f"{run_id}: train_loss={log['train_loss']:.4f} val_loss={val_loss:.4f} "
          f"steps={result.global_step} time={log['train_runtime_s']:.0f}s -> {weights_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
