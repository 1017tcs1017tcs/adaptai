"""S7.1. Time optimizer updates on the variant's masked GSM8K rows, padded to 512.

ADAPTAI_VARIANT=smollm2_1p7b python -m adaptai.bench_train --method full
Pass --full-memory-fallback to EVERY method if the full-FT check selected micro 4.
--cpu-smoke runs two updates on the pinned SmolLM2-135M sibling.
"""
from __future__ import annotations

import argparse
import gc
import math
import statistics
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import torch
import yaml
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

from adaptai.config import REPO_ROOT, load_base_config, load_yaml, results_root, selected_lrs_relpath
from adaptai.data import CausalLMCollator, get_splits, tokenize_split
from adaptai.metamath import filtered_gsm8k
from adaptai.runinfo import run_metadata, write_json
from adaptai.scoring import load_tokenizer
from adaptai.select_lr import METHODS
from adaptai.train import build_model, count_parameters

LENGTH = 512
SMALL = ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2")


class TimedSteps(TrainerCallback):
    """Bracket whole optimizer updates, including data loading and accumulation."""

    def __init__(self, warmup, timed, cuda):
        self.warmup, self.end_step, self.cuda = warmup, warmup + timed, cuda
        self.elapsed = self.allocated = self.reserved = None

    def start(self):
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.start_time = time.perf_counter()

    def on_train_begin(self, args, state, control, **kwargs):
        if self.warmup == 0:
            self.start()

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.warmup:
            self.start()
        elif state.global_step == self.end_step:
            if self.cuda:
                torch.cuda.synchronize()
            self.elapsed = time.perf_counter() - self.start_time
            if self.cuda:
                self.allocated = torch.cuda.max_memory_allocated()
                self.reserved = torch.cuda.max_memory_reserved()


def _repetition(cfg, method, model_id, revision, dataset, tokenizer, settings, save_artifact):
    tr, adapter = cfg["training"], cfg["adapter"]
    cuda = settings["device"] == "cuda"
    set_seed(settings["seed"])
    model = build_model(method, cfg, model_id, revision, adapter["rank"], adapter["alpha"],
                        adapter["target_modules"], cuda)
    # PEFT counts both logical weights packed into each NF4 byte.
    trainable, total = count_parameters(model) if method == "full" else model.get_nb_trainable_parameters()
    timer = TimedSteps(settings["warmup_steps"], settings["timed_steps"], cuda)
    with tempfile.TemporaryDirectory() as tmp:
        args = TrainingArguments(
            output_dir=tmp, max_steps=timer.end_step, per_device_train_batch_size=settings["micro_batch"],
            gradient_accumulation_steps=settings["grad_accum"], learning_rate=settings["lr"],
            lr_scheduler_type=tr["lr_scheduler_type"], warmup_steps=settings["lr_warmup_steps"],
            optim=settings["optimizer"], adam_beta1=tr["betas"][0], adam_beta2=tr["betas"][1],
            adam_epsilon=tr["epsilon"], weight_decay=tr["weight_decay"], max_grad_norm=tr["max_grad_norm"],
            use_cpu=not cuda, bf16=settings["bf16"], gradient_checkpointing=tr["gradient_checkpointing"],
            gradient_checkpointing_kwargs=tr["gradient_checkpointing_kwargs"], seed=settings["seed"],
            data_seed=settings["seed"], logging_strategy="no", save_strategy="no", eval_strategy="no",
            disable_tqdm=True, remove_unused_columns=False, report_to="none", skip_memory_metrics=True,
        )
        trainer = Trainer(model=model, args=args, train_dataset=dataset, callbacks=[timer],
                          data_collator=CausalLMCollator(tokenizer.pad_token_id, pad_to_length=LENGTH))
        if args.world_size != 1 or args.n_gpu > 1 or args.device.type != settings["device"]:
            raise ValueError("Run S7.1 on a single visible device matching the requested benchmark.")
        steps = trainer.train().global_step
        if steps != timer.end_step or timer.elapsed is None:
            raise RuntimeError(f"Timing window failed to complete ({steps} optimizer steps)")
        size = None
        if save_artifact:
            # Same deliverable as train.py. Measure the actual serialized bytes outside the timer.
            folder = Path(tmp) / ("model" if method == "full" else "adapter")
            if method == "full":
                model.to(torch.bfloat16)
            model.save_pretrained(folder)
            tokenizer.save_pretrained(folder)
            size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    seconds = timer.elapsed / settings["timed_steps"]
    row = {"elapsed_s": timer.elapsed, "sec_per_step": seconds,
           "tokens_per_s": settings["effective_batch"] * LENGTH / seconds,
           "peak_allocated_bytes": timer.allocated, "peak_reserved_bytes": timer.reserved}
    return row, trainable, total, size


def benchmark_train(method, *, full_memory_fallback=False, cpu_smoke=False):
    """Return a JSON-ready S7.1 result for the active variant."""
    if method not in METHODS:
        raise ValueError(f"Unknown training method: {method}")
    if cpu_smoke and (method == "qlora" or full_memory_fallback):
        raise ValueError("The CPU smoke supports full/LoRA at batch 1.")
    if not cpu_smoke and not torch.cuda.is_available():
        raise ValueError("S7.1 requires CUDA. Use --cpu-smoke for the two-step CPU check.")
    cfg = load_base_config()
    tr = cfg["training"]
    model_id, revision = SMALL if cpu_smoke else (cfg["model"]["id"], cfg["model"]["revision"])
    micro = 1 if cpu_smoke else (4 if full_memory_fallback else tr["micro_batch_size"])
    effective = 1 if cpu_smoke else tr["effective_batch_size"]
    warmup, timed, repetitions = (0, 2, 1) if cpu_smoke else (10, 50, 3)
    freeze = REPO_ROOT / selected_lrs_relpath()
    lr = yaml.safe_load(freeze.read_text())[method] if freeze.is_file() else None
    settings = {
        "device": "cpu" if cpu_smoke else "cuda", "cpu_smoke": cpu_smoke, "seed": tr["search_seed"],
        "sequence_length": LENGTH, "micro_batch": micro, "grad_accum": effective // micro,
        "effective_batch": effective, "full_memory_fallback": full_memory_fallback,
        "warmup_steps": warmup, "timed_steps": timed, "repetitions": repetitions,
        "optimizer": "adamw_torch" if cpu_smoke else tr["optimizer"], "betas": tr["betas"],
        "epsilon": tr["epsilon"], "weight_decay": tr["weight_decay"], "max_grad_norm": tr["max_grad_norm"],
        "lr": float(lr if lr is not None else load_yaml("lr_grids.yaml")[method][0]),
        "lr_source": "selected_lrs" if lr is not None else "first registered grid point",
        "lr_scheduler_type": tr["lr_scheduler_type"], "lr_warmup_steps": math.ceil(tr["warmup_ratio"] * (warmup + timed)),
        "bf16": tr["bf16"] and not cpu_smoke, "gradient_checkpointing": tr["gradient_checkpointing"],
        "gradient_checkpointing_kwargs": tr["gradient_checkpointing_kwargs"],
    }
    tokenizer = load_tokenizer(model_id, revision)
    if cpu_smoke:
        # The small base sibling always uses the plain prompt, including in an unscoped CPU check.
        cfg = {**cfg, "prompt_format": "plain", "end_of_turn": tokenizer.eos_token}
    splits = get_splits(cfg)
    rows = filtered_gsm8k(cfg, splits) if "gsm8k_filter" in cfg else splits["train"]
    n = effective * (warmup + timed)
    dataset = tokenize_split(tokenizer, rows.select(range(n)), LENGTH, cfg)
    runs = []
    for rep in range(repetitions):
        gc.collect()
        if not cpu_smoke:
            torch.cuda.empty_cache()
        row, trainable, total, size = _repetition(cfg, method, model_id, revision, dataset, tokenizer,
                                                  settings, save_artifact=rep == repetitions - 1)
        runs.append(row)
    summary = {}
    for key in ("sec_per_step", "tokens_per_s"):
        values = [r[key] for r in runs]
        summary[key] = {"mean": statistics.mean(values), "sample_std": statistics.stdev(values) if len(values) > 1 else None}
    for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
        summary[key] = max(r[key] for r in runs) if not cpu_smoke else None
    packages = {p: version(p) for p in ["accelerate", "peft"] + (["bitsandbytes"] if method == "qlora" else [])}
    return {
        "method": method, "model": model_id, "revision": revision, **settings,
        "dataset": {"id": cfg["gsm8k"]["id"], "revision": cfg["gsm8k"]["revision"],
                    "filter": cfg.get("gsm8k_filter"), "first_train_rows": n,
                    "prompt_format": cfg.get("prompt_format", "chat")},
        "tokens_counted": "padded input positions per optimizer update, including masked positions",
        "adapter": None if method == "full" else cfg["adapter"],
        "quantization": load_yaml("qlora.yaml")["quantization"] if method == "qlora" else None,
        "trainable_params": trainable, "total_params": total, "artifact_bytes": size,
        "artifact_contents": "bf16 model and tokenizer" if method == "full" else "unmerged adapter and tokenizer",
        "runs": runs, "summary": summary, "meta": run_metadata(cuda_version=torch.version.cuda, **packages),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--full-memory-fallback", action="store_true", help="use the measured micro-4 fallback for this method")
    p.add_argument("--cpu-smoke", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    result = benchmark_train(args.method, full_memory_fallback=args.full_memory_fallback, cpu_smoke=args.cpu_smoke)
    suffix = "_cpu_smoke" if args.cpu_smoke else ""
    out = args.out or results_root() / "bench" / f"train_{args.method}{suffix}.json"
    write_json(out, result)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
