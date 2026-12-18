"""Exercise two full AdamW steps with 512 live tokens per example before the GPU search."""
import argparse
import tempfile

import torch
from transformers import Trainer, TrainingArguments, set_seed

from adaptai.config import load_base_config, results_root
from adaptai.data import CausalLMCollator
from adaptai.runinfo import run_metadata, write_json
from adaptai.train import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("micro", type=int, choices=(8, 4))
    micro = parser.parse_args().micro
    cfg = load_base_config()
    tr = cfg["training"]
    set_seed(tr["search_seed"])
    if not torch.cuda.is_available():
        raise RuntimeError("The full FT memory check requires CUDA.")
    length = tr["max_sequence_length"]
    tokens = list(range(100, 100 + length))
    examples = [{"input_ids": tokens, "labels": tokens} for _ in range(2 * tr["effective_batch_size"])]
    model = build_model("full", cfg, cfg["model"]["id"], cfg["model"]["revision"], 0, 0, [], True)
    report = {"micro_batch": micro, "sequence_length": length, "effective_batch": tr["effective_batch_size"],
              "optimizer": tr["optimizer"], "meta": run_metadata()}
    torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory() as output:
        args = TrainingArguments(output_dir=output, per_device_train_batch_size=micro,
                                 gradient_accumulation_steps=tr["effective_batch_size"] // micro,
                                 max_steps=2, learning_rate=1e-5, optim=tr["optimizer"],
                                 bf16=tr["bf16"], gradient_checkpointing=tr["gradient_checkpointing"],
                                 gradient_checkpointing_kwargs=tr["gradient_checkpointing_kwargs"],
                                 max_grad_norm=tr["max_grad_norm"], weight_decay=tr["weight_decay"],
                                 save_strategy="no", report_to="none", remove_unused_columns=False)
        try:
            trainer = Trainer(model=model, args=args, train_dataset=examples, data_collator=CausalLMCollator(0, length))
            steps = trainer.train().global_step
            if steps != 2:
                raise RuntimeError(f"Expected two full optimizer steps, got {steps}")
            report.update(status="passed", steps=steps)
        except torch.OutOfMemoryError as err:
            report.update(status="out_of_memory", error=str(err))
    report.update(peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                  peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
    write_json(results_root() / f"memory_micro{micro}.json", report)
    print(report, flush=True)
    return 0 if report["status"] == "passed" else 42


if __name__ == "__main__":
    raise SystemExit(main())
