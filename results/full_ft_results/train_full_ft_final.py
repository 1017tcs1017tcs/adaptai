import argparse
import math
import json
from pathlib import Path

import torch
from datasets import Dataset, load_from_disk
from huggingface_hub import snapshot_download
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForSeq2Seq,
    TrainingArguments,
    Trainer,
    set_seed
)

parser = argparse.ArgumentParser()
parser.add_argument("--pilot", action="store_true")
parser.add_argument("--train-data")
parser.add_argument("--val-data")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--lr", type=float, default=2e-5)
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--max-length", type=int, default=768)
parser.add_argument("--accum", type=int, default=4)
parser.add_argument("--max-steps", type=int, default=-1)
parser.add_argument("--save-steps", type=int, default=100)
parser.add_argument("--output", required=True)
parser.add_argument("--resume", default=None)
parser.add_argument("--revision", default="main")
parser.add_argument("--search", action="store_true")
args = parser.parse_args()

set_seed(args.seed)

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

model_path = snapshot_download(
    MODEL_NAME,
    revision=args.revision,
    local_files_only=True
)

tokenizer = AutoTokenizer.from_pretrained(model_path)
tokenizer.padding_side = "right"

if args.pilot:
    data = load_from_disk("data/gsm8k_original")["train"]
    train_data = data.select(range(32))
    val_data = data.select(range(32, 48))
else:
    if not args.train_data or not args.val_data:
        raise ValueError("Final dataset paths are required.")
    train_data = load_from_disk(args.train_data)
    val_data = load_from_disk(args.val_data)

def prepare(data):
    rows = []

    for example in data:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": example["question"]}],
            tokenize=True,
            add_generation_prompt=True
        )

        if hasattr(prompt, "input_ids"):
            prompt = prompt.input_ids

        answer = tokenizer(
            example["answer"],
            add_special_tokens=False
        )["input_ids"] + [tokenizer.eos_token_id]

        ids = prompt + answer
        labels = [-100] * len(prompt) + answer

        if len(ids) > args.max_length:
            raise ValueError("Sequence exceeds maximum length.")

        rows.append({
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
            "labels": labels
        })

    return Dataset.from_list(rows)

train_data = prepare(train_data)
val_data = prepare(val_data)

print("Training examples:", len(train_data))
print("Validation examples:", len(val_data))

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype=torch.float32
).to("cuda")

model.config.use_cache = False

trainable = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)
print("Trainable parameters:", trainable)

total_steps = (
    args.max_steps if args.max_steps > 0
    else math.ceil(len(train_data) / args.accum) * args.epochs
)

training_args = TrainingArguments(
    output_dir=args.output,
    num_train_epochs=args.epochs,
    max_steps=args.max_steps,
    learning_rate=args.lr,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=args.accum,
    gradient_checkpointing=True,
    bf16=True,
    optim="adamw_8bit",
    lr_scheduler_type="linear",
    warmup_steps=math.ceil(total_steps * 0.03),
    max_grad_norm=1.0,
    logging_steps=1 if args.pilot else 10,
    eval_strategy="steps",
    eval_steps=args.save_steps,
    save_strategy="no" if args.search else "steps",
    save_steps=args.save_steps,
    save_total_limit=2,
    prediction_loss_only=True,
    seed=args.seed,
    data_seed=args.seed,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=val_data,
    processing_class=tokenizer,
    data_collator=DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        label_pad_token_id=-100
    )
)

torch.cuda.reset_peak_memory_stats()

result = trainer.train(
    resume_from_checkpoint=args.resume
)

final_eval = trainer.evaluate()

final_dir = Path(args.output) / "final_model"
trainer.save_model(str(final_dir))
tokenizer.save_pretrained(str(final_dir))

metrics = dict(result.metrics)
metrics.update(final_eval)
metrics["peak_gpu_reserved_gib"] = (
    torch.cuda.max_memory_reserved() / 1024**3
)

metrics["peak_gpu_memory_gib"] = (
    torch.cuda.max_memory_allocated() / 1024**3
)
metrics["model_revision"] = Path(model_path).name
metrics["trainable_parameters"] = trainable
metrics["configuration"] = vars(args)

output = Path(args.output)
output.mkdir(parents=True, exist_ok=True)

(output / "metrics.json").write_text(
    json.dumps(metrics, indent=2)
)

(output / "training_history.json").write_text(
    json.dumps(trainer.state.log_history, indent=2)
)

print("Training completed successfully!")
print(json.dumps(metrics, indent=2))
