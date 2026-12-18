"""Run the Pythia-70m portability check from the repo with PYTHONPATH=src."""
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["ACCELERATE_USE_CPU"] = "true"

import torch
import yaml
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, TrainingArguments

from adaptai import config, data, eval_gsm8k, export, scoring, train
from adaptai.eval_mmlu import answer_token_ids

MODEL = "EleutherAI/pythia-70m"
PIN = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
TARGETS = ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"]


def show_failure(label, operation):
    try:
        operation()
    except ValueError as err:
        print(f"{label}: {type(err).__name__}: {err}", flush=True)
    else:
        raise AssertionError(f"{label}: expected a failure in the original code")


def main():
    torch.set_num_threads(4)
    assert TrainingArguments().device.type == "cpu"
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        root = Path(tmp)
        config_dir = root / "configs"
        (config_dir / "variants").mkdir(parents=True)
        for name in ("base.yaml", "lora.yaml", "qlora.yaml"):
            (config_dir / name).symlink_to(config.CONFIG_DIR / name)
        overrides = {
            "model": {"id": MODEL, "revision": PIN},
            "end_of_turn": "<|endoftext|>",
            "training": {"effective_batch_size": 4},
            "adapter": {"target_modules": TARGETS},
        }
        (config_dir / "variants" / "smoke.yaml").write_text(yaml.safe_dump(overrides))
        config.CONFIG_DIR = config_dir
        os.environ["ADAPTAI_VARIANT"] = "smoke"
        cfg = config.load_base_config()
        tok = data.load_tokenizer(cfg)
        sample = data.get_splits(cfg)["train"][0]
        show_failure("chat", lambda: data.tokenize_example(tok, sample["question"], sample["answer"], 512))
        show_failure("EOS", lambda: data.end_of_turn_id(tok))
        base = AutoModelForCausalLM.from_pretrained(MODEL, revision=PIN)
        show_failure("LoRA", lambda: get_peft_model(base, LoraConfig(r=16, target_modules=train.TARGET_SETS["all"])))
        print("original stops", eval_gsm8k.stop_token_ids(tok), "EOS UNK PAD",
              tok.eos_token_id, tok.unk_token_id, tok.pad_token_id, flush=True)
        ids = tok("Answer:", add_special_tokens=False).input_ids
        letters = answer_token_ids(tok)
        optimized = scoring.next_token_logprobs(base.eval(), [ids], letters, tok.pad_token_id)[0]
        with torch.no_grad():
            direct = base(torch.tensor([ids])).logits[0, -1].float().log_softmax(-1)[letters]
        assert torch.allclose(torch.tensor(optimized), direct, atol=1e-5)
        del base

        # Process-local prototypes of the proposed production changes.
        clean = data.clean_solution
        data.render_prompt = lambda tokenizer, q: eval_gsm8k.fewshot_prompt("", q)
        data.clean_solution = lambda answer: " " + clean(answer)
        data.end_of_turn_id = lambda tokenizer, cfg=None: tokenizer.eos_token_id
        eval_gsm8k.stop_token_ids = lambda tokenizer: [tokenizer.eos_token_id]
        train.TARGET_SETS["all"] = cfg["adapter"]["target_modules"]
        row = data.tokenize_example(tok, sample["question"], sample["answer"], 512)
        prefix = data.render_prompt(tok, sample["question"])
        plen = len(tok(prefix, add_special_tokens=False).input_ids)
        assert row["labels"][:plen] == [-100] * plen
        assert row["labels"][-1] == tok.eos_token_id
        assert row["input_ids"][:-1] == tok(prefix + " " + clean(sample["answer"]), add_special_tokens=False).input_ids

        roots = ["--results-root", str(root / "results"), "--models-root", str(root / "models")]
        run = "cpu_lora"
        train.main(["--method", "lora", "--lr", "2e-4", "--seed", "0", "--limit", "8",
                    "--max-steps", "2", "--micro-batch", "2", "--run-id", run, *roots])
        log = json.loads((root / "results" / run / "train_log.json").read_text())
        assert log["optimizer_steps"] == 2
        from safetensors.torch import load_file

        weights = load_file(str(root / "models" / run / "adapter" / "adapter_model.safetensors"))
        b_matrices = [w for n, w in weights.items() if "lora_B" in n]
        assert len(b_matrices) == 24 and all(w.count_nonzero() for w in b_matrices)
        export.main(["--run", run, *roots])
        pred_dir = root / "evaluation"
        eval_gsm8k.main(["--model", str(root / "models" / run / "model"), "--engine", "hf",
                         "--device", "cpu", "--split", "val", "--plain", "--limit", "3",
                         "--batch-size", "3", "--out", str(pred_dir)])
        metrics = json.loads((pred_dir / "metrics.json").read_text())
        outputs = [json.loads(line) for line in (pred_dir / "predictions.jsonl").read_text().splitlines()]
        print("RESULT", json.dumps({
            "steps": log["optimizer_steps"], "train_loss": log["train_loss"], "val_loss": log["val_loss"],
            "trainable": log["trainable_params"], "total": log["total_params"],
            "cpu_train_seconds": log["train_runtime_s"], "updated_B_matrices": len(b_matrices),
            "gsm8k_n": metrics["n"], "flexible_correct": sum(r["correct_flexible"] for r in outputs),
            "strict_correct": sum(r["correct_strict"] for r in outputs),
            "output_tokens": [r["n_output_tokens"] for r in outputs],
            "parse_failures": sum(r["parse_fail"] for r in outputs),
            "truncated": sum(r["truncated"] for r in outputs),
            "max_new_tokens": metrics["max_new_tokens"], "hf_eval_seconds": metrics["wall_time_s"],
        }), flush=True)


if __name__ == "__main__":
    # Transformers can still select MPS on macOS with ACCELERATE_USE_CPU set.
    original_post_init = TrainingArguments.__post_init__

    def cpu_post_init(args):
        args.use_cpu = True
        original_post_init(args)

    with patch.object(TrainingArguments, "__post_init__", cpu_post_init):
        main()
