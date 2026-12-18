"""S3: training plumbing on a tiny random Qwen2 model (CPU, 2 optimizer steps)."""
import json

import pytest

from adaptai.train import format_lr, make_run_id, total_optimizer_steps


def test_run_ids():
    assert format_lr(2e-4) == "2e-4" and format_lr(1e-5) == "1e-5" and format_lr(5e-6) == "5e-6"
    # Edge-extension points (half or double a grid LR) must not be rounded into another LR's name.
    assert format_lr(2.5e-6) == "2.5e-6" and format_lr(2.5e-5) == "2.5e-5" and format_lr(1e-3) == "1e-3"
    assert make_run_id("full", 2.5e-6, 0, None, None, 16) == "full_lr2.5e-6_s0"
    assert make_run_id("qlora", 2e-4, 2, None, None, 16) == "qlora_lr2e-4_s2"
    assert make_run_id("lora", 2e-4, 1, 64, "all", 16) == "lora_lr2e-4_s1_r64_all"
    assert make_run_id("lora", 2e-4, 1, 16, "attn", 16) == "lora_lr2e-4_s1_r16_attn"
    assert make_run_id("full", 1e-5, 3, None, None, 16) == "full_lr1e-5_s3"


def test_protocol_step_count():
    # 6,973 examples, micro 8, accum 4, 3 epochs -> 872 micro-batches -> 218 steps/epoch -> 654.
    assert total_optimizer_steps(6973, 8, 4, 3, -1) == 654
    assert total_optimizer_steps(6973, 8, 4, 3, 5) == 5


@pytest.fixture(autouse=True)
def cpu_training(monkeypatch):
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from adaptai.config import load_base_config
    from adaptai.data import load_tokenizer

    try:
        tokenizer = load_tokenizer(load_base_config())
    except OSError as exc:
        pytest.skip(f"Qwen tokenizer unavailable: {exc}")
    config = transformers.Qwen2Config(
        vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=1024, tie_word_embeddings=True,
    )
    path = tmp_path_factory.mktemp("tiny_qwen2")
    transformers.Qwen2ForCausalLM(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


@pytest.mark.network
@pytest.mark.parametrize("method", ["full", "lora"])
def test_two_step_training(tiny_model_dir, tmp_path, method):
    from adaptai.train import main

    rc = main([
        "--method", method, "--lr", "1e-4", "--seed", "0", "--model-path", str(tiny_model_dir),
        "--limit", "8", "--max-steps", "2", "--micro-batch", "2", "--save-steps", "1000",
        "--results-root", str(tmp_path / "results"), "--models-root", str(tmp_path / "models"),
    ])
    assert rc == 0
    run_id = f"smoke_{method}_lr1e-4_s0"
    log = json.loads((tmp_path / "results" / run_id / "train_log.json").read_text())
    assert log["smoke"] and log["optimizer_steps"] == 2 and log["effective_batch"] == 32
    assert log["val_loss"] > 0
    assert log["steps_this_process"] == 2 and log["sec_per_step"] > 0
    weights = tmp_path / "models" / run_id / ("model" if method == "full" else "adapter")
    assert (weights / ("model.safetensors" if method == "full" else "adapter_model.safetensors")).exists()
    if method == "lora":
        assert log["trainable_params"] < log["total_params"] and log["adapter"]["rank"] == 16


@pytest.mark.network
def test_lora_export_merges_adapter(tiny_model_dir, tmp_path):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from adaptai.export import main as export_main
    from adaptai.train import main as train_main

    common = ["--results-root", str(tmp_path / "results"), "--models-root", str(tmp_path / "models")]
    assert train_main(["--method", "lora", "--lr", "1e-2", "--seed", "0", "--model-path", str(tiny_model_dir),
                       "--limit", "8", "--max-steps", "2", "--micro-batch", "2", "--save-steps", "1000", *common]) == 0
    run_id = "smoke_lora_lr1e-2_s0"
    assert export_main(["--run", run_id, *common]) == 0

    merged_dir = tmp_path / "models" / run_id / "model"
    merged = AutoModelForCausalLM.from_pretrained(merged_dir, dtype=torch.float32).eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_dir, dtype=torch.float32)
    unmerged = PeftModel.from_pretrained(base, tmp_path / "models" / run_id / "adapter").eval()
    ids = torch.tensor([[1, 50, 900, 7, 42, 3]])
    with torch.no_grad():
        a, b = merged(input_ids=ids).logits, unmerged(input_ids=ids).logits
    assert torch.allclose(a, b, atol=5e-2)  # merged weights are stored in bf16
    assert (merged_dir / "tokenizer_config.json").exists()
    assert json.loads((tmp_path / "results" / run_id / "export.json").read_text())["base"] == "bf16"
