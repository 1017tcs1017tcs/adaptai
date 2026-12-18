"""S7.1 CPU integration, including the actual tensors passed to SmolLM2."""
import json
from types import SimpleNamespace

import pytest

from adaptai import bench_train as bench


@pytest.mark.network
def test_smollm2_two_timed_updates(monkeypatch, tmp_path):
    monkeypatch.setenv("ADAPTAI_VARIANT", "smollm2_1p7b")
    batches = []
    collator = bench.CausalLMCollator

    class ObserveBatch(collator):
        def __call__(self, features):
            batch = super().__call__(features)
            batches.append(tuple(batch["input_ids"].shape))
            assert self.pad_to_length == 512
            padding = batch["attention_mask"] == 0
            assert padding.any() and (batch["labels"][padding] == -100).all()
            assert (batch["input_ids"][padding] == self.pad_token_id).all()
            return batch

    monkeypatch.setattr(bench, "CausalLMCollator", ObserveBatch)
    out = tmp_path / "bench.json"
    assert bench.main(["--method", "full", "--cpu-smoke", "--out", str(out)]) == 0
    run = json.loads(out.read_text())
    assert batches == [(1, 512), (1, 512)]
    assert run["model"] == "HuggingFaceTB/SmolLM2-135M"
    assert run["timed_steps"] == 2 and run["warmup_steps"] == 0 and run["cpu_smoke"]
    assert run["trainable_params"] == run["total_params"] == 134515008
    assert run["artifact_bytes"] >= 2 * run["trainable_params"]
    assert run["device"] == "cpu" and run["optimizer"] == "adamw_torch"
    assert run["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert run["meta"]["git_commit"] and run["meta"]["torch"] and run["meta"]["variant"] == "smollm2_1p7b"
    [sample] = run["runs"]
    assert sample["elapsed_s"] > 0
    assert sample["sec_per_step"] == pytest.approx(sample["elapsed_s"] / 2)
    assert sample["tokens_per_s"] == pytest.approx(2 * 512 / sample["elapsed_s"])
    assert run["summary"]["sec_per_step"] == {"mean": sample["sec_per_step"], "sample_std": None}
    assert sample["peak_reserved_bytes"] is None and sample["peak_allocated_bytes"] is None


@pytest.mark.parametrize("fallback,micro,accum", [(False, 8, 4), (True, 4, 8)])
def test_a100_protocol_through_cli(monkeypatch, tmp_path, fallback, micro, accum):
    monkeypatch.setenv("ADAPTAI_VARIANT", "smollm2_1p7b")
    monkeypatch.setattr(bench.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bench.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(bench, "run_metadata", lambda **extra: extra)
    monkeypatch.setattr(bench, "load_tokenizer", lambda *args: None)
    monkeypatch.setattr(bench, "get_splits", lambda cfg: {})
    monkeypatch.setattr(bench, "filtered_gsm8k", lambda *args: SimpleNamespace(select=lambda indices: indices))
    monkeypatch.setattr(bench, "tokenize_split", lambda tokenizer, rows, length, cfg: rows)
    saves = []

    def fake_rep(cfg, method, model_id, revision, dataset, tokenizer, settings, save_artifact):
        assert method == "lora" and model_id == "HuggingFaceTB/SmolLM2-1.7B"
        assert len(dataset) == (10 + 50) * 32
        assert (settings["warmup_steps"], settings["timed_steps"]) == (10, 50)
        assert (settings["micro_batch"], settings["grad_accum"]) == (micro, accum)
        assert settings["optimizer"] == "adamw_torch_fused" and settings["gradient_checkpointing"]
        assert settings["bf16"] and settings["full_memory_fallback"] == fallback
        saves.append(save_artifact)
        n = len(saves)
        row = {"sec_per_step": n, "tokens_per_s": n * 100, "peak_allocated_bytes": n, "peak_reserved_bytes": n + 1}
        return row, 10, 100, 20 if save_artifact else None

    monkeypatch.setattr(bench, "_repetition", fake_rep)
    out = tmp_path / "result.json"
    bench.main(["--method", "lora", "--out", str(out)] + (["--full-memory-fallback"] if fallback else []))
    summary = json.loads(out.read_text())["summary"]
    assert saves == [False, False, True]
    assert summary["sec_per_step"] == {"mean": 2, "sample_std": 1}
    assert summary["peak_allocated_bytes"] == 3 and summary["peak_reserved_bytes"] == 4


def test_gpu_timer_boundaries(monkeypatch):
    events = []
    for name in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(bench.torch.cuda, name, lambda name=name: events.append(name))
    ticks = iter([12.5, 20])
    monkeypatch.setattr(bench.time, "perf_counter", lambda: next(ticks))
    timer = bench.TimedSteps(10, 50, True)
    timer.on_train_begin(None, None, None)
    for step in range(1, 61):
        timer.on_step_end(None, SimpleNamespace(global_step=step), None)
        if step < 10:
            assert not events
    assert events == ["synchronize", "reset_peak_memory_stats", "synchronize", "max_memory_allocated", "max_memory_reserved"]
    assert timer.elapsed == 7.5
