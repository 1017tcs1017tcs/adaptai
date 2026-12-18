import json
import sys
from types import SimpleNamespace

import pytest

from adaptai import bench_infer as bench
from adaptai.scoring import load_tokenizer

SMALL = ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2")


@pytest.mark.network
def test_fixed_workload_and_cost(monkeypatch):
    tok = load_tokenizer(*SMALL)
    prompts = bench.build_workload(tok)
    assert len(prompts) == 1051 and all(len(p) == 256 for p in prompts)
    assert len(set(tuple(p) for p in prompts)) == len(prompts)
    assert not set(tok.all_special_ids).intersection(t for p in prompts for t in p)
    assert prompts[:2] == bench.build_workload(tok, n=2)
    batch_sizes = []
    now = 0

    def generate(batch):
        nonlocal now
        batch_sizes.append(len(batch))
        now += 3600 if len(batch) == 1000 else len(batch_sizes)
        return [256] * len(batch)

    monkeypatch.setattr(bench.time, "perf_counter", lambda: now)
    measured = bench.measure_workload(generate, prompts)
    assert batch_sizes == [1, 1000] + [1] * 50
    assert measured["offline"]["wall_time_s"] == 3600
    assert measured["offline"]["usd_per_1000_requests"] == 0.71
    assert measured["offline"]["output_tokens_per_s"] == pytest.approx(256000 / 3600)
    assert measured["latency"]["p50_s"] == 27.5 and measured["latency"]["p95_s"] == pytest.approx(49.55)
    with pytest.raises(ValueError, match="256 generated"):
        bench.measure_workload(lambda batch: [255] * len(batch), prompts)


@pytest.mark.network
def test_hf_generates_past_native_eos():
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(SMALL[0], revision=SMALL[1]).eval()
    eos = model.config.eos_token_id
    # Make every decoding step emit native EOS, including the first one.
    model.generation_config.suppress_tokens = [i for i in range(model.config.vocab_size) if i != eos]
    generate = bench._hf_runner(model, eos, batch_size=2, output_tokens=3)
    assert generate([[123, 456], [33, 44], [55, 66]]) == [3, 3, 3]


@pytest.mark.parametrize("unmerged", [False, True])
def test_vllm_arguments(monkeypatch, tmp_path, unmerged):
    calls = {}

    class Engine:
        def __init__(self, **kwargs):
            calls["engine"] = kwargs

        def generate(self, prompts, params, **kwargs):
            calls["generate"] = (prompts, params, kwargs)
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[9] * 256)]) for _ in prompts]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, "vllm.lora.request", SimpleNamespace(LoRARequest=lambda *args: args))
    (tmp_path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": SMALL[0]}))
    generate = bench._vllm_runner(*SMALL, tmp_path if unmerged else None)
    prompts = [[5] * 256] * 2
    assert generate(prompts) == [256, 256]
    assert calls["engine"]["enable_lora"] == unmerged and not calls["engine"]["enable_prefix_caching"]
    assert calls["engine"]["dtype"] == "bfloat16" and calls["engine"]["max_model_len"] == 512
    passed, params, kwargs = calls["generate"]
    assert passed == [{"prompt_token_ids": p} for p in prompts]
    assert params == {"temperature": 0, "max_tokens": 256, "ignore_eos": True, "detokenize": False}
    assert kwargs["lora_request"] == (("s7_lora", 1, str(tmp_path.resolve())) if unmerged else None)


def test_nf4_cli_uses_as_trained_loader(monkeypatch, tmp_path):
    monkeypatch.setenv("ADAPTAI_VARIANT", "smollm2_1p7b")
    (tmp_path / "adapter_config.json").write_text("{}")
    calls = []
    monkeypatch.setattr(bench, "load_tokenizer", lambda *args: SimpleNamespace(pad_token_id=0))
    monkeypatch.setattr(bench, "build_workload", lambda tok: "workload")
    monkeypatch.setattr(bench, "load_eval_model", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr(bench, "_hf_runner", lambda model, pad, batch: ("hf", pad, batch))
    monkeypatch.setattr(bench, "measure_workload", lambda runner, workload: {"tested": [runner, workload]})
    monkeypatch.setattr(bench, "version", lambda name: "test")
    out = tmp_path / "test.json"
    bench.main(["--form", "qlora", "--model-dir", str(tmp_path), "--hf-batch-size", "8", "--out", str(out)])
    data = json.loads(out.read_text())
    assert data["engine"] == "hf" and data["quantization"]["bnb_4bit_quant_type"] == "nf4"
    assert data["tested"] == [["hf", 0, 8], "workload"]
    assert calls == [(("HuggingFaceTB/SmolLM2-1.7B", data["base_revision"]), {"nf4": True, "adapter": tmp_path.resolve()})]
