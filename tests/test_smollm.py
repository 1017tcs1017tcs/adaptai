"""CPU checks against both pinned 135M siblings and the registered 1.7B architectures."""
import hashlib
import json

import pytest

from adaptai.config import load_base_config
from adaptai.data import CausalLMCollator, clean_solution, get_splits, tokenize_example
from adaptai.eval_gsm8k import PLAIN_STOPS, cut_at_stop_strings, generation_context, stop_token_ids
from adaptai.eval_mmlu import build_prompt, fitting_shot_count, load_shot_counts
from adaptai.prompts import render_prompt
from adaptai.scoring import load_tokenizer, native_eos_id
from adaptai.train import TARGET_SETS, build_model, count_parameters, verify_lora_targets

SMALL = [
    ("smollm2_1p7b", "HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"),
    ("smollm_1p7b", "HuggingFaceTB/SmolLM-135M", "1d461723eec654e65efdc40cf49301c89c0c92f4"),
]


@pytest.fixture(params=SMALL, ids=[s[0] for s in SMALL])
def sibling(request, monkeypatch):
    variant, model_id, revision = request.param
    monkeypatch.setenv("ADAPTAI_VARIANT", variant)
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "1")
    return load_base_config(), model_id, revision


@pytest.mark.network
def test_plain_tokens_and_frozen_context(sibling):
    from adaptai.data import load_tokenizer as registered_tokenizer

    cfg, model_id, revision = sibling
    tok = load_tokenizer(model_id, revision)
    registered = registered_tokenizer(cfg)
    assert tok.get_vocab() == registered.get_vocab()
    assert native_eos_id(tok) == tok.pad_token_id == tok.unk_token_id == 0
    assert stop_token_ids(tok, "plain") == [0]
    q, a = "  How many? ", "2 + 2 = <<2+2=4>>4.\n#### 4"
    prompt = render_prompt(tok, q)
    assert prompt == "Question: How many?\nAnswer:"
    row = tokenize_example(tok, q, a, 512, cfg)
    ids = tok(prompt, add_special_tokens=False).input_ids
    target = " " + clean_solution(a)
    joint = tok(prompt + target + tok.eos_token, add_special_tokens=False).input_ids
    assert row["input_ids"] == joint
    assert row["labels"] == [-100] * len(ids) + joint[len(ids):]
    assert tok.decode(row["labels"][len(ids):-1]) == target
    batch = CausalLMCollator(tok.pad_token_id, len(joint) + 2)([row])
    assert batch["input_ids"][0, -3:].tolist() == [0, 0, 0]
    assert batch["labels"][0, -3:].tolist() == [0, -100, -100]
    assert batch["attention_mask"][0, -3:].tolist() == [1, 0, 0]
    counts = [k for subject in load_shot_counts(cfg).values() for k in subject]
    assert len(counts) == 3740
    assert sum(k < 5 for k in counts) == (0 if cfg["model"]["context_length"] == 8192 else 369)

    q = {"question": "Target?", "choices": ["a", "b", "c", "d"], "answer": 0}
    shots = [dict(q, question=f"Demo {n}? " + "long " * 48) for n in range(5)]
    cap = len(tok(build_prompt("math", shots[:2], q), add_special_tokens=False).input_ids)
    assert fitting_shot_count(tok, "math", shots, q, cap) == 2
    with pytest.raises(ValueError, match="question alone"):
        fitting_shot_count(tok, "math", shots, q, 1)


@pytest.mark.network
def test_registered_lora_placement(sibling):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg, _, _ = sibling
    pin = cfg["model"]
    conf = AutoConfig.from_pretrained(pin["id"], revision=pin["revision"])
    assert conf.max_position_embeddings == pin["context_length"]
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(conf)
        assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
        assert set(cfg["adapter"]["target_modules"]) == set(TARGET_SETS["all"])
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=TARGET_SETS["all"]))
    verify_lora_targets(model, TARGET_SETS["all"], 16)
    assert sum(hasattr(m, "lora_A") for m in model.modules()) == 7 * conf.num_hidden_layers == 168
    assert count_parameters(model)[0] == 18_087_936


@pytest.mark.network
def test_two_steps_merge_reload(sibling, tmp_path):
    import torch
    from transformers import AutoModelForCausalLM
    from adaptai.export import main as export_model

    cfg, model_id, revision = sibling
    torch.manual_seed(0)
    tok = load_tokenizer(model_id, revision)
    rows = [tokenize_example(tok, "How many?", "Two apples.\n#### 2", 64, cfg),
            tokenize_example(tok, "One plus one?", "1 + 1 = 2.\n#### 2", 64, cfg)]
    batch = CausalLMCollator(tok.pad_token_id)(rows)
    model = build_model("lora", cfg, model_id, revision, 16, 32, TARGET_SETS["all"], False)
    assert next(model.parameters()).device.type == "cpu"
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4)
    losses = []
    model.train()
    for _ in range(2):
        optimizer.zero_grad()
        loss = model(**batch).loss
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert all(torch.isfinite(torch.tensor(losses)))
    assert all(torch.count_nonzero(p) for n, p in model.named_parameters() if ".lora_B." in n)
    adapter = tmp_path / "models" / "smoke" / "adapter"
    model.save_pretrained(adapter)
    results = tmp_path / "results" / "smoke"
    results.mkdir(parents=True)
    (results / "train_log.json").write_text(json.dumps({"method": "lora", "model": model_id, "revision": revision,
                                                        "weights_dir": str(adapter)}))
    assert export_model(["--run", "smoke", "--models-root", str(tmp_path / "models"),
                         "--results-root", str(results.parent)]) == 0
    merged_path = adapter.parent / "model"
    merged = AutoModelForCausalLM.from_pretrained(merged_path, dtype=torch.bfloat16).eval()
    assert not any("lora_" in n for n, _ in merged.named_parameters())
    # Check each saved projection against W + (alpha/r) BA, rounded to the bf16 export dtype.
    # An unmerged adapter uses separate matmuls, with their own intermediate roundoff.
    with torch.no_grad():
        for name, layer in model.get_base_model().named_modules():
            if hasattr(layer, "lora_A"):
                weight = layer.get_base_layer().weight
                delta = layer.scaling["default"] * (layer.lora_B["default"].weight @ layer.lora_A["default"].weight)
                assert torch.equal(merged.get_submodule(name).weight, (weight.float() + delta).to(weight.dtype))
        assert torch.equal(model.get_input_embeddings().weight, merged.get_input_embeddings().weight)
        assert merged.get_input_embeddings().weight is merged.get_output_embeddings().weight
    assert load_tokenizer(merged_path).pad_token_id == tok.pad_token_id
    with torch.inference_mode():
        before = model.eval()(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.float()
        after = merged(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.float()
    error = (before - after).abs()
    assert torch.isfinite(after).all()
    print(model_id, "step losses", losses, "merged logit mean/max absolute error", error.mean().item(), error.max().item())


@pytest.mark.network
def test_three_gsm8k_generations(sibling, tmp_path):
    from adaptai.eval_gsm8k import main

    cfg, model_id, revision = sibling
    assert main(["--model", model_id, "--revision", revision, "--engine", "hf", "--device", "cpu",
                 "--split", "val", "--limit", "3", "--out", str(tmp_path)]) == 0
    rows = [json.loads(line) for line in (tmp_path / "predictions.jsonl").read_text().splitlines()]
    assert [r["question"] for r in rows] == list(get_splits(cfg)["val"][:3]["question"])
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["prompt_format"] == "0_shot_plain_text" and metrics["stop_ids"] == [0]
    assert metrics["stop_strings"] == PLAIN_STOPS
    for row in rows:
        assert "\nQuestion:" not in row["response"]
        assert row["stop_reason"] in ("stop_string", "eos", "length")
        assert row["truncated"] == (row["stop_reason"] == "length")
        assert row["n_output_tokens"] <= 512
    print(model_id, [(r["response"], r["stop_reason"]) for r in rows])


def test_vllm_uses_the_same_plain_stops(monkeypatch):
    import sys
    from types import SimpleNamespace
    from transformers import AutoConfig
    from adaptai.eval_gsm8k import generate_vllm

    seen = {}

    class Engine:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def generate(self, inputs, params):
            seen.update(params)
            assert inputs == [{"prompt_token_ids": [1, 2]}]
            gen = SimpleNamespace(text="hi Question: ok\nQuestion: next", token_ids=[42],
                                  finish_reason="stop", stop_reason="\nQuestion:")
            return [SimpleNamespace(outputs=[gen])]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=dict))
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *a, **k: SimpleNamespace(max_position_embeddings=2048))
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: text.split())
    result, = generate_vllm("base", "pin", [[1, 2]], [0], 512, PLAIN_STOPS, tokenizer)
    assert seen["max_model_len"] == 2048 and seen["stop"] == PLAIN_STOPS and seen["stop_token_ids"] == [0]
    assert result == {"response": "hi Question: ok", "n_output_tokens": 3, "truncated": False, "stop_reason": "stop_string"}


@pytest.mark.network
def test_hf_stops_each_row_at_eos_or_literal(monkeypatch):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from adaptai.eval_gsm8k import generate_with_model

    _, model_id, pin = SMALL[0]
    tok = load_tokenizer(model_id, pin)
    lm = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                                     num_hidden_layers=1, num_attention_heads=2)).eval()
    script = tok.encode(" inline Question: stays\nQuestion: discarded text", add_special_tokens=False)
    calls = []

    def force_tokens(ids, scores):
        step = len(calls)
        calls.append(step)
        scores.fill_(float("-inf"))
        scores[0, tok.eos_token_id] = 0
        scores[1, script[step]] = 0
        return scores

    original = lm.generate
    monkeypatch.setattr(lm, "generate", lambda **kw: original(logits_processor=[force_tokens], **kw))
    rows = generate_with_model(lm, tok, [[10, 11], [12]], [0], 32, 2, PLAIN_STOPS)
    assert [(r["response"], r["stop_reason"]) for r in rows] == [("", "eos"), (" inline Question: stays", "stop_string")]
    assert len(calls) < len(script) and all(not row["truncated"] for row in rows)


@pytest.mark.network
def test_s35_uses_registered_plain_inputs(monkeypatch, tmp_path):
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM
    from adaptai import data, eval_gsm8k, export

    variant, model_id, pin = SMALL[0]
    monkeypatch.setenv("ADAPTAI_VARIANT", variant)
    cfg = load_base_config()
    tok = load_tokenizer(model_id, pin)
    monkeypatch.setattr(data, "load_tokenizer", lambda cfg: tok)
    val = Dataset.from_dict({"question": ["One plus three?"], "answer": ["1 + 3 = 4.\n#### 4"]})
    monkeypatch.setattr(data, "get_splits", lambda cfg: {"val": val})
    monkeypatch.setattr(export, "N_CHECK_EXAMPLES", 1)
    monkeypatch.setattr(export, "GSM8K_CHECK_N", 1)
    class Dummy:
        def eval(self):
            return self

    reference, candidate = Dummy(), Dummy()
    monkeypatch.setattr(export, "load_nf4_base", lambda *a: reference)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: candidate)
    def teacher(model, seqs):
        assert seqs == [tokenize_example(tok, val[0]["question"], val[0]["answer"], 512, cfg)["input_ids"]]
        return [torch.tensor([[1.0, 0.0 if model is reference else 0.1]])]
    monkeypatch.setattr(export, "_teacher_forced_logits", teacher)
    seen = []
    def generate(model, tokenizer, prompts, stops, cap, batch, strings):
        seen.append(model)
        assert prompts == [tok.encode("Question: One plus three?\nAnswer:", add_special_tokens=False)]
        assert (stops, cap, batch, strings) == ([0], 512, 32, PLAIN_STOPS)
        return [{"response": "#### 4", "n_output_tokens": 3, "truncated": False}]
    monkeypatch.setattr(eval_gsm8k, "generate_with_model", generate)
    assert export.run_check(cfg, model_id, pin, None, tmp_path)["passed"]
    assert seen == [reference, candidate]


def test_invalid_native_eos():
    from types import SimpleNamespace

    class Tokenizer(SimpleNamespace):
        def __len__(self):
            return 3

    for eos in (-1, None, 3, 2):
        tokenizer = Tokenizer(eos_token_id=eos, eos_token="<eos>", convert_ids_to_tokens=lambda i: "ordinary")
        with pytest.raises(ValueError, match="Invalid native EOS"):
            native_eos_id(tokenizer)


def test_plain_stops_and_context():
    assert cut_at_stop_strings("literal Question: here\nQuestion: next", PLAIN_STOPS) == ("literal Question: here", True)
    assert generation_context(8192, [[1] * 1800], 512) == 2312
    with pytest.raises(ValueError, match="needs 2312"):
        generation_context(2048, [[1] * 1800], 512)


@pytest.mark.network
def test_registered_qwen_bytes(monkeypatch):
    from adaptai.data import load_tokenizer as registered_tokenizer

    # SHA-256 of UTF-8 prompt and canonical JSON {input_ids, labels}, recorded in the reference fixtures below.
    monkeypatch.delenv("ADAPTAI_VARIANT", raising=False)
    cfg = load_base_config()
    tok = registered_tokenizer(cfg)
    cases = [
        ("  What is 2 + 2?  ", "2 + 2 = <<2+2=4>>4.\n#### 4",
         "389fd8b785f99ea0814b807cfb8b7dd038d5b713e650ef60c1b935d46b1d7f27",
         "623542e1d74be4292520d3229b1fda27c455b4c4d6d176faf55e5c1e0bf20c6d"),
        ("Ana’s bag costs $1.50. How much for two?", "Twice 1.50 is 3.\n#### 3",
         "30b1bba3893091d2668e16ad52f4fdbd2fda11ba14205308777630458c71fe9b",
         "ec307a8d32a78dae096c91ea4877116e87cfc4311fb2c0f3c17178cd0f2a47ea"),
        ("One more?\nThen one less?", "Start with −2 and finish at -2.\n#### -2",
         "68647400bf2f9935db38b438976077ca88c704125229531278eab576948e1edb",
         "6501412b0b0b70855d51b4853db0efae5e1e8cf95f01731465af48c52505b9b0"),
    ]
    for question, answer, prompt_sha, row_sha in cases:
        prompt = render_prompt(tok, question)
        row = tokenize_example(tok, question, answer, 512, cfg)
        packed = json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(prompt.encode()).hexdigest() == prompt_sha
        assert hashlib.sha256(packed).hexdigest() == row_sha
