"""S3.5 fallback (plan §6, §8 Dec 6): --nf4 / --adapter plumbing in the three eval scripts, and the S5.3 guard.

The bitsandbytes path itself needs CUDA; the one test that loads a real NF4 model is skipped without it.
"""
import json
from pathlib import Path

import pytest
import torch

from adaptai import eval_gsm8k, eval_hellaswag, eval_mmlu, runinfo, scoring

QWEN = "Qwen/Qwen2.5-1.5B-Instruct"


@pytest.fixture
def adapter_dir(tmp_path) -> Path:
    path = tmp_path / "qlora_lr5e-5_s0" / "adapter"
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": QWEN, "peft_type": "LORA"}))
    return path


@pytest.fixture
def no_selected_lrs(monkeypatch):
    monkeypatch.setattr(runinfo, "SELECTED_LRS", "configs/does_not_exist.yaml")


class Loaded(Exception):
    """Raised by the fake loader so a test can stop main() right after the model would be loaded."""


@pytest.fixture
def fake_loader(monkeypatch):
    calls = []

    def load(model, revision=None, device=None, nf4=False, adapter=None):
        calls.append({"model": model, "revision": revision, "nf4": nf4, "adapter": adapter})
        raise Loaded

    monkeypatch.setattr(scoring, "load_eval_model", load)
    return calls


def _exit_code(main, argv) -> object:
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    return excinfo.value.code


# ----------------------------------------------------------------------------- argument checks (argparse: exit 2)
MAINS = {
    "gsm8k": (eval_gsm8k.main, ["--split", "val", "--engine", "hf"]),
    "mmlu": (eval_mmlu.main, []),
    "hellaswag": (eval_hellaswag.main, []),
}


@pytest.mark.parametrize("name", MAINS)
def test_adapter_requires_nf4(name, adapter_dir, tmp_path):
    main, extra = MAINS[name]
    assert _exit_code(main, ["--model", "base", "--out", str(tmp_path / "o"), "--adapter", str(adapter_dir), *extra]) == 2


@pytest.mark.parametrize("name", MAINS)
def test_nf4_loads_only_the_configured_base(name, tmp_path):
    main, extra = MAINS[name]
    assert _exit_code(main, ["--model", "models/x/model", "--out", str(tmp_path / "o"), "--nf4", *extra]) == 2


@pytest.mark.parametrize("name", MAINS)
def test_adapter_is_never_a_baseline(name, adapter_dir, tmp_path):
    main, extra = MAINS[name]
    argv = ["--model", "base", "--out", str(tmp_path / "o"), "--nf4", "--adapter", str(adapter_dir), "--baseline"]
    assert _exit_code(main, argv + extra) == 2


@pytest.mark.parametrize("name", MAINS)
def test_adapter_dir_must_hold_an_adapter(name, tmp_path):
    main, extra = MAINS[name]
    argv = ["--model", "base", "--out", str(tmp_path / "o"), "--nf4", "--adapter", str(tmp_path / "missing")]
    assert _exit_code(main, argv + extra) == 2


@pytest.mark.parametrize("flags", [["--nf4"], ["--nf4", "--adapter", "ADAPTER"]])
def test_gsm8k_fallback_needs_hf_engine(flags, adapter_dir, tmp_path):
    flags = [str(adapter_dir) if f == "ADAPTER" else f for f in flags]
    argv = ["--model", "base", "--split", "val", "--out", str(tmp_path / "o"), *flags]
    assert _exit_code(eval_gsm8k.main, argv) == 2  # default engine is vllm
    assert _exit_code(eval_gsm8k.main, argv + ["--engine", "vllm"]) == 2


def test_hf_gsm8k_batch_size_is_the_checks():
    assert eval_gsm8k.HF_BATCH_SIZE == 32


# ----------------------------------------------------------------------------- the S5.3 guard still applies
@pytest.mark.parametrize("name", MAINS)
def test_guard_blocks_final_eval_of_a_qlora_run(name, adapter_dir, tmp_path, no_selected_lrs, fake_loader):
    main, extra = MAINS[name]
    extra = ["--split", "test", "--engine", "hf"] if name == "gsm8k" else extra
    code = _exit_code(main, ["--model", "base", "--out", str(tmp_path / "o"), "--nf4", "--adapter", str(adapter_dir),
                             *extra])
    assert isinstance(code, str) and code.startswith("Refusing final evaluation")
    assert fake_loader == []  # refused before any model was loaded


def test_guard_exempts_the_nf4_base(tmp_path, no_selected_lrs, fake_loader, monkeypatch):
    monkeypatch.setattr(eval_mmlu, "load_tokenizer", lambda *a, **k: object())
    monkeypatch.setattr(eval_mmlu, "answer_token_ids", lambda tok: [362, 425, 356, 422])
    with pytest.raises(Loaded):
        eval_mmlu.main(["--model", "base", "--out", str(tmp_path / "o"), "--nf4", "--baseline"])
    assert fake_loader[0]["nf4"] and fake_loader[0]["adapter"] is None and fake_loader[0]["model"] == QWEN


# ----------------------------------------------------------------------------- plumbing to the shared loader
def test_mmlu_passes_nf4_and_adapter_to_the_loader(adapter_dir, tmp_path, fake_loader, monkeypatch):
    monkeypatch.setattr(eval_mmlu, "load_tokenizer", lambda *a, **k: object())
    monkeypatch.setattr(eval_mmlu, "answer_token_ids", lambda tok: [362, 425, 356, 422])
    with pytest.raises(Loaded):
        eval_mmlu.main(["--model", "base", "--out", str(tmp_path / "o"), "--nf4", "--adapter", str(adapter_dir),
                        "--limit-per-subject", "1"])
    assert fake_loader == [{"model": QWEN, "revision": fake_loader[0]["revision"], "nf4": True, "adapter": adapter_dir}]
    assert fake_loader[0]["revision"]  # the pinned revision from configs/base.yaml


def test_hellaswag_passes_nf4_and_adapter_to_the_loader(adapter_dir, tmp_path, fake_loader, monkeypatch):
    import datasets

    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: datasets.Dataset.from_dict({"x": [1, 2]}))
    monkeypatch.setattr(eval_hellaswag, "load_tokenizer", lambda *a, **k: object())
    with pytest.raises(Loaded):
        eval_hellaswag.main(["--model", "base", "--out", str(tmp_path / "o"), "--nf4", "--adapter", str(adapter_dir),
                             "--limit", "1"])
    assert fake_loader[0]["nf4"] and fake_loader[0]["adapter"] == adapter_dir


class FakeTokenizer:
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [1] * len(text.split())}

    def convert_tokens_to_ids(self, token):
        return {"<|im_end|>": 2, "<|endoftext|>": 3}[token]


def test_gsm8k_fallback_end_to_end_records_the_model_form(adapter_dir, tmp_path, monkeypatch):
    import datasets

    split = datasets.Dataset.from_dict({"question": ["q1 ?", "q2 ?"], "answer": ["x\n#### 18", "y\n#### 7"]})
    monkeypatch.setattr(eval_gsm8k, "get_splits", lambda cfg: {"train": split, "val": split, "test": split})
    monkeypatch.setattr(eval_gsm8k, "load_tokenizer", lambda *a, **k: FakeTokenizer())
    monkeypatch.setattr(eval_gsm8k, "render_prompt", lambda tok, q, fmt: q)
    loaded, generated = [], []
    monkeypatch.setattr(scoring, "load_eval_model",
                        lambda model, revision=None, device=None, nf4=False, adapter=None:
                        loaded.append((model, nf4, adapter)) or "LM")

    def fake_generate(lm, tokenizer, prompt_ids, stop_ids, max_new_tokens, batch_size, stop_strings=None):
        generated.append((lm, stop_ids, max_new_tokens, batch_size))
        return [{"response": "#### 18", "n_output_tokens": 3, "truncated": False},
                {"response": "#### 8", "n_output_tokens": 3, "truncated": False}]

    monkeypatch.setattr(eval_gsm8k, "generate_with_model", fake_generate)
    out = tmp_path / "gsm8k_val"
    assert eval_gsm8k.main(["--model", "base", "--split", "val", "--out", str(out), "--engine", "hf",
                            "--nf4", "--adapter", str(adapter_dir)]) == 0
    assert loaded == [(QWEN, True, adapter_dir)]
    assert generated == [("LM", [2, 3], 512, 32)]  # registered stops, 512 tokens, batch 32
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["model_form"] == "nf4+adapter (unmerged)" and metrics["adapter"] == str(adapter_dir)
    assert metrics["quantization"]["bnb_4bit_quant_type"] == "nf4" and metrics["quantization"]["bnb_4bit_use_double_quant"]
    assert metrics["engine"] == "hf" and metrics["hf_batch_size"] == 32 and metrics["baseline"] is False
    assert metrics["accuracy_flexible"] == 0.5 and metrics["decoding"] == "greedy"
    # The scripts recognise a finished as-trained eval by this exact line in metrics.json.
    assert '"model_form": "nf4+adapter (unmerged)"' in (out / "metrics.json").read_text()


# ----------------------------------------------------------------------------- helpers
def test_model_form_records():
    assert scoring.model_form() == {"model_form": "bf16", "adapter": None}
    assert scoring.model_form(dtype="fp32")["model_form"] == "fp32"
    nf4 = scoring.model_form(nf4=True)
    assert nf4["model_form"] == "nf4" and nf4["adapter"] is None and nf4["quantization"]["load_in_4bit"]
    both = scoring.model_form(nf4=True, adapter=Path("models/r/adapter"))
    assert both["model_form"] == "nf4+adapter (unmerged)" and both["adapter"] == "models/r/adapter"
    assert scoring.dtype_name("cpu") == "fp32" and scoring.dtype_name("cuda") == "bf16"
    assert scoring.dtype_name("cpu", engine="vllm") == "bf16"


def test_adapter_must_match_the_configured_base(adapter_dir, tmp_path):
    scoring.check_adapter_base(adapter_dir, QWEN)
    with pytest.raises(SystemExit):
        scoring.check_adapter_base(adapter_dir, "Qwen/Qwen2.5-1.5B")


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the CPU refusal")
def test_nf4_refuses_without_cuda():
    with pytest.raises(SystemExit):
        scoring.load_eval_model(QWEN, None, "cpu", nf4=True)


@pytest.mark.network
@pytest.mark.skipif(not torch.cuda.is_available(), reason="bitsandbytes NF4 needs CUDA")
def test_nf4_adapter_loads_unmerged_on_cuda(tmp_path):
    """GPU only: a tiny Qwen2 in NF4 with an unmerged LoRA adapter, scored through the shared loader."""
    transformers = pytest.importorskip("transformers")
    bnb = pytest.importorskip("bitsandbytes")
    peft = pytest.importorskip("peft")
    base_dir = tmp_path / "tiny"
    config = transformers.Qwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                      num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True)
    transformers.Qwen2ForCausalLM(config).save_pretrained(base_dir)
    lora = peft.get_peft_model(transformers.Qwen2ForCausalLM.from_pretrained(base_dir),
                               peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"],
                                               init_lora_weights=False))
    lora.peft_config["default"].base_model_name_or_path = str(base_dir)
    lora.save_pretrained(tmp_path / "adapter")
    lm = scoring.load_eval_model(str(base_dir), None, "cuda", nf4=True, adapter=tmp_path / "adapter")
    assert isinstance(lm, peft.PeftModel) and not lm.training
    assert any(isinstance(m, bnb.nn.Linear4bit) for m in lm.modules())
    assert any("lora_A" in n for n, _ in lm.named_parameters())  # still unmerged
    lp = scoring.next_token_logprobs(lm, [[1, 2, 3], [4, 5]], [7, 8], pad_id=0)
    assert len(lp) == 2 and all(len(row) == 2 for row in lp)


# ----------------------------------------------------------------------------- one-off pre-freeze test look
# Owner-approved deviation (plan §8, Dec 6, 12:35 p.m.): GSM8K test only, stamped in metrics.json.
def test_pre_freeze_check_only_with_test_split(tmp_path):
    for split in ("val", "train"):
        argv = ["--model", "m", "--split", split, "--out", str(tmp_path / "o"), "--pre-freeze-check"]
        assert _exit_code(eval_gsm8k.main, argv) == 2


@pytest.mark.parametrize("main", [eval_mmlu.main, eval_hellaswag.main])
def test_no_pre_freeze_override_for_mmlu_or_hellaswag(main, tmp_path):
    assert _exit_code(main, ["--model", "m", "--out", str(tmp_path / "o"), "--pre-freeze-check"]) == 2


def test_pre_freeze_check_bypasses_the_guard_and_is_stamped(adapter_dir, tmp_path, monkeypatch, no_selected_lrs,
                                                            capsys):
    import datasets

    split = datasets.Dataset.from_dict({"question": ["q1 ?"], "answer": ["x\n#### 18"]})
    monkeypatch.setattr(eval_gsm8k, "get_splits", lambda cfg: {"train": split, "val": split, "test": split})
    monkeypatch.setattr(eval_gsm8k, "load_tokenizer", lambda *a, **k: FakeTokenizer())
    monkeypatch.setattr(eval_gsm8k, "render_prompt", lambda tok, q, fmt: q)
    monkeypatch.setattr(scoring, "load_eval_model", lambda *a, **k: "LM")
    monkeypatch.setattr(eval_gsm8k, "generate_with_model", lambda *a, **k: [
        {"response": "#### 18", "n_output_tokens": 3, "truncated": False}])
    base = ["--model", "base", "--split", "test", "--engine", "hf", "--nf4", "--adapter", str(adapter_dir)]
    code = _exit_code(eval_gsm8k.main, base + ["--out", str(tmp_path / "blocked")])  # no flag: still refused
    assert isinstance(code, str) and code.startswith("Refusing final evaluation")
    out = tmp_path / "gsm8k_test_prefreeze"
    assert eval_gsm8k.main(base + ["--out", str(out), "--pre-freeze-check"]) == 0
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["pre_freeze_check"] is True and metrics["approval"] == "owner, plan §8 Dec 6 12:35 p.m."
    assert metrics["task"] == "gsm8k_test" and metrics["model_form"] == "nf4+adapter (unmerged)"
    assert "WARNING: pre-freeze" in capsys.readouterr().err


def test_registered_test_eval_is_not_stamped(tmp_path, monkeypatch):
    import datasets

    split = datasets.Dataset.from_dict({"question": ["q1 ?"], "answer": ["x\n#### 18"]})
    monkeypatch.setattr(eval_gsm8k, "get_splits", lambda cfg: {"train": split, "val": split, "test": split})
    monkeypatch.setattr(eval_gsm8k, "load_tokenizer", lambda *a, **k: FakeTokenizer())
    monkeypatch.setattr(eval_gsm8k, "render_prompt", lambda tok, q, fmt: q)
    monkeypatch.setattr(scoring, "load_eval_model", lambda *a, **k: "LM")
    monkeypatch.setattr(eval_gsm8k, "generate_with_model", lambda *a, **k: [
        {"response": "#### 18", "n_output_tokens": 3, "truncated": False}])
    out = tmp_path / "gsm8k_test_hf"
    assert eval_gsm8k.main(["--model", "base", "--split", "test", "--engine", "hf", "--baseline", "--out", str(out)]) == 0
    assert "pre_freeze_check" not in json.loads((out / "metrics.json").read_text())
