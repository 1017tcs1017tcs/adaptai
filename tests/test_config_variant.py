"""Pre-agreed S4.3 fallback variants change only what their YAML overrides."""
from adaptai import config


def test_variant_overrides_only_the_model(monkeypatch):
    base = config.load_base_config()
    assert base["variant"] is None
    monkeypatch.setenv(config.VARIANT_ENV, "fallback_a")
    a = config.load_base_config()
    assert a["variant"] == "fallback_a"
    assert a["model"]["id"] == "Qwen/Qwen2.5-1.5B" and a["model"]["revision"] != base["model"]["revision"]
    strip = lambda c: {k: v for k, v in c.items() if k not in ("model", "variant")}
    assert strip(a) == strip(base)  # data, prompt, hyperparameters, grids, evaluation: unchanged


def test_variant_paths(monkeypatch):
    assert config.results_root() == config.REPO_ROOT / "results"
    assert config.selected_lrs_relpath() == "configs/selected_lrs.yaml"
    monkeypatch.setenv(config.VARIANT_ENV, "fallback_a")
    assert config.results_root() == config.REPO_ROOT / "results" / "variants" / "fallback_a"
    assert config.models_root() == config.REPO_ROOT / "models" / "variants" / "fallback_a"
    assert config.selected_lrs_relpath() == "configs/variants/fallback_a.selected_lrs.yaml"


def test_fallback_a2_ends_targets_with_endoftext(monkeypatch):
    import pytest

    pytest.importorskip("transformers")
    from adaptai.data import end_of_turn_id, load_tokenizer, tokenize_example

    assert config.load_base_config().get("end_of_turn") is None  # main protocol unchanged
    monkeypatch.setenv(config.VARIANT_ENV, "fallback_a2")
    cfg = config.load_base_config()
    try:
        tok = load_tokenizer(cfg)
    except OSError as exc:
        pytest.skip(f"Base tokenizer unavailable: {exc}")
    row = tokenize_example(tok, "Tom has 3 apples and buys 4 more. How many?", "3 + 4 = 7\n#### 7", 512)
    assert row["labels"][-1] == tok.convert_tokens_to_ids("<|endoftext|>") == end_of_turn_id(tok) == 151643
