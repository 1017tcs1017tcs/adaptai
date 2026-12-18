"""S1.2: the registered GSM8K split (data/splits/gsm8k_seed42.json)."""
import pytest

from adaptai.config import load_base_config
from adaptai.data import load_split_manifest, make_split_indices

CFG = load_base_config()


def test_manifest_matches_protocol():
    g = CFG["gsm8k"]
    manifest = load_split_manifest(CFG)
    assert manifest["revision"] == g["revision"]
    assert manifest["split_seed"] == g["split_seed"]
    assert manifest["sizes"] == {"train": g["train_size"], "val": g["val_size"], "test": g["test_size"]}
    train, val = manifest["train_indices"], manifest["val_indices"]
    assert len(train) == g["train_size"] and len(val) == g["val_size"]
    assert not set(train) & set(val)
    assert set(train) | set(val) == set(range(g["train_size"] + g["val_size"]))


def test_manifest_is_reproducible():
    g = CFG["gsm8k"]
    manifest = load_split_manifest(CFG)
    expected_train, expected_val = make_split_indices(g["train_size"] + g["val_size"], g["val_size"], g["split_seed"])
    assert manifest["train_indices"] == expected_train
    assert manifest["val_indices"] == expected_val


@pytest.mark.network
def test_question_hashes_match_dataset():
    from adaptai.data import get_splits

    try:
        splits = get_splits(CFG)  # raises ValueError if any hash differs
    except (OSError, ConnectionError) as exc:  # offline: no cached dataset
        pytest.skip(f"GSM8K unavailable: {exc}")
    assert {k: len(v) for k, v in splits.items()} == {"train": 6973, "val": 500, "test": 1319}
