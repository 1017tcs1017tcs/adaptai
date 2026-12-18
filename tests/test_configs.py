from pathlib import Path

import yaml


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_effective_batch_size():
    training = yaml.safe_load((CONFIGS / "base.yaml").read_text())["training"]
    assert training["micro_batch_size"] * training["gradient_accumulation_steps"] == training["effective_batch_size"]


def test_equal_learning_rate_search_allowance():
    grids = yaml.safe_load((CONFIGS / "lr_grids.yaml").read_text())
    for name in ("full", "lora", "qlora"):
        method = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())["method"]
        rates = grids[method]
        assert len(set(rates)) == 4
        assert all(rate > 0 for rate in rates)
    assert grids["lora"] == grids["qlora"]


def test_mmlu_subject_groups():
    subjects = yaml.safe_load((CONFIGS / "mmlu_subjects.yaml").read_text())
    math = set(subjects["math"])
    non_math = set(subjects["non_math"])
    assert len(subjects["math"]) == len(math) == 5
    assert len(subjects["non_math"]) == len(non_math) == 9
    assert "college_mathematics" in math
    assert math.isdisjoint(non_math)
