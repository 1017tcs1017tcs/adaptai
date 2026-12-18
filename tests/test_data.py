import pytest

from adaptai.data import IGNORE_INDEX, CausalLMCollator, clean_solution, make_split_indices

GSM8K_EXAMPLE = (
    "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
    "Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.\n"
    "#### 72"
)


def test_clean_solution_removes_calculator_annotations():
    assert clean_solution(GSM8K_EXAMPLE) == (
        "Natalia sold 48/2 = 24 clips in May.\n"
        "Natalia sold 48+24 = 72 clips altogether in April and May.\n"
        "#### 72"
    )


def test_clean_solution_normalizes_final_number():
    assert clean_solution("It costs 1,000 dollars.\n#### 1,000").endswith("\n#### 1000")


def test_clean_solution_requires_final_answer():
    with pytest.raises(ValueError):
        clean_solution("no final answer line")


def test_split_indices_are_deterministic_and_disjoint():
    train, val = make_split_indices(7473, 500, 42)
    assert (train, val) == make_split_indices(7473, 500, 42)
    assert len(train) == 6973 and len(val) == 500
    assert not set(train) & set(val)
    assert set(train) | set(val) == set(range(7473))
    assert make_split_indices(7473, 500, 43)[1] != val


def test_collator_pads_right_and_masks_padding():
    torch = pytest.importorskip("torch")
    batch = CausalLMCollator(pad_token_id=0)(
        [
            {"input_ids": [5, 6, 7], "labels": [IGNORE_INDEX, 6, 7]},
            {"input_ids": [8], "labels": [8]},
        ]
    )
    assert batch["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert batch["labels"].tolist() == [[IGNORE_INDEX, 6, 7], [8, IGNORE_INDEX, IGNORE_INDEX]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert batch["input_ids"].dtype == torch.long


def test_collator_fixed_length_for_benchmarks():
    pytest.importorskip("torch")
    batch = CausalLMCollator(pad_token_id=0, pad_to_length=5)([{"input_ids": [1, 2], "labels": [1, 2]}])
    assert batch["input_ids"].shape == (1, 5)
    with pytest.raises(ValueError):
        CausalLMCollator(pad_token_id=0, pad_to_length=1)([{"input_ids": [1, 2], "labels": [1, 2]}])
