"""S1.4: prompt tokens are masked, the target (incl. <|im_end|>) is trained on."""
import pytest

from adaptai.config import load_base_config
from adaptai.data import IGNORE_INDEX, clean_solution, end_of_turn_id, tokenize_example
from adaptai.prompts import build_messages, render_prompt

pytestmark = pytest.mark.network
QUESTION = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"
ANSWER = (
    "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
    "Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.\n"
    "#### 72"
)


@pytest.fixture(scope="module")
def tokenizer():
    pytest.importorskip("transformers")
    from adaptai.data import load_tokenizer

    try:
        return load_tokenizer(load_base_config())
    except OSError as exc:  # offline: no cached tokenizer
        pytest.skip(f"Qwen tokenizer unavailable: {exc}")


def test_matches_chat_template_tokenization(tokenizer):
    row = tokenize_example(tokenizer, QUESTION, ANSWER, max_length=512)
    conversation = build_messages(QUESTION) + [{"role": "assistant", "content": clean_solution(ANSWER)}]
    full_text = tokenizer.apply_chat_template(conversation, tokenize=False)
    reference = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    # The template ends the assistant turn with "<|im_end|>\n"; we train up to and including <|im_end|>.
    assert row["input_ids"] == reference[: len(row["input_ids"])]
    assert tokenizer.decode(reference[len(row["input_ids"]):]) == "\n"


def test_prompt_masked_target_trained(tokenizer):
    row = tokenize_example(tokenizer, QUESTION, ANSWER, max_length=512)
    n_prompt = len(tokenizer(render_prompt(tokenizer, QUESTION), add_special_tokens=False)["input_ids"])
    assert row["labels"][:n_prompt] == [IGNORE_INDEX] * n_prompt
    assert row["labels"][n_prompt:] == row["input_ids"][n_prompt:]
    assert row["labels"][-1] == end_of_turn_id(tokenizer)
    target_text = tokenizer.decode(row["labels"][n_prompt:-1])
    assert target_text == clean_solution(ANSWER)
    assert "<<" not in target_text and target_text.endswith("#### 72")


def test_prompt_contains_system_and_format_instruction(tokenizer):
    prompt = render_prompt(tokenizer, QUESTION)
    assert prompt.startswith("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud.")
    assert 'in the form "#### <number>".' in prompt
    assert prompt.endswith("<|im_start|>assistant\n")


def test_rejects_overlong_examples(tokenizer):
    with pytest.raises(ValueError):
        tokenize_example(tokenizer, QUESTION, ANSWER, max_length=16)
