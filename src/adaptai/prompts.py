"""GSM8K prompt shared by training and every GSM8K evaluation (protocol §1).

Every model (bf16 base, NF4 base, full FT, LoRA, QLoRA) sees exactly this prompt.
"""
from __future__ import annotations

from adaptai.config import load_base_config

SYSTEM_PROMPT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
USER_TEMPLATE = (
    "{question}\n\n"
    "Solve the problem step by step. At the end, write the final answer on its own line "
    'in the form "#### <number>".'
)
END_OF_TURN = "<|im_end|>"


def build_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(question=question.strip())},
    ]


def plain_prompt(question: str) -> str:
    return f"Question: {question.strip()}\nAnswer:"


def render_prompt(tokenizer, question: str, prompt_format: str | None = None) -> str:
    if prompt_format is None:
        prompt_format = load_base_config().get("prompt_format", "chat")
    if prompt_format == "plain":
        return plain_prompt(question)
    if prompt_format != "chat":
        raise ValueError(f"Unknown GSM8K prompt format: {prompt_format!r}")
    return tokenizer.apply_chat_template(
        build_messages(question), tokenize=False, add_generation_prompt=True
    )
