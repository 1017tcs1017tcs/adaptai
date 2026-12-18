"""Model loading and padding-safe log-prob scoring for MMLU and HellaSwag (HF transformers).

Sequences are right-padded, so every real token keeps its true position and never attends to
padding; the LM head is applied only at the positions we score (no full-vocab logits tensor).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import torch

from adaptai.config import load_base_config


def pick_device(requested: str | None = None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_model(model: str, revision: str | None = None) -> tuple[str, str | None]:
    """'base' -> the selected variant's pinned checkpoint; anything else is a local dir or hub id."""
    if model == "base":
        m = load_base_config()["model"]
        return m["id"], m["revision"]
    return model, revision


def native_eos_id(tokenizer) -> int:
    eos = tokenizer.eos_token_id
    if (not isinstance(eos, int) or not 0 <= eos < len(tokenizer)
            or tokenizer.eos_token is None or tokenizer.convert_ids_to_tokens(eos) != tokenizer.eos_token):
        raise ValueError(f"Invalid native EOS token/id: {tokenizer.eos_token!r}/{eos!r}")
    return eos


def load_tokenizer(model: str, revision: str | None = None):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    if tokenizer.pad_token_id is None:
        native_eos_id(tokenizer)
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_causal_lm(model: str, revision: str | None = None, device: str | None = None, dtype=None):
    from transformers import AutoModelForCausalLM

    device = pick_device(device)
    if dtype is None:
        dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    lm = AutoModelForCausalLM.from_pretrained(model, revision=revision, dtype=dtype)
    return lm.to(device).eval()


# --------------------------------------------------------------------------- S3.5 fallback: QLoRA as trained
# Plan §6 / §8 (Dec 6): when the QLoRA export check fails, QLoRA runs and the NF4 base are evaluated as trained:
# the configured base loaded in NF4 with the training BitsAndBytesConfig (adaptai.export.load_nf4_base), plus the
# run's PEFT adapter attached unmerged. Every eval script loads its model through load_eval_model().
FORM_NF4 = "nf4"
FORM_NF4_ADAPTER = "nf4+adapter (unmerged)"


def add_model_form_args(parser) -> None:
    parser.add_argument("--nf4", action="store_true",
                        help="load the configured base model (--model base) in NF4 with the QLoRA training "
                             "quantization config (bitsandbytes, CUDA only)")
    parser.add_argument("--adapter", type=Path, default=None,
                        help="attach this PEFT adapter unmerged (requires --nf4): the registered S3.5 fallback "
                             "for QLoRA runs, e.g. models/variants/<variant>/<run_id>/adapter")


def check_model_form_args(parser, args) -> None:
    """Reject inconsistent loader options (argparse error, exit code 2) before anything is loaded."""
    if args.adapter is not None and not args.nf4:
        parser.error("--adapter requires --nf4 (QLoRA adapters are evaluated on the NF4 base they were trained on)")
    if args.nf4 and args.model != "base":
        parser.error("--nf4 loads the configured base model; pass --model base")
    if args.adapter is not None and getattr(args, "baseline", False):
        parser.error("--baseline is only for the untuned base models; a model with --adapter is a trained run")
    if args.adapter is not None and not (args.adapter / "adapter_config.json").is_file():
        parser.error(f"--adapter {args.adapter}: no adapter_config.json there")


def check_adapter_base(adapter: Path, model_ref: str) -> None:
    """The adapter must have been trained on the base we quantize (guards against a fallback-A adapter, say)."""
    trained_on = json.loads((Path(adapter) / "adapter_config.json").read_text()).get("base_model_name_or_path")
    if trained_on != model_ref:
        raise SystemExit(f"Adapter {adapter} was trained on {trained_on!r}, not the configured base {model_ref!r}.")


def model_form(nf4: bool = False, adapter: Path | None = None, dtype: str = "bf16") -> dict[str, Any]:
    """What metrics.json records about how the evaluated model was loaded."""
    if not nf4:
        return {"model_form": dtype, "adapter": None}
    from adaptai.config import load_yaml

    return {"model_form": FORM_NF4_ADAPTER if adapter is not None else FORM_NF4,
            "adapter": str(adapter) if adapter is not None else None,
            "quantization": load_yaml("qlora.yaml")["quantization"]}


def dtype_name(device: str, engine: str = "hf") -> str:
    """Weights dtype that load_causal_lm (or vLLM) uses on this device."""
    return "bf16" if engine == "vllm" or device in ("cuda", "mps") else "fp32"


def load_eval_model(model: str, revision: str | None = None, device: str | None = None, nf4: bool = False,
                    adapter: Path | None = None):
    """The one model loader for GSM8K (HF engine), MMLU and HellaSwag."""
    if not nf4:
        return load_causal_lm(model, revision, device)
    if not pick_device(device).startswith("cuda"):
        raise SystemExit("--nf4 needs a CUDA GPU (bitsandbytes 4-bit).")
    from adaptai.export import load_nf4_base

    lm = load_nf4_base(model, revision)  # same BitsAndBytesConfig as training (configs/qlora.yaml)
    if adapter is not None:
        from peft import PeftModel

        check_adapter_base(adapter, model)
        lm = PeftModel.from_pretrained(lm, adapter).eval()  # unmerged, as in the S3.5 check's as-trained model
    return lm


def make_batches(lengths: Sequence[int], max_tokens: int, max_batch: int) -> list[list[int]]:
    """Group indices (longest first) so that batch_size * longest <= max_tokens."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batches: list[list[int]] = []
    current: list[int] = []
    for i in order:
        longest = lengths[current[0]] if current else lengths[i]
        if current and (longest * (len(current) + 1) > max_tokens or len(current) >= max_batch):
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    return batches


def _hidden_states(lm, sequences: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    device = next(lm.parameters()).device
    longest = max(len(s) for s in sequences)
    context = lm.config.max_position_embeddings
    if longest > context:
        raise ValueError(f"Scoring sequence has {longest} tokens, exceeding the model context of {context}.")
    ids = torch.full((len(sequences), longest), pad_id, dtype=torch.long)
    mask = torch.zeros((len(sequences), longest), dtype=torch.long)
    for row, seq in enumerate(sequences):
        ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        mask[row, : len(seq)] = 1
    out = lm.get_decoder()(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False)
    return out.last_hidden_state, mask


@torch.no_grad()
def next_token_logprobs(
    lm, sequences: list[list[int]], candidate_ids: list[int], pad_id: int,
    max_tokens: int = 16384, max_batch: int = 32,
) -> list[list[float]]:
    """log P(candidate | sequence) for each candidate token, for every sequence."""
    head = lm.get_output_embeddings()
    results: list[list[float] | None] = [None] * len(sequences)
    for batch in make_batches([len(s) for s in sequences], max_tokens, max_batch):
        hidden, mask = _hidden_states(lm, [sequences[i] for i in batch], pad_id)
        last = (mask.sum(dim=1) - 1).to(hidden.device)
        logits = head(hidden[torch.arange(len(batch), device=hidden.device), last]).float()
        logprobs = torch.log_softmax(logits, dim=-1)[:, candidate_ids].cpu()
        for row, i in enumerate(batch):
            results[i] = logprobs[row].tolist()
    return results  # type: ignore[return-value]


@torch.no_grad()
def continuation_logprobs(
    lm, contexts: list[list[int]], continuations: list[list[int]], pad_id: int,
    max_tokens: int = 16384, max_batch: int = 64,
) -> list[list[float]]:
    """Per-token log P(continuation token | context + earlier continuation tokens)."""
    if any(len(c) == 0 for c in contexts) or any(len(k) == 0 for k in continuations):
        raise ValueError("Contexts and continuations must be non-empty.")
    head = lm.get_output_embeddings()
    sequences = [c + k for c, k in zip(contexts, continuations)]
    results: list[list[float] | None] = [None] * len(sequences)
    for batch in make_batches([len(s) for s in sequences], max_tokens, max_batch):
        hidden, _ = _hidden_states(lm, [sequences[i] for i in batch], pad_id)
        for row, i in enumerate(batch):
            n_ctx, n_cont = len(contexts[i]), len(continuations[i])
            # The token at position t is predicted from the hidden state at t - 1.
            logits = head(hidden[row, n_ctx - 1 : n_ctx + n_cont - 1]).float()
            targets = torch.tensor(continuations[i], device=logits.device).unsqueeze(1)
            results[i] = torch.log_softmax(logits, dim=-1).gather(1, targets).squeeze(1).cpu().tolist()
    return results  # type: ignore[return-value]
