"""S2.2: GSM8K accuracy with the shared prompt and greedy decoding.

Engines: `vllm` (default, GPU runs) and `hf` (transformers.generate; local smoke tests / fallback).
Both decode greedily with repetition penalty 1.0. Qwen's generation_config.json (temperature 0.7,
top-p 0.8, repetition penalty 1.05) is deliberately ignored.

    python -m adaptai.eval_gsm8k --model base --split val --out results/base_bf16/eval/gsm8k_val --baseline

S3.5 fallback (plan §6): QLoRA as trained = NF4 base + unmerged adapter, HF generate (batch 32, as in the check):
    python -m adaptai.eval_gsm8k --model base --nf4 --adapter models/<run_id>/adapter --engine hf --split val \
        --out results/<run_id>/eval/gsm8k_val
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from adaptai.answer import extract_flexible, extract_strict, gold_answer, is_correct
from adaptai.config import load_base_config
from adaptai.data import get_splits
from adaptai.prompts import END_OF_TURN, plain_prompt, render_prompt
from adaptai.runinfo import assert_final_eval_allowed, pre_freeze_stamp, run_metadata, write_json, write_jsonl
from adaptai.scoring import (add_model_form_args, check_model_form_args, dtype_name, load_tokenizer, model_form,
                              native_eos_id, pick_device, resolve_model)

HF_BATCH_SIZE = 32  # every HF GSM8K evaluation, the same batch size as the S3.5 check (export.run_check)


def stop_token_ids(tokenizer, prompt_format: str = "chat") -> list[int]:
    if prompt_format == "plain":
        return [native_eos_id(tokenizer)]
    return [tokenizer.convert_tokens_to_ids(END_OF_TURN), tokenizer.convert_tokens_to_ids("<|endoftext|>")]


# Secondary diagnostic (plan §8, Dec 3): K-shot plain-text prompt, no chat template. Exemplars are the first K
# questions of the registered *train* split (never val/test), with the same cleaned solutions used for training.
PLAIN_STOPS = ["\nQuestion:"]
STOP_STRINGS = ["Question:"]  # the model may start the next example mid-line ("... Answer: 16 Question: ...")


def build_fewshot_prefix(train_split, k: int) -> str:
    from adaptai.data import clean_solution

    shots = [train_split[i] for i in range(k)]
    return "".join(f"{plain_prompt(ex['question'])} {clean_solution(ex['answer'])}\n\n" for ex in shots)


def fewshot_prompt(prefix: str, question: str) -> str:
    return prefix + plain_prompt(question)


def cut_at_stop_strings(text: str, stops=STOP_STRINGS) -> tuple[str, bool]:
    cuts = [text.find(s) for s in stops if s in text]
    return (text[: min(cuts)], True) if cuts else (text, False)


def generation_context(context: int, prompts: list[list[int]], max_new_tokens: int) -> int:
    needed = max(map(len, prompts)) + max_new_tokens
    if needed > context:
        raise ValueError(f"GSM8K prompt plus {max_new_tokens} generated tokens needs {needed}, context is {context}.")
    return min(context, max(2048, needed))


def generate_vllm(model_ref: str, revision: str | None, prompt_ids: list[list[int]], stop_ids: list[int],
                  max_new_tokens: int, stop_strings: list[str] | None = None, tokenizer=None) -> list[dict[str, Any]]:
    from transformers import AutoConfig
    from vllm import LLM, SamplingParams

    tokenizer = tokenizer or load_tokenizer(model_ref, revision)
    capacity = AutoConfig.from_pretrained(model_ref, revision=revision).max_position_embeddings
    max_len = generation_context(capacity, prompt_ids, max_new_tokens)
    llm = LLM(model=model_ref, revision=revision, tokenizer_revision=revision, dtype="bfloat16", seed=0,
              max_model_len=max_len, gpu_memory_utilization=0.85, generation_config="vllm")
    params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, repetition_penalty=1.0,
                            stop_token_ids=stop_ids, stop=stop_strings or None)
    outputs = llm.generate([{"prompt_token_ids": ids} for ids in prompt_ids], params)
    results = []
    for output in outputs:
        gen = output.outputs[0]
        text, cut = cut_at_stop_strings(gen.text, stop_strings or [])
        string_stop = cut or isinstance(gen.stop_reason, str)
        n_tokens = (len(tokenizer.encode(text, add_special_tokens=False))
                    if string_stop else len([t for t in gen.token_ids if t not in stop_ids]))
        capped = gen.finish_reason == "length" and not cut
        results.append({"response": text, "n_output_tokens": n_tokens, "truncated": capped,
                        "stop_reason": "length" if capped else "stop_string" if string_stop else "eos"})
    return results


def generate_with_model(lm, tokenizer, prompt_ids: list[list[int]], stop_ids: list[int], max_new_tokens: int,
                        batch_size: int, stop_strings: list[str] | None = None) -> list[dict[str, Any]]:
    """Greedy generation with an already-loaded HF (or PEFT) model; repetition penalty 1.0."""
    import torch
    from transformers import GenerationConfig

    target = lm.get_base_model() if hasattr(lm, "get_base_model") else lm
    generation_context(target.config.max_position_embeddings, prompt_ids, max_new_tokens)
    # Replace (not merge with) the model's sampling defaults.
    target.generation_config = GenerationConfig(
        do_sample=False, max_new_tokens=max_new_tokens, repetition_penalty=1.0,
        eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id,
    )
    device = next(lm.parameters()).device
    results: list[dict[str, Any] | None] = [None] * len(prompt_ids)
    order = sorted(range(len(prompt_ids)), key=lambda i: -len(prompt_ids[i]))
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        longest = max(len(prompt_ids[i]) for i in batch)
        ids = torch.full((len(batch), longest), tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, i in enumerate(batch):  # left padding for generation
            ids[row, longest - len(prompt_ids[i]):] = torch.tensor(prompt_ids[i])
            mask[row, longest - len(prompt_ids[i]):] = 1
        stop_kwargs = {"stop_strings": stop_strings, "tokenizer": tokenizer} if stop_strings else {}
        with torch.no_grad():
            out = lm.generate(input_ids=ids.to(device), attention_mask=mask.to(device), **stop_kwargs)
        for row, i in enumerate(batch):
            new = out[row, longest:].tolist()
            ended = [k for k, t in enumerate(new) if t in stop_ids]
            new = new[: ended[0]] if ended else new
            text, stopped = cut_at_stop_strings(tokenizer.decode(new, skip_special_tokens=True),
                                                stop_strings or STOP_STRINGS)
            n_tokens = len(tokenizer(text, add_special_tokens=False)["input_ids"]) if stopped else len(new)
            results[i] = {"response": text, "n_output_tokens": n_tokens, "truncated": not (ended or stopped),
                          "stop_reason": "stop_string" if stopped else "eos" if ended else "length"}
    return results  # type: ignore[return-value]


def generate_hf(model_ref: str, revision: str | None, prompt_ids: list[list[int]], stop_ids: list[int],
                max_new_tokens: int, tokenizer, device: str, batch_size: int, nf4: bool = False,
                adapter: Path | None = None, stop_strings: list[str] | None = None) -> list[dict[str, Any]]:
    from adaptai import scoring

    lm = scoring.load_eval_model(model_ref, revision, device, nf4=nf4, adapter=adapter)
    return generate_with_model(lm, tokenizer, prompt_ids, stop_ids, max_new_tokens, batch_size, stop_strings)


def score(questions: list[str], golds: list[float], generations: list[dict[str, Any]]) -> tuple[list[dict], dict]:
    rows = []
    for index, (question, gold, gen) in enumerate(zip(questions, golds, generations)):
        pred_flex, pred_strict = extract_flexible(gen["response"]), extract_strict(gen["response"])
        rows.append({
            "index": index, "question": question, "gold": gold, **gen,
            "pred_flexible": pred_flex, "pred_strict": pred_strict,
            "correct_flexible": is_correct(pred_flex, gold), "correct_strict": is_correct(pred_strict, gold),
            "has_hash_format": pred_strict is not None,
            "parse_fail": pred_flex is None,  # no extractable number: counted as incorrect
        })
    n = len(rows)
    summary = {
        "n": n,
        "accuracy_flexible": sum(r["correct_flexible"] for r in rows) / n,  # primary
        "accuracy_strict": sum(r["correct_strict"] for r in rows) / n,
        "hash_format_rate": sum(r["has_hash_format"] for r in rows) / n,
        "parse_failure_rate": sum(r["parse_fail"] for r in rows) / n,
        "truncated_rate": sum(r["truncated"] for r in rows) / n,
        "mean_output_tokens": sum(r["n_output_tokens"] for r in rows) / n,
    }
    return rows, summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m adaptai.eval_gsm8k")
    p.add_argument("--model", required=True, help="'base', a local model dir, or a hub id")
    p.add_argument("--revision", default=None)
    p.add_argument("--split", choices=["train", "val", "test"], required=True, help="train = all 6,973 training questions (exposure check only)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--baseline", action="store_true", help="untuned base model (exempt from the S5.3 guard)")
    p.add_argument("--engine", choices=["vllm", "hf"], default="vllm")
    p.add_argument("--limit", type=int, default=None, help="smoke tests only")
    p.add_argument("--device", default=None, help="hf engine only")
    p.add_argument("--batch-size", type=int, default=HF_BATCH_SIZE, help="hf engine only")
    p.add_argument("--fewshot", type=int, default=0,
                   help="secondary diagnostic: K-shot plain-text prompt (no chat template); 0 = variant default")
    p.add_argument("--plain", action="store_true",
                   help="secondary diagnostic: plain-text 'Question:/Answer:' prompt with no special tokens (with --fewshot 0: zero-shot)")
    p.add_argument("--pre-freeze-check", action="store_true",
                   help="one-off owner-approved deviation (plan §8, Dec 6, 12:35 p.m.): with --split test only, "
                        "bypass the S5.3 guard for this call; metrics.json is stamped pre_freeze_check")
    add_model_form_args(p)
    args = p.parse_args(argv)
    check_model_form_args(p, args)
    if args.pre_freeze_check and args.split != "test":
        p.error("--pre-freeze-check is allowed only with --split test")
    if (args.nf4 or args.adapter is not None) and args.engine != "hf":
        p.error("--nf4 and --adapter need --engine hf (vLLM does not run the as-trained NF4 + adapter model)")

    if args.split == "test" and args.limit is None:
        assert_final_eval_allowed(args.baseline, pre_freeze_check=args.pre_freeze_check)
    cfg = load_base_config()
    max_new_tokens = cfg["gsm8k_eval"]["max_new_tokens"]
    all_splits = get_splits(cfg)
    split = all_splits[args.split]
    if args.limit is not None:
        split = split.select(range(args.limit))
    model_ref, revision = resolve_model(args.model, args.revision)
    tokenizer = load_tokenizer(model_ref, revision)
    questions = list(split["question"])
    golds = [gold_answer(a) for a in split["answer"]]
    fmt = cfg.get("prompt_format", "chat")
    if args.fewshot or args.plain:
        prefix = build_fewshot_prefix(all_splits["train"], args.fewshot)
        texts = [fewshot_prompt(prefix, q) for q in questions]
        prompt_format = f"{args.fewshot}_shot_plain_text"
        stop_strings = PLAIN_STOPS if fmt == "plain" else STOP_STRINGS
    else:
        texts = [render_prompt(tokenizer, q, fmt) for q in questions]
        prompt_format, stop_strings = ("0_shot_plain_text", PLAIN_STOPS) if fmt == "plain" else ("zero_shot_chat", None)
    prompt_ids = [tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
    stops = stop_token_ids(tokenizer, fmt)

    start = time.time()
    if args.engine == "vllm":
        device = "cuda"
        generations = generate_vllm(model_ref, revision, prompt_ids, stops, max_new_tokens, stop_strings, tokenizer)
    else:
        device = pick_device(args.device)
        generations = generate_hf(model_ref, revision, prompt_ids, stops, max_new_tokens, tokenizer,
                                  device, args.batch_size, nf4=args.nf4, adapter=args.adapter, stop_strings=stop_strings)
    rows, summary = score(questions, golds, generations)
    metrics = {
        "task": f"gsm8k_{args.split}", "model": model_ref, "revision": revision, "baseline": args.baseline,
        "engine": args.engine, **model_form(args.nf4, args.adapter, dtype_name(device, args.engine)),
        "hf_batch_size": args.batch_size if args.engine == "hf" else None,
        **(pre_freeze_stamp() if args.pre_freeze_check else {}),
        "prompt_format": prompt_format, "stop_ids": stops, "stop_strings": stop_strings,
        "decoding": "greedy", "max_new_tokens": max_new_tokens, **summary,
        "wall_time_s": round(time.time() - start, 1),
        "meta": run_metadata(device=device, limit=args.limit),
    }
    write_jsonl(args.out / "predictions.jsonl", rows)
    write_json(args.out / "metrics.json", metrics)
    if args.pre_freeze_check:
        print("WARNING: pre-freeze test result (plan §8, Dec 6, 12:35 p.m.); not the registered gate.")
    print(f"GSM8K {args.split}: flexible={summary['accuracy_flexible']:.4f} strict={summary['accuracy_strict']:.4f} "
          f"(n={summary['n']}, '####' format {summary['hash_format_rate']:.0%}, truncated {summary['truncated_rate']:.0%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
