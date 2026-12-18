"""S7.3 on a single device. --model-dir is the bf16 export for full/lora-merged,
or the adapter directory for lora-unmerged/qlora (paired with the pinned base).
Dense and live LoRA use vLLM. QLoRA uses the registered as-trained NF4/HF route.
"""
from __future__ import annotations

import argparse
import random
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from adaptai.config import load_base_config, load_yaml, results_root
from adaptai.runinfo import run_metadata, write_json
from adaptai.scoring import check_adapter_base, load_eval_model, load_tokenizer

FORMS = ("full", "lora-merged", "lora-unmerged", "qlora")
OFFLINE, LATENCY, INPUT, OUTPUT = 1000, 50, 256, 256
L4_USD_PER_HOUR = 0.71


def build_workload(tokenizer, n=OFFLINE + LATENCY + 1, length=INPUT, seed=0):
    """Seeded, pretokenized, independent prompts. Exclude special and unassigned IDs."""
    excluded = set(tokenizer.all_special_ids)
    vocabulary = sorted(set(tokenizer.get_vocab().values()) - excluded)
    rng = random.Random(seed)
    return [rng.choices(vocabulary, k=length) for _ in range(n)]


def _vllm_runner(model, revision, adapter):
    from vllm import LLM, SamplingParams

    request = None
    if adapter:
        from vllm.lora.request import LoRARequest

        check_adapter_base(adapter, model)
        request = LoRARequest("s7_lora", 1, str(adapter.resolve()))
    llm = LLM(model=model, revision=revision, tokenizer_revision=revision, dtype="bfloat16",
              max_model_len=INPUT + OUTPUT, tensor_parallel_size=1, seed=0, generation_config="vllm",
              enable_prefix_caching=False, enable_lora=request is not None)
    sampling = SamplingParams(temperature=0.0, max_tokens=OUTPUT, ignore_eos=True, detokenize=False)

    def generate(prompts):
        outputs = llm.generate([{"prompt_token_ids": ids} for ids in prompts], sampling,
                               lora_request=request, use_tqdm=False)
        return [len(row.outputs[0].token_ids) for row in outputs]

    return generate


def _hf_runner(lm, pad_token_id, batch_size, output_tokens=OUTPUT):
    device = next(lm.parameters()).device

    @torch.inference_mode()
    def generate(prompts):
        counts = []
        for start in range(0, len(prompts), batch_size):
            ids = torch.tensor(prompts[start:start + batch_size], device=device, dtype=torch.long)
            generated = lm.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                    num_beams=1, max_new_tokens=output_tokens, eos_token_id=None,
                                    forced_eos_token_id=None, stop_strings=None, pad_token_id=pad_token_id,
                                    use_cache=True, return_dict_in_generate=False)
            # As with vLLM's synchronous RequestOutputs, finish when output IDs reach the host.
            output_ids = generated[:, ids.shape[1]:].cpu()
            counts.extend([output_ids.shape[1]] * output_ids.shape[0])
        return counts

    return generate


def measure_workload(generate, prompts):
    """Measure one offline queue, then 50 sequential full-response latencies."""
    if len(prompts) != OFFLINE + LATENCY + 1 or any(len(p) != INPUT for p in prompts):
        raise ValueError("Expected one warmup prompt, 1,000 offline prompts and 50 latency prompts of 256 tokens.")

    def measure(batch):
        start = time.perf_counter()
        counts = generate(batch)
        elapsed = time.perf_counter() - start
        if len(counts) != len(batch) or any(n != OUTPUT for n in counts):
            raise ValueError("The engine did not return 256 generated tokens for every request.")
        return elapsed

    measure(prompts[:1])   # load adapters / initialize kernels outside both measurements
    wall = measure(prompts[1:1 + OFFLINE])
    latencies = [measure([request]) for request in prompts[1 + OFFLINE:]]
    p50, p95 = np.percentile(latencies, [50, 95])
    return {
        "offline": {"requests": OFFLINE, "wall_time_s": wall, "requests_per_s": OFFLINE / wall,
                    "output_tokens_per_s": OFFLINE * OUTPUT / wall,
                    "total_tokens_per_s": OFFLINE * (INPUT + OUTPUT) / wall,
                    "usd_per_1000_requests": wall / 3600 * L4_USD_PER_HOUR * 1000 / OFFLINE},
        "latency": {"requests": LATENCY, "concurrency": 1, "p50_s": float(p50), "p95_s": float(p95),
                    "samples_s": latencies, "metric": "end-to-end seconds to complete the full response"},
    }


def benchmark_infer(form, model_dir, *, hf_batch_size=32):
    """Load the deployment form, run S7.3, and return a JSON-ready report."""
    if form not in FORMS or hf_batch_size <= 0:
        raise ValueError("Choose a supported model form and a positive HF batch size.")
    model_dir = Path(model_dir).resolve()
    adapter = model_dir if form in ("lora-unmerged", "qlora") else None
    expected = "adapter_config.json" if adapter else "config.json"
    if not (model_dir / expected).is_file():
        raise ValueError(f"No {expected} in {model_dir}")
    pin = load_base_config()["model"]
    model, revision = (pin["id"], pin["revision"]) if adapter else (str(model_dir), None)
    tokenizer = load_tokenizer(model, revision)
    prompts = build_workload(tokenizer)
    if form == "qlora":
        lm = load_eval_model(model, revision, nf4=True, adapter=adapter)
        generate = _hf_runner(lm, tokenizer.pad_token_id, hf_batch_size)
        engine = "hf"
        packages = {p: version(p) for p in ("bitsandbytes", "peft", "accelerate")}
    else:
        generate = _vllm_runner(model, revision, adapter)
        engine = "vllm"
        packages = {"vllm": version("vllm")}
    measured = measure_workload(generate, prompts)
    return {
        "form": form, "model": model, "model_dir": str(model_dir), "base_id": pin["id"],
        "base_revision": pin["revision"], "adapter": str(adapter) if adapter else None, "engine": engine,
        "dtype": "nf4 with bf16 compute" if form == "qlora" else "bfloat16",
        "quantization": load_yaml("qlora.yaml")["quantization"] if form == "qlora" else None,
        "input_tokens": INPUT, "output_tokens": OUTPUT, "ignore_eos": True, "decoding": "greedy",
        "seed": 0, "warmup_requests": 1, "workload": "uniform non-special token IDs, disjoint seeded draws",
        "offline_scheduling": "all requests queued, fixed HF batches" if form == "qlora" else "one vLLM generate call",
        "hf_batch_size": hf_batch_size if form == "qlora" else None, "prefix_caching": False,
        "cost_assumptions": {"l4_on_demand_usd_per_hour": L4_USD_PER_HOUR, "utilization": 1.0,
                             "basis": "offline generation wall time, fixed input/output lengths"},
        **measured, "meta": run_metadata(cuda_version=torch.version.cuda, **packages),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--form", choices=FORMS, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--hf-batch-size", type=int, default=32, help="offline NF4/HF execution batch size")
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    result = benchmark_infer(args.form, args.model_dir, hf_batch_size=args.hf_batch_size)
    out = args.out or results_root() / "bench" / f"infer_{args.form}.json"
    write_json(out, result)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
