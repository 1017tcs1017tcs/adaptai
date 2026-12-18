"""Exercise the baseline shell wrapper without allocating a GPU."""
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from adaptai.config import REPO_ROOT


def test_variant_baseline_matrix_and_failed_s35(tmp_path):
    variant = "smollm2_1p7b"
    root = tmp_path / "results" / "variants" / variant
    log = tmp_path / "calls.jsonl"
    env = dict(os.environ, ADAPTAI_VARIANT=variant, ROUTE_ROOT=str(root), ROUTE_LOG=str(log))
    for name in ("train", "eval"):
        venv = tmp_path / name
        py = venv / "bin" / "python"
        py.parent.mkdir(parents=True)
        # Run the real shell scripts; record each Python invocation in place of CUDA work.
        py.with_name("record.py").write_text(STUB)
        py.write_text("#!/bin/sh\nexec " + shlex.quote(sys.executable) + ' "$(dirname "$0")/record.py" "$@"\n')
        py.chmod(0o755)
        env["VENV_NF4" if name == "train" else "VENV_EVAL"] = str(venv)
    subprocess.run(["bash", "scripts/run_baselines.sh"], cwd=REPO_ROOT, env=env, check=True)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    rows = {}
    for venv, argv in calls:
        if "--out" in argv:
            assert "--baseline" in argv and argv[argv.index("--model") + 1] == "base"
            key = Path(argv[argv.index("--out") + 1]).relative_to(root)
            assert key not in rows
            rows[key] = (venv, argv)
    expected = {"base_bf16": ["mmlu", "hellaswag"], "base_nf4": ["mmlu", "hellaswag"]}
    for split in ("val", "test"):
        gsm = "gsm8k_" + split
        expected["base_bf16"] += [gsm, gsm + "_hf", gsm + "_4shot"]
        expected["base_nf4"] += [gsm, gsm + "_4shot"]
    assert set(rows) == {Path(model) / "eval" / task for model, tasks in expected.items() for task in tasks}
    for key, (env_name, args) in rows.items():
        nf4 = key.parts[0] == "base_nf4"
        assert ("--nf4" in args) == nf4
        assert env_name == ("train" if nf4 or key.name.endswith("_hf") else "eval")
        if key.name.startswith("gsm8k"):
            engine = args[args.index("--engine") + 1] if "--engine" in args else "vllm"
            assert engine == ("hf" if nf4 or key.name.endswith("_hf") else "vllm")
            assert ("--fewshot" in args) == key.name.endswith("_4shot")
    assert (root / "base_nf4/export_check.json").exists()


STUB = """
import json, os, sys
from pathlib import Path
root = Path(os.environ["ROUTE_ROOT"])
args = sys.argv[1:]
if args[0] == "-c":
    print(root if "results_root" in args[1] else root.parent / "models")
else:
    with open(os.environ["ROUTE_LOG"], "a") as f:
        print(json.dumps([Path(__file__).parent.parent.name, args]), file=f)
    if "--check" in args:
        path = root / "base_nf4/export_check.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"passed": False}))
        sys.exit(1)
"""
