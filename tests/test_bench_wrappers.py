"""Exercise both deployment commands in their separate Python environments."""
import json
import os
import shlex
import subprocess
import sys

from adaptai.config import REPO_ROOT


def test_benchmark_wrappers(tmp_path):
    freeze = tmp_path / "configs" / "variants" / "smollm2_1p7b.selected_lrs.yaml"
    freeze.parent.mkdir(parents=True)
    freeze.write_text("full: 0.000005\nlora: 0.0002\nqlora: 0.0001\n")
    trace = tmp_path / "trace"
    env = dict(os.environ, TRACE=str(trace), FREEZE_ROOT=str(tmp_path), ADAPTAI_VARIANT="smollm2_1p7b")
    for env_name, directory in (("VENV_TRAIN", "train"), ("VENV_EVAL", "eval")):
        venv = tmp_path / directory
        py = venv / "bin" / "python"
        py.parent.mkdir(parents=True)
        stub = py.with_suffix(".py")
        stub.write_text("""
import json, os, sys
from pathlib import Path
if sys.argv[1] == "-c":
    import adaptai.config as config
    config.REPO_ROOT = Path(os.environ["FREEZE_ROOT"])
    code, sys.argv = sys.argv[2], ["-c", *sys.argv[3:]]
    exec(code)
else:
    with open(os.environ["TRACE"], "a") as f:
        f.write(json.dumps([Path(__file__).parent.parent.name, sys.argv[1:]]) + "\\n")
""")
        py.write_text("#!/bin/sh\nexec " + shlex.join([sys.executable, str(stub)]) + ' "$@"\n')
        py.chmod(0o755)
        env[env_name] = str(venv)
    for micro in (8, 4):
        subprocess.run(["scripts/bench_train.sh", str(micro)], env=env, cwd=REPO_ROOT, check=True)
    models = tmp_path / "variant models"
    models.mkdir()
    subprocess.run(["scripts/bench_infer.sh", str(models)], env=env, cwd=REPO_ROOT, check=True)
    calls = [json.loads(line) for line in trace.read_text().splitlines()]
    for i, micro in enumerate((8, 4)):
        for j, method in enumerate(("full", "lora", "qlora")):
            assert calls[i * 3 + j] == ["train", ["-m", "adaptai.bench_train", "--method", method]
                                        + (["--full-memory-fallback"] if micro == 4 else [])]
    forms = [("full", "full_lr5e-6_s1/model"), ("lora-merged", "lora_lr2e-4_s1/model"),
             ("lora-unmerged", "lora_lr2e-4_s1/adapter"), ("qlora", "qlora_lr1e-4_s1/adapter")]
    assert len(calls) == 10
    for call, (form, subdir) in zip(calls[6:], forms, strict=True):
        assert call == ["train" if form == "qlora" else "eval",
                        ["-m", "adaptai.bench_infer", "--form", form, "--model-dir", str(models.resolve() / subdir)]]
