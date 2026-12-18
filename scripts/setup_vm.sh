#!/usr/bin/env bash
# S0.3: run on a fresh VM from the repository root. Creates .venv-train and .venv-eval (Python 3.12 via uv),
# pre-downloads the pinned model and datasets, pulls any checkpoints from GCS, and starts the GCS sync
# loop and the idle watchdog in the background.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
export HF_HUB_DISABLE_XET=1   # the Xet download backend stalled in testing; plain HTTPS is reliable
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
[ -d .venv-train ] || uv venv --python 3.12 .venv-train
uv pip install --python .venv-train/bin/python -r requirements-train.txt pytest
[ -d .venv-eval ] || uv venv --python 3.12 .venv-eval
uv pip install --python .venv-eval/bin/python -r requirements-eval.txt
PYTHONPATH=src .venv-train/bin/python - <<'PY'
from datasets import load_dataset
from huggingface_hub import snapshot_download
from adaptai.config import load_base_config, load_yaml
cfg = load_base_config()
snapshot_download(cfg["model"]["id"], revision=cfg["model"]["revision"])
g, m, h = cfg["gsm8k"], cfg["mmlu"], cfg["hellaswag"]
load_dataset(g["id"], g["subset"], revision=g["revision"])
for subjects in load_yaml("mmlu_subjects.yaml").values():
    for s in subjects:
        load_dataset(m["id"], s, revision=m["revision"])
load_dataset(h["id"], split=h["split"], revision=h["revision"])
print("model and datasets cached")
PY
scripts/sync_gcs.sh pull
scripts/install_services.sh   # S0.5 sync loop + S0.6 idle watchdog as systemd services
PYTHONPATH=src .venv-train/bin/python -m pytest -q
uv pip freeze --python .venv-train/bin/python > requirements-train.lock
uv pip freeze --python .venv-eval/bin/python > requirements-eval.lock
echo "VM ready."
