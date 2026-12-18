"""Run metadata, result files, and the final-evaluation guard shared by all eval scripts."""
from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable

from adaptai.config import REPO_ROOT, selected_lrs_relpath, variant

SELECTED_LRS = None  # tests may override; default is variant-aware


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_metadata(**extra: Any) -> dict[str, Any]:
    import torch
    import transformers

    meta: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "host": platform.node(),
        "variant": variant(),
    }
    if torch.cuda.is_available():
        meta["gpu"] = torch.cuda.get_device_name(0)
    meta.update(extra)
    return meta


# One-off owner-approved deviation (plan §8, Dec 6, 12:35 p.m.): score the current val-best runs on GSM8K test before
# the LR freeze. Only eval_gsm8k --split test --pre-freeze-check uses it; MMLU and HellaSwag have no override.
PRE_FREEZE_APPROVAL = "owner, plan §8 Dec 6 12:35 p.m."


def pre_freeze_stamp() -> dict[str, Any]:
    return {"pre_freeze_check": True, "approval": PRE_FREEZE_APPROVAL}


def assert_final_eval_allowed(is_baseline: bool, pre_freeze_check: bool = False) -> None:
    """S2.2 guard: GSM8K test, MMLU and HellaSwag only after the LR choice is committed.

    Baselines (bf16 / NF4 base models) are exempt: they have no learning rate to select.
    pre_freeze_check bypasses the guard for one GSM8K test call (approval: PRE_FREEZE_APPROVAL).
    """
    if is_baseline:
        return
    if pre_freeze_check:
        import sys

        print(f"WARNING: pre-freeze GSM8K test evaluation; S5.3 guard bypassed for this call "
              f"(approval: {PRE_FREEZE_APPROVAL}). The result is stamped pre_freeze_check in metrics.json.",
              file=sys.stderr)
        return
    path = SELECTED_LRS or selected_lrs_relpath()
    tracked = _git("ls-files", "--error-unmatch", path) is not None
    unchanged = _git("diff", "--name-only", "HEAD", "--", path) == ""
    if not (tracked and unchanged):
        raise SystemExit(
            f"Refusing final evaluation: {path} must be committed first (plan S5.3). "
            "Pass --baseline only for the untuned base models."
        )


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
