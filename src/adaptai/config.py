"""Load the frozen protocol from configs/, optionally with a pre-agreed variant (S4.3 fallbacks).

ADAPTAI_VARIANT=<name> deep-merges configs/variants/<name>.yaml over configs/base.yaml and sends results,
models and the selected-LR file to variant-specific locations, so variant runs never mix with main runs.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
VARIANT_ENV = "ADAPTAI_VARIANT"


def load_yaml(name: str) -> dict[str, Any]:
    return yaml.safe_load((CONFIG_DIR / name).read_text())


def variant() -> str | None:
    return os.environ.get(VARIANT_ENV) or None


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_base_config() -> dict[str, Any]:
    cfg = load_yaml("base.yaml")
    name = variant()
    if name:
        cfg = _deep_merge(cfg, load_yaml(f"variants/{name}.yaml"))
    cfg["variant"] = name
    return cfg


def results_root() -> Path:
    name = variant()
    return REPO_ROOT / "results" / "variants" / name if name else REPO_ROOT / "results"


def models_root() -> Path:
    name = variant()
    return REPO_ROOT / "models" / "variants" / name if name else REPO_ROOT / "models"


def selected_lrs_relpath() -> str:
    name = variant()
    return f"configs/variants/{name}.selected_lrs.yaml" if name else "configs/selected_lrs.yaml"
