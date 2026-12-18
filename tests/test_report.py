"""S9.3–S9.4 report: runs end to end on a tiny fake results tree and degrades to n/a when data is missing."""
import csv
import importlib.util
import json
import zlib
from shutil import copytree

import numpy as np
import pytest

from adaptai.report import discover, find_runs, main

SUBJECTS = {"abstract_algebra": 12, "college_mathematics": 10, "anatomy": 14, "prehistory": 16}
N_GSM8K, N_HELLASWAG = 60, 80
# Per-model accuracy: Full learns most and forgets most; LoRA/QLoRA in between.
ACC = {"bf16": (0.70, 0.60, 0.65), "nf4": (0.66, 0.57, 0.63),
       "full": (0.85, 0.45, 0.55), "lora": (0.82, 0.58, 0.64), "qlora": (0.80, 0.56, 0.62)}
LRS = {"full": 5e-6, "lora": 1e-4, "qlora": 2e-4}


def _write(d, rows, task, limit=None):
    d.mkdir(parents=True, exist_ok=True)
    (d / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    metrics = {"task": task, "n": len(rows), "meta": {"limit": limit}}
    if task.startswith("gsm8k"):
        metrics.update(accuracy_flexible=float(np.mean([r["correct_flexible"] for r in rows])),
                       accuracy_strict=float(np.mean([r["correct_strict"] for r in rows])))
    (d / "metrics.json").write_text(json.dumps(metrics))


def write_model_evals(eval_root, model, seed, tasks, questions=None):
    rng = np.random.default_rng(zlib.crc32(f"{model}-{seed}".encode()))
    g, m, h = ACC[model]
    for task in tasks:
        if task.startswith("gsm8k"):
            qs = questions or [f"{task} q{i}" for i in range(N_GSM8K)]
            rows = []
            for i, q in enumerate(qs):
                ok = bool(rng.random() < g)
                rows.append({"index": i, "question": q, "gold": float(i), "correct_flexible": ok,
                             "correct_strict": ok and model not in ("bf16", "nf4"), "has_hash_format": True,
                             "parse_fail": bool(rng.random() < 0.02)})
            _write(eval_root / task, rows, task)
        elif task == "mmlu":
            rows = [{"subject": s, "index": i, "gold": 0, "pred": 0, "correct": bool(rng.random() < m)}
                    for s, n in SUBJECTS.items() for i in range(n)]
            _write(eval_root / task, rows, task)
        else:
            rows = [{"index": i, "gold": 1, "pred": 1, "correct": bool(rng.random() < h)} for i in range(N_HELLASWAG)]
            _write(eval_root / task, rows, task)


def make_tree(root, seeds=(1, 2, 3), methods=("full", "lora", "qlora"), tasks=("gsm8k_val", "gsm8k_test", "mmlu",
                                                                                 "hellaswag")):
    results = root / "results"
    vroot = results / "variants" / "fake"
    for base in ("bf16", "nf4"):
        write_model_evals(vroot / f"base_{base}" / "eval", base, None, ("gsm8k_val", "gsm8k_test", "mmlu",
                                                                           "hellaswag"))
    for split in ("val", "test"):
        ev = vroot / "base_bf16" / "eval"
        copytree(ev / f"gsm8k_{split}", ev / f"gsm8k_{split}_hf")
    for method in methods:
        for s in seeds:
            run = vroot / f"{method}_lr{LRS[method]:.0e}_s{s}".replace("e-0", "e-")
            run.mkdir(parents=True)
            (run / "train_log.json").write_text(json.dumps({
                "method": method, "lr": LRS[method], "seed": s, "smoke": False, "val_loss": 0.5,
                "train_runtime_s": 600.0 + s, "sec_per_step": 1.2 + 0.01 * s,
                "peak_memory_allocated_gib": {"full": 32.0, "lora": 8.7, "qlora": 8.1}[method] + 0.01 * s,
                "peak_memory_reserved_gib": 38.0, "trainable_params": 1000}))
            write_model_evals(run / "eval", method, s, tasks)
    sel = root / "selected.yaml"
    sel.write_text("".join(f"{m}: {lr}\n" for m, lr in LRS.items()))
    return results, sel


def run_report(results, sel, out, *extra):
    return main(["--results-root", str(results), "--variant", "fake", "--selected-lrs", str(sel), "--out", str(out),
                 "--n-boot", "200", *extra])


def test_report_end_to_end(tmp_path):
    results, sel = make_tree(tmp_path)
    out = tmp_path / "out"
    assert run_report(results, sel, out) == 0
    for name in ("report.md", "main_table.md", "main_table.csv", "pairwise.md", "pairwise.csv", "decomposition.csv",
                 "mmlu_subjects.csv", "efficiency.csv", "summary.json"):
        assert (out / name).exists(), name
    table = (out / "main_table.md").read_text()
    for label in ("bf16 base", "NF4 base", "Full FT", "LoRA", "QLoRA"):
        assert f"| {label} |" in table
    assert "n/a" not in table and "Δ " in table and " ± " in table
    rows = list(csv.DictReader((out / "main_table.csv").open()))
    assert len(rows) == 5 * 7
    full_g = next(r for r in rows if r["model"] == "full" and r["outcome"] == "gsm8k_flexible")
    assert full_g["n_seeds"] == "3" and full_g["seeds"] == "1 2 3"
    assert float(full_g["ci_low_pp"]) <= float(full_g["delta_pp"]) <= float(full_g["ci_high_pp"])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["gsm8k_task"] == "gsm8k_test" and summary["seeds"] == [1, 2, 3]
    v = summary["verdicts"]
    assert v["H1_recovery_lora"]["verdict"] in ("supported", "consistent", "not supported", "undefined")
    assert v["H1_qlora_similar_lora"]["verdict"] in ("similar", "not similar", "unresolved")
    pairwise = (out / "pairwise.md").read_text()
    assert "Full FT − LoRA" in pairwise and "Large recovery, LoRA" in pairwise and "QLoRA ≈ LoRA" in pairwise
    subj = list(csv.DictReader((out / "mmlu_subjects.csv").open()))
    assert {r["subject"] for r in subj} == set(SUBJECTS) and {r["model"] for r in subj} == {"nf4", "full", "lora",
                                                                                            "qlora"}
    eff = list(csv.DictReader((out / "efficiency.csv").open()))
    assert [r["n_runs"] for r in eff] == ["3", "3", "3"]
    if importlib.util.find_spec("matplotlib"):
        assert len(summary["figures"]) == 4
        for f in summary["figures"]:
            assert (out / f).stat().st_size > 1000


def test_report_handles_missing_runs_and_tasks(tmp_path):
    results, sel = make_tree(tmp_path, methods=("full", "qlora"))
    # QLoRA seed 3 has no MMLU yet; a partial HellaSwag eval must be ignored.
    vroot = results / "variants" / "fake"
    qlora3 = next(vroot.glob("qlora_*_s3"))
    for f in (qlora3 / "eval" / "mmlu").iterdir():
        f.unlink()
    (qlora3 / "eval" / "mmlu").rmdir()
    hs = qlora3 / "eval" / "hellaswag" / "metrics.json"
    hs.write_text(json.dumps({"task": "hellaswag", "n": N_HELLASWAG, "meta": {"limit": 10}}))
    out = tmp_path / "out"
    assert run_report(results, sel, out) == 0
    table = (out / "main_table.md").read_text()
    lora_row = next(line for line in table.splitlines() if line.startswith("| LoRA |"))
    assert lora_row.count("n/a") == 7
    report = (out / "report.md").read_text()
    assert "2 of 3 seeds" in report and "partial evaluation" in report
    summary = json.loads((out / "summary.json").read_text())
    assert summary["verdicts"]["H1_recovery_lora"]["verdict"] == "n/a"
    assert summary["verdicts"]["H1_full_gt_qlora"] != "n/a"


def test_report_without_selected_lrs_or_method_runs(tmp_path):
    results, _ = make_tree(tmp_path, methods=())
    out = tmp_path / "out"
    assert run_report(results, tmp_path / "missing.yaml", out, "--no-figures") == 0
    report = (out / "report.md").read_text()
    assert "is not committed yet" in report
    table = (out / "main_table.md").read_text()
    assert table.count("n/a") == 3 * 7  # three method rows; the bases are complete


def test_report_excludes_runs_with_different_items(tmp_path):
    results, sel = make_tree(tmp_path)
    vroot = results / "variants" / "fake"
    lora1 = next(vroot.glob("lora_*_s1"))
    write_model_evals(lora1 / "eval", "lora", 1, ("gsm8k_test",), questions=[f"other {i}" for i in range(N_GSM8K)])
    out = tmp_path / "out"
    assert run_report(results, sel, out, "--no-figures") == 0
    report = (out / "report.md").read_text()
    assert "ITEM MISMATCH" in report and "LoRA gsm8k_test excluded" in report


def test_search_mode_uses_val_and_seed0(tmp_path):
    results, _ = make_tree(tmp_path, seeds=(0,), methods=("full", "lora"), tasks=("gsm8k_val",))
    out = tmp_path / "out"
    assert main(["--search", "--results-root", str(results), "--variant", "fake", "--out", str(out),
                 "--n-boot", "100", "--no-figures"]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["gsm8k_task"] == "gsm8k_val" and summary["seeds"] == [0]
    assert set(summary["lrs"]) == {"full", "lora"}
    grid = list(csv.DictReader((out / "search_grid.csv").open()))
    assert {r["method"] for r in grid} == {"full", "lora"} and all(r["delta_pp"] for r in grid)
    table = (out / "main_table.md").read_text()
    full_row = next(line for line in table.splitlines() if line.startswith("| Full FT |"))
    assert "(1 seed)" in full_row and full_row.count("n/a") == 4  # MMLU x3 and HellaSwag not run for search


def test_find_runs_matches_lr_numerically(tmp_path):
    vroot = tmp_path / "v"
    for name, lr, extra in (("full_lr3e-6_s1", 2.5e-6, {}), ("full_lr5e-6_s1", 5e-6, {}),
                            ("full_lr3e-6_s2", 2.5e-6, {"smoke": True}), ("full_lr3e-6_s1_r4_all", 2.5e-6, {})):
        (vroot / name).mkdir(parents=True)
        (vroot / name / "train_log.json").write_text(json.dumps({"lr": lr, **extra}))
    assert {s: d.name for s, d in find_runs(vroot, "full", 2.5e-6, [1, 2, 3]).items()} == {1: "full_lr3e-6_s1"}
    assert find_runs(tmp_path / "nowhere", "full", 2.5e-6, [1]) == {}


def test_variant_namespace_and_engine_matched_baseline(tmp_path):
    from adaptai.report import BY_KEY, bootstrap_outcome, cell, load_task
    from adaptai.stats import ItemMismatchError, check_same_items, load_eval

    results, sel = make_tree(tmp_path)
    vroot = results / "variants" / "fake"
    local = vroot / "base_bf16" / "eval"
    global_base = results / "base_bf16" / "eval"
    copytree(local, global_base)
    study = discover(results, "fake", selected_lrs=sel)
    task = study.gsm8k_task
    with pytest.raises(ItemMismatchError, match="Different model variants"):
        check_same_items(load_eval(local / task), load_eval(global_base / task))
    # Both evaluation engines see the same items. Only the HF baseline gets a perfect score.
    hf_rows = [json.loads(line) for line in (local / (task + "_hf") / "predictions.jsonl").read_text().splitlines()]
    _write(local / (task + "_hf"), [dict(r, correct_flexible=True) for r in hf_rows], task)
    data = load_task(study, task)
    res = bootstrap_outcome(study, BY_KEY["gsm8k_flexible"], data, 20, 7)
    assert cell(res, "qlora")["delta"] == pytest.approx(res.jb.mean("qlora") - 1.0)
    assert cell(res, "lora")["delta"] == pytest.approx(res.jb.mean("lora") - res.jb.mean("bf16"))
    (vroot / "base_bf16").rename(vroot / "missing_local_base")
    assert not discover(results, "fake", selected_lrs=sel).run_dirs["bf16"]


def test_discover_defaults(tmp_path):
    results, sel = make_tree(tmp_path, methods=("lora",), seeds=(1, 2))
    study = discover(results, "fake", selected_lrs=sel)
    assert study.gsm8k_task == "gsm8k_test" and study.seeds == [1, 2, 3]
    assert sorted(study.run_dirs["lora"]) == [1, 2]
    assert any("seed(s) [3]" in n for n in study.notes)
