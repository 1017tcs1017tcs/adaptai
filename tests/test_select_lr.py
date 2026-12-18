"""S5.3 selection rule: best val accuracy, tie -> lower val loss, edge extension up to 5 trials."""
import json

import pytest

from adaptai.select_lr import collect, main, select


def fake_run(root, run_id, lr, acc, val_loss, smoke=False, limit=None):
    d = root / run_id
    (d / "eval" / "gsm8k_val").mkdir(parents=True)
    (d / "train_log.json").write_text(json.dumps(
        {"lr": lr, "val_loss": val_loss, "train_runtime_s": 100.0, "smoke": smoke}))
    (d / "eval" / "gsm8k_val" / "metrics.json").write_text(json.dumps(
        {"accuracy_flexible": acc, "accuracy_strict": acc - 0.1, "meta": {"limit": limit}}))


def test_collect_ignores_ablations_smoke_and_other_seeds(tmp_path):
    fake_run(tmp_path, "lora_lr1e-4_s0", 1e-4, 0.70, 0.30)
    fake_run(tmp_path, "lora_lr2e-4_s0", 2e-4, 0.72, 0.31)
    fake_run(tmp_path, "lora_lr2e-4_s0_r64_all", 2e-4, 0.99, 0.10)   # ablation
    fake_run(tmp_path, "lora_lr5e-4_s1", 5e-4, 0.99, 0.10)           # main run, not search
    fake_run(tmp_path, "smoke_lora_lr1e-3_s0", 1e-3, 0.99, 0.10)     # smoke
    fake_run(tmp_path, "lora_lr5e-5_s0", 5e-5, 0.99, 0.10, limit=50)  # partial eval
    assert [r["run_id"] for r in collect("lora", 0, tmp_path)] == ["lora_lr1e-4_s0", "lora_lr2e-4_s0"]


def test_select_tie_break_and_edges():
    rows = [{"lr": 1e-4, "val_acc_flexible": 0.72, "val_loss": 0.32},
            {"lr": 2e-4, "val_acc_flexible": 0.72, "val_loss": 0.30},
            {"lr": 5e-4, "val_acc_flexible": 0.70, "val_loss": 0.29}]
    sel = select(rows, max_trials=5)
    assert sel["best"]["lr"] == 2e-4 and sel["edge_extension"] is None
    edge = select(rows[:2], max_trials=5)
    assert edge["best"]["lr"] == 2e-4 and edge["edge_extension"] == {"side": "high", "suggested_lr": 4e-4}
    assert select(rows[:2], max_trials=2)["edge_extension"] is None  # allowance used up


def test_write_refuses_while_pending(tmp_path):
    fake_run(tmp_path, "lora_lr1e-4_s0", 1e-4, 0.70, 0.30)
    with pytest.raises(SystemExit):
        main(["--write", "--results-root", str(tmp_path)])
    assert (tmp_path / "search_summary.csv").exists()
