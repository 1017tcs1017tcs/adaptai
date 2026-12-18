import json

import pytest

from adaptai.costs import cost_table, main


def log_run(root, run, lr, seed, seconds, **extra):
    folder = root / run
    folder.mkdir()
    log = {"method": "full", "seed": seed, "lr": lr, "train_runtime_s": seconds, **extra}
    (folder / "train_log.json").write_text(json.dumps(log))
    return folder


def test_search_plus_one_actual_main_with_preemption(tmp_path, capsys):
    a = log_run(tmp_path, "full_lr5e-6_s0", 5e-6, 0, 360, resumed_from="checkpoint-30")
    log_run(tmp_path, "full_lr1e-5_s0", 1e-5, 0, 720)
    log_run(tmp_path, "full_lr2e-5_s0", 2e-5, 0, 900)
    log_run(tmp_path, "full_lr5e-5_s0", 5e-5, 0, 900)
    log_run(tmp_path, "full_lr5e-6_s1", 5e-6, 1, 1800)
    log_run(tmp_path, "full_lr5e-6_s2", 5e-6, 2, 1200)
    log_run(tmp_path, "full_lr5e-6_s3", 5e-6, 3, 999, smoke=True)
    log_run(tmp_path, "full_lr2e-5_s1", 2e-5, 1, 999)  # S8 stress
    log_run(tmp_path, "full_lr5e-6_s1_r4_all", 5e-6, 1, 999)
    log_run(tmp_path, "smoke_full_lr5e-6_s0", 5e-6, 0, 999)
    selected = {"full": 5e-6}
    table = {r["phase"]: r for r in cost_table(tmp_path, selected) if r["method"] == "full"}
    assert table["search logged"]["seconds"] == 2880
    assert table["search logged"]["partial_runtime_runs"] == ["full_lr5e-6_s0"]
    assert table["search + seed 1"]["seconds"] == 4680 and table["search + seed 1"]["lower_bound"]
    assert table["main logged"]["seconds"] == 3000 and not table["main logged"]["lower_bound"]

    (a / "train_runtime_parts.json").write_text(json.dumps([240, 480, 360]))
    freeze = tmp_path / "selected_lrs.yaml"
    freeze.write_text("full: 0.000005\n")
    main(["--results-root", str(tmp_path), "--selected-lrs", str(freeze), "--json"])
    table = json.loads(capsys.readouterr().out)
    full = {r["phase"]: r for r in table["rows"] if r["method"] == "full"}
    assert full["search logged"]["seconds"] == 3600
    assert len(full["search logged"]["runs"]) == 4
    assert full["search logged"]["spot_usd"] == 2.23 and full["search logged"]["on_demand_usd"] == 3.67
    assert full["search + seed 1"]["seconds"] == 5400
    assert full["search + seed 1"]["spot_usd"] == pytest.approx(1.5 * 2.23)
    assert full["search + seed 1"]["on_demand_usd"] == pytest.approx(1.5 * 3.67)
    assert full["search + seed 2"]["seconds"] == 4800 and not full["search + seed 2"]["lower_bound"]
    assert not full["search + seed 2"]["partial_runtime_runs"]
    assert all(r["seconds"] is None for r in table["rows"] if r["method"] != "full")
    assert not any(r["runs"] for r in cost_table(tmp_path) if r["phase"] == "main logged")


def test_inconsistent_recovered_parts_rejected(tmp_path):
    a = log_run(tmp_path, "full_lr5e-6_s0", 5e-6, 0, 360, steps_this_process=30, optimizer_steps=60)
    assert cost_table(tmp_path)[0]["lower_bound"]
    (a / "train_runtime_parts.json").write_text("[360, 500]")
    with pytest.raises(ValueError, match="ending in train_runtime_s"):
        cost_table(tmp_path)
