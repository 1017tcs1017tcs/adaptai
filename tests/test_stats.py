"""S9.1 statistics: paired two-level bootstrap and the §1 decision rules, on synthetic data."""
import json

import numpy as np
import pytest

from adaptai.stats import (
    Interval, ItemMismatchError, JointBootstrap, ModelRuns, Recovery, bootstrap_means, check_same_items,
    large_recovery_verdict, load_eval, main, metric_values, paired_bootstrap, qlora_decomposition,
    real_difference, recovery_ratio, resample_items, seed_from_path, seed_range, similarity,
    stratum_positions,
)


# ---------------------------------------------------------------------------- fake eval folders

def write_eval(d, rows, task):
    d.mkdir(parents=True)
    (d / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "metrics.json").write_text(json.dumps({"task": task, "n": len(rows), "meta": {"limit": None}}))
    return d


def gsm8k_rows(correct, questions=None, parse_fail=None):
    questions = questions or [f"question {i}" for i in range(len(correct))]
    parse_fail = parse_fail if parse_fail is not None else [False] * len(correct)
    return [{"index": i, "question": q, "gold": float(i), "correct_flexible": bool(c), "correct_strict": bool(c),
             "has_hash_format": True, "parse_fail": bool(p)}
            for i, (q, c, p) in enumerate(zip(questions, correct, parse_fail))]


def mmlu_rows(subject_correct):
    rows = []
    for subject, correct in subject_correct.items():
        rows += [{"subject": subject, "index": i, "gold": i % 4, "pred": i % 4 if c else (i + 1) % 4,
                  "correct": bool(c)} for i, c in enumerate(correct)]
    return rows


# ---------------------------------------------------------------------------- bootstrap

def test_cli_resolves_variant_relative_paths_and_rejects_global_baseline(tmp_path, monkeypatch):
    from adaptai import config

    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setenv(config.VARIANT_ENV, "smollm2_1p7b")
    rows = gsm8k_rows([True, False])
    run = "lora_lr2e-4_s0/eval/gsm8k_val"
    base = "base_bf16/eval/gsm8k_val"
    write_eval(config.results_root() / run, rows, "gsm8k_val")
    write_eval(config.results_root() / base, rows, "gsm8k_val")
    wrong = write_eval(tmp_path / "results" / base, rows, "gsm8k_val")
    assert main(["paired", "--a", run, "--b", base, "--n-boot", "5"]) == 0
    assert main(["paired", "--a", run, "--b", str(wrong), "--n-boot", "5"]) == 2


def test_identical_inputs_give_zero_ci():
    rng = np.random.default_rng(0)
    a = (rng.random((3, 400)) < 0.6).astype(float)
    reps = bootstrap_means({"A": a, "B": a.copy()}, {"A": (1, 2, 3), "B": (1, 2, 3)}, n_boot=500)
    assert np.all(reps["A"] - reps["B"] == 0)
    jb_base = bootstrap_means({"A": a[:1], "B": a[:1].copy()}, n_boot=300)
    assert np.all(jb_base["A"] == jb_base["B"])


def test_identical_runs_via_paired_bootstrap(tmp_path):
    correct = [i % 3 == 0 for i in range(300)]
    a = write_eval(tmp_path / "a_lr1e-4_s1" / "eval" / "gsm8k_test", gsm8k_rows(correct), "gsm8k_test")
    b = write_eval(tmp_path / "b" / "eval" / "gsm8k_test", gsm8k_rows(correct), "gsm8k_test")
    res = paired_bootstrap(ModelRuns.from_dirs("A", [a]), ModelRuns.from_dirs("B", [b], [None]), n_boot=500)
    assert (res.delta.point, res.delta.low, res.delta.high) == (0.0, 0.0, 0.0)
    assert not res.rule.real


def test_known_shift_is_recovered():
    rng = np.random.default_rng(1)
    n = 4000
    b = (rng.random(n) < 0.5).astype(float)
    a = b.copy()
    zeros = np.flatnonzero(b == 0)
    a[rng.choice(zeros, size=400, replace=False)] = 1.0  # exactly +10 pp
    reps = bootstrap_means({"A": a[None], "B": b[None]}, n_boot=2000)
    d = reps["A"] - reps["B"]
    lo, hi = np.percentile(d, [2.5, 97.5])
    assert lo < 0.10 < hi and lo > 0.08 and hi < 0.12
    assert abs(d.mean() - 0.10) < 0.003


def test_known_shift_with_seeds():
    rng = np.random.default_rng(2)
    base = (rng.random(2000) < 0.5).astype(float)
    seeds = []
    for k in range(3):  # each seed flips a different 5% of items wrong -> right, plus seed noise
        s = base.copy()
        s[rng.choice(np.flatnonzero(base == 0), size=100 + 10 * k, replace=False)] = 1.0
        seeds.append(s)
    a = np.vstack(seeds)
    jb_reps = bootstrap_means({"A": a, "base": base[None]}, {"A": (1, 2, 3)}, n_boot=2000)
    d = jb_reps["A"] - jb_reps["base"]
    lo, hi = np.percentile(d, [2.5, 97.5])
    truth = a.mean() - base.mean()
    assert lo < truth < hi and lo > 0


def test_stratified_resampling_preserves_subject_counts():
    strata = np.array(["algebra"] * 7 + ["history"] * 13 + ["biology"] * 5 + ["algebra"] * 3)
    positions = stratum_positions(strata, len(strata))
    rng = np.random.default_rng(3)
    _, original = np.unique(strata, return_counts=True)
    for _ in range(200):
        idx = resample_items(rng, positions)
        assert len(idx) == len(strata)
        _, counts = np.unique(strata[idx], return_counts=True)
        assert np.array_equal(counts, original)
        for p in positions:  # every draw for a stratum stays inside it
            assert set(strata[idx[np.isin(idx, p)]]) <= {strata[p[0]]}


def test_stratified_bootstrap_keeps_subject_mix():
    # Subject X is all correct, subject Y all wrong: with the mix fixed, every replicate equals the mean.
    strata = np.array(["X"] * 30 + ["Y"] * 70)
    a = np.array([1.0] * 30 + [0.0] * 70)
    reps = bootstrap_means({"A": a[None]}, strata=strata, n_boot=300)
    assert np.allclose(reps["A"], 0.30)
    unstratified = bootstrap_means({"A": a[None]}, n_boot=300)
    assert unstratified["A"].std() > 0.01


def test_draws_independent_of_chunk_size_and_other_models():
    rng = np.random.default_rng(4)
    a = (rng.random((3, 250)) < 0.6).astype(float)
    b = (rng.random((3, 250)) < 0.5).astype(float)
    c = (rng.random((1, 250)) < 0.4).astype(float)
    seeds = {"A": (1, 2, 3), "B": (1, 2, 3)}
    r1 = bootstrap_means({"A": a, "B": b}, seeds, n_boot=400, chunk_size=7)
    r2 = bootstrap_means({"A": a, "B": b, "C": c}, seeds, n_boot=400, chunk_size=250)
    assert np.array_equal(r1["A"], r2["A"]) and np.array_equal(r1["B"], r2["B"])


def test_seed_draw_is_shared_between_methods():
    # A and B differ only on seed 3; with a shared seed draw, a replicate that omits seed 3 gives Δ = 0.
    n = 50
    a = np.zeros((3, n))
    b = np.zeros((3, n))
    b[2] = 1.0  # seed 3 of B is all correct
    reps = bootstrap_means({"A": a, "B": b}, {"A": (1, 2, 3), "B": (1, 2, 3)}, n_boot=2000)
    d = reps["B"] - reps["A"]
    # Under a shared draw Δ is exactly (#times seed 3 drawn)/3 ∈ {0, 1/3, 2/3, 1}.
    assert np.allclose(np.round(d * 3), d * 3)
    assert (d == 0).mean() == pytest.approx((2 / 3) ** 3, abs=0.04)


def test_default_settings_are_registered_values():
    from adaptai.config import load_yaml
    from adaptai import stats
    sig = load_yaml("base.yaml")["significance"]
    assert stats.N_BOOT == sig["bootstrap_resamples"] and stats.RNG_SEED == sig["bootstrap_rng_seed"]
    assert stats.SIMILAR_MARGIN * 100 == sig["equivalence_margin_pp"]
    assert stats.LARGE_RECOVERY == load_yaml("base.yaml")["recovery"]["large_threshold"]


# ---------------------------------------------------------------------------- rules

def test_seed_range():
    assert seed_range([0.70]) == 0.0
    assert seed_range([0.70, 0.74, 0.71]) == pytest.approx(0.04)


@pytest.mark.parametrize("delta, ci, sa, sb, real", [
    (0.05, (0.02, 0.08), [0.70, 0.72, 0.71], [0.65], True),     # beyond range, CI excludes 0
    (-0.05, (-0.08, -0.02), [0.70, 0.72, 0.71], [0.75], True),  # negative direction
    (0.03, (0.01, 0.05), [0.70, 0.74, 0.71], [0.67], False),    # |Δ| ≤ seed range (0.04)
    (0.04, (0.01, 0.07), [0.70, 0.74, 0.71], [0.67], False),    # |Δ| == range is not "greater"
    (0.05, (-0.01, 0.10), [0.70, 0.71, 0.71], [0.65], False),   # CI includes 0
    (0.05, (0.0, 0.10), [0.70, 0.71, 0.71], [0.65], False),     # CI touching 0 does not exclude it
    (0.05, (0.02, 0.08), [0.70, 0.71, 0.70], [0.65, 0.72, 0.6], False),  # B's range (0.12) dominates
])
def test_real_difference_rule(delta, ci, sa, sb, real):
    r = real_difference(Interval(delta, *ci), sa, sb)
    assert r.real is real
    assert r.direction == ("no real difference" if not real else ("A > B" if delta > 0 else "A < B"))


def _reps(center, spread, n=4000, seed=0):
    return center + spread * np.random.default_rng(seed).standard_normal(n)


def test_recovery_undefined_when_full_delta_not_positive():
    full = Interval(-0.03, -0.05, -0.01)
    rec = recovery_ratio(_reps(-0.02, 0.01), _reps(-0.03, 0.01), Interval(-0.02, -0.04, 0.0), full)
    assert not rec.defined and rec.verdict == "undefined" and rec.ratio is None
    assert "≤ 0" in rec.reason
    rec0 = recovery_ratio(_reps(0, 0.01), _reps(0, 0.01), Interval(0.0, -0.02, 0.02), Interval(0.0, -0.02, 0.02))
    assert not rec0.defined  # Δ exactly 0 is not > 0


def test_recovery_undefined_when_full_ci_includes_zero():
    full = Interval(0.02, -0.005, 0.045)
    rec = recovery_ratio(_reps(0.02, 0.01), _reps(0.02, 0.0125), Interval(0.02, 0.0, 0.04), full)
    assert not rec.defined and rec.verdict == "undefined" and "includes 0" in rec.reason


def test_recovery_defined_drops_nonpositive_full_replicates():
    full_reps = np.array([0.10, 0.08, -0.01, 0.0, 0.12, 0.09] * 500)
    method_reps = full_reps * 0.9
    rec = recovery_ratio(method_reps, full_reps, Interval(0.09, 0.07, 0.11), Interval(0.10, 0.02, 0.12))
    assert rec.defined
    assert rec.n_dropped == 1000 and rec.n_used == 2000  # -0.01 and 0.0 are dropped
    assert rec.ratio.point == pytest.approx(0.9)
    assert rec.ratio.low == pytest.approx(0.9) and rec.ratio.high == pytest.approx(0.9)
    assert rec.verdict == "supported"


@pytest.mark.parametrize("point, low, verdict", [
    (0.95, 0.85, "supported"),
    (0.90, 0.80, "supported"),       # lower bound exactly at 80%
    (0.85, 0.60, "consistent"),
    (0.80, 0.50, "consistent"),      # point exactly at 80%
    (0.79, 0.50, "not supported"),
])
def test_large_recovery_verdict(point, low, verdict):
    rec = Recovery(True, "", Interval(0.05, 0.0, 0.1), Interval(0.06, 0.03, 0.09), Interval(point, low, 1.2))
    assert large_recovery_verdict(rec) == verdict
    assert large_recovery_verdict(Recovery(False, "x", rec.delta_method, rec.delta_full)) == "undefined"


@pytest.mark.parametrize("low, high, verdict", [
    (-0.015, 0.012, "similar"),
    (-0.02, 0.02, "similar"),         # boundaries count as within ±2 pp
    (0.025, 0.05, "not similar"),
    (-0.06, -0.021, "not similar"),
    (0.02, 0.05, "unresolved"),       # touches +2 pp: not entirely outside
    (-0.03, 0.01, "unresolved"),
    (-0.03, 0.03, "unresolved"),
])
def test_similarity(low, high, verdict):
    assert similarity(Interval((low + high) / 2, low, high)) == verdict


def test_qlora_decomposition_adds_up(tmp_path):
    rng = np.random.default_rng(5)
    n = 300

    def run(name, p, seeds):
        dirs = []
        for s in seeds:
            correct = (rng.random(n) < p).tolist()
            sub = f"{name}_lr1e-4_s{s}" if s is not None else name
            dirs.append(write_eval(tmp_path / sub / "eval" / "hellaswag",
                                   [{"index": i, "gold": 0, "pred": 0, "correct": c} for i, c in enumerate(correct)],
                                   "hellaswag"))
        return ModelRuns.from_dirs(name, dirs, list(seeds))

    jb = JointBootstrap({"bf16": run("bf16", 0.7, [None]), "nf4": run("nf4", 0.65, [None]),
                         "qlora": run("qlora", 0.6, [1, 2, 3])}, n_boot=300)
    dec = qlora_decomposition(jb)
    assert dec.total.point == pytest.approx(dec.compression.point + dec.finetuning.point)
    assert np.allclose(jb.delta_reps("qlora", "bf16"),
                       jb.delta_reps("nf4", "bf16") + jb.delta_reps("qlora", "nf4"))


# ---------------------------------------------------------------------------- loading and checks

def test_load_and_check_items(tmp_path):
    a = load_eval(write_eval(tmp_path / "a", gsm8k_rows([1, 0, 1]), "gsm8k_test"))
    assert a.kind == "gsm8k" and a.n == 3 and a.columns["flexible"].tolist() == [1.0, 0.0, 1.0]
    same = load_eval(write_eval(tmp_path / "same", gsm8k_rows([0, 0, 1]), "gsm8k_test"))
    check_same_items(a, same)
    other_q = load_eval(write_eval(tmp_path / "q", gsm8k_rows([1, 0, 1], ["question 0", "changed", "question 2"]),
                                   "gsm8k_test"))
    with pytest.raises(ItemMismatchError, match="item 1 differs"):
        check_same_items(a, other_q)
    shorter = load_eval(write_eval(tmp_path / "short", gsm8k_rows([1, 0]), "gsm8k_test"))
    with pytest.raises(ItemMismatchError, match="3 items"):
        check_same_items(a, shorter)
    rows = gsm8k_rows([1, 0, 1])
    shuffled = load_eval(write_eval(tmp_path / "shuffled", [rows[2], rows[0], rows[1]], "gsm8k_test"))
    with pytest.raises(ItemMismatchError, match="different order"):
        check_same_items(a, shuffled)
    mmlu = load_eval(write_eval(tmp_path / "m", mmlu_rows({"anatomy": [1, 0]}), "mmlu"))
    with pytest.raises(ItemMismatchError, match="different tasks"):
        check_same_items(a, mmlu)


def test_metrics_json_count_must_match(tmp_path):
    d = write_eval(tmp_path / "x", gsm8k_rows([1, 0, 1]), "gsm8k_val")
    (d / "metrics.json").write_text(json.dumps({"task": "gsm8k_val", "n": 5}))
    with pytest.raises(ValueError, match="n=5"):
        load_eval(d)


def test_mmlu_metric_subsets(tmp_path):
    ev = load_eval(write_eval(tmp_path / "m", mmlu_rows({
        "abstract_algebra": [1, 0, 0, 0], "college_mathematics": [1, 1], "anatomy": [0, 1, 1]}), "mmlu"))
    v, s = metric_values(ev, "math")
    assert v.mean() == pytest.approx(3 / 6) and set(s) == {"abstract_algebra", "college_mathematics"}
    v, s = metric_values(ev, "non_math")
    assert v.tolist() == [0.0, 1.0, 1.0] and set(s) == {"anatomy"}
    v, _ = metric_values(ev, "college_mathematics")
    assert v.tolist() == [1.0, 1.0]
    v, s = metric_values(ev)
    assert len(v) == 9 and len(s) == 9
    with pytest.raises(KeyError):
        metric_values(ev, "astronomy")


def test_mismatched_runs_refused_by_joint_bootstrap(tmp_path):
    a = write_eval(tmp_path / "a", gsm8k_rows([1, 0, 1]), "gsm8k_test")
    b = write_eval(tmp_path / "b", gsm8k_rows([1, 0, 1], ["x", "y", "z"]), "gsm8k_test")
    with pytest.raises(ItemMismatchError):
        JointBootstrap({"A": ModelRuns.from_dirs("A", [a]), "B": ModelRuns.from_dirs("B", [b])}, n_boot=10)


def test_seed_from_path():
    assert seed_from_path("results/variants/v/lora_lr2e-4_s3/eval/mmlu") == 3
    assert seed_from_path("results/lora_lr2e-4_s0_r64_all/eval/mmlu") == 0
    assert seed_from_path("results/base_bf16/eval/mmlu") is None


def test_unpaired_seeds_are_flagged(tmp_path):
    rows = gsm8k_rows([1, 0, 1, 1])
    a = [write_eval(tmp_path / f"full_lr1e-5_s{s}" / "eval" / "gsm8k_test", rows, "gsm8k_test") for s in (1, 2)]
    b = [write_eval(tmp_path / f"lora_lr1e-4_s{s}" / "eval" / "gsm8k_test", rows, "gsm8k_test") for s in (1, 3)]
    res = paired_bootstrap(ModelRuns.from_dirs("A", a), ModelRuns.from_dirs("B", b), n_boot=50)
    assert not res.seeds_paired
    b2 = [write_eval(tmp_path / f"lora_lr1e-4_s{s}" / "eval" / "gsm8k_test", rows, "gsm8k_test") for s in (2,)]
    res2 = paired_bootstrap(ModelRuns.from_dirs("A", a), ModelRuns.from_dirs("B", [b[0]] + b2), n_boot=50)
    assert res2.seeds_paired and res2.delta.point == 0.0


# ---------------------------------------------------------------------------- CLI

def test_cli_paired(tmp_path, capsys):
    base = write_eval(tmp_path / "base_bf16" / "eval" / "gsm8k_val", gsm8k_rows([i % 2 == 0 for i in range(200)]),
                      "gsm8k_val")
    runs = [write_eval(tmp_path / f"lora_lr1e-4_s{s}" / "eval" / "gsm8k_val",
                       gsm8k_rows([i % 2 == 0 or i % 5 == s for i in range(200)]), "gsm8k_val") for s in (1, 2, 3)]
    assert main(["paired", "--a", *map(str, runs), "--b", str(base), "--n-boot", "300"]) == 0
    out = capsys.readouterr().out
    assert "A − B = +" in out and "seeds: 1, 2, 3" in out and "rule:" in out
    assert main(["paired", "--a", str(runs[0]), "--b", str(base), "--metric", "strict", "--n-boot", "100",
                 "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["metric"] == "strict" and payload["a"]["seeds"] == [1] and payload["n_items"] == 200
    other = write_eval(tmp_path / "other" / "eval" / "gsm8k_val", gsm8k_rows([1] * 199), "gsm8k_val")
    assert main(["paired", "--a", str(other), "--b", str(base), "--n-boot", "10"]) == 2
    assert "error" in capsys.readouterr().err
