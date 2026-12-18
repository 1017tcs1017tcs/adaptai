"""S9.1: paired two-level bootstrap and the decision rules registered in plan §1.

Per-item correctness is read from each evaluation folder (``predictions.jsonl`` + ``metrics.json``).
A *model* is one or more seeds of a run (a base model is a single deterministic "seed"). All
comparisons are paired: both sides are scored on the same items in the same order, and that is
checked before any number is computed.

Bootstrap (configs/base.yaml ``significance``): B = 10,000 replicates, RNG seed 2026. In each replicate
  1. the seed IDs are resampled with replacement, with one draw shared by every multi-seed model
     that has the same seed IDs (seed k gives every method the same data order); a single-run
     model (the base models) keeps its one score;
  2. the item indices are resampled with replacement, with the same indices for every model; for
     MMLU the draw is made within each subject at its original size, so the subject mix is fixed;
  3. each model's score is the mean over the drawn seeds and items.
The 2.5 and 97.5 percentiles of a difference across replicates give its 95% CI. Seed and item
draws use two child streams of ``SeedSequence(2026)``, drawn one replicate at a time, so the
results do not depend on the chunk size or on which other models are bootstrapped alongside.

Rules (plan §1):
  * real difference: |mean Δ| > max(seed range A, seed range B) and the 95% CI excludes 0;
  * recovery ratio Δ_GSM8K(method) / Δ_GSM8K(Full), defined only when Full's Δ > 0 and its CI
    excludes 0; replicates with Full Δ <= 0 are dropped and counted;
  * large recovery (>= 80%): supported / consistent / not supported / undefined;
  * QLoRA vs LoRA "similar" within ±2 pp: similar / not similar / unresolved.

CLI:
    python -m adaptai.stats paired --a <eval dir> [<eval dir> ...] --b <eval dir> [...] [--metric M]
e.g. python -m adaptai.stats paired --a results/variants/gsm8k_filtered/full_lr5e-6_s0/eval/gsm8k_val \\
                                    --b results/variants/gsm8k_filtered/base_bf16/eval/gsm8k_val
Run-relative paths (e.g. base_bf16/eval/gsm8k_val) resolve under the selected results namespace.
Several --a (or --b) folders are treated as seeds of one model (seed IDs read from ``_s<k>`` in
the run folder name). Metrics: GSM8K flexible|strict|parse_fail|hash_format; MMLU all|math|
non_math|<subject>; HellaSwag accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

N_BOOT = 10_000
RNG_SEED = 2026
CHUNK_SIZE = 250
LARGE_RECOVERY = 0.80
SIMILAR_MARGIN = 0.02  # ±2 pp, in proportion units

# Per-item columns (0/1) available for each task family; the first one is the default metric.
GSM8K_COLUMNS = {"flexible": "correct_flexible", "strict": "correct_strict",
                 "parse_fail": "parse_fail", "hash_format": "has_hash_format"}
MMLU_GROUPS_FALLBACK = {
    "math": ["abstract_algebra", "college_mathematics", "elementary_mathematics",
             "high_school_mathematics", "high_school_statistics"],
    "non_math": ["high_school_european_history", "high_school_us_history", "high_school_world_history",
                 "prehistory", "anatomy", "college_biology", "high_school_biology",
                 "high_school_psychology", "professional_psychology"],
}


class ItemMismatchError(ValueError):
    """Two evaluations do not cover the same items in the same order."""


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------

def task_kind(task: str) -> str:
    for kind in ("gsm8k", "mmlu", "hellaswag"):
        if task.startswith(kind):
            return kind
    raise ValueError(f"unknown task {task!r}: expected gsm8k_*, mmlu or hellaswag")


def mmlu_groups() -> dict[str, list[str]]:
    """Pre-registered MMLU subject groups (configs/mmlu_subjects.yaml)."""
    try:
        from adaptai.config import load_yaml
        groups = load_yaml("mmlu_subjects.yaml")
        return {"math": list(groups["math"]), "non_math": list(groups["non_math"])}
    except Exception:  # pragma: no cover - only if configs/ is unavailable
        return {k: list(v) for k, v in MMLU_GROUPS_FALLBACK.items()}


@dataclass
class EvalItems:
    """Per-item results of one model on one task."""
    path: Path
    task: str
    kind: str
    keys: list[tuple]                 # item identity, compared across runs
    columns: dict[str, np.ndarray]    # metric name -> 0/1 float array
    subjects: np.ndarray | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.keys)


def _text_id(text: str | None) -> str | None:
    return None if text is None else hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def load_eval(eval_dir: str | Path) -> EvalItems:
    """Read ``predictions.jsonl`` (+ ``metrics.json``) from one evaluation folder.

    The task comes from metrics.json (``task``) or, failing that, from the folder name.
    Item identity: GSM8K (index, question text, gold); MMLU (subject, index, gold);
    HellaSwag (index, gold).
    """
    eval_dir = Path(eval_dir)
    pred = eval_dir / "predictions.jsonl"
    if not pred.exists():
        raise FileNotFoundError(f"{pred} not found")
    metrics_path = eval_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    task = metrics.get("task") or eval_dir.name
    kind = task_kind(task)
    rows = [json.loads(line) for line in pred.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{pred} is empty")
    if "n" in metrics and metrics["n"] != len(rows):
        raise ValueError(f"{pred}: {len(rows)} rows but metrics.json says n={metrics['n']}")

    def col(name: str) -> np.ndarray:
        return np.array([bool(r.get(name)) for r in rows], dtype=np.float64)

    subjects = None
    if kind == "gsm8k":
        keys = [(r["index"], _text_id(r.get("question")), r.get("gold")) for r in rows]
        columns = {m: col(c) for m, c in GSM8K_COLUMNS.items() if c in rows[0]}
    elif kind == "mmlu":
        keys = [(r["subject"], r["index"], r.get("gold"), r.get("num_shots", 5)) for r in rows]
        columns = {"all": col("correct")}
        subjects = np.array([r["subject"] for r in rows])
    else:
        keys = [(r["index"], r.get("gold")) for r in rows]
        columns = {"accuracy": col("correct")}
    items = EvalItems(eval_dir, task, kind, keys, columns, subjects, metrics)
    eval_variant(items)  # reject a copied result whose recorded variant conflicts with its directory
    return items


def eval_variant(items: EvalItems) -> str | None:
    parts = items.path.resolve().parts
    meta = items.metrics.get("meta") or {}
    recorded = meta.get("variant")
    if len(parts) >= 5 and parts[-5] == "variants" and parts[-2] == "eval":
        name = parts[-4]
        if "variant" in meta and recorded != name:
            raise ItemMismatchError(f"{items.path}: recorded variant {recorded!r} differs from folder {name!r}")
        return name
    return recorded


def check_same_items(a: EvalItems, b: EvalItems) -> None:
    """Raise ItemMismatchError unless ``a`` and ``b`` cover the same items in the same order."""
    if eval_variant(a) != eval_variant(b):
        raise ItemMismatchError(f"Different model variants: {a.path} vs {b.path}")
    if a.kind != b.kind:
        raise ItemMismatchError(f"different tasks: {a.path} ({a.task}) vs {b.path} ({b.task})")
    if a.keys == b.keys:
        return
    if a.n != b.n:
        raise ItemMismatchError(f"{a.path} has {a.n} items, {b.path} has {b.n}")
    if sorted(a.keys, key=repr) == sorted(b.keys, key=repr):
        raise ItemMismatchError(f"{a.path} and {b.path} have the same items in a different order")
    first = next(i for i, (x, y) in enumerate(zip(a.keys, b.keys)) if x != y)
    raise ItemMismatchError(f"item {first} differs: {a.path} has {a.keys[first]}, "
                            f"{b.path} has {b.keys[first]}")


def metric_values(items: EvalItems, metric: str | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (per-item 0/1 values, subject strata or None) for ``metric`` on ``items``.

    GSM8K: flexible (default) | strict | parse_fail | hash_format.
    MMLU: all (default) | math | non_math | <subject name>; always stratified by subject.
    HellaSwag: accuracy (default).
    """
    if items.kind == "mmlu":
        metric = metric or "all"
        values, subjects = items.columns["all"], items.subjects
        if metric != "all":
            groups = mmlu_groups()
            wanted = groups.get(metric, [metric])
            mask = np.isin(subjects, wanted)
            if not mask.any():
                raise KeyError(f"MMLU metric {metric!r} matches no subject in {items.path}")
            values, subjects = values[mask], subjects[mask]
        return values, subjects
    metric = metric or next(iter(items.columns))
    if metric not in items.columns:
        raise KeyError(f"{items.task} has no metric {metric!r} (have {sorted(items.columns)})")
    return items.columns[metric], None


SEED_RE = re.compile(r"_s(\d+)(?:_|$)")


def seed_from_path(path: str | Path) -> int | None:
    """Seed ID from the run folder name (``<method>_lr<lr>_s<k>[...]``), if any."""
    for part in reversed(Path(path).parts):
        m = SEED_RE.search(part)
        if m:
            return int(m.group(1))
    return None


@dataclass
class ModelRuns:
    """One model on one task: one or more seeds (a base model has seeds == (None,))."""
    name: str
    seeds: tuple
    evals: list[EvalItems]

    @classmethod
    def from_dirs(cls, name: str, dirs: Sequence[str | Path], seeds: Sequence[int | None] | None = None
                  ) -> "ModelRuns":
        evals = [load_eval(d) for d in dirs]
        if seeds is None:
            seeds = [seed_from_path(d) for d in dirs]
            if len(dirs) > 1 and (None in seeds or len(set(seeds)) != len(seeds)):
                seeds = list(range(len(dirs)))
        order = sorted(range(len(evals)), key=lambda i: (seeds[i] is None, seeds[i] or 0))
        return cls(name, tuple(seeds[i] for i in order), [evals[i] for i in order])

    def matrix(self, metric: str | None = None) -> tuple[np.ndarray, np.ndarray | None]:
        """(seeds × items) matrix of 0/1 values and the item strata; checks item identity across seeds."""
        for other in self.evals[1:]:
            check_same_items(self.evals[0], other)
        rows, strata = [], None
        for ev in self.evals:
            values, strata = metric_values(ev, metric)
            rows.append(values)
        return np.vstack(rows), strata

    def seed_scores(self, metric: str | None = None) -> np.ndarray:
        return self.matrix(metric)[0].mean(axis=1)


# --------------------------------------------------------------------------------------------
# Bootstrap
# --------------------------------------------------------------------------------------------

def stratum_positions(strata: np.ndarray | None, n: int) -> list[np.ndarray]:
    """Item positions of each stratum, in order of first appearance (one stratum if None)."""
    if strata is None:
        return [np.arange(n)]
    strata = np.asarray(strata)
    _, first, inverse = np.unique(strata, return_index=True, return_inverse=True)
    order = np.argsort(first)
    return [np.flatnonzero(inverse == k) for k in order]


def resample_items(rng: np.random.Generator, positions: list[np.ndarray]) -> np.ndarray:
    """One item draw: within each stratum, sample its positions with replacement at its size."""
    return np.concatenate([p[rng.integers(0, len(p), size=len(p))] for p in positions])


def bootstrap_means(matrices: Mapping[str, np.ndarray], seed_ids: Mapping[str, Sequence] | None = None,
                    strata: np.ndarray | None = None, n_boot: int = N_BOOT, rng_seed: int = RNG_SEED,
                    chunk_size: int = CHUNK_SIZE) -> dict[str, np.ndarray]:
    """Bootstrap replicates of each model's mean score, all from the same seed and item draws.

    ``matrices`` maps a model name to a (seeds × items) 0/1 array; every array must have the same
    number of items in the same order. A one-row array is a deterministic model (no seed resampling).
    Multi-row models with the same seed IDs share one seed draw per replicate; models whose seed
    IDs differ get separate draws (they cannot be paired by seed). Returns name -> (n_boot,) array.
    """
    names = list(matrices)
    mats = {k: np.asarray(v, dtype=np.float64) for k, v in matrices.items()}
    mats = {k: (v[None, :] if v.ndim == 1 else v) for k, v in mats.items()}
    n_items = {v.shape[1] for v in mats.values()}
    if len(n_items) != 1:
        raise ItemMismatchError(f"models have different item counts: { {k: v.shape[1] for k, v in mats.items()} }")
    n = n_items.pop()
    if n == 0:
        raise ValueError("no items")
    if strata is not None and len(strata) != n:
        raise ValueError("strata length does not match the number of items")
    seed_ids = dict(seed_ids or {})
    # Seed groups: multi-row models with identical seed-ID tuples share a draw.
    groups: dict[tuple, list[str]] = {}
    for k in names:
        s = mats[k].shape[0]
        if s > 1:
            ids = tuple(seed_ids.get(k, range(s)))
            if len(ids) != s:
                raise ValueError(f"{k}: {len(ids)} seed IDs for {s} rows")
            groups.setdefault(ids, []).append(k)
    group_keys = sorted(groups, key=repr)

    seed_ss, item_ss = np.random.SeedSequence(rng_seed).spawn(2)
    seed_rng, item_rng = np.random.default_rng(seed_ss), np.random.default_rng(item_ss)
    positions = stratum_positions(strata, n)
    out = {k: np.empty(n_boot) for k in names}
    for start in range(0, n_boot, chunk_size):
        c = min(chunk_size, n_boot - start)
        idx = np.empty((c, n), dtype=np.int64)
        seed_draws = {g: np.empty((c, len(g)), dtype=np.int64) for g in group_keys}
        for r in range(c):  # one replicate at a time: the stream does not depend on chunk_size
            for g in group_keys:
                seed_draws[g][r] = seed_rng.integers(0, len(g), size=len(g))
            idx[r] = resample_items(item_rng, positions)
        flat = (idx + (np.arange(c) * n)[:, None]).ravel()
        item_w = np.bincount(flat, minlength=c * n).reshape(c, n) / n  # weight of each item per replicate
        for k in names:
            m = mats[k]
            if m.shape[0] == 1:
                out[k][start:start + c] = item_w @ m[0]
                continue
            g = next(g for g in group_keys if k in groups[g])
            draws = seed_draws[g]
            seed_w = np.zeros((c, m.shape[0]))
            np.add.at(seed_w, (np.repeat(np.arange(c), draws.shape[1]), draws.ravel()), 1.0 / draws.shape[1])
            out[k][start:start + c] = np.einsum("cn,cn->c", seed_w @ m, item_w)
    return out


@dataclass
class Interval:
    point: float
    low: float
    high: float

    @property
    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0

    def pp(self, digits: int = 1, signed: bool = True) -> str:
        f = f"{{:+.{digits}f}}" if signed else f"{{:.{digits}f}}"
        return f"{f.format(100 * self.point)} [{f.format(100 * self.low)}, {f.format(100 * self.high)}]"


def percentile_ci(replicates: np.ndarray, point: float, level: float = 0.95) -> Interval:
    a = (1 - level) / 2
    lo, hi = np.percentile(replicates, [100 * a, 100 * (1 - a)])
    return Interval(float(point), float(lo), float(hi))


class JointBootstrap:
    """All models on one task metric, bootstrapped together from the same draws.

    ``models`` maps name -> ModelRuns. Every model must cover the same items in the same order.
    """

    def __init__(self, models: Mapping[str, ModelRuns], metric: str | None = None, n_boot: int = N_BOOT,
                 rng_seed: int = RNG_SEED, chunk_size: int = CHUNK_SIZE):
        if not models:
            raise ValueError("no models")
        names = list(models)
        ref = models[names[0]].evals[0]
        for k in names:
            for ev in models[k].evals:
                check_same_items(ref, ev)
        self.metric, self.n_boot, self.rng_seed = metric, n_boot, rng_seed
        self.models = dict(models)
        self.matrices, strata = {}, None
        for k in names:
            self.matrices[k], strata = models[k].matrix(metric)
        self.strata = strata
        self.n_items = self.matrices[names[0]].shape[1]
        seed_ids = {k: models[k].seeds for k in names}
        self.reps = bootstrap_means(self.matrices, seed_ids, strata, n_boot, rng_seed, chunk_size)
        multi = {models[k].seeds for k in names if len(models[k].seeds) > 1}
        self.seeds_paired = len(multi) <= 1

    def mean(self, name: str) -> float:
        return float(self.matrices[name].mean())

    def seed_scores(self, name: str) -> np.ndarray:
        return self.matrices[name].mean(axis=1)

    def seed_range(self, name: str) -> float:
        return seed_range(self.seed_scores(name))

    def std(self, name: str) -> float | None:
        s = self.seed_scores(name)
        return float(np.std(s, ddof=1)) if len(s) > 1 else None

    def delta_reps(self, a: str, b: str) -> np.ndarray:
        return self.reps[a] - self.reps[b]

    def delta(self, a: str, b: str) -> Interval:
        return percentile_ci(self.delta_reps(a, b), self.mean(a) - self.mean(b))

    def rule(self, a: str, b: str) -> "RuleResult":
        return real_difference(self.delta(a, b), self.seed_scores(a), self.seed_scores(b))


@dataclass
class PairedResult:
    mean_a: float
    mean_b: float
    delta: Interval
    n_items: int
    n_seeds_a: int
    n_seeds_b: int
    seeds_paired: bool
    rule: "RuleResult"


def paired_bootstrap(a: ModelRuns, b: ModelRuns, metric: str | None = None, n_boot: int = N_BOOT,
                     rng_seed: int = RNG_SEED, chunk_size: int = CHUNK_SIZE) -> PairedResult:
    """Paired change A − B on one task, with its 95% CI and the §1 rule."""
    jb = JointBootstrap({"A": a, "B": b}, metric, n_boot, rng_seed, chunk_size)
    return PairedResult(jb.mean("A"), jb.mean("B"), jb.delta("A", "B"), jb.n_items, len(a.seeds),
                        len(b.seeds), jb.seeds_paired, jb.rule("A", "B"))


# --------------------------------------------------------------------------------------------
# Rules (plan §1)
# --------------------------------------------------------------------------------------------

def seed_range(scores: Sequence[float]) -> float:
    """max − min of the per-seed scores (0 for a single deterministic run)."""
    scores = np.asarray(scores, dtype=np.float64)
    return float(scores.max() - scores.min()) if scores.size > 1 else 0.0


@dataclass
class RuleResult:
    delta: Interval
    range_a: float
    range_b: float
    n_seeds_a: int
    n_seeds_b: int
    beyond_seed_range: bool
    ci_excludes_zero: bool

    @property
    def real(self) -> bool:
        return self.beyond_seed_range and self.ci_excludes_zero

    @property
    def direction(self) -> str:
        if not self.real:
            return "no real difference"
        return "A > B" if self.delta.point > 0 else "A < B"


def real_difference(delta: Interval, seed_scores_a: Sequence[float], seed_scores_b: Sequence[float]
                    ) -> RuleResult:
    """§1: |mean Δ| > max(seed range A, seed range B) AND the 95% paired bootstrap CI excludes 0."""
    ra, rb = seed_range(seed_scores_a), seed_range(seed_scores_b)
    return RuleResult(delta, ra, rb, len(seed_scores_a), len(seed_scores_b),
                      abs(delta.point) > max(ra, rb), delta.excludes_zero)


@dataclass
class Recovery:
    defined: bool
    reason: str
    delta_method: Interval
    delta_full: Interval
    ratio: Interval | None = None
    n_dropped: int = 0
    n_used: int = 0
    verdict: str = "undefined"


def recovery_ratio(delta_method_reps: np.ndarray, delta_full_reps: np.ndarray, delta_method: Interval,
                   delta_full: Interval, threshold: float = LARGE_RECOVERY) -> Recovery:
    """Recovery ratio Δ(method) / Δ(Full) on GSM8K with the §1 definedness condition.

    Defined only when Full's Δ > 0 and its 95% CI excludes 0. The CI uses the replicates in which
    Full's Δ > 0; the others are dropped and counted.
    """
    if not (delta_full.point > 0 and delta_full.excludes_zero):
        why = "Full FT GSM8K Δ ≤ 0" if delta_full.point <= 0 else "Full FT GSM8K Δ CI includes 0"
        return Recovery(False, why, delta_method, delta_full)
    keep = delta_full_reps > 0
    n_dropped = int((~keep).sum())
    ratios = delta_method_reps[keep] / delta_full_reps[keep]
    ratio = percentile_ci(ratios, delta_method.point / delta_full.point)
    rec = Recovery(True, "", delta_method, delta_full, ratio, n_dropped, int(keep.sum()))
    rec.verdict = large_recovery_verdict(rec, threshold)
    return rec


def large_recovery_verdict(rec: Recovery, threshold: float = LARGE_RECOVERY) -> str:
    """§1: supported (CI lower bound ≥ 80%), consistent (point ≥ 80%, CI below), not supported, undefined."""
    if not rec.defined or rec.ratio is None:
        return "undefined"
    if rec.ratio.low >= threshold:
        return "supported"
    if rec.ratio.point >= threshold:
        return "consistent"
    return "not supported"


def similarity(diff: Interval, margin: float = SIMILAR_MARGIN) -> str:
    """§1 QLoRA vs LoRA: similar if the CI lies within ±margin (inclusive), not similar if it lies
    entirely outside (strictly beyond ±margin), otherwise unresolved."""
    if -margin <= diff.low and diff.high <= margin:
        return "similar"
    if diff.high < -margin or diff.low > margin:
        return "not similar"
    return "unresolved"


@dataclass
class Decomposition:
    compression: Interval   # NF4 base − bf16 base
    finetuning: Interval    # QLoRA − NF4 base
    total: Interval         # QLoRA − bf16 base (= compression + fine-tuning)


def qlora_decomposition(jb: JointBootstrap, bf16: str = "bf16", nf4: str = "nf4", qlora: str = "qlora"
                        ) -> Decomposition:
    """S9.1: total = [NF4 base − bf16 base] (compression) + [QLoRA − NF4 base] (fine-tuning)."""
    return Decomposition(jb.delta(nf4, bf16), jb.delta(qlora, nf4), jb.delta(qlora, bf16))


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------

def _fmt_rule(rule: RuleResult) -> str:
    parts = [f"|Δ| {'>' if rule.beyond_seed_range else '≤'} max seed range "
             f"({100 * max(rule.range_a, rule.range_b):.1f} pp)",
             f"CI {'excludes' if rule.ci_excludes_zero else 'includes'} 0"]
    verdict = "REAL DIFFERENCE" if rule.real else "not a real difference"
    return f"{verdict} ({'; '.join(parts)})"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m adaptai.stats", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("paired", help="paired change A − B on one task, with its 95%% bootstrap CI")
    pp.add_argument("--a", nargs="+", required=True, help="eval folder(s) of model A (several = seeds)")
    pp.add_argument("--b", nargs="+", required=True, help="eval folder(s) of model B (several = seeds)")
    pp.add_argument("--metric", default=None, help="flexible|strict|parse_fail|hash_format (GSM8K); "
                    "all|math|non_math|<subject> (MMLU); accuracy (HellaSwag)")
    pp.add_argument("--n-boot", type=int, default=N_BOOT)
    pp.add_argument("--seed", type=int, default=RNG_SEED)
    pp.add_argument("--json", action="store_true", help="print the result as JSON")
    args = p.parse_args(argv)

    from adaptai.config import results_root, variant

    def resolve_dir(raw):
        path = Path(raw)
        if path.is_absolute() or path.is_dir() or path.parts[0] == "results":
            return path
        return results_root() / path

    try:
        a = ModelRuns.from_dirs("A", [resolve_dir(p) for p in args.a])
        b = ModelRuns.from_dirs("B", [resolve_dir(p) for p in args.b])
        active = variant()
        if active and any(eval_variant(ev) != active for ev in (*a.evals, *b.evals)):
            raise ItemMismatchError(f"Each input must belong to the active variant {active!r}.")
        res = paired_bootstrap(a, b, args.metric, args.n_boot, args.seed)
    except (ItemMismatchError, FileNotFoundError, KeyError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    metric = args.metric or ("all" if a.evals[0].kind == "mmlu" else next(iter(a.evals[0].columns)))
    if args.json:
        print(json.dumps({
            "task": a.evals[0].task, "metric": metric, "n_items": res.n_items,
            "a": {"dirs": args.a, "seeds": list(a.seeds), "mean": res.mean_a},
            "b": {"dirs": args.b, "seeds": list(b.seeds), "mean": res.mean_b},
            "delta": res.delta.point, "ci": [res.delta.low, res.delta.high],
            "n_boot": args.n_boot, "rng_seed": args.seed, "seeds_paired": res.seeds_paired,
            "seed_range_a": res.rule.range_a, "seed_range_b": res.rule.range_b,
            "real_difference": res.rule.real}, indent=2))
        return 0
    print(f"task {a.evals[0].task}, metric {metric}, {res.n_items} paired items, "
          f"B = {args.n_boot}, RNG seed {args.seed}")
    for label, runs, mean in (("A", a, res.mean_a), ("B", b, res.mean_b)):
        seeds = ", ".join("base" if s is None else str(s) for s in runs.seeds)
        print(f"  {label}: {100 * mean:.2f}%  (seeds: {seeds})")
    print(f"  A − B = {res.delta.pp(2)} pp (95% paired bootstrap CI)")
    if not res.seeds_paired:
        print("  note: A and B have different seed IDs, so their seeds were resampled independently")
    print(f"  rule: {_fmt_rule(res.rule)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
