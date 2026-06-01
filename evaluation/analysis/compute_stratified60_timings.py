"""
compute_stratified60_timings.py — Stratified-60 timing tables for paper.

For each dataset, intersect _ckpt_ids across the listed backends (so all backends
score the same 60 questions), then stratified-sample 60 from the intersection
with min 1 per question type and the rest proportional to type frequency.
Then run the same metrics as analyze_timings.py on the filtered subset.

Output: logs/efficiency/stratified60_<dataset>.txt and stratified60_ids.json.

Excludes:
- HotpotQA LOTUS checkpoint (n=40, not enough samples — user will rerun).
- All ablation files.
- Datasets where PZ has no time data (PZ MMQA, PZ HybridQA, PZ ManyModalQA).
"""
from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

# Datasets to process: dataset name -> list of (backend_label, checkpoint_path)
DATASETS: dict[str, list[tuple[str, str]]] = {
    "TAT-QA": [
        ("PZ",      "logs/gpt-5-mini/TAT-QA/tatqa_checkpoint_gpt-5-mini.jsonl"),
        ("LOTUS",   "logs/gpt-5-mini/TAT-QA/lotus_tatqa_checkpoint_gpt-5-mini.jsonl"),
        ("Nirvana", "logs/gpt-5-mini/TAT-QA/nirvana_tatqa_checkpoint_gpt-5-mini.jsonl"),
    ],
    "HotpotQA": [
        ("PZ",      "logs/gpt-5-mini/HotpotQA/hotpotqa_checkpoint_gpt-5-mini.jsonl"),
        ("LOTUS",   "logs/gpt-5-mini/HotpotQA/lotus_hotpotqa_checkpoint_gpt-5-mini__strat60.jsonl"),
        ("Nirvana", "logs/gpt-5-mini/HotpotQA/nirvana_hotpotqa_checkpoint_gpt-5-mini.jsonl"),
    ],
    "HybridQA": [
        ("PZ",      "logs/gpt-5-mini/HybridQA/hybridqa_checkpoint_gpt-5-mini__strat60.jsonl"),
        ("LOTUS",   "logs/gpt-5-mini/HybridQA/lotus_hybridqa_checkpoint_gpt-5-mini.jsonl"),
        ("Nirvana", "logs/gpt-5-mini/HybridQA/nirvana_hybridqa_checkpoint_gpt-5-mini.jsonl"),
    ],
    "MMQA": [
        ("PZ",      "logs/gpt-5-mini/MMQA/abacus_mmqa_checkpoint_gpt-5-mini__strat60.jsonl"),
        ("LOTUS",   "logs/gpt-5-mini/MMQA/lotus_mmqa_checkpoint_gpt-5-mini.jsonl"),
        ("Nirvana", "logs/gpt-5-mini/MMQA/nirvana_mmqa_checkpoint_gpt-5-mini.jsonl"),
    ],
    "ManyModalQA": [
        ("PZ",      "logs/gpt-5-mini/ManyModalQA/manymodal_checkpoint_gpt-5-mini__strat60.jsonl"),
        ("LOTUS",   "logs/gpt-5-mini/ManyModalQA/lotus_manymodal_checkpoint_gpt-5-mini.jsonl"),
        ("Nirvana", "logs/gpt-5-mini/ManyModalQA/nirvana_manymodal_checkpoint_gpt-5-mini.jsonl"),
    ],
}

PIPELINES = ["naive", "hardcoded", "compiled", "codetree", "codex"]
N_TARGET = 60
SEED = 42


def _load(path: Path) -> list[dict]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def _score_key(record: dict, pipeline: str, metric: str) -> str | None:
    full = f"{metric}_{pipeline}"
    if full in record:
        return full
    short_map = {"naive": "n", "hardcoded": "h", "compiled": "c", "codetree": "ct", "codex": "cx"}
    short = f"{metric}_{short_map[pipeline]}"
    return short if short in record else None


def stratified_sample_60(records: list[dict], n_target: int = N_TARGET, seed: int = SEED) -> list[dict]:
    """Stratified sample by `type` field: min 1 per type, rest proportional.

    Uses largest-remainder method for the proportional part. Spillover (when a
    type's quota exceeds its available count) is redistributed to types with
    remaining capacity.
    """
    by_type: dict[str, list[dict]] = {}
    for r in records:
        t = r.get("type", "?")
        by_type.setdefault(t, []).append(r)

    types = list(by_type.keys())
    counts = {t: len(by_type[t]) for t in types}
    n_types = len(types)
    total = sum(counts.values())

    if total < n_target:
        # Not enough records — return all
        return list(records)

    # Drop types we can't afford min-1 quota for (only if n_types > n_target)
    if n_types > n_target:
        # Keep top-N most frequent types; drop rare ones
        types = sorted(types, key=lambda t: -counts[t])[:n_target]
        counts = {t: counts[t] for t in types}
        n_types = len(types)
        total = sum(counts.values())

    # Min 1 per type
    quota = {t: 1 for t in types}
    remaining = n_target - n_types

    # Proportional distribution (largest-remainder method)
    raw = {t: counts[t] / total * remaining for t in types}
    floors = {t: int(raw[t]) for t in types}
    leftover = remaining - sum(floors.values())
    fracs = sorted(types, key=lambda t: raw[t] - floors[t], reverse=True)
    for t in fracs[:leftover]:
        floors[t] += 1

    for t in types:
        quota[t] += floors[t]

    # Cap by available count
    for t in types:
        if quota[t] > counts[t]:
            quota[t] = counts[t]

    # Redistribute deficit
    deficit = n_target - sum(quota.values())
    while deficit > 0:
        room = sorted(types, key=lambda t: counts[t] - quota[t], reverse=True)
        added = False
        for t in room:
            if quota[t] < counts[t]:
                quota[t] += 1
                deficit -= 1
                added = True
                if deficit == 0:
                    break
        if not added:
            break

    rng = random.Random(seed)
    selected = []
    for t in types:
        bucket = list(by_type[t])
        rng.shuffle(bucket)
        selected.extend(bucket[: quota[t]])

    return selected


def analyze_subset(records: list[dict], label: str, lines: list[str]) -> None:
    """Same metric layout as analyze_timings.py, written into `lines` list."""
    if not records:
        lines.append(f"  (empty: {label})")
        return

    lines.append("")
    lines.append("=" * 100)
    lines.append(f"Backend: {label}")
    lines.append(f"  N samples: {len(records)}")
    lines.append("=" * 100)
    lines.append(
        f"  {'Pipeline':<10} {'time_total':>11} {'time_map':>10} {'time_exec':>10} "
        f"{'EM/total':>9} {'F1/total':>9} {'LLM/total':>10} "
        f"{'EM/map':>8} {'F1/map':>8} {'LLM/map':>9}"
    )
    lines.append(
        f"  {'-' * 10} {'-' * 11} {'-' * 10} {'-' * 10} "
        f"{'-' * 9} {'-' * 9} {'-' * 10} "
        f"{'-' * 8} {'-' * 8} {'-' * 9}"
    )

    for pipe in PIPELINES:
        t_tot_key = f"time_total_{pipe}"
        t_map_key = f"time_mapping_{pipe}"
        if not any((r.get(t_tot_key, 0) or 0) > 0 for r in records):
            continue

        t_total_vals = [r[t_tot_key] for r in records if (r.get(t_tot_key, 0) or 0) > 0]
        t_map_vals = [r[t_map_key] for r in records if (r.get(t_map_key, 0) or 0) > 0]
        t_total = statistics.mean(t_total_vals) if t_total_vals else 0.0
        t_map = statistics.mean(t_map_vals) if t_map_vals else 0.0
        exec_vals = [
            max((r.get(t_tot_key, 0) or 0) - (r.get(t_map_key, 0) or 0), 0)
            for r in records if (r.get(t_tot_key, 0) or 0) > 0
        ]
        t_exec = statistics.mean(exec_vals) if exec_vals else 0.0

        em_k = _score_key(records[0], pipe, "em")
        f1_k = _score_key(records[0], pipe, "f1")
        llm_k = _score_key(records[0], pipe, "llm")

        def ratio_mean(score_key, time_key):
            if score_key is None:
                return 0.0
            ratios = []
            for r in records:
                t = r.get(time_key, 0) or 0
                if t > 0:
                    ratios.append((r.get(score_key, 0) or 0) / t)
            return statistics.mean(ratios) if ratios else 0.0

        em_per_total = ratio_mean(em_k, t_tot_key)
        f1_per_total = ratio_mean(f1_k, t_tot_key)
        llm_per_total = ratio_mean(llm_k, t_tot_key)
        em_per_map = ratio_mean(em_k, t_map_key)
        f1_per_map = ratio_mean(f1_k, t_map_key)
        llm_per_map = ratio_mean(llm_k, t_map_key)

        lines.append(
            f"  {pipe:<10} {t_total:>10.2f}s {t_map:>9.2f}s {t_exec:>9.2f}s "
            f"{em_per_total:>9.4f} {f1_per_total:>9.4f} {llm_per_total:>10.4f} "
            f"{em_per_map:>8.4f} {f1_per_map:>8.4f} {llm_per_map:>9.4f}"
        )


def main() -> None:
    out_dir = ROOT / "logs" / "efficiency"
    out_dir.mkdir(parents=True, exist_ok=True)

    chosen_ids = {}  # dataset -> list of selected _ckpt_ids
    overview = []

    for dataset, backends in DATASETS.items():
        # Load all backend records
        all_records = {}
        for label, path in backends:
            recs = _load(ROOT / path)
            all_records[label] = {r["_ckpt_id"]: r for r in recs}

        # Intersect _ckpt_ids across all backends
        id_sets = [set(d.keys()) for d in all_records.values()]
        common_ids = set.intersection(*id_sets) if id_sets else set()

        if not common_ids:
            print(f"[skip] {dataset}: no common _ckpt_ids")
            continue

        # Pick the backend whose records carry the `type` field. Some PZ
        # benchmarks store only `q_type` (lowercase); LOTUS/Nirvana store
        # canonical `type`. Use whichever has it for stratified sampling so
        # the type distribution displays correctly.
        type_backend = None
        for label, recs in all_records.items():
            sample_id = next(iter(common_ids))
            if recs[sample_id].get("type"):
                type_backend = label
                break
        if type_backend is None:
            type_backend = next(iter(all_records.keys()))
        first_backend = all_records[type_backend]
        common_records = [first_backend[i] for i in sorted(common_ids)]

        sampled = stratified_sample_60(common_records, n_target=N_TARGET, seed=SEED)
        sampled_ids = [r["_ckpt_id"] for r in sampled]
        chosen_ids[dataset] = sampled_ids

        # Type distribution check
        from collections import Counter
        type_dist = Counter(r.get("type", "?") for r in sampled)
        overview.append(f"{dataset}: |intersect|={len(common_ids)}, |sampled|={len(sampled)}, "
                        f"types={dict(type_dist)}")

        # Build output for each backend, filtered to sampled ids
        lines = [f"Dataset: {dataset}",
                 f"  Stratified-{N_TARGET} sample (seed={SEED}, min 1 per type, rest proportional)",
                 f"  Intersection of _ckpt_ids: {len(common_ids)} | Sampled: {len(sampled)}",
                 f"  Type distribution: {dict(type_dist)}"]

        for label, _ in backends:
            sub_records = [all_records[label][i] for i in sampled_ids]
            analyze_subset(sub_records, label, lines)

        out_path = out_dir / f"stratified60_{dataset.lower().replace('-', '')}.txt"
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[ok]   {dataset} -> {out_path}")

    (out_dir / "stratified60_ids.json").write_text(
        json.dumps(chosen_ids, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== Overview ===")
    for line in overview:
        print(line)


if __name__ == "__main__":
    main()
