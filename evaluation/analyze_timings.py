"""
analyze_timings.py — Read benchmark checkpoint JSONLs and print per-pipeline
timing + efficiency stats (EM/F1/LLM divided by total_time and mapping_time).

Usage:
    python analyze_timings.py [path/to/checkpoint.jsonl]
    python analyze_timings.py logs/gpt-5-mini/HotpotQA/lotus_hotpotqa_checkpoint_gpt-5-mini.jsonl
    python analyze_timings.py            # auto-scan all checkpoints under logs/

Per-pipeline metrics:
  - time_total: avg wall-clock per pipeline (sec)
  - time_mapping: avg LLM-call time per pipeline (sec)
  - time_exec: time_total - time_mapping (operator/exec side)
  - EM/total, F1/total, LLM/total: end-to-end efficiency (per-query mean of ratio)
  - EM/map, F1/map, LLM/map: codegen-only efficiency (excludes operator exec)

Score keys are auto-detected (em_naive vs em_n etc. across PZ/LOTUS/Nirvana).
Pipelines with no completed samples (time==0 everywhere) are skipped.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

PIPELINES = ["naive", "hardcoded", "compiled", "codetree", "codex"]


def _score_key(record: dict, pipeline: str, metric: str) -> str | None:
    """Find the result-dict field for `<metric>_<pipeline>` (or short alias)."""
    full = f"{metric}_{pipeline}"
    if full in record:
        return full
    # short aliases used by some Nirvana files (em_n, em_h, em_c, em_ct, em_cx)
    short_map = {
        "naive": "n",
        "hardcoded": "h",
        "compiled": "c",
        "codetree": "ct",
        "codex": "cx",
    }
    short = f"{metric}_{short_map[pipeline]}"
    return short if short in record else None


def _load(path: Path) -> list[dict]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _ratio_mean(records: list[dict], score_key: str, time_key: str) -> float:
    """Mean of (score / time) over records where time > 0."""
    ratios = []
    for r in records:
        t = r.get(time_key, 0) or 0
        if t > 0:
            ratios.append((r.get(score_key, 0) or 0) / t)
    return statistics.mean(ratios) if ratios else 0.0


def _avg(records: list[dict], key: str, only_nonzero: bool = False) -> float:
    vals = []
    for r in records:
        v = r.get(key, 0) or 0
        if only_nonzero and v <= 0:
            continue
        vals.append(v)
    return statistics.mean(vals) if vals else 0.0


def analyze(path: Path) -> None:
    records = _load(path)
    if not records:
        print(f"  (empty: {path.name})")
        return

    print(f"\n{'=' * 100}")
    print(f"Checkpoint: {path}")
    print(f"  N samples: {len(records)}")
    print(f"{'=' * 100}")

    # Header
    print(f"  {'Pipeline':<10} {'time_total':>11} {'time_map':>10} {'time_exec':>10} "
          f"{'EM/total':>9} {'F1/total':>9} {'LLM/total':>10} "
          f"{'EM/map':>8} {'F1/map':>8} {'LLM/map':>9}")
    print(f"  {'-' * 10} {'-' * 11} {'-' * 10} {'-' * 10} "
          f"{'-' * 9} {'-' * 9} {'-' * 10} "
          f"{'-' * 8} {'-' * 8} {'-' * 9}")

    for pipe in PIPELINES:
        t_tot_key = f"time_total_{pipe}"
        t_map_key = f"time_mapping_{pipe}"

        # Skip pipelines that never ran (no timing data)
        if not any((r.get(t_tot_key, 0) or 0) > 0 for r in records):
            continue

        t_total = _avg(records, t_tot_key, only_nonzero=True)
        t_map = _avg(records, t_map_key, only_nonzero=True)
        # exec mean computed from per-record subtraction over rows where total>0
        exec_vals = [
            max((r.get(t_tot_key, 0) or 0) - (r.get(t_map_key, 0) or 0), 0)
            for r in records if (r.get(t_tot_key, 0) or 0) > 0
        ]
        t_exec = statistics.mean(exec_vals) if exec_vals else 0.0

        # Find score keys
        em_k = _score_key(records[0], pipe, "em")
        f1_k = _score_key(records[0], pipe, "f1")
        llm_k = _score_key(records[0], pipe, "llm")

        em_per_total = _ratio_mean(records, em_k, t_tot_key) if em_k else 0.0
        f1_per_total = _ratio_mean(records, f1_k, t_tot_key) if f1_k else 0.0
        llm_per_total = _ratio_mean(records, llm_k, t_tot_key) if llm_k else 0.0
        em_per_map = _ratio_mean(records, em_k, t_map_key) if em_k else 0.0
        f1_per_map = _ratio_mean(records, f1_k, t_map_key) if f1_k else 0.0
        llm_per_map = _ratio_mean(records, llm_k, t_map_key) if llm_k else 0.0

        print(f"  {pipe:<10} {t_total:>10.2f}s {t_map:>9.2f}s {t_exec:>9.2f}s "
              f"{em_per_total:>9.4f} {f1_per_total:>9.4f} {llm_per_total:>10.4f} "
              f"{em_per_map:>8.4f} {f1_per_map:>8.4f} {llm_per_map:>9.4f}")


def main():
    args = sys.argv[1:]
    if args:
        for p in args:
            analyze(Path(p))
    else:
        # Auto-scan all checkpoint files
        root = Path("logs")
        if not root.exists():
            print("ERROR: logs/ directory not found. Pass an explicit checkpoint path.")
            sys.exit(1)
        ckpts = sorted(root.rglob("*_checkpoint_*.jsonl"))
        if not ckpts:
            print("ERROR: no checkpoint .jsonl files found under logs/.")
            sys.exit(1)
        print(f"Found {len(ckpts)} checkpoint(s).")
        for p in ckpts:
            analyze(p)


if __name__ == "__main__":
    main()
