"""
rerun_stratified60.py — Rerun ONLY the 60 stratified IDs for the missing
(backend, dataset) pairs, instead of the full 300-sample benchmark.

Targets (4 missing combinations, see logs/efficiency/main_*.txt):
  - PZ      + HybridQA      (existing main ckpt has no time)
  - PZ      + MMQA          (existing main ckpt has no time)
  - PZ      + ManyModalQA   (existing main ckpt has no time)
  - LOTUS   + HotpotQA      (existing main ckpt only n=40)

Uses the 60 IDs already chosen in logs/efficiency/stratified60_ids.json
(produced by compute_stratified60_timings.py with seed=42).

Strategy: monkey-patch
  (a) `benchmarks._sampling.select_samples` so the benchmark sees only the
      60 chosen raw samples (filtered by the dataset's id field).
  (b) `benchmarks._checkpoint.checkpoint_path` so output goes to a new file
      with the `__strat60` tag, leaving existing checkpoints untouched.

Run:
  python rerun_stratified60.py                 # all 4 tasks, sequentially
  python rerun_stratified60.py --task pz_hybridqa
  python rerun_stratified60.py --list

After completion, update the relevant DATASETS entries in
compute_stratified60_timings.py to point at the new __strat60 checkpoints,
then re-run that script to refresh logs/efficiency/stratified60_*.txt.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
IDS_PATH = ROOT / "logs" / "efficiency" / "stratified60_ids.json"
CHECKPOINT_TAG = "strat60"

# task_key -> (benchmark module, dataset key in stratified60_ids.json, raw id field)
TASKS: dict[str, dict[str, str]] = {
    "pz_hybridqa": {
        "module":   "benchmarks.hybridqa",
        "dataset":  "HybridQA",
        "id_field": "question_id",
    },
    "pz_mmqa": {
        "module":   "benchmarks.abacus_mmqa",
        "dataset":  "MMQA",
        "id_field": "qid",
    },
    "pz_manymodal": {
        "module":   "benchmarks.manymodal",
        "dataset":  "ManyModalQA",
        "id_field": "id",
    },
    "lotus_hotpotqa": {
        "module":   "benchmarks.lotus_hotpotqa",
        "dataset":  "HotpotQA",
        "id_field": "_id",
    },
}


def _load_ids(dataset: str) -> set[str]:
    if not IDS_PATH.exists():
        sys.exit(f"ERROR: {IDS_PATH} not found. Run compute_stratified60_timings.py first.")
    data = json.loads(IDS_PATH.read_text(encoding="utf-8"))
    if dataset not in data:
        sys.exit(f"ERROR: dataset {dataset!r} not in {IDS_PATH}")
    return set(map(str, data[dataset]))


def run_one(task_key: str) -> int:
    task = TASKS[task_key]
    ids = _load_ids(task["dataset"])
    id_field = task["id_field"]

    # ---- Patch sampler ----
    import evaluation.benchmarks._sampling as samp

    def patched_select(samples, get_type, target_n, *, mode="stratified", seed=42):
        out = [s for s in samples if str(s.get(id_field, "")) in ids]
        print(f"  [strat60-patch] select_samples: filtered {len(samples)} -> {len(out)} "
              f"(matched against {len(ids)} target ids on field={id_field!r})")
        return out

    samp.select_samples = patched_select

    # ---- Patch checkpoint path so we don't clobber existing ckpts ----
    import evaluation.benchmarks._checkpoint as ckpt
    orig_ckpt = ckpt.checkpoint_path

    def patched_ckpt_path(log_dir, name, model, tag=""):
        new_tag = CHECKPOINT_TAG + (f"+{tag}" if tag else "")
        return orig_ckpt(log_dir, name, model, tag=new_tag)

    ckpt.checkpoint_path = patched_ckpt_path

    # ---- For correctness of any cosmetic NUM_SAMPLES print ----
    os.environ["NUM_SAMPLES"] = str(len(ids))

    print(f"[{task_key}] {task['module']} | dataset={task['dataset']} | "
          f"|ids|={len(ids)} | tag={CHECKPOINT_TAG}")

    # Import benchmark module AFTER patching (so its `from ... import ...`
    # picks up the patched names).
    mod = importlib.import_module(task["module"])

    # Defensive: also overwrite any local re-binding inside the benchmark module
    # in case `from benchmarks._sampling import select_samples` already happened
    # at import time (it does).
    if hasattr(mod, "select_samples"):
        mod.select_samples = patched_select
    if hasattr(mod, "checkpoint_path"):
        mod.checkpoint_path = patched_ckpt_path

    # Force all 5 pipelines on, and disable any ablation flags so we get the
    # canonical full-CP behavior. Some benchmarks use RUN_HARDCODED, others
    # RUN_HC — set whichever is present.
    pipeline_flags = ["RUN_NAIVE", "RUN_CODETREE", "RUN_COMPILED",
                      "RUN_HARDCODED", "RUN_HC", "RUN_CODEX"]
    ablation_flags = ["USE_QUERY_PARSER", "USE_LOGIC_PLAN", "USE_REFERENCE_DOC"]
    flipped = []
    for f in pipeline_flags + ablation_flags:
        if hasattr(mod, f) and getattr(mod, f) is not True:
            flipped.append(f"{f}: {getattr(mod, f)} -> True")
            setattr(mod, f, True)
    # ABLATION_TAG is computed at module load time from the USE_* flags above.
    # Clear it so the patched checkpoint_path produces "__strat60.jsonl"
    # rather than "__strat60+noRef.jsonl".
    if hasattr(mod, "ABLATION_TAG"):
        flipped.append(f"ABLATION_TAG: {getattr(mod, 'ABLATION_TAG')!r} -> ''")
        mod.ABLATION_TAG = ""
    if flipped:
        print("  [strat60-patch] flag overrides:")
        for f in flipped:
            print(f"     {f}")

    if not hasattr(mod, "run_benchmark"):
        sys.exit(f"ERROR: {task['module']} has no run_benchmark()")

    coro = mod.run_benchmark()
    if asyncio.iscoroutine(coro):
        asyncio.run(coro)
    # else: already returned (synchronous benchmark, unlikely)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--task", choices=list(TASKS.keys()) + ["all"], default="all")
    parser.add_argument("--list", action="store_true",
                        help="List task keys and exit.")
    args = parser.parse_args()

    if args.list:
        for k, v in TASKS.items():
            print(f"  {k:20s}  module={v['module']:30s}  dataset={v['dataset']}")
        return 0

    if args.task != "all":
        return run_one(args.task)

    # Run each task in its own subprocess for isolation:
    # benchmarks apply framework hotfixes on import; mixing PZ + LOTUS hotfixes
    # in one process can lead to subtle import-order surprises.
    keys = list(TASKS.keys())
    for k in keys:
        print(f"\n{'=' * 80}\n>>> Running task: {k}\n{'=' * 80}")
        rc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--task", k],
            cwd=ROOT,
        ).returncode
        if rc != 0:
            print(f"!!! task {k!r} failed (exit code {rc}) — stopping the run")
            return rc
    print(f"\nAll {len(keys)} tasks finished. New checkpoints:")
    for k in keys:
        ds = TASKS[k]["dataset"]
        suffix = f"_checkpoint_gpt-5-mini__{CHECKPOINT_TAG}.jsonl"
        print(f"  {k}: logs/gpt-5-mini/{ds}/<benchmark>{suffix}")
    print("\nNext: edit DATASETS in compute_stratified60_timings.py to point at "
          "the new __strat60 checkpoints for these 4 entries, then re-run it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
