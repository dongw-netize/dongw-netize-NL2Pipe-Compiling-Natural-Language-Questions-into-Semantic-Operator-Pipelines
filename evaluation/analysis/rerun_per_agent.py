"""
rerun_per_agent.py — Re-run CP pipeline only on PZ × {ManyModalQA, MMQA,
HybridQA} × stratified-60 to capture per-agent timings (entity_grounding,
bridge_verify, phase_b, phase_c) for the paper's per-agent breakdown figure.

Output checkpoints (with __per_agent tag):
  logs/gpt-5-mini/MMQA/abacus_mmqa_checkpoint_gpt-5-mini__per_agent.jsonl
  logs/gpt-5-mini/ManyModalQA/manymodal_checkpoint_gpt-5-mini__per_agent.jsonl
  logs/gpt-5-mini/HybridQA/hybridqa_checkpoint_gpt-5-mini__per_agent.jsonl

Run:
  python rerun_per_agent.py                 # all 3 tasks (subprocess each)
  python rerun_per_agent.py --task pz_mmqa  # one task
  python rerun_per_agent.py --list
"""
from __future__ import annotations

import argparse
import asyncio
import datetime
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
IDS_PATH = ROOT / "logs" / "efficiency" / "stratified60_ids.json"
LOG_DIR = ROOT / "logs" / "per_agent"
CHECKPOINT_TAG = "per_agent"


class _Tee:
    """Mirror writes to multiple streams (replicates the Tee in benchmarks)."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
                s.flush()
            except UnicodeEncodeError:
                try:
                    s.write(data.encode("utf-8", errors="replace")
                                .decode("utf-8", errors="replace"))
                    s.flush()
                except Exception:
                    pass

    def flush(self):
        for s in self.streams:
            s.flush()

TASKS: dict[str, dict[str, str]] = {
    "pz_manymodal": {
        "module":   "benchmarks.manymodal",
        "dataset":  "ManyModalQA",
        "id_field": "id",
    },
    "pz_mmqa": {
        "module":   "benchmarks.abacus_mmqa",
        "dataset":  "MMQA",
        "id_field": "qid",
    },
    "pz_hybridqa": {
        "module":   "benchmarks.hybridqa",
        "dataset":  "HybridQA",
        "id_field": "question_id",
    },
}


def _load_ids(dataset: str) -> set[str]:
    if not IDS_PATH.exists():
        sys.exit(f"ERROR: {IDS_PATH} not found")
    data = json.loads(IDS_PATH.read_text(encoding="utf-8"))
    if dataset not in data:
        sys.exit(f"ERROR: dataset {dataset!r} not in {IDS_PATH}")
    return set(map(str, data[dataset]))


def run_one(task_key: str) -> int:
    task = TASKS[task_key]
    ids = _load_ids(task["dataset"])
    id_field = task["id_field"]

    # Patch sampler
    import evaluation.benchmarks._sampling as samp

    def patched_select(samples, get_type, target_n, *, mode="stratified", seed=42):
        out = [s for s in samples if str(s.get(id_field, "")) in ids]
        print(f"  [per_agent-patch] select_samples: filtered {len(samples)} -> "
              f"{len(out)} (matched against {len(ids)} target ids on field={id_field!r})")
        return out
    samp.select_samples = patched_select

    # Patch checkpoint path
    import evaluation.benchmarks._checkpoint as ckpt
    orig_ckpt = ckpt.checkpoint_path

    def patched_ckpt_path(log_dir, name, model, tag=""):
        new_tag = CHECKPOINT_TAG + (f"+{tag}" if tag else "")
        return orig_ckpt(log_dir, name, model, tag=new_tag)
    ckpt.checkpoint_path = patched_ckpt_path

    os.environ["NUM_SAMPLES"] = str(len(ids))

    print(f"[{task_key}] {task['module']} | dataset={task['dataset']} | "
          f"|ids|={len(ids)} | tag={CHECKPOINT_TAG}")

    mod = importlib.import_module(task["module"])

    if hasattr(mod, "select_samples"):
        mod.select_samples = patched_select
    if hasattr(mod, "checkpoint_path"):
        mod.checkpoint_path = patched_ckpt_path

    # Run all 5 pipelines (per-agent timing only meaningful for CP, but
    # the other baselines are still recorded for cross-pipeline comparison
    # on the same 60 ids).
    pipeline_flags = {
        "RUN_NAIVE": True,
        "RUN_CODETREE": True,
        "RUN_COMPILED": True,
        "RUN_HARDCODED": True,
        "RUN_HC": True,
        "RUN_CODEX": True,
    }
    ablation_flags = {
        "USE_QUERY_PARSER": True,
        "USE_LOGIC_PLAN": True,
        "USE_REFERENCE_DOC": True,
    }
    flipped = []
    for f, want in {**pipeline_flags, **ablation_flags}.items():
        if hasattr(mod, f) and getattr(mod, f) != want:
            flipped.append(f"{f}: {getattr(mod, f)} -> {want}")
            setattr(mod, f, want)
    if hasattr(mod, "ABLATION_TAG"):
        flipped.append(f"ABLATION_TAG: {getattr(mod, 'ABLATION_TAG')!r} -> ''")
        mod.ABLATION_TAG = ""
    if flipped:
        print("  [per_agent-patch] flag overrides:")
        for f in flipped:
            print(f"     {f}")

    if not hasattr(mod, "run_benchmark"):
        sys.exit(f"ERROR: {task['module']} has no run_benchmark()")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"{task_key}_{ts}.log"
    print(f"  [per_agent-patch] mirror stdout/stderr -> {log_path}")

    orig_out, orig_err = sys.stdout, sys.stderr
    with log_path.open("w", encoding="utf-8", errors="replace") as f:
        sys.stdout = _Tee(sys.stdout, f)
        sys.stderr = _Tee(sys.stderr, f)
        try:
            coro = mod.run_benchmark()
            if asyncio.iscoroutine(coro):
                asyncio.run(coro)
        finally:
            sys.stdout, sys.stderr = orig_out, orig_err
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--task", choices=list(TASKS.keys()) + ["all"], default="all")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        for k, v in TASKS.items():
            print(f"  {k:20s}  module={v['module']:30s}  dataset={v['dataset']}")
        return 0

    if args.task != "all":
        return run_one(args.task)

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
    return 0


if __name__ == "__main__":
    sys.exit(main())
