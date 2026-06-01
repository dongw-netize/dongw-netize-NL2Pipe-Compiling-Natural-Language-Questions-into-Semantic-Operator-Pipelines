"""
benchmarks/_checkpoint.py — Resume long benchmark runs from where they died.

Each completed sample is appended as one JSON line to a stable per-benchmark
file. On startup, the benchmark loads the set of already-done sample IDs and
skips them in the main loop. The summary stats and the final CSV are
recomputed from ALL results in the checkpoint (not just this run's), so a
resumed run produces the same final numbers as an uninterrupted one.

Usage in a benchmark:

    from evaluation.benchmarks._checkpoint import (
        checkpoint_path, load_done_ids, load_all_results, append_result,
    )

    ckpt = checkpoint_path(log_dir, "lotus_hotpotqa", model=LOTUS_MODEL)
    done_ids = load_done_ids(ckpt, id_field="qid")
    if done_ids:
        print(f"  [CKPT] resuming — {len(done_ids)} samples already done")

    for sample in valid_samples:
        sid = str(sample["_id"])
        if sid in done_ids:
            print(f"  [CKPT] skip {sid}")
            continue
        # ... process sample, build `result` dict ...
        append_result(ckpt, result)

    # Summary + CSV use ALL results (resumed-run-aware)
    all_results = load_all_results(ckpt)
    # compute stats from all_results, write CSV from all_results

Reset: delete the checkpoint .jsonl file to start over.
Model swap is auto-isolated (filename includes model slug).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def checkpoint_path(
    log_dir: Path | str,
    benchmark_name: str,
    model: str,
    tag: str = "",
) -> Path:
    """Build the stable checkpoint filename. Includes the model slug so a
    model swap doesn't accidentally reuse stale results.

    tag: optional ablation/variant tag (e.g. "noLinker", "noPlan+noRef").
        Empty string preserves the legacy filename so existing baseline
        checkpoints continue to be picked up. Non-empty appends "__<tag>"
        before the .jsonl extension so each variant gets its own file.
    """
    safe_model = str(model).replace("/", "_")
    safe_tag = str(tag).replace("/", "_").strip()
    suffix = f"__{safe_tag}" if safe_tag else ""
    return Path(log_dir) / f"{benchmark_name}_checkpoint_{safe_model}{suffix}.jsonl"


def load_done_ids(path: Path, id_field: str) -> set[str]:
    """Read the checkpoint file and return the set of sample IDs already
    completed. Missing file → empty set. Malformed lines silently skipped.
    """
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            v = obj.get(id_field)
            if v is not None:
                done.add(str(v))
    return done


def load_all_results(path: Path) -> list[dict]:
    """Read the entire checkpoint file as a list of result dicts. Used for
    end-of-run summary stats and CSV regeneration so resumed runs produce
    the same numbers as an uninterrupted run.
    """
    if not path.exists():
        return []
    out: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def append_result(path: Path, result: dict) -> None:
    """Atomically append one result dict as a JSON line. Auto-creates the
    parent directory. Flushes after each write so a crash doesn't lose the
    most recently completed sample.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
        f.flush()
