"""
compare_codex_low_vs_medium.py — Compare Codex (low effort, old data)
vs Codex (medium effort, new data) vs NL2Pipe (CP) on the same
stratified-60 sample subset.

Datasets compared: PZ × {HotpotQA, MMQA}.

Old Codex (effort=low) data sources:
  - PZ × HotpotQA: main 300-row ckpt (filter to 60 strat ids)
  - PZ × MMQA:     __strat60 ckpt (already 60 rows)

New Codex (effort=medium) data:
  - __codex_medium ckpts (60 rows each)

CP (NL2Pipe) data: same as old (the main / __strat60 ckpts).

Output:
  logs/efficiency/codex_low_vs_medium.txt
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "logs" / "efficiency"
OUT_DIR.mkdir(parents=True, exist_ok=True)
IDS_PATH = ROOT / "logs" / "efficiency" / "stratified60_ids.json"

# (dataset, ckpt_with_old_data, ckpt_with_codex_medium)
TASKS: list[tuple[str, str, str]] = [
    ("HotpotQA",
     "logs/gpt-5-mini/HotpotQA/hotpotqa_checkpoint_gpt-5-mini.jsonl",
     "logs/gpt-5-mini/HotpotQA/hotpotqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("MMQA",
     "logs/gpt-5-mini/MMQA/abacus_mmqa_checkpoint_gpt-5-mini__strat60.jsonl",
     "logs/gpt-5-mini/MMQA/abacus_mmqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
]

ALIAS = {"naive": "n", "hardcoded": "h", "compiled": "c",
         "codetree": "ct", "codex": "cx"}


def _get(r: dict, prefix: str, p: str):
    return r.get(f"{prefix}_{p}", r.get(f"{prefix}_{ALIAS[p]}")) or 0


def _load(path: Path) -> dict[str, dict]:
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out[str(r.get("_ckpt_id"))] = r
    return out


def _stats(records: list[dict], pipe: str) -> dict:
    """Compute mean EM/F1/LLM/cost/t_map/t_exec/t_total for given pipe."""
    em, f1, llm, cost, t_map, t_total = [], [], [], [], [], []
    for r in records:
        em.append(float(_get(r, "em", pipe)) * 100)
        f1.append(float(_get(r, "f1", pipe)) * 100)
        llm.append(float(_get(r, "llm", pipe)) * 100)
        t_t = float(_get(r, "time_total", pipe))
        if t_t > 0:
            t_total.append(t_t)
            t_map.append(float(_get(r, "time_mapping", pipe)))
            cost.append(float(_get(r, "cost", pipe)))
    n_run = len(t_total)
    return {
        "em":      statistics.mean(em) if em else 0,
        "f1":      statistics.mean(f1) if f1 else 0,
        "llm":     statistics.mean(llm) if llm else 0,
        "cost":    statistics.mean(cost) if cost else 0,
        "t_map":   statistics.mean(t_map) if t_map else 0,
        "t_total": statistics.mean(t_total) if t_total else 0,
        "t_exec":  (statistics.mean(t_total) - statistics.mean(t_map))
                   if t_total and t_map else 0,
        "n_run":   n_run,
    }


def main() -> None:
    chosen = json.loads(IDS_PATH.read_text(encoding="utf-8"))
    lines: list[str] = []
    lines.append(
        "Comparison of Codex (effort=low, old) vs Codex (effort=medium, new)\n"
        "vs NL2Pipe (CP) on the stratified-60 subset of two PZ benchmarks.\n"
        "Same 60 sample ids across all three configurations.\n"
        "Quality (EM/F1/LLM) in [0,100]; time in seconds; cost in USD.\n"
    )

    for ds, old_path, new_path in TASKS:
        ids = set(map(str, chosen[ds]))
        old_recs = _load(ROOT / old_path)
        new_recs = _load(ROOT / new_path)

        common_ids = ids & old_recs.keys() & new_recs.keys()
        if not common_ids:
            lines.append(f"\n[skip] {ds}: no common ids between ckpts")
            continue

        # Use old ckpt for Codex-low and CP, new ckpt for Codex-medium
        old_filtered = [old_recs[i] for i in sorted(common_ids)]
        new_filtered = [new_recs[i] for i in sorted(common_ids)]

        codex_low = _stats(old_filtered, "codex")
        codex_med = _stats(new_filtered, "codex")
        cp        = _stats(old_filtered, "compiled")

        lines.append("")
        lines.append("=" * 90)
        lines.append(f"{ds} × PZ    (n={len(common_ids)} common stratified ids)")
        lines.append("=" * 90)
        lines.append(
            f"  {'Pipeline':<22} | {'EM':>5} | {'F1':>5} | {'LLM':>5} | "
            f"{'Cost':>7} | {'t_map':>6} | {'t_exec':>6} | {'t_total':>7}"
        )
        lines.append("  " + "-" * 86)
        for label, s in [
            ("Codex (effort=low)",    codex_low),
            ("Codex (effort=medium)", codex_med),
            ("NL2Pipe (ours)",        cp),
        ]:
            lines.append(
                f"  {label:<22} | {s['em']:>5.1f} | {s['f1']:>5.1f} | "
                f"{s['llm']:>5.1f} | {s['cost']:>7.4f} | "
                f"{s['t_map']:>5.1f}s | {s['t_exec']:>5.1f}s | "
                f"{s['t_total']:>6.1f}s"
            )

        # Δ analysis
        lines.append("")
        lines.append(f"  Delta (medium - low):")
        lines.append(
            f"    EM={codex_med['em']-codex_low['em']:+.1f}, "
            f"F1={codex_med['f1']-codex_low['f1']:+.1f}, "
            f"LLM={codex_med['llm']-codex_low['llm']:+.1f}, "
            f"$={codex_med['cost']-codex_low['cost']:+.4f}, "
            f"t_total={codex_med['t_total']-codex_low['t_total']:+.1f}s"
        )

    text = "\n".join(lines) + "\n"
    print(text)
    out_path = OUT_DIR / "codex_low_vs_medium.txt"
    out_path.write_text(text, encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
