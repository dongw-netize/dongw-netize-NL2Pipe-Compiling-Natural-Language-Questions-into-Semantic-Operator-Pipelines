"""
plot_per_agent_timings.py — Aggregate per-agent timings of the Compiled
pipeline on PZ × {ManyModalQA, MMQA, HybridQA} × stratified-60 and print
a summary table (no figure).

Reads:
    logs/gpt-5-mini/ManyModalQA/manymodal_checkpoint_gpt-5-mini__per_agent.jsonl
    logs/gpt-5-mini/MMQA/abacus_mmqa_checkpoint_gpt-5-mini__per_agent.jsonl
    logs/gpt-5-mini/HybridQA/hybridqa_checkpoint_gpt-5-mini__per_agent.jsonl

Writes:
    logs/efficiency/per_agent_summary.txt
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SUM_DIR = ROOT / "logs" / "efficiency"
SUM_DIR.mkdir(parents=True, exist_ok=True)

CKPT = {
    "ManyModalQA": "logs/gpt-5-mini/ManyModalQA/manymodal_checkpoint_gpt-5-mini__per_agent.jsonl",
    "MMQA":        "logs/gpt-5-mini/MMQA/abacus_mmqa_checkpoint_gpt-5-mini__per_agent.jsonl",
    "HybridQA":    "logs/gpt-5-mini/HybridQA/hybridqa_checkpoint_gpt-5-mini__per_agent.jsonl",
}

PHASES = [
    ("time_cp_entity_grounding", "Entity"),
    ("time_cp_bridge_verify",    "Bridge"),
    ("time_cp_phase_b",          "Phase B"),
    ("time_cp_phase_c",          "Phase C"),
]


def _load_means(path: Path) -> tuple[dict[str, float], int]:
    bins = {k: [] for k, _ in PHASES}
    bins["time_total_compiled"] = []
    bins["time_mapping_compiled"] = []
    n = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            n += 1
            for key, _ in PHASES:
                bins[key].append(float(r.get(key, 0) or 0))
            bins["time_total_compiled"].append(
                float(r.get("time_total_compiled", 0) or 0)
            )
            bins["time_mapping_compiled"].append(
                float(r.get("time_mapping_compiled", 0) or 0)
            )
    return ({k: (statistics.mean(v) if v else 0.0) for k, v in bins.items()}, n)


def main() -> None:
    rows = []
    for ds, p in CKPT.items():
        path = ROOT / p
        if not path.exists():
            print(f"[skip] {ds}: checkpoint not found ({path})")
            continue
        means, n = _load_means(path)
        rows.append((ds, n, means))

    if not rows:
        print("No checkpoints found. Run rerun_per_agent.py first.")
        return

    lines = []
    lines.append(
        f"{'Dataset':<12} | {'N':>4} | "
        f"{'Entity':>7} | {'Bridge':>7} | {'Phase B':>8} | {'Phase C':>8} | "
        f"{'Mapping':>8} | {'Exec':>7} | {'Total':>7}"
    )
    lines.append("-" * 90)
    for ds, n, m in rows:
        eg = m["time_cp_entity_grounding"]
        bv = m["time_cp_bridge_verify"]
        pb = m["time_cp_phase_b"]
        pc = m["time_cp_phase_c"]
        mp = m["time_mapping_compiled"]
        tot = m["time_total_compiled"]
        ex = max(0.0, tot - mp)
        lines.append(
            f"{ds:<12} | {n:>4d} | "
            f"{eg:>6.1f}s | {bv:>6.1f}s | {pb:>7.1f}s | {pc:>7.1f}s | "
            f"{mp:>7.1f}s | {ex:>6.1f}s | {tot:>6.1f}s"
        )

    summary = "\n".join(lines)
    print(summary)
    out_path = SUM_DIR / "per_agent_summary.txt"
    out_path.write_text(summary + "\n", encoding="utf-8")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
