"""
compute_overlap_300.py — Per-pipeline mean EM/F1/LLM/time on the
5-way "non-error overlap" of the 300-sample checkpoints.

For each (dataset, backend) checkpoint, we keep only samples where ALL
five pipelines produced a real answer (pred not in {None, "", "Error",
"Skipped"}). On that intersection we average EM/F1/LLM/t_total/t_map/
t_exec/cost per pipeline.

Excludes the 4 problematic 300-sample files:
  - PZ × {HybridQA, MMQA, ManyModalQA}: missing time fields
  - LOTUS × HotpotQA: only 40 rows

Output: logs/efficiency/overlap_300.txt
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "logs" / "efficiency"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FILES: dict[tuple[str, str], str] = {
    ("TAT-QA",       "PZ"):      "logs/gpt-5-mini/TAT-QA/tatqa_checkpoint_gpt-5-mini.jsonl",
    ("TAT-QA",       "LOTUS"):   "logs/gpt-5-mini/TAT-QA/lotus_tatqa_checkpoint_gpt-5-mini.jsonl",
    ("TAT-QA",       "Nirvana"): "logs/gpt-5-mini/TAT-QA/nirvana_tatqa_checkpoint_gpt-5-mini.jsonl",
    ("HotpotQA",     "PZ"):      "logs/gpt-5-mini/HotpotQA/hotpotqa_checkpoint_gpt-5-mini.jsonl",
    ("HotpotQA",     "Nirvana"): "logs/gpt-5-mini/HotpotQA/nirvana_hotpotqa_checkpoint_gpt-5-mini.jsonl",
    ("HybridQA",     "LOTUS"):   "logs/gpt-5-mini/HybridQA/lotus_hybridqa_checkpoint_gpt-5-mini.jsonl",
    ("HybridQA",     "Nirvana"): "logs/gpt-5-mini/HybridQA/nirvana_hybridqa_checkpoint_gpt-5-mini.jsonl",
    ("MMQA",         "LOTUS"):   "logs/gpt-5-mini/MMQA/lotus_mmqa_checkpoint_gpt-5-mini.jsonl",
    ("MMQA",         "Nirvana"): "logs/gpt-5-mini/MMQA/nirvana_mmqa_checkpoint_gpt-5-mini.jsonl",
    ("ManyModalQA",  "LOTUS"):   "logs/gpt-5-mini/ManyModalQA/lotus_manymodal_checkpoint_gpt-5-mini.jsonl",
    ("ManyModalQA",  "Nirvana"): "logs/gpt-5-mini/ManyModalQA/nirvana_manymodal_checkpoint_gpt-5-mini.jsonl",
}

PIPES = ["naive", "hardcoded", "compiled", "codetree", "codex"]
ALIAS = {"naive": "n", "hardcoded": "h", "compiled": "c",
         "codetree": "ct", "codex": "cx"}
PIPE_LBL = {"naive": "Naive", "hardcoded": "Hardcoded",
            "compiled": "NL2Pipe (ours)", "codetree": "CodeTree",
            "codex": "Codex"}
ERROR_PREDS = {None, "", "Error", "Skipped"}


def _get(r: dict, prefix: str, p: str):
    return r.get(f"{prefix}_{p}", r.get(f"{prefix}_{ALIAS[p]}"))


def stats_for_file(path: Path) -> dict:
    """Compute per-pipeline metrics on the CP+Codex commonly-correct overlap.

    Overlap = samples where BOTH NL2Pipe (compiled) and Codex got the
    answer correct (LLM-judge = 1 for both). On this subset we report
    each pipeline's time/cost — i.e., how much each spent to produce
    those commonly-correct answers.
    """
    overlap_rows = []
    n_total = 0
    OVERLAP_PIPES = ("compiled", "codex")
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            n_total += 1
            ok = all(float(_get(r, "llm", p) or 0) >= 1.0
                     for p in OVERLAP_PIPES)
            if ok:
                overlap_rows.append(r)

    out = {"n_total": n_total, "n_overlap": len(overlap_rows)}
    for p in PIPES:
        em = [(float(_get(r, "em", p) or 0) * 100) for r in overlap_rows]
        f1 = [(float(_get(r, "f1", p) or 0) * 100) for r in overlap_rows]
        llm = [(float(_get(r, "llm", p) or 0) * 100) for r in overlap_rows]
        t_total = [float(_get(r, "time_total", p) or 0) for r in overlap_rows]
        t_map = [float(_get(r, "time_mapping", p) or 0) for r in overlap_rows]
        cost = [float(_get(r, "cost", p) or 0) for r in overlap_rows]

        # Time aggregations only over rows where time>0 (defensive)
        t_total_nz = [v for v in t_total if v > 0]
        t_map_nz = [v for v in t_map if v > 0]
        cost_nz = [v for v in cost if v > 0]
        # exec computed per-row
        exec_vals = [max(0.0, t - m) for t, m in zip(t_total, t_map) if t > 0]

        out[p] = {
            "em":      statistics.mean(em) if em else 0.0,
            "f1":      statistics.mean(f1) if f1 else 0.0,
            "llm":     statistics.mean(llm) if llm else 0.0,
            "t_total": statistics.mean(t_total_nz) if t_total_nz else 0.0,
            "t_map":   statistics.mean(t_map_nz) if t_map_nz else 0.0,
            "t_exec":  statistics.mean(exec_vals) if exec_vals else 0.0,
            "cost":    statistics.mean(cost_nz) if cost_nz else 0.0,
        }
    return out


def main() -> None:
    lines: list[str] = []
    lines.append(
        "Mean time/cost for NL2Pipe (compiled) vs Codex on the COMMONLY-\n"
        "CORRECT overlap: samples where BOTH pipelines got the answer\n"
        "right (LLM-judge = 1 for both). On this fair-comparison subset,\n"
        "the question is purely 'who spent less time / money to reach the\n"
        "same correct outcome'.\n\n"
        "300-sample full benchmarks; the four problematic files (PZ ×\n"
        "{HybridQA, MMQA, ManyModalQA} missing time; LOTUS × HotpotQA only\n"
        "40 rows) are excluded.\n\n"
        "Quality columns (EM/F1/LLM) are all 100 by construction on this\n"
        "subset (both pipelines got LLM=1) — kept only for sanity check.\n"
        "Time is in seconds. Cost is USD per question.\n"
    )

    header = (
        f"{'Pipeline':<16} | "
        f"{'EM':>5} | {'F1':>5} | {'LLM':>5} | "
        f"{'t_map':>6} | {'t_exec':>6} | {'t_total':>7} | {'$':>7}"
    )
    sep = "-" * len(header)

    for (ds, bk), p in FILES.items():
        path = ROOT / p
        s = stats_for_file(path)
        lines.append("")
        lines.append("#" * len(header))
        lines.append(
            f"# {ds} × {bk}    overlap = {s['n_overlap']}/{s['n_total']}"
        )
        lines.append("#" * len(header))
        lines.append(header)
        lines.append(sep)
        for pp in ("compiled", "codex"):
            d = s[pp]
            lines.append(
                f"{PIPE_LBL[pp]:<16} | "
                f"{d['em']:>5.1f} | {d['f1']:>5.1f} | {d['llm']:>5.1f} | "
                f"{d['t_map']:>5.1f}s | {d['t_exec']:>5.1f}s | "
                f"{d['t_total']:>6.1f}s | "
                f"{d['cost']:>7.4f}"
            )

    text = "\n".join(lines) + "\n"
    print(text)
    out_path = OUT_DIR / "overlap_300.txt"
    out_path.write_text(text, encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
