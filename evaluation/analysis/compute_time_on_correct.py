"""
compute_time_on_correct.py — Per-pipeline mean t_total ONLY on samples
the pipeline answered correctly (LLM-judge hit). Wrong/skipped samples
are excluded from the time average.

Computed on the stratified-60 subset (HybridQA: N=58 → 174 rows pooled
across 3 backends). Output:
    logs/efficiency/time_on_correct.txt
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
IDS_PATH = ROOT / "logs" / "efficiency" / "stratified60_ids.json"
OUT_DIR = ROOT / "logs" / "efficiency"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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

PIPES = ["naive", "hardcoded", "compiled", "codetree", "codex"]
ALIAS = {"naive": "n", "hardcoded": "h", "compiled": "c",
         "codetree": "ct", "codex": "cx"}
PIPE_LBL = {"naive": "Naive", "hardcoded": "Hardcoded",
            "compiled": "NL2Pipe (ours)", "codetree": "CodeTree",
            "codex": "Codex"}
HIT_METRIC = "llm"  # LLM-judge hit (binary 0/1, paper's primary metric)


def _get(rec: dict, prefix: str, p: str):
    return rec.get(f"{prefix}_{p}", rec.get(f"{prefix}_{ALIAS[p]}", 0)) or 0


def stats_for_path(path: Path, ids: set[str]) -> dict:
    """Compute time-on-correct stats for one checkpoint file (single backend)."""
    R = {p: {"all": [], "correct": []} for p in PIPES}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if str(r.get("_ckpt_id")) not in ids:
                continue
            for p in PIPES:
                t = float(_get(r, "time_total", p) or 0)
                if t <= 0:
                    continue
                R[p]["all"].append(t)
                hit = float(_get(r, HIT_METRIC, p) or 0)
                if hit >= 1.0:
                    R[p]["correct"].append(t)
    out = {}
    for p in PIPES:
        cor = R[p]["correct"]
        all_ = R[p]["all"]
        out[p] = {
            "t_correct_mean": statistics.mean(cor) if cor else 0.0,
            "t_all_mean":     statistics.mean(all_) if all_ else 0.0,
            "n_correct":      len(cor),
            "n_all":          len(all_),
        }
    return out


def main() -> None:
    chosen = json.loads(IDS_PATH.read_text(encoding="utf-8"))
    DSDS = list(DATASETS.keys())
    BACKENDS = ["PZ", "LOTUS", "Nirvana"]

    lines: list[str] = []
    lines.append(
        "Per-pipeline mean t_total restricted to samples the pipeline\n"
        f"answered correctly (LLM-judge hit). Stratified-60 subset.\n"
        "Each cell averages over a single (dataset, backend) — no pooling.\n"
        "Lower is faster.\n"
    )

    header = (
        f"{'Dataset':<12} | {'Pipeline':<16} | "
        f"{'n_correct/n_all':>15} | "
        f"{'t_total (correct)':>19} | "
        f"{'t_total (all)':>15}"
    )
    sep = "-" * len(header)

    # backend_grand[backend][pipeline] = list of (correct-only mean) across datasets
    backend_grand: dict[str, dict[str, list[float]]] = {
        b: {p: [] for p in PIPES} for b in BACKENDS
    }
    backend_n_correct: dict[str, dict[str, int]] = {
        b: {p: 0 for p in PIPES} for b in BACKENDS
    }
    backend_n_all: dict[str, dict[str, int]] = {
        b: {p: 0 for p in PIPES} for b in BACKENDS
    }

    for backend in BACKENDS:
        lines.append("")
        lines.append("#" * len(header))
        lines.append(f"# Backend: {backend}")
        lines.append("#" * len(header))

        for ds in DSDS:
            ids = set(map(str, chosen[ds]))
            # Find the path for this (dataset, backend)
            path_for_backend = None
            for label, p in DATASETS[ds]:
                if label == backend:
                    path_for_backend = ROOT / p
                    break
            if path_for_backend is None or not path_for_backend.exists():
                continue
            s = stats_for_path(path_for_backend, ids)

            lines.append("")
            lines.append(header)
            lines.append(sep)
            for p in PIPES:
                d = s[p]
                lines.append(
                    f"{ds:<12} | {PIPE_LBL[p]:<16} | "
                    f"{d['n_correct']:>4d}/{d['n_all']:<10d} | "
                    f"{d['t_correct_mean']:>18.2f}s | "
                    f"{d['t_all_mean']:>14.2f}s"
                )
                if d["n_correct"] > 0:
                    backend_grand[backend][p].append(d["t_correct_mean"])
                backend_n_correct[backend][p] += d["n_correct"]
                backend_n_all[backend][p] += d["n_all"]

    # Per-backend grand mean across 5 datasets
    for backend in BACKENDS:
        lines.append("")
        lines.append("=" * len(header))
        lines.append(f"Grand mean for {backend} across 5 datasets")
        lines.append("=" * len(header))
        lines.append(
            f"  {'Pipeline':<16} | {'n_correct/n_all':>17} | "
            f"{'avg t_total (correct)':>22}"
        )
        lines.append("  " + "-" * (len(header) - 2))
        for p in PIPES:
            vals = backend_grand[backend][p]
            m = statistics.mean(vals) if vals else 0.0
            nc = backend_n_correct[backend][p]
            na = backend_n_all[backend][p]
            marker = "  ← ours" if p == "compiled" else ""
            lines.append(
                f"  {PIPE_LBL[p]:<16} | "
                f"{nc:>4d}/{na:<12d} | "
                f"{m:>21.2f}s{marker}"
            )

    text = "\n".join(lines) + "\n"
    print(text)
    out_path = OUT_DIR / "time_on_correct.txt"
    out_path.write_text(text, encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
