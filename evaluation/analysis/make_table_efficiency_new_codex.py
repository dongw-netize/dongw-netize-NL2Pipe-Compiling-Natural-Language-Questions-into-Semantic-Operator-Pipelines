"""
make_table_efficiency_new_codex.py — Table 5 (per-pipeline efficiency)
with the new Codex (gpt-5.1-codex-mini) replacing the old Codex column.

For each dataset, per-pipeline numbers are averaged across the three
backends (PZ, LOTUS, Nirvana) on the same stratified-60 subset used by
compute_stratified60_timings.py (IDs in logs/efficiency/stratified60_ids.json).

Non-codex pipelines come from the per-backend checkpoints that
compute_stratified60_timings.py already uses; the Codex column comes from
logs/codex_medium/<bench>_checkpoint_gpt-5-mini__codex_medium.jsonl,
filtered to the same strat60 IDs.

Columns:
- EM, F1 (quality, %; mean over all strat60 records, failures = 0)
- t_map, t_exec, t_tot (seconds; mean of per-record values where t_tot > 0)
- $ (cost in USD per query, mapper-only; mean over all records)
- EM/$, F1/$, LLM/$ (quality points per *milli*-USD of mapper cost,
  i.e., (mean_quality / mean_cost) / 1000). Replaces F1/m from the
  previous version of the table. Shown with 1 decimal so the
  three ratio cells fit a single-column layout.

Aggregation rules:
- Quality (EM/F1/LLM): mean over all strat60 records (failures = 0).
- Cost: mean over all strat60 records (failures count as 0).
  This deliberately differs from the cost-stats-exclude-zeros rule used
  for big_table_main.tex; matches the existing hand-written Table 5.
- Time: mean only over records with t_tot > 0.
- Backend-level value is the within-backend mean; the per-pipeline cell
  in the table is the arithmetic mean of the three backend values.

Output:
  logs/efficiency/table_efficiency_new_codex.tex
  logs/efficiency/table_efficiency_new_codex.txt
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

# Per-dataset: (backend_label, non_codex_ckpt, codex_medium_ckpt)
# Order in tuple lists below = backend order used for the cross-backend average.
DATASETS: dict[str, list[tuple[str, str, str]]] = {
    "TAT-QA": [
        ("PZ",      "logs/gpt-5-mini/TAT-QA/tatqa_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/tatqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("LOTUS",   "logs/gpt-5-mini/TAT-QA/lotus_tatqa_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/lotus_tatqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("Nirvana", "logs/gpt-5-mini/TAT-QA/nirvana_tatqa_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/nirvana_tatqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ],
    "HotpotQA": [
        ("PZ",      "logs/gpt-5-mini/HotpotQA/hotpotqa_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/hotpotqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("LOTUS",   "logs/gpt-5-mini/HotpotQA/lotus_hotpotqa_checkpoint_gpt-5-mini__strat60.jsonl",
                    "logs/codex_medium/lotus_hotpotqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("Nirvana", "logs/gpt-5-mini/HotpotQA/nirvana_hotpotqa_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/nirvana_hotpotqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ],
    "HybridQA": [
        ("PZ",      "logs/gpt-5-mini/HybridQA/hybridqa_checkpoint_gpt-5-mini__strat60.jsonl",
                    # PZ HybridQA new-codex 300-sample run uses different IDs than
                    # strat60. User reruns via:
                    #   python analysis/rerun_codex_medium.py --task pz_hybridqa
                    # which writes to logs/gpt-5-mini/HybridQA/...__codex_medium.jsonl.
                    "logs/gpt-5-mini/HybridQA/hybridqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("LOTUS",   "logs/gpt-5-mini/HybridQA/lotus_hybridqa_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/lotus_hybridqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("Nirvana", "logs/gpt-5-mini/HybridQA/nirvana_hybridqa_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/nirvana_hybridqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ],
    "MMQA": [
        ("PZ",      "logs/gpt-5-mini/MMQA/abacus_mmqa_checkpoint_gpt-5-mini__strat60.jsonl",
                    "logs/codex_medium/abacus_mmqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("LOTUS",   "logs/gpt-5-mini/MMQA/lotus_mmqa_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/lotus_mmqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("Nirvana", "logs/gpt-5-mini/MMQA/nirvana_mmqa_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/nirvana_mmqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ],
    "ManyModalQA": [
        ("PZ",      "logs/gpt-5-mini/ManyModalQA/manymodal_checkpoint_gpt-5-mini__strat60.jsonl",
                    "logs/codex_medium/manymodal_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("LOTUS",   "logs/gpt-5-mini/ManyModalQA/lotus_manymodal_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/lotus_manymodal_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("Nirvana", "logs/gpt-5-mini/ManyModalQA/nirvana_manymodal_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/nirvana_manymodal_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ],
}

PIPELINES = ["naive", "hardcoded", "codetree", "codex", "compiled"]
PIPELINE_LABEL = {
    "naive":     "Naive",
    "hardcoded": "Hardcoded",
    "compiled":  r"\textbf{\ours{}}",
    "codetree":  "CodeTree",
    "codex":     "Codex",
}

# Map pipeline -> field-suffix candidates. Long form first, short form fallback.
SUFFIX = {
    "naive":     ("naive", "n"),
    "hardcoded": ("hardcoded", "h"),
    "compiled":  ("compiled", "c"),
    "codetree":  ("codetree", "ct"),
    "codex":     ("codex", "cx"),
}


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _key(record: dict, base: str, pipeline: str) -> str | None:
    long_s, short_s = SUFFIX[pipeline]
    for suf in (long_s, short_s):
        k = f"{base}_{suf}"
        if k in record:
            return k
    return None


def _backend_stats(records: list[dict], pipeline: str) -> dict | None:
    """Mean EM/F1/LLM (%, failures=0), cost (cost>0), time_* (t_tot>0)."""
    if not records:
        return None

    em_k  = _key(records[0], "em",  pipeline)
    f1_k  = _key(records[0], "f1",  pipeline)
    llm_k = _key(records[0], "llm", pipeline)
    cst_k = _key(records[0], "cost", pipeline)
    t_tot = f"time_total_{pipeline}"
    t_map = f"time_mapping_{pipeline}"

    def mean_quality(k: str | None) -> float:
        if k is None:
            return 0.0
        vals = [(r.get(k, 0) or 0) for r in records]
        return 100.0 * statistics.mean(vals) if vals else 0.0

    em  = mean_quality(em_k)
    f1  = mean_quality(f1_k)
    llm = mean_quality(llm_k)

    cost_vals = [(r.get(cst_k, 0) or 0) for r in records] if cst_k else []
    cost = statistics.mean(cost_vals) if cost_vals else 0.0

    time_recs = [r for r in records if (r.get(t_tot, 0) or 0) > 0]
    tm  = statistics.mean([r[t_tot] for r in time_recs]) if time_recs else 0.0
    tmp = statistics.mean([r.get(t_map, 0) or 0 for r in time_recs]) \
        if time_recs else 0.0
    texec = statistics.mean(
        [max((r.get(t_tot, 0) or 0) - (r.get(t_map, 0) or 0), 0)
         for r in time_recs]) if time_recs else 0.0

    return {
        "em": em, "f1": f1, "llm": llm,
        "cost": cost,
        "t_map": tmp, "t_exec": texec, "t_tot": tm,
        "n": len(records),
        "n_with_time": len(time_recs),
    }


def _avg_backends(per_backend: dict[str, dict | None]) -> dict | None:
    rows = [v for v in per_backend.values() if v is not None]
    if not rows:
        return None
    keys = ("em", "f1", "llm", "cost", "t_map", "t_exec", "t_tot")
    avg = {k: statistics.mean(r[k] for r in rows) for k in keys}
    # Quality per milli-USD (per $0.001) — compact 1-2 digit numbers.
    avg["em_per_dollar"]  = (avg["em"]  / avg["cost"] / 1000) if avg["cost"] > 0 else 0.0
    avg["f1_per_dollar"]  = (avg["f1"]  / avg["cost"] / 1000) if avg["cost"] > 0 else 0.0
    avg["llm_per_dollar"] = (avg["llm"] / avg["cost"] / 1000) if avg["cost"] > 0 else 0.0
    return avg


def build_table() -> tuple[str, str]:
    ids_path = ROOT / "logs" / "efficiency" / "stratified60_ids.json"
    chosen = json.loads(ids_path.read_text(encoding="utf-8"))

    txt_lines: list[str] = []
    rows_for_tex: list[tuple[str, str, dict, dict | None]] = []
    # element: (dataset, pipeline_key, avg_dict, per_backend_dict_for_diag)

    for dataset, backends in DATASETS.items():
        ids = set(chosen[dataset])
        txt_lines.append("")
        txt_lines.append(f"=== {dataset} ({len(ids)} strat60 ids) ===")

        # Pre-load per-backend records, both non-codex and codex sources
        per_backend_records: dict[str, dict[str, list[dict]]] = {}
        for label, non_cx_path, cx_path in backends:
            non_cx_recs = _load(ROOT / non_cx_path)
            cx_recs     = _load(ROOT / cx_path)

            non_cx_by_id = {r["_ckpt_id"]: r for r in non_cx_recs}
            cx_by_id     = {r["_ckpt_id"]: r for r in cx_recs}

            non_cx_filtered = [non_cx_by_id[i] for i in ids if i in non_cx_by_id]
            cx_filtered     = [cx_by_id[i]     for i in ids if i in cx_by_id]

            per_backend_records[label] = {
                "non_codex": non_cx_filtered,
                "codex":     cx_filtered,
            }
            txt_lines.append(
                f"  {label:7s}: non_cx={len(non_cx_filtered)}/{len(ids)}, "
                f"new_cx={len(cx_filtered)}/{len(ids)}"
            )

        for pipe in PIPELINES:
            per_backend_stats: dict[str, dict | None] = {}
            for label in [b[0] for b in backends]:
                source = "codex" if pipe == "codex" else "non_codex"
                recs = per_backend_records[label][source]
                # Skip a backend that has < 50% of the strat60 ids — this happens
                # for PZ x HybridQA before the codex_medium rerun finishes.
                # Avoids mixing a sparsely sampled backend into the 3-backend avg.
                if len(recs) < 0.5 * len(ids):
                    per_backend_stats[label] = None
                else:
                    per_backend_stats[label] = _backend_stats(recs, pipe)
            avg = _avg_backends(per_backend_stats)
            rows_for_tex.append((dataset, pipe, avg, per_backend_stats))

            if avg is None:
                txt_lines.append(f"  {pipe:10s} -- no data --")
                continue
            ns = [v["n"] for v in per_backend_stats.values() if v]
            n_avg = statistics.mean(ns) if ns else 0
            txt_lines.append(
                f"  {pipe:10s} EM={avg['em']:5.1f} F1={avg['f1']:5.1f} "
                f"LLM={avg['llm']:5.1f} t_map={avg['t_map']:6.1f} "
                f"t_exec={avg['t_exec']:6.1f} t_tot={avg['t_tot']:6.1f} "
                f"${avg['cost']:.4f}  EM/$={avg['em_per_dollar']:5.0f} "
                f"F1/$={avg['f1_per_dollar']:5.0f} "
                f"LLM/$={avg['llm_per_dollar']:5.0f} (n_avg={n_avg:.0f})"
            )

    # ---- emit .tex ----
    out: list[str] = []
    out.append(r"\begin{table}[t]")
    out.append(r"\centering")
    out.append(r"\scriptsize")
    out.append(r"\setlength{\tabcolsep}{1.5pt}")
    out.append(r"\renewcommand{\arraystretch}{0.9}")
    out.append(r"\caption{Per-pipeline efficiency on each benchmark, averaged across")
    out.append(r"the three backends (Palimpzest, LOTUS, Nirvana) on a stratified-$60$")
    out.append(r"subset (HybridQA: $N\!=\!58$).")
    out.append(r"$t_m$, $t_e$, $t$ are mapping, execution, and end-to-end latency")
    out.append(r"per question (seconds);")
    out.append(r"\textbf{EM/\$}, \textbf{F1/\$}, \textbf{LLM/\$} are quality points per")
    out.append(r"milli-USD of mapper cost (i.e., quality/cost divided by $10^{3}$;")
    out.append(r"higher is better). EM and F1 in $[0,100]$; cost in USD per question")
    out.append(r"(mapper only). The Codex column uses \texttt{gpt-5.1-codex-mini};")
    out.append(r"other pipelines use \texttt{gpt-5-mini}.}")
    out.append(r"\label{tab:efficiency}")
    out.append(r"\resizebox{\columnwidth}{!}{%")
    out.append(r"\begin{tabular}{@{}ll cc ccc c ccc@{}}")
    out.append(r"\toprule")
    out.append(r"\textbf{Dataset} & \textbf{Pipeline}")
    out.append(r"& \textbf{EM} & \textbf{F1}")
    out.append(r"& \textbf{$t_m$} & \textbf{$t_e$} & \textbf{$t$}")
    out.append(r"& \textbf{\$}")
    out.append(r"& \textbf{EM/\$} & \textbf{F1/\$} & \textbf{LLM/\$} \\")
    out.append(r"\midrule")

    grouped: dict[str, list] = {}
    for dataset, pipe, avg, _ in rows_for_tex:
        grouped.setdefault(dataset, []).append((pipe, avg))

    ds_keys = list(DATASETS.keys())
    # Compute per-column max per dataset for bolding "best per cell".
    # Higher-is-better: em, f1, em_per_dollar, f1_per_dollar, llm_per_dollar.
    # Lower-is-better: t_map, t_exec, t_tot, cost.
    HI = ("em", "f1", "em_per_dollar", "f1_per_dollar", "llm_per_dollar")
    LO = ("t_map", "t_exec", "t_tot", "cost")
    best: dict[str, dict[str, str]] = {}
    for dataset in ds_keys:
        cur: dict[str, str] = {}
        rows = [(p, a) for p, a in grouped[dataset] if a is not None]
        if not rows:
            best[dataset] = cur
            continue
        for k in HI:
            mx = max(a[k] for _, a in rows)
            for p, a in rows:
                if abs(a[k] - mx) < 1e-9:
                    cur[k] = p
                    break
        for k in LO:
            mn = min(a[k] for _, a in rows)
            for p, a in rows:
                if abs(a[k] - mn) < 1e-9:
                    cur[k] = p
                    break
        best[dataset] = cur

    def _b(val: str, is_best: bool) -> str:
        return f"\\textbf{{{val}}}" if is_best else val

    for di, dataset in enumerate(ds_keys):
        n_rows = len([p for p, _ in grouped[dataset]])
        out.append(r"\multirow{" + str(n_rows) + r"}{*}{" + dataset + "}")
        for pi, (pipe, avg) in enumerate(grouped[dataset]):
            label = PIPELINE_LABEL[pipe]
            if pipe == "compiled":
                out.append(r"\cmidrule(l){2-11}")
            if avg is None:
                cells = [" -- "] * 9
            else:
                bset = best[dataset]
                cells = [
                    _b(f"{avg['em']:.1f}",  bset.get("em") == pipe),
                    _b(f"{avg['f1']:.1f}",  bset.get("f1") == pipe),
                    _b(f"{avg['t_map']:.1f}",  bset.get("t_map") == pipe),
                    _b(f"{avg['t_exec']:.1f}", bset.get("t_exec") == pipe),
                    _b(f"{avg['t_tot']:.1f}",  bset.get("t_tot") == pipe),
                    _b(f"{avg['cost']:.4f}",   bset.get("cost") == pipe),
                    _b(f"{avg['em_per_dollar']:.1f}",  bset.get("em_per_dollar") == pipe),
                    _b(f"{avg['f1_per_dollar']:.1f}",  bset.get("f1_per_dollar") == pipe),
                    _b(f"{avg['llm_per_dollar']:.1f}", bset.get("llm_per_dollar") == pipe),
                ]
            out.append(f" & {label} & " + " & ".join(cells) + r" \\")
        if di < len(ds_keys) - 1:
            out.append(r"\midrule")
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}}")
    out.append(r"\end{table}")

    return "\n".join(out) + "\n", "\n".join(txt_lines) + "\n"


def main() -> None:
    tex, txt = build_table()
    out_dir = ROOT / "logs" / "efficiency"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "table_efficiency_new_codex.tex").write_text(tex, encoding="utf-8")
    (out_dir / "table_efficiency_new_codex.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print("wrote:", out_dir / "table_efficiency_new_codex.tex")
    print("wrote:", out_dir / "table_efficiency_new_codex.txt")


if __name__ == "__main__":
    main()