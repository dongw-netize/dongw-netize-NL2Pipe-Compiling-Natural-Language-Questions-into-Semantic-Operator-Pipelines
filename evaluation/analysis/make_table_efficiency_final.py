"""
make_table_efficiency_final.py — Table 5 (per-pipeline efficiency).

Policy (decided 2026-05-12):
- Use the full 300-query main checkpoint for every (dataset,backend) cell
  that has per-record timing. Four cells lack 300-query timing and fall
  back to the matched stratified-60 rerun:
    PZ x HybridQA, PZ x MMQA, PZ x ManyModalQA  (main 300 has time=0)
    LOTUS x HotpotQA                            (main is N=40; merged-300
                                                 in the log is summary-only)
- Codex column comes from logs/codex_medium/*__codex_medium.jsonl
  (gpt-5.1-codex-mini); PZ x HybridQA Codex from the strat60 rerun at
  logs/gpt-5-mini/HybridQA/hybridqa_checkpoint_gpt-5-mini__codex_medium.jsonl.
- Timing columns (t_m, t_e, t): averaged over SUCCESSFUL pipelines only
  (pred not "Error"/empty) so the survivorship deflation that affected the
  earlier Codex t_e is removed.
- Quality (EM/F1/LLM) and cost ($): averaged over ALL records (failures
  count as 0 for quality; cost includes cost=0 rows), matching the main
  Tables 2-4 methodology.
- EM/$, F1/$, LLM/$ = mean_quality / mean_cost / 1000  (per milli-USD).
- Per-dataset cell = mean of the available backend cell-values.

Output:
  logs/efficiency/table_efficiency_final.tex
  logs/efficiency/table_efficiency_final.txt
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

# (backend, non_codex_ckpt, codex_ckpt, suffix_style)
# suffix_style: "long" -> pred_naive/em_naive/cost_naive ; "short" -> pred_n/em_n/cost_n
DATASETS: dict[str, list[tuple[str, str, str, str]]] = {
    "TAT-QA": [
        ("PZ",      "logs/gpt-5-mini/TAT-QA/tatqa_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/tatqa_checkpoint_gpt-5-mini__codex_medium.jsonl", "long"),
        ("LOTUS",   "logs/gpt-5-mini/TAT-QA/lotus_tatqa_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/lotus_tatqa_checkpoint_gpt-5-mini__codex_medium.jsonl", "long"),
        ("Nirvana", "logs/gpt-5-mini/TAT-QA/nirvana_tatqa_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/nirvana_tatqa_checkpoint_gpt-5-mini__codex_medium.jsonl", "short"),
    ],
    "HotpotQA": [
        ("PZ",      "logs/gpt-5-mini/HotpotQA/hotpotqa_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/hotpotqa_checkpoint_gpt-5-mini__codex_medium.jsonl", "long"),
        # LOTUS x HotpotQA: main is N=40; strat60 is the only per-record source.
        ("LOTUS",   "logs/gpt-5-mini/HotpotQA/lotus_hotpotqa_checkpoint_gpt-5-mini__strat60.jsonl",
                    "logs/codex_medium/lotus_hotpotqa_checkpoint_gpt-5-mini__codex_medium.jsonl", "long"),
        ("Nirvana", "logs/gpt-5-mini/HotpotQA/nirvana_hotpotqa_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/nirvana_hotpotqa_checkpoint_gpt-5-mini__codex_medium.jsonl", "short"),
    ],
    "HybridQA": [
        # PZ x HybridQA main 300 has time=0 -> strat60. Codex from strat60 rerun.
        ("PZ",      "logs/gpt-5-mini/HybridQA/hybridqa_checkpoint_gpt-5-mini__strat60.jsonl",
                    "logs/gpt-5-mini/HybridQA/hybridqa_checkpoint_gpt-5-mini__codex_medium.jsonl", "long"),
        ("LOTUS",   "logs/gpt-5-mini/HybridQA/lotus_hybridqa_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/lotus_hybridqa_checkpoint_gpt-5-mini__codex_medium.jsonl", "long"),
        ("Nirvana", "logs/gpt-5-mini/HybridQA/nirvana_hybridqa_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/nirvana_hybridqa_checkpoint_gpt-5-mini__codex_medium.jsonl", "short"),
    ],
    "MMQA": [
        ("PZ",      "logs/gpt-5-mini/MMQA/abacus_mmqa_checkpoint_gpt-5-mini__strat60.jsonl",
                    "logs/codex_medium/abacus_mmqa_checkpoint_gpt-5-mini__codex_medium.jsonl", "long"),
        ("LOTUS",   "logs/gpt-5-mini/MMQA/lotus_mmqa_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/lotus_mmqa_checkpoint_gpt-5-mini__codex_medium.jsonl", "long"),
        ("Nirvana", "logs/gpt-5-mini/MMQA/nirvana_mmqa_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/nirvana_mmqa_checkpoint_gpt-5-mini__codex_medium.jsonl", "short"),
    ],
    "ManyModalQA": [
        ("PZ",      "logs/gpt-5-mini/ManyModalQA/manymodal_checkpoint_gpt-5-mini__strat60.jsonl",
                    "logs/codex_medium/manymodal_checkpoint_gpt-5-mini__codex_medium.jsonl", "long"),
        ("LOTUS",   "logs/gpt-5-mini/ManyModalQA/lotus_manymodal_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/lotus_manymodal_checkpoint_gpt-5-mini__codex_medium.jsonl", "long"),
        ("Nirvana", "logs/gpt-5-mini/ManyModalQA/nirvana_manymodal_checkpoint_gpt-5-mini.jsonl",
                    "logs/codex_medium/nirvana_manymodal_checkpoint_gpt-5-mini__codex_medium.jsonl", "short"),
    ],
}

# table row order
PIPES = ["naive", "hardcoded", "codetree", "codex", "compiled"]
LABEL = {"naive": "Naive", "hardcoded": "Hardcoded", "codetree": "CodeTree",
         "codex": "Codex", "compiled": r"\textbf{\ours{}}"}
SHORT = {"naive": "n", "hardcoded": "h", "compiled": "c", "codetree": "ct", "codex": "cx"}
# time fields are ALWAYS long form on every backend
TIME_LONG = {"naive": "naive", "hardcoded": "hardcoded", "compiled": "compiled",
             "codetree": "codetree", "codex": "codex"}


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _suf(pipe: str, style: str) -> str:
    return pipe if style == "long" else SHORT[pipe]


def _is_fail(pred) -> bool:
    s = str(pred) if pred is not None else ""
    return s == "" or s.startswith("Error")


def _cell_stats(records: list[dict], pipe: str, style: str) -> dict | None:
    if not records:
        return None
    sfx = _suf(pipe, style)
    em_k, f1_k, llm_k, cost_k, pred_k = (
        f"em_{sfx}", f"f1_{sfx}", f"llm_{sfx}", f"cost_{sfx}", f"pred_{sfx}")
    tl = TIME_LONG[pipe]
    t_tot, t_map = f"time_total_{tl}", f"time_mapping_{tl}"

    if em_k not in records[0] and f"em_{pipe}" in records[0]:      # safety fallback
        sfx = pipe
        em_k, f1_k, llm_k, cost_k, pred_k = (
            f"em_{pipe}", f"f1_{pipe}", f"llm_{pipe}", f"cost_{pipe}", f"pred_{pipe}")

    # quality + cost: ALL records (failures = 0; cost includes 0)
    em = 100 * statistics.mean((r.get(em_k, 0) or 0) for r in records)
    f1 = 100 * statistics.mean((r.get(f1_k, 0) or 0) for r in records)
    llm = 100 * statistics.mean((r.get(llm_k, 0) or 0) for r in records)
    cost = statistics.mean((r.get(cost_k, 0) or 0) for r in records)

    # timing: SUCCESS-only (pred not Error/empty) and time_total > 0
    ok = [r for r in records
          if not _is_fail(r.get(pred_k)) and (r.get(t_tot, 0) or 0) > 0]
    if ok:
        tm = statistics.mean((r.get(t_map, 0) or 0) for r in ok)
        tt = statistics.mean((r.get(t_tot, 0) or 0) for r in ok)
        te = statistics.mean(max((r.get(t_tot, 0) or 0) - (r.get(t_map, 0) or 0), 0)
                             for r in ok)
    else:
        tm = te = tt = 0.0

    return {"em": em, "f1": f1, "llm": llm, "cost": cost,
            "t_m": tm, "t_e": te, "t": tt, "n": len(records), "n_ok": len(ok)}


def _avg(per_backend: dict[str, dict | None]) -> dict | None:
    rows = [v for v in per_backend.values() if v is not None]
    if not rows:
        return None
    keys = ("em", "f1", "llm", "cost", "t_m", "t_e", "t")
    a = {k: statistics.mean(r[k] for r in rows) for k in keys}
    a["em_pd"] = a["em"] / a["cost"] / 1000 if a["cost"] > 0 else 0.0
    a["f1_pd"] = a["f1"] / a["cost"] / 1000 if a["cost"] > 0 else 0.0
    a["llm_pd"] = a["llm"] / a["cost"] / 1000 if a["cost"] > 0 else 0.0
    return a


def main() -> None:
    chosen = json.loads((ROOT / "logs/efficiency/stratified60_ids.json").read_text())
    txt: list[str] = []
    data: dict[str, dict[str, dict]] = {}

    for ds, backends in DATASETS.items():
        txt.append(f"\n=== {ds} ===")
        per_pipe: dict[str, dict[str, dict | None]] = {p: {} for p in PIPES}
        for label, ncx_path, cx_path, style in backends:
            ncx = _load(ROOT / ncx_path)
            cx = _load(ROOT / cx_path)
            # for the PZ-HybridQA strat60 codex rerun, filter to strat60 ids of THIS ds
            ids = set(chosen.get(ds, []))
            txt.append(f"  {label:8s} non_cx N={len(ncx):3d}  cx N={len(cx):3d}  "
                       f"(src={'strat60' if 'strat60' in ncx_path else '300'})")
            for p in PIPES:
                src = cx if p == "codex" else ncx
                per_pipe[p][label] = _cell_stats(src, p, style)
        data[ds] = {}
        for p in PIPES:
            avg = _avg(per_pipe[p])
            data[ds][p] = avg
            if avg:
                txt.append(f"  {p:10s} t_m={avg['t_m']:6.1f} t_e={avg['t_e']:6.1f} "
                           f"t={avg['t']:6.1f} ${avg['cost']:.4f} "
                           f"EM/$={avg['em_pd']:.1f} F1/$={avg['f1_pd']:.1f} "
                           f"LLM/$={avg['llm_pd']:.1f}")

    # ---- best-in-lower-group (CodeTree/Codex/NL2Pipe) for bolding ----
    LOWER = ["codetree", "codex", "compiled"]
    HI = ("em_pd", "f1_pd", "llm_pd")
    LO = ("t_m", "t_e", "t", "cost")
    best: dict[str, dict[str, str]] = {}
    for ds in DATASETS:
        cur = {}
        rows = [(p, data[ds][p]) for p in LOWER if data[ds][p]]
        for k in HI:
            mx = max(a[k] for _, a in rows)
            cur[k] = next(p for p, a in rows if abs(a[k] - mx) < 1e-9)
        for k in LO:
            mn = min(a[k] for _, a in rows)
            cur[k] = next(p for p, a in rows if abs(a[k] - mn) < 1e-9)
        best[ds] = cur

    def b(val: str, is_best: bool) -> str:
        return f"\\textbf{{{val}}}" if is_best else val

    out: list[str] = []
    out.append(r"\begin{table}[!htbp]")
    out.append(r"\centering")
    out.append(r"\scriptsize")
    out.append(r"\setlength{\tabcolsep}{1.5pt}")
    out.append(r"\renewcommand{\arraystretch}{0.9}")
    out.append(r"\caption{Per-pipeline efficiency on each dataset, averaged")
    out.append(r"across the three backends (Palimpzest, LOTUS, Nirvana). Cells")
    out.append(r"with full 300-query timing use all 300 questions; the four")
    out.append(r"cells lacking 300-query timing (PZ$\times$\{HybridQA, MMQA,")
    out.append(r"ManyModalQA\}, LOTUS$\times$HotpotQA) use a matched")
    out.append(r"stratified-$60$ subset.")
    out.append(r"$t_m$, $t_e$, $t$ are mapping, execution, and end-to-end")
    out.append(r"latency per question (seconds), averaged over successfully")
    out.append(r"executed pipelines only; \textbf{EM/\$}, \textbf{F1/\$},")
    out.append(r"\textbf{LLM/\$} are quality points per milli-USD of mapper")
    out.append(r"cost (higher is better), with quality and cost computed over")
    out.append(r"all questions (failures count as $0$). The Codex row uses")
    out.append(r"\texttt{gpt-5.1-codex-mini}; other pipelines use")
    out.append(r"\texttt{gpt-5-mini}. \textbf{Bold} marks the best value per")
    out.append(r"(dataset, column) within the lower group only (CodeTree,")
    out.append(r"Codex, \ours{}); Naive and Hardcoded are reference baselines")
    out.append(r"and left unbolded (Section~\ref{sec:eval:efficiency}).}")
    out.append(r"\label{tab:efficiency}")
    out.append(r"\resizebox{\columnwidth}{!}{%")
    out.append(r"\begin{tabular}{@{}ll ccc c ccc@{}}")
    out.append(r"\toprule")
    out.append(r"\textbf{Dataset} & \textbf{Pipeline}")
    out.append(r"& \textbf{$t_m$} & \textbf{$t_e$} & \textbf{$t$}")
    out.append(r"& \textbf{\$}")
    out.append(r"& \textbf{EM/\$} & \textbf{F1/\$} & \textbf{LLM/\$} \\")
    out.append(r"\midrule")

    ds_keys = list(DATASETS.keys())
    for di, ds in enumerate(ds_keys):
        out.append(r"\multirow{5}{*}{" + ds + "}")
        for p in PIPES:
            a = data[ds][p]
            if p == "codetree":
                out.append(r"\cmidrule(l){2-9}")
            if a is None:
                cells = [" -- "] * 7
            elif p in ("naive", "hardcoded"):
                # reference rows: cost shown for Naive, "---" for Hardcoded;
                # never bolded
                if p == "hardcoded":
                    cells = [f"{a['t_m']:.1f}", f"{a['t_e']:.1f}", f"{a['t']:.1f}",
                             "{---}", "{---}", "{---}", "{---}"]
                else:
                    cells = [f"{a['t_m']:.1f}", f"{a['t_e']:.1f}", f"{a['t']:.1f}",
                             f"{a['cost']:.4f}", f"{a['em_pd']:.1f}",
                             f"{a['f1_pd']:.1f}", f"{a['llm_pd']:.1f}"]
            else:
                bs = best[ds]
                cells = [
                    b(f"{a['t_m']:.1f}", bs.get("t_m") == p),
                    b(f"{a['t_e']:.1f}", bs.get("t_e") == p),
                    b(f"{a['t']:.1f}",   bs.get("t") == p),
                    b(f"{a['cost']:.4f}", bs.get("cost") == p),
                    b(f"{a['em_pd']:.1f}", bs.get("em_pd") == p),
                    b(f"{a['f1_pd']:.1f}", bs.get("f1_pd") == p),
                    b(f"{a['llm_pd']:.1f}", bs.get("llm_pd") == p),
                ]
            out.append(f" & {LABEL[p]} & " + " & ".join(cells) + r" \\")
        if di < len(ds_keys) - 1:
            out.append(r"\midrule")
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}}")
    out.append(r"\end{table}")

    od = ROOT / "logs" / "efficiency"
    (od / "table_efficiency_final.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    (od / "table_efficiency_final.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))
    print("\nwrote", od / "table_efficiency_final.tex")


if __name__ == "__main__":
    main()
