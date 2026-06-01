"""make_big_table.py — Paper-ready LaTeX tables comparing 5 pipelines
(Naive / Hardcoded / CodeTree / Codex / NL2Pipe) across (backend, dataset)
cells.

Outputs two LaTeX tables (because 16-column tables are unreadable):

  Table 1 — Quality + time + cost (paper main table)
  Table 2 — Efficiency ratios: each of EM/F1/LLM divided by each of
            t_mapping / t_exec / t_total, all reported per-minute
            (i.e. score × 60 / time_seconds) for readability

Codex = gpt-5.1-codex-mini via OpenAI Responses API, reasoning_effort=medium.
CP    = gpt-5-mini via Chat Completions, multi-phase compiled dataflow.
Others = standard gpt-5-mini baselines from the original benchmark run.

Outputs:
  logs/efficiency/big_table_main.tex
  logs/efficiency/big_table_efficiency.tex
  logs/efficiency/big_table.txt       — plain-text preview of both tables
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

# Cells with full data: original ckpt (Naive/HC/CT/CP) + new Codex ckpt.
# (dataset_label, backend, conv, original_ckpt, codex_medium_ckpt)
CELLS = [
    ("TAT-QA",   "PZ",      "long",
        "logs/gpt-5-mini/TAT-QA/tatqa_checkpoint_gpt-5-mini.jsonl",
        "logs/gpt-5-mini/TAT-QA/tatqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("TAT-QA",   "LOTUS",   "long",
        "logs/gpt-5-mini/TAT-QA/lotus_tatqa_checkpoint_gpt-5-mini.jsonl",
        "logs/ablation/TAT-QA/lotus_tatqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("TAT-QA",   "Nirvana", "short",
        "logs/gpt-5-mini/TAT-QA/nirvana_tatqa_checkpoint_gpt-5-mini.jsonl",
        "logs/ablation/TAT-QA/nirvana_tatqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("HotpotQA", "PZ",      "long",
        "logs/gpt-5-mini/HotpotQA/hotpotqa_checkpoint_gpt-5-mini.jsonl",
        "logs/gpt-5-mini/HotpotQA/hotpotqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    # LOTUS × HotpotQA: CP ckpt has only N=40 with non-overlapping ids → skip
    ("HotpotQA", "Nirvana", "short",
        "logs/gpt-5-mini/HotpotQA/nirvana_hotpotqa_checkpoint_gpt-5-mini.jsonl",
        "logs/ablation/HotpotQA/nirvana_hotpotqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
]

PIPELINES = [
    ("Naive",     "naive",      "n"),
    ("Hardcoded", "hardcoded",  "h"),
    ("CodeTree",  "codetree",   "ct"),
    ("Codex",     "codex",      "cx"),
    (r"\textbf{NL2Pipe}", "compiled", "c"),
]


def _k(metric: str, long_suffix: str, short_suffix: str, conv: str) -> str:
    return f"{metric}_{long_suffix}" if conv == "long" else f"{metric}_{short_suffix}"


def _summary(rows: list[dict], long_suf: str, short_suf: str, conv: str) -> dict:
    em_k = _k("em", long_suf, short_suf, conv)
    f1_k = _k("f1", long_suf, short_suf, conv)
    ll_k = _k("llm", long_suf, short_suf, conv)
    cost_k = _k("cost", long_suf, short_suf, conv)
    # Time fields are always "_compiled" / "_codex" etc. — long form even for Nirvana ckpts.
    t_tot_k = f"time_total_{long_suf}"
    t_map_k = f"time_mapping_{long_suf}"

    em = statistics.mean((r.get(em_k, 0) or 0) for r in rows) * 100
    f1 = statistics.mean((r.get(f1_k, 0) or 0) for r in rows) * 100
    llm = statistics.mean((r.get(ll_k, 0) or 0) for r in rows) * 100

    costs = [r.get(cost_k, 0) or 0 for r in rows if (r.get(cost_k, 0) or 0) > 0]
    cost = statistics.mean(costs) if costs else 0

    tt = [r[t_tot_k] for r in rows if (r.get(t_tot_k, 0) or 0) > 0]
    tm = [r[t_map_k] for r in rows if (r.get(t_map_k, 0) or 0) > 0]
    te = [
        max((r.get(t_tot_k, 0) or 0) - (r.get(t_map_k, 0) or 0), 0)
        for r in rows if (r.get(t_tot_k, 0) or 0) > 0
    ]
    t_tot = statistics.mean(tt) if tt else 0
    t_map = statistics.mean(tm) if tm else 0
    t_exec = statistics.mean(te) if te else 0

    return {
        "em": em, "f1": f1, "llm": llm, "cost": cost,
        "t_tot": t_tot, "t_map": t_map, "t_exec": t_exec,
    }


def main() -> None:
    # ---------- collect data ----------
    data: dict[tuple[str, str], dict[str, dict]] = {}
    for ds, backend, conv, orig_path, cx_path in CELLS:
        orig = [json.loads(l) for l in (ROOT / orig_path).read_text(encoding="utf-8").splitlines() if l.strip()]
        cx = [json.loads(l) for l in (ROOT / cx_path).read_text(encoding="utf-8").splitlines() if l.strip()]
        orig_by = {r.get("_ckpt_id"): r for r in orig}
        cx_by = {r.get("_ckpt_id"): r for r in cx}
        common = set(orig_by) & set(cx_by)
        orig_rows = [orig_by[i] for i in common]
        cx_rows = [cx_by[i] for i in common]

        cell_data = {}
        for pretty, long_suf, short_suf in PIPELINES:
            # Codex comes from the new (medium) ckpt; everything else from orig
            rows = cx_rows if long_suf == "codex" else orig_rows
            cell_data[pretty] = _summary(rows, long_suf, short_suf, conv)
        data[(ds, backend)] = cell_data

    # ---------- Table 1: Main (quality + time + cost) ----------
    t1_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Quality, latency, and cost per (backend, dataset) cell. EM/F1/LLM in \%, times in seconds, cost in USD per query (mapper only). Best per cell in \textbf{bold}.}",
        r"\label{tab:main}",
        r"\begin{tabular}{ll ccc ccc c}",
        r"\toprule",
        r"\textbf{Cell} & \textbf{Pipeline} & "
        r"\textbf{EM} & \textbf{F1} & \textbf{LLM} & "
        r"\textbf{$t_{\text{map}}$} & \textbf{$t_{\text{exec}}$} & \textbf{$t_{\text{tot}}$} & "
        r"\textbf{\$} \\",
        r"\midrule",
    ]
    for (ds, backend), cell_data in data.items():
        cell_label = f"{backend} $\\times$ {ds}"
        # find best (highest for EM/F1/LLM, lowest for cost/time)
        best = {}
        for col in ("em", "f1", "llm"):
            best[col] = max(cell_data.values(), key=lambda v: v[col])[col]
        for col in ("cost", "t_tot", "t_map", "t_exec"):
            best[col] = min((v for v in cell_data.values() if v[col] > 0), key=lambda v: v[col], default=None)
            best[col] = best[col][col] if best[col] else 0

        t1_lines.append(f"\\multirow{{5}}{{*}}{{{cell_label}}}")
        for i, (pretty, _, _) in enumerate(PIPELINES):
            v = cell_data[pretty]
            def fmt(val, col, decimals=1):
                s = f"{val:.{decimals}f}"
                if abs(val - best[col]) < 1e-6:
                    return f"\\textbf{{{s}}}"
                return s
            row = (
                f" & {pretty} & "
                f"{fmt(v['em'], 'em')} & {fmt(v['f1'], 'f1')} & {fmt(v['llm'], 'llm')} & "
                f"{fmt(v['t_map'], 't_map')} & {fmt(v['t_exec'], 't_exec')} & {fmt(v['t_tot'], 't_tot')} & "
                f"{fmt(v['cost'], 'cost', 4)} \\\\"
            )
            t1_lines.append(row)
        if (ds, backend) != list(data.keys())[-1]:
            t1_lines.append(r"\midrule")
    t1_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    # ---------- Table 2: Efficiency ratios (per minute = score * 60 / time_sec) ----------
    t2_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Efficiency ratios: quality per minute of mapping / execution / total time. EM, F1, LLM are reported as score (\%) per minute. Higher = better. Best per cell in \textbf{bold}.}",
        r"\label{tab:efficiency}",
        r"\begin{tabular}{ll ccc ccc ccc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Cell}} & \multirow{2}{*}{\textbf{Pipeline}} & "
        r"\multicolumn{3}{c}{$/t_{\text{map}}$} & "
        r"\multicolumn{3}{c}{$/t_{\text{exec}}$} & "
        r"\multicolumn{3}{c}{$/t_{\text{tot}}$} \\",
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-11}",
        r" & & \textbf{EM} & \textbf{F1} & \textbf{LLM} & \textbf{EM} & \textbf{F1} & \textbf{LLM} & \textbf{EM} & \textbf{F1} & \textbf{LLM} \\",
        r"\midrule",
    ]

    def per_min(score: float, t_sec: float) -> float:
        return score * 60 / t_sec if t_sec > 0 else 0

    for (ds, backend), cell_data in data.items():
        cell_label = f"{backend} $\\times$ {ds}"
        # compute per-min for all and find bests
        ratios = {p: {} for p in cell_data}
        for p, v in cell_data.items():
            ratios[p]["em_tm"]  = per_min(v["em"], v["t_map"])
            ratios[p]["f1_tm"]  = per_min(v["f1"], v["t_map"])
            ratios[p]["llm_tm"] = per_min(v["llm"], v["t_map"])
            ratios[p]["em_te"]  = per_min(v["em"], v["t_exec"])
            ratios[p]["f1_te"]  = per_min(v["f1"], v["t_exec"])
            ratios[p]["llm_te"] = per_min(v["llm"], v["t_exec"])
            ratios[p]["em_tt"]  = per_min(v["em"], v["t_tot"])
            ratios[p]["f1_tt"]  = per_min(v["f1"], v["t_tot"])
            ratios[p]["llm_tt"] = per_min(v["llm"], v["t_tot"])
        cols = ["em_tm","f1_tm","llm_tm","em_te","f1_te","llm_te","em_tt","f1_tt","llm_tt"]
        best = {c: max(ratios.values(), key=lambda r: r[c])[c] for c in cols}

        t2_lines.append(f"\\multirow{{5}}{{*}}{{{cell_label}}}")
        for pretty, _, _ in PIPELINES:
            r = ratios[pretty]
            def fmt(val, col):
                s = f"{val:.1f}"
                if abs(val - best[col]) < 1e-6:
                    return f"\\textbf{{{s}}}"
                return s
            row = f" & {pretty} & " + " & ".join(fmt(r[c], c) for c in cols) + r" \\"
            t2_lines.append(row)
        if (ds, backend) != list(data.keys())[-1]:
            t2_lines.append(r"\midrule")
    t2_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    # ---------- Plain-text preview ----------
    txt_lines = []
    txt_lines.append("=" * 120)
    txt_lines.append("TABLE 1: Quality (EM/F1/LLM, %) + Time (s) + Cost ($)")
    txt_lines.append("=" * 120)
    txt_lines.append(
        f"  {'Cell':<22} {'Pipeline':<14}   {'EM':>5} {'F1':>5} {'LLM':>5}   "
        f"{'t_map':>6} {'t_exec':>6} {'t_tot':>6}   {'cost':>8}"
    )
    txt_lines.append("-" * 120)
    for (ds, backend), cell_data in data.items():
        cell_label = f"{backend} x {ds}"
        for pretty, _, _ in PIPELINES:
            v = cell_data[pretty]
            label_clean = pretty.replace(r"\textbf{", "").replace("}", "")
            txt_lines.append(
                f"  {cell_label:<22} {label_clean:<14}   "
                f"{v['em']:>5.1f} {v['f1']:>5.1f} {v['llm']:>5.1f}   "
                f"{v['t_map']:>5.1f}s {v['t_exec']:>5.1f}s {v['t_tot']:>5.1f}s   "
                f"${v['cost']:>7.4f}"
            )
            cell_label = ""
        txt_lines.append("")

    txt_lines.append("=" * 140)
    txt_lines.append("TABLE 2: Efficiency ratios (score per minute = score% × 60 / time_seconds)")
    txt_lines.append("=" * 140)
    txt_lines.append(
        f"  {'Cell':<22} {'Pipeline':<14} | "
        f"{'EM/tm':>6} {'F1/tm':>6} {'LLM/tm':>7} | "
        f"{'EM/te':>6} {'F1/te':>6} {'LLM/te':>7} | "
        f"{'EM/tt':>6} {'F1/tt':>6} {'LLM/tt':>7}"
    )
    txt_lines.append("-" * 140)
    for (ds, backend), cell_data in data.items():
        cell_label = f"{backend} x {ds}"
        for pretty, _, _ in PIPELINES:
            v = cell_data[pretty]
            label_clean = pretty.replace(r"\textbf{", "").replace("}", "")
            em_tm = per_min(v["em"], v["t_map"]); f1_tm = per_min(v["f1"], v["t_map"]); ll_tm = per_min(v["llm"], v["t_map"])
            em_te = per_min(v["em"], v["t_exec"]); f1_te = per_min(v["f1"], v["t_exec"]); ll_te = per_min(v["llm"], v["t_exec"])
            em_tt = per_min(v["em"], v["t_tot"]); f1_tt = per_min(v["f1"], v["t_tot"]); ll_tt = per_min(v["llm"], v["t_tot"])
            txt_lines.append(
                f"  {cell_label:<22} {label_clean:<14} | "
                f"{em_tm:>6.1f} {f1_tm:>6.1f} {ll_tm:>7.1f} | "
                f"{em_te:>6.1f} {f1_te:>6.1f} {ll_te:>7.1f} | "
                f"{em_tt:>6.1f} {f1_tt:>6.1f} {ll_tt:>7.1f}"
            )
            cell_label = ""
        txt_lines.append("")

    txt_lines.append("Notes:")
    txt_lines.append(" * Codex = gpt-5.1-codex-mini via OpenAI Responses API, reasoning_effort=medium.")
    txt_lines.append(" * CP / NL2Pipe = gpt-5-mini, multi-phase compiled dataflow.")
    txt_lines.append(" * Naive / Hardcoded / CodeTree = gpt-5-mini single-call / hand-coded / tree-search baselines.")
    txt_lines.append(" * Cost = mapper LLM expenditure only (sem_*/nv.ops/PZ semantic-op calls NOT counted).")
    txt_lines.append(" * Rows intersected by _ckpt_id so all pipelines score the same questions.")
    txt_lines.append(" * LOTUS x HotpotQA omitted: CP ckpt n=40 with non-overlapping ids vs Codex 300.")

    out_dir = ROOT / "logs" / "efficiency"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "big_table_main.tex").write_text("\n".join(t1_lines) + "\n", encoding="utf-8")
    (out_dir / "big_table_efficiency.tex").write_text("\n".join(t2_lines) + "\n", encoding="utf-8")
    (out_dir / "big_table.txt").write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / 'big_table_main.tex'}")
    print(f"wrote {out_dir / 'big_table_efficiency.tex'}")
    print(f"wrote {out_dir / 'big_table.txt'}")
    print()
    print("\n".join(txt_lines))


if __name__ == "__main__":
    main()
