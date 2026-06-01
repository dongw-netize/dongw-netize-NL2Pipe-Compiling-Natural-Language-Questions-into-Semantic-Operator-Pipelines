"""gen_old_new_cp_table.py — paper-ready LaTeX table comparing
OLD Codex (gpt-5.4-mini, effort=low, Codex SDK) vs
NEW Codex (gpt-5.1-codex-mini, Responses API, effort=medium) vs
NL2Pipe (CP, gpt-5-mini, multi-phase compiled).

Per (backend, dataset) cell, 3 rows (OLD / NEW / NL2Pipe), 16 numeric columns:
  EM, F1, LLM (quality, %)
  t_map, t_exec, t_tot (time, sec)
  $ (mapper cost USD/q)
  EM/t_map, F1/t_map, LLM/t_map (score per minute of mapping)
  EM/t_exec, F1/t_exec, LLM/t_exec (score per minute of exec)
  EM/t_tot, F1/t_tot, LLM/t_tot (score per minute of total)

Writes:
  logs/efficiency/old_new_cp_table.tex
  logs/efficiency/old_new_cp_table.txt
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

# (label, backend, conv, orig_ckpt_relpath, codex_medium_ckpt_relpath)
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
    ("HotpotQA", "Nirvana", "short",
        "logs/gpt-5-mini/HotpotQA/nirvana_hotpotqa_checkpoint_gpt-5-mini.jsonl",
        "logs/ablation/HotpotQA/nirvana_hotpotqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
]


def _k(metric: str, side: str, conv: str) -> str:
    """side ∈ {cp, codex_old, codex_new}; conv ∈ {long, short}."""
    suf_map = {"cp": "compiled", "codex_old": "codex", "codex_new": "codex"}
    short_map = {"cp": "c", "codex_old": "cx", "codex_new": "cx"}
    return f"{metric}_{suf_map[side]}" if conv == "long" else f"{metric}_{short_map[side]}"


def _summarize(rows: list[dict], side: str, conv: str) -> dict:
    em_k  = _k("em", side, conv)
    f1_k  = _k("f1", side, conv)
    ll_k  = _k("llm", side, conv)
    cost_k = _k("cost", side, conv)
    # time fields use long suffix regardless of conv
    suffix = "compiled" if side == "cp" else "codex"
    t_tot_k = f"time_total_{suffix}"
    t_map_k = f"time_mapping_{suffix}"

    em  = statistics.mean((r.get(em_k, 0) or 0) for r in rows) * 100
    f1  = statistics.mean((r.get(f1_k, 0) or 0) for r in rows) * 100
    llm = statistics.mean((r.get(ll_k, 0) or 0) for r in rows) * 100

    costs = [r.get(cost_k, 0) or 0 for r in rows if (r.get(cost_k, 0) or 0) > 0]
    cost = statistics.mean(costs) if costs else 0.0

    tt = [r[t_tot_k] for r in rows if (r.get(t_tot_k, 0) or 0) > 0]
    tm = [r[t_map_k] for r in rows if (r.get(t_map_k, 0) or 0) > 0]
    te = [
        max((r.get(t_tot_k, 0) or 0) - (r.get(t_map_k, 0) or 0), 0)
        for r in rows if (r.get(t_tot_k, 0) or 0) > 0
    ]
    t_tot  = statistics.mean(tt) if tt else 0.0
    t_map  = statistics.mean(tm) if tm else 0.0
    t_exec = statistics.mean(te) if te else 0.0

    def per_min(score: float, t_sec: float) -> float:
        return score * 60 / t_sec if t_sec > 0 else 0.0

    return {
        "em": em, "f1": f1, "llm": llm,
        "t_map": t_map, "t_exec": t_exec, "t_tot": t_tot,
        "cost": cost,
        "em_tm": per_min(em, t_map),    "f1_tm": per_min(f1, t_map),    "llm_tm": per_min(llm, t_map),
        "em_te": per_min(em, t_exec),   "f1_te": per_min(f1, t_exec),   "llm_te": per_min(llm, t_exec),
        "em_tt": per_min(em, t_tot),    "f1_tt": per_min(f1, t_tot),    "llm_tt": per_min(llm, t_tot),
    }


PIPELINES = [
    ("Codex (5.4mini, low)",      "codex_old"),
    ("Codex (5.1codex-mini, med)", "codex_new"),
    (r"\textbf{\ours{}}",          "cp"),
]


def main() -> None:
    data: dict[tuple[str, str], dict[str, dict]] = {}
    for ds, be, conv, orig, new in CELLS:
        orig_rows = [json.loads(l) for l in (ROOT / orig).read_text(encoding="utf-8").splitlines() if l.strip()]
        cx_rows   = [json.loads(l) for l in (ROOT / new ).read_text(encoding="utf-8").splitlines() if l.strip()]
        oby = {r.get("_ckpt_id"): r for r in orig_rows}
        nby = {r.get("_ckpt_id"): r for r in cx_rows}
        common = set(oby) & set(nby)
        o_rows = [oby[i] for i in common]
        n_rows = [nby[i] for i in common]
        data[(ds, be)] = {
            "codex_old": _summarize(o_rows, "codex_old", conv),
            "codex_new": _summarize(n_rows, "codex_new", conv),
            "cp":        _summarize(o_rows, "cp",        conv),
        }

    # ===== LaTeX table =====
    tex = []
    tex.append(r"\begin{table*}[t]")
    tex.append(r"\centering")
    tex.append(r"\scriptsize")
    tex.append(r"\setlength{\tabcolsep}{3pt}")
    tex.append(r"\caption{OLD Codex (gpt-5.4-mini, effort=low, Codex SDK) vs NEW Codex "
               r"(gpt-5.1-codex-mini, effort=medium, Responses API) vs \ours{} "
               r"(NL2Pipe, gpt-5-mini, multi-phase compiled). EM/F1/LLM in \%, "
               r"$t_*$ in seconds, \$ in USD per query (mapper only). "
               r"Score-per-time columns are reported per minute (score $\times$ 60 / $t_*$ seconds). "
               r"Best per cell in \textbf{bold}.}")
    tex.append(r"\label{tab:old-new-cp}")
    tex.append(r"\begin{tabular}{ll ccc ccc c ccc ccc ccc}")
    tex.append(r"\toprule")
    tex.append(
        r"\multirow{2}{*}{\textbf{Cell}} & \multirow{2}{*}{\textbf{Pipeline}} "
        r"& \multicolumn{3}{c}{\textbf{Quality (\%)}} "
        r"& \multicolumn{3}{c}{\textbf{Time (s)}} & \multicolumn{1}{c}{\textbf{Cost}} "
        r"& \multicolumn{3}{c}{\textbf{per min of $t_{\text{map}}$}} "
        r"& \multicolumn{3}{c}{\textbf{per min of $t_{\text{exec}}$}} "
        r"& \multicolumn{3}{c}{\textbf{per min of $t_{\text{tot}}$}} \\"
    )
    tex.append(
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-9} "
        r"\cmidrule(lr){10-12} \cmidrule(lr){13-15} \cmidrule(lr){16-18}"
    )
    tex.append(
        r" & & EM & F1 & LLM "
        r"& $t_{\text{map}}$ & $t_{\text{exec}}$ & $t_{\text{tot}}$ & \$ "
        r"& EM & F1 & LLM & EM & F1 & LLM & EM & F1 & LLM \\"
    )
    tex.append(r"\midrule")

    def fmt(val: float, best: float, fmt_str: str = "{:.1f}") -> str:
        s = fmt_str.format(val)
        if abs(val - best) < 1e-6 and val > 0:
            return r"\textbf{" + s + "}"
        return s

    cells_keys = list(data.keys())
    for idx, (cell_key, cell_data) in enumerate(data.items()):
        ds, be = cell_key
        cell_label = f"{be} $\\times$ {ds}"

        # find bests per metric
        best = {}
        # higher is better for these
        for col in ("em", "f1", "llm",
                    "em_tm", "f1_tm", "llm_tm",
                    "em_te", "f1_te", "llm_te",
                    "em_tt", "f1_tt", "llm_tt"):
            best[col] = max(cell_data[p][col] for p in cell_data)
        # lower is better
        for col in ("t_map", "t_exec", "t_tot", "cost"):
            vals = [cell_data[p][col] for p in cell_data if cell_data[p][col] > 0]
            best[col] = min(vals) if vals else 0

        tex.append(f"\\multirow{{3}}{{*}}{{{cell_label}}}")
        for pretty, side in PIPELINES:
            v = cell_data[side]
            row = (
                f" & {pretty} & "
                f"{fmt(v['em'], best['em'])} & {fmt(v['f1'], best['f1'])} & {fmt(v['llm'], best['llm'])} & "
                f"{fmt(v['t_map'], best['t_map'])} & {fmt(v['t_exec'], best['t_exec'])} & {fmt(v['t_tot'], best['t_tot'])} & "
                f"{fmt(v['cost'], best['cost'], '{:.4f}')} & "
                f"{fmt(v['em_tm'], best['em_tm'])} & {fmt(v['f1_tm'], best['f1_tm'])} & {fmt(v['llm_tm'], best['llm_tm'])} & "
                f"{fmt(v['em_te'], best['em_te'])} & {fmt(v['f1_te'], best['f1_te'])} & {fmt(v['llm_te'], best['llm_te'])} & "
                f"{fmt(v['em_tt'], best['em_tt'])} & {fmt(v['f1_tt'], best['f1_tt'])} & {fmt(v['llm_tt'], best['llm_tt'])} \\\\"
            )
            tex.append(row)
        if idx < len(cells_keys) - 1:
            tex.append(r"\midrule")

    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table*}")

    # ===== Plain text =====
    txt = []
    txt.append("=" * 200)
    txt.append("OLD Codex (gpt-5.4-mini, low, Codex SDK) vs NEW Codex (gpt-5.1-codex-mini, med, Responses API) vs NL2Pipe")
    txt.append("=" * 200)
    txt.append(
        f"  {'Cell':<22} {'Pipeline':<26} | "
        f"{'EM':>5} {'F1':>5} {'LLM':>5} | "
        f"{'t_map':>6} {'t_exec':>6} {'t_tot':>6} | "
        f"{'cost':>8} | "
        f"{'EM/m_map':>9} {'F1/m_map':>9} {'LLM/m_map':>10} | "
        f"{'EM/m_exec':>10} {'F1/m_exec':>10} {'LLM/m_exec':>11} | "
        f"{'EM/m_tot':>9} {'F1/m_tot':>9} {'LLM/m_tot':>10}"
    )
    txt.append("-" * 200)
    for (ds, be), cell_data in data.items():
        cell_label = f"{be} x {ds}"
        for pretty, side in PIPELINES:
            v = cell_data[side]
            label_clean = pretty.replace(r"\textbf{", "").replace(r"\ours{}", "NL2Pipe").replace("}", "")
            txt.append(
                f"  {cell_label:<22} {label_clean:<26} | "
                f"{v['em']:>5.1f} {v['f1']:>5.1f} {v['llm']:>5.1f} | "
                f"{v['t_map']:>5.1f}s {v['t_exec']:>5.1f}s {v['t_tot']:>5.1f}s | "
                f"${v['cost']:>7.4f} | "
                f"{v['em_tm']:>9.1f} {v['f1_tm']:>9.1f} {v['llm_tm']:>10.1f} | "
                f"{v['em_te']:>10.1f} {v['f1_te']:>10.1f} {v['llm_te']:>11.1f} | "
                f"{v['em_tt']:>9.1f} {v['f1_tt']:>9.1f} {v['llm_tt']:>10.1f}"
            )
            cell_label = ""
        txt.append("")
    txt.append("Notes:")
    txt.append(" * OLD Codex data from `_codex` columns of original ckpts (gpt-5.4-mini, effort=low, via Codex SDK + ChatGPT subscription).")
    txt.append(" * NEW Codex data from `__codex_medium` ckpts (gpt-5.1-codex-mini, effort=medium, via OpenAI Responses API + API key).")
    txt.append(" * NL2Pipe (CP) data from `_compiled` columns of original ckpts (gpt-5-mini, 4-phase compiled dataflow).")
    txt.append(" * Rows intersected by _ckpt_id so all three score the same questions.")
    txt.append(" * Cost = mapper LLM expenditure only (sem_*/nv.ops execution-side calls NOT counted).")
    txt.append(" * 'per min of t_x' = quality_% × 60 / t_x_seconds (higher = better).")

    out_dir = ROOT / "logs" / "efficiency"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "old_new_cp_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    (out_dir / "old_new_cp_table.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / 'old_new_cp_table.tex'}")
    print(f"wrote {out_dir / 'old_new_cp_table.txt'}")
    print()
    # Print LaTeX to stdout so user can copy directly
    print("=" * 80)
    print("LaTeX (copy-paste ready):")
    print("=" * 80)
    print("\n".join(tex))


if __name__ == "__main__":
    main()
