"""Variant of gen_old_new_cp_table.py per user request:
  - score / time as raw ratios (NOT score * 60 / time)
  - cost split into map / exec / tot

Cost split convention:
  - CP: $_map = cost_compiled_qp (Linker + Bridge), $_exec = cost_compiled_codegen (Phase B), $_tot = sum
  - Codex: all cost is in the single codegen call. Treat $_map = 0, $_exec = cost_codex, $_tot = cost_codex.
    (Mirrors Codex's t_map vs t_exec semantics: t_map = the codegen API call, t_exec = sem op runtime.)

Note: execution-side LLM cost (LOTUS sem_*, Nirvana nv.ops) is NOT counted by the mapper_cost_tracker
(intentional — see memory/feedback_cost_scope_codegen_only.md). So $_exec for CP is really
"Phase B codegen cost", not "execution cost".
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

CELLS = [
    # (dataset, backend, conv, original_ckpt, codex_medium_ckpt)
    # All codex_medium ckpts now live in logs/codex_medium/ (new layout).
    # Naming: lotus_*/nirvana_mmqa/nirvana_manymodal use long form (cost_codex);
    # nirvana_hotpotqa/hybridqa/tatqa use short form (cost_cx).
    ("TAT-QA",      "PZ",      "long",
        "logs/gpt-5-mini/TAT-QA/tatqa_checkpoint_gpt-5-mini.jsonl",
        "logs/codex_medium/tatqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("TAT-QA",      "LOTUS",   "long",
        "logs/gpt-5-mini/TAT-QA/lotus_tatqa_checkpoint_gpt-5-mini.jsonl",
        "logs/codex_medium/lotus_tatqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("TAT-QA",      "Nirvana", "short",
        "logs/gpt-5-mini/TAT-QA/nirvana_tatqa_checkpoint_gpt-5-mini.jsonl",
        "logs/codex_medium/nirvana_tatqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("HotpotQA",    "PZ",      "long",
        "logs/gpt-5-mini/HotpotQA/hotpotqa_checkpoint_gpt-5-mini.jsonl",
        "logs/codex_medium/hotpotqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("HotpotQA",    "LOTUS",   "long",
        "logs/gpt-5-mini/HotpotQA/lotus_hotpotqa_checkpoint_gpt-5-mini.jsonl",
        "logs/codex_medium/lotus_hotpotqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("HotpotQA",    "Nirvana", "short",
        "logs/gpt-5-mini/HotpotQA/nirvana_hotpotqa_checkpoint_gpt-5-mini.jsonl",
        "logs/codex_medium/nirvana_hotpotqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("HybridQA",    "PZ",      "long",
        "logs/gpt-5-mini/HybridQA/hybridqa_checkpoint_gpt-5-mini.jsonl",
        "logs/codex_medium/hybridqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("HybridQA",    "LOTUS",   "long",
        "logs/gpt-5-mini/HybridQA/lotus_hybridqa_checkpoint_gpt-5-mini.jsonl",
        "logs/codex_medium/lotus_hybridqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("HybridQA",    "Nirvana", "short",
        "logs/gpt-5-mini/HybridQA/nirvana_hybridqa_checkpoint_gpt-5-mini.jsonl",
        "logs/codex_medium/nirvana_hybridqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("MMQA",        "PZ",      "long",
        "logs/gpt-5-mini/MMQA/abacus_mmqa_checkpoint_gpt-5-mini.jsonl",
        "logs/codex_medium/abacus_mmqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("MMQA",        "LOTUS",   "long",
        "logs/gpt-5-mini/MMQA/lotus_mmqa_checkpoint_gpt-5-mini.jsonl",
        "logs/codex_medium/lotus_mmqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("MMQA",        "Nirvana", "long",
        "logs/gpt-5-mini/MMQA/nirvana_mmqa_checkpoint_gpt-5-mini.jsonl",
        "logs/codex_medium/nirvana_mmqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("ManyModalQA", "PZ",      "long",
        "logs/gpt-5-mini/ManyModalQA/manymodal_checkpoint_gpt-5-mini.jsonl",
        "logs/codex_medium/manymodal_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("ManyModalQA", "LOTUS",   "long",
        "logs/gpt-5-mini/ManyModalQA/lotus_manymodal_checkpoint_gpt-5-mini.jsonl",
        "logs/codex_medium/lotus_manymodal_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("ManyModalQA", "Nirvana", "long",
        "logs/gpt-5-mini/ManyModalQA/nirvana_manymodal_checkpoint_gpt-5-mini.jsonl",
        "logs/codex_medium/nirvana_manymodal_checkpoint_gpt-5-mini__codex_medium.jsonl"),
]


def _k(metric: str, side: str, conv: str) -> str:
    suf_map = {"cp": "compiled", "codex_old": "codex", "codex_new": "codex"}
    short_map = {"cp": "c", "codex_old": "cx", "codex_new": "cx"}
    return f"{metric}_{suf_map[side]}" if conv == "long" else f"{metric}_{short_map[side]}"


def _mean_pos(rows: list[dict], key: str | None) -> float:
    if key is None:
        return 0.0
    vals = [(r.get(key, 0) or 0) for r in rows if (r.get(key, 0) or 0) > 0]
    return statistics.mean(vals) if vals else 0.0


def _summarize(rows: list[dict], side: str, conv: str) -> dict:
    em_k  = _k("em", side, conv)
    f1_k  = _k("f1", side, conv)
    ll_k  = _k("llm", side, conv)
    cost_k = _k("cost", side, conv)
    suffix = "compiled" if side == "cp" else "codex"
    t_tot_k = f"time_total_{suffix}"
    t_map_k = f"time_mapping_{suffix}"

    em  = statistics.mean((r.get(em_k, 0) or 0) for r in rows) * 100
    f1  = statistics.mean((r.get(f1_k, 0) or 0) for r in rows) * 100
    llm = statistics.mean((r.get(ll_k, 0) or 0) for r in rows) * 100

    # Cost split, mirrored from the time split (map/exec/tot):
    #   - Codex: cost_codex_* fields written by the new track_full_costs wrapper:
    #       cost_<codex>      = mapper-side codegen API call cost (from r.usage)
    #       cost_<codex>_exec = exec-side LLM cost (LOTUS sem_*/Nirvana ops via
    #                            litellm or responses, captured by the outer
    #                            track_full_costs in the benchmark file)
    #       cost_<codex>_tot  = sum
    #   - CP (NL2Pipe): exec-side cost is NOT measured (would require an outer
    #     track_full_costs around build_compiled_dataflow, and re-running every
    #     non-Codex pipeline). For now report c_exec=0 for CP and treat the
    #     existing mapper cost as the total.
    if side == "cp":
        c_map  = _mean_pos(rows, cost_k)
        c_exec = 0.0
        c_tot  = c_map
    else:
        codex_exec_k = "cost_codex_exec" if conv == "long" else "cost_cx_exec"
        codex_tot_k  = "cost_codex_tot"  if conv == "long" else "cost_cx_tot"
        c_map  = _mean_pos(rows, cost_k)
        c_exec = _mean_pos(rows, codex_exec_k)
        c_tot  = _mean_pos(rows, codex_tot_k)
        # Fallback: ckpts written before the exec-tracking refactor have no
        # _exec / _tot fields → c_tot = c_map, c_exec = 0
        if c_tot <= 0:
            c_tot = c_map
            c_exec = 0.0

    tt = [r[t_tot_k] for r in rows if (r.get(t_tot_k, 0) or 0) > 0]
    tm = [r[t_map_k] for r in rows if (r.get(t_map_k, 0) or 0) > 0]
    te = [
        max((r.get(t_tot_k, 0) or 0) - (r.get(t_map_k, 0) or 0), 0)
        for r in rows if (r.get(t_tot_k, 0) or 0) > 0
    ]
    t_tot  = statistics.mean(tt) if tt else 0.0
    t_map  = statistics.mean(tm) if tm else 0.0
    t_exec = statistics.mean(te) if te else 0.0

    def ratio(s: float, t: float) -> float:
        return s / t if t > 0 else 0.0

    return {
        "em": em, "f1": f1, "llm": llm,
        "t_map": t_map, "t_exec": t_exec, "t_tot": t_tot,
        "c_map": c_map, "c_exec": c_exec, "c_tot": c_tot,
        "em_tm": ratio(em, t_map),  "f1_tm": ratio(f1, t_map),  "llm_tm": ratio(llm, t_map),
        "em_te": ratio(em, t_exec), "f1_te": ratio(f1, t_exec), "llm_te": ratio(llm, t_exec),
        "em_tt": ratio(em, t_tot),  "f1_tt": ratio(f1, t_tot),  "llm_tt": ratio(llm, t_tot),
    }


PIPELINES = [
    ("Codex (5.4mini, low)",       "codex_old"),
    ("Codex (5.1codex-mini, med)", "codex_new"),
    (r"\textbf{\ours{}}",          "cp"),
]


def main() -> None:
    data: dict[tuple[str, str], dict[str, dict]] = {}
    for ds, be, conv, orig, new in CELLS:
        try:
            orig_rows = [json.loads(l) for l in (ROOT / orig).read_text(encoding="utf-8").splitlines() if l.strip()]
            cx_rows   = [json.loads(l) for l in (ROOT / new ).read_text(encoding="utf-8").splitlines() if l.strip()]
        except Exception as e:
            print(f"[SKIP] {ds} x {be}: cannot load ckpts ({e})")
            continue
        oby = {r.get("_ckpt_id"): r for r in orig_rows}
        nby = {r.get("_ckpt_id"): r for r in cx_rows}
        common = set(oby) & set(nby)
        if not common:
            print(f"[SKIP] {ds} x {be}: 0 common _ckpt_id (orig={len(orig_rows)}, new={len(cx_rows)})")
            continue
        print(f"[ok]   {ds} x {be}: {len(common)} common samples")
        o_rows = [oby[i] for i in common]
        n_rows = [nby[i] for i in common]
        data[(ds, be)] = {
            "codex_old": _summarize(o_rows, "codex_old", conv),
            "codex_new": _summarize(n_rows, "codex_new", conv),
            "cp":        _summarize(o_rows, "cp",        conv),
        }

    tex: list[str] = []
    tex.append(r"\begin{table*}[t]")
    tex.append(r"\centering")
    tex.append(r"\scriptsize")
    tex.append(r"\setlength{\tabcolsep}{3pt}")
    tex.append(
        r"\caption{OLD Codex (gpt-5.4-mini, effort=low, Codex SDK) vs "
        r"NEW Codex (gpt-5.1-codex-mini, effort=medium, Responses API) vs "
        r"\ours{} (NL2Pipe, gpt-5-mini, multi-phase compiled). "
        r"Quality (EM/F1/LLM) in \%, $t$ in seconds, \$ = mapper-side LLM cost in USD per query "
        r"(execution-side LLM calls inside LOTUS \texttt{sem\_*}, Nirvana \texttt{nv.ops}, PZ semantic ops "
        r"are not counted, by design — comparing mapper strategies, not data execution). "
        r"`---' means the field was not recorded in the source checkpoint. "
        r"Score-per-time columns are raw ratios (score \% per second). "
        r"Best per cell in \textbf{bold}.}"
    )
    tex.append(r"\label{tab:old-new-cp}")
    tex.append(r"\resizebox{\textwidth}{!}{%")
    tex.append(r"\begin{tabular}{ll ccc ccc c ccc ccc ccc}")
    tex.append(r"\toprule")
    tex.append(
        r"\multirow{2}{*}{\textbf{Cell}} & \multirow{2}{*}{\textbf{Pipeline}}"
        r" & \multicolumn{3}{c}{\textbf{Quality (\%)}}"
        r" & \multicolumn{3}{c}{\textbf{Time (s)}}"
        r" & \multicolumn{1}{c}{\textbf{Cost}}"
        r" & \multicolumn{3}{c}{\textbf{score / $t_{\text{map}}$}}"
        r" & \multicolumn{3}{c}{\textbf{score / $t_{\text{exec}}$}}"
        r" & \multicolumn{3}{c}{\textbf{score / $t_{\text{tot}}$}} \\"
    )
    tex.append(
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-9} "
        r"\cmidrule(lr){10-12} \cmidrule(lr){13-15} \cmidrule(lr){16-18}"
    )
    tex.append(
        r" & & EM & F1 & LLM"
        r" & $t_{\text{map}}$ & $t_{\text{exec}}$ & $t_{\text{tot}}$"
        r" & \$ (mapper)"
        r" & EM & F1 & LLM & EM & F1 & LLM & EM & F1 & LLM \\"
    )
    tex.append(r"\midrule")

    def fmt(val: float, best: float, fs: str = "{:.1f}") -> str:
        # Show '---' for missing data (val == 0) for time and score-per-time
        # columns. Cost stays as 0.0000 because 0 is meaningful for cost.
        if val == 0.0 and fs in ("{:.1f}", "{:.3f}"):
            return r"---"
        s = fs.format(val)
        if val > 0 and abs(val - best) < 1e-6:
            return r"\textbf{" + s + "}"
        return s

    keys = list(data.keys())
    for idx, (cell_key, cell) in enumerate(data.items()):
        ds, be = cell_key
        cell_label = f"{be} $\\times$ {ds}"

        # Higher-is-better
        best = {}
        for col in ("em", "f1", "llm",
                    "em_tm", "f1_tm", "llm_tm",
                    "em_te", "f1_te", "llm_te",
                    "em_tt", "f1_tt", "llm_tt"):
            best[col] = max(cell[p][col] for p in cell)
        # Lower-is-better
        for col in ("t_map", "t_exec", "t_tot", "c_map", "c_exec", "c_tot"):
            vals = [cell[p][col] for p in cell if cell[p][col] > 0]
            best[col] = min(vals) if vals else 0.0

        tex.append(f"\\multirow{{3}}{{*}}{{{cell_label}}}")
        for pretty, side in PIPELINES:
            v = cell[side]
            row = (
                f" & {pretty} & "
                f"{fmt(v['em'], best['em'])} & {fmt(v['f1'], best['f1'])} & {fmt(v['llm'], best['llm'])} & "
                f"{fmt(v['t_map'], best['t_map'])} & {fmt(v['t_exec'], best['t_exec'])} & {fmt(v['t_tot'], best['t_tot'])} & "
                f"{fmt(v['c_map'], best['c_map'], '{:.4f}')} & "
                f"{fmt(v['em_tm'], best['em_tm'], '{:.3f}')} & {fmt(v['f1_tm'], best['f1_tm'], '{:.3f}')} & {fmt(v['llm_tm'], best['llm_tm'], '{:.3f}')} & "
                f"{fmt(v['em_te'], best['em_te'], '{:.3f}')} & {fmt(v['f1_te'], best['f1_te'], '{:.3f}')} & {fmt(v['llm_te'], best['llm_te'], '{:.3f}')} & "
                f"{fmt(v['em_tt'], best['em_tt'], '{:.3f}')} & {fmt(v['f1_tt'], best['f1_tt'], '{:.3f}')} & {fmt(v['llm_tt'], best['llm_tt'], '{:.3f}')} \\\\"
            )
            tex.append(row)
        if idx < len(keys) - 1:
            tex.append(r"\midrule")

    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}%")
    tex.append(r"}")
    tex.append(r"\end{table*}")

    out_dir = ROOT / "logs" / "efficiency"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "old_new_cp_table_v2.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / 'old_new_cp_table_v2.tex'}")
    print()
    print("=" * 80)
    print("LaTeX (copy-paste ready):")
    print("=" * 80)
    print("\n".join(tex))


if __name__ == "__main__":
    main()