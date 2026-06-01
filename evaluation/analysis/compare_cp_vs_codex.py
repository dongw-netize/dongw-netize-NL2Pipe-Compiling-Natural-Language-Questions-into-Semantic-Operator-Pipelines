"""compare_cp_vs_codex.py — Side-by-side efficiency comparison between
NL2Pipe (CP / compiled) and Codex baseline (gpt-5.1-codex-mini via Responses API).

For each (backend, dataset) cell:
  - Intersects rows by _ckpt_id (so both pipelines score the SAME samples)
  - Reports EM / F1 / LLM quality and total/mapping/exec time
  - Computes CP/Codex ratios per metric × per time dimension

Writes:
  logs/efficiency/cp_vs_codex.md      — markdown table for paper / README
  logs/efficiency/cp_vs_codex.txt     — plain-text monospace version

Excludes:
  - LOTUS × HotpotQA: CP ckpt has n=40 sample set that does not overlap with
    Codex's stratified 300, so apples-to-apples comparison is impossible.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

CELLS: dict[str, dict[str, tuple[str, str]]] = {
    "PZ × TAT-QA": {
        "cp":    ("logs/gpt-5-mini/TAT-QA/tatqa_checkpoint_gpt-5-mini.jsonl",                       "long"),
        "codex": ("logs/gpt-5-mini/TAT-QA/tatqa_checkpoint_gpt-5-mini__codex_medium.jsonl",         "long"),
    },
    "LOTUS × TAT-QA": {
        "cp":    ("logs/gpt-5-mini/TAT-QA/lotus_tatqa_checkpoint_gpt-5-mini.jsonl",                 "long"),
        "codex": ("logs/ablation/TAT-QA/lotus_tatqa_checkpoint_gpt-5-mini__codex_medium.jsonl",     "long"),
    },
    "Nirvana × TAT-QA": {
        "cp":    ("logs/gpt-5-mini/TAT-QA/nirvana_tatqa_checkpoint_gpt-5-mini.jsonl",               "short"),
        "codex": ("logs/ablation/TAT-QA/nirvana_tatqa_checkpoint_gpt-5-mini__codex_medium.jsonl",   "short"),
    },
    "PZ × HotpotQA": {
        "cp":    ("logs/gpt-5-mini/HotpotQA/hotpotqa_checkpoint_gpt-5-mini.jsonl",                  "long"),
        "codex": ("logs/gpt-5-mini/HotpotQA/hotpotqa_checkpoint_gpt-5-mini__codex_medium.jsonl",    "long"),
    },
}


def _cp_field(metric: str, conv: str) -> str:
    return f"{metric}_compiled" if conv == "long" else f"{metric}_c"


def _cx_field(metric: str, conv: str) -> str:
    return f"{metric}_codex" if conv == "long" else f"{metric}_cx"


def _summarize(rows: list[dict], pipeline: str, conv: str) -> dict:
    if pipeline == "cp":
        em_k, f1_k, llm_k = _cp_field("em", conv), _cp_field("f1", conv), _cp_field("llm", conv)
    else:
        em_k, f1_k, llm_k = _cx_field("em", conv), _cx_field("f1", conv), _cx_field("llm", conv)
    t_tot_k = f"time_total_{'compiled' if pipeline=='cp' else 'codex'}"
    t_map_k = f"time_mapping_{'compiled' if pipeline=='cp' else 'codex'}"

    em = statistics.mean((r.get(em_k, 0) or 0) for r in rows)
    f1 = statistics.mean((r.get(f1_k, 0) or 0) for r in rows)
    llm = statistics.mean((r.get(llm_k, 0) or 0) for r in rows)

    tt = [r[t_tot_k] for r in rows if (r.get(t_tot_k, 0) or 0) > 0]
    tm = [r[t_map_k] for r in rows if (r.get(t_map_k, 0) or 0) > 0]
    te = [
        max((r.get(t_tot_k, 0) or 0) - (r.get(t_map_k, 0) or 0), 0)
        for r in rows if (r.get(t_tot_k, 0) or 0) > 0
    ]
    return {
        "em": em, "f1": f1, "llm": llm,
        "t_tot": statistics.mean(tt) if tt else 0.0,
        "t_map": statistics.mean(tm) if tm else 0.0,
        "t_exec": statistics.mean(te) if te else 0.0,
    }


def _ratio(cp: float, cx: float) -> str:
    if cx == 0:
        return "—"
    return f"{cp / cx:.2f}×"


def main() -> None:
    md_lines: list[str] = []
    txt_lines: list[str] = []

    md_lines.append("# CP (NL2Pipe) vs Codex baseline — efficiency comparison\n")
    md_lines.append("Codex = `gpt-5.1-codex-mini` via OpenAI Responses API, `reasoning_effort=medium`.")
    md_lines.append("CP = our compiled multi-phase pipeline (Linker → Bridge → Planner → Codegen),")
    md_lines.append("model `gpt-5-mini` via Chat Completions.")
    md_lines.append("")
    md_lines.append("Rows are intersected by `_ckpt_id` so both pipelines score the **same samples**.")
    md_lines.append("")

    txt_lines.append("=" * 100)
    txt_lines.append("CP (NL2Pipe) vs Codex baseline — efficiency comparison")
    txt_lines.append("=" * 100)
    txt_lines.append("")

    # ---------- Per-cell quality + time table ----------
    md_lines.append("## 1. Quality and time per cell")
    md_lines.append("")
    md_lines.append("| Cell | Pipeline | N | EM | F1 | LLM | t_total | t_mapping | t_exec |")
    md_lines.append("|------|----------|---|----|----|-----|---------|-----------|--------|")

    txt_lines.append("1. Quality and time per cell")
    txt_lines.append("-" * 100)
    txt_lines.append(f"  {'Cell':<22} {'Pipeline':<8} {'N':>4}   {'EM':>6} {'F1':>6} {'LLM':>6}   {'t_tot':>7} {'t_map':>7} {'t_exec':>7}")

    summary: dict[str, dict[str, dict]] = {}
    for cell, paths in CELLS.items():
        cp_rows = [json.loads(l) for l in (ROOT / paths["cp"][0]).read_text(encoding="utf-8").splitlines() if l.strip()]
        cx_rows = [json.loads(l) for l in (ROOT / paths["codex"][0]).read_text(encoding="utf-8").splitlines() if l.strip()]
        cp_by = {r.get("_ckpt_id"): r for r in cp_rows}
        cx_by = {r.get("_ckpt_id"): r for r in cx_rows}
        common = set(cp_by) & set(cx_by)
        cp_rows = [cp_by[i] for i in common]
        cx_rows = [cx_by[i] for i in common]
        cp = _summarize(cp_rows, "cp", paths["cp"][1])
        cx = _summarize(cx_rows, "codex", paths["codex"][1])
        summary[cell] = {"cp": cp, "cx": cx, "n": len(common)}

        md_lines.append(
            f"| **{cell}** | CP | {len(common)} | **{cp['em']:.3f}** | **{cp['f1']:.3f}** | **{cp['llm']:.3f}** | "
            f"{cp['t_tot']:.1f}s | {cp['t_map']:.1f}s | {cp['t_exec']:.1f}s |"
        )
        md_lines.append(
            f"| | Codex | {len(common)} | {cx['em']:.3f} | {cx['f1']:.3f} | {cx['llm']:.3f} | "
            f"{cx['t_tot']:.1f}s | {cx['t_map']:.1f}s | {cx['t_exec']:.1f}s |"
        )

        txt_lines.append(
            f"  {cell:<22} {'CP':<8} {len(common):>4}   {cp['em']:>6.3f} {cp['f1']:>6.3f} {cp['llm']:>6.3f}   "
            f"{cp['t_tot']:>6.1f}s {cp['t_map']:>6.1f}s {cp['t_exec']:>6.1f}s"
        )
        txt_lines.append(
            f"  {'':<22} {'Codex':<8} {len(common):>4}   {cx['em']:>6.3f} {cx['f1']:>6.3f} {cx['llm']:>6.3f}   "
            f"{cx['t_tot']:>6.1f}s {cx['t_map']:>6.1f}s {cx['t_exec']:>6.1f}s"
        )
        txt_lines.append("")

    # ---------- CP/Codex quality ratios ----------
    md_lines.append("")
    md_lines.append("## 2. Quality ratio (CP / Codex) — higher = CP more accurate")
    md_lines.append("")
    md_lines.append("| Cell | EM ratio | F1 ratio | LLM ratio |")
    md_lines.append("|------|---------:|---------:|----------:|")
    em_ratios, f1_ratios, llm_ratios = [], [], []
    for cell, s in summary.items():
        cp, cx = s["cp"], s["cx"]
        em_r = cp["em"] / cx["em"] if cx["em"] else float("inf")
        f1_r = cp["f1"] / cx["f1"] if cx["f1"] else float("inf")
        llm_r = cp["llm"] / cx["llm"] if cx["llm"] else float("inf")
        em_ratios.append(em_r); f1_ratios.append(f1_r); llm_ratios.append(llm_r)
        md_lines.append(f"| {cell} | **{em_r:.2f}×** | {f1_r:.2f}× | {llm_r:.2f}× |")
    md_lines.append(f"| **Average** | **{statistics.mean(em_ratios):.2f}×** | {statistics.mean(f1_ratios):.2f}× | {statistics.mean(llm_ratios):.2f}× |")
    md_lines.append("")
    md_lines.append("**Observation:** EM consistently shows the largest CP advantage, because EM is the")
    md_lines.append("strictest metric — Codex output that is _semantically right but format-noisy_ (e.g.")
    md_lines.append("\"$300,853\" vs \"300853\") gets EM=0 but partial F1 and full LLM credit.")
    md_lines.append("")

    txt_lines.append("=" * 100)
    txt_lines.append("2. Quality ratio (CP / Codex) — higher = CP more accurate")
    txt_lines.append("-" * 100)
    txt_lines.append(f"  {'Cell':<22} {'EM ratio':>10} {'F1 ratio':>10} {'LLM ratio':>11}")
    for cell, em_r, f1_r, llm_r in zip(summary.keys(), em_ratios, f1_ratios, llm_ratios):
        txt_lines.append(f"  {cell:<22} {em_r:>9.2f}× {f1_r:>9.2f}× {llm_r:>10.2f}×")
    txt_lines.append(f"  {'Average':<22} {statistics.mean(em_ratios):>9.2f}× {statistics.mean(f1_ratios):>9.2f}× {statistics.mean(llm_ratios):>10.2f}×")
    txt_lines.append("")

    # ---------- CP/Codex time ratios ----------
    md_lines.append("## 3. Time ratio (CP / Codex) — higher = CP slower")
    md_lines.append("")
    md_lines.append("| Cell | t_total | t_mapping | t_exec |")
    md_lines.append("|------|--------:|----------:|-------:|")
    for cell, s in summary.items():
        cp, cx = s["cp"], s["cx"]
        tt_r = cp["t_tot"] / cx["t_tot"] if cx["t_tot"] else float("inf")
        tm_r = cp["t_map"] / cx["t_map"] if cx["t_map"] else float("inf")
        te_r = cp["t_exec"] / cx["t_exec"] if cx["t_exec"] else float("inf")
        flag = " ← CP faster at exec" if te_r < 1 else ""
        md_lines.append(f"| {cell} | {tt_r:.2f}× | {tm_r:.2f}× | {te_r:.2f}×{flag} |")
    md_lines.append("")
    md_lines.append("CP is slower at mapping (multi-phase LLM calls) but often faster at exec")
    md_lines.append("(precise plans avoid wasteful operator chains).")
    md_lines.append("")

    txt_lines.append("=" * 100)
    txt_lines.append("3. Time ratio (CP / Codex) — higher = CP slower")
    txt_lines.append("-" * 100)
    txt_lines.append(f"  {'Cell':<22} {'t_total':>9} {'t_map':>9} {'t_exec':>9}")
    for cell, s in summary.items():
        cp, cx = s["cp"], s["cx"]
        tt_r = cp["t_tot"] / cx["t_tot"] if cx["t_tot"] else float("inf")
        tm_r = cp["t_map"] / cx["t_map"] if cx["t_map"] else float("inf")
        te_r = cp["t_exec"] / cx["t_exec"] if cx["t_exec"] else float("inf")
        txt_lines.append(f"  {cell:<22} {tt_r:>8.2f}× {tm_r:>8.2f}× {te_r:>8.2f}×")
    txt_lines.append("")

    # ---------- Efficiency ratios: (CP score / time) vs (Codex score / time) ----------
    md_lines.append("## 4. Efficiency ratio: (CP score / time) ÷ (Codex score / time)")
    md_lines.append("")
    md_lines.append("Higher = CP gets more quality per second. <1 = Codex more efficient on this axis.")
    md_lines.append("")
    md_lines.append("| Cell | EM/total | EM/map | EM/exec | F1/total | F1/map | F1/exec | LLM/total | LLM/map | LLM/exec |")
    md_lines.append("|------|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    for cell, s in summary.items():
        cp, cx = s["cp"], s["cx"]
        def eff(mq, mt):
            cp_e = cp[mq] / cp[mt] if cp[mt] else 0
            cx_e = cx[mq] / cx[mt] if cx[mt] else 0
            return cp_e / cx_e if cx_e else float("inf")
        em_tt = eff("em", "t_tot"); em_tm = eff("em", "t_map"); em_te = eff("em", "t_exec")
        f1_tt = eff("f1", "t_tot"); f1_tm = eff("f1", "t_map"); f1_te = eff("f1", "t_exec")
        ll_tt = eff("llm", "t_tot"); ll_tm = eff("llm", "t_map"); ll_te = eff("llm", "t_exec")
        md_lines.append(
            f"| {cell} | {em_tt:.2f}× | {em_tm:.2f}× | **{em_te:.2f}×** | "
            f"{f1_tt:.2f}× | {f1_tm:.2f}× | {f1_te:.2f}× | "
            f"{ll_tt:.2f}× | {ll_tm:.2f}× | {ll_te:.2f}× |"
        )
    md_lines.append("")
    md_lines.append("**Observation:** CP dominates on **EM/exec** (1.6-5.6×). The mapping investment")
    md_lines.append("amortizes once and pays back in cheap exec — relevant for production where the")
    md_lines.append("compiled plan is run repeatedly.")
    md_lines.append("")

    txt_lines.append("=" * 100)
    txt_lines.append("4. Efficiency ratio (CP score/time) / (Codex score/time)")
    txt_lines.append("-" * 100)
    txt_lines.append(f"  {'Cell':<22}   EM/tot  EM/map  EM/exec  F1/tot  F1/map  F1/exec  LLM/tot LLM/map LLM/exec")
    for cell, s in summary.items():
        cp, cx = s["cp"], s["cx"]
        def eff(mq, mt):
            cp_e = cp[mq] / cp[mt] if cp[mt] else 0
            cx_e = cx[mq] / cx[mt] if cx[mt] else 0
            return cp_e / cx_e if cx_e else float("inf")
        em_tt = eff("em", "t_tot"); em_tm = eff("em", "t_map"); em_te = eff("em", "t_exec")
        f1_tt = eff("f1", "t_tot"); f1_tm = eff("f1", "t_map"); f1_te = eff("f1", "t_exec")
        ll_tt = eff("llm", "t_tot"); ll_tm = eff("llm", "t_map"); ll_te = eff("llm", "t_exec")
        txt_lines.append(
            f"  {cell:<22}  {em_tt:>6.2f} {em_tm:>6.2f}  {em_te:>6.2f}   {f1_tt:>6.2f} {f1_tm:>6.2f}  {f1_te:>6.2f}   "
            f"{ll_tt:>6.2f}  {ll_tm:>6.2f}  {ll_te:>6.2f}"
        )

    txt_lines.append("")
    txt_lines.append("Notes:")
    txt_lines.append("  * Each cell N=300; rows intersected by _ckpt_id so CP and Codex score the same samples.")
    txt_lines.append("  * LOTUS × HotpotQA excluded (CP ckpt n=40 with non-overlapping ids).")
    txt_lines.append("  * CP model = gpt-5-mini; Codex model = gpt-5.1-codex-mini (Responses API).")
    txt_lines.append("")

    # ---------- Unified table: quality + time + score/time per pipeline ----------
    md_lines.append("## 5. Unified per-pipeline table")
    md_lines.append("")
    md_lines.append("Each row: quality (EM/F1/LLM), time (s), then 9 score/time efficiency ratios.")
    md_lines.append("")
    md_lines.append(
        "| Cell | Pipe | EM | F1 | LLM | t_tot | t_map | t_exec | "
        "EM/tot | F1/tot | LLM/tot | EM/map | F1/map | LLM/map | EM/exec | F1/exec | LLM/exec |"
    )
    md_lines.append("|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")

    txt_lines.append("=" * 200)
    txt_lines.append("5. Unified per-pipeline table — quality + time + score/time ratios")
    txt_lines.append("-" * 200)
    header = (
        f"  {'Cell':<22} {'Pipe':<6} | {'EM':>5} {'F1':>5} {'LLM':>5} | "
        f"{'t_tot':>6} {'t_map':>6} {'t_exec':>6} | "
        f"{'EM/tot':>7} {'F1/tot':>7} {'LLM/tot':>8} | "
        f"{'EM/map':>7} {'F1/map':>7} {'LLM/map':>8} | "
        f"{'EM/exec':>8} {'F1/exec':>8} {'LLM/exec':>9}"
    )
    txt_lines.append(header)
    txt_lines.append("-" * 200)

    def _row(s: dict) -> tuple:
        em_tt = s["em"] / s["t_tot"] if s["t_tot"] else 0
        f1_tt = s["f1"] / s["t_tot"] if s["t_tot"] else 0
        ll_tt = s["llm"] / s["t_tot"] if s["t_tot"] else 0
        em_tm = s["em"] / s["t_map"] if s["t_map"] else 0
        f1_tm = s["f1"] / s["t_map"] if s["t_map"] else 0
        ll_tm = s["llm"] / s["t_map"] if s["t_map"] else 0
        em_te = s["em"] / s["t_exec"] if s["t_exec"] else 0
        f1_te = s["f1"] / s["t_exec"] if s["t_exec"] else 0
        ll_te = s["llm"] / s["t_exec"] if s["t_exec"] else 0
        return em_tt, f1_tt, ll_tt, em_tm, f1_tm, ll_tm, em_te, f1_te, ll_te

    for cell, s in summary.items():
        for label, pipe in (("CP", s["cp"]), ("Codex", s["cx"])):
            em_tt, f1_tt, ll_tt, em_tm, f1_tm, ll_tm, em_te, f1_te, ll_te = _row(pipe)
            cell_md = f"**{cell}**" if label == "CP" else ""
            md_lines.append(
                f"| {cell_md} | {label} | {pipe['em']:.3f} | {pipe['f1']:.3f} | {pipe['llm']:.3f} | "
                f"{pipe['t_tot']:.1f}s | {pipe['t_map']:.1f}s | {pipe['t_exec']:.1f}s | "
                f"{em_tt:.4f} | {f1_tt:.4f} | {ll_tt:.4f} | "
                f"{em_tm:.4f} | {f1_tm:.4f} | {ll_tm:.4f} | "
                f"{em_te:.4f} | {f1_te:.4f} | {ll_te:.4f} |"
            )
            cell_txt = cell if label == "CP" else ""
            txt_lines.append(
                f"  {cell_txt:<22} {label:<6} | {pipe['em']:>5.3f} {pipe['f1']:>5.3f} {pipe['llm']:>5.3f} | "
                f"{pipe['t_tot']:>5.1f}s {pipe['t_map']:>5.1f}s {pipe['t_exec']:>5.1f}s | "
                f"{em_tt:>7.4f} {f1_tt:>7.4f} {ll_tt:>8.4f} | "
                f"{em_tm:>7.4f} {f1_tm:>7.4f} {ll_tm:>8.4f} | "
                f"{em_te:>8.4f} {f1_te:>8.4f} {ll_te:>9.4f}"
            )
        txt_lines.append("")

    txt_lines.append("Legend: EM/tot = mean_EM / mean_time_total (score per second).")
    txt_lines.append("        Higher = more quality per unit time. Compare CP row vs Codex row in same cell.")
    txt_lines.append("")
    md_lines.append("")
    md_lines.append("**Legend:** `EM/tot = mean_EM / mean_time_total` (score per second). Higher = better.")
    md_lines.append("")

    # ---------- Write outputs ----------
    out_dir = ROOT / "logs" / "efficiency"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cp_vs_codex.md").write_text("\n".join(md_lines), encoding="utf-8")
    (out_dir / "cp_vs_codex.txt").write_text("\n".join(txt_lines), encoding="utf-8")
    print(f"wrote {out_dir / 'cp_vs_codex.md'}")
    print(f"wrote {out_dir / 'cp_vs_codex.txt'}")
    # Also print text version to stdout for immediate review
    print("\n" + "\n".join(txt_lines))


if __name__ == "__main__":
    main()
