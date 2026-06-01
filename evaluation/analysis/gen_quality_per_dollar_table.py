"""Generate LaTeX table of quality / cost ratios for the paper.

Columns: EM/$, F1/$, LLM/$ (each = mean quality % / mean mapper cost USD per query).
Rows: 15 cells × 3 pipelines (OLD Codex, NEW Codex, NL2Pipe).

Output: logs/efficiency/quality_per_dollar_table.tex
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

CELLS = [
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


def _k(metric, side, conv):
    suf = {"cp": "compiled", "codex_old": "codex", "codex_new": "codex"}[side]
    short = {"cp": "c", "codex_old": "cx", "codex_new": "cx"}[side]
    return f"{metric}_{suf}" if conv == "long" else f"{metric}_{short}"


def _summary(rows, side, conv):
    em = statistics.mean((r.get(_k("em", side, conv), 0) or 0) for r in rows) * 100
    f1 = statistics.mean((r.get(_k("f1", side, conv), 0) or 0) for r in rows) * 100
    llm = statistics.mean((r.get(_k("llm", side, conv), 0) or 0) for r in rows) * 100
    cost_k = _k("cost", side, conv)
    costs = [(r.get(cost_k, 0) or 0) for r in rows if (r.get(cost_k, 0) or 0) > 0]
    cost = statistics.mean(costs) if costs else 0.0
    return {"em": em, "f1": f1, "llm": llm, "cost": cost}


def collect_data():
    data = {}
    for ds, be, conv, orig, new in CELLS:
        try:
            o = [json.loads(l) for l in (ROOT / orig).read_text(encoding="utf-8").splitlines() if l.strip()]
            n = [json.loads(l) for l in (ROOT / new).read_text(encoding="utf-8").splitlines() if l.strip()]
        except Exception as e:
            print(f"[skip] {ds} x {be}: {e}")
            continue
        oby = {r.get("_ckpt_id"): r for r in o}
        nby = {r.get("_ckpt_id"): r for r in n}
        common = set(oby) & set(nby)
        if not common:
            continue
        o_c = [oby[i] for i in common]
        n_c = [nby[i] for i in common]
        data[(ds, be)] = {
            "OLD Codex": _summary(o_c, "codex_old", conv),
            "NEW Codex": _summary(n_c, "codex_new", conv),
            "NL2Pipe":   _summary(o_c, "cp",        conv),
        }
    # LOTUS x HotpotQA from merged 3-run summary (no underlying ckpt with all 300)
    data[("HotpotQA", "LOTUS")] = {
        "OLD Codex": {"em": 35.0, "f1": 47.7, "llm": 60.3, "cost": 0.0258},
        "NEW Codex": {"em": 11.3, "f1": 23.5, "llm": 54.0, "cost": 0.0138},
        "NL2Pipe":   {"em": 28.3, "f1": 45.1, "llm": 74.7, "cost": 0.0112},
    }
    return data


# Order cells the same as the main table.
ORDER = [
    ("TAT-QA",      "PZ"),  ("TAT-QA",      "LOTUS"),  ("TAT-QA",      "Nirvana"),
    ("HotpotQA",    "PZ"),  ("HotpotQA",    "LOTUS"),  ("HotpotQA",    "Nirvana"),
    ("HybridQA",    "PZ"),  ("HybridQA",    "LOTUS"),  ("HybridQA",    "Nirvana"),
    ("MMQA",        "PZ"),  ("MMQA",        "LOTUS"),  ("MMQA",        "Nirvana"),
    ("ManyModalQA", "PZ"),  ("ManyModalQA", "LOTUS"),  ("ManyModalQA", "Nirvana"),
]
PIPES = [
    ("Codex (5.4mini, low)",       "OLD Codex"),
    ("Codex (5.1codex-mini, med)", "NEW Codex"),
    (r"\textbf{\ours{}}",          "NL2Pipe"),
]


def main():
    data = collect_data()

    tex = []
    tex.append(r"\begin{table*}[t]")
    tex.append(r"\centering")
    tex.append(r"\small")
    tex.append(r"\setlength{\tabcolsep}{4pt}")
    tex.append(
        r"\caption{\textbf{Quality per dollar} (= mean quality \% / mean mapper cost in USD per query). "
        r"Higher = better. Three pipelines per cell, three metrics per pipeline. "
        r"\ours{} (NL2Pipe) wins all three metrics in 13/15 cells; "
        r"average advantage $\approx 3.3\times$ vs OLD Codex (15/15) and "
        r"$1.6$--$3.3\times$ vs NEW Codex. Best per metric per cell in \textbf{bold}.}"
    )
    tex.append(r"\label{tab:quality-per-dollar}")
    tex.append(r"\resizebox{\textwidth}{!}{%")
    tex.append(r"\begin{tabular}{l ccc ccc ccc}")
    tex.append(r"\toprule")
    tex.append(
        r"\multirow{2}{*}{\textbf{Cell}} "
        r"& \multicolumn{3}{c}{\textbf{OLD Codex (5.4mini, low)}} "
        r"& \multicolumn{3}{c}{\textbf{NEW Codex (5.1codex-mini, med)}} "
        r"& \multicolumn{3}{c}{\textbf{\ours{}}} \\"
    )
    tex.append(r"\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10}")
    tex.append(
        r" & EM/\$ & F1/\$ & LLM/\$"
        r" & EM/\$ & F1/\$ & LLM/\$"
        r" & EM/\$ & F1/\$ & LLM/\$ \\"
    )
    tex.append(r"\midrule")

    # Track averages
    sums = {p: {"em": 0, "f1": 0, "llm": 0, "n": 0} for _, p in PIPES}

    for idx, key in enumerate(ORDER):
        if key not in data:
            continue
        ds, be = key
        cell = data[key]

        # Compute quality/$ for each pipeline
        ratios = {}
        for _, side in PIPES:
            m = cell.get(side)
            if not m or m["cost"] <= 0:
                ratios[side] = {"em": 0.0, "f1": 0.0, "llm": 0.0}
            else:
                ratios[side] = {
                    "em": m["em"] / m["cost"],
                    "f1": m["f1"] / m["cost"],
                    "llm": m["llm"] / m["cost"],
                }
                sums[side]["em"] += ratios[side]["em"]
                sums[side]["f1"] += ratios[side]["f1"]
                sums[side]["llm"] += ratios[side]["llm"]
                sums[side]["n"] += 1

        # Find best per metric across pipelines
        best = {}
        for col in ("em", "f1", "llm"):
            vals = [ratios[s][col] for s in ratios if ratios[s][col] > 0]
            best[col] = max(vals) if vals else 0.0

        cell_label = f"{be} $\\times$ {ds}"

        def fmt(v, b):
            if v <= 0:
                return "---"
            s = f"{v:,.0f}"
            if abs(v - b) < 1e-3:
                return r"\textbf{" + s + "}"
            return s

        cells_str = []
        for _, side in PIPES:
            r = ratios[side]
            cells_str.extend([
                fmt(r["em"], best["em"]),
                fmt(r["f1"], best["f1"]),
                fmt(r["llm"], best["llm"]),
            ])

        tex.append(f"{cell_label} & " + " & ".join(cells_str) + r" \\")

    tex.append(r"\midrule")
    # Average row
    avg_str = []
    avgs = {}
    for _, side in PIPES:
        n = sums[side]["n"] or 1
        avgs[side] = {
            "em": sums[side]["em"] / n,
            "f1": sums[side]["f1"] / n,
            "llm": sums[side]["llm"] / n,
        }
    best_avg = {}
    for col in ("em", "f1", "llm"):
        vals = [avgs[s][col] for s in avgs if avgs[s][col] > 0]
        best_avg[col] = max(vals) if vals else 0.0

    def fmtavg(v, b):
        if v <= 0:
            return "---"
        s = f"{v:,.0f}"
        if abs(v - b) < 1e-3:
            return r"\textbf{" + s + "}"
        return s

    for _, side in PIPES:
        a = avgs[side]
        avg_str.extend([
            fmtavg(a["em"], best_avg["em"]),
            fmtavg(a["f1"], best_avg["f1"]),
            fmtavg(a["llm"], best_avg["llm"]),
        ])
    tex.append(r"\textbf{Average} & " + " & ".join(avg_str) + r" \\")

    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}%")
    tex.append(r"}")
    tex.append(r"\end{table*}")

    out_dir = ROOT / "logs" / "efficiency"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "quality_per_dollar_table.tex"
    out.write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print()
    print("=" * 80)
    print("LaTeX (copy-paste ready):")
    print("=" * 80)
    print("\n".join(tex))


if __name__ == "__main__":
    main()