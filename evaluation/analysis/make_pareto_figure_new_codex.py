"""Regenerate the 3-backend Pareto figure with NEW Codex data.

Same structure as make_pareto_figure.py except:
  - Naive/Hardcoded/CodeTree/NL2Pipe: loaded from original ckpts (unchanged)
  - Codex: loaded from logs/codex_medium/<bench>_checkpoint_gpt-5-mini__codex_medium.jsonl
           (NEW Codex = gpt-5.1-codex-mini, effort=medium, Responses API)

Output:
    figures/pareto_efficiency_combined_new_codex.{pdf,png}
    figures/pareto_efficiency_{pz,lotus,nirvana}_new_codex.{pdf,png}
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
IDS_PATH = ROOT / "logs" / "efficiency" / "stratified60_ids.json"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(exist_ok=True)

# Original ckpts (Naive / HC / CT / NL2Pipe)
DATASETS: dict[str, list[tuple[str, str]]] = {
    "MMQA": [
        ("PZ",      "logs/gpt-5-mini/MMQA/abacus_mmqa_checkpoint_gpt-5-mini__strat60.jsonl"),
        ("LOTUS",   "logs/gpt-5-mini/MMQA/lotus_mmqa_checkpoint_gpt-5-mini.jsonl"),
        ("Nirvana", "logs/gpt-5-mini/MMQA/nirvana_mmqa_checkpoint_gpt-5-mini.jsonl"),
    ],
    "HybridQA": [
        ("PZ",      "logs/gpt-5-mini/HybridQA/hybridqa_checkpoint_gpt-5-mini__strat60.jsonl"),
        ("LOTUS",   "logs/gpt-5-mini/HybridQA/lotus_hybridqa_checkpoint_gpt-5-mini.jsonl"),
        ("Nirvana", "logs/gpt-5-mini/HybridQA/nirvana_hybridqa_checkpoint_gpt-5-mini.jsonl"),
    ],
    "HotpotQA": [
        ("PZ",      "logs/gpt-5-mini/HotpotQA/hotpotqa_checkpoint_gpt-5-mini.jsonl"),
        ("LOTUS",   "logs/gpt-5-mini/HotpotQA/lotus_hotpotqa_checkpoint_gpt-5-mini__strat60.jsonl"),
        ("Nirvana", "logs/gpt-5-mini/HotpotQA/nirvana_hotpotqa_checkpoint_gpt-5-mini.jsonl"),
    ],
    "ManyModalQA": [
        ("PZ",      "logs/gpt-5-mini/ManyModalQA/manymodal_checkpoint_gpt-5-mini__strat60.jsonl"),
        ("LOTUS",   "logs/gpt-5-mini/ManyModalQA/lotus_manymodal_checkpoint_gpt-5-mini.jsonl"),
        ("Nirvana", "logs/gpt-5-mini/ManyModalQA/nirvana_manymodal_checkpoint_gpt-5-mini.jsonl"),
    ],
    "TAT-QA": [
        ("PZ",      "logs/gpt-5-mini/TAT-QA/tatqa_checkpoint_gpt-5-mini.jsonl"),
        ("LOTUS",   "logs/gpt-5-mini/TAT-QA/lotus_tatqa_checkpoint_gpt-5-mini.jsonl"),
        ("Nirvana", "logs/gpt-5-mini/TAT-QA/nirvana_tatqa_checkpoint_gpt-5-mini.jsonl"),
    ],
}

# NEW Codex ckpts (only the codex column matters; other fields ignored)
DATASETS_CODEX_NEW: dict[str, list[tuple[str, str]]] = {
    "MMQA": [
        ("PZ",      "logs/codex_medium/abacus_mmqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("LOTUS",   "logs/codex_medium/lotus_mmqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("Nirvana", "logs/codex_medium/nirvana_mmqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ],
    "HybridQA": [
        ("PZ",      "logs/codex_medium/hybridqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("LOTUS",   "logs/codex_medium/lotus_hybridqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("Nirvana", "logs/codex_medium/nirvana_hybridqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ],
    "HotpotQA": [
        ("PZ",      "logs/codex_medium/hotpotqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("LOTUS",   "logs/codex_medium/lotus_hotpotqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("Nirvana", "logs/codex_medium/nirvana_hotpotqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ],
    "ManyModalQA": [
        ("PZ",      "logs/codex_medium/manymodal_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("LOTUS",   "logs/codex_medium/lotus_manymodal_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("Nirvana", "logs/codex_medium/nirvana_manymodal_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ],
    "TAT-QA": [
        ("PZ",      "logs/codex_medium/tatqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("LOTUS",   "logs/codex_medium/lotus_tatqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
        ("Nirvana", "logs/codex_medium/nirvana_tatqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ],
}

# Hardcoded removed; Codex (agent) added (from logs/codex_official_export).
PIPES = ["naive", "codetree", "codex", "codex_agent", "compiled"]
ALIASES = {"naive": "n", "compiled": "c", "codetree": "ct", "codex": "cx",
           "codex_agent": "codex_official"}
LABELS = {
    "naive": "Naive",
    "codetree": "CodeTree",
    "codex": "Codex (model)",
    "codex_agent": "Codex (agent)",
    "compiled": r"NL2Pipe (ours)",
}
COLORS = {
    "naive":       "#9467bd",
    "codetree":    "#ff7f0e",
    "codex":       "#2ca02c",
    "codex_agent": "#8c564b",
    "compiled":    "#d62728",
}

# Codex (agent) export ckpts — only the 6 evaluated (backend,dataset) cells.
_EXP = "logs/codex_official_export"
DATASETS_CODEX_AGENT: dict[str, dict[str, str]] = {
    "MMQA":        {"PZ":      f"{_EXP}/abacus_mmqa_checkpoint_gpt-5-mini__codex_official_triple.jsonl",
                    "Nirvana": f"{_EXP}/nirvana_mmqa_checkpoint_gpt-5-mini__codex_official_triple.jsonl"},
    "HybridQA":    {"PZ":      f"{_EXP}/hybridqa_checkpoint_gpt-5-mini__codex_official_triple.jsonl"},
    "HotpotQA":    {"Nirvana": f"{_EXP}/nirvana_hotpotqa_checkpoint_gpt-5-mini__codex_official_triple.jsonl"},
    "ManyModalQA": {"LOTUS":   f"{_EXP}/lotus_manymodal_checkpoint_gpt-5-mini__codex_official_triple.jsonl"},
    "TAT-QA":      {"LOTUS":   f"{_EXP}/lotus_tatqa_checkpoint_gpt-5-mini__codex_official_triple.jsonl"},
}


def get(rec: dict, prefix: str, p: str):
    return rec.get(f"{prefix}_{p}", rec.get(f"{prefix}_{ALIASES[p]}", 0)) or 0


def load_means(path_orig: Path, path_codex_new: Path, chosen_ids: set[str],
               path_codex_agent: Path | None = None) -> dict[str, dict[str, float]]:
    """Load Naive/HC/CT/NL2Pipe from path_orig, Codex from path_codex_new.

    Restrict to chosen_ids (when available). Quality includes all rows;
    cost averages only over rows where t_total > 0.
    """
    out = {p: {"em": [], "f1": [], "llm": [], "cost": [], "t_total": []}
           for p in PIPES}

    # Non-Codex pipelines from original ckpt
    if path_orig.exists():
        with path_orig.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if chosen_ids and str(r.get("_ckpt_id")) not in chosen_ids:
                    continue
                for p in PIPES:
                    if p == "codex":
                        continue  # codex comes from the codex_medium file
                    em = float(get(r, "em", p) or 0) * 100
                    f1 = float(get(r, "f1", p) or 0) * 100
                    llm = float(get(r, "llm", p) or 0) * 100
                    t = float(get(r, "time_total", p) or 0)
                    cost = float(get(r, "cost", p) or 0)
                    out[p]["em"].append(em)
                    out[p]["f1"].append(f1)
                    out[p]["llm"].append(llm)
                    if t > 0:
                        out[p]["t_total"].append(t)
                        out[p]["cost"].append(cost)

    # Codex from codex_medium ckpt
    if path_codex_new.exists():
        with path_codex_new.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if chosen_ids and str(r.get("_ckpt_id")) not in chosen_ids:
                    continue
                em = float(get(r, "em", "codex") or 0) * 100
                f1 = float(get(r, "f1", "codex") or 0) * 100
                llm = float(get(r, "llm", "codex") or 0) * 100
                t = float(get(r, "time_total", "codex") or 0)
                cost = float(get(r, "cost", "codex") or 0)
                out["codex"]["em"].append(em)
                out["codex"]["f1"].append(f1)
                out["codex"]["llm"].append(llm)
                if t > 0 or cost > 0:
                    out["codex"]["t_total"].append(t)
                    out["codex"]["cost"].append(cost)

    # Codex (agent) from the export triple ckpt (its own 100-id eval set;
    # suffix _codex_official). Not id-filtered: matches the reported table.
    if path_codex_agent is not None and path_codex_agent.exists():
        with path_codex_agent.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                em = float(get(r, "em", "codex_agent") or 0) * 100
                f1 = float(get(r, "f1", "codex_agent") or 0) * 100
                llm = float(get(r, "llm", "codex_agent") or 0) * 100
                t = float(get(r, "time_total", "codex_agent") or 0)
                cost = float(get(r, "cost", "codex_agent") or 0)
                out["codex_agent"]["em"].append(em)
                out["codex_agent"]["f1"].append(f1)
                out["codex_agent"]["llm"].append(llm)
                if cost > 0:
                    out["codex_agent"]["t_total"].append(t)
                    out["codex_agent"]["cost"].append(cost)

    return {
        p: {
            "em":      statistics.mean(d["em"])      if d["em"]      else 0.0,
            "f1":      statistics.mean(d["f1"])      if d["f1"]      else 0.0,
            "llm":     statistics.mean(d["llm"])     if d["llm"]     else 0.0,
            "cost":    statistics.mean(d["cost"])    if d["cost"]    else 0.0,
            "t_total": statistics.mean(d["t_total"]) if d["t_total"] else 0.0,
        }
        for p, d in out.items()
    }


def main():
    chosen = json.loads(IDS_PATH.read_text(encoding="utf-8"))

    # data[ds][backend][pipeline] = means dict
    data: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for ds, backends in DATASETS.items():
        ids = set(map(str, chosen[ds]))
        codex_paths = {be: p for be, p in DATASETS_CODEX_NEW[ds]}
        agent_paths = DATASETS_CODEX_AGENT.get(ds, {})
        data[ds] = {}
        for label, path in backends:
            codex_path = ROOT / codex_paths[label]
            ap = agent_paths.get(label)
            agent_path = (ROOT / ap) if ap else None
            means = load_means(ROOT / path, codex_path, ids, agent_path)
            data[ds][label] = means

    metric_y = "f1"
    metric_label = "F1 (%)"
    backend_order = ["PZ", "LOTUS", "Nirvana"]
    backend_pretty = {"PZ": "Palimpzest", "LOTUS": "LOTUS", "Nirvana": "Nirvana"}
    file_slug = {"PZ": "pz", "LOTUS": "lotus", "Nirvana": "nirvana"}
    dataset_order = list(DATASETS.keys())

    def _draw_panel(ax, backend: str, show_ylabel: bool = True) -> None:
        for p in PIPES:
            xs, ys = [], []
            for ds in dataset_order:
                m = data[ds].get(backend, {}).get(p, {})
                cost = m.get("cost", 0)
                yval = m.get(metric_y, 0)
                if cost > 0:
                    xs.append(cost)
                    ys.append(yval)
            if not xs:
                continue
            order = sorted(range(len(xs)), key=lambda i: xs[i])
            xs_s = [xs[i] for i in order]
            ys_s = [ys[i] for i in order]
            ax.plot(
                xs_s, ys_s,
                color=COLORS[p],
                linewidth=1.4 if p == "compiled" else 1.2,
                alpha=0.9 if p == "compiled" else 0.7,
                marker="o",
                markersize=4.0 if p == "compiled" else 3.5,
                markeredgecolor="black",
                markeredgewidth=0.3,
                label=LABELS[p],
                zorder=3 if p == "compiled" else 2,
            )
        ax.set_xscale("log")  # agent cost (~$0.25) is ~10-50x others; log keeps all visible
        ax.set_xlabel("Mapping cost (USD per question, log scale)", fontsize=14)
        if show_ylabel:
            ax.set_ylabel(metric_label, fontsize=14)
        ax.set_title(f"{backend_pretty[backend]}",
                     fontsize=15, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.tick_params(labelsize=12)

    # Combined: 1 row x 3 panels
    fig_all, axes_all = plt.subplots(1, 3, figsize=(15.0, 4.2), sharey=False)
    for ax, backend in zip(axes_all, backend_order):
        _draw_panel(ax, backend, show_ylabel=(backend == backend_order[0]))
    handles, labels = axes_all[0].get_legend_handles_labels()
    fig_all.legend(handles, labels,
                   loc="lower center",
                   ncol=len(PIPES),
                   bbox_to_anchor=(0.5, -0.05),
                   fontsize=13,
                   frameon=False)
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    out_pdf = OUT_DIR / "pareto_efficiency_combined_new_codex.pdf"
    out_png = OUT_DIR / "pareto_efficiency_combined_new_codex.png"
    fig_all.savefig(out_pdf, bbox_inches="tight")
    fig_all.savefig(out_png, bbox_inches="tight", dpi=200)
    plt.close(fig_all)
    print(f"wrote {out_pdf}")
    print(f"wrote {out_png}")

    # Individual figures per backend
    for backend in backend_order:
        fig, ax = plt.subplots(figsize=(7.0, 4.2))
        _draw_panel(ax, backend, show_ylabel=True)
        ax.legend(loc="best", fontsize=12, frameon=True, framealpha=0.85)
        plt.tight_layout()
        slug = file_slug[backend]
        out_pdf = OUT_DIR / f"pareto_efficiency_{slug}_new_codex.pdf"
        out_png = OUT_DIR / f"pareto_efficiency_{slug}_new_codex.png"
        fig.savefig(out_pdf, bbox_inches="tight")
        fig.savefig(out_png, bbox_inches="tight", dpi=200)
        plt.close(fig)
        print(f"wrote {out_pdf}")
        print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
