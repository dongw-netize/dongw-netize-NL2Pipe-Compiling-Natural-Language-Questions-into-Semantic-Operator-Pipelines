"""
make_pareto_figure.py — Quality-vs-Time Pareto scatter for the paper.

For each of the 5 benchmarks, plots one subpanel containing
5 pipelines x 3 backends = 15 points (x = mean t_total per question
in seconds, y = mean F1 in [0,100]). Pareto-optimal points (high F1
AND low t_total) are connected by a dashed staircase line.

Outputs:
    figures/pareto_efficiency.pdf
    figures/pareto_efficiency.png  (for preview)

Run:
    .venv312/Scripts/python.exe make_pareto_figure.py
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

PIPES = ["naive", "hardcoded", "compiled", "codetree", "codex"]
ALIASES = {"naive": "n", "hardcoded": "h", "compiled": "c", "codetree": "ct", "codex": "cx"}
LABELS = {
    "naive": "Naive",
    "hardcoded": "Hardcoded",
    "codetree": "CodeTree",
    "codex": "Codex",
    "compiled": r"NL2Pipe (ours)",
}
COLORS = {
    "naive":     "#9467bd",
    "hardcoded": "#1f77b4",
    "codetree":  "#ff7f0e",
    "codex":     "#2ca02c",
    "compiled":  "#d62728",
}
MARKERS = {"PZ": "o", "LOTUS": "s", "Nirvana": "^"}


def get(rec: dict, prefix: str, p: str):
    return rec.get(f"{prefix}_{p}", rec.get(f"{prefix}_{ALIASES[p]}", 0)) or 0


def load_means(path: Path, chosen_ids: set[str]) -> dict[str, dict[str, float]]:
    """Return {pipeline: {em, f1, llm, cost, t_total}} for the given backend
    file, restricted to chosen_ids. Quality metrics include all rows
    (failures count as 0); cost/time average only over rows where the
    pipeline actually ran (t_total > 0)."""
    out = {p: {"em": [], "f1": [], "llm": [], "cost": [], "t_total": []}
           for p in PIPES}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if str(r.get("_ckpt_id")) not in chosen_ids:
                continue
            for p in PIPES:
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


def pareto_front(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return Pareto-optimal points for (minimize x, maximize y).

    A point is Pareto-optimal if no other point has both lower x and
    higher y (with at least one strict). Returns front sorted by x.
    """
    pts = sorted(set(points))  # by x ascending
    front: list[tuple[float, float]] = []
    best_y = -float("inf")
    for x, y in pts:
        if y > best_y:
            front.append((x, y))
            best_y = y
    return front


def main() -> None:
    chosen = json.loads(IDS_PATH.read_text(encoding="utf-8"))

    # data[ds][backend][pipeline] = full means dict (em, f1, llm, cost, t_total)
    data: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for ds, backends in DATASETS.items():
        ids = set(map(str, chosen[ds]))
        data[ds] = {}
        for label, path in backends:
            means = load_means(ROOT / path, ids)
            data[ds][label] = means

    # Default: F1 as y-axis (kept for backward compat)
    metric_y = "f1"
    metric_label_map = {
        "em":  ("EM (%)",        "em"),
        "f1":  ("F1 (%)",        "f1"),
        "llm": ("LLM-judge (%)", "llm"),
    }

    # One figure per backend; each figure has 5 panels (one per dataset)
    backend_order = ["PZ", "LOTUS", "Nirvana"]
    backend_pretty = {"PZ": "Palimpzest", "LOTUS": "LOTUS", "Nirvana": "Nirvana"}
    file_slug = {"PZ": "pz", "LOTUS": "lotus", "Nirvana": "nirvana"}

    dataset_order = list(DATASETS.keys())  # MMQA, HybridQA, HotpotQA, ManyModalQA, TAT-QA

    def _draw_panel(ax, backend: str, metric: str,
                    show_ylabel: bool = True) -> None:
        """Draw cost-vs-{metric} line plot for one backend onto `ax`."""
        ylabel, metric_key = metric_label_map[metric]
        all_pts: list[tuple[float, float]] = []
        for p in PIPES:
            xs, ys = [], []
            for ds in dataset_order:
                m = data[ds].get(backend, {}).get(p, {})
                cost = m.get("cost", 0)
                yval = m.get(metric_key, 0)
                if cost > 0:
                    xs.append(cost)
                    ys.append(yval)
                    all_pts.append((cost, yval))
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
        # Pareto front (minimize cost, maximize y): staircase line
        front = pareto_front(all_pts)
        if len(front) >= 2:
            fx, fy = zip(*front)
            ax.step(
                fx, fy,
                where="post",
                color="black",
                linestyle="--",
                linewidth=1.6,
                alpha=0.65,
                zorder=4,
                label="Pareto front",
            )
        ax.set_xlabel("Mapping cost (USD per question)", fontsize=10)
        if show_ylabel:
            ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(f"{backend_pretty[backend]}",
                     fontsize=11, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.tick_params(labelsize=8)

    # --- combined: 1 row x 3 panels, F1 on y-axis ---
    fig_all, axes_all = plt.subplots(1, 3, figsize=(13.5, 3.6),
                                      sharey=False)
    for ax, backend in zip(axes_all, backend_order):
        _draw_panel(ax, backend, metric="f1",
                    show_ylabel=(backend == backend_order[0]))
    handles, labels = axes_all[0].get_legend_handles_labels()
    fig_all.legend(handles, labels,
                   loc="lower center",
                   ncol=len(PIPES),
                   bbox_to_anchor=(0.5, -0.05),
                   fontsize=9,
                   frameon=False)
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    out_pdf = OUT_DIR / "pareto_efficiency_combined.pdf"
    out_png = OUT_DIR / "pareto_efficiency_combined.png"
    fig_all.savefig(out_pdf, bbox_inches="tight")
    fig_all.savefig(out_png, bbox_inches="tight", dpi=200)
    plt.close(fig_all)
    print(f"wrote {out_pdf}")
    print(f"wrote {out_png}")

    # --- individual figures (F1 only, kept for backward compat) ---
    for backend in backend_order:
        fig, ax = plt.subplots(figsize=(7.0, 4.2))
        _draw_panel(ax, backend, metric="f1", show_ylabel=True)
        ax.legend(loc="best", fontsize=9, frameon=True, framealpha=0.85)
        plt.tight_layout()
        slug = file_slug[backend]
        out_pdf = OUT_DIR / f"pareto_efficiency_{slug}.pdf"
        out_png = OUT_DIR / f"pareto_efficiency_{slug}.png"
        fig.savefig(out_pdf, bbox_inches="tight")
        fig.savefig(out_png, bbox_inches="tight", dpi=200)
        plt.close(fig)
        print(f"wrote {out_pdf}")
        print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
