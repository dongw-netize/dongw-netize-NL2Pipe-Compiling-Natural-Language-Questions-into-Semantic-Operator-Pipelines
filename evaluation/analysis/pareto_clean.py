"""Cleaner Pareto plot: NL2Pipe vs OLD Codex vs NEW Codex.

Single-panel design (less visual clutter):
  - 3 colors for 3 pipelines (no backend marker variation)
  - Faint per-cell scatter dots (alpha=0.3)
  - Big STARS at each pipeline's mean position
  - Single Pareto front across all points
  - Annotations for the means

Output: figures/pareto_clean_{em,f1,llm}.{pdf,png}
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(exist_ok=True)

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
        except Exception:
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
    # Manual LOTUS x HotpotQA from merged 3-run summary
    data[("HotpotQA", "LOTUS")] = {
        "OLD Codex": {"em": 35.0, "f1": 47.7, "llm": 60.3, "cost": 0.0258},
        "NEW Codex": {"em": 11.3, "f1": 23.5, "llm": 54.0, "cost": 0.0138},
        "NL2Pipe":   {"em": 28.3, "f1": 45.1, "llm": 74.7, "cost": 0.0112},
    }
    return data


def pareto_front(points):
    """points: list of (x, y). Return Pareto-optimal (min x, max y)."""
    pts = sorted(set(points), key=lambda p: (p[0], -p[1]))
    front = []
    best_y = -float("inf")
    for x, y in pts:
        if y > best_y:
            front.append((x, y))
            best_y = y
    return front


def plot_clean(data, metric_key="llm", metric_name="LLM-judge"):
    """Single-panel, 3-color, no shape variation. Big mean stars + Pareto."""
    fig, ax = plt.subplots(figsize=(7, 5))

    colors = {
        "NL2Pipe":   "#d62728",  # red
        "OLD Codex": "#1f77b4",  # blue
        "NEW Codex": "#2ca02c",  # green
    }
    pipes = ["OLD Codex", "NEW Codex", "NL2Pipe"]

    # Faint per-cell scatter
    pts_by_pipe = {p: [] for p in pipes}
    all_pts = []
    for (ds, be), cell in data.items():
        for p in pipes:
            m = cell.get(p)
            if not m or m["cost"] <= 0:
                continue
            cost = m["cost"]
            qual = m[metric_key]
            ax.scatter(cost, qual, c=colors[p], s=40, alpha=0.35,
                       edgecolors="none")
            pts_by_pipe[p].append((cost, qual))
            all_pts.append((cost, qual))

    # Big stars at each pipeline's mean
    for p in pipes:
        pts = pts_by_pipe[p]
        if not pts:
            continue
        mx = statistics.mean(x for x, y in pts)
        my = statistics.mean(y for x, y in pts)
        ax.scatter(mx, my, c=colors[p], s=400, marker="*",
                   edgecolors="black", linewidths=1.5, zorder=10,
                   label=f"{p} (mean)")
        # Small text annotation next to each star
        offset_x = 0.0005
        offset_y = -2.5 if p == "OLD Codex" else (2.5 if p == "NL2Pipe" else 0)
        ax.annotate(
            f"{p}\n(${mx:.4f}, {my:.0f}%)",
            xy=(mx, my), xytext=(mx + offset_x, my + offset_y),
            fontsize=9, fontweight="bold", color=colors[p],
            ha="left", va="center"
        )

    # Pareto front across all points (min cost, max quality)
    front = pareto_front(all_pts)
    if len(front) >= 2:
        fx, fy = zip(*front)
        ax.step(fx, fy, where="post", color="black", linestyle="--",
                linewidth=1.5, alpha=0.5, label="Pareto front", zorder=3)

    ax.set_xlabel("Mapper cost (USD per query)", fontsize=12)
    ax.set_ylabel(f"{metric_name} (%)", fontsize=12)
    ax.set_title(f"Quality vs Cost: {metric_name}", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", fontsize=10, framealpha=0.9)

    plt.tight_layout()
    out_pdf = OUT_DIR / f"pareto_clean_{metric_key}.pdf"
    out_png = OUT_DIR / f"pareto_clean_{metric_key}.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"  wrote {out_pdf}")
    print(f"  wrote {out_png}")


def main():
    data = collect_data()
    print(f"Collected {len(data)} cells.")
    for mk, mn in [("llm", "LLM-judge"), ("f1", "F1"), ("em", "Exact Match")]:
        plot_clean(data, metric_key=mk, metric_name=mn)


if __name__ == "__main__":
    main()