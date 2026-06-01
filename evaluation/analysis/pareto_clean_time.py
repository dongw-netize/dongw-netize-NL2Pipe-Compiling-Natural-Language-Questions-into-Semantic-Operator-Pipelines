"""Time-vs-quality Pareto plot (companion to pareto_clean.py).

X = total time (sec per query), Y = quality (%).
Same clean style: 3 pipelines as 3 colors, faint per-cell dots, big star at means.

Note: 3 PZ ckpts (HybridQA, MMQA, ManyModalQA) lack per-pipeline time fields
in the original ckpt — those cells are skipped entirely (only included if all
three pipelines have time data, so no apples-to-oranges).

Output: figures/pareto_clean_texec_{em,f1,llm}.{pdf,png}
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
    # PZ HybridQA / MMQA / ManyModalQA omitted: original ckpts lack per-pipeline time
    ("LOTUS HybridQA", "LOTUS", "long",
        "logs/gpt-5-mini/HybridQA/lotus_hybridqa_checkpoint_gpt-5-mini.jsonl",
        "logs/codex_medium/lotus_hybridqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("HybridQA",    "Nirvana", "short",
        "logs/gpt-5-mini/HybridQA/nirvana_hybridqa_checkpoint_gpt-5-mini.jsonl",
        "logs/codex_medium/nirvana_hybridqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("MMQA",        "LOTUS",   "long",
        "logs/gpt-5-mini/MMQA/lotus_mmqa_checkpoint_gpt-5-mini.jsonl",
        "logs/codex_medium/lotus_mmqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
    ("MMQA",        "Nirvana", "long",
        "logs/gpt-5-mini/MMQA/nirvana_mmqa_checkpoint_gpt-5-mini.jsonl",
        "logs/codex_medium/nirvana_mmqa_checkpoint_gpt-5-mini__codex_medium.jsonl"),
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


def _summary_with_time(rows, side, conv):
    em = statistics.mean((r.get(_k("em", side, conv), 0) or 0) for r in rows) * 100
    f1 = statistics.mean((r.get(_k("f1", side, conv), 0) or 0) for r in rows) * 100
    llm = statistics.mean((r.get(_k("llm", side, conv), 0) or 0) for r in rows) * 100
    suffix = "compiled" if side == "cp" else "codex"
    t_tot_k = f"time_total_{suffix}"
    t_map_k = f"time_mapping_{suffix}"
    # exec time = total - mapping (per-row), then mean
    te = [
        max((r.get(t_tot_k, 0) or 0) - (r.get(t_map_k, 0) or 0), 0)
        for r in rows if (r.get(t_tot_k, 0) or 0) > 0
    ]
    t_exec = statistics.mean(te) if te else 0.0
    return {"em": em, "f1": f1, "llm": llm, "t_exec": t_exec}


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
        cell_data = {
            "OLD Codex": _summary_with_time(o_c, "codex_old", conv),
            "NEW Codex": _summary_with_time(n_c, "codex_new", conv),
            "NL2Pipe":   _summary_with_time(o_c, "cp",        conv),
        }
        # Skip cell entirely if any pipeline is missing time data
        if any(p["t_exec"] <= 0 for p in cell_data.values()):
            print(f"  [skip] {ds} x {be}: missing per-pipeline time field in original ckpt")
            continue
        data[(ds, be)] = cell_data
    return data


def pareto_front(points):
    """min x, max y -> Pareto-optimal."""
    pts = sorted(set(points), key=lambda p: (p[0], -p[1]))
    front = []
    best_y = -float("inf")
    for x, y in pts:
        if y > best_y:
            front.append((x, y))
            best_y = y
    return front


def plot_clean_time(data, metric_key="llm", metric_name="LLM-judge"):
    fig, ax = plt.subplots(figsize=(7, 5))

    colors = {
        "NL2Pipe":   "#d62728",
        "OLD Codex": "#1f77b4",
        "NEW Codex": "#2ca02c",
    }
    pipes = ["OLD Codex", "NEW Codex", "NL2Pipe"]

    pts_by_pipe = {p: [] for p in pipes}
    all_pts = []
    for (ds, be), cell in data.items():
        for p in pipes:
            m = cell[p]
            t = m["t_exec"]
            qual = m[metric_key]
            if t <= 0:
                continue
            ax.scatter(t, qual, c=colors[p], s=40, alpha=0.35, edgecolors="none")
            pts_by_pipe[p].append((t, qual))
            all_pts.append((t, qual))

    # Big star at each pipeline's mean
    for p in pipes:
        pts = pts_by_pipe[p]
        if not pts:
            continue
        mx = statistics.mean(x for x, y in pts)
        my = statistics.mean(y for x, y in pts)
        ax.scatter(mx, my, c=colors[p], s=400, marker="*",
                   edgecolors="black", linewidths=1.5, zorder=10,
                   label=f"{p} (mean)")
        # Smart label offset by pipeline (avoid overlap)
        if p == "NL2Pipe":
            offset_x, offset_y, ha, va = 0, 7, "center", "bottom"
        elif p == "OLD Codex":
            offset_x, offset_y, ha, va = -3, 5, "right", "bottom"
        else:  # NEW Codex
            offset_x, offset_y, ha, va = 3, -5, "left", "top"
        ax.annotate(
            f"{p}\n({mx:.0f}s, {my:.0f}%)",
            xy=(mx, my), xytext=(mx + offset_x, my + offset_y),
            fontsize=9, fontweight="bold", color=colors[p],
            ha=ha, va=va
        )

    # Pareto front
    front = pareto_front(all_pts)
    if len(front) >= 2:
        fx, fy = zip(*front)
        ax.step(fx, fy, where="post", color="black", linestyle="--",
                linewidth=1.5, alpha=0.5, label="Pareto front", zorder=3)

    ax.set_xlabel("Execution time (seconds per query, generated code runtime)", fontsize=12)
    ax.set_ylabel(f"{metric_name} (%)", fontsize=12)
    ax.set_title(f"Quality vs Exec Time: {metric_name}", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", fontsize=10, framealpha=0.9)

    plt.tight_layout()
    out_pdf = OUT_DIR / f"pareto_clean_texec_{metric_key}.pdf"
    out_png = OUT_DIR / f"pareto_clean_texec_{metric_key}.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"  wrote {out_pdf}")
    print(f"  wrote {out_png}")


def main():
    data = collect_data()
    print(f"\nCollected {len(data)} cells (skipped cells lacking per-pipeline time).")
    for mk, mn in [("llm", "LLM-judge"), ("f1", "F1"), ("em", "Exact Match")]:
        plot_clean_time(data, metric_key=mk, metric_name=mn)


if __name__ == "__main__":
    main()
