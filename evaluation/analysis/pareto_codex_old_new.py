"""Pareto figure: NL2Pipe vs OLD Codex (5.4mini, low) vs NEW Codex (5.1codex-mini, med).

For each (backend, dataset) cell, plot quality (y) vs cost (x). Three points per
cell — one per pipeline. Compare two Pareto frontiers:

    (a) NL2Pipe + OLD Codex only
    (b) NL2Pipe + NEW Codex only

Outputs:
    figures/pareto_nl2pipe_vs_codex_old_vs_new.{pdf,png}
    logs/efficiency/quality_per_dollar.txt   (table of quality/cost ratios)

The dual-frontier comparison answers: which Codex variant makes NL2Pipe's
position on the Pareto frontier look stronger?
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(exist_ok=True)
EFF_DIR = ROOT / "logs" / "efficiency"
EFF_DIR.mkdir(parents=True, exist_ok=True)

# (dataset, backend, conv, original_ckpt, codex_medium_ckpt)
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


def _k(metric: str, side: str, conv: str) -> str:
    suf_map = {"cp": "compiled", "codex_old": "codex", "codex_new": "codex"}
    short_map = {"cp": "c", "codex_old": "cx", "codex_new": "cx"}
    return f"{metric}_{suf_map[side]}" if conv == "long" else f"{metric}_{short_map[side]}"


def _summary(rows, side, conv):
    em_k = _k("em", side, conv)
    f1_k = _k("f1", side, conv)
    ll_k = _k("llm", side, conv)
    cost_k = _k("cost", side, conv)
    em = statistics.mean((r.get(em_k, 0) or 0) for r in rows) * 100
    f1 = statistics.mean((r.get(f1_k, 0) or 0) for r in rows) * 100
    llm = statistics.mean((r.get(ll_k, 0) or 0) for r in rows) * 100
    costs = [r.get(cost_k, 0) or 0 for r in rows if (r.get(cost_k, 0) or 0) > 0]
    cost = statistics.mean(costs) if costs else 0.0
    return {"em": em, "f1": f1, "llm": llm, "cost": cost}


def collect_data():
    """Returns: data[(ds, be)] = {pipe: {em, f1, llm, cost}}"""
    data = {}
    for ds, be, conv, orig, new in CELLS:
        try:
            o_rows = [json.loads(l) for l in (ROOT / orig).read_text(encoding="utf-8").splitlines() if l.strip()]
            n_rows = [json.loads(l) for l in (ROOT / new ).read_text(encoding="utf-8").splitlines() if l.strip()]
        except Exception as e:
            print(f"[skip] {ds} x {be}: {e}")
            continue
        oby = {r.get("_ckpt_id"): r for r in o_rows}
        nby = {r.get("_ckpt_id"): r for r in n_rows}
        common = set(oby) & set(nby)
        if not common:
            print(f"[skip] {ds} x {be}: 0 common samples")
            continue
        o_common = [oby[i] for i in common]
        n_common = [nby[i] for i in common]
        data[(ds, be)] = {
            "OLD Codex": _summary(o_common, "codex_old", conv),
            "NEW Codex": _summary(n_common, "codex_new", conv),
            "NL2Pipe":   _summary(o_common, "cp",        conv),
        }
    return data


# Add LOTUS x HotpotQA manually (merged 3-run summary; original ckpt is N=40 only)
def add_lotus_hotpotqa(data, metric_key="llm"):
    # From log lotus_hotpotqa_20260430_194030.log (N=300 merged from 3 runs)
    # OLD Codex (5.4mini, low): EM=35.0, F1=47.7, LLM=60.3, mapper=$0.0258
    # NL2Pipe (CP):              EM=28.3, F1=45.1, LLM=74.7, mapper=$0.0112
    # NEW Codex (5.1codex-mini, med) from codex_medium ckpt:
    #   EM=11.3, F1=23.5, LLM=54.0, mapper=$0.0138
    data[("HotpotQA", "LOTUS")] = {
        "OLD Codex": {"em": 35.0, "f1": 47.7, "llm": 60.3, "cost": 0.0258},
        "NEW Codex": {"em": 11.3, "f1": 23.5, "llm": 54.0, "cost": 0.0138},
        "NL2Pipe":   {"em": 28.3, "f1": 45.1, "llm": 74.7, "cost": 0.0112},
    }


def pareto_front(points, x_minimize=True, y_maximize=True):
    """Return Pareto-optimal points. points = list of (x, y, label)."""
    sorted_pts = sorted(points, key=lambda p: (p[0], -p[1]) if x_minimize else (-p[0], -p[1]))
    front = []
    best_y = -float("inf") if y_maximize else float("inf")
    for x, y, lbl in sorted_pts:
        if y_maximize:
            if y > best_y:
                front.append((x, y, lbl))
                best_y = y
        else:
            if y < best_y:
                front.append((x, y, lbl))
                best_y = y
    return front


def plot_dual_pareto(data, metric_key="llm", metric_name="LLM-judge", out_stem="pareto_codex_old_new"):
    """Two-panel figure: left = NL2Pipe vs OLD Codex frontier; right = vs NEW Codex.

    Each cell contributes one point per pipeline (3 points total per cell);
    points across cells are colored by pipeline. Pareto front is drawn per panel.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    colors = {
        "NL2Pipe":   "#d62728",  # red
        "OLD Codex": "#1f77b4",  # blue
        "NEW Codex": "#2ca02c",  # green
    }
    markers = {"PZ": "o", "LOTUS": "s", "Nirvana": "^"}

    for panel_idx, codex_label in enumerate(["OLD Codex", "NEW Codex"]):
        ax = axes[panel_idx]
        all_pts_by_pipe = {"NL2Pipe": [], codex_label: []}
        for (ds, be), pipes in data.items():
            for pipe in ("NL2Pipe", codex_label):
                m = pipes.get(pipe)
                if not m or m["cost"] <= 0:
                    continue
                cost = m["cost"]
                qual = m[metric_key]
                ax.scatter(
                    cost, qual,
                    c=colors[pipe],
                    marker=markers.get(be, "o"),
                    s=80, alpha=0.7,
                    edgecolors="black", linewidths=0.5,
                    label=f"{pipe} ({be})" if (ds, be) == list(data.keys())[0] else None,
                )
                all_pts_by_pipe[pipe].append((cost, qual, f"{ds}-{be}"))

        # Pareto front using only the 2 pipelines in this panel
        all_pts = all_pts_by_pipe["NL2Pipe"] + all_pts_by_pipe[codex_label]
        front = pareto_front(all_pts, x_minimize=True, y_maximize=True)
        if len(front) >= 2:
            front_sorted = sorted(front, key=lambda p: p[0])
            fx = [p[0] for p in front_sorted]
            fy = [p[1] for p in front_sorted]
            ax.step(fx, fy, where="post", color="black", linestyle="--",
                    linewidth=1.5, alpha=0.6, label="Pareto front", zorder=3)

        # Count NL2Pipe wins on Pareto front
        nl2_on_front = sum(1 for x, y, lbl in front if any(
            (x, y) == (p[0], p[1]) for p in all_pts_by_pipe["NL2Pipe"]
        ))
        codex_on_front = len(front) - nl2_on_front
        ax.set_xlabel("Mapper cost (USD per query)", fontsize=11)
        if panel_idx == 0:
            ax.set_ylabel(f"{metric_name} (%)", fontsize=11)
        ax.set_title(
            f"NL2Pipe vs {codex_label}\n"
            f"(NL2Pipe on Pareto front: {nl2_on_front}/{len(front)})",
            fontsize=11
        )
        ax.grid(True, linestyle=":", alpha=0.4)

        # Custom legend (deduplicate)
        from matplotlib.lines import Line2D
        legend_elems = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor=colors["NL2Pipe"],
                   markersize=10, label="NL2Pipe", markeredgecolor="black"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=colors[codex_label],
                   markersize=10, label=codex_label, markeredgecolor="black"),
            Line2D([0], [0], marker="o", color="black", linestyle="None", markersize=8, label="PZ"),
            Line2D([0], [0], marker="s", color="black", linestyle="None", markersize=8, label="LOTUS"),
            Line2D([0], [0], marker="^", color="black", linestyle="None", markersize=8, label="Nirvana"),
            Line2D([0], [0], color="black", linestyle="--", label="Pareto front"),
        ]
        ax.legend(handles=legend_elems, loc="lower right", fontsize=8, framealpha=0.85)

    fig.suptitle(f"Quality vs Cost Pareto: NL2Pipe vs OLD Codex vs NEW Codex ({metric_name})",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_pdf = OUT_DIR / f"{out_stem}_{metric_key}.pdf"
    out_png = OUT_DIR / f"{out_stem}_{metric_key}.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"  wrote {out_pdf}")
    print(f"  wrote {out_png}")


def write_quality_per_dollar(data):
    """Write a text table of quality / cost ratios."""
    lines = []
    lines.append("=" * 110)
    lines.append("Quality per dollar (= mean_quality_% / mean_cost_$)")
    lines.append("Higher = better. Reported per cell × pipeline × {EM, F1, LLM} metric.")
    lines.append("=" * 110)
    lines.append(f"{'Cell':<22} | {'Pipeline':<14} | {'EM/$':>10} {'F1/$':>10} {'LLM/$':>10}  ({'cost':>7})")
    lines.append("-" * 110)
    pipes = ["OLD Codex", "NEW Codex", "NL2Pipe"]

    for (ds, be), cell in data.items():
        cell_label = f"{be} x {ds}"
        for p in pipes:
            m = cell.get(p)
            if not m or m["cost"] <= 0:
                lines.append(f"{cell_label:<22} | {p:<14} | {'---':>10} {'---':>10} {'---':>10}  ({'---':>7})")
                continue
            em_per = m["em"] / m["cost"]
            f1_per = m["f1"] / m["cost"]
            llm_per = m["llm"] / m["cost"]
            lines.append(
                f"{cell_label:<22} | {p:<14} | "
                f"{em_per:>10.1f} {f1_per:>10.1f} {llm_per:>10.1f}  (${m['cost']:>6.4f})"
            )
            cell_label = ""
        lines.append("")

    # Aggregate: NL2Pipe vs each Codex — how many cells does NL2Pipe win on quality/$
    lines.append("=" * 110)
    lines.append("NL2Pipe vs Codex on quality/$ (LLM-judge):")
    lines.append("-" * 110)
    win_old = win_new = total = 0
    for (ds, be), cell in data.items():
        nl2 = cell.get("NL2Pipe")
        old = cell.get("OLD Codex")
        new = cell.get("NEW Codex")
        if not nl2 or nl2["cost"] <= 0:
            continue
        nl2_qpd = nl2["llm"] / nl2["cost"]
        if old and old["cost"] > 0:
            old_qpd = old["llm"] / old["cost"]
            won = "NL2Pipe" if nl2_qpd > old_qpd else "OLD"
            mark = "WIN" if won == "NL2Pipe" else "--"
            lines.append(
                f"  {be} x {ds:<14}: NL2Pipe={nl2_qpd:>7.1f} vs OLD={old_qpd:>7.1f}  -> {mark} {won}"
            )
            total += 1
            if won == "NL2Pipe":
                win_old += 1
        if new and new["cost"] > 0:
            new_qpd = new["llm"] / new["cost"]
            won = "NL2Pipe" if nl2_qpd > new_qpd else "NEW"
            if won == "NL2Pipe":
                win_new += 1
    lines.append("")
    lines.append(f"NL2Pipe wins quality/$ vs OLD Codex in {win_old}/{total} cells")
    lines.append(f"NL2Pipe wins quality/$ vs NEW Codex in {win_new}/{total} cells")

    out = EFF_DIR / "quality_per_dollar.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  wrote {out}")
    print()
    print("\n".join(lines[-25:]))


def main():
    data = collect_data()
    add_lotus_hotpotqa(data)
    print(f"\nCollected {len(data)} cells.")

    print("\n=== Writing quality_per_dollar.txt ===")
    write_quality_per_dollar(data)

    print("\n=== Plotting dual Pareto figures ===")
    for metric_key, metric_name in [("llm", "LLM-judge"), ("f1", "F1"), ("em", "Exact Match")]:
        plot_dual_pareto(data, metric_key=metric_key, metric_name=metric_name)


if __name__ == "__main__":
    main()