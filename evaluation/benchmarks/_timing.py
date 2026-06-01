"""Per-sample per-pipeline timing log.

Each benchmark logs per-pipeline timing inline (mapping/exec/total) at the
end of each pipeline block. This helper renders the per-sample efficiency
summary (metric #4 end-to-end and #5 codegen): score / time, where score is
each of EM / F1 / LLM-judge.

Pipelines whose time_total is 0 (skipped or never ran) are omitted.
"""


def _eff(score: float, t: float) -> float:
    return score / t if t > 0 else 0.0


def log_per_sample_timings(per_pipeline: dict) -> None:
    """Print one line per pipeline with timing breakdown + efficiency.

    Args:
        per_pipeline: ordered dict label -> (timing, em, f1, llm_score)
            where timing is (time_total, time_mapping). Pipelines with
            time_total <= 0 are skipped (didn't run for this sample).
    """
    for label, (timing, em, f1, llm) in per_pipeline.items():
        t_total, t_map = timing
        if t_total <= 0:
            continue
        t_exec = max(0.0, t_total - t_map)
        print(
            f"  [{label:<2}] total={t_total:.1f}s map={t_map:.1f}s exec={t_exec:.1f}s "
            f"| total-eff EM/F1/LLM={_eff(em, t_total):.3f}/"
            f"{_eff(f1, t_total):.3f}/{_eff(llm, t_total):.3f} "
            f"map-eff={_eff(em, t_map):.3f}/"
            f"{_eff(f1, t_map):.3f}/{_eff(llm, t_map):.3f}"
        )


def _mean_pos(values):
    """Mean of strictly-positive entries; 0 if none qualify."""
    pos = [v for v in values if v > 0]
    return sum(pos) / len(pos) if pos else 0.0


def _mean_eff(scores, times):
    """Mean of per-sample score/time, skipping samples where time<=0."""
    pairs = [(s, t) for s, t in zip(scores, times) if t > 0]
    if not pairs:
        return 0.0
    return sum(s / t for s, t in pairs) / len(pairs)


def print_time_summary(
    results,
    pipelines,
    label_width: int = 20,
    cell_width: int = 12,
) -> None:
    """Append 5 time/efficiency rows to the overall summary table.

    Rows (one cell per pipeline):
        Avg total time (s)
        Avg mapping time (s)
        Avg exec time (s)
        Total-eff EM/F1/LLM        (mean of per-sample score/time_total)
        Map-eff EM/F1/LLM          (mean of per-sample score/time_mapping)

    Args:
        results: list of result dicts (loaded from checkpoint or in-memory).
        pipelines: list of (display_label, time_suffix, score_suffix) tuples.
            time_suffix is the suffix used by the long-form keys
            (time_total_<time_suffix>, time_mapping_<time_suffix>).
            score_suffix is the suffix used by em_/f1_/llm_ keys for that
            file's naming convention (may be the same as time_suffix or a
            short alias like "n"/"h"/"c"/"ct"/"cx").
        label_width / cell_width: matches the existing summary table widths.
    """
    if not results:
        return

    def fmt_time_row(label, vals):
        cells = " | ".join(f"{v:<{cell_width}.1f}" for v in vals)
        return f"{label:<{label_width}} | {cells}"

    def fmt_eff_row(label, triples):
        cells = " | ".join(
            f"{em:.3f}/{f1:.3f}/{lm:.3f}".ljust(cell_width) for (em, f1, lm) in triples
        )
        return f"{label:<{label_width}} | {cells}"

    total_times, map_times, exec_times = [], [], []
    total_effs, map_effs = [], []
    for _label, time_suffix, score_suffix in pipelines:
        kt = f"time_total_{time_suffix}"
        km = f"time_mapping_{time_suffix}"
        ke = f"time_exec_{time_suffix}"
        em_key = f"em_{score_suffix}"
        f1_key = f"f1_{score_suffix}"
        llm_key = f"llm_{score_suffix}"
        total_times.append(_mean_pos([r.get(kt, 0.0) for r in results]))
        map_times.append(_mean_pos([r.get(km, 0.0) for r in results]))
        exec_times.append(_mean_pos([r.get(ke, 0.0) for r in results]))
        em_vals = [r.get(em_key, 0.0) for r in results]
        f1_vals = [r.get(f1_key, 0.0) for r in results]
        lm_vals = [r.get(llm_key, 0.0) for r in results]
        tt_vals = [r.get(kt, 0.0) for r in results]
        tm_vals = [r.get(km, 0.0) for r in results]
        total_effs.append((
            _mean_eff(em_vals, tt_vals),
            _mean_eff(f1_vals, tt_vals),
            _mean_eff(lm_vals, tt_vals),
        ))
        map_effs.append((
            _mean_eff(em_vals, tm_vals),
            _mean_eff(f1_vals, tm_vals),
            _mean_eff(lm_vals, tm_vals),
        ))

    print(fmt_time_row("Avg total time (s)", total_times))
    print(fmt_time_row("Avg mapping time (s)", map_times))
    print(fmt_time_row("Avg exec time (s)", exec_times))
    print(fmt_eff_row("Total-eff EM/F1/LLM", total_effs))
    print(fmt_eff_row("Map-eff EM/F1/LLM", map_effs))


def print_per_type_breakdowns(
    results,
    pipelines,
    type_key: str = "type",
    type_col_width: int = 30,
    cell_width: int = 8,
) -> None:
    """Print per-type breakdown sub-tables for EM, F1, LLM, cost, and time.

    Each metric gets its own table. Time uses time_total (avg seconds).
    Cost averages only samples whose cost > 0 (matches summary convention).
    """
    if not results:
        return
    types = sorted({r.get(type_key) for r in results if r.get(type_key) is not None})
    if not types:
        return
    labels = [p[0] for p in pipelines]

    def fmt_header():
        cells = " | ".join(f"{lab:>{cell_width}}" for lab in labels)
        return f"{'Type':<{type_col_width}} | {'N':>3} | {cells}"

    def fmt_row(t, n, vals, fmt):
        cells = " | ".join(fmt(v) for v in vals)
        return f"{t:<{type_col_width}} | {n:>3} | {cells}"

    fmt_score = lambda v: f"{v:>{cell_width}.4f}"
    fmt_cost = lambda v: f"${v:>{cell_width-1}.4f}"
    fmt_time = lambda v: f"{v:>{cell_width}.1f}"

    sections = [
        ("Per-Type Exact Match", "em_", fmt_score, False),
        ("Per-Type F1 Score", "f1_", fmt_score, False),
        ("Per-Type LLM Semantic", "llm_", fmt_score, False),
        ("Per-Type Mapper $ / query", "cost_", fmt_cost, True),
        ("Per-Type Avg total time (s)", "time_total_", fmt_time, False),
    ]

    for title, prefix, fmt, cost_only in sections:
        print(f"\n{title}:")
        print(fmt_header())
        for t in types:
            tr = [r for r in results if r.get(type_key) == t]
            if not tr:
                continue
            row_vals = []
            for _label, time_suffix, score_suffix in pipelines:
                if prefix == "time_total_":
                    key = f"{prefix}{time_suffix}"
                else:
                    key = f"{prefix}{score_suffix}"
                vals = [r.get(key, 0.0) for r in tr]
                if cost_only:
                    pos = [v for v in vals if v > 0]
                    avg = sum(pos) / len(pos) if pos else 0.0
                elif prefix == "time_total_":
                    avg = _mean_pos(vals)
                else:
                    avg = sum(vals) / len(vals) if vals else 0.0
                row_vals.append(avg)
            print(fmt_row(t, len(tr), row_vals, fmt))
