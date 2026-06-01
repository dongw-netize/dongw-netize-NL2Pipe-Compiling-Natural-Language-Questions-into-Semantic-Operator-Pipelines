"""
analyze_overlap_pipelines.py — On commonly-correct (CP + Codex both LLM=1)
samples, extract the actual generated code from logs and count semantic
operators. Aggregate per (dataset, backend).

Output:
    logs/efficiency/overlap_pipeline_shapes.txt
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "logs" / "efficiency"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CKPT_AND_LOG: list[tuple[str, str, str, str]] = [
    # (dataset, backend, ckpt_path, log_path)
    ("TAT-QA",      "PZ",      "logs/gpt-5-mini/TAT-QA/tatqa_checkpoint_gpt-5-mini.jsonl",
                                "logs/gpt-5-mini/TAT-QA/tatqa_20260427_220759.log"),
    ("TAT-QA",      "LOTUS",   "logs/gpt-5-mini/TAT-QA/lotus_tatqa_checkpoint_gpt-5-mini.jsonl",
                                "logs/gpt-5-mini/TAT-QA/lotus_tatqa_20260429_105607.log"),
    ("TAT-QA",      "Nirvana", "logs/gpt-5-mini/TAT-QA/nirvana_tatqa_checkpoint_gpt-5-mini.jsonl",
                                "logs/gpt-5-mini/TAT-QA/nirvana_tatqa_20260429_105716.log"),
    ("HotpotQA",    "PZ",      "logs/gpt-5-mini/HotpotQA/hotpotqa_checkpoint_gpt-5-mini.jsonl",
                                "logs/gpt-5-mini/HotpotQA/hotpotqa_20260427_220955.log"),
    ("HotpotQA",    "Nirvana", "logs/gpt-5-mini/HotpotQA/nirvana_hotpotqa_checkpoint_gpt-5-mini.jsonl",
                                "logs/gpt-5-mini/HotpotQA/nirvana_hotpotqa_20260429_163735.log"),
    ("HybridQA",    "LOTUS",   "logs/gpt-5-mini/HybridQA/lotus_hybridqa_checkpoint_gpt-5-mini.jsonl",
                                "logs/gpt-5-mini/HybridQA/lotus_hybridqa_20260427_233309.log"),
    ("HybridQA",    "Nirvana", "logs/gpt-5-mini/HybridQA/nirvana_hybridqa_checkpoint_gpt-5-mini.jsonl",
                                "logs/gpt-5-mini/HybridQA/nirvana_hybridqa_20260429_175122.log"),
    ("MMQA",        "LOTUS",   "logs/gpt-5-mini/MMQA/lotus_mmqa_checkpoint_gpt-5-mini.jsonl",
                                "logs/gpt-5-mini/MMQA/lotus_mmqa_20260427_230740.log"),
    ("MMQA",        "Nirvana", "logs/gpt-5-mini/MMQA/nirvana_mmqa_checkpoint_gpt-5-mini.jsonl",
                                "logs/gpt-5-mini/MMQA/nirvana_mmqa_20260428_192342.log"),
    ("ManyModalQA", "LOTUS",   "logs/gpt-5-mini/ManyModalQA/lotus_manymodal_checkpoint_gpt-5-mini.jsonl",
                                "logs/gpt-5-mini/ManyModalQA/lotus_manymodal_20260427_233238.log"),
    ("ManyModalQA", "Nirvana", "logs/gpt-5-mini/ManyModalQA/nirvana_manymodal_checkpoint_gpt-5-mini.jsonl",
                                "logs/gpt-5-mini/ManyModalQA/nirvana_manymodal_20260429_105607.log"),
]

# Operator name patterns we want to count
OPS = ["sem_filter", "sem_map", "sem_join", "sem_agg",
       "nv.ops.filter", "nv.ops.map", "nv.ops.join", "nv.ops.reduce", "nv.ops.aggregate",
       "pz.ops.filter", "sem_topk"]


def find_commonly_correct_qids(ckpt_path: Path) -> list[str]:
    qids = []
    with ckpt_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if (r.get("llm_compiled") or 0) >= 1 and (r.get("llm_codex") or 0) >= 1:
                qids.append(str(r.get("_ckpt_id")))
    return qids


def extract_code_blocks(log_path: Path, target_qids: set[str]):
    """Return dict {qid: {'cp': str, 'codex': str}} for QIDs found in log."""
    if not log_path.exists():
        return {}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    out: dict[str, dict] = {}

    # Build prefix-trie-like lookup: any short prefix → full id
    target_list = list(target_qids)

    def find_full(short: str) -> str | None:
        for q in target_list:
            if q.startswith(short):
                return q
        return None

    # Match both 'QID:' and 'ID:' label, allow hex+hyphen (UUIDs).
    # Use non-capturing group for label so group(1) is always the id.
    for m in re.finditer(r"(?:QID|ID):\s*([a-fA-F0-9\-]+)", text):
        short = m.group(1)
        full_id = find_full(short)
        if full_id is None:
            continue
        # Find the next sample boundary
        next_proc = text.find("Processing ", m.end())
        if next_proc == -1:
            next_proc = m.end() + 30000
        chunk = text[m.start():next_proc]

        # Extract Phase B code block: lines starting with "    | " after [Phase B] Generated
        cp_code = ""
        m_cp = re.search(r"\[Phase B\] Generated.*?\n((?:    \|.*\n)+)", chunk)
        if m_cp:
            cp_code = m_cp.group(1)

        # Extract Codex code block
        codex_code = ""
        m_cx = re.search(r"\[Codex\] Generated.*?\n((?:    \|.*\n)+)", chunk)
        if m_cx:
            codex_code = m_cx.group(1)

        out[full_id] = {"cp": cp_code, "codex": codex_code}
    return out


def count_ops(code: str) -> Counter:
    """Count semantic operators in code by literal substring matching."""
    c = Counter()
    if not code:
        return c
    # use simple regex per operator name
    for op in OPS:
        # word-boundary safe: just count occurrences of '.' + op + '(' or op + '('
        # Use regex: ('.' op '(' OR op '(') as token
        pat = re.compile(r"\b" + re.escape(op) + r"\s*\(")
        c[op] = len(pat.findall(code))
    return c


def total_ops(code: str) -> int:
    return sum(count_ops(code).values())


def shape_signature(code: str) -> str:
    """Return a short signature like 'filter+join+agg' summarizing operator order."""
    if not code:
        return "(empty)"
    # find ops in order of appearance
    found = []
    short = {
        "sem_filter": "filter", "sem_map": "map", "sem_join": "join",
        "sem_agg": "agg", "sem_topk": "topk",
        "nv.ops.filter": "filter", "nv.ops.map": "map", "nv.ops.join": "join",
        "nv.ops.reduce": "agg", "nv.ops.aggregate": "agg",
        "pz.ops.filter": "filter",
    }
    pat = re.compile(r"\b(sem_filter|sem_map|sem_join|sem_agg|sem_topk|nv\.ops\.filter|nv\.ops\.map|nv\.ops\.join|nv\.ops\.reduce|nv\.ops\.aggregate|pz\.ops\.filter)\s*\(")
    for m in pat.finditer(code):
        op = m.group(1)
        # normalize
        nm = short.get(op, op)
        if nm == "agg" and "topk" in op:
            nm = "topk"
        found.append(nm)
    if not found:
        return "(none)"
    return "+".join(found)


def main() -> None:
    lines: list[str] = []
    lines.append(
        "Per-(dataset, backend) analysis of pipeline shapes on commonly-\n"
        "correct samples (LLM-judge = 1 for both NL2Pipe and Codex).\n"
        "Operators counted: sem_filter / sem_map / sem_join / sem_agg /\n"
        "sem_topk and Nirvana equivalents.\n\n"
        "n_overlap_total = total commonly-correct count.\n"
        "n_extracted = subset where we recovered both CP & Codex code blocks\n"
        "from the .log file.\n"
    )

    grand: dict[str, list] = {"cp_ops": [], "codex_ops": []}
    grand_shapes_cp = Counter()
    grand_shapes_codex = Counter()
    grand_simpler_cp = 0
    grand_simpler_codex = 0
    grand_equal = 0

    for ds, bk, ckpt_path, log_path in CKPT_AND_LOG:
        qids = find_commonly_correct_qids(ROOT / ckpt_path)
        if not qids:
            continue
        codes = extract_code_blocks(ROOT / log_path, set(qids))
        n_extracted = sum(1 for q in qids
                          if q in codes
                          and codes[q]["cp"]
                          and codes[q]["codex"])
        if n_extracted == 0:
            lines.append(f"\n--- {ds} × {bk}: overlap={len(qids)}, "
                         f"extracted=0 (log mismatch?) ---")
            continue

        # collect stats
        cp_op_counts = []
        codex_op_counts = []
        cp_shapes = Counter()
        codex_shapes = Counter()
        simpler_cp = 0
        simpler_codex = 0
        equal = 0

        for q in qids:
            d = codes.get(q)
            if not d or not d["cp"] or not d["codex"]:
                continue
            cp_n = total_ops(d["cp"])
            cx_n = total_ops(d["codex"])
            cp_op_counts.append(cp_n)
            codex_op_counts.append(cx_n)
            cp_shapes[shape_signature(d["cp"])] += 1
            codex_shapes[shape_signature(d["codex"])] += 1
            if cp_n < cx_n:
                simpler_cp += 1
            elif cp_n > cx_n:
                simpler_codex += 1
            else:
                equal += 1

        avg_cp = sum(cp_op_counts) / len(cp_op_counts)
        avg_codex = sum(codex_op_counts) / len(codex_op_counts)

        lines.append("")
        lines.append("=" * 70)
        lines.append(f"{ds} × {bk}    overlap={len(qids)}   extracted={n_extracted}")
        lines.append("=" * 70)
        lines.append(f"  Avg sem-ops:   CP={avg_cp:.2f}  Codex={avg_codex:.2f}")
        lines.append(f"  Op-count tie: simpler_CP={simpler_cp}  "
                     f"simpler_Codex={simpler_codex}  equal={equal}")
        lines.append(f"  CP shapes (top 5):")
        for shape, cnt in cp_shapes.most_common(5):
            lines.append(f"    {shape:<35s}  {cnt}")
        lines.append(f"  Codex shapes (top 5):")
        for shape, cnt in codex_shapes.most_common(5):
            lines.append(f"    {shape:<35s}  {cnt}")

        grand["cp_ops"].extend(cp_op_counts)
        grand["codex_ops"].extend(codex_op_counts)
        grand_shapes_cp.update(cp_shapes)
        grand_shapes_codex.update(codex_shapes)
        grand_simpler_cp += simpler_cp
        grand_simpler_codex += simpler_codex
        grand_equal += equal

    # Grand summary
    lines.append("")
    lines.append("#" * 70)
    lines.append("GRAND SUMMARY across all (dataset, backend)")
    lines.append("#" * 70)
    if grand["cp_ops"]:
        lines.append(f"  Total samples analyzed:  {len(grand['cp_ops'])}")
        lines.append(f"  Avg sem-ops:   CP={sum(grand['cp_ops'])/len(grand['cp_ops']):.2f}  "
                     f"Codex={sum(grand['codex_ops'])/len(grand['codex_ops']):.2f}")
        total = grand_simpler_cp + grand_simpler_codex + grand_equal
        lines.append(f"  CP simpler (fewer ops): {grand_simpler_cp}/{total} "
                     f"({100*grand_simpler_cp/total:.1f}%)")
        lines.append(f"  Codex simpler:          {grand_simpler_codex}/{total} "
                     f"({100*grand_simpler_codex/total:.1f}%)")
        lines.append(f"  Equal:                  {grand_equal}/{total} "
                     f"({100*grand_equal/total:.1f}%)")
        lines.append(f"")
        lines.append(f"  CP top shapes (across all):")
        for shape, cnt in grand_shapes_cp.most_common(10):
            lines.append(f"    {shape:<40s}  {cnt}")
        lines.append(f"  Codex top shapes (across all):")
        for shape, cnt in grand_shapes_codex.most_common(10):
            lines.append(f"    {shape:<40s}  {cnt}")

    text = "\n".join(lines) + "\n"
    print(text)
    out_path = OUT_DIR / "overlap_pipeline_shapes.txt"
    out_path.write_text(text, encoding="utf-8")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
