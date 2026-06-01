"""
measure_codegen_ttft.py — Measure TTFT vs decode time of \\ours{}'s
Phase~C (Code Generator) on 5 representative samples already run for
per-agent timing (PZ backend).

Goal: answer "is input prefill or output decode the bottleneck of
codegen?" Outputs per-sample:
  - prompt_tokens / completion_tokens
  - TTFT (input → first content token, in seconds)
  - decode_time (first content token → final chunk, in seconds)
  - total_elapsed (TTFT + decode)
  - %TTFT (TTFT / total)

Methodology:
  1. Pick 5 sample IDs from the existing __per_agent.jsonl ckpts
     (mix of ManyModalQA, MMQA, HybridQA).
  2. Re-resolve the raw context using the benchmark's resolver.
  3. Run Phase~A (Linker) and Phase~B (Planner) with non-streaming
     calls (we don't measure their TTFT here).
  4. For Phase~C (generate_code), call OpenAI with stream=True and
     manually time first content chunk.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from openai import OpenAI
from dotenv import load_dotenv

from method.smart_mapper import (
    query_parse,
    verify_bridges,
    generate_action_plan,
    _PHASE_B_SYSTEM_TEMPLATE,
)
from backends.pz.adapter import PZAdapter

load_dotenv()


# =================================================================
# Resolve raw sample → resolved_context using benchmark resolvers
# =================================================================

def _load_manymodal_sample(qid: str):
    from evaluation.benchmarks.manymodal import (
        load_manymodal_data,
        MANYMODAL_DATA_FILE,
        MANYMODAL_IMAGES_CACHE,
    )
    from method.pz_compiler import resolve_manymodal_context
    samples = load_manymodal_data(MANYMODAL_DATA_FILE)
    for s in samples:
        if str(s.get("id", "")) == qid:
            return resolve_manymodal_context(s, images_cache_dir=MANYMODAL_IMAGES_CACHE)
    raise ValueError(f"qid {qid} not found in ManyModalQA")


def _load_mmqa_sample(qid: str):
    from evaluation.benchmarks.abacus_mmqa import (
        load_mmqa_data,
        load_tables_lookup,
        load_texts_lookup,
        load_images_lookup,
        MMQA_DATA_FILE,
        MMQA_TABLES_DIR,
        MMQA_TEXTS_DIR,
        MMQA_IMAGES_DIR,
        MMQA_IMAGES_FILES_DIR,
    )
    from method.pz_compiler import resolve_mmqa_context
    samples = load_mmqa_data(MMQA_DATA_FILE)
    tables = load_tables_lookup(MMQA_TABLES_DIR)
    texts = load_texts_lookup(MMQA_TEXTS_DIR)
    images = load_images_lookup(MMQA_IMAGES_DIR)
    for s in samples:
        if str(s.get("qid", "")) == qid:
            return resolve_mmqa_context(s, tables, texts, images,
                                         MMQA_IMAGES_FILES_DIR)
    raise ValueError(f"qid {qid} not found in MMQA")


def _load_hybridqa_sample(qid: str):
    from evaluation.benchmarks.hybridqa import resolve_hybridqa_context, HYBRIDQA_DIR
    dev_path = HYBRIDQA_DIR / "dev.json"
    with open(dev_path, "r", encoding="utf-8") as f:
        samples = json.load(f)
    for s in samples:
        if str(s.get("question_id", "")) == qid:
            return resolve_hybridqa_context(s)
    raise ValueError(f"qid {qid} not found in HybridQA")


RESOLVERS = {
    "ManyModalQA": _load_manymodal_sample,
    "MMQA":        _load_mmqa_sample,
    "HybridQA":    _load_hybridqa_sample,
}

CKPTS = {
    "ManyModalQA": "logs/gpt-5-mini/ManyModalQA/manymodal_checkpoint_gpt-5-mini__per_agent.jsonl",
    "MMQA":        "logs/gpt-5-mini/MMQA/abacus_mmqa_checkpoint_gpt-5-mini__per_agent.jsonl",
    "HybridQA":    "logs/gpt-5-mini/HybridQA/hybridqa_checkpoint_gpt-5-mini__per_agent.jsonl",
}


# =================================================================
# Phase C codegen with streaming TTFT capture
# =================================================================

def codegen_with_ttft(
    action_plan,
    resolved_context,
    question,
    reference_doc,
    model="gpt-5-mini",
):
    """Same prompt as smart_mapper.generate_code(), but uses stream=True
    and measures TTFT (time-to-first-content-token)."""

    system = _PHASE_B_SYSTEM_TEMPLATE.format(reference_doc=reference_doc)

    user_parts = []
    if action_plan:
        user_parts.append("## Action Plan")
        for i, a in enumerate(action_plan):
            action = a.get("action", "?")
            if action == "join":
                user_parts.append(
                    f"Step {i}: {action} {a.get('left','?')} + {a.get('right','?')} — \"{a.get('prompt','')}\""
                )
            else:
                source = a.get("source", "")
                source_str = f" {source}" if source else ""
                user_parts.append(
                    f"Step {i}: {action}{source_str} — \"{a.get('prompt','')}\""
                )

    user_parts.append("\n## Runtime Schema")
    user_parts.append(f"question = {question!r}")

    if resolved_context.get("table_rows"):
        rows = resolved_context["table_rows"]
        cols = [k for k in rows[0].keys() if k not in ("question", "row_index")]
        user_parts.append(f"table_rows: {len(rows)} rows, columns: {cols}")
        user_parts.append("  (each row also has 'question' and 'row_index' fields)")
    else:
        user_parts.append("table_rows: empty (not available)")

    if resolved_context.get("text_docs"):
        docs = resolved_context["text_docs"]
        fields = list(docs[0].keys())
        user_parts.append(f"text_docs: {len(docs)} documents, fields: {fields}")
    else:
        user_parts.append("text_docs: empty (not available)")

    if resolved_context.get("image_docs"):
        docs = resolved_context["image_docs"]
        fields = list(docs[0].keys())
        has_files = any(d.get("image_content_b64") for d in docs)
        user_parts.append(
            f"image_docs: {len(docs)} images, fields: {fields}, has_files={has_files}"
        )
    else:
        user_parts.append("image_docs: empty (not available)")

    user_parts.append("\n## Output")
    user_parts.append(
        "Generate Python code. The final variable must be `result_ds` with an 'answer' column."
    )

    user_msg = "\n".join(user_parts)

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    gen_kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_msg},
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if "gpt-5" not in model:
        gen_kwargs["temperature"] = 0.2

    _start = time.perf_counter()
    stream = client.chat.completions.create(**gen_kwargs)

    ttft = None
    code_chunks = []
    final_usage = None

    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
            if ttft is None:
                ttft = time.perf_counter() - _start
            code_chunks.append(chunk.choices[0].delta.content)
        if hasattr(chunk, "usage") and chunk.usage:
            final_usage = chunk.usage

    total_elapsed = time.perf_counter() - _start
    code = "".join(code_chunks).strip()

    if code.startswith("```"):
        code = re.sub(r"^```(?:python)?\s*", "", code)
        code = re.sub(r"\s*```$", "", code)

    pt = ct = 0
    if final_usage:
        pt = int(getattr(final_usage, "prompt_tokens", 0) or 0)
        ct = int(getattr(final_usage, "completion_tokens", 0) or 0)

    return {
        "code": code,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_sec": ttft if ttft is not None else 0.0,
        "total_sec": total_elapsed,
        "decode_sec": total_elapsed - (ttft or 0),
    }


# =================================================================
# Pick 5 samples and measure
# =================================================================

def pick_samples():
    """Pick 5 sample qids: 2 from ManyModalQA (small data), 1 from MMQA
    (medium), 2 from HybridQA (large data with many text passages)."""
    picks = []

    def first_n(ckpt_path, n):
        out = []
        with open(ROOT / ckpt_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                # only pick samples where Phase C ran successfully
                if r.get("time_cp_phase_c", 0) > 0:
                    out.append(str(r.get("_ckpt_id")))
                if len(out) >= n:
                    break
        return out

    picks.extend([("ManyModalQA", q) for q in first_n(CKPTS["ManyModalQA"], 2)])
    picks.extend([("MMQA",        q) for q in first_n(CKPTS["MMQA"],        1)])
    picks.extend([("HybridQA",    q) for q in first_n(CKPTS["HybridQA"],    2)])

    return picks


def main():
    picks = pick_samples()
    print(f"Picked {len(picks)} samples: {picks}\n")

    pz_adapter = PZAdapter(dataset="mmqa")  # any PZ adapter for ref doc
    # Note: the reference_doc varies by dataset, so we should use the
    # adapter for the matching dataset.
    DATASET_TO_PZ = {
        "ManyModalQA": "manymodalqa",
        "MMQA":        "mmqa",
        "HybridQA":    "hybridqa",
    }

    rows = []
    for ds, qid in picks:
        print(f"\n=== {ds} × qid={qid} ===")
        try:
            ctx = RESOLVERS[ds](qid)
        except Exception as e:
            print(f"  resolver failed: {e}")
            continue

        question = ctx["question"]
        print(f"  Q: {question[:100]}")
        print(f"  table_rows: {len(ctx.get('table_rows', []))}, "
              f"text_docs: {len(ctx.get('text_docs', []))}, "
              f"image_docs: {len(ctx.get('image_docs', []))}")

        # Phase A.1 + A.2 (non-streaming, just to set up inputs)
        print(f"  → query_parse...")
        qa = query_parse(question, ctx, model="gpt-5-mini")
        if qa.get("bridge_entities") and ctx.get("text_docs"):
            print(f"  → verify_bridges...")
            qa["bridge_entities"] = verify_bridges(
                qa["bridge_entities"],
                ctx.get("text_docs", []),
                question,
                model="gpt-5-mini",
            )

        # Phase B (non-streaming)
        print(f"  → generate_action_plan...")
        plan = generate_action_plan(
            question, ctx, query_analysis=qa,
            model="gpt-5-mini",
            planning_hints=PZAdapter(dataset=DATASET_TO_PZ[ds]).get_planning_hints(),
        )

        # Phase C (STREAMING, measure TTFT)
        print(f"  → generate_code with TTFT capture...")
        adapter = PZAdapter(dataset=DATASET_TO_PZ[ds])
        ref_doc = adapter.get_reference_doc()
        result = codegen_with_ttft(plan, ctx, question, ref_doc, model="gpt-5-mini")

        ttft_pct = 100 * result["ttft_sec"] / result["total_sec"] if result["total_sec"] > 0 else 0
        print(f"  → prompt_tokens={result['prompt_tokens']}, "
              f"completion_tokens={result['completion_tokens']}")
        print(f"  → TTFT={result['ttft_sec']:.2f}s, "
              f"decode={result['decode_sec']:.2f}s, "
              f"total={result['total_sec']:.2f}s, "
              f"%TTFT={ttft_pct:.1f}%")

        rows.append({
            "dataset": ds,
            "qid": qid,
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
            "ttft_sec": result["ttft_sec"],
            "decode_sec": result["decode_sec"],
            "total_sec": result["total_sec"],
            "ttft_pct": ttft_pct,
        })

    # Save + summary
    out_path = ROOT / "logs" / "efficiency" / "codegen_ttft.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"\nwrote {out_path}")

    print("\n========= SUMMARY =========")
    print(f"{'Dataset':<14}{'qid':<20}{'p_tok':>7}{'c_tok':>7}{'TTFT':>8}{'decode':>9}{'total':>8}{'%TTFT':>8}")
    for r in rows:
        print(f"{r['dataset']:<14}{r['qid'][:18]:<20}{r['prompt_tokens']:>7}"
              f"{r['completion_tokens']:>7}{r['ttft_sec']:>7.2f}s"
              f"{r['decode_sec']:>8.2f}s{r['total_sec']:>7.2f}s{r['ttft_pct']:>7.1f}%")

    if rows:
        import statistics
        avg_ttft = statistics.mean(r["ttft_sec"] for r in rows)
        avg_decode = statistics.mean(r["decode_sec"] for r in rows)
        avg_pct = statistics.mean(r["ttft_pct"] for r in rows)
        print(f"\nMean TTFT={avg_ttft:.2f}s, Mean decode={avg_decode:.2f}s, "
              f"Mean %TTFT={avg_pct:.1f}%")


if __name__ == "__main__":
    main()
