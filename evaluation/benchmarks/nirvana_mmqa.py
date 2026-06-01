# benchmarks/nirvana_mmqa.py
"""
Run 30 MMQA samples (no images) with three pipelines on Nirvana backend:
  - Naive: single LLM call with official Nirvana docs
  - Hardcoded (HC): fixed operator chains per question type
  - Compiled (CP): Phase A (planning) + Phase B (code generation)

Nirvana uses a functional API (nv.ops.*) that returns result dataclasses.
Operators are eager — they execute immediately when called.
"""

import asyncio, json, time, os, sys, datetime, re, string, csv, collections, random
import statistics
from pathlib import Path

import nest_asyncio

nest_asyncio.apply()

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from openai import OpenAI
from dotenv import load_dotenv

from evaluation.benchmarks._judge import llm_semantic_metric
from evaluation.benchmarks._timing import (
    log_per_sample_timings,
    print_per_type_breakdowns,
    print_time_summary,
)
from method.smart_mapper import build_compiled_dataflow, query_parse, verify_bridges
from method.mapper_cost_tracker import track_costs, track_full_costs
from backends.nirvana.adapter import NirvanaAdapter
from method.nirvana_naive_baseline import build_nirvana_naive_dataflow
from evaluation.nirvana_codetree_baseline import build_nirvana_codetree_dataflow
from evaluation.nirvana_hc_compiler import build_nirvana_hc_dataflow
from evaluation.codex_baseline import build_codex_dataflow

_nirvana_adapter = NirvanaAdapter(dataset="mmqa", model="gpt-5-mini")


# ==============================================================================
# Configuration
# ==============================================================================

MMQA_DATA_FILE = (
    _PROJECT_ROOT
    / "data/MMQA/MMQA_dev.jsonl/multimodalqa_final_dataset_pipeline_camera_ready_MMQA_dev.jsonl"
)
MMQA_TABLES_DIR = _PROJECT_ROOT / "data/MMQA/MMQA_tables.jsonl"
MMQA_TEXTS_DIR = _PROJECT_ROOT / "data/MMQA/MMQA_texts.jsonl"
MMQA_IMAGES_DIR = _PROJECT_ROOT / "data/MMQA/MMQA_images.jsonl"
MMQA_IMAGES_FILES_DIR = _PROJECT_ROOT / "data/MMQA/final_dataset_images"
BENCHMARK_SIZE = int(os.getenv("NUM_SAMPLES", "300"))


USE_QUERY_PARSER = True
USE_LOGIC_PLAN = True
USE_REFERENCE_DOC = True
ABLATION_TAG = "+".join(
    [
        p
        for p, on in [
            ("noLinker", not USE_QUERY_PARSER),
            ("noPlan", not USE_LOGIC_PLAN),
            ("noRef", not USE_REFERENCE_DOC),
        ]
        if on
    ]
)  # "" when all three are True (baseline) → preserves existing checkpoint files

# Codex-only re-run with effort=medium — write to dedicated ckpt.
ABLATION_TAG = "codex_medium" + (f"+{ABLATION_TAG}" if ABLATION_TAG else "")
RUN_NAIVE = False
RUN_HC = False
RUN_CODETREE = False
RUN_COMPILED = False
RUN_CODEX = True

# "stratified" = balanced per question type; "sequential" = first N in dataset order.
SAMPLING_MODE = "stratified"
CODEX_MODEL = os.getenv("CODEX_MODEL", "gpt-5.1-codex-mini")


# ==============================================================================
# Data Loading (reuse from LOTUS benchmark)
# ==============================================================================

from evaluation.benchmarks.lotus_mmqa import (
    load_mmqa_data,
    load_tables_lookup,
    load_texts_lookup,
    load_images_lookup,
)
from method.pz_compiler import resolve_mmqa_context

# ==============================================================================
# Evaluation Metrics
# ==============================================================================


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
                s.flush()
            except UnicodeEncodeError:
                try:
                    s.write(
                        data.encode("utf-8", errors="replace").decode(
                            "utf-8", errors="replace"
                        )
                    )
                    s.flush()
                except Exception:
                    pass

    def flush(self):
        for s in self.streams:
            s.flush()


def normalize_answer(s):
    s = re.sub(r"\b(a|an|the)\b", " ", str(s).lower())
    return " ".join("".join(c for c in s if c not in string.punctuation).split())


def f1_score(pred, gold):
    pt, gt = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not pt or not gt:
        return 0
    n = sum((collections.Counter(pt) & collections.Counter(gt)).values())
    if n == 0:
        return 0
    p, r = n / len(pt), n / len(gt)
    return 2 * p * r / (p + r)


def exact_match(pred, golds):
    pn = normalize_answer(pred)
    return 1.0 if any(normalize_answer(g) == pn for g in golds) else 0.0


# ==============================================================================
# Answer Extraction (Nirvana returns pandas DataFrame with 'answer' column)
# ==============================================================================


def _extract_answer(result_ds):
    import pandas as pd

    if not isinstance(result_ds, pd.DataFrame):
        return "Error"
    if len(result_ds) == 0:
        return "Error"
    for col in ("answer", "_output"):
        if col in result_ds.columns:
            val = result_ds.iloc[0][col]
            if val is not None and str(val).strip():
                return str(val).strip()
    return str(result_ds.iloc[0, -1]).strip() or "Error"


def _log_result(label, result_ds):
    import pandas as pd

    if not isinstance(result_ds, pd.DataFrame):
        print(f"  [{label}] (not a DataFrame: {type(result_ds)})")
        return
    if len(result_ds) == 0:
        print(f"  [{label}] (empty DataFrame)")
        return
    print(f"  [{label}] {len(result_ds)} row(s), cols={list(result_ds.columns)}")
    answer = _extract_answer(result_ds)
    print(f"  [{label}] answer = {answer!r}")


def _is_rate_limit_error(exc):
    from evaluation.codex_baseline import is_codex_quota_error
    return is_codex_quota_error(exc)


# ==============================================================================
# Pipeline Runner
# ==============================================================================


async def run_pipeline(
    question, resolved_context, modalities, question_type, codex=None
):
    t0 = time.perf_counter()
    naive_answer = hc_answer = compiled_answer = codetree_answer = codex_answer = (
        "Error"
    )
    cost_naive = cost_hc = cost_cp = cost_ct = cost_codex = 0.0
    cost_codex_exec = cost_codex_tot = 0.0  # exec-side + total for Codex via track_full_costs
    calls_naive = calls_hc = calls_cp = calls_ct = calls_codex = 0
    cost_cp_qp = cost_cp_codegen = 0.0
    calls_cp_qp = calls_cp_codegen = 0
    hit_rate_limit = False
    time_total_naive = time_total_hc = time_total_cp = time_total_ct = (
        time_total_codex
    ) = 0.0
    time_mapping_naive = time_mapping_hc = time_mapping_cp = time_mapping_ct = (
        time_mapping_codex
    ) = 0.0

    _t = time.perf_counter()
    if RUN_NAIVE:
        try:
            with track_costs() as _c:
                naive_ds = build_nirvana_naive_dataflow(
                    question, resolved_context, dataset="mmqa", model="gpt-5-mini"
                )
            cost_naive, calls_naive, time_mapping_naive = (
                _c.total_usd,
                _c.calls,
                _c.elapsed_sec,
            )
            _log_result("NAIVE", naive_ds)
            naive_answer = _extract_answer(naive_ds)
        except Exception as e:
            print(f"  [NAIVE] {type(e).__name__}: {e}")
            if _is_rate_limit_error(e):
                hit_rate_limit = True
    time_total_naive = time.perf_counter() - _t
    time_exec_naive = max(0.0, time_total_naive - time_mapping_naive)
    if RUN_NAIVE:
        print(
            f"  [NAIVE] mapper cost=${cost_naive:.4f} over {calls_naive} call(s), mapping={time_mapping_naive:.1f}s, exec={time_exec_naive:.1f}s, total={time_total_naive:.1f}s"
        )

    _t = time.perf_counter()
    if RUN_HC:
        try:
            with track_costs() as _c:
                with _nirvana_adapter.pipeline_exec_context():
                    hc_ds = build_nirvana_hc_dataflow(
                        question, resolved_context, model="gpt-5-mini"
                    )
            cost_hc, calls_hc, time_mapping_hc = _c.total_usd, _c.calls, _c.elapsed_sec
            _log_result("HC", hc_ds)
            hc_answer = _extract_answer(hc_ds)
        except Exception as e:
            print(f"  [HC] {type(e).__name__}: {e}")
            if _is_rate_limit_error(e):
                hit_rate_limit = True
    time_total_hc = time.perf_counter() - _t
    time_exec_hc = max(0.0, time_total_hc - time_mapping_hc)
    if RUN_HC:
        print(
            f"  [HC] mapper cost=${cost_hc:.4f} over {calls_hc} call(s), mapping={time_mapping_hc:.1f}s, exec={time_exec_hc:.1f}s, total={time_total_hc:.1f}s"
        )

    _t = time.perf_counter()
    if RUN_CODETREE:
        try:
            with track_costs() as _c:
                ct_ds = build_nirvana_codetree_dataflow(
                    question,
                    resolved_context,
                    dataset="mmqa",
                    model="gpt-5-mini",
                    max_depth=3,
                    max_iters=10,
                    num_strategies=5,
                )
            cost_ct, calls_ct, time_mapping_ct = _c.total_usd, _c.calls, _c.elapsed_sec
            _log_result("CODETREE", ct_ds)
            codetree_answer = _extract_answer(ct_ds)
        except Exception as e:
            print(f"  [CODETREE] {type(e).__name__}: {e}")
            if _is_rate_limit_error(e):
                hit_rate_limit = True
    time_total_ct = time.perf_counter() - _t
    time_exec_ct = max(0.0, time_total_ct - time_mapping_ct)
    if RUN_CODETREE:
        print(
            f"  [CODETREE] mapper cost=${cost_ct:.4f} over {calls_ct} call(s), mapping={time_mapping_ct:.1f}s, exec={time_exec_ct:.1f}s, total={time_total_ct:.1f}s"
        )

    _t = time.perf_counter()
    time_mapping_cp_qp = time_mapping_cp_codegen = 0.0
    if RUN_COMPILED:
        try:
            qa = None
            if USE_QUERY_PARSER:
                with track_costs() as _qp:
                    qa = query_parse(question, resolved_context, model="gpt-5-mini")
                    if qa.get("bridge_entities") and resolved_context.get("text_docs"):
                        qa["bridge_entities"] = verify_bridges(
                            qa["bridge_entities"],
                            resolved_context.get("text_docs", []),
                            question,
                            model="gpt-5-mini",
                        )
                cost_cp_qp, calls_cp_qp, time_mapping_cp_qp = (
                    _qp.total_usd,
                    _qp.calls,
                    _qp.elapsed_sec,
                )
            with track_costs() as _c:
                with _nirvana_adapter.pipeline_exec_context():
                    result_ds = build_compiled_dataflow(
                        question,
                        resolved_context,
                        adapter=_nirvana_adapter,
                        use_query_parser=USE_QUERY_PARSER,
                        query_analysis=qa,
                        use_logic_plan=USE_LOGIC_PLAN,
                        use_reference_doc=USE_REFERENCE_DOC,
                    )
            cost_cp_codegen, calls_cp_codegen, time_mapping_cp_codegen = (
                _c.total_usd,
                _c.calls,
                _c.elapsed_sec,
            )
            cost_cp = cost_cp_qp + cost_cp_codegen
            calls_cp = calls_cp_qp + calls_cp_codegen
            time_mapping_cp = time_mapping_cp_qp + time_mapping_cp_codegen
            _log_result("COMPILED", result_ds)
            compiled_answer = _extract_answer(result_ds)
        except Exception as e:
            print(f"  [COMPILED] {type(e).__name__}: {e}")
            if _is_rate_limit_error(e):
                hit_rate_limit = True
    time_total_cp = time.perf_counter() - _t
    time_exec_cp = max(0.0, time_total_cp - time_mapping_cp)
    if RUN_COMPILED:
        print(
            f"  [COMPILED] mapper cost=QP ${cost_cp_qp:.4f}/{calls_cp_qp} + codegen ${cost_cp_codegen:.4f}/{calls_cp_codegen} = total ${cost_cp:.4f}/{calls_cp}, mapping={time_mapping_cp:.1f}s, exec={time_exec_cp:.1f}s, total={time_total_cp:.1f}s"
        )

    _t = time.perf_counter()
    if RUN_CODEX and codex is not None:
        # Wrap Codex block in track_full_costs so exec-side LLM
        # cost (LOTUS sem_*, PZ ops via litellm; Nirvana ops via
        # responses) is captured. cost_codex is the codegen-call
        # mapper cost (from r.usage); cost_codex_exec is derived
        # by subtraction, mirroring time_exec = time_total - time_mapping.
        with track_full_costs() as _codex_all:
            try:
                codex_ds, cost_codex, time_mapping_codex = build_codex_dataflow(
                    question,
                    resolved_context,
                    backend="nirvana",
                    dataset="mmqa",
                    codex=codex,
                    model=CODEX_MODEL,
                )
                calls_codex = 1
                _log_result("CODEX", codex_ds)
                codex_answer = _extract_answer(codex_ds)
            except Exception as e:
                cost_codex = float(getattr(e, "_codex_cost_usd", 0.0))
                time_mapping_codex = float(getattr(e, "_codex_mapping_sec", 0.0))
                calls_codex = 1 if cost_codex > 0 else 0
                print(f"  [CODEX] {type(e).__name__}: {e}")
                codex_answer = "Error"
                if _is_rate_limit_error(e):
                    hit_rate_limit = True
        cost_codex_tot = _codex_all.total_usd
        cost_codex_exec = max(0.0, cost_codex_tot - cost_codex)
    time_total_codex = time.perf_counter() - _t
    time_exec_codex = max(0.0, time_total_codex - time_mapping_codex)
    if RUN_CODEX:
        print(
            f"  [CODEX] mapper cost=${cost_codex:.4f} (1 call) + exec ${cost_codex_exec:.4f} = total ${cost_codex_tot:.4f}, mapping={time_mapping_codex:.1f}s, exec={time_exec_codex:.1f}s, total={time_total_codex:.1f}s"
        )

    return (
        naive_answer,
        hc_answer,
        compiled_answer,
        codetree_answer,
        codex_answer,
        time.perf_counter() - t0,
        hit_rate_limit,
        {
            "naive": (cost_naive, calls_naive),
            "hc": (cost_hc, calls_hc),
            "cp": (cost_cp, calls_cp),
            "ct": (cost_ct, calls_ct),
            "codex": (cost_codex, calls_codex),
            "codex_exec": (cost_codex_exec, 0),
            "codex_tot":  (cost_codex_tot,  0),
            "cp_qp": (cost_cp_qp, calls_cp_qp),
            "cp_codegen": (cost_cp_codegen, calls_cp_codegen),
        },
        {
            "naive": (time_total_naive, time_mapping_naive),
            "hc": (time_total_hc, time_mapping_hc),
            "cp": (time_total_cp, time_mapping_cp),
            "ct": (time_total_ct, time_mapping_ct),
            "codex": (time_total_codex, time_mapping_codex),
        },
    )


# ==============================================================================
# Main Benchmark Loop
# ==============================================================================


async def run_benchmark():
    load_dotenv()
    import logging, litellm

    litellm.suppress_debug_info = True
    for _n in ["LiteLLM", "litellm", "LiteLLM Router", "LiteLLM Proxy"]:
        logging.getLogger(_n).setLevel(logging.WARNING)

    if not MMQA_DATA_FILE.exists():
        print(f"MMQA data not found: {MMQA_DATA_FILE}")
        return

    all_samples = load_mmqa_data(MMQA_DATA_FILE)
    print(f"Loaded {len(all_samples)} MMQA samples.")
    tables_lookup = (
        load_tables_lookup(MMQA_TABLES_DIR) if MMQA_TABLES_DIR.exists() else {}
    )
    texts_lookup = load_texts_lookup(MMQA_TEXTS_DIR) if MMQA_TEXTS_DIR.exists() else {}
    images_lookup = (
        load_images_lookup(MMQA_IMAGES_DIR) if MMQA_IMAGES_DIR.exists() else {}
    )
    images_files_dir = (
        str(MMQA_IMAGES_FILES_DIR) if MMQA_IMAGES_FILES_DIR.exists() else None
    )

    from evaluation.benchmarks._sampling import select_samples

    valid = select_samples(
        all_samples,
        lambda s: s.get("metadata", {}).get("type", "unknown"),
        BENCHMARK_SIZE,
        mode=SAMPLING_MODE,
    )
    print(f"   Running benchmark on {len(valid)} samples. Backend: Nirvana (eager)")

    from evaluation.benchmarks._checkpoint import (
        checkpoint_path,
        load_done_ids,
        load_all_results,
        append_result,
    )

    if ABLATION_TAG.startswith("codex_medium"):


        _ckpt_dir = Path(_PROJECT_ROOT) / "logs" / "codex_medium"


    else:


        _ckpt_dir = Path(_PROJECT_ROOT) / "logs" / "gpt-5-mini" / "MMQA"
    _ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = checkpoint_path(
        _ckpt_dir, "nirvana_mmqa", model="gpt-5-mini", tag=ABLATION_TAG
    )
    done_ids = load_done_ids(ckpt, id_field="_ckpt_id")
    if done_ids:
        print(f"  [CKPT] Resuming — {len(done_ids)} samples done. (ckpt: {ckpt.name})")
    else:
        print(f"  [CKPT] Fresh run, ckpt: {ckpt.name}")

    results = []
    rl_count = 0
    print(
        f"\n{'ID':<12} | {'Type':<20} | {'Naive':<24} | {'HC':<24} | {'Compiled':<24} | {'CodeTree':<24} | {'Codex':<24} | {'Time':<7}"
    )
    print("-" * 165)

    codex_session = None
    codex_cm = None
    if RUN_CODEX:
        codex_session = "_API_MODE_"  # sentinel; OpenAI Responses API client lazy-init in codex_baseline
        print(f"   Codex baseline: ENABLED via OpenAI Responses API (model={CODEX_MODEL})")

    try:
        for i, s in enumerate(valid):
            full_id = str(s["qid"])
            if full_id in done_ids:
                continue
            qid = full_id[:10]
            question = s["question"]
            metadata = s.get("metadata", {})
            modalities = metadata.get("modalities", ["table"])
            question_type = metadata.get("type", "unknown")
            gold_answers = [
                a["answer"] for a in s.get("answers", []) if a.get("answer")
            ] or [""]
            gold_str = gold_answers[0]

            print(
                f"\nProcessing {i+1}/{len(valid)} (QID: {qid}...) [{question_type}]\n  Q: {question}"
            )

            resolved = resolve_mmqa_context(
                s,
                tables_lookup=tables_lookup,
                texts_lookup=texts_lookup,
                images_lookup=images_lookup,
                images_files_dir=images_files_dir,
            )
            pn, ph, pc, pct, pcx, elapsed, rl, costs, timings = await run_pipeline(
                question, resolved, modalities, question_type, codex=codex_session
            )

            if rl:
                rl_count += 1
                print(
                    f"{qid:<12} | {question_type:<20} | ** RATE-LIMITED ** | {elapsed:.1f}s"
                )
                print("-" * 165)
                if rl_count >= 3:
                    print(f"[ABORT] Quota/rate-limit exhausted ({rl_count} hits). Ckpt preserved; rerun later to resume.")
                    break
                continue

            has_err = (
                pn == "Error"
                or ph == "Error"
                or pc == "Error"
                or pct == "Error"
                or pcx == "Error"
            )
            em_n, em_h, em_c, em_ct, em_cx = (
                exact_match(pn, gold_answers),
                exact_match(ph, gold_answers),
                exact_match(pc, gold_answers),
                exact_match(pct, gold_answers),
                exact_match(pcx, gold_answers),
            )
            f1_n, f1_h, f1_c, f1_ct, f1_cx = (
                max(f1_score(pn, g) for g in gold_answers),
                max(f1_score(ph, g) for g in gold_answers),
                max(f1_score(pc, g) for g in gold_answers),
                max(f1_score(pct, g) for g in gold_answers),
                max(f1_score(pcx, g) for g in gold_answers),
            )
            ln, lh, lc, lct, lcx = (
                llm_semantic_metric(question, gold_answers, pn),
                llm_semantic_metric(question, gold_answers, ph),
                llm_semantic_metric(question, gold_answers, pc),
                llm_semantic_metric(question, gold_answers, pct),
                llm_semantic_metric(question, gold_answers, pcx),
            )

            _result = {
                "_ckpt_id": full_id,
                "qid": s["qid"],
                "question": question,
                "type": question_type,
                "gold": gold_str,
                "pred_naive": pn,
                "pred_hardcoded": ph,
                "pred_compiled": pc,
                "pred_codetree": pct,
                "pred_codex": pcx,
                "time": elapsed,
                "em_naive": em_n,
                "em_hardcoded": em_h,
                "em_compiled": em_c,
                "em_codetree": em_ct,
                "em_codex": em_cx,
                "f1_naive": f1_n,
                "f1_hardcoded": f1_h,
                "f1_compiled": f1_c,
                "f1_codetree": f1_ct,
                "f1_codex": f1_cx,
                "llm_naive": ln["score"],
                "llm_hardcoded": lh["score"],
                "llm_compiled": lc["score"],
                "llm_codetree": lct["score"],
                "llm_codex": lcx["score"],
                "cost_naive": costs["naive"][0],
                "cost_hardcoded": costs["hc"][0],
                "cost_compiled": costs["cp"][0],
                "cost_codetree": costs["ct"][0],
                "cost_codex": costs["codex"][0],
                "cost_codex_exec": costs["codex_exec"][0],
                "cost_codex_tot":  costs["codex_tot"][0],
                "cost_compiled_qp": costs["cp_qp"][0],
                "cost_compiled_codegen": costs["cp_codegen"][0],
                "calls_naive": costs["naive"][1],
                "calls_hardcoded": costs["hc"][1],
                "calls_compiled": costs["cp"][1],
                "calls_codetree": costs["ct"][1],
                "calls_codex": costs["codex"][1],
                "calls_compiled_qp": costs["cp_qp"][1],
                "calls_compiled_codegen": costs["cp_codegen"][1],
                "time_total_naive": timings["naive"][0],
                "time_total_hardcoded": timings["hc"][0],
                "time_total_compiled": timings["cp"][0],
                "time_total_codetree": timings["ct"][0],
                "time_total_codex": timings["codex"][0],
                "time_mapping_naive": timings["naive"][1],
                "time_mapping_hardcoded": timings["hc"][1],
                "time_mapping_compiled": timings["cp"][1],
                "time_mapping_codetree": timings["ct"][1],
                "time_mapping_codex": timings["codex"][1],
                "time_exec_naive": max(0.0, timings["naive"][0] - timings["naive"][1]),
                "time_exec_hardcoded": max(0.0, timings["hc"][0] - timings["hc"][1]),
                "time_exec_compiled": max(0.0, timings["cp"][0] - timings["cp"][1]),
                "time_exec_codetree": max(0.0, timings["ct"][0] - timings["ct"][1]),
                "time_exec_codex": max(0.0, timings["codex"][0] - timings["codex"][1]),
                "has_error": has_err,
            }
            results.append(_result)
            append_result(ckpt, _result)

            print(
                f"{qid:<12} | {question_type:<20} | N={em_n:.0f}/{f1_n:.2f}/{ln['score']} | H={em_h:.0f}/{f1_h:.2f}/{lh['score']} | C={em_c:.0f}/{f1_c:.2f}/{lc['score']} | CT={em_ct:.0f}/{f1_ct:.2f}/{lct['score']} | CX={em_cx:.0f}/{f1_cx:.2f}/{lcx['score']} | {elapsed:.1f}s"
            )
            print(
                f"  Gold: {gold_str}\n  Pred(N): {pn[:80]}  [LLM: {ln['reason']}]\n  Pred(H): {ph[:80]}  [LLM: {lh['reason']}]\n  Pred(C): {pc[:80]}  [LLM: {lc['reason']}]\n  Pred(CT): {pct[:80]}  [LLM: {lct['reason']}]\n  Pred(CX): {pcx[:80]}  [LLM: {lcx['reason']}]"
            )
            if has_err:
                print("  ** HAS ERROR **")
            log_per_sample_timings(
                {
                    "N": (timings["naive"], em_n, f1_n, ln["score"]),
                    "CT": (timings["ct"], em_ct, f1_ct, lct["score"]),
                    "CP": (timings["cp"], em_c, f1_c, lc["score"]),
                    "CX": (timings["codex"], em_cx, f1_cx, lcx["score"]),
                    "HC": (timings["hc"], em_h, f1_h, lh["score"]),
                }
            )
            print("-" * 165)
    finally:
        if codex_cm is not None:
            try:
                codex_cm.__exit__(None, None, None)
            except Exception:
                pass

    if not results:
        print("No results.")
        return

    results = load_all_results(ckpt) or results
    err_count = sum(1 for r in results if r.get("has_error"))
    print(
        f"\n{'='*70}\nNIRVANA BENCHMARK RESULTS - MMQA (N={len(results)}, errors={err_count}, rate_limited={rl_count})\n{'='*70}"
    )
    avg = lambda k: statistics.mean(r[k] for r in results)
    # Cost-only mean: drop samples where cost==0 (lost-tracking / pipeline crashed
    # before cost was assigned). See memory/feedback_failed_samples_excluded.md.
    avg_cost = lambda k: (
        statistics.mean(r[k] for r in results if r[k] > 0)
        if any(r[k] > 0 for r in results)
        else 0.0
    )
    print(
        f"{'Metric':<20} | {'Naive':<12} | {'Hardcoded':<12} | {'Compiled':<12} | {'CodeTree':<12} | {'Codex':<12}"
    )
    print("-" * 100)
    print(
        f"{'Exact Match':<20} | {avg('em_naive'):.4f}       | {avg('em_hardcoded'):.4f}       | {avg('em_compiled'):.4f}       | {avg('em_codetree'):.4f}       | {avg('em_codex'):.4f}"
    )
    print(
        f"{'F1 Score':<20} | {avg('f1_naive'):.4f}       | {avg('f1_hardcoded'):.4f}       | {avg('f1_compiled'):.4f}       | {avg('f1_codetree'):.4f}       | {avg('f1_codex'):.4f}"
    )
    print(
        f"{'LLM Semantic':<20} | {avg('llm_naive'):.4f}       | {avg('llm_hardcoded'):.4f}       | {avg('llm_compiled'):.4f}       | {avg('llm_codetree'):.4f}       | {avg('llm_codex'):.4f}"
    )
    total = lambda k: sum(r[k] for r in results) if results else 0.0
    print(
        f"{'Mapper $ / query':<20} | ${avg_cost('cost_naive'):<11.4f}| ${avg_cost('cost_hardcoded'):<11.4f}| ${avg_cost('cost_compiled'):<11.4f}| ${avg_cost('cost_codetree'):<11.4f}| ${avg_cost('cost_codex'):<11.4f}"
    )
    print(
        f"{'  of which QP':<20} | {'-':<12}| {'-':<12}| ${avg_cost('cost_compiled_qp'):<11.4f}| {'-':<12}| {'-':<12}"
    )
    print(
        f"{'  of which codegen':<20} | {'-':<12}| {'-':<12}| ${avg_cost('cost_compiled_codegen'):<11.4f}| {'-':<12}| {'-':<12}"
    )

    print(

        f"{'  + Codex exec':<20} | {'-':<12} | {'-':<12} | {'-':<12} | {'-':<12} | ${avg_cost('cost_codex_exec'):<11.4f}"

    )

    print(

        f"{'  = Codex total':<20} | {'-':<12} | {'-':<12} | {'-':<12} | {'-':<12} | ${avg_cost('cost_codex_tot'):<11.4f}"

    )
    print(
        f"{'Mapper $ total':<20} | ${total('cost_naive'):<11.4f}| ${total('cost_hardcoded'):<11.4f}| ${total('cost_compiled'):<11.4f}| ${total('cost_codetree'):<11.4f}| ${total('cost_codex'):<11.4f}"
    )
    print(
        f"{'Mapper calls (avg)':<20} | {avg('calls_naive'):<12.2f}| {avg('calls_hardcoded'):<12.2f}| {avg('calls_compiled'):<12.2f}| {avg('calls_codetree'):<12.2f}| {avg('calls_codex'):<12.2f}"
    )
    pipelines = [
        ("Naive", "naive", "naive"),
        ("Hardcoded", "hardcoded", "hardcoded"),
        ("Compiled", "compiled", "compiled"),
        ("CodeTree", "codetree", "codetree"),
        ("Codex", "codex", "codex"),
    ]
    print_time_summary(results, pipelines, label_width=20, cell_width=12)
    print("=" * 100)

    print_per_type_breakdowns(
        results, pipelines, type_key="type", type_col_width=35, cell_width=10
    )

    csv_dir = str(_PROJECT_ROOT / "logs" / "gpt-5-mini" / "MMQA")
    os.makedirs(csv_dir, exist_ok=True)
    csv_path = os.path.join(
        csv_dir,
        f"nirvana_mmqa_results_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    )
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    if ABLATION_TAG.startswith("codex_medium"):

        log_dir = str(_PROJECT_ROOT / "logs" / "codex_medium")

    else:

        log_dir = str(

            _PROJECT_ROOT / "logs" / ("ablation" if ABLATION_TAG else "gpt-5-mini") / "MMQA"

        )
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    _log_tag_suffix = f"__{ABLATION_TAG}" if ABLATION_TAG else ""
    with open(
        os.path.join(log_dir, f"nirvana_mmqa{_log_tag_suffix}_{ts}.log"),
        "w",
        encoding="utf-8",
        errors="replace",
    ) as f:
        orig_out, orig_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(sys.stdout, f), Tee(sys.stderr, f)
        try:
            asyncio.run(run_benchmark())
        finally:
            sys.stdout, sys.stderr = orig_out, orig_err
