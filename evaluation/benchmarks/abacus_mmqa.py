# benchmarks/abacus_mmqa.py
"""
Run 30 MMQA samples (no images) with the FULL O-pipeline
(Planner -> Optimizer -> PZ Compiler), using Palimpzest .run()
without the Abacus optimizer.

Flow identical to main.py except:
  - BENCHMARK_SIZE = 30
  - Skip image-only questions (ImageQ, ImageListQ)
  - PZ execution uses dataset.run() (no optimizer)
"""

import asyncio, json, time, os, sys, datetime, re, string, csv, collections, random
import statistics
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from openai import OpenAI
from dotenv import load_dotenv
import palimpzest as pz

from agents import Runner
from method.agent import planner_agent
from evaluation.benchmarks._judge import llm_semantic_metric
from evaluation.benchmarks._timing import (
    log_per_sample_timings,
    print_per_type_breakdowns,
    print_time_summary,
)
from method.optimizer import decompose_with_openai
from method.pz_compiler import (
    build_dynamic_dataflow,
    resolve_mmqa_context,
)
from method.smart_mapper import build_compiled_dataflow, query_parse, verify_bridges
from method.mapper_cost_tracker import track_costs, track_full_costs
from backends.pz.adapter import PZAdapter
from method.naive_baseline import build_naive_dataflow
from evaluation.codetree_baseline import build_codetree_dataflow
from evaluation.codex_baseline import build_codex_dataflow

_pz_adapter = PZAdapter(dataset="mmqa")
from method.pz_hotfixes import (
    apply_all as _apply_all_hotfixes,
    litellm_diag_count as _litellm_diag_count,
)

_apply_all_hotfixes()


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
BENCHMARK_SIZE = 300

# When True, Hardcoded pipeline receives entity_matches and implicit_subjects
# (same info as Compiled). When False, HC gets only question + column names.
HC_USE_ENTITY_AND_ITSD = False

# When True, Compiled pipeline runs Query Parser before Phase A to discover
# entity groundings and bridge entities via LLM (replaces rule-based ITSD).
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

# --- Pipeline toggles: enable/disable each baseline independently ---
RUN_NAIVE = False
RUN_CODETREE = False
RUN_COMPILED = False
RUN_HARDCODED = False
RUN_CODEX = True

# "stratified" = balanced per question type (paper runs).
# "sequential" = first BENCHMARK_SIZE samples in dataset order (fast debug).
SAMPLING_MODE = "stratified"
CODEX_MODEL = os.getenv("CODEX_MODEL", "gpt-5.1-codex-mini")


# ==============================================================================
# Data Loading (same as main.py)
# ==============================================================================


def load_mmqa_data(jsonl_path: Path) -> list:
    """Load MMQA dev set from JSONL file."""
    samples = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def load_tables_lookup(tables_dir: Path) -> dict:
    lookup = {}
    for filename in [
        "tables.jsonl",
        "multimodalqa_final_dataset_pipeline_camera_ready_MMQA_tables.jsonl",
    ]:
        tables_file = tables_dir / filename
        if tables_file.exists():
            with open(tables_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        t = json.loads(line)
                        tid = t.get("id", t.get("uid", ""))
                        table_data = t.get("table", {})
                        header = table_data.get("header", [])
                        table_rows = table_data.get("table_rows", [])
                        normalized_rows = []
                        for row in table_rows:
                            normalized_row = []
                            for cell in row:
                                if isinstance(cell, dict):
                                    normalized_row.append(cell.get("text", ""))
                                else:
                                    normalized_row.append(str(cell))
                            normalized_rows.append(normalized_row)
                        lookup[tid] = {
                            "header": header,
                            "rows": normalized_rows,
                            "title": t.get("title", ""),
                        }
            break
    return lookup


def load_texts_lookup(texts_dir: Path) -> dict:
    lookup = {}
    for filename in [
        "texts.jsonl",
        "multimodalqa_final_dataset_pipeline_camera_ready_MMQA_texts.jsonl",
    ]:
        texts_file = texts_dir / filename
        if texts_file.exists():
            with open(texts_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        t = json.loads(line)
                        tid = t.get("id", t.get("uid", ""))
                        text = t.get("text", t.get("content", ""))
                        if isinstance(text, list):
                            text = "\n".join(text)
                        lookup[tid] = text
            break
    return lookup


def load_images_lookup(images_dir: Path) -> dict:
    lookup = {}
    for filename in [
        "images.jsonl",
        "multimodalqa_final_dataset_pipeline_camera_ready_MMQA_images.jsonl",
    ]:
        images_file = images_dir / filename
        if images_file.exists():
            with open(images_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        img = json.loads(line)
                        iid = img.get("id", "")
                        if iid:
                            lookup[iid] = {
                                "title": img.get("title", ""),
                                "url": img.get("url", ""),
                                "path": img.get("path", f"{iid}.jpg"),
                            }
            break
    return lookup


# ==============================================================================
# Evaluation Metrics (same as main.py)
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


def exact_match(pred: str, golds: list) -> float:
    pn = normalize_answer(pred)
    return 1.0 if any(normalize_answer(g) == pn for g in golds) else 0.0


# ==============================================================================
# Pipelines (same O-flow as main.py, but with Abacus optimizer)
# ==============================================================================


def _extract_answer(output) -> str:
    df = output.to_df(cols=["answer"])
    if df is not None and len(df) > 0 and "answer" in df.columns:
        return str(df.iloc[0]["answer"])
    df = output.to_df()
    if df is not None and len(df) > 0:
        return str(df.iloc[0, -1])
    return "Error"


_TRUNCATE_COLS = {"text_content", "context", "image_content_b64"}
_TRUNCATE_LEN = 80


def _log_execution_result(label: str, output, pipeline_path: str):
    try:
        # Use to_df(cols=...) to avoid PZ Schema attribute errors on join output
        try:
            cols = [f.name for f in output.schema.fields]
        except Exception:
            cols = None
        df = output.to_df(cols=cols) if cols else output.to_df()
        if df is None or len(df) == 0:
            print(f"  [{label}] pipeline={pipeline_path} | (empty result)")
            return

        display_df = df.copy()
        for col in _TRUNCATE_COLS & set(display_df.columns):
            display_df[col] = display_df[col].astype(str).str[:_TRUNCATE_LEN]

        print(
            f"  [{label}] pipeline={pipeline_path} | {len(df)} row(s), cols={list(df.columns)}"
        )
        print(display_df.to_string(index=False))

        if "answer" in df.columns:
            print(f"  [{label}] answer = {df.iloc[0]['answer']!r}")
    except Exception as e:
        print(f"  [{label}] (failed to log result: {e})")


# --- Abacus optimizer: LLM judge validator + MaxQuality policy ---
_abacus_validator = pz.Validator(model=pz.Model.GPT_5_MINI)


def _abacus_config():
    """Config passed to optimize_and_run(). Abacus uses this + validator to
    sample physical operators and find the optimal execution plan."""
    return pz.QueryProcessorConfig(
        policy=pz.MaxQuality(),
        available_models=[pz.Model.GPT_5_MINI],
        max_workers=8,
        join_parallelism=2,
        verbose=True,
        progress=False,
    )


def _is_rate_limit_error(exc: Exception) -> bool:
    """Detect OpenAI 429 OR Codex SDK ChatGPT quota errors."""
    from evaluation.codex_baseline import is_codex_quota_error
    return is_codex_quota_error(exc)


async def run_pipeline_optimized(
    question, resolved_context, modalities, question_type, verbose=False, codex=None
):
    """Run Compiled (Phase A+B), Hardcoded, Naive, CodeTree, and Codex pipelines.
    Returns (hardcoded_answer, compiled_answer, naive_answer, codetree_answer,
    codex_answer, elapsed, hit_rate_limit, costs).
    `codex` is an open Codex SDK session; if None, Codex pipeline is skipped.
    """
    t0 = time.perf_counter()
    hardcoded_answer = "Error"
    compiled_answer = "Error"
    naive_answer = "Error"
    codetree_answer = "Error"
    codex_answer = "Error"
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
    _run_config = pz.QueryProcessorConfig(
        available_models=[pz.Model.GPT_5_MINI],
        max_workers=8,
        join_parallelism=2,
    )
    try:
        # --- Extract schema info: column names, text count, image titles ---
        # These are passed to Phase A so the planner knows what data is available.
        _table_cols = []
        if resolved_context.get("table_rows"):
            _table_cols = [
                k
                for k in resolved_context["table_rows"][0].keys()
                if k not in ("question", "row_index")
            ]
        _text_count = len(resolved_context.get("text_docs", []))
        _image_titles = [
            d.get("title", "") for d in resolved_context.get("image_docs", [])
        ]

        # --- Entity Retrieval + ITSD (only needed for HC with entity info) ---
        _entity_matches = {}
        _implicit_subjects = []
        if HC_USE_ENTITY_AND_ITSD:
            _table_title = resolved_context.get("table_title", "")
            if resolved_context.get("table_rows") and _table_cols:
                q_lower = question.lower()

                # Stage 1: find cell values that appear in the question
                for row in resolved_context["table_rows"]:
                    for col in _table_cols:
                        val = str(row.get(col, "")).strip()
                        if len(val) > 2 and val.lower() in q_lower:
                            _entity_matches.setdefault(col, set()).add(val)

                _entity_matches = {k: sorted(v) for k, v in _entity_matches.items()}

                # Stage 2: extract entity candidates from question text
                _capitalized = re.findall(
                    r"\b([A-Z\u00C0-\u017E][a-z\u00E0-\u017E]+(?:\s+[A-Z\u00C0-\u017E][a-z\u00E0-\u017E]+)*)\b",
                    question,
                )
                _abbrev_names = re.findall(
                    r"\b((?:[A-Z\u00C0-\u017E]\.)+\s*[A-Z\u00C0-\u017E][a-z\u00E0-\u017E]+(?:\s+[A-Z\u00C0-\u017E][a-z\u00E0-\u017E]+)*)\b",
                    question,
                )
                _capitalized.extend(_abbrev_names)
                _stopwords = {
                    "What",
                    "When",
                    "Where",
                    "Who",
                    "How",
                    "Which",
                    "The",
                    "Did",
                    "Does",
                    "Was",
                    "Were",
                    "Is",
                    "Are",
                    "In",
                    "At",
                    "On",
                    "For",
                    "And",
                    "That",
                    "With",
                }
                _candidates = {
                    e for e in _capitalized if len(e) > 2 and e not in _stopwords
                }
                _quoted = re.findall(r"['\"](.+?)['\"]", question)
                _candidates.update(q for q in _quoted if len(q) > 2)

                # Candidates not matched to any cell → check against table title
                _all_matched_vals = set()
                for vals in _entity_matches.values():
                    _all_matched_vals.update(v.lower() for v in vals)

                _title_lower = _table_title.lower() if _table_title else ""
                for ent in _candidates:
                    if ent.lower() not in _all_matched_vals:
                        if _title_lower and ent.lower() in _title_lower:
                            _implicit_subjects.append(ent)

            if _implicit_subjects:
                print(
                    f"  [ITSD] table_title={_table_title!r}, implicit_subjects={_implicit_subjects}"
                )

        # --- Naive LLM baseline (single-shot, official PZ docs only) ---
        _t = time.perf_counter()
        if RUN_NAIVE:
            try:
                with track_costs() as _c:
                    naive_ds = build_naive_dataflow(
                        question,
                        resolved_context,
                        dataset="mmqa",
                        model="gpt-5-mini",
                    )
                cost_naive, calls_naive, time_mapping_naive = (
                    _c.total_usd,
                    _c.calls,
                    _c.elapsed_sec,
                )
                naive_output = await asyncio.to_thread(
                    naive_ds.run,
                    config=_run_config,
                    max_quality=False,
                )
                _log_execution_result("NAIVE", naive_output, "naive")
                naive_answer = _extract_answer(naive_output)
            except Exception as e:
                print(f"  [NAIVE] {type(e).__name__}: {e}")
                naive_answer = "Error"
                if _is_rate_limit_error(e):
                    hit_rate_limit = True
        else:
            naive_answer = "Skipped"

        time_total_naive = time.perf_counter() - _t
        time_exec_naive = max(0.0, time_total_naive - time_mapping_naive)
        if RUN_NAIVE:
            print(
                f"  [NAIVE] mapper cost=${cost_naive:.4f} over {calls_naive} call(s), mapping={time_mapping_naive:.1f}s, exec={time_exec_naive:.1f}s, total={time_total_naive:.1f}s"
            )

        # --- CodeTree baseline (tree search, official PZ docs only) ---
        _t = time.perf_counter()
        if RUN_CODETREE:
            try:
                with track_costs() as _c:
                    ct_ds = build_codetree_dataflow(
                        question,
                        resolved_context,
                        dataset="mmqa",
                        model="gpt-5-mini",
                        max_depth=3,
                        max_iters=10,
                        num_strategies=5,
                    )
                cost_ct, calls_ct, time_mapping_ct = (
                    _c.total_usd,
                    _c.calls,
                    _c.elapsed_sec,
                )
                ct_output = await asyncio.to_thread(
                    ct_ds.run,
                    config=_run_config,
                    max_quality=False,
                )
                _log_execution_result("CODETREE", ct_output, "codetree")
                codetree_answer = _extract_answer(ct_output)
            except Exception as e:
                print(f"  [CODETREE] {type(e).__name__}: {e}")
                codetree_answer = "Error"
                if _is_rate_limit_error(e):
                    hit_rate_limit = True
        else:
            codetree_answer = "Skipped"

        time_total_ct = time.perf_counter() - _t
        time_exec_ct = max(0.0, time_total_ct - time_mapping_ct)
        if RUN_CODETREE:
            print(
                f"  [CODETREE] mapper cost=${cost_ct:.4f} over {calls_ct} call(s), mapping={time_mapping_ct:.1f}s, exec={time_exec_ct:.1f}s, total={time_total_ct:.1f}s"
            )

        # --- Compiled pipeline (Phase A + B, split QP / codegen) ---
        _t = time.perf_counter()
        time_mapping_cp_qp = time_mapping_cp_codegen = 0.0
        # Per-agent breakdown for paper Figure (set when phase_timings captured)
        time_cp_entity_grounding = 0.0
        time_cp_bridge_verify = 0.0
        time_cp_phase_b = 0.0
        time_cp_phase_c = 0.0
        if RUN_COMPILED:
            try:
                qa = None
                if USE_QUERY_PARSER:
                    # Phase A.1: entity grounding
                    _t_eg = time.perf_counter()
                    with track_costs() as _qp_eg:
                        qa = query_parse(question, resolved_context, model="gpt-5-mini")
                    time_cp_entity_grounding = time.perf_counter() - _t_eg

                    # Phase A.2: bridge verification (conditional)
                    _t_bv = time.perf_counter()
                    with track_costs() as _qp_bv:
                        if qa.get("bridge_entities") and resolved_context.get(
                            "text_docs"
                        ):
                            qa["bridge_entities"] = verify_bridges(
                                qa["bridge_entities"],
                                resolved_context.get("text_docs", []),
                                question,
                                model="gpt-5-mini",
                            )
                    time_cp_bridge_verify = time.perf_counter() - _t_bv

                    cost_cp_qp = _qp_eg.total_usd + _qp_bv.total_usd
                    calls_cp_qp = _qp_eg.calls + _qp_bv.calls
                    time_mapping_cp_qp = _qp_eg.elapsed_sec + _qp_bv.elapsed_sec

                _phase_timings = {}
                with track_costs() as _c:
                    cp_ds = build_compiled_dataflow(
                        question,
                        resolved_context,
                        adapter=_pz_adapter,
                        use_query_parser=USE_QUERY_PARSER,
                        query_analysis=qa,
                        use_logic_plan=USE_LOGIC_PLAN,
                        use_reference_doc=USE_REFERENCE_DOC,
                        phase_timings=_phase_timings,
                    )
                cost_cp_codegen, calls_cp_codegen, time_mapping_cp_codegen = (
                    _c.total_usd,
                    _c.calls,
                    _c.elapsed_sec,
                )
                time_cp_phase_b = float(_phase_timings.get("phase_b", 0.0) or 0.0)
                time_cp_phase_c = float(_phase_timings.get("phase_c", 0.0) or 0.0)
                time_mapping_cp = time_mapping_cp_qp + time_mapping_cp_codegen
                cost_cp = cost_cp_qp + cost_cp_codegen
                calls_cp = calls_cp_qp + calls_cp_codegen

                cp_output = await asyncio.to_thread(
                    cp_ds.run,
                    config=_run_config,
                    max_quality=False,
                )
                _log_execution_result("COMPILED", cp_output, "compiled")
                compiled_answer = _extract_answer(cp_output)
            except Exception as e:
                print(f"  [COMPILED] {type(e).__name__}: {e}")
                compiled_answer = "Error"
                if _is_rate_limit_error(e):
                    hit_rate_limit = True
        else:
            compiled_answer = "Skipped"

        time_total_cp = time.perf_counter() - _t
        time_exec_cp = max(0.0, time_total_cp - time_mapping_cp)
        if RUN_COMPILED:
            print(
                f"  [COMPILED] mapper cost=QP ${cost_cp_qp:.4f}/{calls_cp_qp} + codegen ${cost_cp_codegen:.4f}/{calls_cp_codegen} = total ${cost_cp:.4f}/{calls_cp}, mapping={time_mapping_cp:.1f}s, exec={time_exec_cp:.1f}s, total={time_total_cp:.1f}s"
            )
            print(
                f"  [COMPILED per-agent] entity={time_cp_entity_grounding:.1f}s "
                f"bridge={time_cp_bridge_verify:.1f}s "
                f"plan={time_cp_phase_b:.1f}s "
                f"codegen={time_cp_phase_c:.1f}s"
            )

        # --- Codex Baseline (5th pipeline) ---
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
                        backend="pz",
                        dataset="mmqa",
                        codex=codex,
                        model=CODEX_MODEL,
                    )
                    calls_codex = 1
                    codex_output = await asyncio.to_thread(
                        codex_ds.run,
                        config=_run_config,
                        max_quality=False,
                    )
                    _log_execution_result("CODEX", codex_output, "codex")
                    codex_answer = _extract_answer(codex_output)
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
        else:
            codex_answer = "Skipped"
        time_total_codex = time.perf_counter() - _t
        time_exec_codex = max(0.0, time_total_codex - time_mapping_codex)
        if RUN_CODEX and codex is not None:
            print(
                f"  [CODEX] mapper cost=${cost_codex:.4f} (1 call) + exec ${cost_codex_exec:.4f} = total ${cost_codex_tot:.4f}, mapping={time_mapping_codex:.1f}s, exec={time_exec_codex:.1f}s, total={time_total_codex:.1f}s"
            )

        # --- Hardcoded pipeline (needs Planner + Optimizer for pz_directives) ---
        _t = time.perf_counter()
        if RUN_HARDCODED:
            try:
                with track_costs() as _c:
                    raw_plan = (await Runner.run(planner_agent, question)).final_output
                    _hc_optimizer_kwargs = dict(
                        question=question,
                        allowed_agents=[
                            "Planner",
                            "Researcher",
                            "Analyst",
                            "Critic",
                            "Synthesizer",
                        ],
                        modalities=modalities,
                        question_type=question_type,
                        table_columns=_table_cols,
                        text_doc_count=_text_count,
                        image_doc_titles=_image_titles,
                    )
                    if HC_USE_ENTITY_AND_ITSD:
                        _hc_optimizer_kwargs["entity_matches"] = _entity_matches
                        _hc_optimizer_kwargs["implicit_subjects"] = _implicit_subjects
                    refined_plan, _ = decompose_with_openai(
                        raw_plan, **_hc_optimizer_kwargs
                    )
                    hardcoded_plan = {
                        k: v
                        for k, v in refined_plan.items()
                        if k not in ("pz_pipeline",)
                    }
                    hc_ds, _ = build_dynamic_dataflow(
                        question,
                        resolved_context,
                        hardcoded_plan,
                        implicit_subjects=(
                            _implicit_subjects if HC_USE_ENTITY_AND_ITSD else None
                        ),
                    )
                cost_hc, calls_hc, time_mapping_hc = (
                    _c.total_usd,
                    _c.calls,
                    _c.elapsed_sec,
                )
                hc_output = await asyncio.to_thread(
                    hc_ds.run,
                    config=_run_config,
                    max_quality=False,
                )
                _log_execution_result("HC", hc_output, "hardcoded")
                hardcoded_answer = _extract_answer(hc_output)
            except Exception as e:
                print(f"  [HC] {type(e).__name__}: {e}")
                hardcoded_answer = "Error"
                if _is_rate_limit_error(e):
                    hit_rate_limit = True
        else:
            hardcoded_answer = "Skipped"
        time_total_hc = time.perf_counter() - _t
        time_exec_hc = max(0.0, time_total_hc - time_mapping_hc)
        if RUN_HARDCODED:
            print(
                f"  [HC] mapper cost=${cost_hc:.4f} over {calls_hc} call(s), mapping={time_mapping_hc:.1f}s, exec={time_exec_hc:.1f}s, total={time_total_hc:.1f}s"
            )

    except Exception as e:
        print(f"  [FATAL] unexpected error: {type(e).__name__}: {e}")
        import traceback

        traceback.print_exc()
        if _is_rate_limit_error(e):
            hit_rate_limit = True

    elapsed = time.perf_counter() - t0
    return (
        hardcoded_answer,
        compiled_answer,
        naive_answer,
        codetree_answer,
        codex_answer,
        elapsed,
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
            "cp_entity_grounding": time_cp_entity_grounding,
            "cp_bridge_verify": time_cp_bridge_verify,
            "cp_phase_b": time_cp_phase_b,
            "cp_phase_c": time_cp_phase_c,
        },
    )


# ==============================================================================
# Main Benchmark Loop
# ==============================================================================


async def run_benchmark():
    load_dotenv()

    import logging
    import litellm

    litellm.suppress_debug_info = True
    for _name in ["LiteLLM", "litellm", "LiteLLM Router", "LiteLLM Proxy"]:
        logging.getLogger(_name).setLevel(logging.WARNING)

    if os.environ.get("DEBUG_LITELLM"):
        for logger_name in ["palimpzest.query.generators.generators", "LiteLLM"]:
            _lg = logging.getLogger(logger_name)
            _lg.setLevel(logging.DEBUG)
            _lg.addHandler(logging.StreamHandler(sys.stdout))
        print("LiteLLM/PZ debug mode enabled (DEBUG_LITELLM=1)")

    if not MMQA_DATA_FILE.exists():
        print(f"MMQA data not found: {MMQA_DATA_FILE}")
        print(f"   Please place the MMQA dataset files in data/MMQA/")
        return

    # Load MMQA data
    all_samples = load_mmqa_data(MMQA_DATA_FILE)
    print(f"Loaded {len(all_samples)} MMQA samples.")

    # Load lookup tables
    tables_lookup = {}
    texts_lookup = {}
    images_lookup = {}

    if MMQA_TABLES_DIR.exists():
        tables_lookup = load_tables_lookup(MMQA_TABLES_DIR)
        print(f"   Loaded {len(tables_lookup)} tables")
    else:
        print(f"   Tables directory not found: {MMQA_TABLES_DIR}")

    if MMQA_TEXTS_DIR.exists():
        texts_lookup = load_texts_lookup(MMQA_TEXTS_DIR)
        print(f"   Loaded {len(texts_lookup)} text documents")
    else:
        print(f"   Texts directory not found: {MMQA_TEXTS_DIR}")

    if MMQA_IMAGES_DIR.exists():
        images_lookup = load_images_lookup(MMQA_IMAGES_DIR)
        images_files_dir = (
            str(MMQA_IMAGES_FILES_DIR) if MMQA_IMAGES_FILES_DIR.exists() else None
        )
        print(f"   Loaded {len(images_lookup)} image metadata entries")
    else:
        images_files_dir = None
        print(f"   Images directory not found: {MMQA_IMAGES_DIR}")

    # Sample selection — controlled by SAMPLING_MODE constant at the top of this file.
    from evaluation.benchmarks._sampling import select_samples

    valid_samples = select_samples(
        all_samples,
        lambda s: s.get("metadata", {}).get("type", "unknown"),
        BENCHMARK_SIZE,
        mode=SAMPLING_MODE,
    )
    print(
        f"   Running benchmark on {len(valid_samples)} samples (mode={SAMPLING_MODE})..."
    )
    print(f"   Using PZ .run() (no Abacus optimizer)")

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
        _ckpt_dir, "abacus_mmqa", model="gpt-5-mini", tag=ABLATION_TAG
    )
    done_ids = load_done_ids(ckpt, id_field="_ckpt_id")
    if done_ids:
        print(f"  [CKPT] Resuming — {len(done_ids)} samples done. (ckpt: {ckpt.name})")
    else:
        print(f"  [CKPT] Fresh run, ckpt: {ckpt.name}")

    results = []
    rate_limit_count = 0

    print(
        f"\n{'ID':<12} | {'Type':<20} | {'Hardcoded':<24} | {'Compiled':<24} | {'Naive':<24} | {'CodeTree':<24} | {'Codex':<24} | {'Time':<7}"
    )
    print("-" * 175)

    # Open one Codex SDK session for the whole run.
    codex_session = None
    codex_cm = None
    if RUN_CODEX:
        codex_session = "_API_MODE_"  # sentinel; OpenAI Responses API client lazy-init in codex_baseline
        print(f"   Codex baseline: ENABLED via OpenAI Responses API (model={CODEX_MODEL})")

    for i, s in enumerate(valid_samples):
        full_id = str(s["qid"])
        if full_id in done_ids:
            continue
        qid = full_id[:10]
        question = s["question"]
        metadata = s.get("metadata", {})
        modalities = metadata.get("modalities", ["table"])
        question_type = metadata.get("type", "unknown")

        # Extract gold answers
        gold_answers = [a["answer"] for a in s.get("answers", []) if a.get("answer")]
        if not gold_answers:
            gold_answers = [""]
        gold_str = gold_answers[0]

        print(
            f"\nProcessing {i+1}/{len(valid_samples)} (QID: {qid}...) [{question_type}]"
            f"\n  Q: {question}"
        )

        # Stage 1: Relational join by IDs
        resolved = resolve_mmqa_context(
            s,
            tables_lookup=tables_lookup,
            texts_lookup=texts_lookup,
            images_lookup=images_lookup,
            images_files_dir=images_files_dir,
        )

        # Stage 2: Compiled + Hardcoded + Naive + CodeTree + Codex pipelines
        (
            pred_hc,
            pred_cp,
            pred_naive,
            pred_ct,
            pred_codex,
            time_o,
            hit_rate_limit,
            costs,
            timings,
        ) = await run_pipeline_optimized(
            question,
            resolved,
            modalities,
            question_type,
            verbose=False,
            codex=codex_session,
        )

        # Skip ONLY on real OpenAI 429 rate limit
        if hit_rate_limit:
            rate_limit_count += 1
            print(
                f"{qid:<12} | {question_type:<20} | ** RATE-LIMITED (429) ** | {time_o:.1f}s"
                f"\n  Q: {question}"
                f"\n  Pred(H): {pred_hc}  Pred(C): {pred_cp}  Pred(N): {pred_naive}  Pred(CT): {pred_ct}  Pred(CX): {pred_codex}"
            )
            print("-" * 100)
            if rate_limit_count >= 3:
                print(f"[ABORT] Quota/rate-limit exhausted ({rate_limit_count} hits). Ckpt preserved; rerun later to resume.")
                break
            continue

        # "Error" from non-rate-limit causes scores 0 (not skipped).
        # "Skipped" means the baseline was disabled via RUN_* toggle — ignore it.
        has_error = any(
            p == "Error" for p in (pred_hc, pred_cp, pred_naive, pred_ct, pred_codex)
        )

        em_hc = exact_match(pred_hc, gold_answers)
        em_cp = exact_match(pred_cp, gold_answers)
        em_naive = exact_match(pred_naive, gold_answers)
        em_ct = exact_match(pred_ct, gold_answers)
        em_codex = exact_match(pred_codex, gold_answers)
        f1_hc = max(f1_score(pred_hc, g) for g in gold_answers)
        f1_cp = max(f1_score(pred_cp, g) for g in gold_answers)
        f1_naive = max(f1_score(pred_naive, g) for g in gold_answers)
        f1_ct = max(f1_score(pred_ct, g) for g in gold_answers)
        f1_codex = max(f1_score(pred_codex, g) for g in gold_answers)

        llm_hc = llm_semantic_metric(
            question, gold_answers, pred_hc, skip_marker="Skipped"
        )
        llm_cp = llm_semantic_metric(
            question, gold_answers, pred_cp, skip_marker="Skipped"
        )
        llm_naive = llm_semantic_metric(
            question, gold_answers, pred_naive, skip_marker="Skipped"
        )
        llm_ct = llm_semantic_metric(
            question, gold_answers, pred_ct, skip_marker="Skipped"
        )
        llm_codex = llm_semantic_metric(
            question, gold_answers, pred_codex, skip_marker="Skipped"
        )

        _result = {
            "_ckpt_id": full_id,
            "qid": s["qid"],
            "question": question,
            "type": question_type,
            "modalities": json.dumps(modalities),
            "gold": gold_str,
            "pred_hardcoded": pred_hc,
            "pred_compiled": pred_cp,
            "pred_naive": pred_naive,
            "pred_codetree": pred_ct,
            "pred_codex": pred_codex,
            "time": time_o,
            "em_hardcoded": em_hc,
            "em_compiled": em_cp,
            "f1_hardcoded": f1_hc,
            "f1_compiled": f1_cp,
            "llm_hardcoded": llm_hc["score"],
            "llm_compiled": llm_cp["score"],
            "em_naive": em_naive,
            "f1_naive": f1_naive,
            "llm_naive": llm_naive["score"],
            "em_codetree": em_ct,
            "f1_codetree": f1_ct,
            "llm_codetree": llm_ct["score"],
            "em_codex": em_codex,
            "f1_codex": f1_codex,
            "llm_codex": llm_codex["score"],
            "llm_reason_hc": llm_hc["reason"],
            "llm_reason_cp": llm_cp["reason"],
            "llm_reason_naive": llm_naive["reason"],
            "llm_reason_ct": llm_ct["reason"],
            "llm_reason_codex": llm_codex["reason"],
            "cost_naive": costs["naive"][0],
            "cost_hardcoded": costs["hc"][0],
            "cost_compiled": costs["cp"][0],
            "cost_codetree": costs["ct"][0],
            "cost_codex": costs["codex"][0],
                "cost_codex_exec": costs["codex_exec"][0],
                "cost_codex_tot":  costs["codex_tot"][0],
            "cost_compiled_qp": costs["cp_qp"][0],
            "cost_compiled_codegen": costs["cp_codegen"][0],
            "time_cp_entity_grounding": timings.get("cp_entity_grounding", 0.0),
            "time_cp_bridge_verify": timings.get("cp_bridge_verify", 0.0),
            "time_cp_phase_b": timings.get("cp_phase_b", 0.0),
            "time_cp_phase_c": timings.get("cp_phase_c", 0.0),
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
            "has_error": has_error,
        }
        results.append(_result)
        append_result(ckpt, _result)

        if has_error:
            print(
                f"{qid:<12} | {question_type:<20} | EM={em_hc:.0f} F1={f1_hc:.2f} LLM={llm_hc['score']} | EM={em_cp:.0f} F1={f1_cp:.2f} LLM={llm_cp['score']} | EM={em_naive:.0f} F1={f1_naive:.2f} LLM={llm_naive['score']} | EM={em_ct:.0f} F1={f1_ct:.2f} LLM={llm_ct['score']} | EM={em_codex:.0f} F1={f1_codex:.2f} LLM={llm_codex['score']} | {time_o:.1f}s  ** HAS ERROR **"
                f"\n  Q: {question}"
                f"\n  Gold: {gold_str}"
                f"\n  Pred(H): {pred_hc}  Pred(C): {pred_cp}  Pred(N): {pred_naive}  Pred(CT): {pred_ct}  Pred(CX): {pred_codex}"
            )
        else:
            print(
                f"{qid:<12} | {question_type:<20} | EM={em_hc:.0f} F1={f1_hc:.2f} LLM={llm_hc['score']} | EM={em_cp:.0f} F1={f1_cp:.2f} LLM={llm_cp['score']} | EM={em_naive:.0f} F1={f1_naive:.2f} LLM={llm_naive['score']} | EM={em_ct:.0f} F1={f1_ct:.2f} LLM={llm_ct['score']} | EM={em_codex:.0f} F1={f1_codex:.2f} LLM={llm_codex['score']} | {time_o:.1f}s"
                f"\n  Q: {question}"
                f"\n  Gold: {gold_str}"
                f"\n  Pred(H): {pred_hc}  [LLM: {llm_hc['reason']}]"
                f"\n  Pred(C): {pred_cp}  [LLM: {llm_cp['reason']}]"
                f"\n  Pred(N): {pred_naive}  [LLM: {llm_naive['reason']}]"
                f"\n  Pred(CT): {pred_ct}  [LLM: {llm_ct['reason']}]"
                f"\n  Pred(CX): {pred_codex}  [LLM: {llm_codex['reason']}]"
            )
        log_per_sample_timings(
            {
                "N": (timings["naive"], em_naive, f1_naive, llm_naive["score"]),
                "CT": (timings["ct"], em_ct, f1_ct, llm_ct["score"]),
                "CP": (timings["cp"], em_cp, f1_cp, llm_cp["score"]),
                "CX": (timings["codex"], em_codex, f1_codex, llm_codex["score"]),
                "HC": (timings["hc"], em_hc, f1_hc, llm_hc["score"]),
            }
        )
        print("-" * 100)

    if not results:
        print("No results generated.")
        return

    # Summary
    avg_time = statistics.mean([r["time"] for r in results])
    avg_em_hc = statistics.mean([r["em_hardcoded"] for r in results])
    avg_em_cp = statistics.mean([r["em_compiled"] for r in results])
    avg_f1_hc = statistics.mean([r["f1_hardcoded"] for r in results])
    avg_f1_cp = statistics.mean([r["f1_compiled"] for r in results])
    avg_llm_hc = statistics.mean([r["llm_hardcoded"] for r in results])
    avg_llm_cp = statistics.mean([r["llm_compiled"] for r in results])
    avg_em_naive = statistics.mean([r["em_naive"] for r in results])
    avg_f1_naive = statistics.mean([r["f1_naive"] for r in results])
    avg_llm_naive = statistics.mean([r["llm_naive"] for r in results])
    avg_em_ct = statistics.mean([r["em_codetree"] for r in results])
    avg_f1_ct = statistics.mean([r["f1_codetree"] for r in results])
    avg_llm_ct = statistics.mean([r["llm_codetree"] for r in results])
    avg_em_codex = statistics.mean([r["em_codex"] for r in results])
    avg_f1_codex = statistics.mean([r["f1_codex"] for r in results])
    avg_llm_codex = statistics.mean([r["llm_codex"] for r in results])
    results = load_all_results(ckpt) or results
    total_questions = len(results)
    error_count = sum(1 for r in results if r.get("has_error"))
    print("\n" + "=" * 60)
    print(
        f"ABACUS BENCHMARK RESULTS - MMQA (N={total_questions}, pipeline_errors={error_count}, rate_limited_skipped={rate_limit_count})"
    )
    print("=" * 60)
    print(
        f"{'Metric':<20} | {'Hardcoded':<12} | {'Compiled':<12} | {'Naive':<12} | {'CodeTree':<12} | {'Codex':<12}"
    )
    print("-" * 100)
    print(
        f"{'Time (sec)':<20} | {avg_time:<12.2f} | {'--':<12} | {'--':<12} | {'--':<12} | {'--':<12}"
    )
    print(
        f"{'Exact Match':<20} | {avg_em_hc:<12.4f} | {avg_em_cp:<12.4f} | {avg_em_naive:<12.4f} | {avg_em_ct:<12.4f} | {avg_em_codex:<12.4f}"
    )
    print(
        f"{'F1 Score':<20} | {avg_f1_hc:<12.4f} | {avg_f1_cp:<12.4f} | {avg_f1_naive:<12.4f} | {avg_f1_ct:<12.4f} | {avg_f1_codex:<12.4f}"
    )
    print(
        f"{'LLM Semantic':<20} | {avg_llm_hc:<12.4f} | {avg_llm_cp:<12.4f} | {avg_llm_naive:<12.4f} | {avg_llm_ct:<12.4f} | {avg_llm_codex:<12.4f}"
    )
    avg = lambda k: statistics.mean(r[k] for r in results) if results else 0.0
    # Cost-only mean: drop samples where cost==0 (lost-tracking / pipeline crashed
    # before cost was assigned). See memory/feedback_failed_samples_excluded.md.
    avg_cost = lambda k: (
        statistics.mean(r[k] for r in results if r[k] > 0)
        if any(r[k] > 0 for r in results)
        else 0.0
    )
    total = lambda k: sum(r[k] for r in results) if results else 0.0
    print(
        f"{'Mapper $ / query':<20} | ${avg_cost('cost_hardcoded'):<11.4f} | ${avg_cost('cost_compiled'):<11.4f} | ${avg_cost('cost_naive'):<11.4f} | ${avg_cost('cost_codetree'):<11.4f} | ${avg_cost('cost_codex'):<11.4f}"
    )
    print(
        f"{'  of which QP':<20} | {'-':<12} | ${avg_cost('cost_compiled_qp'):<11.4f} | {'-':<12} | {'-':<12} | {'-':<12}"
    )
    print(
        f"{'  of which codegen':<20} | {'-':<12} | ${avg_cost('cost_compiled_codegen'):<11.4f} | {'-':<12} | {'-':<12} | {'-':<12}"
    )

    print(

        f"{'  + Codex exec':<20} | {'-':<12} | {'-':<12} | {'-':<12} | {'-':<12} | ${avg_cost('cost_codex_exec'):<11.4f}"

    )

    print(

        f"{'  = Codex total':<20} | {'-':<12} | {'-':<12} | {'-':<12} | {'-':<12} | ${avg_cost('cost_codex_tot'):<11.4f}"

    )
    print(
        f"{'Mapper $ total':<20} | ${total('cost_hardcoded'):<11.4f} | ${total('cost_compiled'):<11.4f} | ${total('cost_naive'):<11.4f} | ${total('cost_codetree'):<11.4f} | ${total('cost_codex'):<11.4f}"
    )
    print(
        f"{'Mapper calls (avg)':<20} | {avg('calls_hardcoded'):<12.2f} | {avg('calls_compiled'):<12.2f} | {avg('calls_naive'):<12.2f} | {avg('calls_codetree'):<12.2f} | {avg('calls_codex'):<12.2f}"
    )
    pipelines = [
        ("Hardcoded", "hardcoded", "hardcoded"),
        ("Compiled", "compiled", "compiled"),
        ("Naive", "naive", "naive"),
        ("CodeTree", "codetree", "codetree"),
        ("Codex", "codex", "codex"),
    ]
    print_time_summary(results, pipelines, label_width=20, cell_width=12)
    print("=" * 100)

    print_per_type_breakdowns(
        results, pipelines, type_key="type", type_col_width=35, cell_width=10
    )

    # Close Codex SDK session
    if codex_cm is not None:
        try:
            codex_cm.__exit__(None, None, None)
        except Exception:
            pass

    # Save results
    csv_dir = str(_PROJECT_ROOT / "logs" / "gpt-5-mini" / "MMQA")
    os.makedirs(csv_dir, exist_ok=True)
    csv_filename = os.path.join(
        csv_dir,
        f"abacus_mmqa_results_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    )
    with open(csv_filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"\nDetailed results saved to: {csv_filename}")
    print(
        f"\n[DIAG] litellm calls: ok={_litellm_diag_count['ok']}, err={_litellm_diag_count['err']}"
    )


if __name__ == "__main__":
    if ABLATION_TAG.startswith("codex_medium"):

        log_dir = str(_PROJECT_ROOT / "logs" / "codex_medium")

    else:

        log_dir = str(

            _PROJECT_ROOT / "logs" / ("ablation" if ABLATION_TAG else "gpt-5-mini") / "MMQA"

        )
    os.makedirs(log_dir, exist_ok=True)
    orig_out, orig_err = sys.stdout, sys.stderr
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    _log_tag_suffix = f"__{ABLATION_TAG}" if ABLATION_TAG else ""
    with open(
        os.path.join(log_dir, f"abacus_mmqa{_log_tag_suffix}_{ts}.log"),
        "w",
        encoding="utf-8",
        errors="replace",
    ) as f:
        sys.stdout, sys.stderr = Tee(sys.stdout, f), Tee(sys.stderr, f)
        try:
            asyncio.run(run_benchmark())
        finally:
            sys.stdout, sys.stderr = orig_out, orig_err
