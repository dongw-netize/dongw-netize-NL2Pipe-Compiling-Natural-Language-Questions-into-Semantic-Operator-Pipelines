# benchmarks/nirvana_tatqa.py
"""
Run 30 TAT-QA samples with Nirvana backend.
TAT-QA: financial QA over hybrid contexts (table + text paragraphs).
Question types: TableQ, TextQ, Compose(TableTextQ).
"""

import asyncio, json, time, os, sys, datetime, re, string, csv, collections, random, statistics
from pathlib import Path

import nest_asyncio

nest_asyncio.apply()

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from openai import OpenAI
from dotenv import load_dotenv
from evaluation.benchmarks._judge import llm_semantic_metric as llm_sem, TATQA_EXTRA_RULES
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

_nirvana_adapter = NirvanaAdapter(dataset="tatqa", model="gpt-5-mini")

TATQA_DATA = _PROJECT_ROOT / "data/TAT-QA/tatqa_dataset_dev.json"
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

from evaluation.benchmarks.tatqa import load_tatqa_data, resolve_tatqa_context


class Tee:
    def __init__(self, *s):
        self.streams = s

    def write(self, d):
        for s in self.streams:
            try:
                s.write(d)
                s.flush()
            except:
                pass

    def flush(self):
        for s in self.streams:
            s.flush()


def normalize_answer(s):
    s = re.sub(r"\b(a|an|the)\b", " ", str(s).lower())
    return " ".join("".join(c for c in s if c not in string.punctuation).split())


def f1_score(p, g):
    pt, gt = normalize_answer(p).split(), normalize_answer(g).split()
    if not pt or not gt:
        return 0
    n = sum((collections.Counter(pt) & collections.Counter(gt)).values())
    return (
        2 * (n / len(pt)) * (n / len(gt)) / ((n / len(pt)) + (n / len(gt))) if n else 0
    )


def exact_match(p, gs):
    return 1.0 if any(normalize_answer(g) == normalize_answer(p) for g in gs) else 0.0


def _extract(ds):
    import pandas as pd

    if not isinstance(ds, pd.DataFrame) or len(ds) == 0:
        return "Error"
    for c in ("answer", "_output"):
        if c in ds.columns:
            v = ds.iloc[0][c]
            if v and str(v).strip():
                return str(v).strip()
    return str(ds.iloc[0, -1]).strip() or "Error"


def _log(l, ds):
    import pandas as pd

    if not isinstance(ds, pd.DataFrame) or len(ds) == 0:
        print(f"  [{l}] empty")
        return
    print(f"  [{l}] {len(ds)} row(s), answer={_extract(ds)!r}")


def _rl(e):
    from evaluation.codex_baseline import is_codex_quota_error
    return is_codex_quota_error(e)


async def run_pipeline(q, ctx, qt, codex=None):
    t0 = time.perf_counter()
    na = ha = ca = cta = cxa = "Error"
    cost_n = cost_h = cost_c = cost_ct_ = cost_cx = 0.0
    cost_cx_exec = cost_cx_tot = 0.0  # exec-side + total for Codex via track_full_costs
    calls_n = calls_h = calls_c = calls_ct_ = calls_cx = 0
    cost_c_qp = cost_c_cg = 0.0
    calls_c_qp = calls_c_cg = 0
    rl = False
    tt_n = tt_h = tt_c = tt_ct = tt_cx = 0.0
    tm_n = tm_h = tm_c = tm_ct = tm_cx = 0.0
    _t = time.perf_counter()
    if RUN_NAIVE:
        try:
            with track_costs() as _c_:
                with _nirvana_adapter.pipeline_exec_context():
                    ds = build_nirvana_naive_dataflow(q, ctx, dataset="tatqa")
            cost_n, calls_n, tm_n = _c_.total_usd, _c_.calls, _c_.elapsed_sec
            _log("NAIVE", ds)
            na = _extract(ds)
        except Exception as e:
            print(f"  [NAIVE] {type(e).__name__}: {e}")
            rl = _rl(e) if _rl(e) else rl
    tt_n = time.perf_counter() - _t
    te_n = max(0.0, tt_n - tm_n)
    if RUN_NAIVE:
        print(
            f"  [NAIVE] mapper cost=${cost_n:.4f} over {calls_n} call(s), mapping={tm_n:.1f}s, exec={te_n:.1f}s, total={tt_n:.1f}s"
        )
    _t = time.perf_counter()
    if RUN_CODETREE:
        try:
            with track_costs() as _c_:
                ds = build_nirvana_codetree_dataflow(
                    q, ctx, dataset="tatqa", max_depth=3, max_iters=10, num_strategies=5
                )
            cost_ct_, calls_ct_, tm_ct = _c_.total_usd, _c_.calls, _c_.elapsed_sec
            _log("CODETREE", ds)
            cta = _extract(ds)
        except Exception as e:
            print(f"  [CODETREE] {type(e).__name__}: {e}")
            rl = _rl(e) if _rl(e) else rl
    tt_ct = time.perf_counter() - _t
    te_ct = max(0.0, tt_ct - tm_ct)
    if RUN_CODETREE:
        print(
            f"  [CODETREE] mapper cost=${cost_ct_:.4f} over {calls_ct_} call(s), mapping={tm_ct:.1f}s, exec={te_ct:.1f}s, total={tt_ct:.1f}s"
        )
    _t = time.perf_counter()
    if RUN_HC:
        try:
            with track_costs() as _c_:
                with _nirvana_adapter.pipeline_exec_context():
                    ds = build_nirvana_hc_dataflow(q, ctx)
            cost_h, calls_h, tm_h = _c_.total_usd, _c_.calls, _c_.elapsed_sec
            _log("HC", ds)
            ha = _extract(ds)
        except Exception as e:
            print(f"  [HC] {type(e).__name__}: {e}")
            rl = _rl(e) if _rl(e) else rl
    tt_h = time.perf_counter() - _t
    te_h = max(0.0, tt_h - tm_h)
    if RUN_HC:
        print(
            f"  [HC] mapper cost=${cost_h:.4f} over {calls_h} call(s), mapping={tm_h:.1f}s, exec={te_h:.1f}s, total={tt_h:.1f}s"
        )
    _t = time.perf_counter()
    tm_c_qp = tm_c_cg = 0.0
    if RUN_COMPILED:
        try:
            qa = None
            if USE_QUERY_PARSER:
                with track_costs() as _qp:
                    qa = query_parse(q, ctx, model="gpt-5-mini")
                    if qa.get("bridge_entities") and ctx.get("text_docs"):
                        qa["bridge_entities"] = verify_bridges(
                            qa["bridge_entities"],
                            ctx.get("text_docs", []),
                            q,
                            model="gpt-5-mini",
                        )
                cost_c_qp, calls_c_qp, tm_c_qp = (
                    _qp.total_usd,
                    _qp.calls,
                    _qp.elapsed_sec,
                )
            with track_costs() as _c_:
                with _nirvana_adapter.pipeline_exec_context():
                    ds = build_compiled_dataflow(
                        q,
                        ctx,
                        adapter=_nirvana_adapter,
                        use_query_parser=USE_QUERY_PARSER,
                        query_analysis=qa,
                        use_logic_plan=USE_LOGIC_PLAN,
                        use_reference_doc=USE_REFERENCE_DOC,
                    )
            cost_c_cg, calls_c_cg, tm_c_cg = _c_.total_usd, _c_.calls, _c_.elapsed_sec
            cost_c = cost_c_qp + cost_c_cg
            calls_c = calls_c_qp + calls_c_cg
            tm_c = tm_c_qp + tm_c_cg
            _log("COMPILED", ds)
            ca = _extract(ds)
        except Exception as e:
            print(f"  [COMPILED] {type(e).__name__}: {e}")
            rl = _rl(e) if _rl(e) else rl
    tt_c = time.perf_counter() - _t
    te_c = max(0.0, tt_c - tm_c)
    if RUN_COMPILED:
        print(
            f"  [COMPILED] mapper cost=QP ${cost_c_qp:.4f}/{calls_c_qp} + codegen ${cost_c_cg:.4f}/{calls_c_cg} = total ${cost_c:.4f}/{calls_c}, mapping={tm_c:.1f}s, exec={te_c:.1f}s, total={tt_c:.1f}s"
        )
    _t = time.perf_counter()
    if RUN_CODEX and codex is not None:
        # Wrap Codex block in track_full_costs so exec-side LLM
        # cost (Nirvana nv.ops via openai.responses) is captured.
        # cost_cx is the codegen mapper cost; cost_cx_exec derived
        # by subtraction, mirroring time_exec = time_total - time_mapping.
        with track_full_costs() as _codex_all:
            try:
                ds, cost_cx, tm_cx = build_codex_dataflow(
                    q,
                    ctx,
                    backend="nirvana",
                    dataset="tatqa",
                    codex=codex,
                    model=CODEX_MODEL,
                )
                calls_cx = 1
                _log("CODEX", ds)
                cxa = _extract(ds)
            except Exception as e:
                cost_cx = float(getattr(e, "_codex_cost_usd", 0.0))
                tm_cx = float(getattr(e, "_codex_mapping_sec", 0.0))
                calls_cx = 1 if cost_cx > 0 else 0
                print(f"  [CODEX] {type(e).__name__}: {e}")
                cxa = "Error"
                rl = _rl(e) if _rl(e) else rl
        cost_cx_tot = _codex_all.total_usd
        cost_cx_exec = max(0.0, cost_cx_tot - cost_cx)
    tt_cx = time.perf_counter() - _t
    te_cx = max(0.0, tt_cx - tm_cx)
    if RUN_CODEX:
        print(
            f"  [CODEX] mapper cost=${cost_cx:.4f} (1 call) + exec ${cost_cx_exec:.4f} = total ${cost_cx_tot:.4f}, mapping={tm_cx:.1f}s, exec={te_cx:.1f}s, total={tt_cx:.1f}s"
        )
    return (
        na,
        ha,
        ca,
        cta,
        cxa,
        time.perf_counter() - t0,
        rl,
        {
            "naive": (cost_n, calls_n),
            "hc": (cost_h, calls_h),
            "cp": (cost_c, calls_c),
            "ct": (cost_ct_, calls_ct_),
            "cx": (cost_cx, calls_cx),
            "cx_exec": (cost_cx_exec, 0),
            "cx_tot":  (cost_cx_tot,  0),
            "cp_qp": (cost_c_qp, calls_c_qp),
            "cp_codegen": (cost_c_cg, calls_c_cg),
        },
        {
            "naive": (tt_n, tm_n),
            "hc": (tt_h, tm_h),
            "cp": (tt_c, tm_c),
            "ct": (tt_ct, tm_ct),
            "codex": (tt_cx, tm_cx),
        },
    )


async def run_benchmark():
    load_dotenv()
    import logging, litellm

    litellm.suppress_debug_info = True
    for n in ["LiteLLM", "litellm"]:
        logging.getLogger(n).setLevel(logging.WARNING)
    all_contexts = load_tatqa_data(TATQA_DATA)
    # Flatten: each context has multiple questions
    samples = []
    for ctx in all_contexts:
        for q in ctx.get("questions", []):
            samples.append({"ctx": ctx, "q": q})
    from evaluation.benchmarks._sampling import select_samples

    valid = select_samples(
        samples,
        lambda p: p["q"].get("answer_from", "table"),
        BENCHMARK_SIZE,
        mode=SAMPLING_MODE,
    )
    print(
        f"Loaded {len(samples)} TAT-QA questions from {len(all_contexts)} contexts. Running {len(valid)}. Backend: Nirvana"
    )
    if ABLATION_TAG.startswith("codex_medium"):
        log_dir = _PROJECT_ROOT / "logs" / "codex_medium"
    else:
        log_dir = (
            _PROJECT_ROOT
            / "logs"
            / ("ablation" if ABLATION_TAG else "gpt-5-mini")
            / "TAT-QA"
        )
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    _log_tag_suffix = f"__{ABLATION_TAG}" if ABLATION_TAG else ""
    lf = open(
        log_dir / f"nirvana_tatqa{_log_tag_suffix}_{ts}.log", "w", encoding="utf-8"
    )
    sys.stdout = Tee(sys.__stdout__, lf)

    from evaluation.benchmarks._checkpoint import (
        checkpoint_path,
        load_done_ids,
        load_all_results,
        append_result,
    )

    ckpt = checkpoint_path(
        log_dir, "nirvana_tatqa", model="gpt-5-mini", tag=ABLATION_TAG
    )
    done_ids = load_done_ids(ckpt, id_field="_ckpt_id")
    if done_ids:
        print(f"  [CKPT] Resuming — {len(done_ids)} samples done. (ckpt: {ckpt.name})")
    else:
        print(f"  [CKPT] Fresh run, ckpt: {ckpt.name}")

    results = []
    rlc = 0
    print(
        f"\n{'ID':<14} | {'Type':<20} | {'N':<24} | {'H':<24} | {'C':<24} | {'CT':<24} | {'CX':<24} | {'T':<7}\n"
        + "-" * 165
    )

    codex_session = None
    codex_cm = None
    if RUN_CODEX:
        codex_session = "_API_MODE_"  # sentinel; OpenAI Responses API client lazy-init in codex_baseline
        print(f"   Codex baseline: ENABLED via OpenAI Responses API (model={CODEX_MODEL})")

    try:
        for i, s in enumerate(valid):
            ctx_data = s["ctx"]
            q_obj = s["q"]
            full_id = str(q_obj.get("uid", f"idx_{i}"))
            if full_id in done_ids:
                continue
            qid = full_id[:12]
            q = q_obj["question"]
            gold = q_obj.get("answer", [""])
            qt = q_obj.get("answer_from", "table")
            if isinstance(gold, list):
                gold = [str(g) for g in gold]
            else:
                gold = [str(gold)]
            if not gold:
                gold = [""]
            qt_map = {
                "table": "TableQ",
                "text": "TextQ",
                "table-text": "Compose(TableTextQ)",
            }
            qt = qt_map.get(qt, qt)
            print(f"\nProcessing {i+1}/{len(valid)} (QID: {qid}...) [{qt}]\n  Q: {q}")
            ctx = resolve_tatqa_context(ctx_data, q_obj)
            pn, ph, pc, pct, pcx, el, rl, costs, timings = await run_pipeline(
                q, ctx, qt, codex=codex_session
            )
            if rl:
                rlc += 1
                print(f"  ** RATE-LIMITED ** {el:.1f}s\n" + "-" * 165)
                if rlc >= 3:
                    print(f"[ABORT] Quota/rate-limit exhausted ({rlc} hits). Ckpt preserved; rerun later to resume.")
                    break
                continue
            he = (
                pn == "Error"
                or ph == "Error"
                or pc == "Error"
                or pct == "Error"
                or pcx == "Error"
            )
            en, eh, ec, ect, ecx = (
                exact_match(pn, gold),
                exact_match(ph, gold),
                exact_match(pc, gold),
                exact_match(pct, gold),
                exact_match(pcx, gold),
            )
            fn, fh, fc, fct, fcx = (
                max(f1_score(pn, g) for g in gold),
                max(f1_score(ph, g) for g in gold),
                max(f1_score(pc, g) for g in gold),
                max(f1_score(pct, g) for g in gold),
                max(f1_score(pcx, g) for g in gold),
            )
            ln, lh, lc, lct, lcx = (
                llm_sem(q, gold, pn, extra_rules=TATQA_EXTRA_RULES),
                llm_sem(q, gold, ph, extra_rules=TATQA_EXTRA_RULES),
                llm_sem(q, gold, pc, extra_rules=TATQA_EXTRA_RULES),
                llm_sem(q, gold, pct, extra_rules=TATQA_EXTRA_RULES),
                llm_sem(q, gold, pcx, extra_rules=TATQA_EXTRA_RULES),
            )
            _result = {
                "_ckpt_id": full_id,
                "qid": qid,
                "type": qt,
                "gold": gold[0],
                "pred_n": pn,
                "pred_h": ph,
                "pred_c": pc,
                "pred_ct": pct,
                "pred_cx": pcx,
                "time": el,
                "em_n": en,
                "em_h": eh,
                "em_c": ec,
                "em_ct": ect,
                "em_cx": ecx,
                "f1_n": fn,
                "f1_h": fh,
                "f1_c": fc,
                "f1_ct": fct,
                "f1_cx": fcx,
                "llm_n": ln["score"],
                "llm_h": lh["score"],
                "llm_c": lc["score"],
                "llm_ct": lct["score"],
                "llm_cx": lcx["score"],
                "cost_n": costs["naive"][0],
                "cost_h": costs["hc"][0],
                "cost_c": costs["cp"][0],
                "cost_ct": costs["ct"][0],
                "cost_cx": costs["cx"][0],
                    "cost_cx_exec": costs["cx_exec"][0],
                    "cost_cx_tot":  costs["cx_tot"][0],
                "cost_c_qp": costs["cp_qp"][0],
                "cost_c_cg": costs["cp_codegen"][0],
                "calls_n": costs["naive"][1],
                "calls_h": costs["hc"][1],
                "calls_c": costs["cp"][1],
                "calls_ct": costs["ct"][1],
                "calls_cx": costs["cx"][1],
                "calls_c_qp": costs["cp_qp"][1],
                "calls_c_cg": costs["cp_codegen"][1],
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
                "err": he,
            }
            results.append(_result)
            append_result(ckpt, _result)
            print(
                f"{qid:<14} | {qt:<20} | EM={en:.0f} F1={fn:.2f} LLM={ln['score']} | EM={eh:.0f} F1={fh:.2f} LLM={lh['score']} | EM={ec:.0f} F1={fc:.2f} LLM={lc['score']} | EM={ect:.0f} F1={fct:.2f} LLM={lct['score']} | EM={ecx:.0f} F1={fcx:.2f} LLM={lcx['score']} | {el:.1f}s"
            )
            print(
                f"  Gold: {gold[0]}\n  Pred(N): {pn[:80]}  [LLM: {ln['reason']}]\n  Pred(H): {ph[:80]}  [LLM: {lh['reason']}]\n  Pred(C): {pc[:80]}  [LLM: {lc['reason']}]\n  Pred(CT): {pct[:80]}  [LLM: {lct['reason']}]\n  Pred(CX): {pcx[:80]}  [LLM: {lcx['reason']}]"
            )
            log_per_sample_timings(
                {
                    "N": (timings["naive"], en, fn, ln["score"]),
                    "CT": (timings["ct"], ect, fct, lct["score"]),
                    "CP": (timings["cp"], ec, fc, lc["score"]),
                    "CX": (timings["codex"], ecx, fcx, lcx["score"]),
                    "HC": (timings["hc"], eh, fh, lh["score"]),
                }
            )
            print("-" * 165)
    finally:
        if codex_cm is not None:
            try:
                codex_cm.__exit__(None, None, None)
            except Exception:
                pass
    results = load_all_results(ckpt) or results
    if results:
        ec = sum(1 for r in results if r.get("err"))
        a = lambda k: statistics.mean(r[k] for r in results)
        # Cost-only mean: drop samples where cost==0 (lost-tracking / pipeline crashed
        # before cost was assigned). See memory/feedback_failed_samples_excluded.md.
        a_cost = lambda k: (
            statistics.mean(r[k] for r in results if r[k] > 0)
            if any(r[k] > 0 for r in results)
            else 0.0
        )
        print(
            f"\n{'='*70}\nNIRVANA - TAT-QA (N={len(results)}, err={ec}, rl={rlc})\n{'='*70}"
        )
        print(
            f"{'Metric':<20} | {'Naive':<12} | {'HC':<12} | {'CP':<12} | {'CT':<12} | {'CX':<12}\n"
            + "-" * 100
        )
        print(
            f"{'EM':<20} | {a('em_n'):.4f}       | {a('em_h'):.4f}       | {a('em_c'):.4f}       | {a('em_ct'):.4f}       | {a('em_cx'):.4f}"
        )
        print(
            f"{'F1':<20} | {a('f1_n'):.4f}       | {a('f1_h'):.4f}       | {a('f1_c'):.4f}       | {a('f1_ct'):.4f}       | {a('f1_cx'):.4f}"
        )
        print(
            f"{'LLM':<20} | {a('llm_n'):.4f}       | {a('llm_h'):.4f}       | {a('llm_c'):.4f}       | {a('llm_ct'):.4f}       | {a('llm_cx'):.4f}"
        )
        tot = lambda k: sum(r[k] for r in results) if results else 0.0
        print(
            f"{'Mapper $ / query':<20} | ${a_cost('cost_n'):<11.4f}| ${a_cost('cost_h'):<11.4f}| ${a_cost('cost_c'):<11.4f}| ${a_cost('cost_ct'):<11.4f}| ${a_cost('cost_cx'):<11.4f}"
        )

        print(

            f"{'  + Codex exec':<20} | {'-':<11}| {'-':<11}| {'-':<11}| {'-':<11}| ${a_cost('cost_cx_exec'):<11.4f}"

        )

        print(

            f"{'  = Codex total':<20} | {'-':<11}| {'-':<11}| {'-':<11}| {'-':<11}| ${a_cost('cost_cx_tot'):<11.4f}"

        )
        print(
            f"{'  of which QP':<20} | {'-':<12}| {'-':<12}| ${a_cost('cost_c_qp'):<11.4f}| {'-':<12}| {'-':<12}"
        )
        print(
            f"{'  of which codegen':<20} | {'-':<12}| {'-':<12}| ${a_cost('cost_c_cg'):<11.4f}| {'-':<12}| {'-':<12}"
        )
        print(
            f"{'Mapper $ total':<20} | ${tot('cost_n'):<11.4f}| ${tot('cost_h'):<11.4f}| ${tot('cost_c'):<11.4f}| ${tot('cost_ct'):<11.4f}| ${tot('cost_cx'):<11.4f}"
        )
        print(
            f"{'Mapper calls (avg)':<20} | {a('calls_n'):<12.2f}| {a('calls_h'):<12.2f}| {a('calls_c'):<12.2f}| {a('calls_ct'):<12.2f}| {a('calls_cx'):<12.2f}"
        )
        pipelines = [
            ("Naive", "naive", "n"),
            ("Hardcoded", "hardcoded", "h"),
            ("Compiled", "compiled", "c"),
            ("CodeTree", "codetree", "ct"),
            ("Codex", "codex", "cx"),
        ]
        print_time_summary(results, pipelines, label_width=20, cell_width=12)
        print_per_type_breakdowns(
            results, pipelines, type_key="type", type_col_width=20, cell_width=10
        )
        cp = log_dir / f"nirvana_tatqa_results_{ts}.csv"
        with open(cp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=results[0].keys())
            w.writeheader()
            w.writerows(results)
        print(f"\nSaved: {cp}")
    sys.stdout = sys.__stdout__
    lf.close()


if __name__ == "__main__":
    asyncio.run(run_benchmark())
