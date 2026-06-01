"""
codex_official_runner.py — official OpenAI Codex agent as a 6th baseline
across 6 cells (advisor-picked, see chat 2026-05-19):
  PZ x HybridQA, PZ x MMQA, LOTUS x TAT-QA, LOTUS x ManyModalQA,
  Nirvana x HotpotQA, Nirvana x MMQA.

Per cell, the IDs come from logs/efficiency/stratified60_ids.json (same 60
strat ids used in Table 5 efficiency analysis and every other baseline's
strat60 rerun). HybridQA's strat entry has 58 ids.

Per question (v3, refactored 2026-05-22 to a ReAct loop with 1 repair):
  1. Build the SAME prompt the OLD single-shot Codex baseline gets
     (codex_baseline._system_prompt_for + _build_user_msg), inlined directly
     into the agent prompt via stdin (no BASELINE_INPUT.md indirection; stdin
     dodges Windows' ~32k CreateProcess command-line limit).
  2. Pre-seed a 2-line stub `pipeline.py` (all 6 cells uniformly) so the agent
     edits an existing file rather than creating one via PowerShell here-strings.
  3. ReAct loop:
       a. codex exec  -> agent writes pipeline.py (the "act")            [write_wall]
       b. harness execs it against the real backend (the "observe")      [feedback_exec]
       c. repair fires ONLY if (b) RAISED an exception (build/exec/run
          failure, incl. missing result_ds) — an observable runtime error.
          A pipeline that runs cleanly but returns a wrong/empty answer does
          NOT trigger repair, because a real deployment has no ground truth to
          detect a wrong answer; you can only observe whether it ran.
            codex exec resume <thread> with the traceback -> agent fixes  [repair_wall]
            harness re-execs the repaired pipeline (the FINAL run)        [final_exec]
     BOM stripped before exec; syntax corruption / API-misuse / no-result_ds
     surface as the exception the agent repairs against — neutralising the
     file-write 'out-of-game' failures that dominated the one-shot v2 data.

Timing (mapper/exec split from the paper):
  time_mapping_codex_official = write_wall + feedback_exec + repair_wall
                                (the whole program-finding loop)
  time_exec_codex_official    = final_exec (the settled data-processing run)
  time_total_codex_official   = mapping + exec
  cost_codex_official         = codegen tokens (attempt 1 + repair), billed via --json
  validator_attempts_codex_official = ReAct rounds used (1 = clean, 2 = repaired)

Run:
  python codex_official_runner.py --cell pz_mmqa
  python codex_official_runner.py --cell all              # all 6
Outputs (per cell, in logs/codex_official/):
  <bench>_checkpoint_gpt-5-mini__codex_official.jsonl
  debug/<cell>/<qid>.{summary.json,stdout.txt,pipeline.py}
  run_<cell>_<ts>.log   (full console mirror)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

import palimpzest as pz  # noqa: E402

from evaluation.codex_baseline import (  # noqa: E402
    _system_prompt_for, _build_user_msg, _build_namespace, _price_for,
)
from evaluation.benchmarks._judge import llm_semantic_metric  # noqa: E402

# codex CLI binary: Windows ships codex.exe, Linux/macOS ship `codex`.
# Override with $CODEX_BIN (e.g. a system-wide install on Jetstream2).
_CODEX_NAME = "codex.exe" if platform.system() == "Windows" else "codex"
CODEX_BIN = os.environ.get("CODEX_BIN", str(ROOT / ".codex_tools" / _CODEX_NAME))
CODEX_HOME = os.environ.get("CODEX_HOME_DIR", str(ROOT / ".codex_tools" / "home"))
MODEL = "gpt-5.1-codex-mini"
LOGDIR = ROOT / "logs" / "codex_official"
STRAT60_FILE = ROOT / "logs" / "efficiency" / "stratified100_ids.json"
# Map our internal dataset slug -> the key used in stratified60_ids.json.
DS_TO_STRAT60_KEY = {
    "mmqa": "MMQA",
    "hotpotqa": "HotpotQA",
    "hybridqa": "HybridQA",
    "tatqa": "TAT-QA",
    "manymodalqa": "ManyModalQA",
}


# ============================================================================
# Tee
# ============================================================================
class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data); s.flush()
            except Exception:
                pass

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass


# ============================================================================
# Per-cell data pool loaders. Each returns (resolve_fn) where resolve_fn(qid)
# -> (question, ctx_dict, golds_list_of_str). ctx_dict has the
# table_rows/text_docs/image_docs keys expected by _build_namespace.
# ============================================================================
def _load_mmqa_pool():
    from evaluation.benchmarks.abacus_mmqa import (
        load_mmqa_data, load_tables_lookup, load_texts_lookup, load_images_lookup,
        MMQA_DATA_FILE, MMQA_TABLES_DIR, MMQA_TEXTS_DIR, MMQA_IMAGES_DIR,
        MMQA_IMAGES_FILES_DIR,
    )
    from method.pz_compiler import resolve_mmqa_context
    by_id = {str(s["qid"]): s for s in load_mmqa_data(MMQA_DATA_FILE)}
    tables = load_tables_lookup(MMQA_TABLES_DIR)
    texts = load_texts_lookup(MMQA_TEXTS_DIR)
    images = load_images_lookup(MMQA_IMAGES_DIR)
    images_files_dir = str(MMQA_IMAGES_FILES_DIR) if MMQA_IMAGES_FILES_DIR.exists() else None

    def resolve(qid: str):
        s = by_id[qid]
        ctx = resolve_mmqa_context(
            s, tables_lookup=tables, texts_lookup=texts,
            images_lookup=images, images_files_dir=images_files_dir)
        q = s["question"]
        golds = [a["answer"] for a in s.get("answers", []) if a.get("answer")] or [""]
        return q, ctx, golds

    return resolve


def _load_hotpotqa_pool():
    from evaluation.benchmarks.hotpotqa import (
        load_hotpotqa_data, resolve_hotpotqa_context, HOTPOTQA_DEV,
    )
    by_id = {str(s["_id"]): s for s in load_hotpotqa_data(HOTPOTQA_DEV)}

    def resolve(qid: str):
        s = by_id[qid]
        ctx = resolve_hotpotqa_context(s)
        q = s["question"]
        gold = s.get("answer")
        golds = [str(gold)] if gold not in (None, "") else [""]
        return q, ctx, golds

    return resolve


def _load_hybridqa_pool():
    from evaluation.benchmarks.hybridqa import resolve_hybridqa_context, HYBRIDQA_DIR
    dev_path = HYBRIDQA_DIR / "dev.json"
    samples = json.loads(dev_path.read_text(encoding="utf-8"))
    by_id = {str(s["question_id"]): s for s in samples}
    # optional references fallback used by the main benchmark
    refs = {}
    ref_path = HYBRIDQA_DIR / "dev_reference.json"
    if ref_path.exists():
        try:
            j = json.loads(ref_path.read_text(encoding="utf-8"))
            refs = j.get("reference", j) if isinstance(j, dict) else {}
        except Exception:
            refs = {}

    def resolve(qid: str):
        s = by_id[qid]
        ctx = resolve_hybridqa_context(s)
        q = s["question"]
        gold = s.get("answer-text") or refs.get(qid) or ""
        golds = [str(gold)] if gold else [""]
        return q, ctx, golds

    return resolve


def _load_tatqa_pool():
    from evaluation.benchmarks.lotus_tatqa import (
        load_tatqa_data, resolve_tatqa_context, TATQA_DATA_FILE,
    )
    raw = load_tatqa_data(TATQA_DATA_FILE)
    pairs = {}
    for doc in raw:
        for q_obj in doc.get("questions", []):
            uid = str(q_obj.get("uid", ""))
            if uid:
                pairs[uid] = (doc, q_obj)

    def resolve(qid: str):
        doc, q_obj = pairs[qid]
        ctx = resolve_tatqa_context(doc, q_obj)
        q = q_obj["question"]
        ans = q_obj.get("answer", [])
        golds = [str(a) for a in ans] if isinstance(ans, list) else [str(ans)]
        scale = q_obj.get("scale", "")
        if scale:
            golds = [f"{a} {scale}" for a in golds] + golds
        if not golds:
            golds = [""]
        return q, ctx, golds

    return resolve


def _load_manymodal_pool():
    from evaluation.benchmarks.lotus_manymodal import (
        load_manymodal_data, MANYMODAL_DATA_FILE, MANYMODAL_IMAGES_CACHE,
    )
    from method.pz_compiler import resolve_manymodal_context
    samples = load_manymodal_data(MANYMODAL_DATA_FILE)
    by_id = {str(s.get("id", "")): s for s in samples if s.get("id")}

    def resolve(qid: str):
        s = by_id[qid]
        ctx = resolve_manymodal_context(s, images_cache_dir=MANYMODAL_IMAGES_CACHE)
        q = s["question"]
        gold = s.get("answer", "")
        golds = [str(gold)] if gold else [""]
        return q, ctx, golds

    return resolve


# ============================================================================
# CELLS registry — 6 advisor-picked cells.
#   backend     : 'pz' / 'lotus' / 'nirvana'  (passed to _system_prompt_for /
#                  _build_user_msg / _build_namespace)
#   ds          : dataset slug used by codex_baseline._load_dataset_desc
#                 (mmqa / hotpotqa / hybridqa / manymodalqa / tatqa)
#   main_ckpt   : the existing main 300-query checkpoint -> source of IDs
#   bench_slug  : output filename prefix, matches the existing checkpoint name
#   load_pool   : function -> resolve(qid) -> (q, ctx, golds)
# ============================================================================
CELLS: dict[str, dict] = {
    "pz_hybridqa": {
        "backend": "pz", "ds": "hybridqa",
        "main_ckpt": ROOT / "logs/gpt-5-mini/HybridQA/hybridqa_checkpoint_gpt-5-mini.jsonl",
        "bench_slug": "hybridqa",
        "load_pool": _load_hybridqa_pool,
    },
    "pz_mmqa": {
        "backend": "pz", "ds": "mmqa",
        "main_ckpt": ROOT / "logs/gpt-5-mini/MMQA/abacus_mmqa_checkpoint_gpt-5-mini.jsonl",
        "bench_slug": "abacus_mmqa",
        "load_pool": _load_mmqa_pool,
    },
    "lotus_tatqa": {
        "backend": "lotus", "ds": "tatqa",
        "main_ckpt": ROOT / "logs/gpt-5-mini/TAT-QA/lotus_tatqa_checkpoint_gpt-5-mini.jsonl",
        "bench_slug": "lotus_tatqa",
        "load_pool": _load_tatqa_pool,
    },
    "lotus_manymodal": {
        "backend": "lotus", "ds": "manymodalqa",
        "main_ckpt": ROOT / "logs/gpt-5-mini/ManyModalQA/lotus_manymodal_checkpoint_gpt-5-mini.jsonl",
        "bench_slug": "lotus_manymodal",
        "load_pool": _load_manymodal_pool,
    },
    "nirvana_hotpotqa": {
        "backend": "nirvana", "ds": "hotpotqa",
        "main_ckpt": ROOT / "logs/gpt-5-mini/HotpotQA/nirvana_hotpotqa_checkpoint_gpt-5-mini.jsonl",
        "bench_slug": "nirvana_hotpotqa",
        "load_pool": _load_hotpotqa_pool,
    },
    "nirvana_mmqa": {
        "backend": "nirvana", "ds": "mmqa",
        "main_ckpt": ROOT / "logs/gpt-5-mini/MMQA/nirvana_mmqa_checkpoint_gpt-5-mini.jsonl",
        "bench_slug": "nirvana_mmqa",
        "load_pool": _load_mmqa_pool,
    },
}


# ============================================================================
# Agent harness — one-shot (no validator, no retry).
#
# Refactored 2026-05-21 to make this an apples-to-apples comparison with the
# OLD single-shot Codex baseline. The agent now receives the full reference
# system + user prompt inline (NOT as a file to cat) and is asked to write
# pipeline.py once. The harness exec's the file in Python (no shell), matching
# the OLD baseline's execution path. This removes three sources of noise:
#   (1) "agent reads BASELINE_INPUT.md" indirection (now inline)
#   (2) Windows PowerShell quoting of nested-dict schemas (file is pre-seeded,
#       agent edits via apply_patch, no shell here-strings)
#   (3) validator-driven self-repair on a structural check (no validator)
# The only remaining diff vs. OLD 1-shot is whatever codex.exe does internally
# between receiving the prompt and writing the file — exactly what we want
# to measure.
# ============================================================================

_TASK_TEMPLATE = """\
{system_prompt}

---

{user_msg}

---

## File-writing instructions

A stub `pipeline.py` already exists in this directory. Replace its
contents with the {backend_name} pipeline code described above. Use
whichever editing tool you prefer.

The pipeline runs inside a namespace that ALREADY provides the
backend-specific helpers plus `table_rows`, `text_docs`, `image_docs`,
`question`. Do NOT re-import or re-load them.

When pipeline.py is fully written, STOP. Do not execute it, do not run
tests, do not invoke any validator — the harness will run it for you.
Do not hardcode or guess the answer.
"""

_BACKEND_TASK_CFG = {
    "pz":      {"backend_name": "Palimpzest"},
    "lotus":   {"backend_name": "LOTUS"},
    "nirvana": {"backend_name": "Nirvana"},
}


def _task_for(backend: str, system_prompt: str, user_msg: str) -> str:
    cfg = _BACKEND_TASK_CFG[backend]
    return _TASK_TEMPLATE.format(
        system_prompt=system_prompt,
        user_msg=user_msg,
        backend_name=cfg["backend_name"],
    )


def _clean_key_env() -> dict:
    import os
    env = dict(os.environ)
    env["CODEX_HOME"] = CODEX_HOME
    k = env.get("OPENAI_API_KEY", "")
    env["OPENAI_API_KEY"] = k.replace("﻿", "").replace("​", "").strip()
    return env


def _parse_usage(stdout: str) -> tuple[int, int, int]:
    in_t = cached = out_t = 0
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        stack = [ev]
        while stack:
            o = stack.pop()
            if isinstance(o, dict):
                if "input_tokens" in o or "output_tokens" in o:
                    in_t = max(in_t, int(o.get("input_tokens", 0) or 0))
                    out_t = max(out_t, int(o.get("output_tokens", 0) or 0))
                    cached = max(cached, int(o.get("cached_input_tokens", 0)
                                             or o.get("cached_tokens", 0) or 0))
                stack.extend(o.values())
            elif isinstance(o, list):
                stack.extend(o)
    if in_t == 0 and out_t == 0:
        m = re.search(r"tokens used[\s:]*([\d,]+)", stdout)
        if m:
            out_t = int(m.group(1).replace(",", ""))
    return in_t, cached, out_t


def _extract_answer_pz(out) -> str:
    """PZ DataRecordSet -> first row's 'answer' column."""
    try:
        df = out.to_df(cols=["answer"])
        if df is not None and len(df) > 0 and "answer" in df.columns:
            return str(df.iloc[0]["answer"])
    except Exception:
        pass
    return "Error"


def _extract_answer_df(rds) -> str:
    """LOTUS/Nirvana eager pandas DataFrame -> first row, with 'Answer:' tail
    stripped (matches lotus_mmqa._extract_answer_lotus). Returns 'Error' if
    no usable column."""
    import pandas as pd
    if not isinstance(rds, pd.DataFrame) or len(rds) == 0:
        return "Error"
    raw = None
    for col in ("answer", "_output"):
        if col in rds.columns:
            v = rds.iloc[0][col]
            if v is not None and str(v).strip():
                raw = str(v).strip()
                break
    if raw is None:
        raw = str(rds.iloc[0, -1]).strip()
    if not raw:
        return "Error"
    if "Answer:" in raw:
        tail = raw.split("Answer:")[-1].strip()
        if tail:
            return tail
    return raw


_STUB = ("# Fill this in with the pipeline code specified above.\n"
         "# It MUST define `result_ds`.\n")


def _parse_thread_id(stdout: str) -> str | None:
    """Pull the codex session/thread id from the `thread.started` JSON event so
    the repair step can `codex exec resume <id>` the SAME conversation."""
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{") or "thread" not in line:
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        tid = ev.get("thread_id") or (ev.get("thread") or {}).get("id")
        if tid:
            return tid
    return None


def _read_pipeline(wd: Path) -> str:
    pp = wd / "pipeline.py"
    src = pp.read_text(encoding="utf-8", errors="replace") if pp.exists() else ""
    # Strip UTF-8 BOM that apply_patch / Windows tools prepend — Python's
    # exec() rejects "invalid non-printable character U+FEFF".
    if src.startswith("﻿"):
        src = src.lstrip("﻿")
    return src


def _run_codex(full_args: list[str], prompt: str, wd: Path, max_wall: int):
    """Run codex with the given full arg list (prompt fed via stdin, `-`).
    Subprocess cwd is set to `wd` so `resume` (which doesn't accept -C) still
    operates in the right workspace. Returns (stdout, stderr, rc, wall)."""
    t0 = time.perf_counter()
    so, se, rc = "", "", 0
    try:
        proc = subprocess.run(
            [CODEX_BIN] + full_args + ["-"],
            input=prompt, env=_clean_key_env(), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=max_wall, cwd=str(wd),
        )
        so, se, rc = proc.stdout or "", proc.stderr or "", proc.returncode
    except subprocess.TimeoutExpired as te:
        so = (te.stdout.decode("utf-8", "replace") if isinstance(te.stdout, bytes)
              else (te.stdout or ""))
        se, rc = f"TIMEOUT {max_wall}s", -9
        print(f"  agent TIMEOUT {max_wall}s")
    return so, se, rc, time.perf_counter() - t0


# codex exec flags shared by attempt-1 and resume. NOTE: `resume` does NOT
# accept -s/-C, so sandbox is expressed via --dangerously-bypass-... and the
# workspace via the subprocess cwd instead.
_EXEC_ARGS = ["exec", "--json", "--skip-git-repo-check", "-s", "danger-full-access",
              "-m", MODEL, "-c", 'model_reasoning_effort="medium"']
_RESUME_ARGS_BASE = ["exec", "resume", "--json", "--skip-git-repo-check",
                     "--dangerously-bypass-approvals-and-sandbox",
                     "-m", MODEL, "-c", 'model_reasoning_effort="medium"']


def _cost_from_stdout(so: str) -> float:
    in_t, cached, out_t = _parse_usage(so)
    price = _price_for(MODEL)
    return (max(0, in_t - cached) * price["input"]
            + cached * price["input"] * 0.1
            + out_t * price["output"]) / 1e6


def _exec_pipeline(backend: str, src: str, ctx: dict, question: str):
    """Execute the agent's pipeline.py against the real backend.

    Returns (pred, err, elapsed). The repair trigger keys on `err`:
      - exception during build/exec/run (incl. missing result_ds)
            -> err = traceback string  (REPAIR fires — observable runtime failure)
      - ran to completion (no exception), regardless of whether the extracted
        answer is correct, wrong, or empty
            -> err = None, pred = answer or "Error"  (NO repair — in a real
               deployment there is no ground truth, so we only react to whether
               the pipeline RAN, not to whether the answer is right)
    """
    t = time.perf_counter()
    try:
        ns = _build_namespace(backend, ctx, question, MODEL)
        exec(src, ns)
        rds = ns.get("result_ds")
        if rds is None:
            raise RuntimeError("pipeline.py did not define `result_ds`")
        if backend == "pz":
            cfg = pz.QueryProcessorConfig(
                available_models=[pz.Model.GPT_5_MINI],
                max_workers=8, join_parallelism=2)
            out = rds.run(config=cfg, max_quality=False)
            a = _extract_answer_pz(out)
        else:
            a = _extract_answer_df(rds)
        elapsed = time.perf_counter() - t
        pred = a if (a and str(a).strip() not in ("", "Error")) else "Error"
        return pred, None, elapsed   # ran clean -> never triggers repair
    except Exception as e:
        import traceback as _tb
        elapsed = time.perf_counter() - t
        return None, f"{type(e).__name__}: {e}\n{_tb.format_exc()[-1500:]}", elapsed


_REPAIR_TEMPLATE = """\
The pipeline.py you just wrote was executed against the real {backend_name}
backend and FAILED. Here is the observed error:

```
{error}
```

Fix `pipeline.py` so it runs cleanly and assigns the final result to
`result_ds` exactly as required by the original task. Make the smallest change
needed to address the error above. After editing pipeline.py, STOP — the
harness will re-run it. Do not hardcode or guess the answer.
"""


def run_one(cell_cfg: dict, qid: str, resolve, max_wall: int, dbg_dir: Path) -> dict:
    """v3 ReAct: write -> exec(feedback) -> [repair -> exec(final)].

    Timing per the paper's mapper/exec split:
      t_map  = agent write wall + feedback-exec time + repair wall
               (the whole 'figure out the program' loop)
      t_exec = the FINAL backend execution (real data processing)
    If attempt 1 already runs clean, no repair fires and that single exec is
    t_exec (t_map = just the write wall).
    """
    backend = cell_cfg["backend"]
    bname = _BACKEND_TASK_CFG[backend]["backend_name"]
    question, ctx, golds = resolve(qid)
    system = _system_prompt_for(backend, cell_cfg["ds"])
    user = _build_user_msg(question, ctx, backend)

    wd = Path(tempfile.mkdtemp(prefix=f"cxof_{qid[:8]}_"))
    pred, last_tail = "Error", ""
    cost = 0.0
    write_wall = repair_wall = feedback_exec = final_exec = 0.0
    repaired = False
    pipeline_src = ""
    so1 = so2 = se = ""
    rc = 0
    try:
        (wd / "pipeline.py").write_text(_STUB, encoding="utf-8")

        # ---- Attempt 1: agent writes pipeline.py ----
        so1, se, rc, write_wall = _run_codex(
            _EXEC_ARGS + ["-C", str(wd)], _task_for(backend, system, user), wd, max_wall)
        cost += _cost_from_stdout(so1)
        thread_id = _parse_thread_id(so1)
        pipeline_src = _read_pipeline(wd)

        # ---- Exec #1 (feedback / observation) ----
        pred1, err1, exec1 = _exec_pipeline(backend, pipeline_src, ctx, question)

        if err1 is None:
            # Ran without raising — accept the result whether right, wrong, or
            # empty. We do NOT repair on a wrong answer because a real
            # deployment has no ground truth to detect that. This exec IS the
            # real exec.
            pred = pred1
            final_exec = exec1
        else:
            # Raised an exception -> an observable runtime failure -> repair.
            repaired = True
            feedback_exec = exec1            # folds into mapping
            print(f"  exec#1 raised ({err1.splitlines()[0][:80]}); repairing...")
            repair_prompt = _REPAIR_TEMPLATE.format(backend_name=bname, error=err1[:2000])
            # Resume the SAME session by id (robust under parallel cells);
            # fall back to --last only if the id couldn't be parsed.
            sess = [thread_id] if thread_id else ["--last"]
            so2, se2, rc2, repair_wall = _run_codex(
                _RESUME_ARGS_BASE + sess, repair_prompt, wd, max_wall)
            cost += _cost_from_stdout(so2)
            se = se2 or se
            pipeline_src = _read_pipeline(wd)
            # ---- Exec #2 (final) ----
            pred2, err2, exec2 = _exec_pipeline(backend, pipeline_src, ctx, question)
            final_exec = exec2
            pred = pred2 if pred2 is not None else "Error"
            if err2:
                last_tail = f"post-repair {err2.splitlines()[0]}"

        dbg_dir.mkdir(parents=True, exist_ok=True)
        (dbg_dir / f"{qid}.stdout.txt").write_text(
            (so1 + ("\n\n===== REPAIR =====\n\n" + so2 if so2 else ""))[-30000:], encoding="utf-8")
        (dbg_dir / f"{qid}.pipeline.py").write_text(pipeline_src, encoding="utf-8")
        (dbg_dir / f"{qid}.summary.json").write_text(json.dumps({
            "qid": qid, "rc": rc, "repaired": repaired,
            "write_wall_s": round(write_wall, 1), "repair_wall_s": round(repair_wall, 1),
            "feedback_exec_s": round(feedback_exec, 1), "final_exec_s": round(final_exec, 1),
            "pred": pred, "cost": cost, "stderr_tail": se[-800:],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        last_tail = last_tail or se[-300:]
    finally:
        shutil.rmtree(wd, ignore_errors=True)

    from evaluation.benchmarks.abacus_mmqa import exact_match, f1_score  # shared utils
    em = exact_match(pred, golds)
    f1 = max(f1_score(pred, g) for g in golds)
    j = llm_semantic_metric(question, golds, pred, model="gpt-5-mini")

    # Timing per ReAct accounting:
    #   t_map  = write_wall + feedback_exec + repair_wall  (the program-finding loop)
    #   t_exec = final_exec  (real data-processing run after the loop settles)
    t_map = write_wall + feedback_exec + repair_wall
    t_exec = final_exec
    return {
        "_ckpt_id": qid,
        "question": question,
        "gold": golds[0],
        "pred_codex_official": pred,
        "em_codex_official": em,
        "f1_codex_official": f1,
        "llm_codex_official": j["score"],
        "llm_reason_codex_official": j.get("reason", ""),
        "cost_codex_official": cost,
        "time_mapping_codex_official": t_map,
        "time_exec_codex_official": t_exec,
        "time_total_codex_official": t_map + t_exec,
        "validator_attempts_codex_official": 2 if repaired else 1,  # ReAct rounds used
        "succeeded": pred not in ("Error", ""),
        "last_err": last_tail,
    }


# ============================================================================
# Cell driver
# ============================================================================
def _ids_from_main(main_ckpt: Path, n: int) -> list[str]:
    if not main_ckpt.exists():
        raise FileNotFoundError(f"main checkpoint missing: {main_ckpt}")
    ids = []
    for line in main_ckpt.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ids.append(str(json.loads(line)["_ckpt_id"]))
        except Exception:
            continue
    return ids[:n]


def _ids_from_strat60(ds_slug: str, n: int) -> list[str]:
    """The same 60 stratified ids the project's Table 5 efficiency analysis
    and the strat60 reruns use. For HybridQA this is 58 ids."""
    if not STRAT60_FILE.exists():
        raise FileNotFoundError(f"strat60 file missing: {STRAT60_FILE}")
    data = json.loads(STRAT60_FILE.read_text(encoding="utf-8"))
    key = DS_TO_STRAT60_KEY.get(ds_slug)
    if key is None or key not in data:
        raise KeyError(f"no strat60 entry for ds_slug={ds_slug!r} "
                       f"(key={key!r}); available: {list(data.keys())}")
    return [str(x) for x in data[key]][:n]


def run_cell(cell_name: str, n: int, max_wall: int,
             id_source: str = "strat60") -> None:
    cfg = CELLS[cell_name]
    LOGDIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    logf = open(LOGDIR / f"run_{cell_name}_{ts}.log", "w", encoding="utf-8",
                errors="replace")
    orig_out, orig_err = sys.stdout, sys.stderr
    sys.stdout = _Tee(orig_out, logf)
    sys.stderr = _Tee(orig_err, logf)
    print(f"[log] {cell_name}  -> {LOGDIR / f'run_{cell_name}_{ts}.log'}")

    out_path = LOGDIR / f"{cfg['bench_slug']}_checkpoint_gpt-5-mini__codex_official.jsonl"
    dbg_dir = LOGDIR / "debug" / cell_name

    if id_source == "strat60":
        ids = _ids_from_strat60(cfg["ds"], n)
        src_descr = f"strat60 ({STRAT60_FILE.name})"
    elif id_source == "main":
        ids = _ids_from_main(cfg["main_ckpt"], n)
        src_descr = f"main ckpt ({cfg['main_ckpt'].name})"
    else:
        raise ValueError(f"unknown id_source: {id_source!r}")
    print(f"[{cell_name}] backend={cfg['backend']} ds={cfg['ds']} "
          f"ids={src_descr} -> taking first {len(ids)}")
    done = set()
    if out_path.exists():
        done = {json.loads(l)["_ckpt_id"]
                for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        print(f"  resume: {len(done)} already done, will skip those")
    resolve = cfg["load_pool"]()

    # Truncate qid for display only — use enough chars to disambiguate.
    # ManyModalQA strat60 ids look like '00000000000000007683' (20 chars,
    # differ only in the last 4–6) so 12 is too short; use 20.
    qid_disp = lambda q: q if len(q) <= 20 else q[:18] + ".."
    for i, qid in enumerate(ids):
        if qid in done:
            print(f"[{cell_name} {i+1}/{len(ids)}] {qid_disp(qid)} skip (done)")
            continue
        print(f"\n[{cell_name} {i+1}/{len(ids)}] {qid_disp(qid)}")
        try:
            row = run_one(cfg, qid, resolve, max_wall, dbg_dir)
        except KeyError:
            print(f"  HARNESS ERROR: id {qid} not in {cfg['ds']} pool")
            continue
        except Exception as e:
            print(f"  HARNESS ERROR {type(e).__name__}: {e}")
            traceback.print_exc()
            continue
        print(f"  -> pred={row['pred_codex_official']!r} "
              f"em={row['em_codex_official']} f1={row['f1_codex_official']:.2f} "
              f"llm={row['llm_codex_official']} | "
              f"t_map={row['time_mapping_codex_official']:.0f}s "
              f"t_exec={row['time_exec_codex_official']:.0f}s "
              f"t_tot={row['time_total_codex_official']:.0f}s "
              f"att={row['validator_attempts_codex_official']} "
              f"${row['cost_codex_official']:.4f}")
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    rows = ([json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            if out_path.exists() else [])
    if rows:
        import statistics as st
        ok = [r for r in rows if r["succeeded"]]
        print(f"\n===== {cell_name} ({cfg['backend']} x {cfg['ds']}) — N={len(rows)} =====")
        print(f"success={len(ok)} ({100*len(ok)/len(rows):.0f}%)  "
              f"EM={100*st.mean(r['em_codex_official'] for r in rows):.1f}  "
              f"F1={100*st.mean(r['f1_codex_official'] for r in rows):.1f}  "
              f"LLM={100*st.mean(r['llm_codex_official'] for r in rows):.1f}")
        print(f"cost={st.mean(r['cost_codex_official'] for r in rows):.4f}/q  "
              f"t_map={st.mean(r['time_mapping_codex_official'] for r in rows):.0f}s  "
              f"t_exec={st.mean(r['time_exec_codex_official'] for r in rows):.0f}s  "
              f"att={st.mean(r['validator_attempts_codex_official'] for r in rows):.1f}")
        print(f"wrote {out_path}")
    sys.stdout, sys.stderr = orig_out, orig_err
    logf.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True,
                    help=f"one of {list(CELLS)} or 'all'")
    ap.add_argument("--n", type=int, default=60,
                    help="number of queries per cell (default 60 = strat60)")
    ap.add_argument("--id-source", choices=["strat60", "main"], default="strat60",
                    help="strat60 (default, matches Table 5) or main ckpt order")
    ap.add_argument("--max-wall", type=int, default=900,
                    help="hard per-question agent wall-clock cap (s)")
    args = ap.parse_args()
    cells = list(CELLS) if args.cell == "all" else [args.cell]
    for c in cells:
        if c not in CELLS:
            raise SystemExit(f"unknown cell: {c}; choose from {list(CELLS)} or 'all'")
        run_cell(c, args.n, args.max_wall, id_source=args.id_source)


if __name__ == "__main__":
    main()
