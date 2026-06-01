"""
codex_repair_runner.py — single-shot Codex + ONE error-driven repair.

Same model/prompt/exec path as the OLD single-shot Codex baseline (Responses
API, gpt-5.1-codex-mini, reasoning=medium), but adds exactly one repair round:

  1. Codex generates code (1-shot).
  2. Harness runs it end-to-end (PZ: exec builds the lazy graph, then .run()).
  3. If it ran WITHOUT raising -> keep that answer (right or wrong; a real
     deployment has no ground truth, so we never repair a "wrong" answer).
  4. If it RAISED an exception -> feed the traceback back in the SAME
     conversation, get a revised version, run it once more (final).

No codex.exe, no shell, no file I/O — pure Responses API + Python exec, so it
is free of the Windows file-write / PowerShell noise that hits the agent.

Timing (mirrors the agent's ReAct accounting):
  t_map  = round-1 LLM + feedback-run (if repaired) + repair LLM
  t_exec = the FINAL .run() (or round-1 run if it was clean)

Run:
  python codex_repair_runner.py --cell pz_mmqa --n 60
Output:
  logs/codex_repair/<bench>_checkpoint_gpt-5-mini__codex_repair.jsonl
"""
from __future__ import annotations
import argparse, json, re, sys, time, traceback
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try: _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception: pass

from dotenv import load_dotenv
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

import palimpzest as pz  # noqa: E402
from evaluation.codex_baseline import (  # noqa: E402
    _system_prompt_for, _build_user_msg, _build_namespace, _price_for,
    _get_openai_client,
)
from evaluation.codex_official_runner import (  # noqa: E402
    _load_mmqa_pool, _extract_answer_pz, _extract_answer_df, CELLS,
)
from evaluation.benchmarks._judge import llm_semantic_metric  # noqa: E402

MODEL = "gpt-5.1-codex-mini"
LOGDIR = ROOT / "logs" / "codex_repair"
STRAT60_FILE = ROOT / "logs" / "efficiency" / "stratified60_ids.json"
DS_TO_STRAT60_KEY = {"mmqa": "MMQA", "hotpotqa": "HotpotQA", "hybridqa": "HybridQA",
                     "tatqa": "TAT-QA", "manymodalqa": "ManyModalQA"}


def _gen(messages: list[dict]) -> tuple[str, float, float]:
    """One Responses API call. Returns (code, cost_usd, wall_s)."""
    client = _get_openai_client()
    t0 = time.perf_counter()
    r = client.responses.create(model=MODEL, input=messages,
                                reasoning={"effort": "medium"})
    dt = time.perf_counter() - t0
    u = getattr(r, "usage", None)
    in_t = getattr(u, "input_tokens", 0) or 0 if u else 0
    out_t = getattr(u, "output_tokens", 0) or 0 if u else 0
    cached = 0
    itd = getattr(u, "input_tokens_details", None) if u else None
    if itd is not None:
        cached = getattr(itd, "cached_tokens", 0) or 0
    price = _price_for(MODEL)
    cost = (max(0, in_t - cached) * price["input"] + cached * price["input"] * 0.1
            + out_t * price["output"]) / 1e6
    code = (getattr(r, "output_text", None) or "").strip()
    if code.startswith("```"):
        code = re.sub(r"^```(?:python)?\s*", "", code)
        code = re.sub(r"\s*```$", "", code)
    return code, cost, dt


def _run_pipeline(backend: str, code: str, ctx: dict, question: str):
    """Exec the code end-to-end. Returns (pred|None, err|None, elapsed)."""
    t = time.perf_counter()
    try:
        ns = _build_namespace(backend, ctx, question, MODEL)
        exec(code, ns)
        rds = ns.get("result_ds")
        if rds is None:
            raise RuntimeError("code did not define `result_ds`")
        if backend == "pz":
            cfg = pz.QueryProcessorConfig(available_models=[pz.Model.GPT_5_MINI],
                                          max_workers=8, join_parallelism=2)
            out = rds.run(config=cfg, max_quality=False)
            a = _extract_answer_pz(out)
        else:
            a = _extract_answer_df(rds)
        pred = a if (a and str(a).strip() not in ("", "Error")) else "Error"
        return pred, None, time.perf_counter() - t
    except Exception as e:
        return None, f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}", time.perf_counter() - t


_REPAIR = ("The code you generated was executed and raised the following error:\n\n"
           "```\n{err}\n```\n\n"
           "Output a corrected version of the FULL program. Same rules as before: "
           "output ONLY Python code, assign the final result to `result_ds`, do not "
           "call .run(). Make the smallest change needed to fix the error.")


def run_one(backend, ds, qid, resolve):
    question, ctx, golds = resolve(qid)
    system = _system_prompt_for(backend, ds)
    user = _build_user_msg(question, ctx, backend)
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]

    cost = 0.0
    code1, c1, llm1 = _gen(msgs)
    cost += c1
    pred1, err1, run1 = _run_pipeline(backend, code1, ctx, question)

    repaired = False
    if err1 is None:
        pred, t_map, t_exec, last = pred1, llm1, run1, ""
    else:
        repaired = True
        msgs.append({"role": "assistant", "content": code1})
        msgs.append({"role": "user", "content": _REPAIR.format(err=err1[:2000])})
        code2, c2, llm2 = _gen(msgs)
        cost += c2
        pred2, err2, run2 = _run_pipeline(backend, code2, ctx, question)
        pred = pred2 if pred2 is not None else "Error"
        t_map = llm1 + run1 + llm2          # round1 LLM + feedback run + repair LLM
        t_exec = run2                       # final run
        last = (f"post-repair {err2.splitlines()[0]}" if err2 else "")

    from evaluation.benchmarks.abacus_mmqa import exact_match, f1_score
    em = exact_match(pred, golds)
    f1 = max(f1_score(pred, g) for g in golds)
    j = llm_semantic_metric(question, golds, pred, model="gpt-5-mini")
    return {
        "_ckpt_id": qid, "question": question, "gold": golds[0],
        "pred_codex_repair": pred, "em_codex_repair": em, "f1_codex_repair": f1,
        "llm_codex_repair": j["score"], "llm_reason_codex_repair": j.get("reason", ""),
        "cost_codex_repair": cost, "time_mapping_codex_repair": t_map,
        "time_exec_codex_repair": t_exec, "time_total_codex_repair": t_map + t_exec,
        "repaired_codex_repair": repaired,
        "succeeded": pred not in ("Error", ""), "last_err": last,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True, help=f"one of {list(CELLS)}")
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()
    cfg = CELLS[args.cell]
    backend, ds = cfg["backend"], cfg["ds"]
    LOGDIR.mkdir(parents=True, exist_ok=True)
    out_path = LOGDIR / f"{cfg['bench_slug']}_checkpoint_gpt-5-mini__codex_repair.jsonl"

    ids = [str(x) for x in json.loads(STRAT60_FILE.read_text(encoding="utf-8"))[DS_TO_STRAT60_KEY[ds]]][:args.n]
    done = set()
    if out_path.exists():
        done = {json.loads(l)["_ckpt_id"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    resolve = cfg["load_pool"]()
    print(f"[{args.cell}] backend={backend} ds={ds} ids={len(ids)} (resume skips {len(done)})")
    for i, qid in enumerate(ids):
        if qid in done:
            print(f"[{i+1}/{len(ids)}] {qid[:16]} skip"); continue
        print(f"[{i+1}/{len(ids)}] {qid[:16]}")
        try:
            row = run_one(backend, ds, qid, resolve)
        except Exception as e:
            print(f"  HARNESS ERROR {type(e).__name__}: {e}"); traceback.print_exc(); continue
        print(f"  -> pred={row['pred_codex_repair']!r} em={row['em_codex_repair']} "
              f"f1={row['f1_codex_repair']:.2f} llm={row['llm_codex_repair']} "
              f"repaired={row['repaired_codex_repair']} "
              f"t_map={row['time_mapping_codex_repair']:.0f}s t_exec={row['time_exec_codex_repair']:.0f}s "
              f"${row['cost_codex_repair']:.4f}")
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if rows:
        import statistics as st
        ok = sum(r["succeeded"] for r in rows)
        rep = sum(1 for r in rows if r["repaired_codex_repair"])
        print(f"\n===== {args.cell} codex+repair — N={len(rows)} =====")
        print(f"success={ok} ({100*ok/len(rows):.0f}%) repaired={rep} "
              f"EM={100*st.mean(r['em_codex_repair'] for r in rows):.1f} "
              f"F1={100*st.mean(r['f1_codex_repair'] for r in rows):.1f} "
              f"LLM={100*st.mean(r['llm_codex_repair'] for r in rows):.1f} "
              f"${st.mean(r['cost_codex_repair'] for r in rows):.4f}/q")


if __name__ == "__main__":
    main()
