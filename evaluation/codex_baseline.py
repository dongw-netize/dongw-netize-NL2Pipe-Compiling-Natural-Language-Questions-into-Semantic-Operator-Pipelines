"""
codex_baseline.py — Codex code-generation baseline for all three backends.

Mirrors the (lotus/pz/nirvana)_naive_baseline structure. As of 2026-05 this
calls OpenAI's Responses API (with OPENAI_API_KEY) targeting the Codex-tuned
model gpt-5.1-codex-mini. The earlier Codex SDK + ChatGPT-subscription path
was abandoned because the ChatGPT Plus quota cannot support the 4500-query
full sweep at reasoning_effort='medium'.

Default model is gpt-5.1-codex-mini, the mini-tier Codex model served via
/v1/responses. Standard /v1/chat/completions returns 404 for codex-named
models, hence the Responses-API requirement.

Usage in benchmarks:

    from evaluation.codex_baseline import build_codex_dataflow

    for sample in samples:
        ds, cost_usd, mapping_sec = build_codex_dataflow(
            question=question,
            resolved_context=resolved_context,
            backend="lotus",          # "lotus" | "pz" | "nirvana"
            dataset="hotpotqa",
            model="gpt-5.1-codex-mini",
        )

NOTE on cost:
- Cost is now REAL money billed to the OPENAI_API_KEY account (not a
  subscription-equivalent estimate as in the SDK era).
- The mapper_cost_tracker monkey-patch does NOT capture Codex calls (we go
  through openai.resources.responses, not chat.completions). That's why this
  function returns cost separately.
"""
from __future__ import annotations

import os
import re
import sys
import copy
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ============================================================================
# Centralised quota / rate-limit detector
# ============================================================================
def is_codex_quota_error(exc: BaseException) -> bool:
    """True for either OpenAI API 429 or Codex SDK ChatGPT-subscription quota errors.

    Codex SDK (subscription mode) raises RuntimeError with phrases like
    "You've hit your usage limit. Upgrade to Pro ... try again at 5:18 AM".
    Older API-based detection ("429" / "rate") misses these, causing the
    benchmark loop to burn time on 300 guaranteed-fail samples.
    """
    s = str(exc).lower()
    name = type(exc).__name__.lower()
    return (
        "ratelimiterror" in name
        or "429" in s
        or "rate limit" in s
        or "usage limit" in s
        or "upgrade to pro" in s
        or "hit your" in s
        or "quota" in s
    )


# ============================================================================
# Codex SDK pricing (USD per 1M tokens). VERIFY at platform.openai.com/docs/pricing.
# ============================================================================
_CODEX_PRICES: dict[str, dict[str, float]] = {
    # All verified 2026-04 from platform.openai.com (cached input = input / 10)
    "gpt-5.4-mini":         {"input": 0.75, "output": 4.50},
    "gpt-5.4-nano":         {"input": 0.20, "output": 1.25},
    "gpt-5.4":              {"input": 2.50, "output": 15.00},
    "gpt-5.3-codex":        {"input": 1.75, "output": 14.00},
    "gpt-5.2":              {"input": 1.75, "output": 14.00},
    # TODO: verify gpt-5.1-codex-mini pricing at platform.openai.com/docs/pricing.
    # Placeholder estimate (codex-tuned mini-tier, between standard mini and full codex).
    "gpt-5.1-codex-mini":   {"input": 1.00, "output": 5.00},
}


def _price_for(model: str) -> dict[str, float]:
    if model in _CODEX_PRICES:
        return _CODEX_PRICES[model]
    for k in _CODEX_PRICES:
        if model.startswith(k):
            return _CODEX_PRICES[k]
    return {"input": 0.0, "output": 0.0}


# ============================================================================
# Codex call via OpenAI Responses API (API-key auth, NOT ChatGPT subscription)
# ============================================================================
# As of 2026-05 we switched from the Codex SDK (ChatGPT-subscription auth) to
# OpenAI's Responses API + OPENAI_API_KEY. Codex-tuned models like
# gpt-5.1-codex-mini are ONLY served via /v1/responses, not /v1/chat/completions.
# Cost is now real money charged to the API account, not a "subscription-equivalent
# estimate". The `codex` arg in the legacy function signature is now ignored
# (kept for call-site compatibility while we transition).

_openai_client = None


def _get_openai_client():
    global _openai_client
    if _openai_client is None:
        import openai
        _openai_client = openai.OpenAI()
    return _openai_client


def _run_codex(codex, system_text: str, user_text: str, model: str) -> tuple[str, float, float]:
    """Generate code via OpenAI Responses API. Returns (code, cost_usd, dt_sec).

    `codex` parameter is IGNORED — retained for backward compatibility with
    callers that still pass a Codex SDK session object. Cost is computed from
    `usage` regardless of downstream exec success/failure; caller must record
    it before any extraction can fail.
    """
    client = _get_openai_client()
    print(
        f"  [Codex] thinking... prompt={len(system_text) + len(user_text)} chars, model={model}",
        flush=True,
    )
    t0 = time.perf_counter()
    r = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": system_text},
            {"role": "user",   "content": user_text},
        ],
        reasoning={"effort": "medium"},
    )
    dt = time.perf_counter() - t0

    # --- Pull token counts from Responses API usage object ---
    u = getattr(r, "usage", None)
    in_tok = out_tok = reasoning_tok = cached_tok = 0
    if u is not None:
        in_tok = getattr(u, "input_tokens", 0) or 0
        out_tok = getattr(u, "output_tokens", 0) or 0  # includes reasoning
        otd = getattr(u, "output_tokens_details", None)
        if otd is not None:
            reasoning_tok = getattr(otd, "reasoning_tokens", 0) or 0
        itd = getattr(u, "input_tokens_details", None)
        if itd is not None:
            cached_tok = getattr(itd, "cached_tokens", 0) or 0

    # --- Cost: cached input @ 1/10x, regular input + output @ list price ---
    price = _price_for(model)
    non_cached_in = max(0, in_tok - cached_tok)
    cost = (
        non_cached_in * price["input"]
        + cached_tok * price["input"] * 0.1
        + out_tok * price["output"]
    ) / 1e6

    print(
        f"  [Codex] done in {dt:.1f}s | tokens in={in_tok} "
        f"(cached={cached_tok}) out={out_tok} "
        f"reasoning={reasoning_tok} | est ${cost:.4f}",
        flush=True,
    )

    # --- Extract code from Responses output ---
    code = getattr(r, "output_text", None) or ""
    if not code:
        # Fallback: walk the structured output tree
        for item in getattr(r, "output", []) or []:
            for c in getattr(item, "content", []) or []:
                t = getattr(c, "text", None)
                if isinstance(t, str) and t.strip():
                    code += t
    code = code.strip() if code else ""
    if code.startswith("```"):
        code = re.sub(r"^```(?:python)?\s*", "", code)
        code = re.sub(r"\s*```$", "", code)
    return code, cost, dt


# ============================================================================
# User message builder (shared across backends — same as naive baselines)
# ============================================================================
def _build_user_msg(question: str, resolved_context: dict, backend: str) -> str:
    parts = [f"## Question\n{question}", "\n## Available Data"]

    if resolved_context.get("table_rows"):
        rows = resolved_context["table_rows"]
        cols = [k for k in rows[0].keys() if k not in ("question", "row_index")]
        sample_rows = rows[:3]
        sample_str = "\n".join(
            "  " + str({k: v for k, v in r.items() if k not in ("question",)})
            for r in sample_rows
        )
        parts.append(
            f"table_rows: {len(rows)} rows, columns: {cols}\n"
            f"Sample rows:\n{sample_str}"
        )
    else:
        parts.append("table_rows: empty (not available)")

    if resolved_context.get("text_docs"):
        docs = resolved_context["text_docs"]
        fields = list(docs[0].keys())
        doc_ids = [d.get("doc_id", "?") for d in docs[:5]]
        parts.append(
            f"text_docs: {len(docs)} documents, fields: {fields}\n"
            f"Sample doc_ids: {doc_ids}"
        )
    else:
        parts.append("text_docs: empty (not available)")

    if resolved_context.get("image_docs"):
        docs = resolved_context["image_docs"]
        fields = list(docs[0].keys())
        parts.append(f"image_docs: {len(docs)} images, fields: {fields}")
    else:
        parts.append("image_docs: empty (not available)")

    if backend == "lotus":
        task = (
            "\n## Task\n"
            "Generate Python code to build a LOTUS dataflow that answers the question above.\n"
            "The final variable must be `result_ds` with an 'answer' column.\n"
            "Remember: ALL operator instructions MUST use {column_name} syntax."
        )
    elif backend == "pz":
        task = (
            "\n## Task\n"
            "Generate Python code to build a PZ dataflow that answers the question above.\n"
            "The final variable must be `result_ds` with an 'answer' column."
        )
    elif backend == "nirvana":
        task = (
            "\n## Task\nGenerate Python code using Nirvana operators to answer the question.\n"
            "The final variable must be `result_ds` with an 'answer' column."
        )
    else:
        raise ValueError(f"unknown backend: {backend!r}")
    parts.append(task)
    return "\n".join(parts)


# ============================================================================
# Backend dispatch — system prompt + namespace + exec
# ============================================================================
def _system_prompt_for(backend: str, dataset: str) -> str:
    if backend == "lotus":
        from method.lotus_naive_baseline import (
            _NAIVE_SYSTEM,
            _load_lotus_official_doc,
            _load_dataset_desc,
        )
        return _NAIVE_SYSTEM.format(
            lotus_doc=_load_lotus_official_doc(),
            dataset_desc=_load_dataset_desc(dataset),
        )
    if backend == "pz":
        from method.naive_baseline import (
            _NAIVE_SYSTEM,
            _load_pz_official_doc,
            _load_dataset_desc,
        )
        return _NAIVE_SYSTEM.format(
            pz_doc=_load_pz_official_doc(),
            dataset_desc=_load_dataset_desc(dataset),
        )
    if backend == "nirvana":
        from method.nirvana_naive_baseline import (
            _NAIVE_SYSTEM,
            _load_nirvana_official_doc,
            _load_dataset_desc,
        )
        return _NAIVE_SYSTEM.format(
            nirvana_doc=_load_nirvana_official_doc(),
            dataset_desc=_load_dataset_desc(dataset),
        )
    raise ValueError(f"unknown backend: {backend!r}")


def _build_namespace(backend: str, resolved_context: dict, question: str, model: str) -> dict:
    """Build the exec namespace for the generated Codex code.

    NOTE: `model` is the CODEGEN model (e.g. gpt-5.1-codex-mini) — used only
    inside _run_codex to actually generate the code. The DSL operators in the
    generated code (lotus sem_*, nirvana nv.ops, palimpzest semantic ops) use
    OpenAI Chat Completions internally, which does NOT support Codex-only
    models. So for execution we hardcode `gpt-5-mini` (matching every other
    baseline) regardless of what model was used to generate the code.
    """
    EXEC_MODEL = "gpt-5-mini"  # decoupled from codegen model
    base = {
        "table_rows": copy.deepcopy(resolved_context.get("table_rows", [])),
        "text_docs": copy.deepcopy(resolved_context.get("text_docs", [])),
        "image_docs": copy.deepcopy(resolved_context.get("image_docs", [])),
        "question": question,
    }
    if backend == "lotus":
        import pandas as pd
        import lotus as _lotus_mod
        from lotus.models import LM
        # PATCH: gpt-5-mini is reasoning-only and rejects temperature=0.0
        # (which LOTUS's default LM passes via litellm). Without this,
        # every sem_* call gets a 400 and litellm wraps it as a vague
        # "Connection error" that propagates up as the codegen exec failure.
        # Setting drop_params=True tells litellm to silently strip unsupported
        # params (temperature in this case) before sending.
        import litellm as _litellm
        _litellm.drop_params = True
        if _lotus_mod.settings.lm is None:
            _lotus_mod.settings.configure(lm=LM(model=EXEC_MODEL))
        base.update({"pd": pd, "lotus": _lotus_mod})
        return base
    if backend == "pz":
        import palimpzest as pz
        base.update({"pz": pz})
        return base
    if backend == "nirvana":
        import pandas as pd
        import nirvana as nv
        nv.configure_llm_backbone(model_name=EXEC_MODEL, api_key=os.getenv("OPENAI_API_KEY"))
        # PATCH: gpt-5-mini is a reasoning-only model and rejects the
        # `temperature` parameter in Responses API requests. Nirvana's
        # LLMBackbone always sends temperature=config.temperature, which
        # triggers a 400 that is silently swallowed inside the try/except,
        # leaving `llm_output` unbound → downstream UnboundLocalError.
        # Same patch as in backends/nirvana/adapter.py: set temperature=None
        # so the SDK omits the field. Naive/HC/CP baselines go through the
        # adapter's pipeline_exec_context which does this; the Codex baseline
        # builds its own namespace so it needs the same patch here.
        from nirvana.ops.base import BaseOperation
        if BaseOperation.llm is not None:
            BaseOperation.llm.config.temperature = None
        base.update({"pd": pd, "nv": nv})
        return base
    raise ValueError(f"unknown backend: {backend!r}")


# ============================================================================
# Main entry point
# ============================================================================
def build_codex_dataflow(
    question: str,
    resolved_context: dict,
    backend: str,
    dataset: str,
    codex=None,
    model: str = "gpt-5.1-codex-mini",
) -> tuple[object, float, float]:
    """Generate code via OpenAI Responses API for the given backend, exec it, return (result_ds, cost_usd, mapping_time_sec).

    Args:
        question: Natural language question.
        resolved_context: dict with table_rows / text_docs / image_docs / etc.
        backend: "lotus" | "pz" | "nirvana".
        dataset: Dataset name (e.g. "hotpotqa") — used to load dataset desc.
        codex: IGNORED (legacy parameter from Codex SDK era). Kept for call-site
               compatibility. The OpenAI API client is created lazily inside
               _run_codex from $OPENAI_API_KEY.
        model: Codex-tuned model slug served via /v1/responses, default gpt-5.1-codex-mini.

    Returns:
        (result_ds, cost_usd, mapping_time_sec). cost_usd is the real billed
        OpenAI API cost (charged to OPENAI_API_KEY). mapping_time_sec is the
        wall-clock duration of the Responses API call (the codegen step),
        excluding subsequent exec().

        Cost and mapping_time are recorded BEFORE exec, so even if exec
        fails the caller can still account for the API spend that
        already happened.

    Raises:
        Whatever the generated code raises during exec(). The cost is
        attached to the exception via `e._codex_cost_usd` and the mapping
        time via `e._codex_mapping_sec` so caller can recover both.
    """
    if backend not in ("lotus", "pz", "nirvana"):
        raise ValueError(f"backend must be 'lotus', 'pz', or 'nirvana', got {backend!r}")

    system = _system_prompt_for(backend, dataset)
    user_msg = _build_user_msg(question, resolved_context, backend)
    code, cost_usd, mapping_sec = _run_codex(codex, system, user_msg, model)

    print(f"  [Codex] Generated {len(code)} chars of code")
    for line in code.split("\n"):
        print(f"    | {line}")

    namespace = _build_namespace(backend, resolved_context, question, model)
    try:
        exec(code, namespace)
    except Exception as e:
        import traceback as _tb
        print(f"  [Codex exec ERROR] {type(e).__name__}: {e}")
        _tb.print_exc()
        # Re-raise but attach cost + mapping_time so caller can recover them
        e._codex_cost_usd = cost_usd  # type: ignore[attr-defined]
        e._codex_mapping_sec = mapping_sec  # type: ignore[attr-defined]
        raise

    result_ds = namespace.get("result_ds")
    if result_ds is None:
        err = RuntimeError("Codex code did not produce `result_ds`")
        err._codex_cost_usd = cost_usd  # type: ignore[attr-defined]
        err._codex_mapping_sec = mapping_sec  # type: ignore[attr-defined]
        raise err

    return result_ds, cost_usd, mapping_sec
