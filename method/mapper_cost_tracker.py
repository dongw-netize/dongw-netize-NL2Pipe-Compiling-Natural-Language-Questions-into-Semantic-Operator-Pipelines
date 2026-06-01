"""
mapper_cost_tracker.py — Track LLM API costs.

Two independent scopes (chosen by which context manager you open):

    from method.mapper_cost_tracker import track_costs

    # 1. track_costs() — captures openai.chat.completions ONLY.
    #    This is the original mapper-only tracker; all existing benchmark
    #    cost columns (cost_naive / cost_hardcoded / cost_compiled / cost_codetree)
    #    were measured with this. Do NOT change its semantics — pipelines that
    #    aren't being re-run rely on cost_<pipeline> meaning "mapper LLM cost"
    #    historically.
    with track_costs() as t:
        result_ds = build_lotus_naive_dataflow(...)
    print(f"mapper cost = ${t.total_usd:.4f}")


    from method.mapper_cost_tracker import track_full_costs

    # 2. track_full_costs() — captures ALL THREE LLM API entry points:
    #      - openai.chat.completions  (mapper-layer calls)
    #      - openai.responses         (Codex codegen + Nirvana exec ops)
    #      - litellm.completion       (LOTUS sem_*, PZ semantic ops during exec)
    #    Use this around the Codex pipeline block in benchmarks to get
    #    total = codegen + exec. Subtract the returned mapper cost
    #    to get exec-only cost.
    with track_full_costs() as t_all:
        codex_ds, cost_codex_mapper, time_mapping_codex = build_codex_dataflow(...)
    cost_codex_exec = max(0.0, t_all.total_usd - cost_codex_mapper)
    cost_codex_tot  = t_all.total_usd

Implementation notes
--------------------
- Two independent thread-local stacks: ``_chat_stack`` (track_costs) and
  ``_full_stack`` (track_full_costs). Each hook records into its own stack's
  topmost tracker only — so opening track_costs() does NOT pollute
  track_full_costs() and vice versa.
- ALL THREE API hooks are installed once per process so the trackers are
  ready when either context manager is opened. They are no-ops when no
  matching tracker is active.
- Unknown model names fall back to zero pricing.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

# USD per 1M tokens. Keep in sync with https://platform.openai.com/docs/pricing
_PRICES: dict[str, dict[str, float]] = {
    # gpt-5.4 family
    "gpt-5.4-mini": {"input": 0.75, "output": 4.50},
    "gpt-5.4-nano": {"input": 0.20, "output": 1.25},
    "gpt-5.4":      {"input": 2.50, "output": 15.00},
    # gpt-5.2
    "gpt-5.2":      {"input": 1.75, "output": 14.00},
    # Codex-tuned (Responses API only)
    "gpt-5.1-codex-mini": {"input": 1.00, "output": 5.00},
    "gpt-5.3-codex":      {"input": 1.75, "output": 14.00},
    # gpt-5 family
    "gpt-5-mini":   {"input": 0.25, "output": 2.00},
    "gpt-5-nano":   {"input": 0.05, "output": 0.40},
    "gpt-5":        {"input": 1.25, "output": 10.00},
    # gpt-4 family
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4.1-nano": {"input": 0.10, "output": 0.40},
    "gpt-4.1":      {"input": 2.00, "output": 8.00},
    "gpt-4o-mini":  {"input": 0.15, "output": 0.60},
    "gpt-4o":       {"input": 2.50, "output": 10.00},
}


def _price_for(model: str) -> dict[str, float]:
    if model in _PRICES:
        return _PRICES[model]
    bare = model.split("/")[-1] if "/" in model else model
    if bare in _PRICES:
        return _PRICES[bare]
    for k in _PRICES:
        if bare.startswith(k):
            return _PRICES[k]
    return {"input": 0.0, "output": 0.0}


@dataclass
class CostTracker:
    total_usd: float = 0.0
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_sec: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        elapsed_sec: float = 0.0,
    ) -> None:
        prices = _price_for(model)
        cost = (
            prompt_tokens * prices["input"] + completion_tokens * prices["output"]
        ) / 1e6
        with self._lock:
            self.total_usd += cost
            self.calls += 1
            self.input_tokens += prompt_tokens
            self.output_tokens += completion_tokens
            self.elapsed_sec += elapsed_sec


_tls = threading.local()


def _chat_stack() -> list[CostTracker]:
    """Stack of trackers that capture ONLY openai.chat.completions calls.
    Pushed by track_costs(). Mapper-only semantics (preserves historical
    cost_<pipeline> meaning across non-Codex baselines)."""
    if not hasattr(_tls, "chat_stack"):
        _tls.chat_stack = []
    return _tls.chat_stack


def _full_stack() -> list[CostTracker]:
    """Stack of trackers that capture chat.completions + responses + litellm.
    Pushed by track_full_costs(). Total-cost semantics (Codex codegen + exec)."""
    if not hasattr(_tls, "full_stack"):
        _tls.full_stack = []
    return _tls.full_stack


_patched = False


def _ensure_patched() -> None:
    global _patched
    if _patched:
        return

    # ---- 1. openai.resources.chat.completions.Completions.create -----
    # Used by smart_mapper (Linker/Bridge/Phase A/Phase B), naive/codetree/HC
    # mapper calls, benchmarks/_judge.py. Records into BOTH the chat stack
    # AND the full stack (a chat call is part of both "mapper-only" and "total").
    try:
        from openai.resources.chat.completions import Completions  # type: ignore
        _orig_chat = Completions.create

        def _tracked_chat(self, *args, **kwargs):
            _t0 = time.perf_counter()
            resp = _orig_chat(self, *args, **kwargs)
            _elapsed = time.perf_counter() - _t0
            chat = _chat_stack()
            full = _full_stack()
            if chat or full:
                model = kwargs.get("model") or (args[0] if args else "unknown")
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    pt = getattr(usage, "prompt_tokens", 0) or 0
                    ct = getattr(usage, "completion_tokens", 0) or 0
                    if chat:
                        chat[-1].record(str(model), pt, ct, elapsed_sec=_elapsed)
                    if full:
                        full[-1].record(str(model), pt, ct, elapsed_sec=_elapsed)
            return resp

        Completions.create = _tracked_chat
    except Exception:
        pass

    # ---- 2. openai.resources.responses.Responses.create --------------
    # Used by codex_baseline._run_codex AND by Nirvana's llm_backbone during
    # exec(). Records into the FULL stack only — NOT into the chat stack
    # (so existing non-Codex `track_costs()` wraps keep their mapper-only
    # semantics even when a backend's exec phase happens to call Responses).
    try:
        from openai.resources.responses import Responses  # type: ignore
        _orig_resp = Responses.create

        def _tracked_resp(self, *args, **kwargs):
            _t0 = time.perf_counter()
            r = _orig_resp(self, *args, **kwargs)
            _elapsed = time.perf_counter() - _t0
            full = _full_stack()
            if full:
                model = kwargs.get("model") or (args[0] if args else "unknown")
                usage = getattr(r, "usage", None)
                if usage is not None:
                    # Responses uses input_tokens / output_tokens (output
                    # already includes reasoning).
                    in_tok = getattr(usage, "input_tokens", 0) or 0
                    out_tok = getattr(usage, "output_tokens", 0) or 0
                    full[-1].record(str(model), in_tok, out_tok, elapsed_sec=_elapsed)
            return r

        Responses.create = _tracked_resp
    except Exception:
        pass

    # ---- 3. litellm.completion ---------------------------------------
    # Used by LOTUS (lotus.models.LM) and PZ (palimpzest internals) during
    # exec(). Records into the FULL stack only — same isolation as #2.
    try:
        import litellm  # type: ignore
        _orig_lite = litellm.completion

        def _tracked_lite(*args, **kwargs):
            _t0 = time.perf_counter()
            resp = _orig_lite(*args, **kwargs)
            _elapsed = time.perf_counter() - _t0
            full = _full_stack()
            if full:
                model = kwargs.get("model") or (args[0] if args else "unknown")
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    pt = getattr(usage, "prompt_tokens", 0) or 0
                    ct = getattr(usage, "completion_tokens", 0) or 0
                    full[-1].record(str(model), pt, ct, elapsed_sec=_elapsed)
            return resp

        litellm.completion = _tracked_lite
    except Exception:
        pass

    _patched = True


@contextmanager
def track_costs() -> Iterator[CostTracker]:
    """Mapper-only tracker. Captures openai.chat.completions calls.

    Existing benchmarks all use this. Preserves historical
    cost_<pipeline> = mapper-only-LLM-cost meaning across the non-Codex
    pipelines.
    """
    _ensure_patched()
    t = CostTracker()
    _chat_stack().append(t)
    try:
        yield t
    finally:
        _chat_stack().pop()


@contextmanager
def track_full_costs() -> Iterator[CostTracker]:
    """Full tracker. Captures openai.chat.completions + openai.responses +
    litellm.completion. Use around the Codex pipeline block to measure
    total cost (codegen + downstream sem_*/nv.ops exec).

    cost_exec = t.total_usd - cost_codex_mapper (the mapper-side cost
    returned by build_codex_dataflow), since the only mapper-side call
    in that block goes through openai.responses (captured by this tracker).
    """
    _ensure_patched()
    t = CostTracker()
    _full_stack().append(t)
    try:
        yield t
    finally:
        _full_stack().pop()
