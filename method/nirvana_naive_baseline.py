# nirvana_naive_baseline.py
"""
Naive LLM Baseline for Nirvana: single-shot code generation without multi-agent planning.

The LLM receives:
  - Official Nirvana documentation (crawled from GitHub docs)
  - The question + available data context
  → LLM directly generates Nirvana executable code

No project-specific helpers, constraints, or golden examples.
"""
import os, re, copy
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

import nest_asyncio
nest_asyncio.apply()

load_dotenv()

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_BACKENDS_DIR = _PROJECT_ROOT / "backends"

_nirvana_doc_cache: str | None = None
_dataset_desc_cache: dict = {}


def _load_nirvana_official_doc() -> str:
    """Load official Nirvana documentation from crawl cache."""
    global _nirvana_doc_cache
    if _nirvana_doc_cache is not None:
        return _nirvana_doc_cache

    cache_path = _PROJECT_ROOT / ".doc_cache" / "raw.githubusercontent.com.md"
    if cache_path.exists():
        _nirvana_doc_cache = cache_path.read_text(encoding="utf-8")
        print(f"  [Naive LLM] Loaded official Nirvana docs from cache ({len(_nirvana_doc_cache)} chars)")
    else:
        from method.gen_reference import crawl_docs, summarize_docs
        print("  [Naive LLM] Crawling official Nirvana docs...")
        raw = crawl_docs("https://raw.githubusercontent.com/JunHao-Zhu/nirvana/main/docs/docs/index.md")
        _nirvana_doc_cache = summarize_docs(raw)
        cache_path.parent.mkdir(exist_ok=True)
        cache_path.write_text(_nirvana_doc_cache, encoding="utf-8")

    return _nirvana_doc_cache


def _load_dataset_desc(dataset: str) -> str:
    """Load dataset description JSON and format as readable text."""
    if dataset in _dataset_desc_cache:
        return _dataset_desc_cache[dataset]

    json_path = _BACKENDS_DIR / f"{dataset}.json"
    if not json_path.exists():
        _dataset_desc_cache[dataset] = ""
        return ""

    import json
    with open(json_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    parts = [f"Dataset: {config.get('name', dataset)}"]
    parts.append(config.get("description", ""))

    if "data_sources" in config:
        parts.append("\nData Sources:")
        for source, info in config["data_sources"].items():
            parts.append(f"  - {source}: {info.get('description', '')}")
            parts.append(f"    fields: {info.get('fields', '?')}")

    text = "\n".join(parts)
    _dataset_desc_cache[dataset] = text
    print(f"  [Naive LLM] Loaded dataset description for '{dataset}' ({len(text)} chars)")
    return text


_NAIVE_SYSTEM = """\
You are a Python code generator for the Nirvana semantic operator framework.
Given a question and available data, generate Python code that uses Nirvana
operators to answer the question.

## Nirvana Official Documentation

{nirvana_doc}

## Dataset Description

{dataset_desc}

## Rules
- Output ONLY Python code. No markdown fences, no explanations, no comments.
- The last line must assign the final DataFrame to `result_ds`.
- `result_ds` must be a pandas DataFrame with an "answer" column.
- Use `nv.ops.filter()`, `nv.ops.join()`, `nv.ops.reduce()`, `nv.ops.map()` for semantic operations.
- After `nv.ops.filter()`, apply the boolean mask: `df_filtered = df[filter_result.output].reset_index(drop=True)`
- After `nv.ops.join()`, build joined DataFrame using join_result.left_join_keys and right_join_keys.
- For the final answer, use `nv.ops.reduce()` and extract `reduce_result.output`.
- Do NOT create fake/placeholder data. Use the provided variables directly.
- Do NOT import anything. `pd`, `nv` (nirvana) are already available.
- Do NOT call `nv.configure_llm_backbone()` — the model is already configured.
- Available namespace variables: `pd`, `nv`, `table_rows` (list[dict]),
  `text_docs` (list[dict]), `image_docs` (list[dict]), `question` (str).
"""


def build_nirvana_naive_dataflow(
    question: str,
    resolved_context: dict,
    dataset: str = "mmqa",
    model: str = "gpt-5-mini",
):
    """
    Single-shot LLM code generation baseline for Nirvana.
    Returns a pandas DataFrame with an 'answer' column.
    """
    import pandas as pd
    import nirvana as nv

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    nirvana_doc = _load_nirvana_official_doc()
    dataset_desc = _load_dataset_desc(dataset)
    system = _NAIVE_SYSTEM.format(nirvana_doc=nirvana_doc, dataset_desc=dataset_desc)

    # Build user message
    user_parts = [f"## Question\n{question}", "\n## Available Data"]

    if resolved_context.get("table_rows"):
        rows = resolved_context["table_rows"]
        cols = [k for k in rows[0].keys() if k not in ("question", "row_index")]
        sample_str = "\n".join(
            "  " + str({k: v for k, v in r.items() if k not in ("question",)})
            for r in rows[:3]
        )
        user_parts.append(f"table_rows: {len(rows)} rows, columns: {cols}\nSample:\n{sample_str}")
    else:
        user_parts.append("table_rows: empty")

    if resolved_context.get("text_docs"):
        docs = resolved_context["text_docs"]
        fields = list(docs[0].keys())
        user_parts.append(f"text_docs: {len(docs)} documents, fields: {fields}")
    else:
        user_parts.append("text_docs: empty")

    if resolved_context.get("image_docs"):
        docs = resolved_context["image_docs"]
        fields = list(docs[0].keys())
        user_parts.append(f"image_docs: {len(docs)} images, fields: {fields}")
    else:
        user_parts.append("image_docs: empty")

    user_parts.append(
        "\n## Task\nGenerate Python code using Nirvana operators to answer the question.\n"
        "The final variable must be `result_ds` with an 'answer' column."
    )

    user_msg = "\n".join(user_parts)

    gen_kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_msg},
        ],
    }
    if "gpt-5" not in model:
        gen_kwargs["temperature"] = 0.2

    resp = client.chat.completions.create(**gen_kwargs)
    code = resp.choices[0].message.content.strip()

    if code.startswith("```"):
        code = re.sub(r"^```(?:python)?\s*", "", code)
        code = re.sub(r"\s*```$", "", code)

    tokens = 0
    usage = getattr(resp, "usage", None)
    if usage:
        tokens = int(getattr(usage, "total_tokens", 0) or 0)

    print(f"  [Naive LLM] Generated {len(code)} chars of code, {tokens} tokens")
    for line in code.split("\n"):
        print(f"    | {line}")

    # Configure Nirvana
    nv.configure_llm_backbone(model_name=model, api_key=os.getenv("OPENAI_API_KEY"))

    # gpt-5-mini doesn't support temperature in Responses API
    from nirvana.ops.base import BaseOperation
    if BaseOperation.llm:
        BaseOperation.llm.config.temperature = None

    namespace = {
        "pd": pd,
        "nv": nv,
        "table_rows": copy.deepcopy(resolved_context.get("table_rows", [])),
        "text_docs": copy.deepcopy(resolved_context.get("text_docs", [])),
        "image_docs": copy.deepcopy(resolved_context.get("image_docs", [])),
        "question": question,
    }

    try:
        exec(code, namespace)
    except Exception as e:
        import traceback as _tb
        print(f"  [Naive LLM exec ERROR] {type(e).__name__}: {e}")
        _tb.print_exc()
        raise

    result_ds = namespace.get("result_ds")
    if result_ds is None:
        raise RuntimeError("Naive LLM code did not produce `result_ds`")

    return result_ds