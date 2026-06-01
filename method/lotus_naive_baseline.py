# lotus_naive_baseline.py
"""
Naive LLM Baseline for LOTUS: single-shot code generation without multi-agent planning.

Instead of the multi-step pipeline (Query Parser -> Phase A -> Phase B),
this baseline gives one LLM call:
  - Official LOTUS documentation (crawled from lotus-ai.readthedocs.io)
  - The question + available data context
  -> LLM directly generates LOTUS executable code

This answers the question: "Why not just ask the LLM to write the code directly?"

The LLM only sees official LOTUS docs -- no project-specific helper functions,
no custom constraints, no golden examples. This is the fairest comparison:
what would a developer get by just reading the LOTUS docs and prompting an LLM?
"""
import os, re, copy
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_BACKENDS_DIR = _PROJECT_ROOT / "backends"

# Cached official LOTUS docs (crawled by gen_reference.py)
_lotus_doc_cache: str | None = None
_dataset_desc_cache: dict = {}


def _load_lotus_official_doc() -> str:
    """Load official LOTUS documentation from crawl cache."""
    global _lotus_doc_cache
    if _lotus_doc_cache is not None:
        return _lotus_doc_cache

    # Reverted 2026-05-24 back to the LLM-summarized extract
    # ("lotus-ai.readthedocs.io.md") to stay consistent with the published
    # main-table runs (late April), which all used this summarized doc. The raw
    # dump was only introduced 2026-05-20; mixing it into new baseline runs
    # would make them incomparable to the existing tables.
    cache_path = _PROJECT_ROOT / ".doc_cache" / "lotus-ai.readthedocs.io.md"
    if cache_path.exists():
        _lotus_doc_cache = cache_path.read_text(encoding="utf-8")
        print(f"  [Naive LLM] Loaded official LOTUS docs from cache ({len(_lotus_doc_cache)} chars)")
    else:
        from method.gen_reference import crawl_docs, summarize_docs
        print("  [Naive LLM] Crawling official LOTUS docs from https://lotus-ai.readthedocs.io/ ...")
        raw = crawl_docs("https://lotus-ai.readthedocs.io/en/latest/index.html")
        _lotus_doc_cache = summarize_docs(raw)
        cache_path.parent.mkdir(exist_ok=True)
        cache_path.write_text(_lotus_doc_cache, encoding="utf-8")

    return _lotus_doc_cache


def _load_dataset_desc(dataset: str) -> str:
    """Load dataset description JSON and format as readable text."""
    if dataset in _dataset_desc_cache:
        return _dataset_desc_cache[dataset]

    json_path = _BACKENDS_DIR / f"{dataset}.json"
    if not json_path.exists():
        print(f"  [Naive LLM] Warning: dataset config not found: {json_path}")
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

    if "question_types" in config:
        parts.append("\nQuestion Types:")
        qt = config["question_types"]
        if isinstance(qt, dict):
            for name, info in qt.items():
                desc = info.get("description", "") if isinstance(info, dict) else str(info)
                parts.append(f"  - {name}: {desc}")
        else:
            for item in qt:
                parts.append(f"  - {item}")

    text = "\n".join(parts)
    _dataset_desc_cache[dataset] = text
    print(f"  [Naive LLM] Loaded dataset description for '{dataset}' ({len(text)} chars)")
    return text


_NAIVE_SYSTEM = """\
You are a Python code generator for the LOTUS semantic operator framework.
Given a question and available data, generate Python code that uses LOTUS
pandas DataFrame extensions to answer the question.

## LOTUS Official Documentation

{lotus_doc}

## Dataset Description

{dataset_desc}

## Rules
- Output ONLY Python code. No markdown fences, no explanations, no comments.
- The last line must assign the final DataFrame to `result_ds`.
- `result_ds` must be a pandas DataFrame with an "answer" column.
- ALL operator instructions MUST reference at least one column using {{column_name}} syntax.
  LOTUS will raise an error if no {{column_name}} is found in the instruction string.
- LOTUS is EAGER -- operators execute immediately. There is NO .run() step.
- You MUST use LOTUS semantic operators (sem_filter, sem_agg, sem_join) to process data.
  Do NOT write plain Python computation. The result must come from LOTUS operators.
- Do NOT create fake/placeholder data. Use the provided variables directly.
- Do NOT import anything. `pd` (pandas) and `lotus` are already available in the namespace.
- Do NOT call lotus.settings.configure() -- the model is already configured.
- Available namespace variables: `pd`, `lotus`, `table_rows` (list[dict]),
  `text_docs` (list[dict]), `image_docs` (list[dict]), `question` (str).
- Use `df.sem_agg(user_instruction=..., suffix="_output")` for aggregation.
  The result is stored in the `_output` column.
"""


def build_lotus_naive_dataflow(
    question: str,
    resolved_context: dict,
    dataset: str = "mmqa",
    model: str = "gpt-5-mini",
):
    """
    Single-shot LLM code generation baseline for LOTUS.

    The LLM receives:
      1. Official LOTUS documentation (from lotus-ai.readthedocs.io)
      2. Dataset description (from backends/<dataset>.json)
      3. The question + available data schema

    No project-specific helpers, constraints, or golden examples.

    Returns:
        A pandas DataFrame with an 'answer' column.
    """
    import pandas as pd

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    lotus_doc = _load_lotus_official_doc()
    dataset_desc = _load_dataset_desc(dataset)
    system = _NAIVE_SYSTEM.format(lotus_doc=lotus_doc, dataset_desc=dataset_desc)

    # Build user message: question + data schema
    user_parts = []
    user_parts.append(f"## Question\n{question}")

    user_parts.append("\n## Available Data")

    if resolved_context.get("table_rows"):
        rows = resolved_context["table_rows"]
        cols = [k for k in rows[0].keys() if k not in ("question", "row_index")]
        sample_rows = rows[:3]
        sample_str = "\n".join(
            "  " + str({k: v for k, v in r.items() if k not in ("question",)})
            for r in sample_rows
        )
        user_parts.append(
            f"table_rows: {len(rows)} rows, columns: {cols}\n"
            f"Sample rows:\n{sample_str}"
        )
    else:
        user_parts.append("table_rows: empty (not available)")

    if resolved_context.get("text_docs"):
        docs = resolved_context["text_docs"]
        fields = list(docs[0].keys())
        doc_ids = [d.get("doc_id", "?") for d in docs[:5]]
        user_parts.append(
            f"text_docs: {len(docs)} documents, fields: {fields}\n"
            f"Sample doc_ids: {doc_ids}"
        )
    else:
        user_parts.append("text_docs: empty (not available)")

    if resolved_context.get("image_docs"):
        docs = resolved_context["image_docs"]
        fields = list(docs[0].keys())
        user_parts.append(f"image_docs: {len(docs)} images, fields: {fields}")
    else:
        user_parts.append("image_docs: empty (not available)")

    user_parts.append(
        "\n## Task\n"
        "Generate Python code to build a LOTUS dataflow that answers the question above.\n"
        "The final variable must be `result_ds` with an 'answer' column.\n"
        "Remember: ALL operator instructions MUST use {column_name} syntax."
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

    # Strip markdown fences if present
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

    # Execute in LOTUS namespace
    import lotus as _lotus_mod
    from lotus.models import LM

    # Ensure LOTUS is configured
    if _lotus_mod.settings.lm is None:
        lm = LM(model=model)
        _lotus_mod.settings.configure(lm=lm)

    namespace = {
        "pd": pd,
        "lotus": _lotus_mod,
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
