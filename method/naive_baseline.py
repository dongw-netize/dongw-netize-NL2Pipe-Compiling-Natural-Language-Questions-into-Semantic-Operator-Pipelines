# naive_baseline.py
"""
Naive LLM Baseline: single-shot code generation without multi-agent planning.

Instead of the multi-step pipeline (Query Parser → Phase A → Phase B),
this baseline gives one LLM call:
  - Official Palimpzest documentation (crawled from https://palimpzest.org/)
  - The question + available data context
  → LLM directly generates PZ executable code

This answers the question: "Why not just ask the LLM to write the code directly?"

The LLM only sees official PZ docs — no project-specific helper functions,
no custom constraints, no golden examples. This is the fairest comparison:
what would a developer get by just reading the PZ docs and prompting an LLM?
"""
import os, re, copy
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PZ_DIR = _PROJECT_ROOT / "backends" / "pz"
_BACKENDS_DIR = _PROJECT_ROOT / "backends"

# Cached official PZ docs (crawled by gen_reference.py)
_pz_doc_cache: str | None = None
_dataset_desc_cache: dict = {}


def _load_pz_official_doc() -> str:
    """Load official Palimpzest documentation from crawl cache."""
    global _pz_doc_cache
    if _pz_doc_cache is not None:
        return _pz_doc_cache

    # Reverted 2026-05-24 back to the LLM-summarized extract
    # ("palimpzest.org.md") to stay consistent with the published main-table
    # runs (Tables 2-4, generated late April), which all used this summarized
    # doc. The raw dump ("palimpzest.org_raw.md") is more authoritative but was
    # only introduced 2026-05-20; mixing it into new baseline runs would make
    # them incomparable to the existing tables.
    cache_path = _PROJECT_ROOT / ".doc_cache" / "palimpzest.org.md"
    if cache_path.exists():
        _pz_doc_cache = cache_path.read_text(encoding="utf-8")
        print(f"  [Naive LLM] Loaded official PZ docs from cache ({len(_pz_doc_cache)} chars)")
    else:
        # Fallback: crawl on the fly
        from method.gen_reference import crawl_docs, summarize_docs
        print("  [Naive LLM] Crawling official PZ docs from https://palimpzest.org/ ...")
        raw = crawl_docs("https://palimpzest.org/docs/intro")
        _pz_doc_cache = summarize_docs(raw)
        cache_path.parent.mkdir(exist_ok=True)
        cache_path.write_text(_pz_doc_cache, encoding="utf-8")

    return _pz_doc_cache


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
You are a Python code generator for the Palimpzest (PZ) data pipeline framework.
Given a question and available data, generate Python code that builds a PZ dataflow
to answer the question.

## Palimpzest Official Documentation

{pz_doc}

## Dataset Description

{dataset_desc}

## Rules
- Output ONLY Python code. No markdown fences, no explanations, no comments.
- The last line must assign the final dataset to `result_ds`.
- `result_ds` must produce a column named "answer".
- You MUST use PZ semantic operators (sem_filter, sem_agg, sem_join) to process data.
  Do NOT write plain Python computation. The result must come from PZ pipeline execution.
- Do NOT create fake/placeholder data. Use the provided variables directly.
- Do NOT call .run() or .optimize_and_run() — execution is handled externally.
- Do NOT import anything. `pz` (palimpzest) is already available in the namespace.
- Available namespace variables: `pz`, `table_rows` (list[dict]), `text_docs` (list[dict]),
  `image_docs` (list[dict]), `question` (str).
"""


def build_naive_dataflow(
    question: str,
    resolved_context: dict,
    dataset: str = "mmqa",
    model: str = "gpt-5-mini",
):
    """
    Single-shot LLM code generation baseline.

    The LLM receives:
      1. Official Palimpzest documentation (from https://palimpzest.org/)
      2. Dataset description (from backends/pz/<dataset>.json)
      3. The question + available data schema

    No project-specific helpers, constraints, or golden examples.

    Args:
        question: The natural language question.
        resolved_context: Dict with table_rows, text_docs, image_docs, etc.
        dataset: Dataset name matching the config file stem (e.g. "mmqa", "hybridqa").
        model: LLM model to use (same as CP/HC for fair comparison).

    Returns:
        A PZ Dataset object (unexecuted DAG), ready for .run().
    """
    import palimpzest as pz

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    pz_doc = _load_pz_official_doc()
    dataset_desc = _load_dataset_desc(dataset)
    system = _NAIVE_SYSTEM.format(pz_doc=pz_doc, dataset_desc=dataset_desc)

    # Build user message: question + data schema
    user_parts = []
    user_parts.append(f"## Question\n{question}")

    user_parts.append("\n## Available Data")

    if resolved_context.get("table_rows"):
        rows = resolved_context["table_rows"]
        cols = [k for k in rows[0].keys() if k not in ("question", "row_index")]
        # Show a few sample rows for context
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
        # Show a few doc_ids for context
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
        "Generate Python code to build a PZ dataflow that answers the question above.\n"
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

    # Execute in the same namespace as CP/HC
    namespace = {
        "pz": pz,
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
