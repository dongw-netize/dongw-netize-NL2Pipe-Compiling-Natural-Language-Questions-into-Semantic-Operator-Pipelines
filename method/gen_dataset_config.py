"""
Agent that auto-generates dataset config JSON files (e.g. backends/mmqa.json)
from raw dataset files.

Usage:
    # Self-contained dataset (data embedded in each sample)
    python gen_dataset_config.py --name HotpotQA \\
        --data-file data/HotPotQA/hotpot_dev_distractor_v1.json

    # Multi-file dataset (main file references aux files)
    python gen_dataset_config.py --name MMQA \\
        --data-file data/MMQA/.../MMQA_dev.jsonl \\
        --aux-file tables=data/MMQA/.../MMQA_tables.jsonl \\
        --aux-file texts=data/MMQA/.../MMQA_texts.jsonl \\
        --aux-file images=data/MMQA/.../MMQA_images.jsonl

The agent:
  1. Loads N samples from each file (JSON array / JSONL auto-detected)
  2. Analyzes structure: field types, DYNAMIC vs fixed list-of-dict columns
  3. Collects unique values of candidate "type" fields (for question_types)
  4. Feeds analysis + a representative sample to an LLM
  5. LLM produces a JSON config matching the standard format (see backends/hotpotqa.json)
  6. Validates + saves to backends/<name.lower()>.json

Output format matches existing configs like backends/hotpotqa.json:
  {
    "name": ...,
    "description": ...,
    "data_sources": { <source>: {"fields": ..., "description": ...}, ... },
    "question_types": { <type>: {"description": ..., "sources": [...], "count": ...}, ... }
  }
"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ==============================================================================
# 1. Sample loading (auto-detect JSON / JSONL)
# ==============================================================================

def load_samples(path: Path, n: int = 20) -> list:
    """Load up to n samples from a JSON or JSONL file.

    Supports:
      - JSONL (one JSON object per line)
      - JSON array at top level
      - JSON dict with a top-level list under keys "data"/"questions"/"examples"
      - JSON dict that is itself a single sample
    """
    text = path.read_text(encoding="utf-8", errors="replace")

    # Try JSONL first (by suffix or content heuristic)
    if path.suffix.lower() == ".jsonl" or "\n{" in text[:200]:
        samples = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError:
                break  # not JSONL, fall through
            if len(samples) >= n:
                break
        if samples:
            return samples

    # Fall back to full JSON parse
    data = json.loads(text)
    if isinstance(data, list):
        return data[:n]
    if isinstance(data, dict):
        for key in ("data", "questions", "examples", "items", "samples"):
            v = data.get(key)
            if isinstance(v, list):
                return v[:n]
        return [data]

    raise ValueError(f"Unexpected top-level type in {path}: {type(data).__name__}")


# ==============================================================================
# 1b. Runtime-context analysis (from resolver output)
# ==============================================================================

def analyze_runtime_samples(runtime_samples: list[dict]) -> dict:
    """Inspect a list of runtime contexts (dicts with keys like
    table_rows/text_docs/image_docs) and return structure info.

    Returns:
      {"sources": {...}, "type_field_values": {...}}

    - sources: per list-of-dicts runtime key — DYNAMIC flag, columns, example rows
    - type_field_values: unique values for scalar type-like fields
      (e.g. `question_type`, `metadata.type`) to hint at question categories
    """
    from collections import Counter
    summary: dict = {}
    type_values: dict = {k: Counter() for k in _TYPE_LIKE_KEYS}

    for sample in runtime_samples:
        if not isinstance(sample, dict):
            continue
        for key, val in sample.items():
            # list-of-dicts → candidate data source
            if isinstance(val, list) and val and isinstance(val[0], dict):
                entry = summary.setdefault(
                    key, {"col_sets": [], "row_counts": [], "rows_by_colset": {}}
                )
                col_set = frozenset(val[0].keys())
                entry["col_sets"].append(col_set)
                entry["row_counts"].append(len(val))
                # Keep one example row per DISTINCT column set — this matters
                # for DYNAMIC sources where each sample has different columns.
                if col_set not in entry["rows_by_colset"]:
                    row = dict(val[0])
                    for k, v in list(row.items()):
                        if isinstance(v, str) and len(v) > 200:
                            row[k] = v[:200] + "..."
                    entry["rows_by_colset"][col_set] = row

            # outer-level scalar type-like field
            if key in _TYPE_LIKE_KEYS and isinstance(val, (str, int)):
                type_values[key][str(val)] += 1
            # nested metadata.type etc.
            if key == "metadata" and isinstance(val, dict):
                for mk in _TYPE_LIKE_KEYS:
                    mv = val.get(mk)
                    if isinstance(mv, (str, int)):
                        type_values[mk][str(mv)] += 1

    sources: dict = {}
    for key, info in summary.items():
        unique = set(info["col_sets"])
        all_cols = sorted({c for s in info["col_sets"] for c in s})
        is_dynamic = len(unique) > 1
        # For DYNAMIC sources, show up to 3 example rows from DIFFERENT column
        # sets so the LLM sees concrete variation. For fixed sources, 1-2 is enough.
        example_rows = list(info["rows_by_colset"].values())
        if is_dynamic:
            example_rows = example_rows[:3]
        else:
            example_rows = example_rows[:2]
        sources[key] = {
            "is_dynamic": is_dynamic,
            "col_union": all_cols,
            "first_row_cols": sorted(info["col_sets"][0]),
            "row_counts": info["row_counts"],
            "example_rows": example_rows,
        }
    type_values = {k: dict(v) for k, v in type_values.items() if v}
    return {"sources": sources, "type_field_values": type_values}


# ==============================================================================
# 2. Structure analysis
# ==============================================================================

_TYPE_LIKE_KEYS = {"type", "q_type", "question_type", "level", "category"}


def _infer_field_type(val) -> str:
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    if isinstance(val, float):
        return "float"
    if isinstance(val, str):
        return "string"
    if val is None:
        return "null"
    if isinstance(val, list):
        if not val:
            return "list[empty]"
        inner = _infer_field_type(val[0])
        return f"list[{inner}]"
    if isinstance(val, dict):
        return "dict"
    return type(val).__name__


def _sample_preview(val, limit: int = 120) -> str:
    """Short stringified preview of a value for the analysis summary."""
    try:
        s = json.dumps(val, ensure_ascii=False)
    except Exception:
        s = str(val)
    if len(s) > limit:
        s = s[:limit] + "..."
    return s


def analyze_samples(samples: list) -> dict:
    """Infer structure from samples.

    Returns:
      {
        "top_level_fields": {field: {"type": "...", "preview": "..."}},
        "list_of_dicts":  {field: {"is_dynamic": bool, "all_cols": [...], "col_union": [...]}},
        "candidate_type_values": {field: Counter},
        "num_samples": N,
      }
    """
    top_level: dict = {}
    list_of_dicts: dict = {}
    type_values: dict = {k: Counter() for k in _TYPE_LIKE_KEYS}

    for s in samples:
        if not isinstance(s, dict):
            continue
        for key, val in s.items():
            # Track top-level field type (first encountered preview)
            if key not in top_level:
                top_level[key] = {"type": _infer_field_type(val), "preview": _sample_preview(val)}

            # list-of-dicts: candidate data source
            if isinstance(val, list) and val and isinstance(val[0], dict):
                entry = list_of_dicts.setdefault(
                    key, {"col_sets": [], "num_rows": []}
                )
                col_set = frozenset(val[0].keys())
                entry["col_sets"].append(col_set)
                entry["num_rows"].append(len(val))

            # candidate type fields
            if key in _TYPE_LIKE_KEYS and isinstance(val, (str, int)):
                type_values[key][str(val)] += 1
            # nested under "metadata"
            if key == "metadata" and isinstance(val, dict):
                for mk in _TYPE_LIKE_KEYS:
                    mv = val.get(mk)
                    if isinstance(mv, (str, int)):
                        type_values[mk][str(mv)] += 1

    # Finalize list-of-dicts: dynamic vs fixed
    lod_summary = {}
    for field, info in list_of_dicts.items():
        unique_col_sets = set(info["col_sets"])
        all_cols = sorted({c for s in info["col_sets"] for c in s})
        is_dynamic = len(unique_col_sets) > 1
        lod_summary[field] = {
            "is_dynamic": is_dynamic,
            "col_union": all_cols,
            "first_row_cols": sorted(info["col_sets"][0]) if info["col_sets"] else [],
            "num_rows_samples": info["num_rows"][:5],
        }

    # Only keep type fields that have values
    type_values = {k: dict(v) for k, v in type_values.items() if v}

    return {
        "num_samples": len(samples),
        "top_level_fields": top_level,
        "list_of_dicts": lod_summary,
        "candidate_type_values": type_values,
    }


# ==============================================================================
# 3. LLM config generation
# ==============================================================================

_SYSTEM_PROMPT = """\
You are a dataset configuration generator. You will be given ONE of two inputs:

**Mode A (preferred — `Runtime View`)**: A description of the dataset's runtime
view as produced by its resolver. Each runtime key (e.g. `table_rows`,
`text_docs`, `image_docs`) is listed with DYNAMIC/fixed flag, observed columns,
row counts, and 1-2 example rows. This is the AUTHORITATIVE view Phase B sees.

**Mode B (fallback — raw file analysis)**: Structural analysis of raw dataset
files (main + optional aux) plus a representative raw sample. The runtime view
must be inferred.

Your job: produce a JSON config matching the standard format used by the
project's existing configs.

The config describes what a downstream QA pipeline will see at runtime:
  - `data_sources`: the content (tables, text passages, images, etc.) that
    questions are answered over. **Use the runtime key names as data-source
    names** (e.g. `table` for `table_rows`, `text` for `text_docs`,
    `image` for `image_docs`) — strip the trailing `_rows`/`_docs` suffix.
  - `question_types`: the categories of questions (if the dataset distinguishes
    them). If the dataset has a single uniform question type, include just that
    one. If types cannot be determined from the analysis, omit the field.

**Standard runtime conventions** (use these field names when applicable):
  - Text source: fields typically `["doc_id", "text_content"]` where `doc_id`
    is a title/identifier and `text_content` is the body.
  - Image source: fields typically `["doc_id", "title", "url", "image_content_b64"]`
    (omit fields the dataset lacks).
  - Table source: if columns vary per question, mark as DYNAMIC and use this
    EXACT fields string (substitute the 3-5 real example column names observed):

      "DYNAMIC - column names vary per question. DO NOT reference any specific \
table column name (e.g. {col1}, {col2}, {col3}) in operator instructions, \
because most questions will not have that column. Each row has a 'question' \
field (added by the data resolver) that is guaranteed to exist - reference it \
as {question} when you need a safe placeholder for table operators."

    If columns are fixed, list them as a JSON array.

**Example output format**:
```json
{
  "name": "HotpotQA",
  "description": "Multi-hop questions requiring reasoning across multiple Wikipedia text passages. ...",
  "data_sources": {
    "text": {
      "fields": ["doc_id", "text_content"],
      "description": "Wikipedia text passages, 10 per question. doc_id is the Wikipedia page title. Only 2 passages are gold; 8 are distractors.",
      "example_rows": [
        {"doc_id": "Scott Derrickson", "text_content": "Scott Derrickson (born July 16, 1966) is an American director..."},
        {"doc_id": "Ed Wood", "text_content": "Edward Davis Wood Jr. (October 10, 1924 – December 10, 1978)..."}
      ]
    }
  },
  "question_types": {
    "bridge": {
      "description": "Multi-hop: find entity in one passage, then use it to locate answer in a second.",
      "sources": ["text"]
    },
    "comparison": {
      "description": "Compare a shared property of two entities from different passages.",
      "sources": ["text"]
    }
  }
}
```

**IMPORTANT — `example_rows` is REQUIRED when runtime view is available**:
When Mode A (Runtime View) is provided, you MUST copy the provided example rows
verbatim (or lightly truncated) into the corresponding data_source's
`example_rows` field. These concrete runtime samples are the most useful signal
for downstream code generation — do NOT drop them.

**Rules**:
- Write a verbose, concrete `description` at the top level explaining the
  question format, answer format, and any notable structure.
- Each data_source `description` should be concrete: what one row looks like,
  how many rows per question typically, how they are used.
- Include `question_types` ONLY if clear type information is present in samples
  (e.g. a 'type', 'q_type', or 'metadata.type' field with multiple values).
- Use `count` for a type only if you can get a reliable count (omit otherwise).
- Pick data source NAMES that match runtime variable conventions: `table`,
  `text`, `image`, `audio`. Do NOT invent new names unless necessary.
- If the main file ONLY contains question-level metadata and aux files contain
  the actual content, the data_sources should describe the AUX FILES' content.

Output ONLY valid JSON. No markdown fences, no meta-commentary.
"""


def _analysis_to_text(analysis: dict) -> str:
    """Render analysis dict as compact markdown for the LLM."""
    lines = [f"Samples analyzed: {analysis['num_samples']}"]
    lines.append("\nTop-level fields:")
    for field, info in analysis["top_level_fields"].items():
        lines.append(f"  - {field}: type={info['type']}, preview={info['preview']}")

    if analysis["list_of_dicts"]:
        lines.append("\nList-of-dicts fields (candidate data sources):")
        for field, info in analysis["list_of_dicts"].items():
            dyn = "DYNAMIC" if info["is_dynamic"] else "fixed"
            lines.append(
                f"  - {field}: {dyn}, "
                f"cols_union={info['col_union']}, "
                f"rows_per_sample={info['num_rows_samples']}"
            )

    if analysis["candidate_type_values"]:
        lines.append("\nCandidate type fields (distinct values + counts in samples):")
        for field, counts in analysis["candidate_type_values"].items():
            top = sorted(counts.items(), key=lambda kv: -kv[1])[:15]
            lines.append(f"  - {field}: {top}")
    return "\n".join(lines)


def generate_config(
    name: str,
    main_analysis: dict | None = None,
    aux_analysis: dict | None = None,
    representative_sample: dict | None = None,
    runtime_analysis: dict | None = None,
    model: str = "gpt-5-mini",
) -> dict:
    """Call LLM to produce a config JSON.

    Either provide:
      (a) main_analysis + aux_analysis + representative_sample (raw-file mode), or
      (b) runtime_analysis (resolver mode — describes the Phase B runtime view).
    Providing runtime_analysis is strongly preferred when a resolver is available.
    """
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    user_parts = [f"# Dataset Name\n{name}\n"]

    if runtime_analysis:
        sources = runtime_analysis.get("sources", {})
        type_vals = runtime_analysis.get("type_field_values", {})
        user_parts.append(
            "\n# Runtime View (output of the dataset's resolver — "
            "this is the AUTHORITATIVE Phase B view)\n\n"
            "Each runtime key below is a Python variable the pipeline will see. "
            "For each: whether its columns are DYNAMIC or fixed, observed columns, "
            "and 1-2 example rows.\n"
        )
        for key, info in sources.items():
            dyn = "DYNAMIC" if info["is_dynamic"] else "fixed"
            user_parts.append(
                f"\n## runtime key: `{key}` — {dyn}, "
                f"cols_union={info['col_union']}, "
                f"row_counts_per_sample={info['row_counts'][:5]}\n"
            )
            for i, row in enumerate(info["example_rows"]):
                ex = json.dumps(row, ensure_ascii=False, indent=2)
                if len(ex) > 1500:
                    ex = ex[:1500] + "\n... (truncated)"
                user_parts.append(f"\nExample row {i+1}:\n```json\n{ex}\n```\n")

        if type_vals:
            user_parts.append("\n## Question-type-like fields (observed values + counts):\n")
            for field, counts in type_vals.items():
                top = sorted(counts.items(), key=lambda kv: -kv[1])[:15]
                user_parts.append(f"  - {field}: {top}\n")
    else:
        if main_analysis:
            user_parts.append("\n# Main file analysis\n")
            user_parts.append(_analysis_to_text(main_analysis))
        if aux_analysis:
            user_parts.append("\n\n# Auxiliary files analysis")
            for aux_name, aux_a in aux_analysis.items():
                user_parts.append(f"\n\n## Aux file: {aux_name}\n")
                user_parts.append(_analysis_to_text(aux_a))

        # Representative sample (truncated)
        if representative_sample:
            sample_str = json.dumps(representative_sample, indent=2, ensure_ascii=False)
            if len(sample_str) > 8000:
                sample_str = sample_str[:8000] + "\n... (truncated)"
            user_parts.append("\n\n# Representative sample (from main file)\n```json\n")
            user_parts.append(sample_str)
            user_parts.append("\n```\n")

    user_parts.append("\nProduce the JSON config now.")

    user_msg = "\n".join(user_parts)
    print(f"[generate] prompt {len(user_msg)} chars")

    kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "response_format": {"type": "json_object"},
    }
    if not model.startswith("o3") and "gpt-5" not in model:
        kwargs["temperature"] = 0

    resp = client.chat.completions.create(**kwargs)
    raw = resp.choices[0].message.content.strip()

    usage = getattr(resp, "usage", None)
    if usage:
        tokens = int(getattr(usage, "total_tokens", 0) or 0)
        print(f"[generate] output {len(raw)} chars, {tokens} tokens")

    return json.loads(raw)


# ==============================================================================
# 4. Validation
# ==============================================================================

def validate_config(cfg: dict) -> None:
    """Raise ValueError if required fields are missing or malformed."""
    for k in ("name", "description", "data_sources"):
        if k not in cfg:
            raise ValueError(f"Config missing required field: {k}")
    if not isinstance(cfg["data_sources"], dict) or not cfg["data_sources"]:
        raise ValueError("data_sources must be a non-empty dict")
    for src, info in cfg["data_sources"].items():
        if "fields" not in info:
            raise ValueError(f"data_source '{src}' missing 'fields'")
    if "question_types" in cfg and not isinstance(cfg["question_types"], dict):
        raise ValueError("question_types must be a dict if present")


# ==============================================================================
# 5. CLI
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate a dataset config JSON from raw dataset files"
    )
    parser.add_argument("--name", required=True, help="Dataset name (e.g. HotpotQA)")
    parser.add_argument(
        "--use-resolver", action="store_true",
        help="Use the dataset's registered resolver (runtime_dumpers.DUMPERS) to "
             "get the Phase B runtime view. Strongly preferred when available — "
             "captures DYNAMIC columns and actual runtime structure precisely.",
    )
    parser.add_argument(
        "--data-file", default=None,
        help="Main dataset file (JSON or JSONL). Ignored if --use-resolver is set.",
    )
    parser.add_argument(
        "--aux-file", action="append", default=[],
        help="Auxiliary file, format: <logical_name>=<path>. "
             "Repeatable. Ignored if --use-resolver is set.",
    )
    parser.add_argument(
        "--sample-size", type=int, default=10,
        help="Number of samples to scan (default: 10)",
    )
    parser.add_argument("--model", "-m", default="gpt-5-mini")
    parser.add_argument(
        "--output", "-o", default=None,
        help="Output path (default: backends/<name.lower()>.json)",
    )
    args = parser.parse_args()

    runtime_analysis = None
    main_analysis = None
    aux_analysis = None
    representative_sample = None

    if args.use_resolver:
        # Preferred path: use the dataset's resolver to get the Phase B runtime view
        from method.runtime_dumpers import DUMPERS

        key = args.name.lower()
        if key not in DUMPERS:
            print(
                f"ERROR: no registered resolver for '{args.name}'. "
                f"Available: {', '.join(DUMPERS)}. "
                f"Add a dumper in runtime_dumpers.py or omit --use-resolver.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"Running resolver for {args.name} (n={args.sample_size})...")
        runtime_samples = DUMPERS[key](args.sample_size)
        if not runtime_samples:
            print("ERROR: resolver produced no samples", file=sys.stderr)
            sys.exit(1)
        print(f"  -> {len(runtime_samples)} runtime contexts")
        runtime_analysis = analyze_runtime_samples(runtime_samples)
        srcs = list(runtime_analysis.get("sources", {}).keys())
        tvs = runtime_analysis.get("type_field_values", {})
        print(f"  -> data-source keys: {srcs}")
        if tvs:
            print(f"  -> type-field candidates: {list(tvs.keys())}")
    else:
        # Fallback: raw file analysis mode
        if not args.data_file:
            print("ERROR: --data-file is required when --use-resolver is not set",
                  file=sys.stderr)
            sys.exit(1)

        main_path = Path(args.data_file)
        if not main_path.exists():
            print(f"ERROR: main file not found: {main_path}", file=sys.stderr)
            sys.exit(1)

        print(f"Loading main: {main_path}")
        main_samples = load_samples(main_path, args.sample_size)
        print(f"  -> {len(main_samples)} samples")
        main_analysis = analyze_samples(main_samples)
        representative_sample = main_samples[0] if main_samples else {}

        aux_analysis = {}
        for spec in args.aux_file:
            if "=" not in spec:
                print(f"ERROR: aux-file must be <name>=<path>, got: {spec}",
                      file=sys.stderr)
                sys.exit(1)
            aux_name, aux_path = spec.split("=", 1)
            aux_path_p = Path(aux_path)
            if not aux_path_p.exists():
                print(f"ERROR: aux file not found: {aux_path_p}", file=sys.stderr)
                sys.exit(1)
            print(f"Loading aux '{aux_name}': {aux_path_p}")
            aux_samples = load_samples(aux_path_p, args.sample_size)
            print(f"  -> {len(aux_samples)} samples")
            aux_analysis[aux_name] = analyze_samples(aux_samples)

    # Generate
    print(f"\nGenerating config using {args.model}...")
    cfg = generate_config(
        name=args.name,
        main_analysis=main_analysis,
        aux_analysis=aux_analysis,
        representative_sample=representative_sample,
        runtime_analysis=runtime_analysis,
        model=args.model,
    )

    # Validate
    validate_config(cfg)

    # Save
    out_path = Path(args.output) if args.output else _PROJECT_ROOT / "backends" / f"{args.name.lower()}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved: {out_path}")
    print(f"Sources: {list(cfg['data_sources'].keys())}")
    if "question_types" in cfg:
        print(f"Question types: {list(cfg['question_types'].keys())}")


if __name__ == "__main__":
    main()
