# pz_compiler.py
"""
PZ Compiler for MMQA: maps intent-level agent plans → executable Palimpzest dataflows.

Architecture follows the SemBench two-stage pattern:
  Stage 1 (Pandas): Relational join by ID
    - MMQA provides question → table_id, text_doc_ids[], image_doc_ids[]
    - Use Python dict lookup (equivalent to Pandas merge) to resolve IDs to content
    - Result: separate lists of table rows, text docs, image docs for each question

  Stage 2 (Palimpzest): Semantic operators on resolved data
    - table_ds  = MemoryDataset(vals=[{row1}, {row2}, ...])   # table rows
    - text_ds   = MemoryDataset(vals=[{text1}, {text2}, ...]) # text passages
    - image_ds  = MemoryDataset(vals=[{img1}, {img2}, ...])   # image records
    - sem_filter: filter relevant docs from noise (MMQA gives ~10 texts but only 1-2 matter)
    - sem_join:  cross-modal semantic matching (core PZ capability!)
    - sem_map:   extract information from matched records
    - sem_agg:   aggregate to final answer

Question type → Pipeline mapping:
  TableQ:                     table_ds → sem_filter → sem_agg
  TextQ:                      text_ds  → sem_filter → sem_agg
  ImageQ / ImageListQ:        image_ds → sem_filter → sem_agg
  Compose(TextQ, TableQ):     table_ds → sem_map(entity) → sem_join(text_ds, "entity match") → sem_agg
  Compose(ImageQ, TableQ):    table_ds → sem_map(entity) → sem_join(image_ds, "entity match") → sem_agg
  Compare(...):               two sub-pipelines → sem_agg to compare
"""
import json, re as _re, base64
import palimpzest as pz
from openai import OpenAI
from pathlib import Path
from typing import List, Dict, Any, Optional


# ==============================================================================
# Helper: compute correct depends_on for sem_join
# ==============================================================================


def _compute_join_depends(
    left_cols: List[str],
    right_cols: List[str],
    exclude: set = frozenset({"question", "row_index", "doc_id", "url"}),
) -> List[str]:
    """
    Compute depends_on for sem_join, applying _right suffix ONLY to fields
    that exist in BOTH left and right datasets (matching PZ's union_schemas behavior).

    Fields in ``exclude`` are dropped from right-side content but 'question' is
    always included once (from the left side).
    """
    left_set = set(left_cols)
    left_content = [c for c in left_cols if c not in exclude]
    right_content = []
    for c in right_cols:
        if c in exclude:
            continue
        if c in left_set:
            right_content.append(c + "_right")
        else:
            right_content.append(c)
    return left_content + ["question"] + right_content


# ==============================================================================
# 1. Stage 1: Relational Join by ID (Pandas equivalent)
#    Resolves MMQA IDs → actual content
# ==============================================================================


def resolve_mmqa_context(
    question_data: dict,
    tables_lookup: dict = None,
    texts_lookup: dict = None,
    images_lookup: dict = None,
    images_files_dir: str = None,
) -> dict:
    """
    Stage 1: Relational join by ID.

    MMQA's question metadata contains foreign keys (table_id, text_doc_ids, image_doc_ids).
    Palimpzest has no equi_join(on="id"), so we resolve these IDs here using
    Python dict lookups (equivalent to Pandas merge/join).

    images_lookup: image_id → {title, url, path}  (from MMQA_images.jsonl)
    images_files_dir: optional path to directory containing downloaded .jpg files.
                      When present, image binary content is base64-encoded for VLMs.
                      When absent, title/url metadata is used as text context.

    Returns a dict with resolved content ready for Stage 2 (PZ semantic ops):
      {
        "question": str,
        "question_type": str,
        "modalities": list[str],
        "table_rows": list[dict],   # parsed table rows (each row = one record)
        "table_markdown": str,      # full table as markdown (for context)
        "text_docs": list[dict],    # [{doc_id, text_content, question}]
        "image_docs": list[dict],   # [{doc_id, title, url, image_content_b64, question}]
      }
    """
    metadata = question_data.get("metadata", {})
    question = question_data["question"]
    modalities = metadata.get("modalities", [])
    question_type = metadata.get("type", "unknown")

    # --- Resolve table (relational join: question.table_id → tables.id) ---
    table_rows = []
    table_markdown = ""
    table_title = ""  # Wikipedia page title = implicit table subject
    table_id = metadata.get("table_id", "")
    if tables_lookup and table_id and table_id in tables_lookup:
        table_data = tables_lookup[table_id]
        if isinstance(table_data, dict):
            table_title = table_data.get("title", "")
            header = table_data.get("header", [])
            rows = table_data.get("rows", [])
            table_rows = _parse_table_to_records(header, rows, question)
            table_markdown = _table_to_markdown(header, rows)
        elif isinstance(table_data, str):
            table_markdown = table_data

    # --- Resolve texts (relational join: question.text_doc_ids → texts.id) ---
    text_docs = []
    text_doc_ids = metadata.get("text_doc_ids", [])
    if texts_lookup and text_doc_ids:
        for tid in text_doc_ids:
            if tid in texts_lookup:
                content = texts_lookup[tid]
                if isinstance(content, list):
                    content = "\n".join(content)
                text_docs.append(
                    {
                        "doc_id": tid,
                        "text_content": str(content),
                        "question": question,
                    }
                )

    # --- Resolve images (relational join: question.image_doc_ids → images_lookup) ---
    # Each image record carries:
    #   title            — Wikipedia article title (rich text context for LLMs)
    #   url              — Wikipedia URL (provenance)
    #   image_content_b64 — base64 JPEG bytes when actual file is available, else ""
    #   question         — forwarded so PZ sem_filter can reference it
    image_docs = []
    image_doc_ids = metadata.get("image_doc_ids", [])
    for iid in image_doc_ids:
        meta = (images_lookup or {}).get(iid, {})
        title = meta.get("title", "")
        url = meta.get("url", "")
        img_filename = meta.get("path", f"{iid}.jpg")

        # Try to load actual image file for VLM processing
        image_content_b64 = ""
        if images_files_dir:
            img_path = Path(images_files_dir) / img_filename
            if not img_path.exists():
                # also try bare extensions in case filename differs
                for ext in (".jpg", ".jpeg", ".png", ".gif", ".webp"):
                    candidate = Path(images_files_dir) / f"{iid}{ext}"
                    if candidate.exists():
                        img_path = candidate
                        break
            if img_path.exists():
                with open(img_path, "rb") as fh:
                    image_content_b64 = base64.b64encode(fh.read()).decode("ascii")

        image_docs.append(
            {
                "doc_id": iid,
                "title": title,
                "url": url,
                "image_content_b64": image_content_b64,  # "" when no file
                "question": question,
            }
        )

    return {
        "question": question,
        "question_type": question_type,
        "modalities": modalities,
        "table_rows": table_rows,
        "table_markdown": table_markdown,
        "table_title": table_title,
        "text_docs": text_docs,
        "image_docs": image_docs,
    }


def _download_image_b64(url: str, cache_dir: str = None) -> str:
    """Download an image from URL and return base64 string. Uses disk cache if provided."""
    import hashlib, urllib.request, ssl

    if cache_dir:
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        # Use URL hash as filename to avoid filesystem-unsafe chars
        url_hash = hashlib.md5(url.encode()).hexdigest()
        cached = cache_path / f"{url_hash}.b64"
        if cached.exists():
            return cached.read_text(encoding="ascii")

    try:
        ctx = ssl.create_default_context()
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, context=ctx, timeout=15) as resp:
            raw = resp.read()
        b64 = base64.b64encode(raw).decode("ascii")

        if cache_dir:
            cached.write_text(b64, encoding="ascii")

        return b64
    except Exception as e:
        print(f"  [ImageDL] Failed to download {url[:80]}: {e}")
        return ""


def resolve_manymodal_context(sample: dict, images_cache_dir: str = None) -> dict:
    """
    Convert a ManyModalQA sample into the same resolved_context format
    used by build_dynamic_dataflow.

    ManyModalQA samples are self-contained:
      - text: full Wikipedia page text (always present)
      - table: CSV-like quoted string or None
      - image: {url, caption} or None
      - q_type: "table" | "text" | "image" (which modality has the answer)
    """
    import csv, io

    question = sample["question"]
    q_type = sample.get("q_type", "text")
    page = sample.get("page", "")
    page_title = page.replace(".html", "").replace("_", " ") if page else ""

    # Map q_type → question_type compatible with pipeline routing
    qtype_map = {"table": "TableQ", "text": "TextQ", "image": "ImageQ"}
    question_type = qtype_map.get(q_type, "TextQ")

    # Determine modalities
    modalities = [q_type] if q_type in ("table", "text", "image") else ["text"]

    # --- Parse table (CSV-like string → structured rows) ---
    table_rows = []
    table_markdown = ""
    raw_table = sample.get("table")
    if raw_table and raw_table is not None:
        try:
            reader = csv.reader(io.StringIO(raw_table))
            csv_rows = [row for row in reader if row]
            if len(csv_rows) >= 2:
                # First row = header, rest = data
                header_strs = csv_rows[0]
                data_rows = csv_rows[1:]
                table_rows = _parse_table_to_records(header_strs, data_rows, question)
                table_markdown = _table_to_markdown(header_strs, data_rows)
            elif len(csv_rows) == 1:
                # Single row — treat as key-value (no header)
                header_strs = [f"col_{i}" for i in range(len(csv_rows[0]))]
                table_rows = _parse_table_to_records(header_strs, csv_rows, question)
                table_markdown = _table_to_markdown(header_strs, csv_rows)
        except Exception:
            # Fallback: treat entire table string as a single text cell
            table_rows = [{"question": question, "row_index": "0", "content": raw_table}]
            table_markdown = raw_table

    # --- Wrap text → text_docs ---
    text_docs = []
    raw_text = sample.get("text", "")
    if raw_text:
        text_docs.append(
            {
                "doc_id": page_title or "text_0",
                "text_content": str(raw_text),
                "question": question,
            }
        )

    # --- Image: download from URL → base64, with disk cache ---
    image_docs = []
    raw_image = sample.get("image")
    if raw_image and isinstance(raw_image, dict):
        caption = raw_image.get("caption", "")
        url = raw_image.get("url", "")
        image_content_b64 = ""
        if url:
            image_content_b64 = _download_image_b64(url, cache_dir=images_cache_dir)
        if caption or url:
            image_docs.append({
                "doc_id": "image_0",
                "title": caption or "image",
                "url": url,
                "image_content_b64": image_content_b64,
                "question": question,
            })

    return {
        "question": question,
        "question_type": question_type,
        "modalities": modalities,
        "table_rows": table_rows,
        "table_markdown": table_markdown,
        "table_title": page_title,
        "text_docs": text_docs,
        "image_docs": image_docs,
    }



def _parse_table_to_records(header: list, rows: list, question: str) -> list:
    """Parse MMQA table into per-row records for PZ MemoryDataset."""
    if isinstance(header, list) and header and isinstance(header[0], dict):
        col_names = [
            _sanitize_col_name(h.get("column_name", h.get("name", str(h))))
            for h in header
        ]
    else:
        col_names = [_sanitize_col_name(str(h)) for h in header]

    records = []
    for row_idx, row in enumerate(rows):
        rec = {"question": question, "row_index": str(row_idx)}
        if isinstance(row, list):
            for ci, cell in enumerate(row):
                if ci < len(col_names):
                    val = cell
                    if isinstance(cell, dict):
                        val = cell.get("value", cell.get("text", str(cell)))
                    rec[col_names[ci]] = str(val)
        elif isinstance(row, dict):
            for cn in col_names:
                rec[cn] = str(row.get(cn, ""))
        records.append(rec)
    return records


def _table_to_markdown(header: list, rows: list) -> str:
    """Convert MMQA table to markdown string."""
    if not header:
        return "[Empty table]"

    if isinstance(header[0], dict):
        col_names = [h.get("column_name", h.get("name", str(h))) for h in header]
    else:
        col_names = [str(h) for h in header]

    lines = [
        "| " + " | ".join(col_names) + " |",
        "| " + " | ".join(["---"] * len(col_names)) + " |",
    ]
    for row in rows:
        if isinstance(row, list):
            cells = []
            for c in row:
                if isinstance(c, dict):
                    cells.append(str(c.get("value", c.get("text", c))))
                else:
                    cells.append(str(c))
        elif isinstance(row, dict):
            cells = [str(row.get(cn, "")) for cn in col_names]
        else:
            cells = [str(row)]
        cells = (cells + [""] * len(col_names))[: len(col_names)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_context_string_for_agents(resolved: dict) -> str:
    """Build human-readable context string for baseline agent pipeline."""
    parts = []
    if resolved.get("table_markdown"):
        parts.append(f"=== TABLE ===\n{resolved['table_markdown']}")
    if resolved.get("text_docs"):
        text_parts = [
            f"[Text {d['doc_id'][:8]}]: {d['text_content'][:500]}"
            for d in resolved["text_docs"]
        ]
        parts.append(
            f"=== TEXT PASSAGES ({len(resolved['text_docs'])}) ===\n"
            + "\n\n".join(text_parts)
        )
    if resolved.get("image_docs"):
        img_parts = []
        for d in resolved["image_docs"]:
            desc = d.get("title") or d["doc_id"][:8]
            has_file = bool(d.get("image_content_b64"))
            suffix = " [file available]" if has_file else " [metadata only]"
            img_parts.append(f"[Image {d['doc_id'][:8]}] {desc}{suffix}")
        parts.append(
            f"=== IMAGES ({len(resolved['image_docs'])}) ===\n" + "\n".join(img_parts)
        )
    return "\n\n".join(parts) if parts else "[No context available]"


# ==============================================================================
# 2. Stage 2: PZ Semantic Pipeline Builder
#    Maps question type → appropriate PZ operator chain
# ==============================================================================


def _sanitize_col_name(raw: str) -> str:
    s = _re.sub(r"[^a-zA-Z0-9]", "_", raw.strip())
    s = _re.sub(r"_+", "_", s).strip("_").lower()
    if s and s[0].isdigit():
        s = "col_" + s
    return s or "unnamed_col"


def _inject_schema(ds, field_names: list, prefix: str = ""):
    """Inject explicit schema into a PZ Dataset."""
    try:
        from palimpzest.core.lib.schemas import (
            create_schema_from_fields,
            union_schemas,
            ImageBase64,
        )

        field_defs = []
        for f in field_names:
            # Use ImageBase64 type so PZ sends the field as a proper multimodal
            # image content block instead of dumping raw base64 text into the prompt.
            ftype = ImageBase64 if f == "image_content_b64" else str
            field_defs.append({"name": f, "type": ftype, "desc": f"{prefix}{f}"})
        schema = create_schema_from_fields(field_defs)
        if hasattr(ds, "_schema") and ds._schema is not None:
            try:
                ds._schema = union_schemas([ds._schema, schema])
            except Exception:
                ds._schema = schema
        elif hasattr(ds, "_schema"):
            ds._schema = schema
    except Exception:
        pass
    return ds


def _extract_pz_directives(refined_plan: dict) -> dict:
    """Extract PZ pipeline directives from the refined plan.
    Returns a dict with guaranteed keys, using None for missing values.
    Callers use `if hint:` to decide whether to apply a directive."""
    directives = {}
    if isinstance(refined_plan, dict):
        raw = refined_plan.get("pz_directives", {})
        if isinstance(raw, dict):
            directives = raw
    return {
        "filter_hint": directives.get("filter_hint") or None,
        "text_filter_hint": directives.get("text_filter_hint") or None,
        "join_hint": directives.get("join_hint") or None,
        "agg_hint": directives.get("agg_hint") or None,
        "reasoning_strategy": directives.get("reasoning_strategy") or None,
    }


def _strip_implicit_subjects(prompt: str, implicit_subjects: list) -> str:
    """Fix C: Remove references to implicit table subjects from sem_filter prompts.

    Implicit subjects (e.g. "Ben Piazza" in a table titled "Ben Piazza") don't
    appear in any table cell, so filtering on them eliminates all rows.

    Only modifies the filter condition — the '(Question: ...)' suffix
    appended by hardcoded builders is preserved untouched.
    """
    if not implicit_subjects or not prompt:
        return prompt

    import re

    # Separate filter condition from "(Question: ...)" suffix
    q_match = re.search(r'\s*\(Question:\s', prompt)
    if q_match:
        filter_part = prompt[:q_match.start()]
        question_suffix = prompt[q_match.start():]
    else:
        filter_part = prompt
        question_suffix = ""

    original_filter = filter_part
    cleaned = filter_part

    for entity in implicit_subjects:
        esc = re.escape(entity)

        # Pattern 1: "and COL mentions/= ENTITY"
        cleaned = re.sub(
            rf'\s*\b(?:and|AND)\s+\w+\s+(?:mentions?|contains?|=|is)\s+{esc}\b',
            '', cleaned, flags=re.IGNORECASE
        )
        # Pattern 2: "where COL mentions ENTITY" (standalone)
        cleaned = re.sub(
            rf'\bwhere\s+\w+\s+(?:mentions?|contains?|=|is)\s+{esc}\b',
            '', cleaned, flags=re.IGNORECASE
        )
        # Pattern 3: "related to ENTITY" / "about ENTITY"
        cleaned = re.sub(
            rf'\b(?:related\s+to|about|involving)\s+{esc}\b',
            '', cleaned, flags=re.IGNORECASE
        )

    # Check if any entity was actually removed (before cosmetic cleanup)
    entity_was_stripped = (cleaned != filter_part)

    # Clean up leftover artifacts
    cleaned = re.sub(r'\s{2,}', ' ', cleaned).strip()
    cleaned = re.sub(r'^[\s,;.\-]+|[\s,;.\-]+$', '', cleaned).strip()
    cleaned = re.sub(r'\bwhere\s*$', '', cleaned, flags=re.IGNORECASE).strip()

    if entity_was_stripped:
        if not cleaned or len(cleaned) < 15:
            cleaned = "Keep all rows"
            print(f"  [auto-fix C] Filter was entirely about implicit subject "
                  f"{implicit_subjects} → replaced with 'Keep all rows'")
            print(f"    original: {original_filter!r:.120}")
        else:
            print(f"  [auto-fix C] Stripped implicit subject {implicit_subjects} from filter")
            print(f"    before: {original_filter!r:.120}")
            print(f"    after:  {cleaned!r:.120}")

    return cleaned + question_suffix


VALID_OPS = {"sem_filter", "sem_join", "sem_agg", "sem_map"}
VALID_SOURCES = {"table", "text", "image", "fallback"}

# Strict answer-format suffix — Hardcoded pipeline (HC)
_AGG_ANSWER_INSTRUCTION = (
    "Output ONLY the final answer as the shortest possible phrase "
    "(a single name, number, year, or short phrase). "
    "Do NOT add extra words, explanations, full dates, or multiple answers. "
    "If multiple values match, return ONLY the single best answer to the question."
)

# Answer-format suffix — Compiled pipeline (CP), injected into Phase B exec namespace
_CP_AGG_ANSWER_INSTRUCTION = (
    "Output ONLY the final answer value — no parentheses, no IDs, no explanations, "
    "no extra context. The answer must be the shortest phrase that fully answers the question. "
    "Do NOT add supporting details, citations, or multiple answers. "
    "If multiple values match, return ONLY the single best answer."
)

_PROMPT_TRUNC = 120  # max chars for prompt display in pipeline summary


def _log_pipeline_summary(steps: list, path_label: str, question: str = ""):
    """Print a structured summary of the mapped PZ pipeline.
    Each step is a dict with: op, input (or left/right), prompt/condition,
    depends_on, and optionally new_cols / output_col."""
    print(f"\n{'='*60}")
    print(f"[PZ Pipeline] path={path_label}, {len(steps)} step(s):")
    if question:
        print(f"  Q: {question}")
    print(f"{'='*60}")
    for i, s in enumerate(steps):
        op = s["op"]
        parts = [f"  Step {i}: {op:<12}"]

        # input
        if op == "sem_join":
            parts.append(f"left={s.get('left','?')}, right={s.get('right','?')}")
        else:
            parts.append(f"input={s.get('input','?')}")

        # prompt / condition
        prompt_key = "condition" if op == "sem_join" else "prompt"
        prompt_val = s.get(prompt_key, "")
        if prompt_val:
            display = (
                prompt_val
                if len(prompt_val) <= _PROMPT_TRUNC
                else prompt_val[:_PROMPT_TRUNC] + "..."
            )
            parts.append(f'{prompt_key}="{display}"')

        # depends_on
        deps = s.get("depends_on")
        if deps:
            parts.append(f"depends_on={deps}")

        # new_cols (sem_map) / output_col (sem_agg)
        if op == "sem_map":
            cols = s.get("new_cols", [])
            col_strs = [f"{c['name']}({c.get('type','str')})" for c in cols]
            parts.append(f"new_cols=[{', '.join(col_strs)}]")
        elif op == "sem_agg":
            parts.append(f"output_col={s.get('output_col', 'answer')}")

        # output dataset name
        out = s.get("output")
        if out:
            parts.append(f"-> {out}")

        print(" | ".join(parts))
    print(f"{'='*60}\n")


TYPE_MAP = {"str": str, "int": int, "float": float}
MAX_PIPELINE_STEPS = 8


def _validate_pz_pipeline(pipeline_json: dict, resolved_context: dict, implicit_subjects: list = None) -> tuple:
    """Validate LLM-generated pipeline JSON.
    Returns (is_valid: bool, error_message: str)."""
    if not isinstance(pipeline_json, dict):
        return False, "pz_pipeline is not a dict"

    datasets = pipeline_json.get("datasets", [])
    steps = pipeline_json.get("steps", [])

    if not isinstance(datasets, list) or not datasets:
        return False, "pz_pipeline.datasets is empty or not a list"
    if not isinstance(steps, list) or not steps:
        return False, "pz_pipeline.steps is empty or not a list"
    if len(steps) > MAX_PIPELINE_STEPS:
        return False, f"pz_pipeline has {len(steps)} steps (max {MAX_PIPELINE_STEPS})"

    # Check which sources are ALLOWED based on actual data availability
    available_sources = {"fallback"}
    if resolved_context.get("table_rows"):
        available_sources.add("table")
    if resolved_context.get("text_docs"):
        available_sources.add("text")
    if resolved_context.get("image_docs"):
        available_sources.add("image")

    # Validate datasets
    dataset_ids = set()
    for ds in datasets:
        if not isinstance(ds, dict):
            return False, f"Dataset entry is not a dict: {ds}"
        ds_id = ds.get("id", "")
        source = ds.get("source", "")
        if not ds_id:
            return False, "Dataset missing 'id'"
        if source not in VALID_SOURCES:
            return False, f"Dataset '{ds_id}' has invalid source '{source}'"
        if source not in available_sources:
            return (
                False,
                f"Dataset '{ds_id}' uses source '{source}' but no data available",
            )
        if ds_id in dataset_ids:
            return False, f"Duplicate dataset id: '{ds_id}'"
        dataset_ids.add(ds_id)

    # ------------------------------------------------------------------
    # Fix B: Remove sem_filter / sem_map that appear AFTER a sem_join
    # PZ framework does not support non-join operators on join output.
    # Strategy: drop the illegal step, merge its prompt into the next
    # sem_agg (if any), and rewrite input references.
    # ------------------------------------------------------------------
    seen_join = False
    fixed_steps = []
    merged_prompts = []  # prompts absorbed from removed post-join steps

    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            return False, f"Step {i} is not a dict"
        op = step.get("op", "")
        if op not in VALID_OPS:
            return False, f"Step {i}: invalid op '{op}'"

        if op == "sem_join":
            seen_join = True
            fixed_steps.append(step)
        elif seen_join and op in ("sem_filter", "sem_map"):
            # Illegal post-join filter/map — absorb its prompt and drop it
            extra = step.get("prompt", "")
            if extra:
                merged_prompts.append(extra)
            # The next step that references this step's output should
            # instead reference this step's input (the join output).
            removed_output = step.get("output", "")
            removed_input = step.get("input", "")
            if removed_output and removed_input:
                for later in steps[i + 1:]:
                    for key in ("input", "left", "right"):
                        if later.get(key) == removed_output:
                            later[key] = removed_input
            print(f"  [auto-fix] Removed post-join {op} (step {i}), merged prompt into agg")
        else:
            # If we have absorbed prompts, prepend them to the next sem_agg
            if merged_prompts and op == "sem_agg":
                existing = step.get("prompt", "")
                step["prompt"] = "\n".join(merged_prompts) + "\n" + existing
                merged_prompts.clear()
            fixed_steps.append(step)

    # If prompts were merged but no sem_agg followed, they are lost — acceptable
    steps = fixed_steps
    pipeline_json["steps"] = steps

    # ------------------------------------------------------------------
    # Fix C: Strip implicit table subjects from sem_filter prompts.
    # ------------------------------------------------------------------
    if implicit_subjects:
        for step in steps:
            if step.get("op") == "sem_filter" and step.get("prompt"):
                step["prompt"] = _strip_implicit_subjects(
                    step["prompt"], implicit_subjects
                )

    # ------------------------------------------------------------------
    # Validate steps (standard checks)
    # ------------------------------------------------------------------
    known_datasets = set(dataset_ids)
    has_terminal = False

    for i, step in enumerate(steps):
        op = step.get("op", "")

        if op == "sem_join":
            left = step.get("left", "")
            right = step.get("right", "")
            if left not in known_datasets:
                return False, f"Step {i} (sem_join): 'left' references unknown '{left}'"
            if right not in known_datasets:
                return (
                    False,
                    f"Step {i} (sem_join): 'right' references unknown '{right}'",
                )
            if not step.get("condition"):
                return False, f"Step {i} (sem_join): missing 'condition'"
        else:
            input_ref = step.get("input", "")
            if input_ref not in known_datasets:
                return (
                    False,
                    f"Step {i} ({op}): 'input' references unknown '{input_ref}'",
                )
            if op in ("sem_filter", "sem_agg") and not step.get("prompt"):
                return False, f"Step {i} ({op}): missing 'prompt'"
            if op == "sem_map":
                if not step.get("prompt"):
                    return False, f"Step {i} (sem_map): missing 'prompt'"
                new_cols = step.get("new_cols", [])
                if not new_cols or not isinstance(new_cols, list):
                    return False, f"Step {i} (sem_map): missing or invalid 'new_cols'"
                for col in new_cols:
                    if not col.get("name"):
                        return False, f"Step {i} (sem_map): new_col missing 'name'"

        # Auto-generate output name if missing
        output_name = step.get("output", "")
        if not output_name:
            if op == "sem_join":
                output_name = f"joined_step{i}"
            else:
                output_name = f"{step.get('input', 'ds')}_step{i}"
            step["output"] = output_name
        known_datasets.add(output_name)

        # Track terminal condition (produces 'answer' column)
        if op == "sem_agg":
            new_col = step.get("new_col", {})
            if not new_col:
                step["new_col"] = {
                    "name": "answer",
                    "type": "str",
                    "desc": "Final answer",
                }
            has_terminal = True  # will be force-fixed below anyway
        elif op == "sem_map":
            new_cols = step.get("new_cols", [])
            if any(c.get("name") == "answer" for c in new_cols):
                has_terminal = True

    # ------------------------------------------------------------------
    # Fix A: Ensure the pipeline produces an 'answer' column
    # ------------------------------------------------------------------
    if not has_terminal:
        last = steps[-1] if steps else None
        if last and last.get("op") == "sem_agg":
            # sem_agg exists but new_col name isn't 'answer' — rename it
            nc = last.get("new_col", {})
            if isinstance(nc, dict):
                nc["name"] = "answer"
                last["new_col"] = nc
            has_terminal = True
            print(f"  [auto-fix] Renamed last sem_agg new_col to 'answer'")
        elif last and last.get("op") == "sem_map":
            # sem_map exists but no col named 'answer' — rename first col
            new_cols = last.get("new_cols", [])
            if new_cols:
                new_cols[0]["name"] = "answer"
                has_terminal = True
                print(f"  [auto-fix] Renamed last sem_map first col to 'answer'")
        elif last:
            # Last step is sem_filter or sem_join — append a sem_agg
            last_output = last.get("output", f"step_{len(steps)-1}")
            agg_step = {
                "op": "sem_agg",
                "input": last_output,
                "output": "answer_ds",
                "prompt": "Extract the final answer from the records.",
                "new_col": {
                    "name": "answer",
                    "type": "str",
                    "desc": "Final answer",
                },
            }
            steps.append(agg_step)
            pipeline_json["steps"] = steps
            has_terminal = True
            print(f"  [auto-fix] Appended sem_agg step to produce 'answer' column")

    if not has_terminal:
        return False, "Pipeline does not produce an 'answer' column"

    return True, ""


def _execute_llm_pipeline(
    pz_pipeline: dict,
    resolved_context: dict,
    question: str,
) -> pz.Dataset:
    """Interpret LLM-generated pipeline JSON and build a PZ Dataset DAG.

    Phase 1: Create MemoryDatasets from 'datasets' entries.
    Phase 2: Execute 'steps' sequentially, building the lazy DAG.
    Phase 3: Return the final Dataset.

    Raises ValueError on any construction failure.
    """

    ds_registry = {}  # name -> pz.Dataset
    col_registry = {}  # name -> list of column names

    # --- Phase 1: Create base datasets ---
    for ds_def in pz_pipeline["datasets"]:
        ds_id = ds_def["id"]
        source = ds_def["source"]

        if source == "table":
            table_rows = resolved_context.get("table_rows", [])
            if not table_rows:
                raise ValueError(
                    f"Dataset '{ds_id}' needs table data but table_rows is empty"
                )
            for row in table_rows:
                row["question"] = question
            ds = pz.MemoryDataset(id=ds_id, vals=table_rows)
            col_names = list(table_rows[0].keys())
            ds = _inject_schema(ds, col_names, prefix="Table: ")
            ds_registry[ds_id] = ds
            col_registry[ds_id] = col_names

        elif source == "text":
            text_docs = resolved_context.get("text_docs", [])
            if not text_docs:
                raise ValueError(
                    f"Dataset '{ds_id}' needs text data but text_docs is empty"
                )
            ds = pz.MemoryDataset(id=ds_id, vals=text_docs)
            col_names = list(text_docs[0].keys())
            ds = _inject_schema(ds, col_names, prefix="Text: ")
            ds_registry[ds_id] = ds
            col_registry[ds_id] = col_names

        elif source == "image":
            image_docs = resolved_context.get("image_docs", [])
            if not image_docs:
                raise ValueError(
                    f"Dataset '{ds_id}' needs image data but image_docs is empty"
                )
            ds = pz.MemoryDataset(id=ds_id, vals=image_docs)
            col_names = list(image_docs[0].keys())
            ds = _inject_schema(ds, col_names, prefix="Image: ")
            ds_registry[ds_id] = ds
            col_registry[ds_id] = col_names

        elif source == "fallback":
            context_str = build_context_string_for_agents(resolved_context)
            record = {
                "question": question,
                "context": context_str,
                "question_type": resolved_context["question_type"],
            }
            ds = pz.MemoryDataset(id=ds_id, vals=[record])
            col_names = list(record.keys())
            ds = _inject_schema(ds, col_names, prefix="Fallback: ")
            ds_registry[ds_id] = ds
            col_registry[ds_id] = col_names

    # --- Phase 2: Execute steps sequentially ---
    for i, step in enumerate(pz_pipeline["steps"]):
        op = step["op"]
        output_name = step.get("output", f"step_{i}")

        if op == "sem_filter":
            input_name = step["input"]
            ds = ds_registry[input_name]
            prompt = step["prompt"]
            if question.lower() not in prompt.lower():
                prompt = f"{prompt} (Question: {question})"
            depends_on = step.get("depends_on") or col_registry.get(input_name, [])
            result_ds = ds.sem_filter(filter=prompt, depends_on=depends_on)
            ds_registry[output_name] = result_ds
            col_registry[output_name] = col_registry.get(input_name, [])

        elif op == "sem_map":
            input_name = step["input"]
            ds = ds_registry[input_name]
            desc = step["prompt"]
            new_cols_raw = step.get("new_cols", [])
            new_cols = []
            for col_def in new_cols_raw:
                col_type = TYPE_MAP.get(str(col_def.get("type", "str")), str)
                new_cols.append(
                    {
                        "name": _sanitize_col_name(col_def["name"]),
                        "type": col_type,
                        "desc": col_def.get("desc", col_def["name"]),
                    }
                )
            depends_on = step.get("depends_on") or col_registry.get(input_name, [])
            result_ds = ds.sem_map(cols=new_cols, desc=desc, depends_on=depends_on)
            parent_cols = col_registry.get(input_name, [])
            new_col_names = [c["name"] for c in new_cols]
            ds_registry[output_name] = result_ds
            col_registry[output_name] = parent_cols + new_col_names

        elif op == "sem_join":
            left_name = step["left"]
            right_name = step["right"]
            left_ds = ds_registry[left_name]
            right_ds = ds_registry[right_name]
            condition = step["condition"]
            if question.lower() not in condition.lower():
                condition = f"{condition} (Question: {question})"
            # Build depends_on from step or auto-derive from column registries
            join_depends = step.get("depends_on")
            if not join_depends:
                left_cols = col_registry.get(left_name, [])
                right_cols = col_registry.get(right_name, [])
                join_depends = _compute_join_depends(left_cols, right_cols)
            result_ds = left_ds.sem_join(
                right_ds, condition=condition, depends_on=join_depends
            )
            left_cols = col_registry.get(left_name, [])
            right_cols = col_registry.get(right_name, [])
            ds_registry[output_name] = result_ds
            col_registry[output_name] = list(dict.fromkeys(left_cols + right_cols))

        elif op == "sem_agg":
            input_name = step["input"]
            ds = ds_registry[input_name]
            agg_prompt = step["prompt"]
            if question.lower() not in agg_prompt.lower():
                agg_prompt = (
                    f"Question: {question}\n{agg_prompt}\n{_AGG_ANSWER_INSTRUCTION}"
                )
            new_col = step.get(
                "new_col",
                {
                    "name": "answer",
                    "type": "str",
                    "desc": "Final answer to the question",
                },
            )
            col_type = TYPE_MAP.get(str(new_col.get("type", "str")), str)
            col_spec = {
                "name": _sanitize_col_name(new_col.get("name", "answer")),
                "type": col_type,
                "desc": new_col.get("desc", "Final answer to the question"),
            }
            depends_on = step.get("depends_on") or col_registry.get(input_name)
            result_ds = ds.sem_agg(col=col_spec, agg=agg_prompt, depends_on=depends_on)
            ds_registry[output_name] = result_ds
            col_registry[output_name] = [col_spec["name"]]

        else:
            raise ValueError(f"Step {i}: unknown op '{op}'")

    # --- Phase 3: Log pipeline summary & return ---
    _log_pipeline_summary(pz_pipeline["steps"], "llm_pipeline", question)

    final_output = pz_pipeline["steps"][-1].get(
        "output", f"step_{len(pz_pipeline['steps'])-1}"
    )
    final_ds = ds_registry[final_output]
    return final_ds


def build_dynamic_dataflow(
    user_question: str,
    resolved_context: dict,
    refined_plan: dict,
    implicit_subjects: list = None,
) -> pz.Dataset:
    """
    Stage 2: Build Palimpzest dataflow using semantic operators.

    After Stage 1 (relational join by ID), we have:
      - table_rows: list of row dicts
      - text_docs: list of {doc_id, text_content, question}
      - image_docs: list of {doc_id, image_path, question}

    This function creates PZ Datasets from each modality and chains
    sem_filter → sem_join → sem_map → sem_agg as appropriate.

    Pipeline selection based on question type:
      Single-modality (TableQ, TextQ, ImageQ):
        modality_ds → sem_filter → sem_agg(answer)

      Composed (Compose(TextQ,TableQ), etc.):
        table_ds → sem_filter → sem_join(other_ds) → sem_agg(answer)

      Comparison (Compare(...)):
        Similar to composed but with comparison aggregation
    """
    question = resolved_context["question"]
    question_type = resolved_context["question_type"]
    modalities = list(
        dict.fromkeys(resolved_context["modalities"])
    )  # deduplicate, preserve order
    table_rows = resolved_context.get("table_rows", [])
    text_docs = resolved_context.get("text_docs", [])
    image_docs = resolved_context.get("image_docs", [])
    table_markdown = resolved_context.get("table_markdown", "")

    # --- Try LLM-generated pipeline first ---
    pz_pipeline_json = (
        refined_plan.get("pz_pipeline") if isinstance(refined_plan, dict) else None
    )

    if pz_pipeline_json:
        is_valid, err_msg = _validate_pz_pipeline(
            pz_pipeline_json, resolved_context, implicit_subjects=implicit_subjects,
        )
        if is_valid:
            ds = _execute_llm_pipeline(pz_pipeline_json, resolved_context, question)
            return ds, "llm_pipeline"
        else:
            raise ValueError(f"LLM pipeline validation failed: {err_msg}")

    # --- Fallback: Hardcoded question_type routing ---
    is_single_modal = len(modalities) == 1
    has_table = "table" in modalities
    has_text = "text" in modalities
    has_image = "image" in modalities
    is_composed = "Compose" in question_type
    is_compare = "Compare" in question_type

    # --- Strategy selection ---
    if is_single_modal and has_table and table_rows:
        return (
            _build_table_only_pipeline(
                question, table_rows, table_markdown, refined_plan
            ),
            "hardcoded",
        )
    elif is_single_modal and has_text and text_docs:
        return _build_text_only_pipeline(question, text_docs, refined_plan), "hardcoded"
    elif is_single_modal and has_image and image_docs:
        return (
            _build_image_only_pipeline(question, image_docs, refined_plan),
            "hardcoded",
        )
    elif (is_composed or is_compare) and has_table and has_text:
        return (
            _build_table_text_pipeline(
                question, table_rows, table_markdown, text_docs, refined_plan
            ),
            "hardcoded",
        )
    elif (is_composed or is_compare) and has_table and has_image:
        return (
            _build_table_image_pipeline(
                question, table_rows, table_markdown, image_docs, refined_plan
            ),
            "hardcoded",
        )
    elif has_text and has_image:
        return (
            _build_text_image_pipeline(question, text_docs, image_docs, refined_plan),
            "hardcoded",
        )
    else:
        # Fallback: dump everything into a single record
        return (
            _build_fallback_pipeline(question, resolved_context, refined_plan),
            "hardcoded",
        )


# ==============================================================================
# 2a. Single-Modality Pipelines
# ==============================================================================


def _build_table_only_pipeline(question, table_rows, table_markdown, refined_plan):
    """
    TableQ: table_ds → sem_filter(relevant rows) → sem_agg(answer)
    Same pattern as WTQ.
    """
    pzd = _extract_pz_directives(refined_plan)

    # Each table row = one record in MemoryDataset (same as WTQ)
    for row in table_rows:
        row["question"] = question
    ds = pz.MemoryDataset(id="table_ds", vals=table_rows)
    col_names = list(table_rows[0].keys()) if table_rows else ["question"]
    ds = _inject_schema(ds, col_names, prefix="Table column: ")

    # sem_filter: use filter_hint if available, else generic
    filter_prompt = (
        f"{pzd['filter_hint']} (Question: {question})"
        if pzd["filter_hint"]
        else f"Keep only the rows from this table that are relevant to answering: {question}"
    )
    ds = ds.sem_filter(filter=filter_prompt, depends_on=col_names)

    # sem_agg: use agg_hint if available, else question-driven
    agg_prompt = pzd["agg_hint"] or f"Answer the question: {question}"
    if question.lower() not in agg_prompt.lower():
        agg_prompt = f"Question: {question}\n{agg_prompt}"
    agg_prompt = f"{agg_prompt}\n{_AGG_ANSWER_INSTRUCTION}"
    ds = ds.sem_agg(
        col={"name": "answer", "type": str, "desc": "Final answer to the question"},
        agg=agg_prompt,
        depends_on=col_names,
    )

    _log_pipeline_summary(
        [
            {
                "op": "sem_filter",
                "input": "table_ds",
                "prompt": filter_prompt,
                "depends_on": col_names,
            },
            {
                "op": "sem_agg",
                "input": "filtered",
                "prompt": agg_prompt,
                "depends_on": col_names,
                "output_col": "answer",
            },
        ],
        "hardcoded/table_only",
        question,
    )

    return ds


def _build_text_only_pipeline(question, text_docs, refined_plan):
    """
    TextQ: text_ds → sem_filter(relevant passages) → sem_agg(answer)
    """
    pzd = _extract_pz_directives(refined_plan)

    ds = pz.MemoryDataset(id="text_ds", vals=text_docs)
    col_names = list(text_docs[0].keys()) if text_docs else ["question", "text_content"]
    ds = _inject_schema(ds, col_names, prefix="Text field: ")

    # sem_filter: use filter_hint if available
    filter_prompt = (
        f"{pzd['filter_hint']} (Question: {question})"
        if pzd["filter_hint"]
        else f"Keep only the text passages that contain information relevant to: {question}"
    )
    ds = ds.sem_filter(filter=filter_prompt, depends_on=["text_content", "question"])

    # sem_agg: use agg_hint if available, else question-driven
    agg_prompt = pzd["agg_hint"] or f"Answer the question: {question}"
    if question.lower() not in agg_prompt.lower():
        agg_prompt = f"Question: {question}\n{agg_prompt}"
    agg_prompt = f"{agg_prompt}\n{_AGG_ANSWER_INSTRUCTION}"
    ds = ds.sem_agg(
        col={"name": "answer", "type": str, "desc": "Final answer to the question"},
        agg=agg_prompt,
        depends_on=["text_content", "question"],
    )

    _log_pipeline_summary(
        [
            {
                "op": "sem_filter",
                "input": "text_ds",
                "prompt": filter_prompt,
                "depends_on": ["text_content", "question"],
            },
            {
                "op": "sem_agg",
                "input": "filtered",
                "prompt": agg_prompt,
                "depends_on": ["text_content", "question"],
                "output_col": "answer",
            },
        ],
        "hardcoded/text_only",
        question,
    )

    return ds


def _build_image_only_pipeline(question, image_docs, refined_plan):
    """
    ImageQ / ImageListQ: image_ds → sem_filter(relevant images) → sem_agg(answer)

    Each image_doc has: {doc_id, title, url, image_content_b64, question}
      - title: Wikipedia article title — primary text context for LLM reasoning
      - image_content_b64: non-empty when actual .jpg file is present (enables VLM)
    """
    pzd = _extract_pz_directives(refined_plan)

    has_files = any(d.get("image_content_b64") for d in image_docs)
    if has_files:
        content_fields = ["title", "image_content_b64", "question"]
    else:
        content_fields = ["title", "url", "question"]

    ds = pz.MemoryDataset(id="image_ds", vals=image_docs)
    col_names = (
        list(image_docs[0].keys())
        if image_docs
        else ["doc_id", "title", "url", "question"]
    )
    ds = _inject_schema(ds, col_names, prefix="Image field: ")

    filter_prompt = (
        f"{pzd['filter_hint']} (Question: {question})"
        if pzd["filter_hint"]
        else f"Keep only the images (identified by their title) that are relevant to answering: {question}"
    )
    ds = ds.sem_filter(filter=filter_prompt, depends_on=content_fields)

    agg_prompt = pzd["agg_hint"] or f"Answer the question: {question}"
    if question.lower() not in agg_prompt.lower():
        agg_prompt = f"Question: {question}\n{agg_prompt}"
    agg_prompt = f"{agg_prompt}\n{_AGG_ANSWER_INSTRUCTION}"
    ds = ds.sem_agg(
        col={"name": "answer", "type": str, "desc": "Final answer to the question"},
        agg=agg_prompt,
        depends_on=content_fields,
    )

    _log_pipeline_summary(
        [
            {
                "op": "sem_filter",
                "input": "image_ds",
                "prompt": filter_prompt,
                "depends_on": content_fields,
            },
            {
                "op": "sem_agg",
                "input": "filtered",
                "prompt": agg_prompt,
                "depends_on": content_fields,
                "output_col": "answer",
            },
        ],
        "hardcoded/image_only",
        question,
    )

    return ds


# ==============================================================================
# 2b. Cross-Modal Pipelines (using sem_join)
# ==============================================================================


def _build_table_text_pipeline(
    question, table_rows, table_markdown, text_docs, refined_plan,
):
    """
    Compose(TextQ, TableQ) or Compose(TableQ, TextQ):
      table_ds → sem_filter → sem_join(text_ds, "entity match") → sem_agg(answer)

    This is where PZ's sem_join shines — it uses LLM to match table entities
    with text passages semantically, NOT by ID.
    """
    pzd = _extract_pz_directives(refined_plan)

    # Create table dataset (per-row records)
    for row in table_rows:
        row["question"] = question
    table_ds = pz.MemoryDataset(id="table_ds", vals=table_rows)
    table_cols = list(table_rows[0].keys()) if table_rows else ["question"]
    table_ds = _inject_schema(table_ds, table_cols, prefix="Table: ")

    # Create text dataset (per-document records)
    text_ds = pz.MemoryDataset(id="text_ds", vals=text_docs)
    text_cols = list(text_docs[0].keys()) if text_docs else ["question", "text_content"]
    text_ds = _inject_schema(text_ds, text_cols, prefix="Text: ")

    # Step 1: sem_filter on table
    table_filter = (
        f"{pzd['filter_hint']} (Question: {question})"
        if pzd["filter_hint"]
        else f"Keep only the table rows relevant to: {question}"
    )
    table_ds = table_ds.sem_filter(filter=table_filter, depends_on=table_cols)

    # Step 2: sem_filter on text — use text_filter_hint if available
    text_filter = (
        f"{pzd['text_filter_hint']} (Question: {question})"
        if pzd.get("text_filter_hint")
        else f"Keep only the text passages that might help answer: {question}"
    )
    text_ds = text_ds.sem_filter(
        filter=text_filter,
        depends_on=["text_content", "question"],
    )

    # Step 3: sem_join — use join_hint for specific matching condition
    join_condition = (
        f"{pzd['join_hint']} (Question: {question})"
        if pzd["join_hint"]
        else f"The text passage discusses or provides information about the same movie, person, or topic that appears in this table row. (Question: {question})"
    )
    # Build depends_on: _right suffix only for fields shared between left & right
    join_depends = _compute_join_depends(table_cols, text_cols)
    joined_ds = table_ds.sem_join(
        text_ds,
        condition=join_condition,
        depends_on=join_depends,
    )

    # Step 4: sem_agg
    agg_prompt = pzd["agg_hint"] or f"Answer the question: {question}"
    if question.lower() not in agg_prompt.lower():
        agg_prompt = f"Question: {question}\n{agg_prompt}"
    agg_prompt = f"{agg_prompt}\n{_AGG_ANSWER_INSTRUCTION}"
    joined_ds = joined_ds.sem_agg(
        col={"name": "answer", "type": str, "desc": "Final answer to the question"},
        agg=agg_prompt,
    )

    _log_pipeline_summary(
        [
            {
                "op": "sem_filter",
                "input": "table_ds",
                "prompt": table_filter,
                "depends_on": table_cols,
            },
            {
                "op": "sem_filter",
                "input": "text_ds",
                "prompt": text_filter,
                "depends_on": ["text_content", "question"],
            },
            {
                "op": "sem_join",
                "left": "table_filtered",
                "right": "text_filtered",
                "condition": join_condition,
                "depends_on": join_depends,
            },
            {
                "op": "sem_agg",
                "input": "joined",
                "prompt": agg_prompt,
                "output_col": "answer",
            },
        ],
        "hardcoded/table_text",
        question,
    )

    return joined_ds


def _build_table_image_pipeline(
    question, table_rows, table_markdown, image_docs, refined_plan,
):
    """
    Compose(ImageQ, TableQ) or Compose(TableQ, ImageListQ):
      table_ds → sem_filter → sem_join(image_ds, "entity match") → sem_agg(answer)
    """
    pzd = _extract_pz_directives(refined_plan)

    for row in table_rows:
        row["question"] = question
    table_ds = pz.MemoryDataset(id="table_ds", vals=table_rows)
    table_cols = list(table_rows[0].keys()) if table_rows else ["question"]
    table_ds = _inject_schema(table_ds, table_cols, prefix="Table: ")

    image_ds = pz.MemoryDataset(id="image_ds", vals=image_docs)
    image_cols = (
        list(image_docs[0].keys())
        if image_docs
        else ["doc_id", "title", "url", "question"]
    )
    image_ds = _inject_schema(image_ds, image_cols, prefix="Image: ")

    # sem_filter on table
    table_filter = (
        f"{pzd['filter_hint']} (Question: {question})"
        if pzd["filter_hint"]
        else f"Keep only the table rows relevant to: {question}"
    )
    table_ds = table_ds.sem_filter(filter=table_filter, depends_on=table_cols)

    # sem_join: table ⋈ image
    join_condition = (
        f"{pzd['join_hint']} (Question: {question})"
        if pzd["join_hint"]
        else f"The image depicts or is related to the same movie, person, or topic that appears in this table row. (Question: {question})"
    )
    join_depends = _compute_join_depends(table_cols, image_cols)
    joined_ds = table_ds.sem_join(
        image_ds,
        condition=join_condition,
        depends_on=join_depends,
    )

    # sem_agg
    agg_prompt = pzd["agg_hint"] or f"Answer the question: {question}"
    if question.lower() not in agg_prompt.lower():
        agg_prompt = f"Question: {question}\n{agg_prompt}"
    agg_prompt = f"{agg_prompt}\n{_AGG_ANSWER_INSTRUCTION}"
    joined_ds = joined_ds.sem_agg(
        col={"name": "answer", "type": str, "desc": "Final answer to the question"},
        agg=agg_prompt,
    )

    _log_pipeline_summary(
        [
            {
                "op": "sem_filter",
                "input": "table_ds",
                "prompt": table_filter,
                "depends_on": table_cols,
            },
            {
                "op": "sem_join",
                "left": "table_filtered",
                "right": "image_ds",
                "condition": join_condition,
                "depends_on": join_depends,
            },
            {
                "op": "sem_agg",
                "input": "joined",
                "prompt": agg_prompt,
                "output_col": "answer",
            },
        ],
        "hardcoded/table_image",
        question,
    )

    return joined_ds


def _build_text_image_pipeline(question, text_docs, image_docs, refined_plan):
    """
    Compose(ImageQ, TextQ) or Compose(TextQ, ImageListQ):
      text_ds → sem_filter → sem_join(image_ds) → sem_agg(answer)
    """
    pzd = _extract_pz_directives(refined_plan)

    text_ds = pz.MemoryDataset(id="text_ds", vals=text_docs)
    text_cols = list(text_docs[0].keys()) if text_docs else ["question", "text_content"]
    text_ds = _inject_schema(text_ds, text_cols, prefix="Text: ")

    image_ds = pz.MemoryDataset(id="image_ds", vals=image_docs)
    image_cols = (
        list(image_docs[0].keys())
        if image_docs
        else ["doc_id", "title", "url", "question"]
    )
    image_ds = _inject_schema(image_ds, image_cols, prefix="Image: ")

    # sem_filter on text
    text_filter = (
        f"{pzd['filter_hint']} (Question: {question})"
        if pzd["filter_hint"]
        else f"Keep only text passages relevant to: {question}"
    )
    text_ds = text_ds.sem_filter(
        filter=text_filter, depends_on=["text_content", "question"]
    )

    # sem_join
    join_condition = (
        f"{pzd['join_hint']} (Question: {question})"
        if pzd["join_hint"]
        else f"The image depicts or is related to the same topic discussed in this text passage. (Question: {question})"
    )
    join_depends = _compute_join_depends(text_cols, image_cols)
    joined_ds = text_ds.sem_join(
        image_ds,
        condition=join_condition,
        depends_on=join_depends,
    )

    # sem_agg
    agg_prompt = pzd["agg_hint"] or f"Answer the question: {question}"
    if question.lower() not in agg_prompt.lower():
        agg_prompt = f"Question: {question}\n{agg_prompt}"
    agg_prompt = f"{agg_prompt}\n{_AGG_ANSWER_INSTRUCTION}"
    joined_ds = joined_ds.sem_agg(
        col={"name": "answer", "type": str, "desc": "Final answer to the question"},
        agg=agg_prompt,
    )

    _log_pipeline_summary(
        [
            {
                "op": "sem_filter",
                "input": "text_ds",
                "prompt": text_filter,
                "depends_on": ["text_content", "question"],
            },
            {
                "op": "sem_join",
                "left": "text_filtered",
                "right": "image_ds",
                "condition": join_condition,
                "depends_on": join_depends,
            },
            {
                "op": "sem_agg",
                "input": "joined",
                "prompt": agg_prompt,
                "output_col": "answer",
            },
        ],
        "hardcoded/text_image",
        question,
    )

    return joined_ds


# ==============================================================================
# 2c. Fallback Pipeline (single-record, all context concatenated)
# ==============================================================================


def _build_fallback_pipeline(question, resolved_context, refined_plan):
    """
    Fallback for complex/rare question types: dump all context into one record.
    Uses sem_map chain (same as the old v1 approach).
    """
    pzd = _extract_pz_directives(refined_plan)

    context_str = build_context_string_for_agents(resolved_context)
    record = {
        "question": question,
        "context": context_str,
        "question_type": resolved_context["question_type"],
    }

    ds = pz.MemoryDataset(id="fallback_ds", vals=[record])
    ds = _inject_schema(ds, list(record.keys()), prefix="Fallback: ")

    # sem_map: use agg_hint if available, else question-driven
    map_desc = pzd["agg_hint"] or f"Answer the question: {question}"
    if question.lower() not in map_desc.lower():
        map_desc = f"Question: {question}\n{map_desc}"
    map_desc = f"{map_desc}\n{_AGG_ANSWER_INSTRUCTION}"
    ds = ds.sem_map(
        cols=[{"name": "answer", "type": str, "desc": "Final answer to the question"}],
        desc=map_desc,
        depends_on=["question", "context"],
    )

    _log_pipeline_summary(
        [
            {
                "op": "sem_map",
                "input": "fallback_ds",
                "prompt": map_desc,
                "depends_on": ["question", "context"],
                "new_cols": [{"name": "answer", "type": "str"}],
            },
        ],
        "hardcoded/fallback",
        question,
    )

    return ds
