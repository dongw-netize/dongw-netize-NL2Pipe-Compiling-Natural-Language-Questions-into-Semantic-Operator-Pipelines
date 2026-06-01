# smart_mapper.py
"""
Two-phase compiled pipeline: Phase A (semantic understanding) + Phase B (code generation).

Phase A: LLM generates a backend-agnostic ActionPlan from question + schema info.
Phase B: LLM reads backend reference docs + ActionPlan → generates executable code.

Entry point: build_compiled_dataflow(question, resolved_context, adapter, ...)
Returns a backend-specific dataset object ready for execution.
"""
import os, json, re
from typing import List

from openai import OpenAI

from backends.base import BackendAdapter


# ==============================================================================
# Query Parser: Single-stage entity grounding + bridge discovery
# ==============================================================================

# Table-primary mode: used when table data is available (MMQA, HybridQA, TAT-QA, etc.)
_QUERY_PARSER_SYSTEM_TABLE = """\
You are a Query Parser for multi-source QA.

Given a question and table data, your job is to:
1. Identify which entities/phrases in the question map to the table structure.
2. Discover BRIDGE ENTITIES: values in table rows that could connect to other
   data sources (text passages, images). Bridge entities may NOT appear in the
   question — you must find them by analyzing which table rows match the
   question's constraints and what other values those rows contain.

For each question entity, determine its grounding:
- "table_cell": the entity appears as a value in a table cell (specify column)
- "table_subject": the entity matches the table title but is NOT in any cell
  (implicit subject — filtering on it would return 0 rows)
- "not_in_table": the entity is not found in any table cell or title
  (it may exist in text/image sources, to be verified at execution time)

For bridge entities:
- These are hypotheses based on table structure analysis.
- They are values from table columns in rows that match the question's constraints.
- They are candidates for cross-source filters (e.g., text filter, image filter),
  to be validated at execution time by the actual semantic filter.
- Explain how each bridge was discovered from the table data.

Output ONLY a JSON object. No markdown, no extra text.
{
  "question_entities": {
    "<entity>": {
      "grounding": "table_cell|table_subject|not_in_table",
      "detail": "<e.g. column=track, row 4>"
    }
  },
  "bridge_entities": {
    "<entity>": {
      "from_source": "table",
      "from_detail": "<how found, e.g. column=race, in rows where distance='One and One-Quarter Miles'>",
      "to_source": "text|image",
      "reasoning": "<why this value likely connects to another source>"
    }
  }
}
"""

# Text/image-primary mode: used when no table data (M2QA, MuMuQA, TQA, etc.)
_QUERY_PARSER_SYSTEM_NO_TABLE = """\
You are a Query Parser for multi-source QA.

Given a question and available data (text passages, image descriptions),
your job is to:
1. Identify which entities/phrases in the question map to each data source.
2. Discover BRIDGE ENTITIES: values found in one source that could connect to
   another source. Bridge entities may NOT appear in the question — you must
   find them by analyzing which data items match the question's constraints.

For each question entity, determine its grounding:
- "text_passage": the entity is found in a text passage (specify doc_id)
- "image_caption": the entity is found in an image caption/description (specify doc_id)
- "not_found": the entity is not found in any provided data source

For bridge entities:
- These are hypotheses based on data analysis across ALL sources.
- They can come from text passages OR image captions.
- They are candidates for cross-source filters, to be validated at execution time.
- Explain how each bridge was discovered and which sources it connects.

Output ONLY a JSON object. No markdown, no extra text.
{
  "question_entities": {
    "<entity>": {
      "grounding": "text_passage|image_caption|not_found",
      "detail": "<e.g. doc_id=para_3, mentions 'mantle'>"
    }
  },
  "bridge_entities": {
    "<entity>": {
      "from_source": "text|image",
      "from_detail": "<how found>",
      "to_source": "text|image",
      "reasoning": "<why this value likely connects to another source>"
    }
  }
}
"""


def query_parse(
    question: str,
    resolved_context: dict,
    model: str = "gpt-5-mini",
) -> dict:
    """Query Parser: single LLM call to understand the question against actual data.

    Replaces rule-based entity_matches + ITSD with LLM-based grounding that also
    discovers bridge entities connecting different data sources.

    Returns dict with:
      - question_entities: {entity: {grounding, source, detail}}
      - bridge_entities: {entity: {from_source, from_detail, to_source, to_detail}}
    """
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # Build data summary
    user_parts = [f"Question: {question}\n"]

    # Table data
    if resolved_context.get("table_rows"):
        rows = resolved_context["table_rows"]
        table_title = resolved_context.get("table_title", "")
        cols = [k for k in rows[0].keys() if k not in ("question", "row_index")]

        user_parts.append(f"## Table (title: {table_title!r})")
        user_parts.append(f"Columns: {cols}")

        # Send all rows if ≤ 50, otherwise send unique values per column
        if len(rows) <= 50:
            user_parts.append("All rows:")
            for i, row in enumerate(rows):
                row_data = {c: row.get(c, "") for c in cols}
                user_parts.append(f"  row {i}: {row_data}")
        else:
            user_parts.append("Unique values per column (sample):")
            for col in cols:
                vals = sorted(set(str(row.get(col, "")) for row in rows))[:10]
                user_parts.append(f"  {col}: {vals}")

    # Text/Image data — two modes:
    # With table: exact OLD baseline format (count only + image titles)
    # Without table: send content previews for primary-source grounding
    has_table = bool(resolved_context.get("table_rows"))
    text_docs = resolved_context.get("text_docs", [])
    image_docs = resolved_context.get("image_docs", [])

    if has_table:
        # OLD baseline format — proven to work well on MMQA/HybridQA/TAT-QA
        text_count = len(text_docs)
        if text_count:
            user_parts.append(f"\n## Text passages: {text_count} docs available")
        if image_docs:
            image_titles = [
                d.get("title", d.get("doc_id", ""))
                for d in image_docs
            ]
            user_parts.append(f"\n## Images ({len(image_titles)} images)")
            user_parts.append(f"Titles: {image_titles}")
    else:
        # No table — text/image are primary sources, send content previews
        if text_docs:
            user_parts.append(f"\n## Text passages ({len(text_docs)} docs)")
            for d in text_docs[:20]:
                doc_id = d.get("title", d.get("doc_id", ""))
                content = d.get("text_content", "")
                preview = content[:200].replace("\n", " ")
                if len(content) > 200:
                    preview += "..."
                user_parts.append(f"  [{doc_id}]: {preview}")
        if image_docs:
            user_parts.append(f"\n## Images ({len(image_docs)} images)")
            for d in image_docs[:20]:
                doc_id = d.get("title", d.get("doc_id", ""))
                caption = d.get("caption", d.get("text_content", ""))
                preview = caption[:200].replace("\n", " ") if caption else ""
                if len(caption) > 200:
                    preview += "..."
                user_parts.append(f"  [{doc_id}]: {preview}")

    user_msg = "\n".join(user_parts)

    # Select system prompt based on whether table data is available
    system_prompt = _QUERY_PARSER_SYSTEM_TABLE if has_table else _QUERY_PARSER_SYSTEM_NO_TABLE

    gen_kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        "response_format": {"type": "json_object"},
    }
    if "gpt-5" not in model:
        gen_kwargs["temperature"] = 0.2

    resp = client.chat.completions.create(**gen_kwargs)

    raw = resp.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)

    parsed = json.loads(raw)

    tokens = 0
    usage = getattr(resp, "usage", None)
    if usage:
        tokens = int(getattr(usage, "total_tokens", 0) or 0)

    # Extract implicit_subjects from question_entities
    implicit_subjects = []
    for entity, info in parsed.get("question_entities", {}).items():
        if info.get("grounding") == "table_subject":
            implicit_subjects.append(entity)
    parsed["implicit_subjects"] = implicit_subjects

    # Extract entity_matches (backward compatible) from question_entities
    entity_matches = {}
    for entity, info in parsed.get("question_entities", {}).items():
        if info.get("grounding") == "table_cell":
            detail = info.get("detail", "")
            # Parse "column=track" format
            if "column=" in detail:
                col = detail.split("column=")[1].strip().strip("'\"")
                entity_matches.setdefault(col, []).append(entity)
    parsed["entity_matches"] = entity_matches

    # Extract text/image grounded entities (new)
    text_grounded = {}
    image_grounded = {}
    for entity, info in parsed.get("question_entities", {}).items():
        grounding = info.get("grounding", "")
        if grounding == "text_passage":
            text_grounded[entity] = info.get("detail", "")
        elif grounding == "image_caption":
            image_grounded[entity] = info.get("detail", "")
    parsed["text_grounded"] = text_grounded
    parsed["image_grounded"] = image_grounded

    # Log
    print(f"  [QueryParser] {tokens} tokens")
    for entity, info in parsed.get("question_entities", {}).items():
        print(f"    entity: {entity!r} → {info.get('grounding', '?')} ({info.get('detail', '')})")
    for entity, info in parsed.get("bridge_entities", {}).items():
        print(f"    bridge: {entity!r} → {info.get('from_source', '?')}→{info.get('to_source', '?')} ({info.get('from_detail', '')})")
    if implicit_subjects:
        print(f"    implicit_subjects: {implicit_subjects}")

    return parsed


# ==============================================================================
# Bridge Verification: LLM checks bridge hypotheses against text passages
# ==============================================================================

_BRIDGE_VERIFY_SYSTEM = """\
You are a bridge entity verifier for multi-source QA.

Given bridge entity candidates (discovered from one data source) and text passages,
determine which text passages contain information relevant to each bridge entity.

For each bridge entity, output:
- "found": true if ANY text passage contains relevant information about this entity
- "doc_ids": list of doc_ids of passages that mention or relate to this entity
- "evidence": a brief quote or paraphrase proving relevance (max 30 words)

Be GENEROUS with matching — if a passage discusses the same topic, event, or person
as the bridge entity, mark it as found. The goal is to NOT miss relevant passages.

Output ONLY a JSON object. No markdown, no extra text.
{
  "<bridge_entity>": {
    "found": true|false,
    "doc_ids": ["doc_id_1"],
    "evidence": "short quote from passage"
  }
}
"""


def verify_bridges(
    bridge_entities: dict,
    text_docs: list,
    question: str,
    model: str = "gpt-5-mini",
) -> dict:
    """Verify bridge entity hypotheses against text passages using LLM.

    Called between query_parse() and generate_action_plan() when bridge entities
    exist. Adds 'found', 'doc_ids', 'evidence' to each bridge entity dict.

    Adapts preview length to doc count (handles HybridQA's 30-90 docs as well
    as MMQA's ~10 docs or TAT-QA's 2-5 docs).
    """
    if not bridge_entities or not text_docs:
        return bridge_entities

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    user_parts = [f"Question: {question}\n"]
    user_parts.append("## Bridge Entity Candidates")
    for entity, info in bridge_entities.items():
        user_parts.append(
            f"  {entity!r}: from {info.get('from_source', '?')} "
            f"({info.get('from_detail', '')})"
        )

    # Adaptive preview: keep total text budget ~15k chars
    # HybridQA: 90 docs × 150 chars = 13.5k
    # MMQA: 10 docs × 500 chars = 5k
    # TAT-QA: 5 docs × 500 chars = 2.5k
    n_docs = len(text_docs)
    if n_docs <= 10:
        preview_len = 500
    elif n_docs <= 30:
        preview_len = 300
    else:
        preview_len = 150

    user_parts.append(f"\n## Text Passages ({n_docs} docs)")
    for d in text_docs:
        doc_id = d.get("title", d.get("doc_id", ""))
        content = d.get("text_content", "")
        preview = content[:preview_len].replace("\n", " ")
        if len(content) > preview_len:
            preview += "..."
        user_parts.append(f"  [{doc_id}]: {preview}")

    user_msg = "\n".join(user_parts)

    gen_kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": _BRIDGE_VERIFY_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        "response_format": {"type": "json_object"},
    }
    if "gpt-5" not in model:
        gen_kwargs["temperature"] = 0.2

    resp = client.chat.completions.create(**gen_kwargs)
    raw = resp.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)

    tokens = 0
    usage = getattr(resp, "usage", None)
    if usage:
        tokens = int(getattr(usage, "total_tokens", 0) or 0)

    try:
        verification = json.loads(raw)
    except json.JSONDecodeError:
        print(f"  [BridgeVerify] JSON parse failed, keeping bridges as-is")
        return bridge_entities

    # Merge verification into bridge_entities
    for entity, info in bridge_entities.items():
        v = verification.get(entity, {})
        info["found"] = v.get("found", False)
        info["doc_ids"] = v.get("doc_ids", [])
        info["evidence"] = v.get("evidence", "")

    found_count = sum(1 for info in bridge_entities.values() if info.get("found"))
    print(f"  [BridgeVerify] {found_count}/{len(bridge_entities)} found, {tokens} tokens")
    for entity, info in bridge_entities.items():
        status = "FOUND" if info.get("found") else "NOT FOUND"
        doc_ids = info.get("doc_ids", [])
        evidence = info.get("evidence", "")
        print(f"    {status}: {entity!r} → docs={doc_ids}"
              f"{f' | {evidence[:80]}' if evidence else ''}")

    return bridge_entities


# ==============================================================================
# Phase A: Semantic Understanding → ActionPlan
# ==============================================================================

_PHASE_A_SYSTEM = """\
You are a semantic planner for a multi-modal QA system.
Your job: analyze the question and available data, then produce a sequence of actions
(filter / join / extract) to answer it. Each action has a natural language prompt.

You do NOT know any backend API. You only describe WHAT to do, not HOW.

Rules:
1. Use entity matches from the context to write precise filter conditions when available.
2. If the question needs info from multiple sources (table+text, table+image), include a join action.
3. The last action must be "extract" — the final answer extraction.
4. ONLY use data sources listed in "Available data sources".
   If a source is not listed, do NOT generate any action involving it.
5. The "extract" prompt must ask ONLY for what the question asks — nothing more.
   Do NOT add extra fields (e.g., year, ID) that the question did not request.

Output ONLY a JSON object with an "actions" key containing an array. No markdown, no extra text.
Example: {"actions": [{"action": "filter", ...}, {"action": "extract", ...}]}
Each element is one of:
  {"action": "filter", "source": "table"|"text"|"image", "prompt": "..."}
  {"action": "join", "left": "table"|"text"|"image", "right": "table"|"text"|"image", "prompt": "..."}
  {"action": "extract", "prompt": "..."}
"""


def generate_action_plan(
    question: str,
    resolved_context: dict,
    implicit_subjects: list = None,
    entity_matches: dict = None,
    query_analysis: dict = None,
    model: str = "gpt-5-mini",
    planning_hints: List[str] = None,
) -> list:
    """Phase A: Generate a backend-agnostic ActionPlan.

    Args:
        query_analysis: Output from query_parse(). If provided, its entity groundings
            and bridge entities are used instead of entity_matches/implicit_subjects.
        planning_hints: Backend/dataset-specific rules to append to the system
            prompt.  Pass None to use only the generic planner rules.
    """
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # Assemble system prompt: generic rules + optional hints
    system = _PHASE_A_SYSTEM
    if planning_hints:
        system += "\nAdditional constraints:\n"
        for i, hint in enumerate(planning_hints, 1):
            system += f"  {i}. {hint}\n"

    # Build user message with schema info
    table_cols = []
    if resolved_context.get("table_rows"):
        table_cols = [
            k
            for k in resolved_context["table_rows"][0].keys()
            if k not in ("question", "row_index")
        ]

    modalities = resolved_context.get("modalities", ["table"])
    text_count = len(resolved_context.get("text_docs", []))
    image_count = len(resolved_context.get("image_docs", []))

    user_parts = [f"Question: {question}\n"]

    user_parts.append(f"Available data sources: {modalities}")
    if table_cols:
        user_parts.append(f"Table columns: {table_cols}")
        sample = resolved_context["table_rows"][0]
        sample_vals = {c: sample.get(c, "") for c in table_cols}
        user_parts.append(f"Sample row values: {sample_vals}")
    if text_count:
        text_titles = [
            d.get("title", d.get("doc_id", ""))
            for d in resolved_context.get("text_docs", [])
        ]
        user_parts.append(
            f"Text passages available: {text_count}, titles: {text_titles}"
        )
    if image_count:
        image_titles = [
            d.get("title", "") for d in resolved_context.get("image_docs", [])
        ]
        user_parts.append(f"Images available: {image_count}, titles: {image_titles}")

    # Query Parser path vs legacy path — mutually exclusive
    if query_analysis:
        # Entity groundings from Query Parser
        qe = query_analysis.get("question_entities", {})
        if qe:
            user_parts.append("\n## Query Analysis (from Query Parser)")
            user_parts.append("Entity groundings:")
            for entity, info in qe.items():
                grounding = info.get("grounding", "?")
                detail = info.get("detail", "")
                user_parts.append(f"  {entity!r}: {grounding} — {detail}")

        # Bridge entities — split into verified and unverified
        be = query_analysis.get("bridge_entities", {})
        if be:
            # Check if verification was run (bridges have 'found' key)
            has_verification = any("found" in info for info in be.values())

            if has_verification:
                verified = {e: i for e, i in be.items() if i.get("found")}

                if verified:
                    user_parts.append("\nBridge entities (VERIFIED in text):")
                    for entity, info in verified.items():
                        from_d = info.get("from_detail", "")
                        doc_ids = info.get("doc_ids", [])
                        evidence = info.get("evidence", "")
                        user_parts.append(
                            f"  {entity!r}: from table ({from_d}) "
                            f"→ found in text docs {doc_ids}"
                            f"{f' ({evidence})' if evidence else ''}"
                        )
                    user_parts.append(
                        "  → USE these bridge entities in text filter prompts."
                    )
                # Unverified bridges: silently dropped.
                # Mentioning them ("do NOT use") adds prompt noise that
                # destabilizes Phase B code generation for TableQ.
            else:
                # No verification run — pass all bridges as hypotheses (original behavior)
                user_parts.append("\nBridge entities (discovered from data, candidates for cross-source filters):")
                for entity, info in be.items():
                    from_s = info.get("from_source", "?")
                    from_d = info.get("from_detail", "")
                    to_s = info.get("to_source", "?")
                    user_parts.append(
                        f"  {entity!r}: from {from_s} ({from_d}) → likely in {to_s}"
                    )
                user_parts.append(
                    "  → USE bridge entities for cross-source filters."
                )

        # Implicit subjects
        impl = query_analysis.get("implicit_subjects", [])
        if impl:
            user_parts.append(
                f"\nImplicit table subjects (in title, NOT in cells): {impl}"
                "\n  → Do NOT use these in ANY filter condition."
            )
    else:
        if entity_matches:
            user_parts.append("\nEntity matches (found in actual table data):")
            for col, vals in entity_matches.items():
                user_parts.append(f"  \"{vals[0]}\" found in column '{col}'")

        if implicit_subjects:
            user_parts.append(
                f"\nImplicit table subjects (in title, NOT in cells): {implicit_subjects}"
                "\n  → Do NOT filter on these. Mention in extract step if relevant."
            )

    user_msg = "\n".join(user_parts)

    gen_kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_msg},
        ],
        "response_format": {"type": "json_object"},
    }
    if "gpt-5" not in model:
        gen_kwargs["temperature"] = 0.2

    resp = client.chat.completions.create(**gen_kwargs)

    raw = resp.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)

    parsed = json.loads(raw)

    # Handle {"actions": [...]}, bare [...], or single action dict {"action": "..."}
    if isinstance(parsed, dict):
        actions = parsed.get("actions") or parsed.get("steps") or parsed.get("plan", [])
        if not actions and "action" in parsed:
            actions = [parsed]
    elif isinstance(parsed, list):
        actions = parsed
    else:
        raise ValueError(f"Phase A: unexpected output type {type(parsed)}")

    if not actions:
        print(f"  [Phase A DEBUG] raw={raw[:500]}")
        raise ValueError("Phase A: empty action plan")

    tokens = 0
    usage = getattr(resp, "usage", None)
    if usage:
        tokens = int(getattr(usage, "total_tokens", 0) or 0)

    print(f"  [Phase A] {len(actions)} actions, {tokens} tokens")
    for i, a in enumerate(actions):
        print(f"    Step {i}: {a.get('action', '?')} | {a.get('prompt', '')[:100]}")

    return actions


# ==============================================================================
# Phase B: Code Generation from ActionPlan + Backend Reference
# ==============================================================================

def _resolve_naive_system_prompt(adapter) -> str:
    """For ablation ① (use_reference_doc=False, "Cell D"): build the Phase B
    system prompt from the corresponding Naive baseline's _NAIVE_SYSTEM, but
    strip BOTH the auto-generated reference_<ds>.md AND the dataset JSON's
    description. Phase B is left with only the official framework docs +
    generic code-generation rules.
    """
    cls = type(adapter).__name__
    if cls == "PZAdapter":
        from method.naive_baseline import _NAIVE_SYSTEM, _load_pz_official_doc
        text = _NAIVE_SYSTEM.format(
            pz_doc=_load_pz_official_doc(),
            dataset_desc="",
        )
    elif cls == "LotusAdapter":
        from method.lotus_naive_baseline import _NAIVE_SYSTEM, _load_lotus_official_doc
        text = _NAIVE_SYSTEM.format(
            lotus_doc=_load_lotus_official_doc(),
            dataset_desc="",
        )
    elif cls == "NirvanaAdapter":
        from method.nirvana_naive_baseline import _NAIVE_SYSTEM, _load_nirvana_official_doc
        text = _NAIVE_SYSTEM.format(
            nirvana_doc=_load_nirvana_official_doc(),
            dataset_desc="",
        )
    else:
        raise ValueError(
            f"Cannot resolve Naive system prompt for adapter {cls!r}"
        )

    # Drop the now-empty "## Dataset Description\n\n\n## Rules" segment so the
    # prompt reads cleanly. Lookahead anchors on the next section heading so
    # only the empty Dataset Description block is removed.
    text = re.sub(r"## Dataset Description\n+(?=## )", "", text)
    return text


_PHASE_B_SYSTEM_TEMPLATE = """\
You are a code generator for a data pipeline framework.
Given an action plan and runtime schema, generate Python code that builds a dataflow.

{reference_doc}

GENERAL RULES:
- Output ONLY Python code. No markdown fences, no explanations.
- The last line must assign the final dataset to `result_ds`.
- `result_ds` must produce a column named "answer".
- Do NOT create fake/placeholder data. Always use the provided variables.
- Filter prompts: translate EXACTLY from the Action Plan. Do NOT improvise or
  substitute the filter condition with other variables.
"""


def generate_code(
    action_plan: list,
    resolved_context: dict,
    question: str,
    model: str = "gpt-5-mini",
    reference_doc: str = "",
    query_analysis: dict = None,
    system_prompt_override: str = None,
) -> str:
    """Phase B: Generate executable backend code from ActionPlan + reference doc.

    Ablation knobs:
        query_analysis: when ``action_plan`` is None but Linker output exists
            (Cell B: no logic plan, with linker), pass it here and it will be
            rendered as Block 1 of the user message instead of the ActionPlan.
        system_prompt_override: if set, used verbatim as Phase B system prompt,
            bypassing ``reference_doc`` (Cell D: no auto-generated reference).
    """
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    if system_prompt_override is not None:
        system = system_prompt_override
    else:
        system = _PHASE_B_SYSTEM_TEMPLATE.format(reference_doc=reference_doc)

    # Build user message with up to 3 blocks
    user_parts = []

    # Block 1: ActionPlan, OR Query Analysis fallback, OR omitted entirely
    if action_plan:
        user_parts.append("## Action Plan")
        for i, a in enumerate(action_plan):
            action = a.get("action", "?")
            if action == "join":
                user_parts.append(
                    f"Step {i}: {action} {a.get('left','?')} + {a.get('right','?')} — \"{a.get('prompt','')}\""
                )
            else:
                source = a.get("source", "")
                source_str = f" {source}" if source else ""
                user_parts.append(
                    f"Step {i}: {action}{source_str} — \"{a.get('prompt','')}\""
                )
    elif query_analysis:
        # Cell B ablation: no Phase A, but Linker output is available.
        # Render entity groundings + verified bridges + implicit subjects as
        # soft guidance for Phase B.
        user_parts.append("## Query Analysis (no explicit plan; use as guidance)")
        qe = query_analysis.get("question_entities", {})
        if qe:
            user_parts.append("Entity groundings:")
            for entity, info in qe.items():
                grounding = info.get("grounding", "?")
                detail = info.get("detail", "")
                user_parts.append(f"  {entity!r}: {grounding} — {detail}")
        be = query_analysis.get("bridge_entities", {})
        if be:
            verified = {e: i for e, i in be.items() if i.get("found")}
            if verified:
                user_parts.append("Verified bridge entities (use in cross-source filters):")
                for entity, info in verified.items():
                    doc_ids = info.get("doc_ids", [])
                    user_parts.append(
                        f"  {entity!r}: from {info.get('from_source','?')} "
                        f"({info.get('from_detail','')}) → text docs {doc_ids}"
                    )
        impl = query_analysis.get("implicit_subjects", [])
        if impl:
            user_parts.append(
                f"Implicit table subjects (in title, NOT in cells): {impl}"
                "\n  → Do NOT use these in any filter condition."
            )
    # else: Cell C ablation — no plan, no linker — Block 1 omitted entirely

    # Block 2: Runtime Schema
    user_parts.append("\n## Runtime Schema")
    user_parts.append(f"question = {question!r}")

    if resolved_context.get("table_rows"):
        rows = resolved_context["table_rows"]
        cols = [k for k in rows[0].keys() if k not in ("question", "row_index")]
        user_parts.append(f"table_rows: {len(rows)} rows, columns: {cols}")
        user_parts.append(f"  (each row also has 'question' and 'row_index' fields)")
    else:
        user_parts.append("table_rows: empty (not available)")

    if resolved_context.get("text_docs"):
        docs = resolved_context["text_docs"]
        fields = list(docs[0].keys())
        user_parts.append(f"text_docs: {len(docs)} documents, fields: {fields}")
    else:
        user_parts.append("text_docs: empty (not available)")

    if resolved_context.get("image_docs"):
        docs = resolved_context["image_docs"]
        fields = list(docs[0].keys())
        has_files = any(d.get("image_content_b64") for d in docs)
        user_parts.append(
            f"image_docs: {len(docs)} images, fields: {fields}, has_files={has_files}"
        )
    else:
        user_parts.append("image_docs: empty (not available)")

    # implicit_subjects is handled by Query Parser (Phase A) and runtime
    # auto-stripping. Phase B does not need to know about them.

    # Block 3: Output format reminder
    user_parts.append("\n## Output")
    user_parts.append(
        "Generate Python code. The final variable must be `result_ds` with an 'answer' column."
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

    print(f"  [Phase B] Generated {len(code)} chars of code, {tokens} tokens")
    # Log the generated code
    for line in code.split("\n"):
        print(f"    | {line}")

    return code


# ==============================================================================
# Entry Point: build_compiled_dataflow
# ==============================================================================


def build_compiled_dataflow(
    question: str,
    resolved_context: dict,
    adapter: BackendAdapter,
    implicit_subjects: list = None,
    entity_matches: dict = None,
    model: str = "gpt-5-mini",
    use_query_parser: bool = False,
    query_analysis: dict = None,
    use_logic_plan: bool = True,
    use_reference_doc: bool = True,
    phase_timings: dict | None = None,
):
    """
    Build a dataflow using the two-phase compiled approach.

    Phase A: LLM generates backend-agnostic ActionPlan
    Phase B: LLM generates executable code from ActionPlan + backend reference
    Execution: exec() the code within the adapter-provided namespace

    Args:
        use_query_parser: ② Linker. If True, run query_parse + verify_bridges
            before Phase A. Replaces rule-based entity_matches/implicit_subjects.
        query_analysis: Pre-computed Linker output. If provided, the internal
            Linker calls are skipped — useful for isolating Linker cost.
        use_logic_plan: ③ Phase A. If False, skip generate_action_plan. When
            Linker output exists, it is routed directly to Phase B as guidance
            (Cell B). When Linker is also off, Phase B receives only schema
            (Cell C).
        use_reference_doc: ① Phase B reference. If False, replace the auto-
            generated reference_<dataset>.md with the corresponding Naive
            baseline's official-docs system prompt (Cell D).

    Returns a backend-specific dataset object ready for execution.
    """
    import time as _time

    # ② Linker — Query Parser OR legacy entity_matches/implicit_subjects, never both
    qa = None
    if use_query_parser:
        if query_analysis is None:
            _t0 = _time.perf_counter()
            qa = query_parse(question, resolved_context, model=model)
            if phase_timings is not None:
                phase_timings["entity_grounding"] = _time.perf_counter() - _t0

            # Bridge verification: check which bridges actually exist in text
            # Only fires when bridges were discovered AND text data is available.
            # Skips when no bridges (TableQ/TextQ) → zero overhead for those types.
            if qa.get("bridge_entities") and resolved_context.get("text_docs"):
                _t0 = _time.perf_counter()
                qa["bridge_entities"] = verify_bridges(
                    qa["bridge_entities"],
                    resolved_context.get("text_docs", []),
                    question,
                    model=model,
                )
                if phase_timings is not None:
                    phase_timings["bridge_verify"] = _time.perf_counter() - _t0
            else:
                if phase_timings is not None:
                    phase_timings["bridge_verify"] = 0.0
        else:
            qa = query_analysis

    # ③ Phase A — Logic Plan
    action_plan = None
    if use_logic_plan:
        _t0 = _time.perf_counter()
        if qa is not None:
            action_plan = generate_action_plan(
                question,
                resolved_context,
                query_analysis=qa,
                model=model,
                planning_hints=adapter.get_planning_hints(),
            )
        else:
            action_plan = generate_action_plan(
                question,
                resolved_context,
                implicit_subjects=implicit_subjects,
                entity_matches=entity_matches,
                model=model,
                planning_hints=adapter.get_planning_hints(),
            )
        if phase_timings is not None:
            phase_timings["phase_b"] = _time.perf_counter() - _t0

    # ① Phase B — Code generation (reference doc OR Naive system prompt)
    if use_reference_doc:
        ref_doc = adapter.get_reference_doc()
        sys_override = None
    else:
        ref_doc = ""
        sys_override = _resolve_naive_system_prompt(adapter)

    _t0 = _time.perf_counter()
    code = generate_code(
        action_plan,
        resolved_context,
        question,
        model=model,
        reference_doc=ref_doc,
        # Route Linker output to Phase B only when Phase A is skipped (Cell B)
        query_analysis=qa if action_plan is None else None,
        system_prompt_override=sys_override,
    )
    if phase_timings is not None:
        phase_timings["phase_c"] = _time.perf_counter() - _t0

    # Execution: adapter provides namespace and patches
    # Note: implicit_subjects not passed — Query Parser handles this at Phase A level
    namespace = adapter.build_namespace(
        resolved_context,
        question,
    )

    with adapter.pipeline_exec_context():
        try:
            exec(code, namespace)
        except Exception as e:
            import traceback as _tb

            print(f"  [Phase B exec ERROR] {type(e).__name__}: {e}")
            for i, line in enumerate(code.split("\n"), 1):
                print(f"    {i:3d} | {line}")
            _tb.print_exc()
            raise

    result_ds = namespace.get("result_ds")
    if result_ds is None:
        raise ValueError("Generated code did not assign to result_ds")

    print(f"  [Compiled] Dataflow built successfully")
    return result_ds
