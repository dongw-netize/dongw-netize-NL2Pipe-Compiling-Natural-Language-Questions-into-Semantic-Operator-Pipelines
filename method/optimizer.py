import os, re, json
from typing import Any, Dict, List, Union, Optional


def _normalize_raw_plan(plan: Union[str, List[Dict]]) -> List[Dict]:
    """Parse planner output into a list of step dicts."""
    if isinstance(plan, list):
        return plan
    s = (plan or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE)
    try:
        data = json.loads(s)
        if isinstance(data, list):
            return data
    except Exception:
        pass
    m = re.search(r"\[.*\]", s, flags=re.DOTALL)
    if m:
        data = json.loads(m.group(0))
        if isinstance(data, list):
            return data
    raise ValueError("Unable to parse JSON steps from Planner output")


def _validate_refined(d: Dict, allowed_agents):
    if (
        not isinstance(d, dict)
        or "agents" not in d
        or not isinstance(d["agents"], list)
    ):
        raise ValueError("Refined plan must include 'agents' array")
    names = {a.get("name") for a in d["agents"] if isinstance(a, dict)}
    bad = [n for n in names if n not in set(allowed_agents)]
    if bad:
        raise ValueError(f"Unknown agent names: {bad}")


def decompose_with_openai(
    plan: Union[str, List[Dict]],
    *,
    question: Optional[str] = None,
    allowed_agents: List[str] = None,
    model: str = "gpt-5-mini",
    temperature: float = 0.2,
    total_max_steps: int = 20,
    max_steps_per_agent: int = 6,
    modalities: List[str] = None,
    question_type: str = "",
    table_columns: List[str] = None,
    text_doc_count: int = 0,
    image_doc_titles: List[str] = None,
    entity_matches: Dict[str, List[str]] = None,
    implicit_subjects: List[str] = None,
) -> tuple:
    """Refine a raw plan into per-agent steps using LLM."""
    steps = _normalize_raw_plan(plan)
    allowed_agents = allowed_agents or [
        "Planner",
        "Researcher",
        "Analyst",
        "Critic",
        "Synthesizer",
    ]
    modalities = modalities or ["table"]

    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    modal_ctx = (
        f"\n--- MULTIMODAL QA CONTEXT ---\n"
        f"Available data sources: {modalities}\n\n"
        f"Step guidance:\n"
        f"- Researcher: EXTRACT relevant facts from each data source. "
        f"Identify which table rows, text passages, or images are relevant.\n"
        f"- Analyst: REASON across data sources. "
        f"Chain information: e.g., find entity in table → look up in text/image.\n"
        f"- Critic: VALIDATE reasoning.\n"
        f"- Synthesizer: extract final answer string.\n"
        f"--- END CONTEXT ---\n"
    )

    system = (
        "You are a planning engineer for a multi-agent QA pipeline.\n"
        f"Agents: {', '.join(allowed_agents)}.\n"
        f"{modal_ctx}"
        "Refine the high-level plan into per-agent steps.\n"
        "\n"
        "ADDITIONALLY, produce a 'pz_directives' object to guide the semantic data pipeline.\n"
        "The pipeline uses these operators on the raw data:\n"
        "  - sem_filter: keeps relevant records (table rows / text passages / images)\n"
        "  - sem_map: extracts or transforms fields from each record (1-to-1)\n"
        "  - sem_join: semantically matches records across two datasets\n"
        "  - sem_agg: aggregates filtered/joined records into a final answer\n"
        "\n"
        "pz_directives fields (ALWAYS provide all that apply):\n"
        "  text_filter_hint: Specific criterion for filtering TEXT passages.\n"
        "    e.g. 'Keep text passages about The Bad News Bears movie'\n"
        "  filter_hint: Specific criterion for filtering TABLE rows or IMAGE records.\n"
        "    e.g. 'Keep rows where the Role column mentions Mr. Simms'\n"
        "  join_hint: How to match records across data sources.\n"
        "    e.g. 'Match table rows to text passages by the film title in the Title column'\n"
        "  agg_hint: Specific extraction or aggregation instruction tailored to this question.\n"
        "    Must describe WHAT to extract/compute, not generic 'provide the answer'.\n"
        "    e.g. 'Extract the release year from the matched text passage'\n"
        "  reasoning_strategy: one of 'lookup', 'chain', 'compare', 'count', 'list'\n"
        "\n"
        "ADDITIONALLY, produce a 'pz_pipeline' object describing a concrete sequence of\n"
        "Palimpzest semantic operators to answer the question.\n"
        "\n"
        "Available data sources:\n"
        + (
            "  - 'table': rows from a structured table (each row has column-name keys)\n"
            if "table" in modalities
            else ""
        )
        + (
            "  - 'text': text passages from documents (fields: doc_id, text_content, question)\n"
            + (
                f"    → {text_doc_count} text passages available\n"
                if text_doc_count
                else ""
            )
            if "text" in modalities
            else ""
        )
        + (
            "  - 'image': image records (fields: doc_id, title, url, image_content_b64, question)\n"
            + (f"    → IMAGE TITLES: {image_doc_titles}\n" if image_doc_titles else "")
            if "image" in modalities
            else ""
        )
        + "  - 'fallback': all context concatenated into one record (use as last resort)\n"
        "\n"
        "DATA SOURCE SELECTION RULES:\n"
        "  - If the question asks about visual appearance, colors, logos, or what something\n"
        "    looks like, you MUST use the 'image' data source (not 'text').\n"
        "  - If the answer can be found directly in a table column, prefer 'table' over 'text'.\n"
        "  - Only use 'text' when the needed information is NOT available in the table columns.\n"
        "\n"
        "CRITICAL DATASET RULES:\n"
        "  - dataset 'source' MUST be exactly one of: 'table', 'text', 'image', 'fallback'\n"
        "  - dataset 'id' is a short identifier you choose (e.g. 'table_ds', 'text_ds', 'image_ds')\n"
        "  - All step input/left/right MUST reference a dataset 'id' or a previous step's 'output'\n"
        "  - Do NOT use bare source names like 'text' or 'image' as references in steps\n"
        "\n"
        "Available operators:\n"
        "  - sem_filter: filter records by a natural language condition\n"
        "    Required fields: op, input, output, prompt\n"
        "  - sem_map: extract/transform fields from each record (1-to-1)\n"
        "    Required fields: op, input, output, prompt, new_cols\n"
        '    new_cols MUST be an array of objects: [{"name":"col_name","type":"str","desc":"description"}]\n'
        "  - sem_join: semantically join two datasets\n"
        "    Required fields: op, left, right, output, condition\n"
        "    left and right MUST be dataset ids (e.g. 'table_filtered', 'text_ds'), NOT empty strings\n"
        "  - sem_agg: aggregate all records into a single answer\n"
        "    Required fields: op, input, output, prompt, new_col\n"
        '    new_col MUST be: {"name":"answer","type":"str","desc":"Final answer"}\n'
        "\n"
        "Pipeline rules:\n"
        "  1. 'datasets' lists source datasets to create. 'steps' lists operators in execution order.\n"
        "  2. Each step's input/left/right MUST reference a dataset id or a previous step's output.\n"
        "  3. The LAST step MUST be sem_agg or sem_map that produces a column named 'answer'.\n"
        "  4. 'type' in new_cols/new_col must be one of: 'str', 'int', 'float'.\n"
        "  5. Only create datasets for data sources you actually need.\n"
        "  6. Use sem_join when you need to combine information from multiple data sources.\n"
        "  7. Use sem_map to extract intermediate entities before a join if needed.\n"
        "\n"
        "CRITICAL PZ FRAMEWORK CONSTRAINTS:\n"
        "  - NEVER place sem_filter or sem_map AFTER sem_join. The framework does not support this.\n"
        "    If you need to filter after joining, either:\n"
        "    (a) Do all filtering BEFORE the join, or\n"
        "    (b) Merge the filter condition into the join's 'condition' field, or\n"
        "    (c) Use sem_agg directly after the join (sem_agg IS allowed after join).\n"
        "  - In sem_map, new column names must NOT conflict with existing column names.\n"
        "    Avoid names like 'title', 'year', 'image_content_b64' that may already exist.\n"
        "    Use descriptive prefixed names like 'extracted_title', 'logo_color' instead.\n"
        "\n"
        "CRITICAL sem_filter RULES:\n"
        "  The purpose of sem_filter is to REDUCE NOISE, not to find exact answers.\n"
        "  - For TABLE: filter prompts CAN be specific (e.g. 'Keep rows where Role = X').\n"
        "    Table rows have structured columns, so precise filtering works well.\n"
        "  - For TEXT: filter prompts MUST use ONLY entity names as broad OR conditions.\n"
        "    Text passages are unstructured — narrow prompts filter out everything.\n"
        "    Extract the key entity names from the question and use them in an OR pattern.\n"
        "    GOOD: 'Keep text passages that mention Kentucky Derby OR Churchill Downs OR horse racing'\n"
        "    GOOD: 'Keep text passages that mention Mine That Bird OR A.P. Warrior'\n"
        "    GOOD: 'Keep text passages that mention Dodgers OR Yankees OR World Series'\n"
        "    BAD:  'Keep text passages that mention Mine That Bird winning at Churchill Downs' (too specific)\n"
        "    BAD:  'Keep text passages about the year X won race Y' (too specific, will miss relevant passages)\n"
        "    RULE: Use OR, never AND. List 2-4 entity names. Let sem_agg do the precise extraction.\n"
        "  - For IMAGE: filter prompts MUST be BROAD. Use general relevance criteria.\n"
        "    GOOD: 'Keep images related to <topic>'\n"
        "    BAD:  'Keep images showing <very specific detail>'\n"
        "  - The downstream sem_join and sem_agg will handle precise matching and extraction.\n"
        "    Do NOT try to do their job in sem_filter.\n"
        "\n"
        "EXAMPLE pz_pipeline (single source — filter then aggregate):\n"
        '{"datasets":[{"id":"table_ds","source":"table"}],"steps":['
        '{"op":"sem_filter","input":"table_ds","output":"table_filtered","prompt":"Keep rows where X = Y"},'
        '{"op":"sem_agg","input":"table_filtered","output":"answer_ds","prompt":"Extract the answer",'
        '"new_col":{"name":"answer","type":"str","desc":"Final answer"}}]}\n'
        "\n"
        "EXAMPLE pz_pipeline (two sources — filter, join, aggregate):\n"
        '{"datasets":[{"id":"table_ds","source":"table"},{"id":"text_ds","source":"text"}],"steps":['
        '{"op":"sem_filter","input":"table_ds","output":"table_filtered","prompt":"Keep relevant rows"},'
        '{"op":"sem_filter","input":"text_ds","output":"text_filtered","prompt":"Keep passages related to the topic"},'
        '{"op":"sem_join","left":"table_filtered","right":"text_filtered","output":"joined","condition":"Match by title"},'
        '{"op":"sem_agg","input":"joined","output":"answer_ds","prompt":"Extract the answer",'
        '"new_col":{"name":"answer","type":"str","desc":"Final answer"}}]}\n'
        "\n"
        "EXAMPLE pz_pipeline (with sem_map to extract entities):\n"
        '{"datasets":[{"id":"table_ds","source":"table"},{"id":"image_ds","source":"image"}],"steps":['
        '{"op":"sem_filter","input":"table_ds","output":"table_filtered","prompt":"Keep relevant rows"},'
        '{"op":"sem_map","input":"table_filtered","output":"table_mapped","prompt":"Extract the movie title",'
        '"new_cols":[{"name":"movie_title","type":"str","desc":"The movie title"}]},'
        '{"op":"sem_join","left":"table_mapped","right":"image_ds","output":"joined","condition":"Match by movie title"},'
        '{"op":"sem_agg","input":"joined","output":"answer_ds","prompt":"Describe what is shown",'
        '"new_col":{"name":"answer","type":"str","desc":"Final answer"}}]}\n'
        "\n"
        + (
            f"*** FINAL REMINDER — TABLE SCHEMA & ENTITY MATCHES ***\n"
            f"The table has EXACTLY these columns: {table_columns}\n"
            f"You MUST use ONLY these exact column names in ALL filter prompts.\n"
            f"Do NOT invent, guess, or use column names that are not in the above list.\n"
            + (
                "\nENTITY MATCHES (found by searching actual table data):\n"
                + "\n".join(
                    f"  \"{vals[0]}\" → found in column '{col}'"
                    + (f"  (also: {vals[1:]})" if len(vals) > 1 else "")
                    for col, vals in entity_matches.items()
                )
                + "\n"
                if entity_matches
                else ""
            )
            + (
                "\nIMPLICIT TABLE SUBJECTS (confirmed via Wikipedia page title):\n"
                "  " + ", ".join(f'"{s}"' for s in implicit_subjects) + "\n"
                "  → These are the TABLE SUBJECT (the person/thing the table is about).\n"
                "  → They do NOT appear in any cell value. Do NOT use them in sem_filter conditions.\n"
                "  → Instead, inject as context in sem_agg: 'This table is about {subject}.'\n"
                if implicit_subjects
                else ""
            )
            + "\nFILTER PROMPT RULES:\n"
            "  - Use ENTITY MATCHES above to write TABLE filter conditions.\n"
            '    e.g. if "Bob Whitewood" → column \'role\', write: "Keep rows where role mentions Bob Whitewood"\n'
            "  - Do NOT filter on IMPLICIT TABLE SUBJECTS — they are not in any cell.\n"
            "  - If no entities matched, use a broad filter based on the question topic.\n"
            f"***\n\n"
            if table_columns
            else ""
        )
        + "*** TEXT FILTER REMINDER ***\n"
        "For TEXT sem_filter: use ONLY entity names joined by OR. Never use AND or complex conditions.\n"
        "Example: 'Keep text passages that mention EntityA OR EntityB OR EntityC'\n"
        "***\n\n"
        "Output ONLY strict JSON. No markdown."
    )

    user = ""
    if question:
        user += f"Question: {question}\n\n"
    user += (
        f"Plan: {json.dumps(steps, ensure_ascii=False)}\n\n"
        f"Agents: {allowed_agents}\n"
        f"Max steps/agent: {max_steps_per_agent}, total: {total_max_steps}\n\n"
        "Roles:\n"
        "  Planner: refine question, identify what data sources are needed.\n"
        "  Researcher: EXTRACT facts from the available data sources.\n"
        "  Analyst: REASON across data sources, chain information.\n"
        "  Critic: validate reasoning.\n"
        "  Synthesizer: output ONLY the final answer.\n\n"
        'Return: {"agents":[{"name":"...","steps":[{"title":"...","action":"..."}]}],"notes":"...",'
        '"pz_directives":{"filter_hint":"...","join_hint":"...","agg_hint":"...","reasoning_strategy":"lookup|chain|compare|count|list"},'
        '"pz_pipeline":{"datasets":[{"id":"table_ds","source":"table"}],"steps":[{"op":"sem_filter","input":"table_ds","output":"table_filtered","prompt":"..."},{"op":"sem_agg","input":"table_filtered","output":"answer_ds","prompt":"..."}]}}'
    )

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    gen_kwargs = {
        "model": model,
        "messages": messages,
        "response_format": {"type": "json_object"},
    }
    if "gpt-5" not in model:
        gen_kwargs["temperature"] = temperature
    resp = client.chat.completions.create(**gen_kwargs)
    out = resp.choices[0].message.content.strip()
    if out.startswith("```"):
        out = re.sub(r"^```(?:json)?\s*|\s*```$", "", out, flags=re.IGNORECASE)

    refined = json.loads(out)
    _validate_refined(refined, allowed_agents)
    usage = getattr(resp, "usage", None)
    tokens = int(getattr(usage, "total_tokens", 0) or 0) if usage else 0
    return refined, tokens
