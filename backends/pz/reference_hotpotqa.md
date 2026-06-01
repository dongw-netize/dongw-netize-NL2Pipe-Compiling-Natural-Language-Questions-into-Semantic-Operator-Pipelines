Layer 1 — API Signatures (Palimpzest)
- dataset.sem_filter(filter: str, depends_on: str | list[str] | None = None) -> Dataset
  - filter: Natural-language predicate describing which rows to keep (presented to the LLM).
  - depends_on: Field name or list of field names from the input dataset that should be included in the LLM prompt (optional).

- dataset.sem_join(other: Dataset, condition: str, depends_on: str | list[str] | None = None) -> Dataset
  - other: The right-side Dataset to join with this dataset.
  - condition: Natural-language description of when rows from the two datasets should be joined (presented to the LLM).
  - depends_on: Field name or list of field names from both datasets to include in the LLM prompt; use suffixed names (e.g., "text_content_right") for right-side fields when needed (optional).

- dataset.sem_agg(col: dict, agg: str, depends_on: str | list[str] | None = None) -> Dataset
  - col: Dictionary describing the aggregate output column; must include keys "name", "type", and "desc" (e.g., { "name": "answer", "type": str, "desc": "Final short answer" }).
  - agg: Natural-language aggregation instruction (what to output given the dataset).
  - depends_on: Field name or list of field names to include in the LLM prompt for the aggregation (optional).

Layer 2 — Golden Pipeline Examples

Bridge question (multi-hop) — find intermediate fact in one passage and use another passage to answer
```python
# Bridge example (multi-hop)
# Runtime variables available: pz, text_docs, question, AGG_ANSWER_INSTRUCTION, _inject_schema, _compute_join_depends

# 1) Create two MemoryDatasets from the same set of context passages (we will join them to perform multi-hop reasoning)
left_ds = pz.MemoryDataset(id="hotpot-left", vals=text_docs)
right_ds = pz.MemoryDataset(id="hotpot-right", vals=text_docs)

# 2) Inject explicit schema so semantic operators present the correct fields to generators
_inject_schema(left_ds, ["doc_id", "text_content", "question"], prefix="Text: ")
_inject_schema(right_ds, ["doc_id", "text_content", "question"], prefix="Text: ")

# 3) Compute depends_on for joining (handles _right suffixes automatically)
depends = _compute_join_depends(
    left_cols=["doc_id", "text_content", "question"],
    right_cols=["doc_id", "text_content", "question"],
)

# 4) sem_join: pair passages where one passage provides an intermediate fact and the other passage uses it to answer the question.
#    We include the question in the prompt implicitly via depends.
joined = left_ds.sem_join(
    other=right_ds,
    condition=f"Use the left passage to find any intermediate entity or fact needed to answer the question: '{question}'. Then use the right passage to produce the final answer to the question.",
    depends_on=depends,
)

# 5) sem_agg: produce a single concise final answer by combining evidence from the joined passage pairs.
agg_col = {"name": "answer", "type": str, "desc": "Final short answer to the question"}
joined = joined.sem_agg(
    col=agg_col,
    agg=f"Answer the question '{question}' by combining evidence from the paired passages. Provide a concise final answer.{AGG_ANSWER_INSTRUCTION}",
    depends_on=depends,
)

# 6) Run the pipeline and show results
output = joined.run(max_quality=True)
print(output.to_df())
```

Comparison question — compare a property of two entities mentioned in the question across passages
```python
# Comparison example
# Runtime variables available: pz, text_docs, question, AGG_ANSWER_INSTRUCTION, _inject_schema, _compute_join_depends

# 1) Create two MemoryDatasets (left/right) so we can target passages for each entity separately
ds_a = pz.MemoryDataset(id="hotpot-A", vals=text_docs)
ds_b = pz.MemoryDataset(id="hotpot-B", vals=text_docs)

# 2) Inject schema for both datasets
_inject_schema(ds_a, ["doc_id", "text_content", "question"], prefix="Text: ")
_inject_schema(ds_b, ["doc_id", "text_content", "question"], prefix="Text: ")

# 3) Use semantic filters to surface passages likely about the two entities referenced in the question.
#    We ask the LLM to pick passages that mention the "first" and "second" entity mentioned in the question.
ds_a = ds_a.sem_filter(
    filter=f"This passage contains information about the first entity mentioned in the question: '{question}'",
    depends_on="text_content",
)
ds_b = ds_b.sem_filter(
    filter=f"This passage contains information about the second entity mentioned in the question: '{question}'",
    depends_on="text_content",
)

# 4) Compute depends_on for the join (includes suffixed right-side field names)
depends = _compute_join_depends(
    left_cols=["doc_id", "text_content", "question"],
    right_cols=["doc_id", "text_content", "question"],
)

# 5) sem_join: pair the selected passage for entity A with the selected passage for entity B so the LLM can compare properties
paired = ds_a.sem_join(
    other=ds_b,
    condition=f"The left passage contains facts about the first entity in the question and the right passage contains facts about the second entity. Compare the property asked about in the question and produce the comparison result.",
    depends_on=depends,
)

# 6) sem_agg: compute a final concise comparative answer (e.g., which entity has the specified property or the relative comparison).
agg_col = {"name": "comparison_result", "type": str, "desc": "Concise comparative answer (which entity has X, or how they compare)"}
paired = paired.sem_agg(
    col=agg_col,
    agg=f"Compare the two entities referenced in the question '{question}' using evidence from the paired passages. Output a short statement describing which entity satisfies the property or how they compare.{AGG_ANSWER_INSTRUCTION}",
    depends_on=depends,
)

# 7) Run and print
output = paired.run(max_quality=True)
print(output.to_df())
```

## Runtime Namespace

Available variables in the execution namespace:
`pz`, `table_rows`, `text_docs`, `image_docs`, `question`,
`_inject_schema`, `_compute_join_depends`, `AGG_ANSWER_INSTRUCTION`

Variable formats (use these directly, do NOT create your own data):
- `table_rows`: `list[dict]` — each dict has column names as keys, already includes "question" field
- `text_docs`: `list[dict]` — fields matching dataset config, plus "question"
- `image_docs`: `list[dict]` — fields matching dataset config, plus "question".
  If the dataset includes base64-encoded image data, use `MemoryDataset` + `_inject_schema`
  (NOT `ImageFileDataset`). `_inject_schema` auto-marks base64 fields as `ImageBase64` type.

Helper functions:
- `_inject_schema(ds, field_names, prefix="")`: Adds explicit PZ schema to MemoryDataset.
  Must be called after creating any MemoryDataset. Do NOT pass `schema=` to the constructor.
  Use source-specific prefix: `prefix="Table: "`, `prefix="Text: "`, or `prefix="Image: "`.
- `_compute_join_depends(left_cols, right_cols)`: Computes correct `depends_on` for `sem_join`.
  Pass ALL column names from each dataset. Handles `_right` suffix for overlapping names.
- `AGG_ANSWER_INSTRUCTION`: Standard suffix for `sem_agg` prompts. Always append to every `sem_agg` call.

Do NOT import anything. Use f-strings with `question` and `AGG_ANSWER_INSTRUCTION` directly.