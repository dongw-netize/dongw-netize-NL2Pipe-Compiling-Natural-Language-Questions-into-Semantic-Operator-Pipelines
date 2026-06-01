Layer 1 — API Signatures
- dataset.sem_filter(filter: str, depends_on: str | list[str] | None = None) -> Dataset
  - filter: Natural-language predicate describing which rows to keep (e.g., "Rows referring to the person asked about in {question}").
  - depends_on: Field name or list of field names from the input dataset to present to the LLM (optional). Use the dataset's field names (for tables the guaranteed field "question" is safe).

- dataset.sem_join(other: Dataset, condition: str, depends_on: str | list[str] | None = None) -> Dataset
  - other: The Dataset to join with (right-hand side).
  - condition: Natural-language join condition describing how left and right records should match (e.g., "The passage verifies the table row's entity for the question").
  - depends_on: Field name or list of field names from the merged input to present to the LLM (optional). When fields overlap, right-side fields are suffixed with _right — include suffixed names if you want right-side fields in depends_on.

- dataset.sem_agg(col: dict, agg: str, depends_on: str | list[str] | None = None) -> Dataset
  - col: Dict describing the aggregate column: { 'name': str, 'type': type, 'desc': str }.
  - agg: Natural-language aggregation instruction. For HybridQA pipelines always append AGG_ANSWER_INSTRUCTION to this string (use f-strings with question and AGG_ANSWER_INSTRUCTION).
  - depends_on: Field name(s) to present to the LLM for aggregation (optional).

Layer 2 — Golden Pipeline Examples

Example for Compose(TextQ,TableQ)
```python
# HybridQA Compose(TextQ,TableQ) example
# Available runtime variables: pz, table_rows, text_docs, question, _inject_schema, _compute_join_depends, AGG_ANSWER_INSTRUCTION

# 1) Create MemoryDatasets from resolver-provided lists
table_ds = pz.MemoryDataset(id="hybrid-table", vals=table_rows)
text_ds = pz.MemoryDataset(id="hybrid-text", vals=text_docs)

# 2) Inject explicit schemas so PZ knows field names / types for MemoryDataset
#    - For the dynamic table schema, compute field names at runtime from the first row (do NOT hardcode table column names)
table_field_names = list(table_rows[0].keys()) if len(table_rows) > 0 else ["question", "row_index"]
_inject_schema(table_ds, field_names=table_field_names, prefix="Table: ")

#    - Text docs have fixed schema: ['doc_id', 'question', 'text_content']
_inject_schema(text_ds, field_names=["doc_id", "question", "text_content"], prefix="Text: ")

# 3) Narrow table rows to candidates relevant to the question using sem_filter.
#    NOTE: do not reference dynamic column names; use the guaranteed {question} placeholder.
table_candidates = table_ds.sem_filter(
    "Keep rows that are most likely to contain the entity or value needed to answer: "
    f"{question}",
    depends_on="question",
)

# 4) Compute depends_on for sem_join between the table dataset and the text dataset
#    Pass ALL column names from each dataset (left_cols, right_cols).
left_cols = table_field_names
right_cols = ["doc_id", "question", "text_content"]
join_depends = _compute_join_depends(left_cols, right_cols)

# 5) Join table candidates with text passages that can verify or disambiguate table findings.
#    Keep the join condition generic — do not hardcode table column names.
joined = table_candidates.sem_join(
    text_ds,
    "The passage supports, verifies, or disambiguates the information in the table row with respect to the question.",
    depends_on=join_depends,
)

# 6) Aggregate / extract a single short answer from the joined records.
#    Always append AGG_ANSWER_INSTRUCTION to the aggregation instruction as required.
final = joined.sem_agg(
    col={ "name": "answer", "type": str, "desc": "The final short answer to the question" },
    agg=f"Produce the concise answer to the question: {question}. " + AGG_ANSWER_INSTRUCTION,
    depends_on=join_depends,
)

# 7) Run and inspect results
output = final.run(max_quality=True)
print(output.to_df(cols=["answer"]))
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