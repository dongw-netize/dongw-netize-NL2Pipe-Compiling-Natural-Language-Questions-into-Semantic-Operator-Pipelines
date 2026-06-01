Layer 1: API Signatures
- dataset.sem_filter(filter: str, depends_on: str | list[str] | None = None) -> Dataset
  - filter: Natural-language predicate string describing which rows to keep (e.g. "Rows that answer the question").
  - depends_on: Field name or list of field names from the dataset that should be supplied to the LLM prompt. If omitted, all fields may be included in the prompt.

- dataset.sem_join(other: Dataset, condition: str, depends_on: str | list[str] | None = None) -> Dataset
  - other: The right-hand Dataset to join with (pz.Dataset instance).
  - condition: Natural-language description of the join condition (how to match/align records across datasets).
  - depends_on: Field name or list of field names used from left and right datasets in the join prompt. Use _compute_join_depends(left_cols, right_cols) to compute this correctly when joining datasets with overlapping names.

- dataset.sem_agg(col: dict, agg: str, depends_on: str | list[str] | None = None) -> Dataset
  - col: Dict describing the aggregate output column. Example: { "name": "answer", "type": str, "desc": "Final answer" }.
  - agg: Natural-language aggregation instruction (what to compute across the dataset). Always append AGG_ANSWER_INSTRUCTION when producing a final, user-facing answer.
  - depends_on: Field name or list of field names that should be provided to the LLM prompt for the aggregation.

Layer 2: Golden Pipeline Examples

TextQ — extractive question answered from text passages
```python
# Runtime vars available: pz, text_docs, question, _inject_schema, AGG_ANSWER_INSTRUCTION
# This example uses the text passages only to produce a single concise answer.

# Create a MemoryDataset from the provided text passages and register schema
text_ds = pz.MemoryDataset(id="tatqa-text", vals=text_docs)
_inject_schema(text_ds, ["doc_id", "text_content", "question"], prefix="Text: ")

# Use semantic aggregation to extract a concise answer from the text passages.
# We present only the `text_content` field to the model (depends_on).
agg_col = { "name": "answer", "type": str, "desc": "Concise answer extracted from text passages" }
agg_instr = f"Extract a concise answer to the question: {question}. Use only the provided text passages." + AGG_ANSWER_INSTRUCTION

text_ds = text_ds.sem_agg(col=agg_col, agg=agg_instr, depends_on="text_content")

# Run and show result
output = text_ds.run(max_quality=True)
print(output.to_df())
```

TableQ — answerable using table row(s) only (dynamic table schema)
```python
# Runtime vars available: pz, table_rows, question, _inject_schema, AGG_ANSWER_INSTRUCTION
# NOTE: table schema is DYNAMIC. We do not hardcode any column names other than the guaranteed 'question' and 'row_index'.

# Create dataset and infer its dynamic field names from the first row
table_ds = pz.MemoryDataset(id="tatqa-table", vals=table_rows)
# collect all column names present in the provided rows (safe at runtime)
all_table_fields = list(table_rows[0].keys()) if len(table_rows) > 0 else ["question", "row_index"]
_inject_schema(table_ds, all_table_fields, prefix="Table: ")

# Optionally filter to rows relevant to the current question (we reference the guaranteed 'question' field)
table_ds = table_ds.sem_filter(filter=f"Keep rows that are relevant to the question: {question}", depends_on="question")

# Aggregate to compute the final answer from the table rows.
agg_col = { "name": "answer", "type": str, "desc": "Answer computed from the table rows" }
agg_instr = (
    f"Compute the answer to the question: {question}. Use the provided table rows (column names vary per example; do not assume any fixed column names). "
    "If a specific cell answers the question, return that value; if the answer requires simple aggregation across rows, compute it." 
    + AGG_ANSWER_INSTRUCTION
)
# Provide all table fields to the aggregator so the LLM sees the full row context
table_ds = table_ds.sem_agg(col=agg_col, agg=agg_instr, depends_on=all_table_fields)

# Run and show result
output = table_ds.run(max_quality=True)
print(output.to_df())
```

Compose(TextQ,TableQ) — compositional question requiring both table rows and text passages
```python
# Runtime vars available: pz, table_rows, text_docs, question, _inject_schema, _compute_join_depends, AGG_ANSWER_INSTRUCTION
# This example joins text passages and table rows (both tied by the same question)
# then computes a single final answer that uses evidence from both sources.

# Create MemoryDatasets for text and table
text_ds = pz.MemoryDataset(id="tatqa-text-for-join", vals=text_docs)
_inject_schema(text_ds, ["doc_id", "text_content", "question"], prefix="Text: ")
text_fields = ["doc_id", "text_content", "question"]

table_ds = pz.MemoryDataset(id="tatqa-table-for-join", vals=table_rows)
table_fields = list(table_rows[0].keys()) if len(table_rows) > 0 else ["question", "row_index"]
_inject_schema(table_ds, table_fields, prefix="Table: ")

# Compute depends_on for the join (handles overlapping names & right-side suffixing)
join_depends = _compute_join_depends(text_fields, table_fields)

# sem_join: attach text passages that clarify/qualify the table row for the same question
# Condition describes how to align records; depends_on computed above
joined = text_ds.sem_join(table_ds, condition="The text passage clarifies or supplies context for the table row for the same question.", depends_on=join_depends)

# After joining, compute a single final answer that uses both joined text and table evidence.
agg_col = { "name": "final_answer", "type": str, "desc": "Answer derived from combining table and text evidence" }
agg_instr = (
    f"Combine evidence from the joined text passages and table rows to answer the question: {question}. "
    "Use the text passages to interpret or disambiguate table values when needed, and use table cells for exact numeric or cell-based answers. "
    + AGG_ANSWER_INSTRUCTION
)
# Use the same depends list so the aggregator receives both left/right fields in the prompt
joined = joined.sem_agg(col=agg_col, agg=agg_instr, depends_on=join_depends)

# Run and show result
output = joined.run(max_quality=True)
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