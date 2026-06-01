Layer 1: API Signatures
- dataset.sem_filter(filter: str, depends_on: str | list[str] | None = None) -> Dataset
  - filter: Natural-language predicate string describing which rows to keep (e.g., "The passage answers the question").
  - depends_on: Field name or list of field names from the input dataset that should be provided to the LLM prompt. If omitted, a default context is used.

- dataset.sem_join(other: Dataset, condition: str, depends_on: str | list[str] | None = None) -> Dataset
  - other: The right-hand Dataset to join with this dataset.
  - condition: Natural-language description of the join condition (e.g., "The description matches the image").
  - depends_on: Field name or list of field names to include from both sides in the LLM prompt. When fields overlap, right-side fields in depends_on must use the _right suffix.

- dataset.sem_agg(col: dict, agg: str, depends_on: str | list[str] | None = None) -> Dataset
  - col: Dictionary describing the aggregate output column. Must include keys "name", "type", and "desc" (e.g., { "name": "answer", "type": str, "desc": "Short answer" }).
  - agg: Natural-language aggregation / extraction instruction for the LLM. For ManyModalQA examples, always append AGG_ANSWER_INSTRUCTION to this string.
  - depends_on: Field name or list of field names to include in the LLM prompt for aggregation (e.g., ["text_content"] or ["image_content_b64", "title"]).

Layer 2: Golden Pipeline Examples

TextQ — use the passage (text_docs) to answer the question
```python
# Assumes runtime variables: pz, text_docs, question, _inject_schema, AGG_ANSWER_INSTRUCTION
# Create a MemoryDataset from the resolver-provided text passages (fields: doc_id, text_content, question)
ds_text = pz.MemoryDataset(id="manymodal-text", vals=text_docs)
# Attach an explicit schema so sem_* ops treat text_content as text
_inject_schema(ds_text, ["doc_id", "text_content", "question"], prefix="Text: ")

# Aggregate (single-row output) to produce the final answer for the question.
# Append AGG_ANSWER_INSTRUCTION as required for sem_agg prompts.
ds_text = ds_text.sem_agg(
    col={ "name": "answer", "type": str, "desc": "Short answer to the question using the passage" },
    agg=f"Use the passage to answer the question: \"{question}\". {AGG_ANSWER_INSTRUCTION}",
    depends_on=["text_content", "question"],
)

output = ds_text.run(max_quality=True)
print(output.to_df())
```

ImageQ — inspect the image (image_docs) to answer the question
```python
# Assumes runtime variables: pz, image_docs, question, _inject_schema, AGG_ANSWER_INSTRUCTION
# Create a MemoryDataset for images (fields: doc_id, title, url, image_content_b64, question)
ds_image = pz.MemoryDataset(id="manymodal-image", vals=image_docs)
# Mark the base64 image field explicitly so PZ treats it as ImageBase64
_inject_schema(ds_image, ["doc_id", "title", "url", "image_content_b64", "question"], prefix="Image: ")

# Use a semantic aggregate to produce a single final answer for the image-question.
# Include image_content_b64 and title in depends_on so the LLM can use visual + textual metadata.
ds_image = ds_image.sem_agg(
    col={ "name": "answer", "type": str, "desc": "Short answer to the image question" },
    agg=f"Inspect the image and answer: \"{question}\". {AGG_ANSWER_INSTRUCTION}",
    depends_on=["image_content_b64", "title", "question"],
)

output = ds_image.run(max_quality=True)
print(output.to_df())
```

TableQ — operate on dynamic table rows (use the guaranteed {question} placeholder)
```python
# Assumes runtime variables: pz, table_rows, _inject_schema, AGG_ANSWER_INSTRUCTION
# table_rows is a list[dict] with dynamic column names but always contains "question".
ds_table = pz.MemoryDataset(id="manymodal-table", vals=table_rows)

# Build schema from the runtime keys (do NOT hardcode domain column names).
# This adapts to whatever columns the resolver returned for this query.
field_names = sorted({k for row in table_rows for k in row.keys()})
_inject_schema(ds_table, field_names, prefix="Table: ")

# Aggregate across the table rows to compute the answer.
# IMPORTANT: the table source is dynamic — reference the question placeholder as {question} in operator instructions.
ds_table = ds_table.sem_agg(
    col={ "name": "answer", "type": str, "desc": "Answer to the table-based question" },
    agg="Answer the question contained in the table rows under {question}. " + AGG_ANSWER_INSTRUCTION,
    # include all table columns (including the guaranteed "question") so the LLM sees the table context
    depends_on=field_names,
)

output = ds_table.run(max_quality=True)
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