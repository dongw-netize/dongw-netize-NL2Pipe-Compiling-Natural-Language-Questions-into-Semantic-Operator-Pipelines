Layer 1: API Signatures
- dataset.sem_filter(filter: str, depends_on: str | list[str] | None = None) -> Dataset
  - filter: Natural-language predicate string describing which rows to keep.
  - depends_on: Field name or list of field names (from the dataset schema) that should be provided to the LLM prompt. If None, the operator may include all fields in the prompt.

- dataset.sem_join(other: Dataset, condition: str, depends_on: str | list[str] | None = None) -> Dataset
  - other: The Dataset to join with (right-side dataset).
  - condition: Natural-language description of the matching condition between left and right rows.
  - depends_on: Field name or list of field names (from both datasets' schemas) to include in LLM prompts. When fields overlap, right-side fields will be suffixed with _right; use _compute_join_depends(left_cols, right_cols) to compute correct depends_on.

- dataset.sem_agg(col: dict, agg: str, depends_on: str | list[str] | None = None) -> Dataset
  - col: Dict describing the aggregate column: { 'name': str, 'type': type, 'desc': str }.
  - agg: Natural-language aggregation instruction (what to compute over the dataset).
  - depends_on: Field name(s) to be presented to the LLM prompt when computing the aggregate. Always append AGG_ANSWER_INSTRUCTION to agg text per dataset helper guidance.

Layer 2: Golden Pipeline Examples

Compose(TextQ,TableQ)
```python
# Compose(TextQ,TableQ) - use both text passages and table rows to answer question.
# Runtime vars available: pz, table_rows, text_docs, image_docs, question, _inject_schema, _compute_join_depends, AGG_ANSWER_INSTRUCTION

# build MemoryDatasets and inject schemas
table_cols = list(table_rows[0].keys()) if len(table_rows) > 0 else []
table_ds = pz.MemoryDataset(id="mmqa-table", vals=table_rows)
# for dynamic table schema, pass discovered keys to _inject_schema
_inject_schema(table_ds, field_names=table_cols, prefix="Table: ")

text_cols = ["doc_id", "text_content", "question"]
text_ds = pz.MemoryDataset(id="mmqa-text", vals=text_docs)
_inject_schema(text_ds, field_names=text_cols, prefix="Text: ")

# compute a safe depends_on for the join (handles overlapping names and _right suffixes)
depends = _compute_join_depends(text_cols, table_cols)

# join text passages to table rows where the passage answers/matches the table row for this question
joined = text_ds.sem_join(
    other=table_ds,
    condition=f"The text passage answers the question and confirms a matching table row for: {question}",
    depends_on=depends,
)

# aggregate a single final concise answer drawing on both modalities
agg_col = {"name": "answer", "type": str, "desc": "Concise final answer drawn from text+table"}
joined = joined.sem_agg(
    col=agg_col,
    agg=f"Answer the question: {question}. Use the joined text passages and table rows to produce a concise factual answer. {AGG_ANSWER_INSTRUCTION}",
    depends_on=["text_content", "question"],
)

# run and show result
output = joined.run(max_quality=True)
print(output.to_df())
```

Compose(ImageQ,TableQ)
```python
# Compose(ImageQ,TableQ) - combine image evidence and table rows to answer.
# Runtime vars available: pz, table_rows, text_docs, image_docs, question, _inject_schema, _compute_join_depends, AGG_ANSWER_INSTRUCTION

# inject table dataset
table_cols = list(table_rows[0].keys()) if len(table_rows) > 0 else []
table_ds = pz.MemoryDataset(id="mmqa-table", vals=table_rows)
_inject_schema(table_ds, field_names=table_cols, prefix="Table: ")

# inject image dataset (image_content_b64 must be typed as ImageBase64 via _inject_schema)
image_cols = ["doc_id", "title", "url", "image_content_b64", "question"]
image_ds = pz.MemoryDataset(id="mmqa-image", vals=image_docs)
_inject_schema(image_ds, field_names=image_cols, prefix="Image: ")

# compute depends_on for join between image and table
depends = _compute_join_depends(image_cols, table_cols)

# sem_join images to table rows where the image visually supports a table row's entity for this question
joined = image_ds.sem_join(
    other=table_ds,
    condition=f"The image visually depicts the entity or fact referenced in the table rows for: {question}",
    depends_on=depends,
)

# aggregate one concise answer using both image and table evidence
agg_col = {"name": "answer", "type": str, "desc": "Final answer using image+table evidence"}
joined = joined.sem_agg(
    col=agg_col,
    agg=f"Using the image(s) and table rows, answer: {question}. Provide the short factual answer. {AGG_ANSWER_INSTRUCTION}",
    depends_on=["title", "question", "image_content_b64"],
)

output = joined.run(max_quality=True)
print(output.to_df())
```

TableQ
```python
# TableQ - answer using table rows only (dynamic columns)
# Runtime vars available: pz, table_rows, text_docs, image_docs, question, _inject_schema, _compute_join_depends, AGG_ANSWER_INSTRUCTION

# build table dataset and inject schema programmatically (dynamic columns)
table_cols = list(table_rows[0].keys()) if len(table_rows) > 0 else []
table_ds = pz.MemoryDataset(id="mmqa-table", vals=table_rows)
_inject_schema(table_ds, field_names=table_cols, prefix="Table: ")

# aggregate the table rows to compute the concise answer
agg_col = {"name": "answer", "type": str, "desc": "Answer derived from the table rows"}
table_ds = table_ds.sem_agg(
    col=agg_col,
    agg=f"Answer the question {question} by looking only at the provided table rows. Return the concise factual answer drawn from the table. {AGG_ANSWER_INSTRUCTION}",
    depends_on=["question"],  # safe placeholder for dynamic tables
)

output = table_ds.run(max_quality=True)
print(output.to_df())
```

ImageListQ
```python
# ImageListQ - inspect a list of images and select/compare/aggregate visual evidence
# Runtime vars available: pz, table_rows, text_docs, image_docs, question, _inject_schema, _compute_join_depends, AGG_ANSWER_INSTRUCTION

# create image dataset and inject schema (image_content_b64 -> ImageBase64)
image_cols = ["doc_id", "title", "url", "image_content_b64", "question"]
image_ds = pz.MemoryDataset(id="mmqa-image", vals=image_docs)
_inject_schema(image_ds, field_names=image_cols, prefix="Image: ")

# sem_agg over the image list to produce the final answer (e.g., "which image contains X" or short label)
agg_col = {"name": "answer", "type": str, "desc": "Answer produced from inspecting the image list"}
image_ds = image_ds.sem_agg(
    col=agg_col,
    agg=f"Inspect the provided list of images and answer: {question}. Use only visual evidence from the images. Provide a short factual answer. {AGG_ANSWER_INSTRUCTION}",
    depends_on=["title", "image_content_b64", "question"],
)

output = image_ds.run(max_quality=True)
print(output.to_df())
```

TextQ
```python
# TextQ - answer using text passages only
# Runtime vars available: pz, table_rows, text_docs, image_docs, question, _inject_schema, _compute_join_depends, AGG_ANSWER_INSTRUCTION

# create text dataset and inject schema (stable fields)
text_cols = ["doc_id", "text_content", "question"]
text_ds = pz.MemoryDataset(id="mmqa-text", vals=text_docs)
_inject_schema(text_ds, field_names=text_cols, prefix="Text: ")

# aggregate across text passages to produce a concise answer
agg_col = {"name": "answer", "type": str, "desc": "Concise answer from textual passages"}
text_ds = text_ds.sem_agg(
    col=agg_col,
    agg=f"Read the passages and answer the question: {question}. Return the concise factual answer using text evidence only. {AGG_ANSWER_INSTRUCTION}",
    depends_on=["text_content", "question"],
)

output = text_ds.run(max_quality=True)
print(output.to_df())
```

ImageQ
```python
# ImageQ - answer using a single primary image (visual QA)
# Runtime vars available: pz, table_rows, text_docs, image_docs, question, _inject_schema, _compute_join_depends, AGG_ANSWER_INSTRUCTION

# create image dataset and inject schema
image_cols = ["doc_id", "title", "url", "image_content_b64", "question"]
image_ds = pz.MemoryDataset(id="mmqa-image", vals=image_docs)
_inject_schema(image_ds, field_names=image_cols, prefix="Image: ")

# If question expects one primary image, filter images first (semantic filter) then aggregate.
# Use sem_filter to keep images likely to contain the answer (depends_on narrows LLM input)
candidate_images = image_ds.sem_filter(
    f"Keep the images that most directly answer the question: {question}",
    depends_on=["title", "question"],
)

# aggregate to produce a single concise answer from the retained image(s)
agg_col = {"name": "answer", "type": str, "desc": "Answer derived from the primary image"}
candidate_images = candidate_images.sem_agg(
    col=agg_col,
    agg=f"Using the selected image(s), answer: {question}. Provide the concise factual answer. {AGG_ANSWER_INSTRUCTION}",
    depends_on=["title", "image_content_b64", "question"],
)

output = candidate_images.run(max_quality=True)
print(output.to_df())
```

Compare(Compose(TableQ,ImageQ),TableQ)
```python
# Compare(Compose(TableQ,ImageQ),TableQ)
# - produce (A) an answer that composes image+table evidence and (B) an answer from table-only,
#   then compare them and return a short comparison verdict.
# Runtime vars available: pz, table_rows, text_docs, image_docs, question, _inject_schema, _compute_join_depends, AGG_ANSWER_INSTRUCTION

# prepare table dataset
table_cols = list(table_rows[0].keys()) if len(table_rows) > 0 else []
table_ds = pz.MemoryDataset(id="mmqa-table", vals=table_rows)
_inject_schema(table_ds, field_names=table_cols, prefix="Table: ")

# prepare image dataset
image_cols = ["doc_id", "title", "url", "image_content_b64", "question"]
image_ds = pz.MemoryDataset(id="mmqa-image", vals=image_docs)
_inject_schema(image_ds, field_names=image_cols, prefix="Image: ")

# 1) Compose image+table: join image -> table and aggregate one composed_answer
depends_img_table = _compute_join_depends(image_cols, table_cols)
composed = image_ds.sem_join(
    other=table_ds,
    condition=f"Does the image visually corroborate a fact in the table rows relevant to: {question} ?",
    depends_on=depends_img_table,
)
composed = composed.sem_agg(
    col={"name": "composed_answer", "type": str, "desc": "Answer using image+table evidence"},
    agg=f"Using image and table evidence together, answer: {question}. Return a short factual answer. {AGG_ANSWER_INSTRUCTION}",
    depends_on=["title", "question", "image_content_b64"],
)

# 2) Table-only aggregate: produce table_answer
table_only = table_ds.sem_agg(
    col={"name": "table_answer", "type": str, "desc": "Answer using table rows only"},
    agg=f"Answer the question {question} using only the table rows. Return the concise factual answer. {AGG_ANSWER_INSTRUCTION}",
    depends_on=["question"],
)

# 3) Compare composed_answer to table_answer by joining the two single-row aggregates and aggregating a final verdict
# compute depends_on for the join between composed and table-only outputs (fields are generated names)
compare_depends = ["composed_answer", "table_answer"]
comparison = composed.sem_join(
    other=table_only,
    condition=f"Compare composed_answer (image+table) with table_answer (table-only) and indicate whether they match, and if not, which is more plausible for: {question}",
    depends_on=compare_depends,
)

# final aggregation: produce verdict and optional preferred answer
comparison = comparison.sem_agg(
    col={"name": "comparison_verdict", "type": str, "desc": "Verdict comparing composed vs table-only answers"},
    agg=f"Compare composed_answer and table_answer and return one-line verdict: 'MATCH' if they agree, otherwise 'DIFFER - PREFERRED: <short answer>'. Base decision on evidence. {AGG_ANSWER_INSTRUCTION}",
    depends_on=compare_depends,
)

output = comparison.run(max_quality=True)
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