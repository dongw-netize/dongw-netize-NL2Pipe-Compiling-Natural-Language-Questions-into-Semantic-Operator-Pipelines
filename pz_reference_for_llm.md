Layer 1 — API Signatures
- Class pz.IterDataset
  - __init__(self, id: str, schema: list[dict]) -> None
    - id: unique dataset identifier
    - schema: list of column dicts, each with keys "name", "type", "desc"
  - __len__(self) -> int
  - __getitem__(self, idx: int) -> dict

- Built-in dataset constructors
  - pz.MemoryDataset(id: str, vals: list[dict] | pandas.DataFrame)
    - id: unique dataset identifier
    - vals: list of record dicts or a pandas.DataFrame (schema inferred)
  - pz.PDFFileDataset(id: str, path: str)
    - path: directory with PDF files; yields fields: filename, contents, text_contents
  - pz.ImageFileDataset(id: str, path: str)
    - path: directory with image files; yields fields: filename, contents (base64)
  - pz.AudioFileDataset(id: str, path: str)
    - path: directory with .wav files; yields fields: filename, contents (base64)
  - pz.HTMLFileDataset(id: str, path: str)
    - path: directory with HTML files; yields fields: filename, html, text
  - pz.XLSFileDataset(id: str, path: str)
    - path: directory with Excel files; yields fields: filename, contents, sheet_names, number_sheets
  - pz.TextFileDataset(id: str, path: str)
    - path: directory with text files; yields fields: filename, contents (text)

- Semantic / pipeline operators (instance methods on a Dataset)
  - ds.sem_map(cols: list[dict], depends_on: str | list[str] | None = None) -> Dataset
    - cols: list of dicts, each dict contains "name", "type", "desc"
    - depends_on: subset of input field names to include in LLM prompt (optional)
  - ds.sem_flat_map(cols: list[dict], depends_on: str | list[str] | None = None) -> Dataset
    - flat_map may emit multiple output rows per input row
  - ds.sem_filter(predicate: str, depends_on: str | list[str] | None = None) -> Dataset
    - predicate: natural-language predicate string (must include "(Question: {question})" per runtime)
    - depends_on: which input fields are included in LLM prompt (optional)
  - ds.sem_join(right_ds: Dataset, predicate: str, how: str = "inner", depends_on: str | list[str] | None = None) -> Dataset
    - right_ds: dataset to join with
    - predicate: natural-language join condition (must include "(Question: {question})")
    - how: "inner" (default), "left", "right", or "outer"
    - depends_on: which input fields from left and right to include in prompts (optional)
    - Note: overlapping field names from right_ds are suffixed with _right
  - ds.sem_agg(col: dict, agg: str, depends_on: str | list[str] | None = None) -> Dataset
    - col: dict with "name", "type", "desc" for the aggregate output column
    - agg: natural-language aggregation instruction (for dataset use must be exactly f"Answer the question: {question} {AGG_ANSWER_INSTRUCTION}" per runtime)
    - depends_on: which input fields to include in LLM prompt (optional)

- Other dataset methods
  - ds.filter(fn: callable, depends_on: str | list[str] | None = None) -> Dataset
    - fn: Python callable receiving a record dict and returning bool
  - ds.run(max_quality: bool = False) -> Output
    - max_quality: whether to request higher-quality LLM executions
    - Output.to_df(cols: list[str] | None = None) -> pandas.DataFrame

- Multimodal field types
  - pz.ImageFilepath, pz.AudioFilepath, pz.ImageBase64, pz.AudioBase64

Layer 2 — Golden Pipeline Examples

ImageQ — single-source (image only)
```python
# ImageQ: answer comes from images only
# runtime variables available: pz, image_docs, question, _inject_schema, AGG_ANSWER_INSTRUCTION

# attach question to every row (required)
for r in image_docs:
    r["question"] = question

# create MemoryDataset for images (image_content_b64 present => use _inject_schema)
ds_image = pz.MemoryDataset(id="mmqa-imageq", vals=image_docs)
_inject_schema(ds_image, field_names=list(image_docs[0].keys()), prefix="Image: ")

# filter images that likely contain the answer (must include Question)
ds_image = ds_image.sem_filter(f"(Question: {question})",)  # image predicate kept minimal; runtime LLM uses image contents

# aggregate final answer (single-source pattern: filter -> agg)
agg_col = {"name": "answer", "type": str, "desc": "Answer extracted from the image relevant to the question"}
ds_image = ds_image.sem_agg(col=agg_col, agg=f"Answer the question: {question} {AGG_ANSWER_INSTRUCTION}")

# result_ds must be an unexecuted Dataset DAG
result_ds = ds_image
```

TableQ — single-source (table only)
```python
# TableQ: answer comes from a table only
# runtime variables available: pz, table_rows, question, _inject_schema, AGG_ANSWER_INSTRUCTION

# attach question to every table row (required)
for r in table_rows:
    r["question"] = question

# create MemoryDataset for the table and inject schema
ds_table = pz.MemoryDataset(id="mmqa-tableq", vals=table_rows)
_inject_schema(ds_table, field_names=list(table_rows[0].keys()), prefix="Table: ")

# table filter can use AND; include Question tag
ds_table = ds_table.sem_filter(f"role = 'Lead Actor' AND year = '1995' (Question: {question})")

# aggregate final answer
agg_col = {"name": "answer", "type": str, "desc": "Film title where the role is Lead Actor and year is 1995"}
ds_table = ds_table.sem_agg(col=agg_col, agg=f"Answer the question: {question} {AGG_ANSWER_INSTRUCTION}")

result_ds = ds_table
```

TextQ — single-source (text only)
```python
# TextQ: answer comes from text passages only
# runtime variables available: pz, text_docs, question, _inject_schema, AGG_ANSWER_INSTRUCTION

# attach question to every text doc (required)
for r in text_docs:
    r["question"] = question

# create MemoryDataset for text and inject schema
ds_text = pz.MemoryDataset(id="mmqa-textq", vals=text_docs)
_inject_schema(ds_text, field_names=list(text_docs[0].keys()), prefix="Text: ")

# Text filter must use only entity names joined by OR, and include Question.
# Placeholder entities (replace with actual extracted entity names in production).
ds_text = ds_text.sem_filter(f"EntityA OR EntityB (Question: {question})")

# aggregate final answer
agg_col = {"name": "answer", "type": str, "desc": "Answer text extracted from the filtered passages"}
ds_text = ds_text.sem_agg(col=agg_col, agg=f"Answer the question: {question} {AGG_ANSWER_INSTRUCTION}")

result_ds = ds_text
```

Compose(ImageQ,TableQ) — find entity in table, then lookup in image
```python
# Compose(ImageQ,TableQ): find entity in table, then lookup details in image
# runtime variables available: pz, table_rows, image_docs, question, _inject_schema, _compute_join_depends, AGG_ANSWER_INSTRUCTION

# attach question field
for r in table_rows:
    r["question"] = question
for r in image_docs:
    r["question"] = question

# create datasets and inject schemas
ds_table = pz.MemoryDataset(id="mmqa-compose-table-first", vals=table_rows)
_inject_schema(ds_table, field_names=list(table_rows[0].keys()), prefix="Table: ")
ds_image = pz.MemoryDataset(id="mmqa-compose-image-second", vals=image_docs)
_inject_schema(ds_image, field_names=list(image_docs[0].keys()), prefix="Image: ")

# step 1: filter table to the entity of interest (Table filter may use AND)
ds_table = ds_table.sem_filter(f"role = 'TargetEntity' AND year = '2001' (Question: {question})")

# step 2: join filtered table rows with images to find the matching image for that entity
left_cols = list(table_rows[0].keys())
right_cols = list(image_docs[0].keys())
depends = _compute_join_depends(left_cols, right_cols)
joined = ds_table.sem_join(ds_image, f"The image contains the entity from the table (Question: {question})", depends_on=depends, how="inner")

# final aggregate: extract the image-based answer for the table-found entity
agg_col = {"name": "answer", "type": str, "desc": "Image detail (e.g., visual attribute) corresponding to the entity found in the table"}
result_ds = joined.sem_agg(col=agg_col, agg=f"Answer the question: {question} {AGG_ANSWER_INSTRUCTION}")
```

Compose(TableQ,ImageQ) — find entity in image, then lookup in table
```python
# Compose(TableQ,ImageQ): find entity in image, then lookup details in table
# runtime variables available: pz, table_rows, image_docs, question, _inject_schema, _compute_join_depends, AGG_ANSWER_INSTRUCTION

# attach question
for r in table_rows:
    r["question"] = question
for r in image_docs:
    r["question"] = question

# create datasets
ds_table = pz.MemoryDataset(id="mmqa-compose-table-second", vals=table_rows)
_inject_schema(ds_table, field_names=list(table_rows[0].keys()), prefix="Table: ")
ds_image = pz.MemoryDataset(id="mmqa-compose-image-first", vals=image_docs)
_inject_schema(ds_image, field_names=list(image_docs[0].keys()), prefix="Image: ")

# step 1: filter images to find the entity (image predicate; include Question)
ds_image = ds_image.sem_filter(f"(Question: {question})")

# step 2: join image-filtered rows to the table to fetch structured details
left_cols = list(image_docs[0].keys())
right_cols = list(table_rows[0].keys())
depends = _compute_join_depends(left_cols, right_cols)
joined = ds_image.sem_join(ds_table, f"The table row corresponds to the entity visible in the image (Question: {question})", depends_on=depends, how="inner")

# final aggregate: extract the table-based answer for the image-found entity
agg_col = {"name": "answer", "type": str, "desc": "Structured detail from the table corresponding to the entity found in the image"}
result_ds = joined.sem_agg(col=agg_col, agg=f"Answer the question: {question} {AGG_ANSWER_INSTRUCTION}")
```

Compose(ImageQ,TextQ) — find entity in text, then lookup in image
```python
# Compose(ImageQ,TextQ): find entity in text, then lookup details in image
# runtime variables available: pz, text_docs, image_docs, question, _inject_schema, _compute_join_depends, AGG_ANSWER_INSTRUCTION

# attach question
for r in text_docs:
    r["question"] = question
for r in image_docs:
    r["question"] = question

# build datasets
ds_text = pz.MemoryDataset(id="mmqa-compose-text-first", vals=text_docs)
_inject_schema(ds_text, field_names=list(text_docs[0].keys()), prefix="Text: ")
ds_image = pz.MemoryDataset(id="mmqa-compose-image-second2", vals=image_docs)
_inject_schema(ds_image, field_names=list(image_docs[0].keys()), prefix="Image: ")

# step 1: filter text to entity names (Text filter must be OR list; placeholder entities)
ds_text = ds_text.sem_filter(f"EntityX OR EntityY (Question: {question})")

# step 2: join text-filtered rows with images to get image evidence for those entities
left_cols = list(text_docs[0].keys())
right_cols = list(image_docs[0].keys())
depends = _compute_join_depends(left_cols, right_cols)
joined = ds_text.sem_join(ds_image, f"The image corresponds to the entity mentioned in the text (Question: {question})", depends_on=depends)

# final aggregate: produce the image-based answer for entity found in text
agg_col = {"name": "answer", "type": str, "desc": "Image-based attribute corresponding to the entity mentioned in the text"}
result_ds = joined.sem_agg(col=agg_col, agg=f"Answer the question: {question} {AGG_ANSWER_INSTRUCTION}")
```

Compose(TextQ,ImageQ) — find entity in image, then lookup in text
```python
# Compose(TextQ,ImageQ): find entity in image, then lookup in text
# runtime variables available: pz, image_docs, text_docs, question, _inject_schema, _compute_join_depends, AGG_ANSWER_INSTRUCTION

# attach question
for r in image_docs:
    r["question"] = question
for r in text_docs:
    r["question"] = question

# datasets
ds_image = pz.MemoryDataset(id="mmqa-compose-image-first2", vals=image_docs)
_inject_schema(ds_image, field_names=list(image_docs[0].keys()), prefix="Image: ")
ds_text = pz.MemoryDataset(id="mmqa-compose-text-second", vals=text_docs)
_inject_schema(ds_text, field_names=list(text_docs[0].keys()), prefix="Text: ")

# step 1: filter image to locate entity
ds_image = ds_image.sem_filter(f"(Question: {question})")

# step 2: join images to text passages to retrieve textual details about the detected entity
left_cols = list(image_docs[0].keys())
right_cols = list(text_docs[0].keys())
depends = _compute_join_depends(left_cols, right_cols)
joined = ds_image.sem_join(ds_text, f"The text passage contains details about the entity visible in the image (Question: {question})", depends_on=depends)

# final aggregate: extract text-based answer for entity found in image
agg_col = {"name": "answer", "type": str, "desc": "Textual detail from passages corresponding to the entity detected in the image"}
result_ds = joined.sem_agg(col=agg_col, agg=f"Answer the question: {question} {AGG_ANSWER_INSTRUCTION}")
```

Compose(TableQ,TextQ) — find entity in text, then lookup in table
```python
# Compose(TableQ,TextQ): find entity in text, then lookup in table
# runtime variables available: pz, table_rows, text_docs, question, _inject_schema, _compute_join_depends, AGG_ANSWER_INSTRUCTION

# attach question
for r in table_rows:
    r["question"] = question
for r in text_docs:
    r["question"] = question

# create datasets
ds_table = pz.MemoryDataset(id="mmqa-compose-table-second2", vals=table_rows)
_inject_schema(ds_table, field_names=list(table_rows[0].keys()), prefix="Table: ")
ds_text = pz.MemoryDataset(id="mmqa-compose-text-first2", vals=text_docs)
_inject_schema(ds_text, field_names=list(text_docs[0].keys()), prefix="Text: ")

# step 1: filter text to entities (OR placeholder)
ds_text = ds_text.sem_filter(f"EntityM OR EntityN (Question: {question})")

# step 2: join text-filtered entities to the table to fetch structured rows
left_cols = list(text_docs[0].keys())
right_cols = list(table_rows[0].keys())
depends = _compute_join_depends(left_cols, right_cols)
joined = ds_text.sem_join(ds_table, f"The table row corresponds to the entity mentioned in the text (Question: {question})", depends_on=depends)

# final aggregate: extract table-based answer for the entity found in text
agg_col = {"name": "answer", "type": str, "desc": "Structured field from the table corresponding to the entity mentioned in the text"}
result_ds = joined.sem_agg(col=agg_col, agg=f"Answer the question: {question} {AGG_ANSWER_INSTRUCTION}")
```

Compose(TextQ,TableQ) — find entity in table, then lookup in text
```python
# Compose(TextQ,TableQ): find entity in table, then lookup in text
# runtime variables available: pz, table_rows, text_docs, question, _inject_schema, _compute_join_depends, AGG_ANSWER_INSTRUCTION

# attach question
for r in table_rows:
    r["question"] = question
for r in text_docs:
    r["question"] = question

# create datasets
ds_table = pz.MemoryDataset(id="mmqa-compose-table-first2", vals=table_rows)
_inject_schema(ds_table, field_names=list(table_rows[0].keys()), prefix="Table: ")
ds_text = pz.MemoryDataset(id="mmqa-compose-text-second2", vals=text_docs)
_inject_schema(ds_text, field_names=list(text_docs[0].keys()), prefix="Text: ")

# step 1: filter table to select entity rows (Table filter may use AND)
ds_table = ds_table.sem_filter(f"role = 'Target' AND notes contains 'leader' (Question: {question})")

# step 2: join table-filtered rows to text to fetch descriptive passages
left_cols = list(table_rows[0].keys())
right_cols = list(text_docs[0].keys())
depends = _compute_join_depends(left_cols, right_cols)
joined = ds_table.sem_join(ds_text, f"The text passage describes the entity from the table (Question: {question})", depends_on=depends)

# final aggregate: extract textual answer describing the table-found entity
agg_col = {"name": "answer", "type": str, "desc": "Text passage content describing the entity found in the table"}
result_ds = joined.sem_agg(col=agg_col, agg=f"Answer the question: {question} {AGG_ANSWER_INSTRUCTION}")
```

Compare(...) — compare entities across table, text, and image (use all datasets)
```python
# Compare: compare entities across table, text, and image datasets (must use all datasets)
# runtime variables: pz, table_rows, text_docs, image_docs, question, _inject_schema, _compute_join_depends, AGG_ANSWER_INSTRUCTION

# attach question
for r in table_rows:
    r["question"] = question
for r in text_docs:
    r["question"] = question
for r in image_docs:
    r["question"] = question

# create MemoryDatasets and inject schemas
ds_table = pz.MemoryDataset(id="mmqa-compare-table", vals=table_rows)
_inject_schema(ds_table, field_names=list(table_rows[0].keys()), prefix="Table: ")
ds_text = pz.MemoryDataset(id="mmqa-compare-text", vals=text_docs)
_inject_schema(ds_text, field_names=list(text_docs[0].keys()), prefix="Text: ")
ds_image = pz.MemoryDataset(id="mmqa-compare-image", vals=image_docs)
_inject_schema(ds_image, field_names=list(image_docs[0].keys()), prefix="Image: ")

# join text and image first
text_cols = list(text_docs[0].keys())
image_cols = list(image_docs[0].keys())
depends_ti = _compute_join_depends(text_cols, image_cols)
text_image_join = ds_text.sem_join(ds_image, f"The image corresponds to the entity mentioned in the text (Question: {question})", depends_on=depends_ti, how="inner")

# now join the table with the text-image joined dataset so all three sources are connected
table_cols = list(table_rows[0].keys())
# right_cols for this join: pass text + image column names (helper handles suffixes)
right_cols_for_join = text_cols + image_cols
depends_tab_ti = _compute_join_depends(table_cols, right_cols_for_join)
all_joined = ds_table.sem_join(text_image_join, f"The table row corresponds to the same entity found in the text and image (Question: {question})", depends_on=depends_tab_ti, how="inner")

# final aggregate: compare attributes across the three sources and produce the comparison answer
agg_col = {"name": "answer", "type": str, "desc": "Comparative answer summarizing differences or agreement across table, text, and image sources for the entities of interest"}
result_ds = all_joined.sem_agg(col=agg_col, agg=f"Answer the question: {question} {AGG_ANSWER_INSTRUCTION}")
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

## Critical Constraints

1. **NO sem_filter or sem_map AFTER sem_join.** Only sem_agg is allowed after sem_join.
2. **_right suffix**: When two datasets share a column name (e.g. both have "question"), the right dataset's column becomes "question_right" after join.
3. **Text filter prompts**: Use ONLY entity names joined by OR (extracted from the action plan step). Never AND or complex conditions. Let sem_agg do precise extraction.
4. **Table filter prompts**: CAN use AND for multiple conditions (the OR-only rule in #3 applies to TEXT filters only).
5. **Always inject question**: Add `(Question: {question})` to every filter/join condition prompt.
6. **Always set question field**: Before creating ANY MemoryDataset, set `row["question"] = question` for each row.
7. **result_ds must be an unexecuted Dataset (a DAG).** Do NOT call `.run()` or `.optimize_and_run()` — execution is handled externally. Just assign: `result_ds = ds_xxx`.
8. **col/cols dict format**: Every dict passed to sem_agg/sem_map MUST include `"desc"` key. Format: `{"name": "answer", "type": str, "desc": "..."}`. The `desc` should precisely reflect the content to extract, derived from the action plan's extract step (e.g., `"Film title where Ben Piazza played 'Mr. Simms'"` rather than a generic `"Final answer"`).
9. **Single-source pattern**: For single-source queries, use sem_filter before sem_agg. Pattern: filter → agg.
10. **sem_agg prompt format**: Use exactly `agg=f"Answer the question: {question} {AGG_ANSWER_INSTRUCTION}"`. Do NOT add verbose descriptions before it.
11. **Never join a table with itself.** For questions comparing two rows in the same table, use a single sem_filter to keep all relevant rows, then let sem_agg compare them directly.
12. **Never use sem_agg as an intermediate step** to extract a value and then join on it. Express multi-hop logic through sem_filter conditions only.