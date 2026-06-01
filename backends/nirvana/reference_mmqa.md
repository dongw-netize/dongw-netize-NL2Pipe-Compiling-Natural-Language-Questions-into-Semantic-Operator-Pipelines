Layer 1 — API Signatures (Nirvana)
- nv.ops.filter(input_data: DataFrame, user_instruction: str, input_columns: list[str], strategy: str = "plain") -> FilterOpOutputs
  - FilterOpOutputs.output: list[bool] — one boolean per row (True = keep)
  - FilterOpOutputs.cost: float

- nv.ops.join(left_data: DataFrame, right_data: DataFrame, user_instruction: str, left_on: str, right_on: str, how: str = "inner", strategy: str = "nest") -> JoinOpOutputs
  - JoinOpOutputs.join_pairs: list[tuple] — matched (left_idx, right_idx) pairs
  - JoinOpOutputs.left_join_keys: list[int]
  - JoinOpOutputs.right_join_keys: list[int]
  - JoinOpOutputs.cost: float

- nv.ops.reduce(input_data: DataFrame, user_instruction: str, input_column: str, strategy: str = "plain") -> ReduceOpOutputs
  - ReduceOpOutputs.output: str — the aggregated answer
  - ReduceOpOutputs.cost: float


Layer 2 — Golden Pipeline Examples

Compose(TextQ,TableQ)
```python
# Compose(TextQ,TableQ)
# Use text passages to find the fact, then link passages to table rows via a semantic join,
# then reduce to extract the final short answer. Follow reduce-fallback guards.

# Build DataFrames from runtime lists
df_table = pd.DataFrame(table_rows)      # dynamic columns; includes 'question'
df_text = pd.DataFrame(text_docs)        # columns: ['doc_id','text_content','question']

# Create a safe per-row text representation for table rows without hardcoding column names
_other_cols = [c for c in df_table.columns if c != "question"]
if len(_other_cols) > 0:
    df_table["row_text"] = df_table[_other_cols].astype(str).agg(" | ".join, axis=1)
else:
    df_table["row_text"] = ""

# 1) Filter text passages for relevance to the question (single combined condition)
filter_res = nv.ops.filter(
    df_text,
    "Keep passages that are relevant to the question: {question}.",
    input_columns=["text_content"],
)
df_text_filt = df_text[filter_res.output].reset_index(drop=True)

# 2) Join table rows to the filtered text passages to enrich table rows with textual evidence
join_res = nv.ops.join(
    left_data=df_table,
    right_data=df_text_filt,
    user_instruction="Does the passage in 'text_content' provide information that answers or explains the table row described in 'row_text'? Use {question} as context.",
    left_on="row_text",
    right_on="text_content",
)

# Clamp join keys and materialize joined DataFrame (avoid duplicates)
_l = [i for i in join_res.left_join_keys  if 0 <= i < len(df_table)]
_r = [i for i in join_res.right_join_keys if 0 <= i < len(df_text_filt)]
_n = min(len(_l), len(_r))

if _n == 0:
    df_joined = pd.DataFrame(columns=list(df_table.columns) + [c + "_r" for c in df_text_filt.columns])
else:
    left_part = df_table.iloc[_l[:_n]].reset_index(drop=True)
    right_part = df_text_filt.iloc[_r[:_n]].reset_index(drop=True)
    right_part = right_part.rename(columns={c: c + "_r" for c in right_part.columns if c in left_part.columns})
    df_joined = pd.concat([left_part, right_part], axis=1)

# 3) Reduce with join-fallback: prefer df_joined, else use df_text_filt, else df_text
reduce_instr = (
    "From the text in the 'text_content' column, extract the short factual answer requested by the question. "
    f"{AGG_ANSWER_INSTRUCTION}"
)

if len(df_joined) > 0:
    reduce_target = df_joined
    reduce_input_col = "text_content_r" if "text_content_r" in df_joined.columns else "text_content"
elif len(df_text_filt) > 0:
    reduce_target = df_text_filt
    reduce_input_col = "text_content"
elif len(df_text) > 0:
    reduce_target = df_text
    reduce_input_col = "text_content"
else:
    reduce_target = None

if reduce_target is None or len(reduce_target) == 0:
    result_ds = pd.DataFrame([{"answer": ""}])
else:
    reduce_res = nv.ops.reduce(
        reduce_target,
        reduce_instr,
        input_column=reduce_input_col,
    )
    answer = reduce_res.output if reduce_res.output is not None else ""
    result_ds = pd.DataFrame([{"answer": answer}])

# result_ds contains the final answer
result_ds
```

Compose(ImageQ,TableQ)
```python
# Compose(ImageQ,TableQ)
# Use visual evidence plus table rows: match table rows to images (by semantic similarity)
# and then reduce over image bytes (with text fallback if necessary).

df_table = pd.DataFrame(table_rows)      # dynamic columns; includes 'question'
df_images = pd.DataFrame(image_docs)     # columns: ['doc_id','title','url','image_content_b64','question']

# Create row_text safely without referencing dynamic column names
_other_cols = [c for c in df_table.columns if c != "question"]
if len(_other_cols) > 0:
    df_table["row_text"] = df_table[_other_cols].astype(str).agg(" | ".join, axis=1)
else:
    df_table["row_text"] = ""

# 1) Filter images for visual relevance to the question
filter_res = nv.ops.filter(
    df_images,
    "Keep images that visually depict the entity or scene asked about in the question: {question}.",
    input_columns=["image_content_b64"],
)
df_images_filt = df_images[filter_res.output].reset_index(drop=True)

# 2) Join table rows to filtered images (left_on uses row_text, right_on uses a stable image field 'title')
join_res = nv.ops.join(
    left_data=df_table,
    right_data=df_images_filt,
    user_instruction="Does the image (title or content) visually correspond to the entity or row described in 'row_text'? Use {question} as context.",
    left_on="row_text",
    right_on="title",
)

# Clamp join keys and materialize joined DataFrame
_l = [i for i in join_res.left_join_keys  if 0 <= i < len(df_table)]
_r = [i for i in join_res.right_join_keys if 0 <= i < len(df_images_filt)]
_n = min(len(_l), len(_r))

if _n == 0:
    df_joined = pd.DataFrame(columns=list(df_table.columns) + [c + "_r" for c in df_images_filt.columns])
else:
    left_part = df_table.iloc[_l[:_n]].reset_index(drop=True)
    right_part = df_images_filt.iloc[_r[:_n]].reset_index(drop=True)
    right_part = right_part.rename(columns={c: c + "_r" for c in right_part.columns if c in left_part.columns})
    df_joined = pd.concat([left_part, right_part], axis=1)

# 3) Reduce: prefer to reduce over image bytes in joined table; fallback to filtered images, then all images
reduce_instr = (
    "From the image bytes in 'image_content_b64', extract the single visual fact requested. "
    f"{AGG_ANSWER_INSTRUCTION}"
)

if len(df_joined) > 0 and "image_content_b64_r" in df_joined.columns:
    reduce_target = df_joined
    reduce_input_col = "image_content_b64_r"
elif len(df_images_filt) > 0:
    reduce_target = df_images_filt
    reduce_input_col = "image_content_b64"
elif len(df_images) > 0:
    reduce_target = df_images
    reduce_input_col = "image_content_b64"
else:
    reduce_target = None

if reduce_target is None or len(reduce_target) == 0:
    result_ds = pd.DataFrame([{"answer": ""}])
else:
    reduce_res = nv.ops.reduce(
        reduce_target,
        reduce_instr,
        input_column=reduce_input_col,
    )
    answer = reduce_res.output if reduce_res.output is not None else ""
    result_ds = pd.DataFrame([{"answer": answer}])

result_ds
```

TableQ
```python
# TableQ
# Pure table lookup/aggregation without hardcoding dynamic column names.
# Build a per-row text representation and reduce over that column.

df_table = pd.DataFrame(table_rows)  # dynamic columns; includes 'question'

# Create a combined textual representation of each row without referencing unknown column names
_other_cols = [c for c in df_table.columns if c != "question"]
if len(_other_cols) > 0:
    df_table["row_text"] = df_table[_other_cols].astype(str).agg(" | ".join, axis=1)
else:
    df_table["row_text"] = ""

# Reduce over the synthetic 'row_text' column using a structural directive
reduce_instr = (
    "From the structured information in the 'row_text' column, extract the short factual answer requested. "
    f"{AGG_ANSWER_INSTRUCTION}"
)

if len(df_table) == 0:
    result_ds = pd.DataFrame([{"answer": ""}])
else:
    reduce_res = nv.ops.reduce(
        df_table,
        reduce_instr,
        input_column="row_text",
    )
    answer = reduce_res.output if reduce_res.output is not None else ""
    result_ds = pd.DataFrame([{"answer": answer}])

result_ds
```

ImageListQ
```python
# ImageListQ
# Select the subset of images that depict the requested entity or scene, and return their titles.
df_images = pd.DataFrame(image_docs)  # ['doc_id','title','url','image_content_b64','question']

# Single combined filter pass for the image list
filter_res = nv.ops.filter(
    df_images,
    "Keep images that depict the entity, scene, or object asked about in the question: {question}.",
    input_columns=["image_content_b64"],
)
df_images_filtered = df_images[filter_res.output].reset_index(drop=True)

# Build a simple result table: concatenate titles of the kept images (guard empty)
if len(df_images_filtered) == 0:
    result_ds = pd.DataFrame([{"answer": ""}])
else:
    titles = df_images_filtered["title"].astype(str).tolist()
    # join titles into a short comma-separated answer
    answer = ", ".join(titles)
    result_ds = pd.DataFrame([{"answer": answer}])

result_ds
```

TextQ
```python
# TextQ
# Filter passages for relevance, then reduce over text_content with the required guards and AGG_ANSWER_INSTRUCTION.

df_text = pd.DataFrame(text_docs)  # ['doc_id','text_content','question']

# 1) One filter call to keep relevant passages
filter_res = nv.ops.filter(
    df_text,
    "Keep passages that directly address or contain information relevant to the question: {question}.",
    input_columns=["text_content"],
)
df_text_filt = df_text[filter_res.output].reset_index(drop=True)

# 2) Reduce with fallback to unfiltered text if filter produced zero rows
reduce_instr = (
    "From the text in the 'text_content' column, extract the concise factual answer requested. "
    f"{AGG_ANSWER_INSTRUCTION}"
)

if len(df_text_filt) > 0:
    reduce_target = df_text_filt
elif len(df_text) > 0:
    reduce_target = df_text
else:
    reduce_target = None

if reduce_target is None or len(reduce_target) == 0:
    result_ds = pd.DataFrame([{"answer": ""}])
else:
    reduce_res = nv.ops.reduce(
        reduce_target,
        reduce_instr,
        input_column="text_content",
    )
    answer = reduce_res.output if reduce_res.output is not None else ""
    result_ds = pd.DataFrame([{"answer": answer}])

result_ds
```

ImageQ
```python
# ImageQ
# The answer is expected to be found directly in one or more images.
df_images = pd.DataFrame(image_docs)  # ['doc_id','title','url','image_content_b64','question']

# Prefer direct reduction over image bytes per guidance (no pre-filter required)
if len(df_images) == 0:
    result_ds = pd.DataFrame([{"answer": ""}])
else:
    reduce_res = nv.ops.reduce(
        df_images,
        f"From the image bytes in 'image_content_b64', extract the visual fact requested. {AGG_ANSWER_INSTRUCTION}",
        input_column="image_content_b64",
    )
    answer = reduce_res.output if reduce_res.output is not None else ""
    result_ds = pd.DataFrame([{"answer": answer}])

result_ds
```

Compare(Compose(TableQ,ImageQ),TableQ)
```python
# Compare(Compose(TableQ,ImageQ),TableQ)
# 1) Compute left side: compose table + image (join then reduce over images with fallback)
# 2) Compute right side: table-only reduction
# 3) Compare the two scalar answers and return a short comparison result.

df_table = pd.DataFrame(table_rows)
df_images = pd.DataFrame(image_docs)
df_text = pd.DataFrame(text_docs)

# Prepare safe row text for table (no hardcoded table column names)
_other_cols = [c for c in df_table.columns if c != "question"]
if len(_other_cols) > 0:
    df_table["row_text"] = df_table[_other_cols].astype(str).agg(" | ".join, axis=1)
else:
    df_table["row_text"] = ""

# Left subquestion: join table to images and reduce over image bytes (with image filter first)
img_filt_res = nv.ops.filter(
    df_images,
    "Keep images that visually correspond to the item referenced by the question and the table rows: {question}.",
    input_columns=["image_content_b64"],
)
df_images_filt = df_images[img_filt_res.output].reset_index(drop=True)

join_res = nv.ops.join(
    left_data=df_table,
    right_data=df_images_filt,
    user_instruction="Does this image correspond to the table row described in 'row_text'? Use {question} for context.",
    left_on="row_text",
    right_on="title",
)

# Materialize join safely
_l = [i for i in join_res.left_join_keys  if 0 <= i < len(df_table)]
_r = [i for i in join_res.right_join_keys if 0 <= i < len(df_images_filt)]
_n = min(len(_l), len(_r))

if _n == 0:
    df_joined = pd.DataFrame(columns=list(df_table.columns) + [c + "_r" for c in df_images_filt.columns])
else:
    left_part = df_table.iloc[_l[:_n]].reset_index(drop=True)
    right_part = df_images_filt.iloc[_r[:_n]].reset_index(drop=True)
    right_part = right_part.rename(columns={c: c + "_r" for c in right_part.columns if c in left_part.columns})
    df_joined = pd.concat([left_part, right_part], axis=1)

left_reduce_instr = (
    "From the image bytes in 'image_content_b64', extract the single visual fact requested by the composed subquestion. "
    f"{AGG_ANSWER_INSTRUCTION}"
)

if len(df_joined) > 0 and "image_content_b64_r" in df_joined.columns:
    left_reduce_target = df_joined
    left_input_col = "image_content_b64_r"
elif len(df_images_filt) > 0:
    left_reduce_target = df_images_filt
    left_input_col = "image_content_b64"
elif len(df_images) > 0:
    left_reduce_target = df_images
    left_input_col = "image_content_b64"
else:
    left_reduce_target = None

if left_reduce_target is None or len(left_reduce_target) == 0:
    left_answer = ""
else:
    left_reduce_res = nv.ops.reduce(
        left_reduce_target,
        left_reduce_instr,
        input_column=left_input_col,
    )
    left_answer = left_reduce_res.output if left_reduce_res.output is not None else ""

# Right subquestion: table-only reduce (use row_text)
right_reduce_instr = (
    "From the structured information in the 'row_text' column, extract the concise factual answer requested by the table-only subquestion. "
    f"{AGG_ANSWER_INSTRUCTION}"
)

if len(df_table) == 0:
    right_answer = ""
else:
    right_reduce_res = nv.ops.reduce(
        df_table,
        right_reduce_instr,
        input_column="row_text",
    )
    right_answer = right_reduce_res.output if right_reduce_res.output is not None else ""

# Final comparison (simple equality check; could be extended to numeric tolerance)
if left_answer == "" and right_answer == "":
    comparison = ""
elif left_answer == right_answer:
    comparison = "equal"
else:
    comparison = "different"

result_ds = pd.DataFrame([{
    "left_answer": left_answer,
    "right_answer": right_answer,
    "comparison": comparison,
}])

result_ds
```

## Runtime Namespace

`pd`, `nv`, `table_rows`, `text_docs`, `image_docs`, `question`, `AGG_ANSWER_INSTRUCTION`

- `table_rows`, `text_docs`, `image_docs`: `list[dict]`, each dict already includes a "question" key
- `pd`: pandas (imported); `nv`: nirvana (imported, LLM backbone pre-configured)
- `AGG_ANSWER_INSTRUCTION`: a long suffix string. Append to every reduce instruction.

Do NOT import anything. Do NOT call `nv.configure_llm_backbone()`.

## Critical Constraints

### 1. Operator API

Use the functional API. After every op, extract the right field from the result dataclass:

```python
filter_res = nv.ops.filter(df, instruction, input_columns=["col1", "col2"])
df_filtered = df[filter_res.output].reset_index(drop=True)   # .output is list[bool]

map_res    = nv.ops.map(df, instruction, input_columns=["col"], output_columns=["new_col"])
df["new_col"] = map_res.outputs["new_col"]                    # .outputs is dict

join_res   = nv.ops.join(left, right, instruction, left_on="lcol", right_on="rcol")
# build df_joined manually — see Constraint #3

reduce_res = nv.ops.reduce(df, instruction, input_column="col")  # input_column SINGULAR string
answer     = reduce_res.output                                    # .output is the final string
```

Type rules:
- `input_columns` (filter / map): LIST of column-name strings
- `input_column`  (reduce / rank): SINGLE column-name string
- `left_on` / `right_on` (join): SINGLE column-name string
- Do NOT pass `how=`, or any other kwarg not shown above. Extra kwargs raise
  `TypeError` inside `JoinOpOutputs.__init__`.
- `strategy=` is only used in Constraint #6 (image filters).

### 2. Filter — combine conditions, never chain

If you need multiple conditions over the same DataFrame, write ONE filter call with all
conditions joined by AND. Do NOT chain `nv.ops.filter` twice — each call is an independent
LLM judgment, and chaining multiplies the over-strict risk (the second filter often wipes
everything the first kept).

```python
# GOOD: one filter, all conditions combined
filter_res = nv.ops.filter(
    df_table,
    "Keep rows where track is 'Del Mar Racetrack' AND condition is 'Fast'.",
    input_columns=["track", "condition"],
)
df_filtered = df_table[filter_res.output].reset_index(drop=True)
```

```python
# BAD: chained filters — second one often wipes the result
df_step1 = df_table[nv.ops.filter(df_table, "track is Del Mar", ["track"]).output].reset_index(drop=True)
df_step2 = df_step1[nv.ops.filter(df_step1, "condition is Fast", ["condition"]).output].reset_index(drop=True)
```

After the filter, do NOT add a "if empty, fall back to unfiltered" branch. If the filter wiped
everything, the downstream guards (Constraint #4a) will return an empty answer — that is
correct. Falling back to the unfiltered DataFrame feeds wrong rows to the reducer and produces
a confidently-wrong answer.

### 3. Join — clamp indices, avoid duplicate columns, no cross-product

`nv.ops.join` returns `left_join_keys` / `right_join_keys` which can contain stale or
out-of-bounds indices (Nirvana library quirk). You MUST clamp them before `iloc`, otherwise
`pd.concat` raises `IndexError: positional indexers are out-of-bounds`. When the two
DataFrames share column names, also rename right-side columns to avoid duplicates that break
downstream `nv.ops.reduce` (which trips on `DataFrame.dtype` if `input_column` resolves to
multiple columns).

```python
join_res = nv.ops.join(
    left_data=df_left,
    right_data=df_right,
    user_instruction="Does the right row provide info needed for the left row's question?",
    left_on="left_col",
    right_on="right_col",
)

_l = [i for i in join_res.left_join_keys  if 0 <= i < len(df_left)]
_r = [i for i in join_res.right_join_keys if 0 <= i < len(df_right)]
_n = min(len(_l), len(_r))

if _n == 0:
    # No matches — DO NOT cross-product. Build an empty DataFrame and let the
    # downstream empty-input guard (Constraint #4a) return an empty answer.
    df_joined = pd.DataFrame(
        columns=list(df_left.columns) + [c + "_r" for c in df_right.columns]
    )
else:
    left_part  = df_left.iloc[_l[:_n]].reset_index(drop=True)
    right_part = df_right.iloc[_r[:_n]].reset_index(drop=True)
    # Rename right-side columns that collide with left to keep reduce.input_column unambiguous
    right_part = right_part.rename(
        columns={c: c + "_r" for c in right_part.columns if c in left_part.columns}
    )
    df_joined = pd.concat([left_part, right_part], axis=1)
```

### 4. Reduce — three guards, structural directive, and a join-fallback

Three rules, all required:

(a) **Guard empty input WITH a join-fallback.** If the joined DataFrame is empty (because the
    semantic join produced no matches), do NOT return an empty answer. Instead, fall back to
    reducing over the previously filtered text-side DataFrame (which still contains the
    relevant passages). Only return the empty answer if EVERY candidate source is empty.
    Rationale: Nirvana's semantic join is strict and often produces zero matches even when the
    text side clearly contains the answer. The text-only fallback recovers these cases.

(b) **Write a STRUCTURAL directive** that names the input_column and the target attribute
    explicitly. Do NOT use `"Answer: " + question + ...` — restating the question makes
    Nirvana's reducer return `None` whenever the column content does not literally satisfy the
    question's semantic conditions.

(c) **Guard the output.** `reduce_result.output` may be `None`.

```python
# Pick the best available DataFrame for reduction, in priority order.
#   1. df_joined     — table rows enriched with matched text passages
#   2. df_text_filt  — filtered text passages alone (join-fallback path)
#   3. df_text       — unfiltered text passages (last-resort fallback)
# The reduce instruction is the SAME structural directive in all cases;
# only the input DataFrame changes.
reduce_instr = (
    f"From the text in the 'text_content' column, extract the nationality of Jenson Button. "
    f"{AGG_ANSWER_INSTRUCTION}"
)

if len(df_joined) > 0:
    reduce_target = df_joined
elif len(df_text_filtered) > 0:
    reduce_target = df_text_filtered          # join produced 0 matches — fall back to filtered text
elif len(df_text) > 0:
    reduce_target = df_text                   # filter was too strict — fall back to all text
else:
    reduce_target = None

if reduce_target is None or len(reduce_target) == 0:
    result_ds = pd.DataFrame([{"answer": ""}])
else:
    reduce_res = nv.ops.reduce(
        reduce_target,
        reduce_instr,
        input_column="text_content",
    )
    answer = reduce_res.output if reduce_res.output is not None else ""
    result_ds = pd.DataFrame([{"answer": answer}])
```

```python
# BAD — restates the question, returns None on most non-trivial questions:
reduce_res = nv.ops.reduce(
    df_joined,
    "Answer: " + question + " " + AGG_ANSWER_INSTRUCTION,
    input_column="text_content",
)
```

The `{column_name}` notation in the instruction is a textual hint to the LLM, NOT Python
substitution — Nirvana does not interpolate it. Only the column passed via `input_column` is
shown to the LLM as data. If you need multi-column context for the reducer, use `nv.ops.map`
(or plain pandas string ops) to concatenate the relevant columns into a single new column
FIRST, then reduce over that new column.

### 5. Numeric / arithmetic questions — compute with map, then reduce

The reducer cannot do per-row arithmetic reliably. For percentage change, differences, sums
across years, etc., use `nv.ops.map` to compute the derived value per row first, then reduce
over the derived column.

```python
# BAD: shoves a formula into reduce — reducer returns "None" or a wrong number
nv.ops.reduce(
    df,
    f"Compute (col_2019 - col_2018)/col_2018 * 100. {AGG_ANSWER_INSTRUCTION}",
    input_column="col_2019",
)
```

```python
# GOOD: map first to compute, reduce after to extract
map_res = nv.ops.map(
    df,
    "Compute (col_2019 - col_2018) / col_2018 * 100 and return a single number with a percent sign.",
    input_columns=["col_2018", "col_2019"],
    output_columns=["pct_change"],
)
df["pct_change"] = map_res.outputs["pct_change"]

reduce_res = nv.ops.reduce(
    df,
    f"From the 'pct_change' column, return the single value. {AGG_ANSWER_INSTRUCTION}",
    input_column="pct_change",
)
```

### 6. Image columns — no special strategy needed

The runtime adapter pre-processes `image_content_b64` (and `image`) columns: it casts the
column to Nirvana's `ImageDtype` **and** prepends the required `"data:image/png;base64,"`
data-URI prefix to each value. By the time Phase B code runs, `df_images` already contains
OpenAI-Vision-ready values, so you can pass it directly to `nv.ops.filter` / `nv.ops.map`
/ `nv.ops.reduce` without any extra arguments.

Do NOT pass `strategy=` to image ops:
- `strategy="plain"` is the default — nothing to add.
- `strategy="fewshot"` requires a `context=` list of demos that you cannot construct here,
  and calling it without context raises `AssertionError` or
  `ValueError: Cannot take a larger sample than population`.
- `strategy="self_refine"` works but triples the LLM cost for marginal gain.

```python
# Image filter — default strategy, no extra kwargs
filter_res = nv.ops.filter(
    df_images,
    "Does this image depict the entity asked about?",
    input_columns=["image_content_b64"],
)
df_images_filtered = df_images[filter_res.output].reset_index(drop=True)
```

For ImageQ-style questions (the answer is in the image itself), prefer skipping the filter
entirely and calling `nv.ops.reduce` directly over the image bytes column:

```python
if len(df_images) == 0:
    result_ds = pd.DataFrame([{"answer": ""}])
else:
    reduce_res = nv.ops.reduce(
        df_images,
        f"From the image bytes in 'image_content_b64', extract the visual fact requested. {AGG_ANSWER_INSTRUCTION}",
        input_column="image_content_b64",
    )
    answer = reduce_res.output if reduce_res.output is not None else ""
    result_ds = pd.DataFrame([{"answer": answer}])
```