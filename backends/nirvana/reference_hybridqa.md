Layer 1 — API Signatures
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
- Goal: combine table rows and supporting text passages to produce a short factual answer. This example follows the runtime constraints:
  * use the functional API (nv.ops.*),
  * clamp join indices and rename colliding columns,
  * apply the three reduce guards and a join-fallback,
  * append AGG_ANSWER_INSTRUCTION to reduce prompts,
  * use only guaranteed column names for dynamic table rows (e.g., "row_index" and "question") when needed.

```python
# Inputs available in the runtime namespace:
#   pd, nv, table_rows, text_docs, image_docs, question, AGG_ANSWER_INSTRUCTION

# 1) Build DataFrames from resolver-provided lists
df_table = pd.DataFrame(table_rows)   # dynamic schema; guaranteed cols include 'question' and 'row_index'
df_text = pd.DataFrame(text_docs)     # fixed schema: ['doc_id', 'question', 'text_content']

# 2) Filter the text passages to those relevant to the question (single filter call)
text_filter_instr = f"Keep passages that are useful evidence for answering: {question}"
text_filter_res = nv.ops.filter(
    df_text,
    text_filter_instr,
    input_columns=["text_content"],
)
df_text_filtered = df_text[text_filter_res.output].reset_index(drop=True)

# 3) Semantically join table rows with the filtered passages to pair rows with supporting passages.
#    Use stable column names: left_on='row_index' exists on table rows; right_on='doc_id' exists on text.
join_instr = (
    "For each left table row and right passage, answer YES if the passage provides "
    "supporting evidence that helps answer the question for that table row, otherwise NO."
)
join_res = nv.ops.join(
    left_data=df_table,
    right_data=df_text_filtered,
    user_instruction=join_instr,
    left_on="row_index",
    right_on="doc_id",
)

# 4) Clamp join keys and build df_joined safely (no cross-product; rename right-side colliding columns)
_l = [i for i in join_res.left_join_keys  if 0 <= i < len(df_table)]
_r = [i for i in join_res.right_join_keys if 0 <= i < len(df_text_filtered)]
_n = min(len(_l), len(_r))

if _n == 0:
    # No matches — create an empty joined schema (left cols + right cols renamed)
    df_joined = pd.DataFrame(
        columns=list(df_table.columns) + [c + "_r" for c in df_text_filtered.columns]
    )
else:
    left_part = df_table.iloc[_l[:_n]].reset_index(drop=True)
    right_part = df_text_filtered.iloc[_r[:_n]].reset_index(drop=True)
    # Rename right-side columns that collide with left
    right_part = right_part.rename(
        columns={c: c + "_r" for c in right_part.columns if c in left_part.columns}
    )
    df_joined = pd.concat([left_part, right_part], axis=1)

# 5) Prepare the structural reduce instruction (explicitly name the input column)
#    Append AGG_ANSWER_INSTRUCTION (provided in the runtime namespace).
reduce_instr = (
    f"From the text in the 'text_content' column, extract the short factual answer requested by the question. "
    f"{AGG_ANSWER_INSTRUCTION}"
)

# 6) Choose the best reduce target per priority:
#    1) df_joined (table rows enriched with matched passages)
#    2) df_text_filtered (filtered passages alone)  -- join-fallback
#    3) df_text (all passages)                     -- last resort
if len(df_joined) > 0:
    reduce_target = df_joined
elif len(df_text_filtered) > 0:
    reduce_target = df_text_filtered
elif len(df_text) > 0:
    reduce_target = df_text
else:
    reduce_target = None

# 7) Run the reducer with guards; produce final result DataFrame with 'answer' column
if reduce_target is None or len(reduce_target) == 0:
    result_ds = pd.DataFrame([{"answer": ""}])
else:
    # The reduce input_column must be a single column name. When reducing over df_joined,
    # the text content column is still named 'text_content' (or 'text_content_r' if renamed).
    # Prefer 'text_content' if present, else try 'text_content_r', else fall back to the first text-like column.
    if "text_content" in reduce_target.columns:
        reduce_input_col = "text_content"
    elif "text_content_r" in reduce_target.columns:
        reduce_input_col = "text_content_r"
    else:
        # pick a sensible fallback: the first column whose name contains 'text' (rare)
        text_cols = [c for c in reduce_target.columns if "text" in c]
        reduce_input_col = text_cols[0] if text_cols else reduce_target.columns[0]

    reduce_res = nv.ops.reduce(
        reduce_target,
        reduce_instr,
        input_column=reduce_input_col,
    )
    answer = reduce_res.output if reduce_res.output is not None else ""
    result_ds = pd.DataFrame([{"answer": answer}])

# The final output DataFrame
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