Layer 1 — API Signatures
- nv.ops.filter(input_data: DataFrame, user_instruction: str, input_columns: list[str], strategy: str = "plain") -> FilterOpOutputs
  - Parameters:
    - input_data: pandas.DataFrame containing rows to evaluate.
    - user_instruction: str — natural-language instruction describing which rows to keep.
    - input_columns: list[str] — list of column names (as strings) that the LLM should inspect.
    - strategy: str = "plain" — prompting strategy (default "plain"). Do not pass for image ops in these examples.
  - Returns: FilterOpOutputs
    - FilterOpOutputs.output: list[bool] — boolean mask per input row (True = keep).
    - FilterOpOutputs.cost: float

- nv.ops.join(left_data: DataFrame, right_data: DataFrame, user_instruction: str, left_on: str, right_on: str, how: str = "inner", strategy: str = "nest") -> JoinOpOutputs
  - Parameters:
    - left_data: pandas.DataFrame — left-side table.
    - right_data: pandas.DataFrame — right-side table.
    - user_instruction: str — natural-language instruction used to decide matches.
    - left_on: str — left-side column name to match on (single string).
    - right_on: str — right-side column name to match on (single string).
    - how: str = "inner" — join style (default shown in signature; DO NOT pass extra kwargs in examples).
    - strategy: str = "nest" — join strategy (default shown).
  - Returns: JoinOpOutputs
    - JoinOpOutputs.join_pairs: list[tuple] — matched (left_idx, right_idx) pairs
    - JoinOpOutputs.left_join_keys: list[int]
    - JoinOpOutputs.right_join_keys: list[int]
    - JoinOpOutputs.cost: float

- nv.ops.reduce(input_data: DataFrame, user_instruction: str, input_column: str, strategy: str = "plain") -> ReduceOpOutputs
  - Parameters:
    - input_data: pandas.DataFrame containing the column to aggregate over.
    - user_instruction: str — structural instruction that names the input column and the target attribute to extract.
    - input_column: str — SINGLE column name (string) to present to the LLM as the data source.
    - strategy: str = "plain" — prompting strategy (default "plain").
  - Returns: ReduceOpOutputs
    - ReduceOpOutputs.output: str | None — the aggregated answer (may be None).
    - ReduceOpOutputs.cost: float

Layer 2 — Golden Pipeline Examples

- TextQ (use text_docs; filter by question then reduce with guards)
```python
# TextQ example: answer a question using the provided text passages.
# Runtime vars available: pd, nv, text_docs, question, AGG_ANSWER_INSTRUCTION

# 1. Build DataFrame of text passages
df_text = pd.DataFrame(text_docs)  # fields include: 'doc_id', 'text_content', 'question'

# 2. Filter text passages to the ones matching the query (use the 'question' column to match)
filter_res = nv.ops.filter(
    df_text,
    f"Keep rows whose 'question' field matches: {question}",
    input_columns=["question"],
)
df_text_filtered = df_text[filter_res.output].reset_index(drop=True)

# 3. Reduce: pick best available text input (no join in this simple TextQ flow)
reduce_instr = (
    "From the text in the 'text_content' column, extract the short factual answer requested by the question. "
    f"{AGG_ANSWER_INSTRUCTION}"
)

if len(df_text_filtered) > 0:
    reduce_target = df_text_filtered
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

# result_ds contains the final answer record
result_ds
```

- ImageQ (direct reduce over image_content_b64; no filter required)
```python
# ImageQ example: answer a question using the provided image bytes.
# Runtime vars available: pd, nv, image_docs, question, AGG_ANSWER_INSTRUCTION

# 1. Build DataFrame of image documents
df_images = pd.DataFrame(image_docs)  # fields include: 'doc_id', 'title', 'url', 'image_content_b64', 'question'

# For ImageQ, prefer calling reduce directly over the image bytes column.
if len(df_images) == 0:
    result_ds = pd.DataFrame([{"answer": ""}])
else:
    reduce_res = nv.ops.reduce(
        df_images,
        f"From the image bytes in the 'image_content_b64' column, extract the visual fact requested by the question. {AGG_ANSWER_INSTRUCTION}",
        input_column="image_content_b64",
    )
    answer = reduce_res.output if reduce_res.output is not None else ""
    result_ds = pd.DataFrame([{"answer": answer}])

# result_ds contains the final answer record
result_ds
```

- TableQ (table rows + text passages; semantic join on 'question', clamp indices, reduce with join-fallback)
```python
# TableQ example: use table rows and text passages together.
# Runtime vars available: pd, nv, table_rows, text_docs, question, AGG_ANSWER_INSTRUCTION

# 1. Build DataFrames
df_table = pd.DataFrame(table_rows)  # DYNAMIC schema, guaranteed 'question' column exists
df_text = pd.DataFrame(text_docs)    # fields: 'doc_id', 'text_content', 'question'

# 2. Filter text passages to the question (text-side filtered DS used as join fallback)
filter_res = nv.ops.filter(
    df_text,
    f"Keep rows whose 'question' field matches: {question}",
    input_columns=["question"],
)
df_text_filtered = df_text[filter_res.output].reset_index(drop=True)

# 3. Semantic join: ask whether each text row provides info needed for the table rows' question.
join_res = nv.ops.join(
    left_data=df_table,
    right_data=df_text,
    user_instruction="Does the right-side text passage provide information relevant to the left-side table row's question?",
    left_on="question",
    right_on="question",
)

# 4. Clamp join indices and build df_joined exactly as required (avoid out-of-bounds & duplicate columns).
_l = [i for i in join_res.left_join_keys  if 0 <= i < len(df_table)]
_r = [i for i in join_res.right_join_keys if 0 <= i < len(df_text)]
_n = min(len(_l), len(_r))

if _n == 0:
    # No matches — build an empty joined frame with predictable columns.
    df_joined = pd.DataFrame(
        columns=list(df_table.columns) + [c + "_r" for c in df_text.columns]
    )
else:
    left_part  = df_table.iloc[_l[:_n]].reset_index(drop=True)
    right_part = df_text.iloc[_r[:_n]].reset_index(drop=True)
    # Rename right-side columns that collide with left to keep reduce.input_column unambiguous
    right_part = right_part.rename(
        columns={c: c + "_r" for c in right_part.columns if c in left_part.columns}
    )
    df_joined = pd.concat([left_part, right_part], axis=1)

# 5. Reduce: use the join result if available; otherwise fall back to filtered text, then all text.
# The reducer instruction must be the SAME for all candidate inputs; we extract from 'text_content' (present in df_joined as the right-side text column).
reduce_instr = (
    "From the text in the 'text_content' column, extract the concise answer required by the question. "
    f"{AGG_ANSWER_INSTRUCTION}"
)

# Choose reduce_target in priority order: df_joined, df_text_filtered, df_text
if len(df_joined) > 0:
    reduce_target = df_joined
elif len(df_text_filtered) > 0:
    reduce_target = df_text_filtered
elif len(df_text) > 0:
    reduce_target = df_text
else:
    reduce_target = None

# 6. Run reduce with guard for empty inputs and guard the output
if reduce_target is None or len(reduce_target) == 0:
    result_ds = pd.DataFrame([{"answer": ""}])
else:
    # When reduce_target is df_joined, ensure the reducer sees the right-side text column name.
    # If df_joined came from a successful join where right-side 'text_content' did not collide, the column is 'text_content'.
    # For safety, prefer 'text_content' (exists in df_text and df_text_filtered) — df_joined will have it from the right if present.
    input_col = "text_content"
    if input_col not in reduce_target.columns:
        # If the joined right-side text was renamed due to collision, try the renamed variant.
        if "text_content_r" in reduce_target.columns:
            input_col = "text_content_r"
        else:
            # As a last resort, fall back to any column that contains textual context; but here we keep it simple and return empty.
            result_ds = pd.DataFrame([{"answer": ""}])
            input_col = None

    if input_col is None:
        pass  # result_ds already set to empty
    else:
        reduce_res = nv.ops.reduce(
            reduce_target,
            reduce_instr,
            input_column=input_col,
        )
        answer = reduce_res.output if reduce_res.output is not None else ""
        result_ds = pd.DataFrame([{"answer": answer}])

# result_ds contains the final answer record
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