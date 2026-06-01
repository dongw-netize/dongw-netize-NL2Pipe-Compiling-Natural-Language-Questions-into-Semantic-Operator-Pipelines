Layer 1: API Signatures (LOTUS)
- df.sem_filter(user_instruction: str, default: bool = True) -> DataFrame
  - user_instruction: Natural-language predicate string that must include at least one column placeholder in {column_name} form. Filters rows that satisfy the predicate.
  - default: Boolean fallback value to use when parsing or classification fails.

- df.sem_join(other: DataFrame, join_instruction: str, how: str = "inner") -> DataFrame
  - other: The right-side DataFrame to join with.
  - join_instruction: Natural-language join predicate describing how rows from the left and right DataFrames should be paired. Must include column placeholders; you can use "{ColName:left}" and "{ColName:right}" to specify which side a column belongs to.
  - how: Join type (default "inner").

- df.sem_agg(user_instruction: str, group_by: list[str] | None = None) -> DataFrame
  - user_instruction: Natural-language aggregation instruction that must include column placeholders for every column whose data is required to produce the answer.
  - group_by: Optional list of column names to perform group-wise aggregation.
  - Note: sem_agg aggregate output is accessed via df._output[0].

Layer 2: Golden Pipeline Examples

TextQ — answerable from text passages only
```python
# TextQ: use text_docs only. Assumes pd, lotus, text_docs, question exist and lotus is pre-configured.
# 1) Build a DataFrame of text passages
text_df = pd.DataFrame(text_docs)  # fields: 'doc_id', 'text_content', 'question'

# 2) Filter passages that directly answer the question (instruction must include at least one {column} placeholder)
filtered_text = text_df.sem_filter(
    user_instruction = "{text_content} answers the question: {question}"
)

# 3) Aggregate filtered passages into a single short answer
answer_df = filtered_text.sem_agg(
    user_instruction = "Using the provided {text_content} passages, give a short, extractive answer to the question: {question}"
)

# 4) Final answer (sem_agg stores result in _output[0])
print(answer_df._output[0])
```

TableQ — answerable from table row(s) only (dynamic table schema)
```python
# TableQ: use table_rows only. Assumes pd, lotus, table_rows, question exist and lotus is pre-configured.
# table_rows is dynamic-schema: do NOT hardcode column names. Inspect columns and build placeholder references dynamically.

table_df = pd.DataFrame(table_rows)  # dynamic columns, guaranteed to include 'question' and 'row_index'

# Build placeholder string that references every column present so the model sees all table data.
cols = list(table_df.columns)
cols_placeholders = " | ".join("{" + col + "}" for col in cols)  # e.g. "{col_2019} | {domestic} | {question}"

# 1) Filter to rows that likely contain the answer (instruction must include placeholders)
filter_instruction = "Keep rows that answer: {question}. Consider these row fields: " + cols_placeholders
filtered_table = table_df.sem_filter(user_instruction = filter_instruction)

# 2) Aggregate the filtered table rows to extract the exact cell (referencing all columns)
agg_instruction = (
    "From the filtered rows and using these fields: " + cols_placeholders +
    ", return the single cell value that directly answers the question: {question}. Respond with only the answer."
)
result_df = filtered_table.sem_agg(user_instruction = agg_instruction)

print(result_df._output[0])
```

Compose(TextQ,TableQ) — combine text passages and table rows
```python
# Compose: combine evidence from text_docs and table_rows.
# Assumes pd, lotus, text_docs, table_rows, question exist and lotus is pre-configured.

# 1) Build DataFrames
text_df = pd.DataFrame(text_docs)    # fields: 'doc_id', 'text_content', 'question'
table_df = pd.DataFrame(table_rows)  # dynamic columns, includes 'question' and 'row_index'

# 2) Filter each source separately (reduce inputs before sem_join)
text_filtered = text_df.sem_filter(
    user_instruction = "{text_content} is relevant to answering: {question}"
)

# reference all table columns dynamically so the LLM can see table cell values for downstream steps
table_cols = list(table_df.columns)
table_cols_placeholders = " | ".join("{" + c + "}" for c in table_cols)

table_filtered = table_df.sem_filter(
    user_instruction = "Keep rows that may answer: {question}. Consider these fields: " + table_cols_placeholders
)

# 3) Join filtered text passages to filtered table rows.
# Build a join_instruction that references left-side text_content and all right-side table columns.
right_placeholders = " ".join("{" + c + ":right}" for c in table_cols)
join_instruction = (
    "Combine the left passage {text_content:left} with the right table row fields " + right_placeholders +
    ". Use the passage to identify which table cell answers the question {question:left}. If the passage clarifies a specific cell value, return that joined pair (passage + table cell)."
)

joined = text_filtered.sem_join(table_filtered, join_instruction = join_instruction, how = "inner")

# 4) Aggregate the joined evidence into the final concise answer (include all columns used)
joined_cols = list(joined.columns)
joined_placeholders = " ".join("{" + c + "}" for c in joined_cols)
final_answer = joined.sem_agg(
    user_instruction = "Using the joined evidence ({text_content} and table fields: " + joined_placeholders +
                       "), provide a concise answer to: {question}. Respond with only the answer."
)

print(final_answer._output[0])
```

## Runtime Namespace

Available variables in the execution namespace:
`pd`, `lotus`, `table_rows`, `text_docs`, `image_docs`, `question`

Variable formats (use these directly, do NOT create your own data):
- `table_rows`: `list[dict]` — each dict has column names as keys, already includes "question" field
- `text_docs`: `list[dict]` — fields matching dataset config, plus "question"
- `image_docs`: `list[dict]` — fields matching dataset config, plus "question"
- `pd`: the pandas module (already imported)
- `lotus`: the lotus module (already imported, settings pre-configured)

Do NOT import anything.

## Critical Constraints

1. All operator instructions MUST reference at least one column using `{column_name}` syntax.
   LOTUS will raise an error if no `{column_name}` is found in the instruction string.
   GOOD: `df.sem_filter("{role} is 'Mr. Simms'")`
   BAD:  `df.sem_filter("Keep rows where role is 'Mr. Simms'")`

2. When using sem_join, filter both input DataFrames first to keep only relevant rows.
   LOTUS sem_join sends full row content to the LLM for every pair of rows —
   with many or long text passages, this will exceed the LLM token limit.

3. Column references ({column_name}) determine what data the LLM sees.
   LOTUS only passes the referenced columns' values to the LLM — unreferenced
   columns are invisible. For aggregation/extraction steps, you MUST include
   {col} references for ALL columns whose data is needed to produce the answer,
   not just the columns used for filtering.
   GOOD: `sem_agg("Return the {title} where {role} is 'Mr. Simms'")`
     → LLM sees both title AND role values → can answer
   BAD:  `sem_agg("Return the title where {role} is 'Mr. Simms'")`
     → LLM sees only role value → cannot see title → fails
   Check the Runtime Schema for available column names.