Layer 1 — API Signatures (LOTUS)
- df.sem_filter(user_instruction: str, default: bool = True) -> DataFrame
  - user_instruction: Natural-language predicate that must include at least one column placeholder like {column_name}. LOTUS evaluates the predicate per row to keep matching rows.
  - default: Fallback boolean used when parsing fails (default True).
  - Returns: DataFrame of rows that satisfy the predicate.

- df.sem_join(other: DataFrame, join_instruction: str, how: str = "inner") -> DataFrame
  - other: The right-side DataFrame to join with.
  - join_instruction: Natural-language join predicate that must reference column placeholders from both inputs (e.g., {LeftCol:left}, {RightCol:right}).
  - how: Join type (default "inner").
  - Returns: DataFrame with joined rows satisfying the semantic predicate.

- df.sem_agg(user_instruction: str, group_by: list[str] | None = None) -> DataFrame
  - user_instruction: Natural-language aggregation instruction that must include column placeholders for any columns the LLM needs to see (e.g., {text_content}, {title}). Aggregation output is stored in df._output[0].
  - group_by: Optional list of column names to group by before aggregation.
  - Returns: DataFrame; aggregated outputs are accessible via df._output (e.g., df._output[0]).

Layer 2 — Golden Pipeline Examples

1) TextQ — select the relevant text passage and produce a concise answer
```python
# text_docs, question, pd, lotus are provided in the runtime namespace
# Build a DataFrame from resolver-provided text documents, filter passages relevant to the user question,
# then aggregate into a final short answer. Instructions MUST include column placeholders (e.g., {text_content}).

df_text = pd.DataFrame(text_docs)

# Keep passages whose {text_content} likely contains an answer to the external question variable `question`
filtered_text = df_text.sem_filter(
    user_instruction=f"{{text_content}} contains the answer to the question: \"{question}\""
)

# Aggregate the filtered passage(s) into a single concise answer using the {text_content} field
result_df = filtered_text.sem_agg(
    user_instruction=f"Answer the question \"{question}\" using only the information in {{text_content}}. Provide a single concise answer."
)

# sem_agg output is stored at df._output[0]
print(result_df._output[0])
```

2) ImageQ — pick the image relevant to the question and answer using image fields
```python
# image_docs, question, pd, lotus are provided in the runtime namespace
# Create DataFrame from image docs, filter to the image tied to the question, then aggregate to produce the answer.
# Instructions reference image fields (e.g., {title}, {image_content_b64}).

df_img = pd.DataFrame(image_docs)

# Narrow to the image row(s) relevant to the question (must reference at least one column placeholder)
filtered_img = df_img.sem_filter(
    user_instruction=f"{{title}} or the visible contents in {{image_content_b64}} are relevant to the question: \"{question}\""
)

# Ask the model to answer the user question using the image fields passed in ({title}, {image_content_b64})
result_img = filtered_img.sem_agg(
    user_instruction=f"Using the image titled {{title}} and the visible contents in {{image_content_b64}}, answer: \"{question}\". Provide a short, direct answer."
)

print(result_img._output[0])
```

3) TableQ — select rows associated with the question and aggregate into an answer
```python
# table_rows, question, pd, lotus are provided in the runtime namespace
# table_rows come from a DYNAMIC-schema source: only {question} is guaranteed.
# We MUST NOT hardcode any other column names. We therefore filter by {question} and aggregate.
# All operator instructions include the guaranteed placeholder {question}.

df_table = pd.DataFrame(table_rows)

# Keep only rows returned by the resolver for this query (match the guaranteed {question} column to the external question)
filtered_table = df_table.sem_filter(
    user_instruction=f"{{question}} is the same query as: \"{question}\""
)

# Aggregate the rows tied to {question} into a concise answer.
# Note: because table schemas are dynamic, we only reference the guaranteed {question} placeholder here.
result_table = filtered_table.sem_agg(
    user_instruction=f"Based on the rows associated with {{question}}, answer: \"{question}\". Provide a concise answer and indicate which rows support it."
)

print(result_table._output[0])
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