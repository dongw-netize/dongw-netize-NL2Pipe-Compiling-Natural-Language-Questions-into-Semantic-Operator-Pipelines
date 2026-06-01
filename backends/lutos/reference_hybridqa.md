Layer 1 — API Signatures (LOTUS)
- DataFrame.sem_filter(user_instruction: str, default: bool = True) -> DataFrame
  - user_instruction: Natural-language predicate string that must include at least one column placeholder in the form "{column_name}". LOTUS will evaluate the predicate per-row on the referenced columns.
  - default: Boolean default to use when parsing fails. (Default: True)
  - Returns: Filtered pandas.DataFrame containing rows that satisfy the predicate.

- DataFrame.sem_join(other: DataFrame, join_instruction: str, how: str = "inner") -> DataFrame
  - other: The right-hand pandas.DataFrame to join with.
  - join_instruction: Natural-language join predicate that must reference columns from both DataFrames using placeholders. Use explicit left/right annotations for clarity (e.g., "{col_left:left}" and "{col_right:right}").
  - how: Join type string (e.g., "inner"). (Default: "inner")
  - Returns: pandas.DataFrame containing joined rows that satisfy the join predicate.

- DataFrame.sem_agg(user_instruction: str, group_by: list[str] | None = None) -> DataFrame
  - user_instruction: Natural-language aggregation instruction that must include placeholders for every column whose values the LLM needs to see (e.g., "{col1}", "{text_content}").
  - group_by: Optional list of column names to group by before aggregation.
  - Returns: DataFrame whose aggregate outputs are stored in df._output (access the first aggregate with df._output[0]).

Layer 2 — Golden Pipeline Examples

Compose(TextQ,TableQ)
- Task pattern: identify candidate entity/row in the dynamic table, locate supporting passage(s) in text_docs, join filtered table rows and passages, then produce the short factual answer via semantic aggregation.
- Important: table_rows schema is DYNAMIC. The example below programmatically discovers a likely entity column (any column other than the guaranteed "question" and "row_index") and uses that column name when building LOTUS instruction strings. All LOTUS operator instructions include column placeholders (built at runtime) as required.

```python
# Compose(TextQ,TableQ) - golden pipeline example
# Runtime variables available: pd, lotus, table_rows, text_docs, question

# Convert resolver-provided lists into DataFrames
table_df = pd.DataFrame(table_rows)
text_df = pd.DataFrame(text_docs)

# Find a candidate entity column in the dynamic table schema.
# Guaranteed table columns: "question", "row_index". Pick the first other column as the entity column.
candidate_cols = [c for c in table_df.columns if c not in ("question", "row_index")]
if not candidate_cols:
    raise ValueError("No non-guaranteed columns found in table_rows; cannot identify entity column.")
entity_col = candidate_cols[0]  # will be used like "{<entity_col>}"

# 1) Filter the table to the row(s) that likely contain the entity answering the question.
#    Must include a column placeholder; build it programmatically to avoid hardcoding dynamic column names.
table_filter_instr = "{" + entity_col + "} is the entity (or row value) that answers the question: \"" + question + "\""
table_filtered = table_df.sem_filter(user_instruction=table_filter_instr, default=True)

if table_filtered.shape[0] == 0:
    # No candidate found in the table; print and exit gracefully.
    print("No candidate table rows found matching the question.")
else:
    # 2) Extract the top candidate entity value (use the first filtered row)
    entity_value = str(table_filtered.iloc[0][entity_col])

    # 3) Filter text passages to those that mention or support the candidate entity.
    #    text_docs has fixed schema: 'text_content' (and 'doc_id'). Reference {text_content}.
    text_filter_instr = "{text_content} mentions \"" + entity_value + "\""
    text_filtered = text_df.sem_filter(user_instruction=text_filter_instr, default=True)

    if text_filtered.shape[0] == 0:
        # If no supporting passage is found, still attempt to aggregate directly from the table candidate.
        joined = table_filtered.copy()
    else:
        # 4) sem_join the filtered table rows and the filtered text passages to combine evidence.
        #    Build a join instruction that references both the dynamic table column and the text column.
        join_instr = "{" + entity_col + ":left} appears in {text_content:right}"
        joined = table_filtered.sem_join(text_filtered, join_instruction=join_instr, how="inner")

    # 5) Produce the final short factual answer using semantic aggregation.
    #    The sem_agg instruction must reference every column the LLM needs; include both entity_col and text_content.
    agg_instr = "Using {" + entity_col + "} and {text_content}, give a concise factual answer to: \"" + question + "\""
    agg_df = joined.sem_agg(user_instruction=agg_instr, group_by=None)

    # sem_agg places the aggregate in agg_df._output[0]
    if hasattr(agg_df, "_output") and len(agg_df._output) > 0:
        print("Answer:", agg_df._output[0])
    else:
        print("Aggregation produced no output.")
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