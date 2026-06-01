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
