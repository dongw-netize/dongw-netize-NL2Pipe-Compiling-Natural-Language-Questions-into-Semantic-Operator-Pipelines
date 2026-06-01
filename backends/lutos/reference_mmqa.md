Layer 1 — API Signatures (LOTUS)
- df.sem_filter(user_instruction: str, default: bool = True) -> DataFrame
  - user_instruction: Natural-language predicate string that must include at least one column placeholder (e.g., "{text_content}", "{title}", "{question}"). Filters rows where the predicate holds.
  - default: bool — default return value when parsing fails.

- df.sem_join(other: DataFrame, join_instruction: str, how: str = "inner") -> DataFrame
  - other: DataFrame — the right-hand dataframe to join with.
  - join_instruction: Natural-language join predicate. Must include column placeholders from the left and/or right frames (you may use ":left" and ":right" suffixes as in examples, e.g., "{title:left}" or "{question:right}").
  - how: str — join type (default "inner").

- df.sem_agg(user_instruction: str, group_by: list[str] | None = None) -> DataFrame
  - user_instruction: Natural-language aggregation instruction. Must include at least one column placeholder that should be made visible to the model (e.g., "{text_content}", "{title}", "{question}").
  - group_by: optional list of column names to group by (use when performing grouped aggregation).
  - Note: aggregated outputs are stored on the result DataFrame as df._output; the primary result is typically df._output[0].

Layer 2 — Golden Pipeline Examples
(Each example is runnable using the provided runtime namespace variables: pd, lotus, table_rows, text_docs, image_docs, question)

1) Compose(TextQ,TableQ)
```python
# Compose(TextQ,TableQ)
# Use both text_docs and table_rows: filter relevant passages and table rows, join, then aggregate to a final answer.

df_text = pd.DataFrame(text_docs)      # fields: ['doc_id','text_content','question']
df_table = pd.DataFrame(table_rows)    # dynamic columns + guaranteed 'question'

# Keep only passages that likely answer the question (references text_content)
df_text = df_text.sem_filter("{text_content} contains the answer to the question: {question}")

# Narrow table rows to ones relevant to the question (use guaranteed 'question' field)
df_table = df_table.sem_filter("{question} is relevant to the question")

# Join the filtered passages with the filtered table rows to bring text evidence and the table row together
joined = df_text.sem_join(df_table, "Does {text_content:left} answer the table row about {question:right}?")

# Aggregate joined rows into a concise final answer using both {text_content} and the table's {question} placeholder
result = joined.sem_agg("Using {text_content} and the table row for {question}, provide a concise factual answer to {question}.")
print(result._output[0])
```

2) Compose(ImageQ,TableQ)
```python
# Compose(ImageQ,TableQ)
# Use image_docs and table_rows: filter images and table rows, join them, then aggregate an answer.

df_images = pd.DataFrame(image_docs)   # fields include ['doc_id','title','url','image_content_b64','question']
df_table = pd.DataFrame(table_rows)

# Filter images for those that contain visual evidence for the question (references 'title')
df_images = df_images.sem_filter("{title} contains visual evidence relevant to {question}")

# Filter table rows to keep only rows relevant to the question (use 'question')
df_table = df_table.sem_filter("{question} is relevant to the question")

# Join images with table rows so the model sees both the image title and the table row together
joined = df_images.sem_join(df_table, "Image titled {title:left} provides evidence for the table row about {question:right}")

# Aggregate to produce the final short answer using image title and the table row's 'question' context
result = joined.sem_agg("Using the image title {title} and the matching table row {question}, give a short factual answer to {question}.")
print(result._output[0])
```

3) TableQ
```python
# TableQ
# Answer the question using only table_rows. Filter table rows then aggregate into a short answer.

df_table = pd.DataFrame(table_rows)    # dynamic columns + 'question'

# Filter rows likely to contain the answer (must include a column placeholder; use the guaranteed {question})
filtered = df_table.sem_filter("{question} is the table row that contains the answer to {question}")

# Aggregate over the filtered table rows to extract a concise answer; include {question} so the model sees the prompt context
agg = filtered.sem_agg("From the filtered table rows for {question}, produce a concise factual answer to {question}.")
print(agg._output[0])
```

4) ImageListQ
```python
# ImageListQ
# Inspect a list of images to select or compare which images best match the question.

df_images = pd.DataFrame(image_docs)   # fields: ['doc_id','title','url','image_content_b64','question']

# Keep images that look relevant to the question (reference {title})
candidates = df_images.sem_filter("{title} depicts content relevant to {question}")

# Aggregate the candidate image titles/urls into a short ranked list answering the question
out = candidates.sem_agg("From the candidate images' {title} and {url}, list (in order) which images best answer {question}.")
print(out._output[0])
```

5) TextQ
```python
# TextQ
# Use text_docs only: filter passages that answer the question, then aggregate to the final short answer.

df_text = pd.DataFrame(text_docs)      # fields: ['doc_id','text_content','question']

# Filter to passages that contain the answer (must reference {text_content})
relevant = df_text.sem_filter("{text_content} directly answers the question: {question}")

# Aggregate the relevant passages into a single short factual answer (references {text_content})
answer = relevant.sem_agg("Based on {text_content}, provide the concise factual answer to: {question}.")
print(answer._output[0])
```

6) ImageQ
```python
# ImageQ
# Use a single image (from image_docs) as primary evidence: filter then aggregate to produce the answer.

df_images = pd.DataFrame(image_docs)   # fields: ['doc_id','title','url','image_content_b64','question']

# Filter to the image that contains the answer (reference {title} and/or {image_content_b64})
img_row = df_images.sem_filter("{title} contains the visual answer to {question}")

# Aggregate the selected image row into a short answer; include {title} and {image_content_b64} placeholders so the model can use both
ans = img_row.sem_agg("Using the image titled {title} (and its visual content {image_content_b64}), return the short answer to {question}.")
print(ans._output[0])
```

7) Compare(Compose(TableQ,ImageQ),TableQ)
```python
# Compare(Compose(TableQ,ImageQ),TableQ)
# Build two sub-answers:
#   A = composed Table+Image subquestion (use table_rows + image_docs)
#   B = table-only subquestion (use table_rows)
# Then compare A vs B and return which is larger/equal/different (final short comparison).

df_table = pd.DataFrame(table_rows)    # dynamic columns + 'question'
df_images = pd.DataFrame(image_docs)   # fields include 'title','image_content_b64','question'

# Subquestion A (Compose Table + Image)
table_A = df_table.sem_filter("{question} is relevant for the first comparison")
images_A = df_images.sem_filter("{title} provides image evidence for {question}")
joined_A = images_A.sem_join(table_A, "Does image titled {title:left} support the table row about {question:right}?")
agg_A = joined_A.sem_agg("From {title} and the matching table row {question}, extract the single short value to compare with the other table-only value.")
val_A = agg_A._output[0]

# Subquestion B (Table-only)
table_B = df_table.sem_filter("{question} is relevant for the second comparison")
agg_B = table_B.sem_agg("From the filtered table rows for {question}, extract the single short value to compare.")
val_B = agg_B._output[0]

# Final compare (use pandas to assemble both results and produce a concise verdict)
compare_df = pd.DataFrame({"subA": [val_A], "subB": [val_B], "question": [question]})
# Use sem_agg to ask the model to compare the two values (must reference at least one column; reference subA/subB)
final = compare_df.sem_agg("Compare {subA} (from image+table) and {subB} (from table): state whether they are equal, or which is greater, and provide a one-line justification for {question}.")
print(final._output[0])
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