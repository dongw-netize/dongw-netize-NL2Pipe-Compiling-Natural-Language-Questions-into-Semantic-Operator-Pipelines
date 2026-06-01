Layer 1 — API Signatures (LOTUS)
- df.sem_filter(user_instruction: str, default: bool = True) -> DataFrame
  - user_instruction: Natural-language predicate expression that must reference at least one column using {column_name} syntax (e.g., "{text_content} mentions Paris").
  - default: Boolean used when parsing fails; rows with unknown predicate resolution default to this value.
  - Returns: DataFrame filtered to rows where the predicate holds. (Some LOTUS builds support additional optional args; the core signature above is guaranteed.)

- df.sem_join(other: DataFrame, join_instruction: str, how: str = "inner") -> DataFrame
  - other: The right-side DataFrame to join with. Per runtime constraints, filter both DataFrames first to keep only relevant rows.
  - join_instruction: Natural-language relation describing how to pair left and right rows. Must reference at least one column from each side using the left/right annotation (e.g., "{doc_id:left} supports a fact in {doc_id:right}" or "{text_content:left} helps prove {text_content:right}").
  - how: Join type (default "inner").
  - Returns: DataFrame of joined rows that satisfy the semantic relation.

- df.sem_agg(user_instruction: str, group_by: list[str] | None = None) -> DataFrame
  - user_instruction: Aggregation instruction that will be applied across rows; must reference any columns whose values the model needs (e.g., "{doc_id} and {text_content} together answer: {question}").
  - group_by: Optional list of column names to aggregate within groups.
  - Returns: DataFrame with aggregation results stored on df._output (e.g., df._output[0] for the primary aggregate).

Layer 2 — Golden Pipeline Examples

Bridge (multi-hop) — find an intermediate entity in one passage and use another passage to answer the question
```python
# Runtime variables available: pd, lotus, text_docs, question
# text_docs rows have columns: 'doc_id', 'text_content', 'question'

# Build DataFrame from runtime documents
df = pd.DataFrame(text_docs)

# Step 1: find passages that mention an intermediate entity needed to answer the question.
# Instruction must reference at least one column; include both text_content and question so the LLM sees context and the question.
intermediate_passages = df.sem_filter(
    "{text_content} mentions an entity or fact that is an intermediate step needed to answer: {question}"
)

# Step 2: filter original passages to keep only those likely to contain supporting facts (reduces token surface for the join).
support_passages = df.sem_filter(
    "{text_content} contains factual claims that could serve as supporting evidence to answer: {question}"
)

# Step 3: sem_join the two filtered sets to pair intermediate passages with supporting passages.
# join_instruction must reference left/right columns; include {doc_id:left}, {text_content:left}, {doc_id:right}, {text_content:right}, and {question}.
paired = intermediate_passages.sem_join(
    support_passages,
    "If {doc_id:left} provides an intermediate entity needed by {question}, then {doc_id:right} provides supporting facts about that entity based on {text_content:left} and {text_content:right} that help answer {question}",
    how="inner",
)

# Step 4: aggregate paired evidence into a final concise answer. sem_agg must reference all columns the LLM needs.
final = paired.sem_agg(
    "Using the paired passages' {doc_id} and {text_content}, provide a concise answer to the question: {question}. Cite which {doc_id} contributed each fact in one or two sentences."
)

# The aggregate result is in final._output[0]
print(final._output[0])
```

Comparison — compare a property of two entities found in different passages and answer which value holds / whether they match
```python
# Runtime variables available: pd, lotus, text_docs, question
# text_docs rows have columns: 'doc_id', 'text_content', 'question'

# Load documents into a DataFrame
df = pd.DataFrame(text_docs)

# Filter passages that likely discuss the first entity referenced in the question.
# The instruction must reference columns; include question to signal which entities to look for.
entity_a_passages = df.sem_filter(
    "{text_content} discusses the first entity mentioned in this question: {question}"
)

# Filter passages that likely discuss the second entity referenced in the question.
entity_b_passages = df.sem_filter(
    "{text_content} discusses the second entity mentioned in this question: {question}"
)

# sem_join the two filtered sets to produce candidate pairs for comparison.
# The join_instruction references left/right columns and the question so the model compares the requested property.
pairs = entity_a_passages.sem_join(
    entity_b_passages,
    "Compare the attribute asked in {question}: based on {text_content:left} (for {doc_id:left}) and {text_content:right} (for {doc_id:right}), state whether {doc_id:left} and {doc_id:right} share the same value for that attribute and briefly justify.",
    how="inner",
)

# sem_agg over the paired rows to produce one concise comparison answer that cites passages.
comparison_answer = pairs.sem_agg(
    "Given the paired {doc_id} and their {text_content}, produce a single concise answer to '{question}' that states the comparison result (yes/no or the differing values) and cite which {doc_id} supports each claim."
)

# Result in comparison_answer._output[0]
print(comparison_answer._output[0])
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