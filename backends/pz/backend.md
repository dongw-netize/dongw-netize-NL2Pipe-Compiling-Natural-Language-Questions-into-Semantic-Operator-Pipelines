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


