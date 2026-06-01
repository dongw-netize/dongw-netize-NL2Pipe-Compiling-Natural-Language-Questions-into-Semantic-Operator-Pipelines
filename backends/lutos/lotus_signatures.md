## API Signatures (LOTUS)

- `df.sem_filter(user_instruction: str, default: bool = True)` -> DataFrame
- `df.sem_join(other: DataFrame, join_instruction: str, how: str = "inner")` -> DataFrame
- `df.sem_agg(user_instruction: str, group_by: list[str] | None = None)` -> DataFrame

Note: `sem_agg` aggregate result is always accessed via `df._output[0]`.
