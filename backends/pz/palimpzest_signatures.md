## API Signatures (Palimpzest)

- `dataset.sem_filter(filter: str, depends_on: str | list[str] | None = None)` -> Dataset
- `dataset.sem_join(other: Dataset, condition: str, depends_on: str | list[str] | None = None)` -> Dataset
- `dataset.sem_agg(col: dict, agg: str, depends_on: str | list[str] | None = None)` -> Dataset