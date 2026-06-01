## API Signatures (Nirvana)

- `nv.ops.filter(input_data: DataFrame, user_instruction: str, input_columns: list[str], strategy: str = "plain")` -> FilterOpOutputs
  - FilterOpOutputs.output: list[bool] — one boolean per row (True = keep)
  - FilterOpOutputs.cost: float

- `nv.ops.join(left_data: DataFrame, right_data: DataFrame, user_instruction: str, left_on: str, right_on: str, how: str = "inner", strategy: str = "nest")` -> JoinOpOutputs
  - JoinOpOutputs.join_pairs: list[tuple] — matched (left_idx, right_idx) pairs
  - JoinOpOutputs.left_join_keys: list[int]
  - JoinOpOutputs.right_join_keys: list[int]
  - JoinOpOutputs.cost: float

- `nv.ops.reduce(input_data: DataFrame, user_instruction: str, input_column: str, strategy: str = "plain")` -> ReduceOpOutputs
  - ReduceOpOutputs.output: str — the aggregated answer
  - ReduceOpOutputs.cost: float