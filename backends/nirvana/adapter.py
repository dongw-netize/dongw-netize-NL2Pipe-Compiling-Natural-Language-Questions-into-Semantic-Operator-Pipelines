"""
Nirvana backend adapter.

Provides all Nirvana-specific logic that smart_mapper.py and gen_reference.py
delegate to via the BackendAdapter interface.

Nirvana supports both eager (nv.ops.*) and lazy (nv.DataFrame) execution.
We use the eager functional API for simplicity, similar to how LOTUS adapter works.

Key differences from LOTUS:
  - Operators use `input_columns=[...]` (list) instead of `{col}` in instruction strings
  - Join uses `left_on="col"` / `right_on="col"` instead of `{col:left}` / `{col:right}`
  - Aggregation is `nv.ops.reduce()` instead of `sem_agg()`
  - Results are dataclass objects (e.g. ReduceOpOutputs.output), not DataFrames
"""
import copy
from pathlib import Path
from contextlib import contextmanager

from backends.base import BackendAdapter

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_NIRVANA_DIR = Path(__file__).resolve().parent
_ref_cache: dict = {}

_AGG_ANSWER_INSTRUCTION = (
    "Output ONLY the final answer value — no parentheses, no IDs, no explanations, "
    "no extra context. The answer must be the shortest phrase that fully answers the question. "
    "Do NOT add supporting details, citations, or multiple answers. "
    "If multiple values match, return ONLY the single best answer."
)


class NirvanaAdapter(BackendAdapter):
    """Backend adapter for the Nirvana semantic operator framework."""

    def __init__(self, dataset: str = "mmqa", model: str = "gpt-5-mini"):
        self._dataset = dataset
        self._model = model

    # -- Compilation support ------------------------------------------------

    def get_planning_hints(self) -> list[str]:
        return [
            "If a data source has only 1 item (e.g. 1 text passage), do NOT filter it — "
            "skip directly to extract/aggregate. Filtering a single item can only eliminate it.",
            "For TEXT filters: use ONLY entity names joined by OR. Never use AND or complex conditions. "
            "Example: 'Keep passages that mention Star Wars OR George Lucas'. "
            "BAD: 'Keep passages about who directed Star Wars' (too specific). "
            "The downstream operators will handle precise extraction.",
            "For IMAGE filters: use BROAD relevance criteria. "
            "GOOD: 'Keep images related to <topic>'. "
            "BAD: 'Keep images showing <very specific detail>'.",
        ]

    def get_reference_doc(self) -> str:
        key = self._dataset
        if key not in _ref_cache:
            ref_path = _NIRVANA_DIR / f"reference_{self._dataset}.md"
            if not ref_path.exists():
                raise FileNotFoundError(
                    f"Reference doc not found: {ref_path}. "
                    f"Run gen_reference.py with --backend nirvana first."
                )
            _ref_cache[key] = ref_path.read_text(encoding="utf-8")
        return _ref_cache[key]

    # -- Code execution -----------------------------------------------------

    @contextmanager
    def pipeline_exec_context(self):
        """Configure Nirvana LLM backbone before exec() and patch temperature issue."""
        import nirvana as nv
        import os

        nv.configure_llm_backbone(
            model_name=self._model,
            api_key=os.getenv("OPENAI_API_KEY"),
        )

        # gpt-5-mini doesn't support temperature in the Responses API.
        # We patched Nirvana's llm_backbone.py to skip temperature when it's None.
        # Just set it to None here.
        from nirvana.ops.base import BaseOperation
        client = BaseOperation.llm
        if client:
            client.config.temperature = None
        yield

    def build_namespace(
        self, resolved_context: dict, question: str,
        implicit_subjects: list = None,
    ) -> dict:
        import pandas as pd
        import nirvana as nv
        from nirvana import ImageDtype

        image_docs = copy.deepcopy(resolved_context.get("image_docs", []))

        # Convert image columns to ImageDtype so Nirvana sends them to LLM as vision input.
        #
        # IMPORTANT: Nirvana's ImageArray.__init__ stores values verbatim without calling
        # load_image(), and its FilterPrompter/MapPrompter put the cell value directly
        # into OpenAI's {"type": "input_image", "image_url": val} payload. OpenAI's
        # Responses API requires image_url to be a full URL or a data URI
        # ("data:image/png;base64,..."), not a naked base64 string. If we only cast
        # dtype, the naked base64 goes straight to the API and triggers:
        #   Error code: 400 - Invalid 'input[*].content[*].image_url'
        # which Nirvana's llm_backbone.__call__ swallows and then crashes with
        #   UnboundLocalError: cannot access local variable 'llm_output'
        #
        # Fix: prepend the "data:image/png;base64," prefix to every non-empty cell
        # BEFORE casting to ImageDtype. Idempotent — skips values that already have
        # a scheme ("data:", "http", "s3:").
        def _ensure_data_uri(val):
            if not isinstance(val, str) or not val:
                return val
            if val.startswith(("data:image", "http://", "https://", "s3://")):
                return val
            return "data:image/png;base64," + val

        if isinstance(image_docs, list) and image_docs:
            df = pd.DataFrame(image_docs)
            for col in ("image_content_b64", "image"):
                if col in df.columns and df[col].astype(str).str.len().gt(0).any():
                    df[col] = df[col].map(_ensure_data_uri)
                    df[col] = df[col].astype(ImageDtype())
            image_docs = df

        ns = {
            "pd": pd,
            "nv": nv,
            "table_rows": copy.deepcopy(resolved_context.get("table_rows", [])),
            "text_docs": copy.deepcopy(resolved_context.get("text_docs", [])),
            "image_docs": image_docs,
            "question": question,
            "AGG_ANSWER_INSTRUCTION": _AGG_ANSWER_INSTRUCTION,
        }
        return ns

    # -- Result execution ---------------------------------------------------

    def execute(self, result):
        """Nirvana eager results are already executed. Return as-is."""
        import pandas as pd
        if isinstance(result, pd.DataFrame):
            return result
        raise TypeError(
            f"Nirvana adapter expected a pandas DataFrame, got {type(result)}"
        )

    # -- Documentation crawling --------------------------------------------

    def get_doc_urls(self, base_url: str) -> list[str] | None:
        return None
