"""
LOTUS backend adapter.

Provides all LOTUS-specific logic that smart_mapper.py and gen_reference.py
delegate to via the BackendAdapter interface.

Key difference from PZ: LOTUS operators are EAGER (execute immediately on
pandas DataFrames). There is no lazy DAG or .run() step.
"""
import copy
from pathlib import Path

from backends.base import BackendAdapter

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_LUTOS_DIR = Path(__file__).resolve().parent
_ref_cache: dict = {}

# Same answer suffix used by PZ — backend-agnostic instruction for concise answers
_AGG_ANSWER_INSTRUCTION = (
    "Output ONLY the final answer value — no parentheses, no IDs, no explanations, "
    "no extra context. The answer must be the shortest phrase that fully answers the question. "
    "Do NOT add supporting details, citations, or multiple answers. "
    "If multiple values match, return ONLY the single best answer."
)


class LotusAdapter(BackendAdapter):
    """Backend adapter for the LOTUS semantic operator framework (pandas-based)."""

    def __init__(self, dataset: str = "mmqa", model: str = "gpt-5-mini"):
        """
        Args:
            dataset: Dataset name matching the config file stem
                     (e.g. "mmqa", "hybridqa", "tatqa").
            model:   LLM model name for lotus.settings (litellm format).
        """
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
            ref_path = _LUTOS_DIR / f"reference_{self._dataset}.md"
            if not ref_path.exists():
                raise FileNotFoundError(
                    f"Reference doc not found: {ref_path}. "
                    f"Run gen_reference.py with --backend lutos first."
                )
            _ref_cache[key] = ref_path.read_text(encoding="utf-8")
        return _ref_cache[key]

    # -- Code execution (used by build_compiled_dataflow) -----------------

    def pipeline_exec_context(self):
        """Configure LOTUS settings before exec()."""
        import lotus
        from lotus.models import LM
        from contextlib import contextmanager

        @contextmanager
        def _ctx():
            lm = LM(model=self._model)
            lotus.settings.configure(lm=lm)
            yield

        return _ctx()

    def build_namespace(
        self, resolved_context: dict, question: str,
        implicit_subjects: list = None,
    ) -> dict:
        import pandas as pd
        import lotus
        from lotus.dtype_extensions import ImageDtype

        image_docs = copy.deepcopy(resolved_context.get("image_docs", []))

        # Convert image columns to ImageDtype so LOTUS sends them to LLM as vision input
        if isinstance(image_docs, list) and image_docs:
            df = pd.DataFrame(image_docs)
            for col in ("image_content_b64", "image"):
                if col in df.columns and df[col].astype(str).str.len().gt(0).any():
                    df[col] = df[col].astype(ImageDtype())
            image_docs = df

        ns = {
            "pd": pd,
            "lotus": lotus,
            "table_rows": copy.deepcopy(resolved_context.get("table_rows", [])),
            "text_docs": copy.deepcopy(resolved_context.get("text_docs", [])),
            "image_docs": image_docs,
            "question": question,
        }
        return ns

    # -- Result execution ---------------------------------------------------

    def execute(self, result):
        """LOTUS results are already executed (eager). Just return as-is."""
        import pandas as pd
        if isinstance(result, pd.DataFrame):
            return result
        raise TypeError(
            f"LOTUS adapter expected a pandas DataFrame, got {type(result)}"
        )

    # -- Documentation crawling --------------------------------------------

    def get_doc_urls(self, base_url: str) -> list[str] | None:
        from urllib.parse import urlparse

        parsed = urlparse(base_url)
        domain = parsed.netloc

        if "lotus-ai.readthedocs.io" in domain:
            base = f"{parsed.scheme}://{parsed.netloc}"
            return [
                base + "/en/latest/examples.html",
                base + "/en/latest/sem_filter.html",
                base + "/en/latest/sem_join.html",
                base + "/en/latest/sem_agg.html",
            ]
        return None
