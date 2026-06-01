"""
Palimpzest (PZ) backend adapter.

Provides all PZ-specific logic that smart_mapper.py and gen_reference.py
delegate to via the BackendAdapter interface.
"""
import copy
from contextlib import contextmanager
from pathlib import Path

from backends.base import BackendAdapter

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_PZ_DIR = Path(__file__).resolve().parent
_ref_cache: dict = {}


class PZAdapter(BackendAdapter):
    """Backend adapter for the Palimpzest semantic pipeline framework."""

    def __init__(self, dataset: str = "mmqa"):
        """
        Args:
            dataset: Dataset name matching the config file stem
                     (e.g. "mmqa", "manymodalqa", "hybridqa").
                     Used to load the correct reference doc.
        """
        self._dataset = dataset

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
            ref_path = _PZ_DIR / f"reference_{self._dataset}.md"
            if not ref_path.exists():
                # Fallback to legacy path
                ref_path = _PROJECT_ROOT / "pz_reference_for_llm.md"
            _ref_cache[key] = ref_path.read_text(encoding="utf-8")
        return _ref_cache[key]

    # -- Code execution (used by build_compiled_dataflow) -----------------

    @contextmanager
    def pipeline_exec_context(self):
        """Patch MemoryDataset for auto-schema injection."""
        import palimpzest as pz
        from pz_compiler import _inject_schema

        _orig_md = pz.MemoryDataset

        def _auto_md(id, vals, **kwargs):
            ds = _orig_md(id=id, vals=vals, **kwargs)
            if vals and isinstance(vals[0], dict):
                _inject_schema(ds, list(vals[0].keys()))
            return ds

        pz.MemoryDataset = _auto_md
        try:
            yield
        finally:
            pz.MemoryDataset = _orig_md

    def build_namespace(
        self, resolved_context: dict, question: str,
        implicit_subjects: list = None,
    ) -> dict:
        import palimpzest as pz
        from pz_compiler import (
            _inject_schema,
            _compute_join_depends,
            _CP_AGG_ANSWER_INSTRUCTION,
        )

        ns = {
            "pz": pz,
            "table_rows": copy.deepcopy(resolved_context.get("table_rows", [])),
            "text_docs": copy.deepcopy(resolved_context.get("text_docs", [])),
            "image_docs": copy.deepcopy(resolved_context.get("image_docs", [])),
            "question": question,
            "_inject_schema": _inject_schema,
            "_compute_join_depends": _compute_join_depends,
            "AGG_ANSWER_INSTRUCTION": _CP_AGG_ANSWER_INSTRUCTION,
        }
        # Legacy: only include implicit_subjects when explicitly provided (HC path)
        if implicit_subjects:
            from pz_compiler import _strip_implicit_subjects
            ns["implicit_subjects"] = implicit_subjects
            ns["_strip_implicit_subjects"] = _strip_implicit_subjects
        return ns


    # -- Result execution ---------------------------------------------------

    def execute(self, result):
        """PZ is lazy — run the DAG and return a DataFrame."""
        output = result.run(max_quality=True)
        df = output.to_df(cols=["answer"])
        if df is not None and len(df) > 0 and "answer" in df.columns:
            return df
        return output.to_df()

    # -- Documentation crawling --------------------------------------------

    def get_doc_urls(self, base_url: str) -> list[str] | None:
        from urllib.parse import urlparse

        parsed = urlparse(base_url)
        domain = parsed.netloc
        base = f"{parsed.scheme}://{parsed.netloc}"

        known_pages = [
            "/docs/user-guide/dataset",
            "/docs/user-guide/operators/sem_map",
            "/docs/user-guide/operators/sem_filter",
            "/docs/user-guide/operators/sem_join",
            "/docs/user-guide/operators/sem_agg",
        ]

        if "palimpzest.org" in domain:
            return [base + page for page in known_pages]
        return None
