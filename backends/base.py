"""
Backend adapter interface for gen_reference.py.

Each backend (pz, langchain, dspy, ...) implements a subclass of BackendAdapter
that provides backend-specific logic for:
  - Building the exec() namespace for DAG verification
  - Running pipelines for E2E verification
  - Loading test samples for golden example verification
  - Resolving data context for test samples
  - Providing documentation crawl URLs
"""
from abc import ABC, abstractmethod


class BackendAdapter(ABC):
    """Abstract backend adapter — one implementation per target framework."""

    # -- Compilation support ------------------------------------------------

    @abstractmethod
    def get_planning_hints(self) -> list[str]:
        """
        Return backend-specific planning hints injected into Phase A
        (semantic planning).  These guide the LLM to generate action plans
        that are compatible with this backend's constraints.

        Return an empty list if the backend has no special planning rules.
        """

    @abstractmethod
    def get_reference_doc(self) -> str:
        """
        Return the full reference document used as the Phase B system prompt.
        This should contain API signatures, golden examples, and constraints
        that the code-generation LLM needs to produce correct backend code.
        """

    # -- DAG verification --------------------------------------------------

    @abstractmethod
    def build_namespace(
        self, resolved_context: dict, question: str,
        implicit_subjects: list = None,
    ) -> dict:
        """
        Build the Python namespace dict used by ``exec(code)`` during
        DAG construction and verification.

        Must include all variables / imports that generated code expects
        (e.g. the framework module, data source lists, helper functions).
        """

    # -- Exec patching -------------------------------------------------------

    from contextlib import contextmanager

    @contextmanager
    def pipeline_exec_context(self):
        """
        Context manager that applies any backend-specific patches before
        ``exec(code, namespace)`` and restores them afterwards.

        Default is a no-op.  Override in backend adapters to transparently
        inject backend boilerplate (e.g. auto-schema injection for PZ).
        """
        yield

    # -- Result execution ---------------------------------------------------

    def execute(self, result):
        """
        Execute the pipeline result and return a pandas DataFrame.

        For lazy backends (PZ): calls result.run() and converts to DataFrame.
        For eager backends (LOTUS): returns the DataFrame as-is.

        Override in subclasses.
        """
        raise NotImplementedError("Subclass must implement execute()")

    # -- Documentation crawling --------------------------------------------

    def get_doc_urls(self, base_url: str) -> list[str] | None:
        """
        Return a list of full URLs to crawl for this backend, or ``None``
        to fall back to fetching *base_url* only.

        Default returns ``None`` (single-page crawl).
        """
        return None
