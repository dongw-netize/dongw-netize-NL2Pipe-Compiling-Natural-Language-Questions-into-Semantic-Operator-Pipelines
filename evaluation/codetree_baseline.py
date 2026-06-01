# codetree_baseline.py
"""
CodeTree Baseline: Agent-guided tree search for pipeline code generation.

Based on: "CodeTree: Agent-guided Tree Search for Code Generation with Large
Language Models" (Li et al., Salesforce AI Research, arXiv 2411.04329)

Algorithm:
  1. Strategy Generation: LLM proposes multiple pipeline strategies
     (e.g. "filter+agg", "join+agg", "map+join+agg")
  2. Code Generation: For each strategy, generate executable pipeline code
  3. Execution Verification: exec() the code, check for errors + agent review
  4. Tree Expansion: Failing nodes generate reflections → child nodes retry
  5. UCT Selection: Nodes ranked by reward; best solution returned

Compared to naive_baseline.py (single-shot):
  - Explores multiple strategies via tree search
  - Self-repairs via execution feedback + LLM reflection
  - Agent evaluates partial successes (not just pass/fail)

Interface matches naive_baseline.py:
  build_codetree_dataflow(question, resolved_context, dataset, model)
  → returns a PZ Dataset object (unexecuted DAG)
"""
import os, re, copy, math, traceback
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PZ_DIR = _PROJECT_ROOT / "backends" / "pz"
_BACKENDS_DIR = _PROJECT_ROOT / "backends"

# Cached docs (same as naive_baseline)
_pz_doc_cache: str | None = None
_dataset_desc_cache: dict = {}


def _load_pz_official_doc() -> str:
    global _pz_doc_cache
    if _pz_doc_cache is not None:
        return _pz_doc_cache
    cache_path = _PROJECT_ROOT / ".doc_cache" / "palimpzest.org.md"
    if cache_path.exists():
        _pz_doc_cache = cache_path.read_text(encoding="utf-8")
    else:
        from method.gen_reference import crawl_docs, summarize_docs
        raw = crawl_docs("https://palimpzest.org/docs/intro")
        _pz_doc_cache = summarize_docs(raw)
        cache_path.parent.mkdir(exist_ok=True)
        cache_path.write_text(_pz_doc_cache, encoding="utf-8")
    return _pz_doc_cache


def _load_dataset_desc(dataset: str) -> str:
    if dataset in _dataset_desc_cache:
        return _dataset_desc_cache[dataset]
    import json
    json_path = _BACKENDS_DIR / f"{dataset}.json"
    if not json_path.exists():
        _dataset_desc_cache[dataset] = ""
        return ""
    with open(json_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    parts = [f"Dataset: {config.get('name', dataset)}"]
    parts.append(config.get("description", ""))
    if "data_sources" in config:
        parts.append("\nData Sources:")
        for source, info in config["data_sources"].items():
            parts.append(f"  - {source}: {info.get('description', '')}")
            parts.append(f"    fields: {info.get('fields', '?')}")
    text = "\n".join(parts)
    _dataset_desc_cache[dataset] = text
    return text


# =============================================================================
# CodeTree Node
# =============================================================================

class Node:
    """Tree node: holds a candidate solution, reward, and parent/child links."""

    def __init__(self, solution: str = "", parent=None, strategy: str = "",
                 reflection: str = "", depth: int = 0):
        self.solution = solution
        self.parent = parent
        self.children: list["Node"] = []
        self.value: float = 0.0
        self.visits: int = 0
        self.depth = depth
        self.strategy = strategy
        self.reflection = reflection
        self.test_feedback = ""

    def uct(self, exploration_weight: float = 1.0) -> float:
        if self.visits == 0:
            return self.value
        parent_visits = self.parent.visits if self.parent else 1
        return (self.value / self.visits) + exploration_weight * math.sqrt(
            math.log(parent_visits + 1) / self.visits
        )

    def update(self, reward: float):
        self.visits += 1
        self.value += reward


# =============================================================================
# LLM Helpers
# =============================================================================

def _llm_call(client: OpenAI, model: str, system: str, user: str,
              temperature: float = 0.7, json_mode: bool = False) -> str:
    kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if "gpt-5" not in model:
        kwargs["temperature"] = temperature
    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content.strip()


def _build_data_context(resolved_context: dict, question: str) -> str:
    """Build a concise data schema description (same info as naive_baseline)."""
    parts = [f"Question: {question}\n"]
    parts.append("## Available Data")
    if resolved_context.get("table_rows"):
        rows = resolved_context["table_rows"]
        cols = [k for k in rows[0].keys() if k not in ("question", "row_index")]
        sample = rows[:2]
        sample_str = "\n".join(
            "  " + str({k: v for k, v in r.items() if k not in ("question",)})
            for r in sample
        )
        parts.append(f"table_rows: {len(rows)} rows, columns: {cols}\nSample:\n{sample_str}")
    else:
        parts.append("table_rows: empty")
    if resolved_context.get("text_docs"):
        docs = resolved_context["text_docs"]
        fields = list(docs[0].keys())
        parts.append(f"text_docs: {len(docs)} documents, fields: {fields}")
    else:
        parts.append("text_docs: empty")
    if resolved_context.get("image_docs"):
        docs = resolved_context["image_docs"]
        fields = list(docs[0].keys())
        parts.append(f"image_docs: {len(docs)} images, fields: {fields}")
    else:
        parts.append("image_docs: empty")
    return "\n".join(parts)


# =============================================================================
# Phase 1: Strategy Generation
# =============================================================================

_STRATEGY_SYSTEM = """\
You are an expert at designing data processing pipelines using PZ semantic operators.
Given a question and available data, propose {n} DIFFERENT strategies to answer it.

Available operators: sem_filter, sem_map, sem_join, sem_agg
Available data sources: table_rows, text_docs, image_docs (only use what's available)

Each strategy should be a short description of the pipeline approach, e.g.:
  "Filter table rows by condition X, then aggregate to extract answer"
  "Filter table, filter text, join them by entity match, then aggregate"

Rules:
- Each strategy MUST be a different approach (different operators, different order, different data sources)
- Strategies should be 1-2 sentences each
- Number each strategy: 1. ... 2. ... 3. ...
- Output ONLY the numbered list, no extra text
"""


def _generate_strategies(client: OpenAI, model: str, question: str,
                         data_context: str, n: int = 5) -> list[str]:
    """Phase 1: Generate n diverse pipeline strategies."""
    system = _STRATEGY_SYSTEM.format(n=n)
    user = f"{data_context}\n\nPropose {n} different strategies."
    raw = _llm_call(client, model, system, user, temperature=0.7)

    strategies = []
    for line in raw.split("\n"):
        line = line.strip()
        m = re.match(r"^\d+[\.\)]\s*(.*)", line)
        if m and m.group(1).strip():
            strategies.append(m.group(1).strip())
    if not strategies:
        strategies = [raw.strip()]
    return strategies[:n]


# =============================================================================
# Phase 2: Code Generation
# =============================================================================

_CODEGEN_SYSTEM = """\
You are a Python code generator for the Palimpzest (PZ) data pipeline framework.
Given a question, available data, and a strategy hint, generate Python code that
builds a PZ dataflow to answer the question.

## Palimpzest Official Documentation
{pz_doc}

## Dataset Description
{dataset_desc}

## Rules
- Output ONLY Python code. No markdown fences, no explanations, no comments.
- The last line must assign the final dataset to `result_ds`.
- `result_ds` must produce a column named "answer".
- You MUST use PZ semantic operators (sem_filter, sem_agg, sem_join) to process data.
  Do NOT write plain Python computation. The result must come from PZ pipeline execution.
- Do NOT create fake/placeholder data. Use the provided variables directly.
- Do NOT call .run() or .optimize_and_run() — execution is handled externally.
- Do NOT import anything. `pz` (palimpzest) is already available in the namespace.
- Available namespace variables: `pz`, `table_rows` (list[dict]), `text_docs` (list[dict]),
  `image_docs` (list[dict]), `question` (str).
"""

_CODEGEN_REFLEXION_SYSTEM = """\
You are a Python code generator for the Palimpzest (PZ) data pipeline framework.
You will be given your previous implementation, execution feedback, and a reflection
on what went wrong. Use this to generate an IMPROVED implementation.

## Palimpzest Official Documentation
{pz_doc}

## Dataset Description
{dataset_desc}

## Rules
- Output ONLY Python code. No markdown fences, no explanations.
- Fix the issues described in the reflection and feedback.
- The last line must assign the final dataset to `result_ds`.
- `result_ds` must produce a column named "answer".
- Do NOT call .run() or .optimize_and_run().
- Do NOT import anything. `pz` is already in the namespace.
- Available: `pz`, `table_rows`, `text_docs`, `image_docs`, `question`.
"""


def _generate_code(client: OpenAI, model: str, data_context: str,
                   strategy: str, pz_doc: str, dataset_desc: str) -> str:
    """Generate pipeline code from a strategy hint (simple generation)."""
    system = _CODEGEN_SYSTEM.format(pz_doc=pz_doc, dataset_desc=dataset_desc)
    user = (
        f"{data_context}\n\n"
        f"## Strategy\n{strategy}\n\n"
        f"Generate Python code following the strategy above."
    )
    code = _llm_call(client, model, system, user, temperature=0.2)
    if code.startswith("```"):
        code = re.sub(r"^```(?:python)?\s*", "", code)
        code = re.sub(r"\s*```$", "", code)
    return code


def _generate_code_reflexion(client: OpenAI, model: str, data_context: str,
                             prev_code: str, feedback: str, reflection: str,
                             pz_doc: str, dataset_desc: str) -> str:
    """Generate improved code using previous attempt + feedback + reflection."""
    system = _CODEGEN_REFLEXION_SYSTEM.format(pz_doc=pz_doc, dataset_desc=dataset_desc)
    user = (
        f"{data_context}\n\n"
        f"## Previous Implementation\n```python\n{prev_code}\n```\n\n"
        f"## Execution Feedback\n{feedback}\n\n"
        f"## Reflection\n{reflection}\n\n"
        f"Generate an improved Python implementation that fixes the issues above."
    )
    code = _llm_call(client, model, system, user, temperature=0.2)
    if code.startswith("```"):
        code = re.sub(r"^```(?:python)?\s*", "", code)
        code = re.sub(r"\s*```$", "", code)
    return code


# =============================================================================
# Phase 3: Execution Verification
# =============================================================================

def _exec_code(code: str, resolved_context: dict, question: str) -> tuple:
    """Execute generated code and return (success, result_ds_or_None, feedback).

    Returns:
        (True, result_ds, "OK") on success
        (False, None, error_message) on failure
    """
    import palimpzest as pz

    namespace = {
        "pz": pz,
        "table_rows": copy.deepcopy(resolved_context.get("table_rows", [])),
        "text_docs": copy.deepcopy(resolved_context.get("text_docs", [])),
        "image_docs": copy.deepcopy(resolved_context.get("image_docs", [])),
        "question": question,
    }
    try:
        exec(code, namespace)
    except Exception as e:
        tb = traceback.format_exc()
        return False, None, f"{type(e).__name__}: {e}\n{tb}"

    result_ds = namespace.get("result_ds")
    if result_ds is None:
        return False, None, "Code did not assign to `result_ds`."
    return True, result_ds, "OK: result_ds created successfully."


# =============================================================================
# Phase 4: Agent Evaluation (LLM reviews code quality)
# =============================================================================

_EVAL_SYSTEM = """\
You are evaluating a generated data pipeline for a QA task.
Given the question, the generated code, and execution feedback, score the solution.

Score from 0 to 5:
  0: Code crashes or does not produce result_ds
  1: Code runs but pipeline structure is clearly wrong (e.g. wrong data source)
  2: Code runs, structure is plausible, but likely wrong operator/prompt
  3: Code runs, reasonable structure, but filter/join conditions may be imprecise
  4: Code runs, good structure, conditions look correct
  5: Code runs, excellent structure, conditions are precise and well-targeted

Also provide a brief analysis of what could be improved.

Output format (two lines only):
<your analysis in one line>
Score: <0-5>
"""

_STOP_SYSTEM = """\
You are reviewing a data pipeline that executed without errors.
Decide if the pipeline is likely correct or needs improvement.

Check:
1. Does the pipeline use appropriate data sources for the question?
2. Are filter conditions specific enough?
3. Is sem_join used when cross-source reasoning is needed?
4. Does the final sem_agg/sem_map produce an "answer" column?

Output ONLY: True (looks correct, stop searching) or False (needs improvement)
"""


def _agent_eval_score(client: OpenAI, model: str, question: str,
                      code: str, feedback: str) -> tuple[float, str]:
    """Score a solution 0-5 and return (normalized_reward, analysis)."""
    user = (
        f"Question: {question}\n\n"
        f"Code:\n```python\n{code}\n```\n\n"
        f"Execution feedback: {feedback}"
    )
    raw = _llm_call(client, model, _EVAL_SYSTEM, user, temperature=0.0)
    # Parse score from last line
    score = 0
    analysis = raw
    for line in reversed(raw.split("\n")):
        m = re.search(r"Score:\s*(\d)", line)
        if m:
            score = int(m.group(1))
            analysis = "\n".join(raw.split("\n")[:-1]).strip()
            break
    return score / 5.0, analysis


def _agent_eval_stop(client: OpenAI, model: str, question: str,
                     code: str, feedback: str) -> bool:
    """Decide if we should stop searching (solution looks correct)."""
    user = (
        f"Question: {question}\n\n"
        f"Code:\n```python\n{code}\n```\n\n"
        f"Execution feedback: {feedback}"
    )
    raw = _llm_call(client, model, _STOP_SYSTEM, user, temperature=0.0)
    return "true" in raw.lower().split("\n")[-1]


# =============================================================================
# Phase 5: Reflection Generation (for tree expansion)
# =============================================================================

_REFLECTION_SYSTEM = """\
You are reflecting on a failed data pipeline attempt.
Given the question, the code, and execution feedback, identify what went wrong
and suggest 1-3 specific fixes as alternative approaches.

For each fix, describe it in one sentence. Number them: 1. ... 2. ... 3. ...
Output ONLY the numbered list.
"""


def _generate_reflections(client: OpenAI, model: str, question: str,
                          code: str, feedback: str, strategy: str) -> list[str]:
    """Generate reflection-based child strategies."""
    user = (
        f"Question: {question}\n\n"
        f"Strategy: {strategy}\n\n"
        f"Code:\n```python\n{code}\n```\n\n"
        f"Feedback: {feedback}\n\n"
        f"Suggest 1-3 specific fixes."
    )
    raw = _llm_call(client, model, _REFLECTION_SYSTEM, user, temperature=0.5)
    reflections = []
    for line in raw.split("\n"):
        m = re.match(r"^\d+[\.\)]\s*(.*)", line.strip())
        if m and m.group(1).strip():
            reflections.append(m.group(1).strip())
    return reflections if reflections else [raw.strip()]


# =============================================================================
# Main Entry Point: CodeTree Search
# =============================================================================

def build_codetree_dataflow(
    question: str,
    resolved_context: dict,
    dataset: str = "mmqa",
    model: str = "gpt-5-mini",
    max_depth: int = 3,
    max_iters: int = 10,
    num_strategies: int = 5,
):
    """
    CodeTree: Agent-guided tree search for pipeline code generation.

    Algorithm:
      1. Generate N diverse pipeline strategies
      2. For each strategy, generate code and verify via execution
      3. If code fails, LLM reflects and generates child strategies
      4. Tree search continues until success or budget exhausted
      5. Return the best result_ds found

    Args:
        question: The natural language question.
        resolved_context: Dict with table_rows, text_docs, image_docs, etc.
        dataset: Dataset name (e.g. "mmqa", "hybridqa").
        model: LLM model to use.
        max_depth: Maximum tree depth.
        max_iters: Maximum total LLM code generation attempts (budget).
        num_strategies: Number of initial strategies to explore.

    Returns:
        A PZ Dataset object (unexecuted DAG), ready for .run().
    """
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    pz_doc = _load_pz_official_doc()
    dataset_desc = _load_dataset_desc(dataset)
    data_context = _build_data_context(resolved_context, question)

    # --- Phase 1: Generate diverse strategies ---
    strategies = _generate_strategies(
        client, model, question, data_context, n=num_strategies
    )
    print(f"  [CodeTree] Generated {len(strategies)} strategies:")
    for i, s in enumerate(strategies):
        print(f"    {i+1}. {s}")

    # --- Initialize tree ---
    stack: list[Node] = []
    for s in reversed(strategies):
        stack.append(Node(strategy=s, depth=1))

    best_result_ds = None
    best_reward = -1.0
    best_code = ""
    num_try = 0

    # --- Main search loop ---
    while stack and num_try < max_iters:
        node = stack.pop()
        if node.depth > max_depth:
            continue

        # --- Phase 2: Code generation ---
        if not node.solution:
            # First attempt: generate from strategy
            code = _generate_code(
                client, model, data_context, node.strategy, pz_doc, dataset_desc
            )
        else:
            # Refinement: use previous code + feedback + reflection
            code = _generate_code_reflexion(
                client, model, data_context,
                prev_code=node.solution,
                feedback=node.test_feedback,
                reflection=node.reflection,
                pz_doc=pz_doc, dataset_desc=dataset_desc,
            )
        num_try += 1
        print(f"  [CodeTree] Iter {num_try}/{max_iters}, depth={node.depth}, "
              f"strategy={node.strategy[:60]}...")

        # --- Phase 3: Execution verification ---
        success, result_ds, feedback = _exec_code(code, resolved_context, question)
        node.solution = code
        node.test_feedback = feedback

        if success:
            # Code executed — agent decides if it looks correct
            should_stop = _agent_eval_stop(client, model, question, code, feedback)
            reward = 1.0
            node.update(reward)

            # Track best
            if reward > best_reward:
                best_reward = reward
                best_result_ds = result_ds
                best_code = code

            if should_stop:
                print(f"  [CodeTree] FOUND solution at iter {num_try}, depth={node.depth}")
                print(f"    Strategy: {node.strategy}")
                for line in code.split("\n"):
                    print(f"    | {line}")
                return result_ds

            # Agent says not perfect — expand with reflections
            feedback += "\n[Agent review]: Code runs but may not be optimal."
            node.test_feedback = feedback
        else:
            # Execution failed
            reward, analysis = _agent_eval_score(
                client, model, question, code, feedback
            )
            node.update(reward)
            print(f"    exec FAILED (reward={reward:.2f}): {feedback[:120]}")

            if reward > best_reward and result_ds is not None:
                best_reward = reward
                best_result_ds = result_ds
                best_code = code

        # --- Phase 4: Decide whether to expand ---
        parent_value = node.parent.value if node.parent else 0
        if node.value < parent_value and node.depth > 1:
            continue  # Prune: worse than parent

        # --- Phase 5: Generate reflections → child nodes ---
        reflections = _generate_reflections(
            client, model, question, code, node.test_feedback, node.strategy
        )
        for ref in reflections:
            child = Node(
                solution=code,
                parent=node,
                strategy=node.strategy,
                reflection=ref,
                depth=node.depth + 1,
            )
            child.test_feedback = node.test_feedback
            node.children.append(child)
        stack.extend(node.children)

    # --- Return best found ---
    if best_result_ds is not None:
        print(f"  [CodeTree] Search exhausted ({num_try} iters). "
              f"Returning best solution (reward={best_reward:.2f})")
        for line in best_code.split("\n"):
            print(f"    | {line}")
        return best_result_ds

    raise RuntimeError(
        f"CodeTree: no valid solution found after {num_try} iterations"
    )
