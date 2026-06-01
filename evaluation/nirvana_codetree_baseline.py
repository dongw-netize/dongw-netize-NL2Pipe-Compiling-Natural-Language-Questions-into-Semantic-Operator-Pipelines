# nirvana_codetree_baseline.py
"""
CodeTree Baseline for Nirvana: Agent-guided tree search for pipeline code generation.

Based on: "CodeTree: Agent-guided Tree Search for Code Generation with Large
Language Models" (Li et al., Salesforce AI Research, arXiv 2411.04329)

Adapted for the Nirvana semantic operator framework.
Returns a pandas DataFrame with an 'answer' column.
"""
import os, re, copy, math, traceback
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

import nest_asyncio
nest_asyncio.apply()

load_dotenv()

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_BACKENDS_DIR = _PROJECT_ROOT / "backends"

_nirvana_doc_cache: str | None = None
_dataset_desc_cache: dict = {}


def _load_nirvana_official_doc() -> str:
    global _nirvana_doc_cache
    if _nirvana_doc_cache is not None:
        return _nirvana_doc_cache
    cache_path = _PROJECT_ROOT / ".doc_cache" / "raw.githubusercontent.com.md"
    if cache_path.exists():
        _nirvana_doc_cache = cache_path.read_text(encoding="utf-8")
    else:
        from method.gen_reference import crawl_docs, summarize_docs
        raw = crawl_docs("https://raw.githubusercontent.com/JunHao-Zhu/nirvana/main/docs/docs/index.md")
        _nirvana_doc_cache = summarize_docs(raw)
        cache_path.parent.mkdir(exist_ok=True)
        cache_path.write_text(_nirvana_doc_cache, encoding="utf-8")
    return _nirvana_doc_cache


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

    def update(self, reward: float):
        self.visits += 1
        self.value += reward


# =============================================================================
# LLM Helpers
# =============================================================================

def _llm_call(client: OpenAI, model: str, system: str, user: str,
              temperature: float = 0.7) -> str:
    kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if "gpt-5" not in model:
        kwargs["temperature"] = temperature
    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content.strip()


def _build_data_context(resolved_context: dict, question: str) -> str:
    parts = [f"Question: {question}\n", "## Available Data"]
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
You are an expert at designing data processing pipelines using Nirvana semantic operators.
Given a question and available data, propose {n} DIFFERENT strategies to answer it.

Available operators: nv.ops.filter, nv.ops.map, nv.ops.join, nv.ops.reduce
Available data sources: table_rows, text_docs, image_docs (only use what's available)

Each strategy = a short description of the pipeline approach, e.g.:
  "Filter table rows by condition X, then reduce to extract answer"
  "Filter table, filter text, join them by entity match, then reduce"

Rules:
- Each strategy MUST be a different approach (different operators, different order, different data sources)
- Strategies should be 1-2 sentences each
- Number each strategy: 1. ... 2. ... 3. ...
- Output ONLY the numbered list, no extra text
"""


def _generate_strategies(client: OpenAI, model: str, question: str,
                         data_context: str, n: int = 5) -> list[str]:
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
You are a Python code generator for the Nirvana semantic operator framework.
Given a question, available data, and a strategy hint, generate Python code that
uses Nirvana operators to answer the question.

## Nirvana Official Documentation
{nirvana_doc}

## Dataset Description
{dataset_desc}

## Rules
- Output ONLY Python code. No markdown fences, no explanations, no comments.
- The last line must assign the final DataFrame to `result_ds`.
- `result_ds` must be a pandas DataFrame with an "answer" column.
- Use `nv.ops.filter()`, `nv.ops.join()`, `nv.ops.reduce()`, `nv.ops.map()` for semantic operations.
- After `nv.ops.filter()`, apply the boolean mask: `df_filtered = df[filter_result.output].reset_index(drop=True)`
- After `nv.ops.join()`, build joined DataFrame using join_result.left_join_keys and right_join_keys.
- For the final answer, use `nv.ops.reduce()` and extract `reduce_result.output`.
- Do NOT create fake/placeholder data. Use the provided variables directly.
- Do NOT import anything. `pd`, `nv` (nirvana) are already available.
- Do NOT call `nv.configure_llm_backbone()` — the model is already configured.
- Available namespace variables: `pd`, `nv`, `table_rows` (list[dict]),
  `text_docs` (list[dict]), `image_docs` (list[dict]), `question` (str).
"""

_CODEGEN_REFLEXION_SYSTEM = """\
You are a Python code generator for the Nirvana semantic operator framework.
You will be given your previous implementation, execution feedback, and a reflection
on what went wrong. Generate an IMPROVED implementation.

## Nirvana Official Documentation
{nirvana_doc}

## Dataset Description
{dataset_desc}

## Rules
- Output ONLY Python code. No markdown fences, no explanations.
- Fix the issues described in the reflection and feedback.
- The last line must assign the final DataFrame to `result_ds` with an "answer" column.
- Use nv.ops.filter/join/reduce/map. Apply filter masks via `df[result.output].reset_index(drop=True)`.
- Do NOT import anything. `pd`, `nv` are already available.
- Available: `pd`, `nv`, `table_rows`, `text_docs`, `image_docs`, `question`.
"""


def _generate_code(client: OpenAI, model: str, data_context: str,
                   strategy: str, nirvana_doc: str, dataset_desc: str) -> str:
    system = _CODEGEN_SYSTEM.format(nirvana_doc=nirvana_doc, dataset_desc=dataset_desc)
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
                             nirvana_doc: str, dataset_desc: str) -> str:
    system = _CODEGEN_REFLEXION_SYSTEM.format(nirvana_doc=nirvana_doc, dataset_desc=dataset_desc)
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

_nirvana_configured = False

def _exec_code(code: str, resolved_context: dict, question: str, model: str) -> tuple:
    """Execute generated code and return (success, result_df_or_None, feedback)."""
    global _nirvana_configured
    import pandas as pd
    import nirvana as nv

    if not _nirvana_configured:
        nv.configure_llm_backbone(model_name=model, api_key=os.getenv("OPENAI_API_KEY"))
        from nirvana.ops.base import BaseOperation
        if BaseOperation.llm:
            BaseOperation.llm.config.temperature = None
        _nirvana_configured = True

    namespace = {
        "pd": pd,
        "nv": nv,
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
    if not isinstance(result_ds, pd.DataFrame):
        return False, None, f"result_ds is not a DataFrame: {type(result_ds)}"
    if "answer" not in result_ds.columns:
        return False, None, f"result_ds has no 'answer' column: {list(result_ds.columns)}"
    return True, result_ds, "OK: result_ds DataFrame with 'answer' column."


# =============================================================================
# Phase 4: Agent Evaluation
# =============================================================================

_EVAL_SYSTEM = """\
You are evaluating a generated Nirvana data pipeline for a QA task.
Given the question, the generated code, and execution feedback, score the solution.

Score from 0 to 5:
  0: Code crashes or does not produce result_ds DataFrame with 'answer' column
  1: Code runs but pipeline structure is clearly wrong
  2: Code runs, structure is plausible, but likely wrong operator/prompt
  3: Code runs, reasonable structure, but filter/join conditions may be imprecise
  4: Code runs, good structure, conditions look correct
  5: Code runs, excellent structure, conditions are precise and well-targeted

Output format (two lines only):
<your analysis in one line>
Score: <0-5>
"""

_STOP_SYSTEM = """\
You are reviewing a Nirvana data pipeline that executed without errors.
Decide if the pipeline is likely correct or needs improvement.

Check:
1. Does the pipeline use appropriate data sources for the question?
2. Are nv.ops.filter masks correctly applied (df[result.output].reset_index)?
3. Is nv.ops.join used correctly when cross-source reasoning is needed?
4. Does the final step produce an "answer" column via nv.ops.reduce?

Output ONLY: True (looks correct, stop searching) or False (needs improvement)
"""


def _agent_eval_score(client: OpenAI, model: str, question: str,
                      code: str, feedback: str) -> tuple[float, str]:
    user = (
        f"Question: {question}\n\n"
        f"Code:\n```python\n{code}\n```\n\n"
        f"Execution feedback: {feedback}"
    )
    raw = _llm_call(client, model, _EVAL_SYSTEM, user, temperature=0.0)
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
    user = (
        f"Question: {question}\n\n"
        f"Code:\n```python\n{code}\n```\n\n"
        f"Execution feedback: {feedback}"
    )
    raw = _llm_call(client, model, _STOP_SYSTEM, user, temperature=0.0)
    return "true" in raw.lower().split("\n")[-1]


# =============================================================================
# Phase 5: Reflection Generation
# =============================================================================

_REFLECTION_SYSTEM = """\
You are reflecting on a failed Nirvana data pipeline attempt.
Given the question, the code, and execution feedback, identify what went wrong
and suggest 1-3 specific fixes as alternative approaches.

For each fix, describe it in one sentence. Number them: 1. ... 2. ... 3. ...
Output ONLY the numbered list.
"""


def _generate_reflections(client: OpenAI, model: str, question: str,
                          code: str, feedback: str, strategy: str) -> list[str]:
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
# Main Entry Point
# =============================================================================

def build_nirvana_codetree_dataflow(
    question: str,
    resolved_context: dict,
    dataset: str = "mmqa",
    model: str = "gpt-5-mini",
    max_depth: int = 3,
    max_iters: int = 10,
    num_strategies: int = 5,
):
    """
    CodeTree: Agent-guided tree search for Nirvana pipeline code generation.

    Returns:
        A pandas DataFrame with an 'answer' column.
    """
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    nirvana_doc = _load_nirvana_official_doc()
    dataset_desc = _load_dataset_desc(dataset)
    data_context = _build_data_context(resolved_context, question)

    strategies = _generate_strategies(
        client, model, question, data_context, n=num_strategies
    )
    print(f"  [Nirvana CodeTree] Generated {len(strategies)} strategies:")
    for i, s in enumerate(strategies):
        print(f"    {i+1}. {s}")

    stack: list[Node] = []
    for s in reversed(strategies):
        stack.append(Node(strategy=s, depth=1))

    best_result = None
    best_reward = -1.0
    best_code = ""
    num_try = 0

    while stack and num_try < max_iters:
        node = stack.pop()
        if node.depth > max_depth:
            continue

        if not node.solution:
            code = _generate_code(
                client, model, data_context, node.strategy, nirvana_doc, dataset_desc
            )
        else:
            code = _generate_code_reflexion(
                client, model, data_context,
                prev_code=node.solution,
                feedback=node.test_feedback,
                reflection=node.reflection,
                nirvana_doc=nirvana_doc, dataset_desc=dataset_desc,
            )
        num_try += 1
        print(f"  [Nirvana CodeTree] Iter {num_try}/{max_iters}, depth={node.depth}, "
              f"strategy={node.strategy[:60]}...")

        success, result, feedback = _exec_code(code, resolved_context, question, model)
        node.solution = code
        node.test_feedback = feedback

        if success:
            should_stop = _agent_eval_stop(client, model, question, code, feedback)
            reward = 1.0
            node.update(reward)
            if reward > best_reward:
                best_reward = reward
                best_result = result
                best_code = code
            if should_stop:
                print(f"  [Nirvana CodeTree] FOUND solution at iter {num_try}, depth={node.depth}")
                for line in code.split("\n"):
                    print(f"    | {line}")
                return result
            feedback += "\n[Agent review]: Code runs but may not be optimal."
            node.test_feedback = feedback
        else:
            reward, analysis = _agent_eval_score(
                client, model, question, code, feedback
            )
            node.update(reward)
            print(f"    exec FAILED (reward={reward:.2f}): {feedback[:120]}")

        parent_value = node.parent.value if node.parent else 0
        if node.value < parent_value and node.depth > 1:
            continue

        reflections = _generate_reflections(
            client, model, question, code, node.test_feedback, node.strategy
        )
        for ref in reflections:
            child = Node(
                solution=code, parent=node, strategy=node.strategy,
                reflection=ref, depth=node.depth + 1,
            )
            child.test_feedback = node.test_feedback
            node.children.append(child)
        stack.extend(node.children)

    if best_result is not None:
        print(f"  [Nirvana CodeTree] Search exhausted ({num_try} iters). "
              f"Returning best solution (reward={best_reward:.2f})")
        return best_result

    raise RuntimeError(
        f"Nirvana CodeTree: no valid solution found after {num_try} iterations"
    )
