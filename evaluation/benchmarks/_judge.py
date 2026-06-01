"""
benchmarks/_judge.py — Canonical LLM-as-judge for semantic answer comparison.

One implementation shared across all backends/datasets so judge verdicts are
comparable across LOTUS / PZ / Nirvana benchmarks.

Previously each benchmark file had its own copy of llm_semantic_metric (or a
shorter llm_sem in Nirvana files). They drifted: Nirvana versions dropped the
"extra non-contradictory details are allowed -> yes" rule, which made the same
ModelAnswer score 1.0 on LOTUS/PZ but 0.0 on Nirvana — a paper-fairness issue.

Dataset-specific extensions are passed as optional kwargs:
- TAT-QA: extra_rules=TATQA_EXTRA_RULES (numeric format / scale agreement)
- Abacus-MMQA: skip_marker="Skipped" (early-return for skipped predictions)

Usage:
    from evaluation.benchmarks._judge import llm_semantic_metric
    res = llm_semantic_metric(question, gold_list, pred)
    score = res["score"]      # 0 or 1
    reason = res["reason"]    # short LLM rationale (or 'empty_or_error')
"""
from __future__ import annotations

import json
import os
from typing import Iterable

from openai import OpenAI


# Canonical 6-rule prompt. {extra_rules} is a placeholder for dataset-specific
# add-ons (e.g. TAT-QA numeric rules). When empty it expands to nothing,
# preserving the exact LOTUS/PZ baseline.
_SYSTEM_TEMPLATE = """\
You are NOT a fact checker. You ONLY compare strings.
Task: decide whether ModelAnswer is semantically equivalent to at least one
string in GroundTruthAnswers.

CRUCIAL CONSTRAINTS:
1) Treat GroundTruthAnswers as the ONLY source of truth.
   - You do NOT know which text is factually correct in the real world.
   - Even if you believe a ground truth is wrong, you MUST treat it as canonical.
2) Ignore all external/world knowledge when judging correctness.
3) Judge only by comparing the meaning of the texts you see.
4) If ModelAnswer matches the key information of ANY ground truth and does not
   contradict it, output correct="yes".
   - Extra non-contradictory details are allowed and still "yes".{extra_rules}
5) If ModelAnswer contradicts ALL ground truths, output correct="no".
6) If you are unsure, output correct="no".

Output JSON only: {{"correct":"yes|no","reason":"<=30 words"}}."""


def _format_extra_rules(extra_rules: Iterable[str]) -> str:
    """Render extra rules as sub-bullets under rule 4 (the 'matches ANY' rule).

    Returns empty string if no extra rules are passed (preserves baseline shape).
    """
    rules = list(extra_rules)
    if not rules:
        return ""
    return "\n" + "\n".join("   - " + r.lstrip() for r in rules)


def llm_semantic_metric(
    question: str,
    ground_truth_answers,
    pred_answer: str,
    *,
    extra_rules: Iterable[str] = (),
    skip_marker: str | None = None,
    model: str = "gpt-5-mini",
) -> dict:
    """Judge whether `pred_answer` is semantically equivalent to any of
    `ground_truth_answers`. Returns {"score": 0|1, "reason": str, "raw": str}.

    Args:
        question: The original question (for context, judge is told NOT to fact-check).
        ground_truth_answers: list of strings or list of dicts with "answer" key.
        pred_answer: the model's predicted answer.
        extra_rules: dataset-specific extra rules. E.g. for TAT-QA numeric
            formatting / scale-agreement, pass TATQA_EXTRA_RULES.
        skip_marker: if non-None and pred_answer equals this marker, return
            score=0 with reason="skipped". Used by Abacus-MMQA.
        model: judge model. Defaults to gpt-5-mini.
    """
    if pred_answer in ("Error", ""):
        return {"score": 0, "reason": "empty_or_error", "raw": ""}
    if skip_marker is not None and pred_answer == skip_marker:
        return {"score": 0, "reason": "skipped", "raw": ""}

    # Normalize ground truths: support list[str] AND list[{"answer": str}]
    if ground_truth_answers and isinstance(ground_truth_answers[0], dict):
        gt_list = [a["answer"] for a in ground_truth_answers]
    else:
        gt_list = list(ground_truth_answers)

    system_prompt = _SYSTEM_TEMPLATE.format(
        extra_rules=_format_extra_rules(extra_rules)
    )
    user_prompt = (
        "Question (for context only, NOT for fact checking):\n"
        f"{question}\n\n"
        "GroundTruthAnswers (list):\n"
        f"{json.dumps(gt_list, ensure_ascii=False)}\n\n"
        "ModelAnswer:\n"
        f"{pred_answer}\n\n"
        "Remember: compare only to GroundTruthAnswers. Do not use external knowledge.\n"
        "Return JSON now."
    )

    try:
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content.strip()
        obj = json.loads(raw)
        label = str(obj.get("correct", "")).strip().lower()
        if label not in ("yes", "no"):
            label = "no"
        reason = str(obj.get("reason", "")).strip()
        score = 1 if label == "yes" else 0
        return {"score": score, "reason": reason, "raw": raw}
    except Exception as e:
        return {"score": 0, "reason": f"parse_error: {e}", "raw": ""}


# Pre-built rule packs for convenience
TATQA_EXTRA_RULES = (
    "Numeric answers: treat equivalent formats as matching (e.g. -12.6 == -12.60, 1452.4 == 1,452.4).",
    "If a scale is expected (million/thousand/percent), both answer and ground truth must agree on scale.",
)
