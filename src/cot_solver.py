"""Interfaces and prompt support for the student-authored CoT baseline.

The core solve_cot implementation is intentionally incomplete. Implementing the
left-to-right CoT prompt/response behavior is the professor-required student
authorship boundary.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .evaluator import AttemptStatus, evaluate_attempt
from .llm_client import ModelResponse


@dataclass(frozen=True)
class CoTResult:
    """One independent result for a Chain-of-Thought attempt."""

    numbers: tuple[int, int, int, int]
    reasoning: str
    expression: str | None
    solved: bool
    elapsed_seconds: float
    prompt_tokens: int | None
    completion_tokens: int | None
    reason: str


def build_cot_prompt(numbers: list[int]) -> str:
    """Build the baseline prompt without implementing the core solver."""
    values = " ".join(str(number) for number in numbers)
    return (
        "Use all four numbers exactly once and only +, -, *, or /. "
        "Explain intermediate reasoning, then give one final expression.\n\n"
        f"Numbers: {values}\n"
        "Final expression: "
    )


def extract_final_expression(text: str) -> str | None:
    """Extract a marked final expression; no equation is accepted on trust."""
    match = re.search(r"(?im)final\s+expression\s*[:=]?\s*(.+)", text)
    if not match:
        return None
    candidate = match.group(1).strip().splitlines()[0]
    candidate = candidate.rstrip(" .")
    if "=" in candidate:
        candidate = candidate.split("=", 1)[0].strip()
    return candidate or None


def classify_cot_response(
    response: ModelResponse,
    numbers: list[int],
    elapsed_seconds: float,
) -> CoTResult:
    """Parse and independently validate a response returned by student code."""
    expression = extract_final_expression(response.text)
    evaluation = evaluate_attempt(expression, numbers, target=24)
    return CoTResult(
        numbers=tuple(numbers),
        reasoning=response.text,
        expression=expression,
        solved=evaluation.status == AttemptStatus.VALID,
        elapsed_seconds=elapsed_seconds,
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
        reason=evaluation.reason,
    )


def solve_cot(*args: object, **kwargs: object) -> CoTResult:
    """TODO: student implementation of the core CoT baseline."""
    raise NotImplementedError(
        "Core CoT implementation must be supplied by the student."
    )
