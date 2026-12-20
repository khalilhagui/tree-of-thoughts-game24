"""Interfaces, prompt support, and CoT baseline solver for Game of 24.

Implements the left-to-right Chain-of-Thought baseline over src/llm_client.py
and validates outputs independently via src/evaluator.py.

Limitations:
- `seed` is accepted for experiment-runner compatibility but is intentionally
  unused because `generate_text` does not accept a seed parameter; passing
  `seed` does not make model outputs reproducible.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any, Sequence

from .evaluator import AttemptStatus, evaluate_attempt
from .llm_client import ModelResponse, create_model_client, generate_text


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
    """Build the CoT prompt requesting step-by-step reasoning and a labeled final line."""
    values = " ".join(str(number) for number in numbers)
    return (
        "Use all four numbers exactly once and only +, -, *, or / to make 24. "
        "Show your intermediate reasoning step by step first. "
        "On the very last line, write exactly: Final expression: <expression>\n\n"
        f"Numbers: {values}\n"
    )


def extract_final_expression(text: str) -> str | None:
    """Extract a marked final expression, including common Markdown emphasis."""
    match = re.search(
        r"(?im)^\s*(?:[-*]\s*)?[*_`]{0,3}\s*final\s+expression"
        r"\s*[*_`]{0,3}\s*[:=]\s*(.+)$",
        text,
    )
    if not match:
        return None
    candidate = match.group(1).strip().splitlines()[0]
    candidate = candidate.strip()
    while candidate and candidate[0] in "*_`":
        candidate = candidate[1:].lstrip()
    while candidate and candidate[-1] in "*_`":
        candidate = candidate[:-1]
    candidate = candidate.strip().rstrip(" .")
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


def _extract_numbers(problem: Any) -> list[int]:
    """Normalize a problem object, mapping, or sequence into a 4-int list."""
    if isinstance(problem, dict) and "numbers" in problem:
        raw_numbers: Sequence[Any] = problem["numbers"]
    elif hasattr(problem, "numbers"):
        raw_numbers = getattr(problem, "numbers")
    elif isinstance(problem, (list, tuple)):
        raw_numbers = problem
    else:
        raise TypeError(f"Unsupported problem format: {type(problem).__name__}")

    numbers = [int(n) for n in raw_numbers]
    if len(numbers) != 4:
        raise ValueError(f"Expected exactly 4 numbers, got {len(numbers)}.")
    return numbers


def _resolve_model_id(model_id: str | None, default_model_id: str) -> str:
    """Resolve the model ID from explicit argument, MODEL_ID env var, or client default."""
    resolved = model_id or os.environ.get("MODEL_ID") or default_model_id
    if not resolved:
        raise ValueError("No model_id provided and MODEL_ID environment variable is not set.")
    return resolved


def solve_cot(
    problem: Any,
    seed: int | None = None,
    *,
    client: Any = None,
    model_id: str | None = None,
) -> CoTResult:
    """Run the sequential Chain-of-Thought baseline on a 4-number problem.

    Limitation: `seed` is accepted for runner compatibility only and is not
    forwarded to `generate_text`, so outputs are not guaranteed reproducible.
    """
    _ = seed  # Limitation: unused because generate_text does not accept seed.
    numbers = _extract_numbers(problem)

    if client is None:
        active_client, default_model_id = create_model_client()
    else:
        active_client = client
        default_model_id = ""

    resolved_model_id = _resolve_model_id(model_id, default_model_id)

    # 1. Start timer
    started_at = time.perf_counter()

    # 2. Build CoT prompt
    prompt = build_cot_prompt(numbers)

    # 3. Call LLM client
    response = generate_text(active_client, resolved_model_id, prompt)

    # 4. Measure elapsed time and classify response
    elapsed_seconds = time.perf_counter() - started_at
    return classify_cot_response(
        response=response,
        numbers=numbers,
        elapsed_seconds=elapsed_seconds,
    )
