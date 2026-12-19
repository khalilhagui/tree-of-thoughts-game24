"""Independent classification of final Game of 24 attempts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from statistics import mean, pstdev
from typing import Iterable

from .game24 import validate_expression


class AttemptStatus(str, Enum):
    """The possible outcomes of a model-generated final attempt."""

    VALID = "valid"
    INVALID_EXPRESSION = "invalid_expression"
    WRONG_RESULT = "wrong_result"
    FAILED_ATTEMPT = "failed_attempt"


@dataclass(frozen=True)
class AttemptEvaluation:
    """A classified attempt and its independent mathematical result."""

    status: AttemptStatus
    reason: str
    value: Fraction | None = None


def evaluate_attempt(
    expression: str | None,
    numbers: list[int | str],
    target: int = 24,
) -> AttemptEvaluation:
    """Validate one attempt independently of the model's correctness claim."""
    if expression is None or not expression.strip():
        return AttemptEvaluation(
            status=AttemptStatus.FAILED_ATTEMPT,
            reason="no_expression",
        )

    result = validate_expression(expression, numbers, target)
    if result.valid:
        return AttemptEvaluation(
            status=AttemptStatus.VALID,
            reason=result.reason,
            value=result.value,
        )
    if result.reason in {"invalid_expression", "division_by_zero", "number_usage_mismatch"}:
        return AttemptEvaluation(
            status=AttemptStatus.INVALID_EXPRESSION,
            reason=result.reason,
            value=result.value,
        )
    return AttemptEvaluation(
        status=AttemptStatus.WRONG_RESULT,
        reason=result.reason,
        value=result.value,
    )


@dataclass(frozen=True)
class SeedSummary:
    """Aggregate metrics for one experimental condition."""

    total: int
    successful: int
    failed: int
    success_rate: float
    mean_elapsed_seconds: float
    mean_prompt_tokens: float | None
    mean_completion_tokens: float | None


def summarize_attempts(
    solved: Iterable[bool],
    elapsed_seconds: Iterable[float],
    prompt_tokens: Iterable[int | None] = (),
    completion_tokens: Iterable[int | None] = (),
) -> SeedSummary:
    """Calculate one result table row from observed runs only."""
    solved_values = list(solved)
    elapsed_values = list(elapsed_seconds)
    prompt_values = [value for value in prompt_tokens if value is not None]
    completion_values = [value for value in completion_tokens if value is not None]
    total = len(solved_values)
    successful = sum(solved_values)

    return SeedSummary(
        total=total,
        successful=successful,
        failed=total - successful,
        success_rate=(successful / total * 100.0) if total else 0.0,
        mean_elapsed_seconds=mean(elapsed_values) if elapsed_values else 0.0,
        mean_prompt_tokens=mean(prompt_values) if prompt_values else None,
        mean_completion_tokens=mean(completion_values) if completion_values else None,
    )


def success_rate_mean_std(seed_rates: Iterable[float]) -> tuple[float, float]:
    """Calculate mean and population standard deviation across seeds."""
    rates = list(seed_rates)
    if not rates:
        return 0.0, 0.0
    return mean(rates), pstdev(rates)
