"""Interfaces and pseudocode scaffolding for student-authored ToT/BFS.

The core thought generation, state evaluation, ranking, and search logic are
intentionally not implemented here. This module provides tested boundaries and
types for the student's own implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .evaluator import AttemptStatus, evaluate_attempt


@dataclass(frozen=True)
class ToTState:
    """A partial search state."""

    remaining: tuple[Fraction, ...]
    expressions: tuple[str, ...]
    depth: int


@dataclass(frozen=True)
class ToTResult:
    """One independent result for a ToT/BFS attempt."""

    numbers: tuple[int, int, int, int]
    expression: str | None
    solved: bool
    elapsed_seconds: float
    breadth: int
    states_visited: int
    prompt_tokens: int | None
    completion_tokens: int | None
    reason: str


def classify_tot_expression(
    expression: str | None,
    numbers: list[int],
    elapsed_seconds: float,
    breadth: int,
    states_visited: int,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
) -> ToTResult:
    """Independently classify a final expression produced by the student search."""
    evaluation = evaluate_attempt(expression, numbers, target=24)
    return ToTResult(
        numbers=tuple(numbers),
        expression=expression,
        solved=evaluation.status == AttemptStatus.VALID,
        elapsed_seconds=elapsed_seconds,
        breadth=breadth,
        states_visited=states_visited,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reason=evaluation.reason,
    )


def solve_tot(*args: object, **kwargs: object) -> ToTResult:
    """TODO: student implementation of ToT with breadth-first search."""
    raise NotImplementedError(
        "Core ToT/BFS implementation must be supplied by the student."
    )
