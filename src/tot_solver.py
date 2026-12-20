from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Sequence

from .evaluator import AttemptStatus, evaluate_attempt
from .llm_client import create_model_client, generate_text


@dataclass(frozen=True)
class ToTState:
    """Search state tracking exact remaining values and derivation history."""

    numbers: tuple[Fraction, ...]
    history: tuple[str, ...] = ()
    value_ratings: tuple[str, ...] = ()
    heuristic_score: float = 0.0
    depth: int = 0


@dataclass(frozen=True)
class ToTResult:
    """Result of a Tree-of-Thoughts BFS run."""

    numbers: tuple[int, int, int, int]
    solved: bool
    expression: str | None
    steps: tuple[str, ...]
    elapsed_seconds: float
    llm_calls: int
    states_expanded: int
    reason: str
    prompt_tokens: int | None = 0
    completion_tokens: int | None = 0


# ASCII-only prefix to avoid encoding-dependent bullet parsing.
_EQUATION_RE = re.compile(
    r"^\s*(?:[-*]|\d+[.)])?\s*"
    r"\(?(-?\d+(?:/\d+)?(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:/\d+)?(?:\.\d+)?)\)?"
    r"\s*=\s*(-?\d+(?:/\d+)?(?:\.\d+)?)\s*$"
)

_STEP_PARSE_RE = re.compile(
    r"^\s*(.+?)\s*([+\-*/])\s*(.+?)\s*=\s*(.+?)\s*$"
)

_RATING_WORD_RE = re.compile(r"\b(sure|maybe|impossible)\b", re.IGNORECASE)
_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:not|no|never|hardly|unlikely|doubtful|uncertain)\s+(?:very\s+|quite\s+)?(?:sure|maybe|possible|impossible)\b",
    re.IGNORECASE,
)

_RATING_WEIGHTS: dict[str, float] = {
    "sure": 1.0,
    "maybe": 0.5,
    "impossible": 0.0,
}


def _parse_fraction(token: str) -> Fraction | None:
    try:
        return Fraction(token.strip())
    except (ValueError, ZeroDivisionError):
        return None


def _format_fraction(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def _remove_pair_exact(
    numbers: Sequence[Fraction],
    left: Fraction,
    right: Fraction,
) -> tuple[Fraction, ...] | None:
    """Remove `left` and `right` from `numbers` using exact multiset counts."""
    counts = Counter(numbers)
    if counts[left] <= 0:
        return None
    counts[left] -= 1
    if counts[right] <= 0:
        return None
    counts[right] -= 1

    remaining: list[Fraction] = []
    for val, count in counts.items():
        if count > 0:
            remaining.extend([val] * count)
    return tuple(sorted(remaining))


def _apply_op_exact(left: Fraction, op: str, right: Fraction) -> Fraction | None:
    if op == "+":
        return left + right
    if op == "-":
        return left - right
    if op == "*":
        return left * right
    if op == "/":
        if right == 0:
            return None
        return left / right
    return None


def build_thought_proposal_prompt(numbers: Sequence[Fraction], target: float = 24.0) -> str:
    """Prompt the LLM for candidate next arithmetic equations from remaining numbers."""
    formatted = ", ".join(_format_fraction(n) for n in numbers)
    return (
        f"Remaining numbers: [{formatted}]\n"
        f"Target: {target:g}\n"
        "Propose candidate next steps using two numbers from the remaining list "
        "and one operator (+, -, *, /). Write one equation per line in the form:\n"
        "a op b = result\n"
        "Do not reuse any number more times than it appears in the remaining list."
    )


def parse_candidate_equations(text: str) -> list[tuple[Fraction, str, Fraction, Fraction, str]]:
    """Parse valid `a op b = result` lines from a model response using exact rationals."""
    parsed: list[tuple[Fraction, str, Fraction, Fraction, str]] = []
    seen_canonical: set[str] = set()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _EQUATION_RE.match(line)
        if not match:
            continue

        left = _parse_fraction(match.group(1))
        op = match.group(2)
        right = _parse_fraction(match.group(3))
        claimed = _parse_fraction(match.group(4))
        if left is None or right is None or claimed is None:
            continue

        computed = _apply_op_exact(left, op, right)
        if computed is None or computed != claimed:
            continue

        canonical = (
            f"{_format_fraction(left)} {op} {_format_fraction(right)} = {_format_fraction(computed)}"
        )
        if canonical in seen_canonical:
            continue
        seen_canonical.add(canonical)
        parsed.append((left, op, right, computed, canonical))

    return parsed


def _pairings_for_equation(
    left: Fraction,
    op: str,
    right: Fraction,
    include_reverse_orderings: bool,
) -> list[tuple[Fraction, str, Fraction]]:
    """Return ordered `(a, op, b)` triples for a proposed equation.

    For non-commutative operators (`-` and `/`), reverse ordering keeps the same
    operator and swaps the operands (`b - a` and `b / a`).
    """
    triples: list[tuple[Fraction, str, Fraction]] = [(left, op, right)]
    if not include_reverse_orderings or left == right:
        return triples

    if op in ("-", "/"):
        reverse_triple = (right, op, left)
        if reverse_triple not in triples:
            triples.append(reverse_triple)
    return triples


def expand_tot_state(
    state: ToTState,
    client: Any,
    model_id: str,
    *,
    target: float = 24.0,
    include_reverse_orderings: bool = True,
    llm_calls: list[int] | None = None,
    token_usage: list[tuple[int | None, int | None]] | None = None,
) -> list[ToTState]:
    """Expand one ToTState into valid next ToTStates without pre-evaluation truncation."""
    if len(state.numbers) <= 1:
        return []

    prompt = build_thought_proposal_prompt(state.numbers, target=target)
    response = generate_text(client, model_id, prompt)
    if llm_calls is not None:
        llm_calls.append(1)
    if token_usage is not None:
        token_usage.append((getattr(response, "prompt_tokens", None), getattr(response, "completion_tokens", None)))

    text = response.text if hasattr(response, "text") else str(response)
    equations = parse_candidate_equations(text)

    next_states: list[ToTState] = []
    seen_keys: set[tuple[tuple[Fraction, ...], tuple[str, ...]]] = set()

    for left, op, right, _claimed, _canonical in equations:
        for a, active_op, b in _pairings_for_equation(left, op, right, include_reverse_orderings):
            remaining = _remove_pair_exact(state.numbers, a, b)
            if remaining is None:
                continue

            result = _apply_op_exact(a, active_op, b)
            if result is None:
                continue

            expr = f"{_format_fraction(a)} {active_op} {_format_fraction(b)} = {_format_fraction(result)}"
            next_numbers = tuple(sorted(remaining + (result,)))
            next_history = (*state.history, expr)
            dedup_key = (next_numbers, next_history)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            next_states.append(
                replace(
                    state,
                    numbers=next_numbers,
                    history=next_history,
                    value_ratings=(),
                    heuristic_score=0.0,
                    depth=state.depth + 1,
                )
            )

    return next_states


def _parse_rating(text: str) -> str:
    """Parse a rating label strictly, guarding against negated phrases like 'not sure'."""
    cleaned = text.strip().lower()
    if not cleaned:
        return "impossible"
    if _NEGATION_PREFIX_RE.search(cleaned):
        return "impossible"

    matches = [m.group(1).lower() for m in _RATING_WORD_RE.finditer(cleaned)]
    if len(matches) != 1:
        return "impossible"
    return matches[0]


def evaluate_tot_state(
    state: ToTState,
    client: Any,
    model_id: str,
    *,
    target: float = 24.0,
    samples: int = 3,
    llm_calls: list[int] | None = None,
    token_usage: list[tuple[int | None, int | None]] | None = None,
) -> ToTState:
    """Rate a candidate state using `samples` (default 3) LLM judgments: sure/maybe/impossible."""
    if samples <= 0:
        raise ValueError("samples must be a positive integer.")

    formatted = ", ".join(_format_fraction(n) for n in state.numbers)
    prompt = (
        f"Evaluate if remaining numbers [{formatted}] can reach {target:g} "
        "using +, -, *, /.\n"
        "Reply with one word: sure, maybe, or impossible."
    )

    ratings: list[str] = []
    for _ in range(samples):
        response = generate_text(client, model_id, prompt)
        if llm_calls is not None:
            llm_calls.append(1)
        if token_usage is not None:
            token_usage.append((getattr(response, "prompt_tokens", None), getattr(response, "completion_tokens", None)))
        text = response.text if hasattr(response, "text") else str(response)
        ratings.append(_parse_rating(text))

    score = sum(_RATING_WEIGHTS[r] for r in ratings) / len(ratings)
    return replace(state, value_ratings=tuple(ratings), heuristic_score=score)


def reconstruct_expression_from_history(history: Sequence[str]) -> str | None:
    """Reconstruct the full parenthesized expression from step-by-step history.

    Tracks derived expressions as a FIFO pool per value token rather than a
    single dict entry, so two steps that produce the same intermediate value
    do not overwrite one another.
    """
    if not history:
        return None

    derived_pool: list[tuple[str, str]] = []
    last_expr: str | None = None

    def _consume_token(token: str) -> str:
        for idx, (val_tok, expr_str) in enumerate(derived_pool):
            if val_tok == token:
                derived_pool.pop(idx)
                return expr_str
        return token

    for step in history:
        match = _STEP_PARSE_RE.match(step.strip())
        if not match:
            return None
        left_tok, op, right_tok, result_tok = (
            match.group(1).strip(),
            match.group(2).strip(),
            match.group(3).strip(),
            match.group(4).strip(),
        )

        left_expr = _consume_token(left_tok)
        right_expr = _consume_token(right_tok)

        combined = f"({left_expr} {op} {right_expr})"
        derived_pool.append((result_tok, combined))
        last_expr = combined

    return last_expr


def _extract_numbers(problem: Any) -> list[int]:
    if isinstance(problem, dict) and "numbers" in problem:
        raw_numbers = problem["numbers"]
    elif hasattr(problem, "numbers"):
        raw_numbers = problem.numbers
    elif isinstance(problem, (list, tuple)):
        raw_numbers = problem
    else:
        raise TypeError(f"Unsupported problem format: {type(problem).__name__}")
    numbers = [int(n) for n in raw_numbers]
    if len(numbers) != 4:
        raise ValueError(f"Expected exactly 4 numbers, got {len(numbers)}.")
    return numbers


def solve_tot(
    problem: Any,
    seed: int | None = None,
    *,
    client: Any = None,
    model_id: str | None = None,
    breadth: int = 5,
    eval_samples: int = 3,
    target: float = 24.0,
) -> ToTResult:
    """Breadth-First Search Tree-of-Thoughts solver with exact-value tracking.

    Note: `seed` is accepted for runner compatibility only; because
    `generate_text()` takes no seed argument, runs are unseeded/repeated
    trials rather than reproducible seeded runs.
    """
    _ = seed
    if breadth <= 0:
        raise ValueError("breadth must be a positive integer.")
    if eval_samples <= 0:
        raise ValueError("eval_samples must be a positive integer.")

    initial_ints = _extract_numbers(problem)
    initial_state = ToTState(numbers=tuple(sorted(Fraction(n) for n in initial_ints)))

    if client is None:
        active_client, resolved_model_id = create_model_client()
    else:
        active_client = client
        resolved_model_id = model_id or ""

    started_at = time.perf_counter()
    llm_calls: list[int] = []
    token_usage: list[tuple[int | None, int | None]] = []
    states_expanded = 0

    frontier: list[ToTState] = [initial_state]
    max_steps = max(0, len(initial_ints) - 1)

    for _depth in range(max_steps):
        if not frontier:
            break

        candidates: list[ToTState] = []
        for state in frontier:
            states_expanded += 1
            expanded = expand_tot_state(
                state,
                active_client,
                resolved_model_id,
                target=target,
                llm_calls=llm_calls,
                token_usage=token_usage,
            )
            candidates.extend(expanded)

        if not candidates:
            break

        evaluated: list[ToTState] = []
        for cand in candidates:
            rated = evaluate_tot_state(
                cand,
                active_client,
                resolved_model_id,
                target=target,
                samples=eval_samples,
                llm_calls=llm_calls,
                token_usage=token_usage,
            )
            evaluated.append(rated)

            if len(rated.numbers) == 1:
                expr = reconstruct_expression_from_history(rated.history)
                verdict = evaluate_attempt(expr, initial_ints, target=int(target))
                if verdict.status == AttemptStatus.VALID:
                    return ToTResult(
                        numbers=tuple(initial_ints),  # type: ignore[arg-type]
                        solved=True,
                        expression=expr,
                        steps=rated.history,
                        elapsed_seconds=time.perf_counter() - started_at,
                        llm_calls=len(llm_calls),
                        states_expanded=states_expanded,
                        reason=verdict.reason,
                        prompt_tokens=sum(p for p, _ in token_usage if p is not None),
                        completion_tokens=sum(c for _, c in token_usage if c is not None),
                    )

        evaluated.sort(key=lambda s: s.heuristic_score, reverse=True)
        frontier = evaluated[:breadth]

    return ToTResult(
        numbers=tuple(initial_ints),  # type: ignore[arg-type]
        solved=False,
        expression=None,
        steps=(),
        elapsed_seconds=time.perf_counter() - started_at,
        llm_calls=len(llm_calls),
        states_expanded=states_expanded,
        reason="No valid expression reaching target found within breadth/depth budget.",
        prompt_tokens=sum(p for p, _ in token_usage if p is not None),
        completion_tokens=sum(c for _, c in token_usage if c is not None),
    )
