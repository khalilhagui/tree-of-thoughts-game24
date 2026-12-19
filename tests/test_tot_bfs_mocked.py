from __future__ import annotations

from fractions import Fraction
from unittest.mock import MagicMock, patch

from src.tot_solver import ToTState, evaluate_tot_state, solve_tot


def test_evaluate_tot_state_three_samples_averaging() -> None:
    state = ToTState(numbers=(Fraction(8), Fraction(8), Fraction(3)))
    responses = [
        MagicMock(text="sure"),
        MagicMock(text="maybe"),
        MagicMock(text="impossible"),
    ]
    with patch("src.tot_solver.generate_text", side_effect=responses) as mock_gen:
        rated = evaluate_tot_state(state, client=object(), model_id="test-model", samples=3)

    assert mock_gen.call_count == 3
    assert rated.value_ratings == ("sure", "maybe", "impossible")
    assert rated.heuristic_score == 0.5


def test_solve_tot_breadth_pruning_keeps_top_b_states() -> None:
    """Level 1 expands [1, 2, 3, 4] into (3, 3, 4), (1, 4, 5), (1, 2, 7), etc.

    Ratings keep the top breadth=2 states—(3, 3, 4) and (1, 4, 5)—for depth-2
    expansion and prune the remaining candidates.
    """
    expanded_prompts_seen: list[str] = []

    def fake_generate(_client: object, _model_id: str, prompt: str) -> MagicMock:
        if "Propose candidate next steps" in prompt:
            expanded_prompts_seen.append(prompt)
            if "[1, 2, 3, 4]" in prompt:
                return MagicMock(text="1 + 2 = 3\n2 + 3 = 5\n3 + 4 = 7\n")
            return MagicMock(text="")
        if "[3, 3, 4]" in prompt:
            return MagicMock(text="sure")
        if "[1, 4, 5]" in prompt:
            return MagicMock(text="maybe")
        return MagicMock(text="impossible")

    with patch("src.tot_solver.generate_text", side_effect=fake_generate):
        result = solve_tot(
            [1, 2, 3, 4],
            client=object(),
            model_id="test-model",
            breadth=2,
            eval_samples=1,
        )

    assert result.solved is False
    assert result.states_expanded == 3  # 1 root + 2 survivors kept at breadth=2
    assert any("[3, 3, 4]" in p for p in expanded_prompts_seen)
    assert any("[1, 4, 5]" in p for p in expanded_prompts_seen)
    assert not any("[1, 2, 7]" in p for p in expanded_prompts_seen)


def test_solve_tot_early_termination_verified_by_real_evaluator() -> None:
    """End-to-end mocked BFS for [8, 6, 3, 1] -> 24 verified by real evaluate_attempt."""
    proposals = iter(
        [
            "8 * 6 = 48\n",
            "3 - 1 = 2\n",
            "48 / 2 = 24\n",
        ]
    )

    def fake_generate(_client: object, _model_id: str, prompt: str) -> MagicMock:
        if "Propose candidate next steps" in prompt:
            if "[2, 48]" in prompt:
                return MagicMock(text=next(proposals))
            if "[-2, 48]" in prompt:
                return MagicMock(text="")
            return MagicMock(text=next(proposals))
        if "[-2, 48]" in prompt:
            return MagicMock(text="impossible")
        return MagicMock(text="sure")

    with patch("src.tot_solver.generate_text", side_effect=fake_generate):
        result = solve_tot(
            [8, 6, 3, 1],
            client=object(),
            model_id="test-model",
            breadth=5,
            eval_samples=3,
        )

    assert result.solved is True
    assert result.expression == "((8 * 6) / (3 - 1))"
    assert result.steps == ("8 * 6 = 48", "3 - 1 = 2", "48 / 2 = 24")
