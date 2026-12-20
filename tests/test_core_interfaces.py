from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.cot_solver import CoTResult, extract_final_expression, solve_cot
from src.llm_client import ModelResponse


def test_extract_final_expression_accepts_markdown_emphasis() -> None:
    assert extract_final_expression("**Final expression:** **(7 * 4) - (10 - 6)**") == "(7 * 4) - (10 - 6)"


def test_solve_cot_uses_mocked_generate_text_without_network() -> None:
    fake_client = MagicMock(name="groq_client")
    fake_response = ModelResponse(
        text=(
            "Step 1: 8 - 3 = 5\n"
            "Step 2: 6 / 2 = 3\n"
            "Step 3: wait, try (8 / (3 - 8/3))? No, 8 * 6 / (3 - 1) = 24.\n"
            "Final expression: 8 * 6 / (3 - 1)"
        ),
        prompt_tokens=42,
        completion_tokens=28,
    )

    with (
        patch("src.cot_solver.create_model_client") as mock_create_client,
        patch("src.cot_solver.generate_text", return_value=fake_response) as mock_generate,
    ):
        result = solve_cot(
            {"numbers": [8, 6, 3, 1]},
            seed=7,
            client=fake_client,
            model_id="llama-3.3-70b-versatile",
        )

    mock_create_client.assert_not_called()
    mock_generate.assert_called_once()
    called_client, called_model, called_prompt = mock_generate.call_args.args
    assert called_client is fake_client
    assert called_model == "llama-3.3-70b-versatile"
    assert "8 6 3 1" in called_prompt

    assert isinstance(result, CoTResult)
    assert result.numbers == (8, 6, 3, 1)
    assert result.expression == "8 * 6 / (3 - 1)"
    assert result.solved is True
    assert result.elapsed_seconds >= 0.0
    assert result.prompt_tokens == 42
    assert result.completion_tokens == 28


def test_solve_cot_falls_back_to_create_model_client_when_client_omitted() -> None:
    fake_client = MagicMock(name="default_groq_client")
    fake_response = ModelResponse(
        text="Final expression: 1 + 2 + 3 + 4",
        prompt_tokens=10,
        completion_tokens=8,
    )

    with (
        patch(
            "src.cot_solver.create_model_client",
            return_value=(fake_client, "openai/gpt-oss-120b"),
        ) as mock_create_client,
        patch("src.cot_solver.generate_text", return_value=fake_response) as mock_generate,
    ):
        result = solve_cot([1, 2, 3, 4])

    mock_create_client.assert_called_once_with()
    mock_generate.assert_called_once()
    assert mock_generate.call_args.args[0] is fake_client
    assert mock_generate.call_args.args[1] == "openai/gpt-oss-120b"
    assert result.solved is False
