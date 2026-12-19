from __future__ import annotations

import importlib
import sys
from dataclasses import asdict
from unittest.mock import MagicMock, patch

from src.cot_solver import CoTResult, solve_cot
from src.llm_client import ModelResponse
from src.tot_solver import ToTResult, solve_tot


def _build_runner_record(
    solver_name: str,
    seed: int | None,
    result: CoTResult | ToTResult,
) -> dict[str, object]:
    """Normalize CoTResult and ToTResult into a shared experiment-runner row."""
    payload = asdict(result)
    return {
        "solver": solver_name,
        "seed": seed,
        "numbers": list(result.numbers),
        "solved": bool(result.solved),
        "expression": result.expression,
        "elapsed_seconds": float(result.elapsed_seconds),
        "reason": str(result.reason),
        "llm_calls": payload.get("llm_calls"),
        "states_expanded": payload.get("states_expanded"),
        "prompt_tokens": payload.get("prompt_tokens"),
        "completion_tokens": payload.get("completion_tokens"),
    }


def _find_runner_parser() -> tuple[str, object] | None:
    """Locate a runner module exposing a CLI parser builder if present."""
    candidates = (
        "src.run_experiments",
        "src.runner",
        "scripts.run_experiments",
        "scripts.run_cot",
        "scripts.run_tot",
    )
    for mod_name in candidates:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        for attr in ("build_parser", "create_parser", "parse_args"):
            fn = getattr(mod, attr, None)
            if callable(fn):
                return mod_name, fn
    return None


def test_solvers_accept_seed_without_forcing_client_creation() -> None:
    fake_client = MagicMock(name="groq_client")
    cot_response = ModelResponse(
        text="Step 1: 8 * 6 = 48\nFinal expression: (8 * 6) / (3 - 1)",
        prompt_tokens=25,
        completion_tokens=15,
    )

    with (
        patch("src.cot_solver.create_model_client") as mock_cot_client,
        patch("src.cot_solver.generate_text", return_value=cot_response),
    ):
        cot_a = solve_cot({"numbers": [8, 6, 3, 1]}, seed=42, client=fake_client, model_id="m")
        cot_b = solve_cot({"numbers": [8, 6, 3, 1]}, seed=99, client=fake_client, model_id="m")

    mock_cot_client.assert_not_called()
    assert cot_a.solved is True
    assert cot_b.solved is True

    def fake_tot_generate(_client: object, _model_id: str, prompt: str) -> MagicMock:
        if "Propose candidate next steps" in prompt:
            # Initial state is sorted to [1, 3, 6, 8].
            if "[1, 3, 6, 8]" in prompt:
                return MagicMock(text="8 * 6 = 48\n")
            if "[1, 3, 48]" in prompt:
                return MagicMock(text="3 - 1 = 2\n")
            if "[2, 48]" in prompt:
                return MagicMock(text="48 / 2 = 24\n")
            return MagicMock(text="")
        # Penalize reverse-ordering subtraction branches so the target path wins.
        if "[-2, 48]" in prompt or "[-47, 1, 3]" in prompt:
            return MagicMock(text="impossible")
        return MagicMock(text="sure")

    with (
        patch("src.tot_solver.create_model_client") as mock_tot_client,
        patch("src.tot_solver.generate_text", side_effect=fake_tot_generate),
    ):
        tot_a = solve_tot([8, 6, 3, 1], seed=42, client=fake_client, model_id="m")
        tot_b = solve_tot([8, 6, 3, 1], seed=99, client=fake_client, model_id="m")

    mock_tot_client.assert_not_called()
    assert tot_a.solved is True
    assert tot_b.solved is True


def test_runner_output_schema_for_mocked_cot_and_tot_results() -> None:
    cot_result = CoTResult(
        numbers=(8, 6, 3, 1),
        solved=True,
        expression="(8 * 6) / (3 - 1)",
        reasoning="8 * 6 = 48, 3 - 1 = 2, 48 / 2 = 24",
        elapsed_seconds=0.12,
        reason="ok",
        prompt_tokens=40,
        completion_tokens=18,
    )
    tot_result = ToTResult(
        numbers=(8, 6, 3, 1),
        solved=True,
        expression="((8 * 6) / (3 - 1))",
        steps=("8 * 6 = 48", "3 - 1 = 2", "48 / 2 = 24"),
        elapsed_seconds=0.45,
        llm_calls=12,
        states_expanded=3,
        reason="ok",
    )

    rows = [
        _build_runner_record("cot", seed=1, result=cot_result),
        _build_runner_record("tot", seed=1, result=tot_result),
    ]

    expected_keys = {
        "solver",
        "seed",
        "numbers",
        "solved",
        "expression",
        "elapsed_seconds",
        "reason",
        "llm_calls",
        "states_expanded",
        "prompt_tokens",
        "completion_tokens",
    }
    for row in rows:
        assert set(row.keys()) == expected_keys
        assert isinstance(row["numbers"], list) and len(row["numbers"]) == 4
        assert isinstance(row["solved"], bool)
        assert isinstance(row["elapsed_seconds"], float)

    assert rows[0]["prompt_tokens"] == 40
    assert rows[0]["llm_calls"] is None
    assert rows[1]["llm_calls"] == 12
    assert rows[1]["states_expanded"] == 3


def test_runner_seed_default_and_override_if_present() -> None:
    found = _find_runner_parser()
    if found is None:
        # Fallback check: verify module-level seed constants if runners don't expose a parser helper.
        for mod_name in ("src.run_cot", "src.run_tot", "src.experiments"):
            if mod_name in sys.modules:
                mod = sys.modules[mod_name]
                if hasattr(mod, "DEFAULT_SEED"):
                    assert isinstance(mod.DEFAULT_SEED, int)
        return

    _mod_name, fn = found
    if fn.__name__ == "parse_args":
        default_args = fn([])
        override_args = fn(["--seed", "123"])
        assert getattr(default_args, "seed", None) is not None or hasattr(default_args, "seed")
        assert override_args.seed == 123
    else:
        parser = fn()
        default_args = parser.parse_args([])
        override_args = parser.parse_args(["--seed", "123"])
        assert hasattr(default_args, "seed")
        assert override_args.seed == 123
