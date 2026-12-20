from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest


def _try_import(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def _runner_modules() -> list[tuple[str, Any]]:
    names = (
        "experiments.run_comparison",
        "experiments.run_ablation",
        "experiments.run_cot",
        "experiments.run_tot",
    )
    loaded = [(name, mod) for name in names if (mod := _try_import(name)) is not None]
    if not loaded:
        pytest.fail(f"None of the expected experiment modules could be imported: {names}")
    return loaded


def _extract_parser_or_main(mod: Any) -> tuple[Any | None, Any | None]:
    parser_fn = (
        getattr(mod, "build_parser", None)
        or getattr(mod, "create_parser", None)
        or getattr(mod, "parse_args", None)
    )
    main_fn = getattr(mod, "main", None)
    return parser_fn, main_fn


def _invoke_seed_check(mod_name: str, mod: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    parser_fn, main_fn = _extract_parser_or_main(mod)
    if parser_fn is not None:
        if parser_fn.__name__ == "parse_args":
            try:
                monkeypatch.setattr(sys, "argv", [mod_name])
                default_args = parser_fn()
                monkeypatch.setattr(sys, "argv", [mod_name, "--seed", "123"])
                override_args = parser_fn()
            except TypeError:
                default_args = parser_fn([])
                override_args = parser_fn(["--seed", "123"])
        else:
            parser = parser_fn()
            default_args = parser.parse_args([])
            override_args = parser.parse_args(["--seed", "123"])

        assert hasattr(default_args, "seed"), f"{mod_name} parser missing --seed"
        # Runners accept repeated --seed flags, so argparse returns a list.
        # Keep this check compatible with parsers that expose a scalar seed.
        assert override_args.seed in (123, [123])
        return

    if callable(main_fn):
        # Fallback when a runner parses sys.argv inside main() without exposing a parser helper.
        captured: list[Any] = []

        def _fake_run(*args: Any, **kwargs: Any) -> dict[str, Any]:
            captured.append((args, kwargs))
            return {"solved": True, "llm_calls": 1, "states_expanded": 1, "elapsed_seconds": 0.01}

        patches = [
            patch.object(mod, "run_cot", side_effect=_fake_run, create=True),
            patch.object(mod, "run_tot", side_effect=_fake_run, create=True),
        ]
        monkeypatch.setattr(sys, "argv", [mod_name, "--seed", "123", "--dry-run"])
        with patches[0], patches[1]:
            try:
                main_fn()
            except SystemExit as exc:
                assert exc.code in (0, None)
        return

    pytest.fail(f"{mod_name} exposes neither a parser helper nor main().")


def test_experiments_seed_default_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    for mod_name, mod in _runner_modules():
        _invoke_seed_check(mod_name, mod, monkeypatch)


@pytest.mark.parametrize(
    "module_name",
    [
        "experiments.run_comparison",
        "experiments.run_ablation",
        "experiments.run_cot",
        "experiments.run_tot",
    ],
)
def test_experiments_aggregation_with_mocked_runners(
    module_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _try_import(module_name)
    if mod is None:
        pytest.skip(f"{module_name} is not present in this checkout.")

    main_fn = getattr(mod, "main", None)
    if not callable(main_fn):
        pytest.fail(f"{module_name} does not expose callable main().")

    out_dir = tmp_path / module_name.replace(".", "_")
    out_dir.mkdir(parents=True, exist_ok=True)

    mock_cot_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    mock_tot_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def fake_run_cot(*args: Any, **kwargs: Any) -> dict[str, Any]:
        mock_cot_calls.append((args, kwargs))
        return {
            "solver": "cot",
            "numbers": [8, 6, 3, 1],
            "solved": True,
            "expression": "(8 * 6) / (3 - 1)",
            "elapsed_seconds": 0.05,
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "reason": "ok",
        }

    def fake_run_tot(*args: Any, **kwargs: Any) -> dict[str, Any]:
        mock_tot_calls.append((args, kwargs))
        return {
            "solver": "tot",
            "numbers": [8, 6, 3, 1],
            "solved": True,
            "expression": "((8 * 6) / (3 - 1))",
            "elapsed_seconds": 0.15,
            "llm_calls": 6,
            "states_expanded": 2,
            "reason": "ok",
        }

    argv_candidates = [
        [module_name, "--seed", "7", "--output-dir", str(out_dir)],
        [module_name, "--seed", "7", "--out-dir", str(out_dir)],
        [module_name, "--seed", "7", "--output", str(out_dir / "summary.json")],
    ]

    last_error: BaseException | None = None
    rc: Any = None
    used_exit = False

    with (
        patch.object(mod, "run_cot", side_effect=fake_run_cot, create=True),
        patch.object(mod, "run_tot", side_effect=fake_run_tot, create=True),
    ):
        for argv in argv_candidates:
            monkeypatch.setattr(sys, "argv", argv)
            try:
                rc = main_fn()
                last_error = None
                break
            except SystemExit as exc:
                rc = exc.code
                used_exit = True
                if exc.code in (0, None):
                    last_error = None
                    break
                last_error = exc

    if last_error is not None:
        pytest.fail(f"{module_name}.main() failed with {last_error!r}")
    if used_exit:
        assert rc in (0, None)

    if module_name == "experiments.run_cot":
        assert mock_cot_calls, "Expected run_cot to be called."
    elif module_name == "experiments.run_tot":
        assert mock_tot_calls, "Expected run_tot to be called."
    else:
        assert mock_cot_calls or mock_tot_calls, f"Expected solver entrypoints to be called by {module_name}."

    artifacts = [p for p in tmp_path.rglob("*") if p.is_file() and p.suffix in {".json", ".jsonl", ".csv"}]
    assert artifacts, f"Expected aggregated output files under {tmp_path}"

    json_checked = False
    for artifact in artifacts:
        text = artifact.read_text(encoding="utf-8").strip()
        if not text:
            continue
        if artifact.suffix == ".jsonl":
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
            assert rows
            json_checked = True
        elif artifact.suffix == ".json":
            payload = json.loads(text)
            assert payload
            json_checked = True
    assert json_checked or any(p.suffix == ".csv" for p in artifacts)
