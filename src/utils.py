"""Shared benchmark loading, reproducibility, and result helpers."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Iterable


DEFAULT_SEEDS = (42, 1234, 2026)


def set_seed(seed: int) -> None:
    """Set the random seed used for Python-level sampling."""
    random.seed(seed)


def load_numbers(path: str | Path) -> list[list[int]]:
    """Load benchmark quadruples from JSON or CSV."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Benchmark file not found: {source}")

    if source.suffix.lower() == ".json":
        with source.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        rows = data if isinstance(data, list) else data["problems"]
        return [normalize_numbers(row) for row in rows]

    if source.suffix.lower() == ".csv":
        with source.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            return []
        if "numbers" in rows[0]:
            return [normalize_numbers(row["numbers"].split()) for row in rows]
        keys = [key for key in ("n1", "n2", "n3", "n4") if key in rows[0]]
        if len(keys) == 4:
            return [[int(row[key]) for key in keys] for row in rows]
        raise ValueError("CSV benchmark must contain numbers or n1,n2,n3,n4")

    raise ValueError("Benchmark must be .json or .csv")


def normalize_numbers(row: Iterable[int] | dict[str, object] | str) -> list[int]:
    """Convert a supported benchmark row to four integers."""
    if isinstance(row, str):
        values = row.split()
    elif isinstance(row, dict):
        values = row.get("numbers")
        if isinstance(values, str):
            values = values.split()
        elif isinstance(values, (list, tuple)):
            pass
        elif all(key in row for key in ("n1", "n2", "n3", "n4")):
            values = [row[key] for key in ("n1", "n2", "n3", "n4")]
        else:
            raise ValueError("A JSON benchmark row must contain a numbers field")
    else:
        values = row

    numbers = [int(value) for value in values]
    if len(numbers) != 4:
        raise ValueError(f"Game of 24 benchmark requires four numbers: {numbers}")
    if any(number <= 0 for number in numbers):
        raise ValueError(f"Game of 24 benchmark numbers must be positive: {numbers}")
    return numbers


def write_json(path: str | Path, payload: object) -> None:
    """Write machine-readable JSON with stable formatting."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_csv(path: str | Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Write a machine-readable experiment table."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
