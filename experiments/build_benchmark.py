"""Build the paper-style 901-1000 subset from 4nums ranking data."""

from __future__ import annotations

import html
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from src.utils import write_json

SOURCE_URL = "https://www.4nums.com/game/difficulties/"


def fetch_ranked_problems() -> list[list[int]]:
    request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "CMP5103-reproduction"})
    with urllib.request.urlopen(request, timeout=30) as response:
        text = response.read().decode("utf-8", errors="replace")

    rows = re.findall(r"<tr[^>]*>\s*(?:<td[^>]*>.*?</td>\s*){6}</tr>", text, re.DOTALL)
    ranked: list[list[int]] = []
    for row in rows:
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row, re.DOTALL)
        if len(cells) != 6:
            continue
        rank_text = re.sub(r"<[^>]+>", "", html.unescape(cells[0])).strip()
        puzzle_text = re.sub(r"<[^>]+>", "", html.unescape(cells[1])).strip()
        if not rank_text.isdigit():
            continue
        numbers = [int(value) for value in puzzle_text.split()]
        if len(numbers) == 4:
            ranked.append(numbers)
    if len(ranked) < 1000:
        raise RuntimeError(
            f"Expected at least 1000 ranked puzzles; parsed {len(ranked)}."
        )
    return ranked


def main() -> None:
    ranked = fetch_ranked_problems()
    subset = ranked[900:1000]
    output = {
        "description": "Paper-style 4nums ranks 901-1000. This is a live snapshot, not a frozen paper dataset.",
        "source_url": SOURCE_URL,
        "snapshot_utc": datetime.now(timezone.utc).isoformat(),
        "rank_range": [901, 1000],
        "problems": [{"rank": rank, "numbers": numbers} for rank, numbers in zip(range(901, 1001), subset)],
    }
    destination = Path("data/game24_901_1000.json")
    write_json(destination, output)
    print(f"Wrote {len(subset)} problems to {destination}")


if __name__ == "__main__":
    main()
