"""Generate original SVG figures from actual JSON experiment results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def bar_chart(labels: list[str], values: list[float | None], title: str) -> str:
    width, height = 720, 420
    margin = 60
    chart_height = height - 2 * margin
    chart_width = width - 2 * margin
    scale = chart_height / 100.0
    bars = []
    for index, (label, value) in enumerate(zip(labels, values)):
        bar_width = chart_width / max(len(values), 1) * 0.6
        x = margin + index * chart_width / len(values) + bar_width * 0.33
        if value is None:
            bars.append(
                f'<rect x="{x:.1f}" y="{height - margin - 2:.1f}" width="{bar_width:.1f}" '
                f'height="2" fill="#aab4bc"/>'
                f'<text x="{x + bar_width / 2:.1f}" y="{height - margin - 10:.1f}" '
                f'text-anchor="middle">N/A</text>'
                f'<text x="{x + bar_width / 2:.1f}" y="{height - 25:.1f}" '
                f'text-anchor="middle">{label}</text>'
            )
            continue
        bar_height = value * scale
        y = height - margin - bar_height
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" '
            f'height="{bar_height:.1f}" fill="#315a7d"/>'
            f'<text x="{x + bar_width / 2:.1f}" y="{y - 8:.1f}" '
            f'text-anchor="middle">{value:.1f}%</text>'
            f'<text x="{x + bar_width / 2:.1f}" y="{height - 25:.1f}" '
            f'text-anchor="middle">{label}</text>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'role="img" aria-label="{title}">'
        f'<rect width="100%" height="100%" fill="white"/>'
        f'<text x="{width / 2}" y="30" text-anchor="middle" '
        f'font-family="sans-serif" font-size="18">{title}</text>'
        f'{"".join(bars)}</svg>'
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot actual JSON experiment results.")
    parser.add_argument("--comparison", required=True)
    parser.add_argument("--output", default="report/assets/comparison.svg")
    args = parser.parse_args()

    source = Path(args.comparison)
    if not source.exists():
        raise SystemExit(f"Missing comparison result: {source}")
    with source.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    labels = ["CoT", "ToT BFS b=5"]
    values = [
        payload["cot"].get("mean_success_rate"),
        payload["tot_bfs_b5"].get("mean_success_rate"),
    ]
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        bar_chart(labels, values, "Measured success; N/A means no completed run"),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
