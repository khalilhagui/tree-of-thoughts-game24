import argparse
import time

from src.cot_solver import solve_cot
from src.utils import DEFAULT_SEEDS, load_numbers, set_seed, write_json


def run(seed: int, benchmark: str) -> dict[str, object]:
    set_seed(seed)
    problems = load_numbers(benchmark)
    started = time.perf_counter()
    rows = []
    for problem in problems:
        try:
            rows.append(solve_cot(problem, seed=seed).__dict__)
        except NotImplementedError as error:
            raise SystemExit(str(error)) from error
    return {
        "method": "CoT",
        "seed": seed,
        "benchmark": benchmark,
        "problem_count": len(problems),
        "elapsed_seconds": time.perf_counter() - started,
        "rows": rows,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the CoT baseline.")
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--seed", action="append", type=int, default=None)
    parser.add_argument("--output", default="results/cot.json")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    seeds = args.seed if args.seed is not None else list(DEFAULT_SEEDS)
    payload = [run(seed, args.benchmark) for seed in seeds]
    write_json(args.output, payload)


if __name__ == "__main__":
    main()


