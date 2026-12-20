import argparse
import time

from src.cot_solver import solve_cot
from src.llm_client import LLMRequestError
from src.utils import (
    DEFAULT_SEEDS,
    estimate_groq_cost_usd,
    experiment_metadata,
    load_numbers,
    set_seed,
    write_json,
)


def run(seed: int, benchmark: str) -> dict[str, object]:
    set_seed(seed)
    problems = load_numbers(benchmark)
    started = time.perf_counter()
    rows = []
    api_errors: list[str] = []
    for problem in problems:
        try:
            rows.append(solve_cot(problem, seed=seed).__dict__)
        except LLMRequestError as error:
            api_errors.append(str(error))
            break
    prompt_tokens = sum(row.get("prompt_tokens") or 0 for row in rows)
    completion_tokens = sum(row.get("completion_tokens") or 0 for row in rows)
    return {
        "method": "CoT",
        "seed": seed,
        "benchmark": benchmark,
        "problem_count": len(problems),
        "elapsed_seconds": time.perf_counter() - started,
        "rows": rows,
        "api_errors": api_errors,
        "metadata": experiment_metadata(benchmark, solver="cot", seed=seed),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "estimated_cost_usd": estimate_groq_cost_usd(prompt_tokens, completion_tokens),
    }


# Named entry point used by comparison tools and integrations.
run_cot = run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the CoT baseline.")
    parser.add_argument("--benchmark", default="data/game24_901_1000.json")
    parser.add_argument("--seed", action="append", type=int, default=None)
    parser.add_argument("--output", default="results/cot.json")
    parser.add_argument("--output-dir", "--out-dir", dest="output_dir")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    seeds = args.seed if args.seed is not None else list(DEFAULT_SEEDS)
    payload = []
    for seed in seeds:
        seed_result = run_cot(seed, args.benchmark)
        payload.append(seed_result)
        if seed_result.get("api_errors"):
            break
    output = f"{args.output_dir}/cot.json" if args.output_dir else args.output
    write_json(output, payload)


if __name__ == "__main__":
    main()


