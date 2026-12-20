import argparse
from experiments.run_cot import run as run_cot
from experiments.run_tot import run as run_tot
from src.evaluator import success_rate_mean_std
from src.utils import estimate_groq_cost_usd, write_json


def summarize(payload: list[dict[str, object]]) -> dict[str, object]:
    seed_rates: list[float] = []
    observed_seeds: list[dict[str, object]] = []
    for seed_result in payload:
        rows = seed_result.get("rows")
        if rows is None:
            rows = [seed_result]
        if not rows:
            continue
        seed_rate = sum(row["solved"] for row in rows) / len(rows) * 100.0 if rows else 0.0
        seed_rates.append(seed_rate)
        observed_seeds.append({"seed": seed_result.get("seed"), "attempted": len(rows), "success_rate": seed_rate})
    mean_rate, spread = success_rate_mean_std(seed_rates)
    prompt_tokens = sum(seed_result.get("prompt_tokens", 0) for seed_result in payload)
    completion_tokens = sum(seed_result.get("completion_tokens", 0) for seed_result in payload)
    return {
        "seed_rates": seed_rates,
        "observed_seeds": observed_seeds,
        "mean_success_rate": mean_rate if seed_rates else None,
        "std_success_rate": spread if seed_rates else None,
        "benchmark_problem_count": sum(seed_result.get("problem_count", 0) for seed_result in payload),
        "attempted_problem_count": sum(len(seed_result.get("rows", [])) for seed_result in payload),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "estimated_cost_usd": estimate_groq_cost_usd(prompt_tokens, completion_tokens),
        "api_errors": [error for seed_result in payload for error in seed_result.get("api_errors", [])],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare CoT and ToT-BFS.")
    parser.add_argument("--benchmark", default="data/game24_901_1000.json")
    parser.add_argument("--seed", action="append", type=int, default=None)
    parser.add_argument("--output", default="results/comparison.json")
    parser.add_argument("--output-dir", "--out-dir", dest="output_dir")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    seeds = args.seed if args.seed is not None else [42, 1234, 2026]

    cot = []
    for seed in seeds:
        seed_result = run_cot(seed, args.benchmark)
        cot.append(seed_result)
        if seed_result.get("api_errors"):
            break
    tot = []
    if not any(seed_result.get("api_errors") for seed_result in cot):
        for seed in seeds:
            seed_result = run_tot(seed, 5, args.benchmark)
            tot.append(seed_result)
            if seed_result.get("api_errors"):
                break
    payload = {
        "benchmark": args.benchmark,
        "seeds": seeds,
        "cot": summarize(cot),
        "tot_bfs_b5": summarize(tot),
    }
    output = f"{args.output_dir}/comparison.json" if args.output_dir else args.output
    write_json(output, payload)


if __name__ == "__main__":
    main()



