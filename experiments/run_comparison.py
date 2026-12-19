import argparse
from experiments.run_cot import run as run_cot
from experiments.run_tot import run as run_tot
from src.evaluator import success_rate_mean_std
from src.utils import write_json


def summarize(payload: list[dict[str, object]]) -> dict[str, object]:
    seed_rates = []
    for seed_result in payload:
        rows = seed_result["rows"]
        seed_rate = sum(row["solved"] for row in rows) / len(rows) * 100.0 if rows else 0.0
        seed_rates.append(seed_rate)
    mean_rate, spread = success_rate_mean_std(seed_rates)
    return {
        "seed_rates": seed_rates,
        "mean_success_rate": mean_rate,
        "std_success_rate": spread,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare CoT and ToT-BFS.")
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--seed", action="append", type=int, default=None)
    parser.add_argument("--output", default="results/comparison.json")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    seeds = args.seed if args.seed is not None else [42, 1234, 2026]

    cot = [run_cot(seed, args.benchmark) for seed in seeds]
    tot = [run_tot(seed, 5, args.benchmark) for seed in seeds]
    payload = {
        "benchmark": args.benchmark,
        "seeds": seeds,
        "cot": summarize(cot),
        "tot_bfs_b5": summarize(tot),
    }
    write_json(args.output, payload)


if __name__ == "__main__":
    main()



