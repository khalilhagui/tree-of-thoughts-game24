import argparse

from experiments.run_tot import run
from src.utils import write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ToT breadth ablation.")
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--seed", action="append", type=int, default=None)
    parser.add_argument("--output", default="results/ablation.json")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    seeds = args.seed if args.seed is not None else [42, 1234, 2026]

    payload = []
    for breadth in (1, 3, 5):
        for seed in seeds:
            payload.append(run(seed, breadth, args.benchmark))
    write_json(args.output, payload)


if __name__ == "__main__":
    main()


