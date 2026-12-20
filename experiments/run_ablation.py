import argparse

from experiments.run_tot import run as run_tot
from src.utils import write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ToT breadth ablation.")
    parser.add_argument("--benchmark", default="data/game24_901_1000.json")
    parser.add_argument("--seed", action="append", type=int, default=None)
    parser.add_argument("--output", default="results/ablation.json")
    parser.add_argument("--output-dir", "--out-dir", dest="output_dir")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    seeds = args.seed if args.seed is not None else [42, 1234, 2026]

    payload = []
    stop = False
    for breadth in (1, 3, 5):
        for seed in seeds:
            seed_result = run_tot(seed, breadth, args.benchmark)
            payload.append(seed_result)
            if seed_result.get("api_errors"):
                stop = True
                break
        if stop:
            break
    output = f"{args.output_dir}/ablation.json" if args.output_dir else args.output
    write_json(output, payload)


if __name__ == "__main__":
    main()


