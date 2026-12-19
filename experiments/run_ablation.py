import argparse

from experiments.run_tot import run
from src.utils import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ToT breadth ablation.")
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--seed", action="append", type=int, default=[42, 1234, 2026])
    parser.add_argument("--output", default="results/ablation.json")
    args = parser.parse_args()

    payload = []
    for breadth in (1, 3, 5):
        for seed in args.seed:
            payload.append(run(seed, breadth, args.benchmark))
    write_json(args.output, payload)


if __name__ == "__main__":
    main()
