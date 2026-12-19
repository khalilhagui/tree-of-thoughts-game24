# Game of 24: Chain-of-Thought vs Tree of Thoughts

Research reproduction project for Yao et al. (2023), *Tree of Thoughts: Deliberate Problem Solving with Large Language Models*.

The assigned comparison is Chain-of-Thought against Tree of Thoughts with breadth-first search on Game of 24. Core CoT and ToT solver implementations are student-authored work and are intentionally not supplied here.

## Current status

Project setup and independent arithmetic validation are in progress. No model runs or experimental results have been produced yet.

## Environment

Use Python 3.13 or another supported Python 3 version. Create an isolated environment with `python -m venv .venv`, activate it, then install dependencies from `requirements.txt` after the model provider is selected.

Copy `.env.example` to `.env` and add credentials only after choosing a provider. Never commit `.env`.

## Work in progress

- `src/game24.py`: safe expression evaluator using exact rational arithmetic and exact operand counting.
- `tests/test_game24.py`: validator tests.
- CoT and ToT algorithms: to be implemented by the student.

## Phase 3 architecture

The repository keeps only modules that support the assigned reproduction.

- `src/game24.py`: independent, safe Game of 24 expression validation.
- `src/cot_solver.py`: student-authored Chain-of-Thought baseline.
- `src/tot_solver.py`: student-authored Tree-of-Thoughts breadth-first solver.
- `src/evaluator.py`: result classification and experiment metrics.
- `src/llm_client.py`: provider-specific API access, selected after the model/provider decision.
- `src/utils.py`: small shared configuration and reproducibility helpers.
- `experiments/`: controlled CoT, ToT, and comparison entry points.
- `results/`: generated machine-readable experiment output only.
- `tests/`: behavior tests for arithmetic, solvers, search termination, and metrics.
- `report/`: the required eight-section GitHub Pages project website.

No core CoT or ToT implementation is included. The project will provide prompts, pseudocode,
tests, and review guidance while the student-authored solver logic is developed in later phases.

## Configuration

Copy `.env.example` to `.env` and provide credentials only after choosing the model provider and
model identifier. Never commit `.env` or API keys.

The current placeholder deliberately does not select a model. A provider-specific dependency
and model identifier must be recorded before live API experiments begin.

## Installation

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
copy .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. Never commit `.env`.
Set `MODEL_ID` to an available model and keep `TEMPERATURE=0.7` for reproduction.

## Test commands

```powershell
py -m pytest -q
py -m unittest discover -s tests -v
```

## Benchmark

```powershell
py -m experiments.build_benchmark
```

The benchmark script downloads the public 4nums difficulty ranking and writes ranks
901-1000 to `data/game24_901_1000.json`. Rankings change over time, so the snapshot
timestamp and source URL are retained. It is not presented as a frozen copy of the
paper's historical 100-problem dataset.

## Experiment commands

```powershell
py -m experiments.run_cot --benchmark data/game24_901_1000.json --seed 42 --seed 1234 --seed 2026
py -m experiments.run_tot --benchmark data/game24_901_1000.json --breadth 5 --seed 42 --seed 1234 --seed 2026
py -m experiments.run_comparison --benchmark data/game24_901_1000.json --seed 42 --seed 1234 --seed 2026
py -m experiments.run_ablation --benchmark data/game24_901_1000.json --seed 42 --seed 1234 --seed 2026
py -m experiments.plot_results --comparison results/comparison.json
```

Live commands require the student-authored core solvers and a valid local API key.
They stop with an explicit `NotImplementedError` rather than inventing results.

## Current API status

The local key is configured, but live smoke testing returned HTTP 429:
`credit_balance_exhausted`. Add API credits before executing model calls.

## Core implementation boundary

The repository supplies prompt/extraction support and independent validation, but
`solve_cot` and `solve_tot` remain unimplemented for the student's personal
implementation:

- `src/cot_solver.py`: implement the sequential CoT call and marked expression extraction integration.
- `src/tot_solver.py`: implement state expansion, candidate generation, state evaluation,
  breadth ranking, depth-three search, and independent terminal validation.
- Student implementations must pass `tests/test_core_interfaces.py` and the solver tests
  added when implementation is supplied.

## Website

Open `report/index.html` directly or enable GitHub Pages for the `report/` folder.
The website contains no simulated experimental results.
