# Game of 24: Chain-of-Thought vs Tree of Thoughts

Research reproduction project comparing a Chain-of-Thought (CoT) baseline with Tree-of-Thoughts breadth-first search (ToT-BFS) on Game of 24, based on Yao et al. (2023).

## Project status

Both solver implementations, exact arithmetic validation, experiment runners, benchmark tooling, and report website are present. No measured model results are included. Live runs need a working Groq API key and model access; API availability and quota are account-specific.

## Setup

Use Python 3.10 or newer. Install dependencies and configure the Groq client:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
copy .env.example .env
```

Set `GROQ_API_KEY` and `MODEL_ID` in `.env`. `OPENAI_API_KEY` is accepted as a legacy fallback for the API key variable, but requests still go to Groq. Keep credentials out of version control.

## Validation

```powershell
py -m pytest -q
py -m unittest discover -s tests -v
```

## Benchmark

`data/game24_901_1000.json` is a timestamped snapshot for ranks 901–1000 from 4nums, not a historical frozen copy of the paper dataset. To refresh it:

```powershell
py -m experiments.build_benchmark
```

## Experiments

All runners default to `data/game24_901_1000.json`; pass `--benchmark` to select another JSON or CSV benchmark.

```powershell
py -m experiments.run_cot --seed 42 --seed 1234 --seed 2026
py -m experiments.run_tot --breadth 5 --seed 42 --seed 1234 --seed 2026
py -m experiments.run_comparison --seed 42 --seed 1234 --seed 2026
py -m experiments.run_ablation --seed 42 --seed 1234 --seed 2026
py -m experiments.plot_results --comparison results/comparison.json
```

Seeds control Python-level randomness. The current model client does not pass a seed to the provider, so repeated model outputs are not guaranteed to be deterministic. Results are written under `results/` only after actual API calls.

## Layout

- `src/game24.py`: safe expression evaluation with exact rational arithmetic and exact operand counting.
- `src/cot_solver.py`: sequential CoT prompt, response extraction, and independent validation.
- `src/tot_solver.py`: ToT state expansion, sampled state ratings, breadth-limited search, and terminal validation.
- `src/evaluator.py`: attempt classification and summary metrics.
- `src/llm_client.py`: Groq API integration.
- `experiments/`: benchmark, experiment, and plotting commands.
- `report/`: eight-section project website.

Open `report/index.html` directly or publish the `report/` directory with GitHub Pages.
