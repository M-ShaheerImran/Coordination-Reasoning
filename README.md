# coordgame

Two instances of the same model play repeated Battle of the Sexes. Reasoning is switched off or on per arm, and the same payoffs are run under a themed framing (Opera and Football) and a neutral one (Option A and Option B).

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Fill in `.env`, then `set -a; source .env; set +a`.

## Usage

```
coordgame preflight --config config/experiment.yaml
coordgame estimate --config config/experiment.yaml
coordgame run --config config/dry_run.yaml --dry-run
coordgame run --config config/experiment.yaml --sessions 3 --out results/pilot
coordgame estimate --config config/experiment.yaml --pilot results/pilot
coordgame run --config config/experiment.yaml
coordgame analyze --run results/main
coordgame coding-sheet --run results/main
pytest
```

- `preflight` makes one real call per family and level and prints whether reasoning was observed. It exits non-zero on a failed call, an unparseable reply, reasoning in an off arm, or no reasoning in a reasoning arm. `run` does this first unless `--skip-preflight` is given.
- `run` resumes. Sessions already complete in `rounds.jsonl` are skipped and partial sessions are dropped and replayed. Raising `sessions_per_cell` adds only the new sessions. Changing rounds, framings or a family's settings against an existing run is rejected.
- `run` stops after `max_errors` failed sessions and logs them to `errors.jsonl`.
- `--only claude qwen` restricts a run to those families. `--sessions N` overrides `sessions_per_cell`.
- `--dry-run` uses a synthetic player, writes to `results/dry_run` unless `--out` is given, and tags every row `dry_run: true`. Dry-run and real data cannot share a directory.
- `estimate` counts sessions and calls. With `--pilot` it fits input tokens against round number and extrapolates tokens, and cost when a family has `price: {input: ..., output: ...}` in dollars per million tokens.

## Design

Payoffs (A, B): both choose Opera or Option A gives (2, 1), both choose Football or Option B gives (1, 2), anything else gives (0, 0). Player A prefers the first option and player B the second.

- Each family in `config/experiment.yaml` lists its reasoning levels. `off` is required. Every level is played as symmetric self play. `mixed_matchups: true` adds off versus level pairs in both roles.
- Both players see the options in the same order. The order flips on odd session indices, so a first listed default can be told apart from a preference for one option.
- Prompts are built per role from the payoff table and show the full history with both scores.
- Replies are parsed strictly. An unparseable reply is retried up to `max_retries` times, then scored 0 for both and counted as invalid.
- One row per round goes to `rounds.jsonl`: choices, scores, raw text, reasoning trace when returned, reasoning token counts, usage.

## Analysis

`coordgame analyze` writes to `<run>/analysis`:

- `manipulation_check.csv`: share of calls with reasoning observed, per family and level. Off arms should be near 0, reasoning arms near 1.
- `cell_summary.csv`: mean coordination rate with bootstrap 95% CI per family, level, framing.
- `framing_effect.csv`: H1. Reasoning effect under each framing and their difference, with bootstrap CI. Pooled uses every non-off level.
- `effort_trend.csv`: H2. Spearman correlation between level rank and coordination, peak level, and the drop from peak to top level with a permutation p-value (the peak is selected from noisy means, so the raw drop is biased upward and is only read against the permutation null). Families with fewer than three levels are marked untestable.
- `trace_summary.csv`, `h3_high_coordination.csv`, `h3_modeling_correlation.csv`: H3. Regex coding of reasoning traces. `coding-sheet` exports a stratified sample for manual coding.
- `usage.csv`: token and latency means per family and level, for cost extrapolation from a pilot.
- `sessions.csv`, `report.md`, figures.

## Notes

- Model ids and effort values in the config follow the provider docs at the time of writing. Check each family with one real call before a full run.
- Current Claude and DeepSeek models reason by default, so off arms send an explicit disable. The manipulation check exists to catch that failing.
- For gpt-5, off maps to minimal effort, the lowest that model accepts. gpt-5.1 and later accept none.
- Claude traces come back as summaries, GPT traces are not returned, DeepSeek and Qwen return full reasoning content.
- No temperature is set for any provider.
- The code in this repository was written by Claude (Anthropic) with the project author directing the design.
