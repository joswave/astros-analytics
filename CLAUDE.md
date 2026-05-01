# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project intent

Baseball analytics and ML learning project covering the **entire Houston Astros organization** — the MLB club and the full minor league system. Current focus: the 2026 season. The user is learning ML fundamentals through real Astros questions, progressing from exploratory data analysis to predictive modeling (game outcomes, pitch classification, prospect projections) and visualizations. Treat tasks as teaching opportunities — explain what a model/metric is doing and why it fits the question, not just the code.

## Astros organization (in scope)

- **MLB**: Houston Astros
- **AAA**: Sugar Land Space Cowboys
- **AA**: Corpus Christi Hooks
- **High-A**: Asheville Tourists
- **Single-A**: Fayetteville Woodpeckers

When the user references "the farm," "the system," or "prospects," all four affiliates above are in scope.

## Players being tracked

Active watchlist (expand as the user adds names):

- **MLB**: Yordan Alvarez (2026: hot start, worth ongoing tracking)
- **Prospects**: Ethan Frey, Kevin Alvarez, Xavier Neyens, Zach Cole

Affiliate level for each prospect is not yet recorded here — confirm with the user or look up current assignment before generating analysis tied to a specific level. When the user says "the watchlist" or "our guys," the players above are in scope.

## Environment

- Python 3.14 (`venv/pyvenv.cfg`), virtualenv lives in `venv/` at the repo root.
- Activate (Git Bash on Windows): `source venv/Scripts/activate`
- Activate (PowerShell): `venv\Scripts\Activate.ps1`
- Deactivate: `deactivate`

## Stack

- **pandas** — tabular data wrangling
- **scikit-learn** — modeling (classification, regression, model selection, metrics)
- **matplotlib / seaborn** — visualization
- **Jupyter** — primary working surface (notebooks)

## Data sources

- **MLB**: `pybaseball` for Statcast and historical MLB data. It caches pulls to disk; re-running the same query is cheap. Respect rate limits on large date ranges.
- **MiLB**: `pybaseball` does **not** cover the minor leagues. Affiliate stats and prospect data require other sources — typically the MLB Stats API (e.g. via `mlb-statsapi` or direct HTTP), FanGraphs MiLB leaderboards, or Baseball Reference minors pages. Choose per task; don't assume `pybaseball` will return Sugar Land / Corpus Christi / Asheville / Fayetteville data.

## Common commands

- Install a package: `pip install <name>`
- Snapshot dependencies: `pip freeze > requirements.txt`
- Install from snapshot: `pip install -r requirements.txt`
- Start Jupyter: `jupyter lab` (or `jupyter notebook`)

No lint, test, or build tooling is configured yet — do not invent commands for them.

## Working conventions

- **Frame work as a baseball question first.** Pick the question (e.g. "is the Hooks lineup outperforming its expected wOBA in 2026?"), then choose data, features, and model. The model serves the question.
- **Avoid temporal leakage.** Baseball data is time-ordered. Predicting games or projecting prospects: train on earlier seasons/cohorts and validate on later ones — never random `train_test_split` across seasons. Especially important for prospect projections, where the whole point is to predict *future* development.
- **Don't naively pool MLB and MiLB samples.** Different sample sizes, park factors, ball specs, and competition levels. If combining levels (e.g. for prospect projection), apply level adjustments / MLEs (major-league equivalents) and document the assumption.
- **Justify model and metric.** When picking an estimator, note why it fits (linear baseline first, tree-based for non-linear interactions, etc.). Match the metric to the question — accuracy is rarely right for imbalanced events; prefer ROC-AUC, log-loss, calibration, or domain metrics (wOBA, FIP, K%, BB%) when relevant.
- **Cache heavy pulls.** Save derived DataFrames to `parquet` or `csv` so notebooks aren't re-pulling Statcast ranges every kernel restart.

## Repo state

The project is in its earliest stage: no source files, notebooks, or data directories exist yet. Do not assume any layout. When creating the first notebook or module, propose a structure (e.g. `notebooks/`, `data/raw/`, `data/processed/`, `src/`) and confirm with the user before scaffolding.
