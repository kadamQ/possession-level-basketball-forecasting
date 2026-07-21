# WebScraping_and_MCSim

This project is the practical implementation of the computer science BSc thesis *Web Scraping and Monte Carlo Simulations for Analytical Forecasting*, developed at Eszterházy Károly Catholic University.

## Project description

The project combines historical basketball statistics with Monte Carlo simulation for analytical forecasting. Historical NBA player-game, player-season, team-season, and schedule data used during the research were collected from RealGM and stored in a local MySQL/MariaDB database.

For a selected historical game, the system reconstructs the participating teams and players from information available before the game date. Player estimates are based on a rolling one-year history, with recent games receiving greater weight. The simulator then models the game as a sequence of offensive possessions and repeats the process for a configurable number of Monte Carlo epochs.

The simulation produces:

- home- and away-win probabilities;
- modal team scores;
- empirical score distributions;
- score-range and uncertainty summaries;
- runtime and calibration diagnostics.

The research evaluation also includes chronological reference models based on Elo ratings and rolling logistic regression.

## Simulation model

The simulation uses three main statistical table categories:

- **Individual games:** player statistics for specific game dates;
- **Player statistics:** seasonal player averages, positions, depth, and playing-time information;
- **Team statistics:** seasonal team-level descriptors such as pace and rebounding context.

For each target game, player statistics from the preceding 365 days are queried from the database. The most recent games receive stronger weights than older observations. Weighted sampling is then used for lineup construction, active-player selection, shooter selection, shot type, and possession-level events.

Each Monte Carlo epoch generates one possible final score. Repeating the simulation produces an empirical distribution of plausible game outcomes rather than only a single binary prediction.

## Repository structure

```text
controller/          player, roster, and team data preparation
model/               database access and NBA team identifiers
simulator/           possession-level simulation and Monte Carlo engine
scripts/             batch simulation, baselines, evaluation, and runtime tools
analysis/            calibration, bootstrap, and revision diagnostics
schema/              MySQL/MariaDB table definitions
synthetic_example/   synthetic demonstration database
results/             aggregate evaluation tables and figures
templates/           CSV input templates
tests/               offline unit tests
```

## Requirements

- Python 3.9 or later;
- MySQL or MariaDB;
- the Python packages listed in `requirements.txt`.

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

Linux or macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Database setup

1. Create a MySQL/MariaDB database.
2. Import `schema/schema.sql`.
3. Populate the tables required by the simulator.
4. Set the database URI through the `NBA_DB_URI` environment variable.

Example on Windows PowerShell:

```powershell
$env:NBA_DB_URI = "mysql://USER:PASSWORD@HOST:3306/DATABASE"
```

Example on Linux or macOS:

```bash
export NBA_DB_URI="mysql://USER:PASSWORD@HOST:3306/DATABASE"
```

A small synthetic example can be loaded with:

```text
synthetic_example/synthetic_demo.sql
```

Then run:

```bash
python scripts/run_synthetic_demo.py
```

## Batch Monte Carlo simulation

Prepare an input CSV based on `templates/mc_input_template.csv`, then run:

```bash
python scripts/batch_mc_export_cached.py \
  --input mc_input.csv \
  --output mc_predictions.csv \
  --epochs 1000 \
  --db-uri "$NBA_DB_URI" \
  --game-type regular \
  --resume
```

## Baselines and evaluation

Generate chronological Elo and rolling logistic-regression predictions:

```bash
python scripts/baseline_pipeline.py \
  --schedule schedule.csv \
  --output-dir baseline_output
```

Evaluate a Monte Carlo export against the baselines:

```bash
python scripts/evaluate_mc_with_home_prior.py \
  --baseline baseline_output/baseline_predictions.csv \
  --mc mc_predictions.csv \
  --out evaluation.csv
```

Multiple independent Monte Carlo runs can be averaged with:

```bash
python scripts/evaluate_mc_run_average.py \
  --baseline baseline_output/baseline_predictions.csv \
  --mc-files run1.csv,run2.csv,run3.csv \
  --out-metrics run_average_metrics.csv \
  --out-diagnostics run_average_diagnostics.csv \
  --out-average run_average_predictions.csv
```