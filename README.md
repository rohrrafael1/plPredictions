# Premier League Predictions

A personal research project estimating Premier League home-win, draw, and away-win probabilities from historical match results. The complete implementation combines multinomial logistic regression with a regularized Poisson goal model and an offline matchup dashboard.

## Current status

The seven-stage publication is complete: data and provenance, chronological features, logistic and Poisson models, baselines, the combined ensemble, monthly walk-forward evaluation, exported historical predictions, and an offline dashboard.

## Open the dashboard

Download or clone this repository and open `dashboard.html` in your browser. It works offline without Python or a server; GitHub's file view displays the source instead of running it. The report is a historical November 10, 2026 snapshot with completed results only through September 20, 2026.

![Offline matchup explorer and historical evaluation](docs/dashboard.png)

To regenerate the dashboard from the included report without retraining, run `python build_dashboard.py`. To recreate the saved ensemble first, set up the environment below and run `python train.py --as-of 2026-11-10`. Then predict an independent matchup with `python predict.py --home Arsenal --away Chelsea --date 2026-11-21`, or pass `--fixtures my-fixtures.csv --output work/predictions.csv` using CSV columns `date,home,away`. Dates must follow the saved fitting date. Generated model files are not committed; load only trusted joblib files.

The optional Windows helper `Refresh model.ps1` uses `.venv` or Python on your PATH. By default it downloads current upstream data and refits; this replaces the historical snapshot and can change evaluation splits. Use `powershell -File ".\Refresh model.ps1" -Offline -AsOf 2026-11-10` for the included historical data. No refresh is scheduled by this repository.

See [EVALUATION.md](EVALUATION.md) for reproduction commands, chronology, results, and limitations. The original historical experiment has been reproduced; these are not new untouched test results.

## Modeling approach

- Logistic regression estimates match-outcome probabilities using Elo difference, recent scoring and points form, venue form, Premier League rest days, and prior league experience.
- The Poisson component estimates team goal rates from attack and defence effects, home advantage, recency weighting, and regularization. Score probabilities assume independent home and away goal counts.
- The saved implementation selected a 50/50 probability blend using earlier validation seasons. Exact-score and goal-total outputs come from the Poisson component alone, so they need not agree exactly with the blended outcome probabilities. Predicted goal totals are not shot-based xG statistics.

## Evaluation design

Run `python train.py --as-of 2026-11-10` using the pinned environment and included snapshot to reproduce validation selection, monthly held-out predictions, report exports, and a local saved ensemble. Run all checks with `python -m unittest -v test_data test_features test_logistic test_poisson tests test_evaluation`. Generated models are ignored by Git; reports are included for inspection.

The regenerated selection, metrics, and all 380 held-out prediction rows match the original package. The ensemble achieved 184/380 correct outcomes (48.42%), versus 182/380 (47.89%) for Elo-only and 162/380 (42.63%) for historical frequencies. Ensemble log loss was 1.02368. Its advantage over Elo-only is small; no statistical superiority or market edge is established. Draw recall was zero. All 56 checks passed across the existing suites and new walk-forward checks.

The saved implementation uses 2023/24 and 2024/25 for validation and 2025/26 for a held-out, monthly walk-forward evaluation. Model settings are selected on validation data before test metrics are computed. Models refit using earlier dates only; all matches on a given date receive features before that day's results update team history. Feature scaling is fitted only on training rows.

Evaluation and prediction exports are in `reports/`. Subsequent experiments informed by the already-inspected test results must be identified as exploratory rather than presented as a new untouched holdout. Exact scores and goal totals have not been separately backtested.

## Data freshness and limitations

The original November 10, 2026 snapshot contains completed results only through **September 20, 2026**. It is a historical snapshot, not a current live forecasting service. A fresh download may contain different data; offline reproduction will require the original snapshot.

The approach does not include injuries, lineups, transfers, cup matches, shot-based xG, or bookmaker odds. Promoted clubs have limited comparable league history. In the saved evaluation, no draw was the highest-probability outcome, although each match received a nonzero draw probability. Exact-score outputs were not separately backtested, and there is no demonstrated betting-profit claim.

## Environment preparation

Python 3.12 is the intended environment. From the repository root:

```sh
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux:

```sh
.venv/bin/python -m pip install -r requirements.txt
```

The pinned versions record the original implementation's environment. See VERIFICATION.md for the final clean-environment reproduction check. No local app installation or machine-specific library path is required by these instructions.

## Prepare and verify data

After installing dependencies, use your environment's Python to run these commands from the repository root (Windows: `.\.venv\Scripts\python.exe`; macOS/Linux: `.venv/bin/python`):

```sh
python -m unittest -v test_data
python download_data.py --offline --as-of 2026-11-10
```

The first command checks parsing, missing results, duplicate/invalid inputs, offline behavior, source checksums, and agreement between raw snapshots and normalized rows. The second rebuilds `data/matches.csv` from the included raw snapshots without accessing the network. It also writes `data/manifest.json`, retaining recorded retrieval timestamps for unchanged source files. Both commands were checked with Python 3.12 and pandas 3.0.1; see VERIFICATION.md for the final full-environment check.

To fetch the current upstream archive instead:

```sh
python download_data.py --refresh
```

Refreshing replaces the raw snapshots and changes the historical input. Preserve a copy or use `--data-dir` to choose a separate data directory before comparing with the saved evaluation. With neither `--offline` nor `--refresh`, existing season files are reused and missing files are downloaded. Unreported scores, including past-dated fixtures, remain missing; results after `--as-of` are excluded from completed outcomes. A historical cutoff does not reconstruct original publication timestamps.

The snapshot-specific test expects the included November 10 archive; it intentionally needs updating or an explicit historical copy if you replace that archive. The original snapshot contains 6,130 completed matches through September 20, 2026.

## Build chronological features

After preparing the environment, run:

```sh
python features.py --as-of 2026-11-10 --output work/features.csv
python -m unittest -v test_data test_features
```

As above, replace `python` with your environment's Python executable. The exporter reads `data/matches.csv`, keeps completed results on or before the cutoff, and writes sorted match metadata plus 11 pre-match feature columns. The included snapshot produces 6,130 rows through September 20, 2026. Output under `work/` is ignored by Git. `--input` accepts a different normalized dataset.

The exported CSV includes actual goals and outcomes as historical metadata/labels. They are **not input features**. Use the explicit `FEATURE_COLUMNS` list from `features.py` when fitting a model; do not fit on every column in the exported CSV. No scaler or prediction model is fitted by this command.

See [FEATURES.md](FEATURES.md) for feature meanings, initialization, update rules, and the programmatic API. Tests cover changing future results, same-day isolation, input-order invariance, independent future scenarios, invalid inputs, and snapshot consistency. The feature values were also compared with the original implementation and matched exactly on all 6,130 completed matches. This validates feature chronology; it does not reconstruct upstream publication timestamps or establish model accuracy.

## Train logistic regression and baselines

Using your environment's Python, run:

```sh
python logistic_model.py --as-of 2026-11-10 --output work/logistic.joblib
python -m unittest -v test_data test_features test_logistic
```

This fits an Elo-plus-form multinomial logistic model, an Elo-only logistic baseline, and an add-one-smoothed outcome-frequency baseline. It saves a local snapshot with team history. The first two seasons initialize features; parameter fitting begins in 2012/13. This command uses inherited settings (`C=0.1`, 1,460-day half-life for the full model; `C=1`, the same half-life for Elo-only). It does **not** rerun validation, select settings, or evaluate historical predictive accuracy. The models are snapshots, separate from the ensemble evaluation described in EVALUATION.md.

To also predict a fixture CSV with `date,season,home,away` columns:

```sh
python logistic_model.py --as-of 2026-11-10 --fixtures my-fixtures.csv --predictions work/logistic_predictions.csv
```

Use canonical team names from `data/matches.csv`, season labels such as `2026-27`, and dates strictly after the fitting date. Unknown clubs receive initialized feature values and are flagged in the output. Each fixture is an independent scenario; predictions do not simulate intermediate results. Output includes home/draw/away probabilities for each model, not goal forecasts. The included data remains stale at September 20, 2026 even when the fitting date is later.

See [LOGISTIC_MODEL.md](LOGISTIC_MODEL.md) for fitting details and API contracts. Saved joblib files use pickle-based serialization; load only files you trust. Generated models and example predictions stay under the ignored `work/` directory.

## Train the Poisson goal model

Using your environment's Python, run:

```sh
python train_poisson.py --as-of 2026-11-10 --output work/poisson.joblib
python -m unittest -v test_data test_features test_logistic test_poisson
```

To also forecast a CSV with `date,season,home,away` columns:

```sh
python train_poisson.py --as-of 2026-11-10 --fixtures my-fixtures.csv --predictions work/poisson_predictions.csv
```

Dates must be strictly after the saved fitting date. The output includes home/draw/away probabilities, expected goal totals, a modal scoreline and its probability, both-teams-to-score probability, over-2.5-goals probability, and unknown-club flags. These outputs come only from Poisson; they are not the ensemble or shot-based xG. Unknown clubs use league-average attack/defence effects. The inherited snapshot settings are a 365-day half-life and ridge penalty of 0.005; no validation search or backtest is performed by this command.

See [POISSON_MODEL.md](POISSON_MODEL.md) for equations, interfaces, and limitations. Goal counts are assumed independent. Scoreline and goal-total accuracy has not been separately evaluated. The included data cutoff remains September 20, 2026. Generated files stay under ignored `work/`; load only trusted joblib files.

## Data attribution and licensing

Match data originates from [OpenFootball's football.json archive](https://github.com/openfootball/football.json). The source dataset is distributed under CC0-1.0; its supplied terms are preserved in [DATA_LICENSE.md](DATA_LICENSE.md). See [DATA_SOURCES.md](DATA_SOURCES.md) for provenance and snapshot details.

The data dedication applies to the source dataset. A license for this project's code has not yet been selected. This personal research project is not affiliated with the Premier League.
