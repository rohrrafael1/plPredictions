# Historical ensemble evaluation

This publishes and reproduces the original November 10, 2026 experiment. Its results were already inspected before this publication; this is not a newly untouched holdout or evidence from live deployment. No draw thresholds or new settings were tuned during publication.

## Reproduce

Using the pinned environment and included raw snapshot:

```sh
python download_data.py --offline --as-of 2026-11-10
python train.py --as-of 2026-11-10
python -m unittest -v test_data test_features test_logistic test_poisson tests test_evaluation
```

The command performs model selection, saves settings before computing test metrics, exports historical predictions, and finally fits a production snapshot. It also generates matchup report data for the dashboard planned for the final publication stage. It does not download results. Generated model files are local outputs, not prerequisites for reproducing this run. Load only trusted joblib files.

## Chronology and selection

The 2010/11 and 2011/12 seasons initialize feature history; fitting starts in 2012/13. The original run uses 2023/24 and 2024/25 for validation (760 matches) and 2025/26 for historical testing (380 matches). Available 2026/27 results form a separate 50-match later check.

Four logistic configurations and four Poisson configurations are compared by validation log loss. After selecting the best of each family, five logistic blend weights (0, 0.25, 0.5, 0.75, 1) are compared on the same validation seasons. The selected setting is a 50/50 blend: logistic C=0.1 and half-life 1,460 days, Poisson half-life 365 days and ridge 0.005. The code dynamically identifies the latest structurally complete test season, so refreshed data may change the split; the included snapshot and explicit date are required to reproduce this experiment.

Within each evaluation month, parameter fitting uses only results strictly before that month. The logistic form features update after earlier completed dates within the month; Poisson parameters remain fixed until the next monthly refit. All matches on a date receive features before any same-day results are applied. Scaling is fitted on training rows only. Earlier test-season results can inform later predictions once chronologically available. This is an expanding-window simulation, not a model fitted once before the season.

Writing selection settings before test metrics enforces execution order within a run; it cannot establish that historical outcomes never influenced earlier development decisions. Further experiments informed by this test need exploratory labels and fresh later evaluation.

## Original results

The ensemble correctly classified 184/380 outcomes (48.42%), versus 162/380 (42.63%) for historical frequencies and 182/380 (47.89%) for Elo-only logistic regression. Ensemble log loss was 1.02368, versus 1.08316 for frequencies and 1.02609 for Elo-only. The improvement over Elo-only is small and is not established as statistically reliable.

The ensemble's multiclass Brier score was 0.61479. This implementation sums squared error across H/D/A for each match and averages across matches (range 0–2). Lower log loss and Brier score are better. Accuracy uses the largest probability; draw recall was zero, even though every match had a positive draw probability. Calibration bins show draws were somewhat underpredicted. The month-block bootstrap accuracy interval was approximately 41.7%–55.2%; it describes uncertainty in accuracy, not a paired significance test against a baseline.

The later 50-match check had 48% accuracy and 1.02886 log loss. It is small and historical, not prospective evidence collected after publication. No odds benchmark, betting-profit test, or separate scoreline/total-goals evaluation was performed.

## Files and limits

- `reports/selection.json`: selected configuration and validation scores.
- `reports/evaluation.json`: outcome metrics, calibration bins, accuracy interval, and later check.
- `reports/holdout_predictions.csv`: every held-out probability vector, outcome, and actual score.
- `reports/report.json`: combined evaluation, snapshot provenance, limitations, and hypothetical matchup data.
- `reports/upcoming_predictions.csv`: fixtures forecast from the stale saved snapshot, not a current feed.

The data has completed results only through September 20, 2026. Predictions dated later still use that information cutoff. The archive was downloaded retrospectively, so original publication timestamps and later corrections cannot be reconstructed. Inputs omit injuries, lineups, transfers, cup matches, shot-based xG, and odds. Poisson score forecasts assume independent goal counts and differ from blended outcome probabilities.
