# Logistic model and baselines

This stage extracts the logistic fitting and historical-frequency baseline from the existing implementation. It adds training/prediction interfaces and boundary checks while preserving the original fitting settings and formulae. No new settings were selected during publication.

## Fit and predict

`fit_logistic(data, X, cutoff, config)` returns a scikit-learn pipeline and its ordered input-column list. Data and pre-match feature rows must have matching indexes in matching order. All training dates must be strictly before the cutoff, and outcomes must include H, D, and A. Features must be generated chronologically; this function cannot infer whether arbitrary caller-supplied feature values contain future information.

The pipeline fits `StandardScaler` on training rows only, followed by multinomial logistic regression with a maximum of 1,500 iterations. Only the explicit `FEATURE_COLUMNS` are used, or just `elo_diff` when `elo_only=True`. Extra metadata, including goals and outcome labels, is excluded.

Each match receives weight `2 ** (-age_days / half_life)`. Weights are divided by their mean before fitting. `C` controls inverse regularization strength: smaller values imply stronger regularization. The scaler follows the original unweighted fit; recency weights are supplied to the logistic estimator only.

`logistic_predict(fitted, X)` reorders the classifier's probabilities into H, D, A order explicitly; scikit-learn's class order must not be assumed. The model estimates all three probabilities even if a draw is never the largest. This stage adds no draw-specific threshold.

`fit_frequency(data, cutoff)` returns `(count + 1) / (number_of_matches + 3)` for H, D, A. It uses earlier training outcomes only and is constant across fixtures at a given fitting cutoff. It is not an Elo model and does not use teams or recent form.

## Snapshot interface

`fit_snapshot(matches, as_of)` filters completed results on or before the fitting date, verifies that any supplied outcome labels agree with scores, and constructs the chronological feature history. Seasons before 2012/13 initialize history; later rows fit the parameters. The fitting cutoff is the start of the next day. This is an explicit production-snapshot fit, not a retrospective evaluation.

The full logistic model uses inherited settings `C=0.1` and `half_life=1460`. The Elo-only baseline uses `C=1.0` and `half_life=1460`. These were used in the original package, whose settings had already been inspected. This command does not establish new out-of-sample evidence or select a winning model.

`predict_snapshot(bundle, fixtures)` returns fixture metadata and three probability columns per model: `p_home/draw/away`, `elo_p_home/draw/away`, and `frequency_p_home/draw/away`. Fixtures require date, season, home and away; dates must be after both the latest observed result and the saved fitting date. The function copies team history for each independent scenario and flags clubs absent from that history. Unknown clubs use the feature module's initial priors; their probabilities should be interpreted cautiously.

## Command-line usage

Create a CSV such as:

```csv
date,season,home,away
2026-11-21,2026-27,Arsenal,Chelsea
```

Then run with your environment's Python:

```sh
python logistic_model.py --as-of 2026-11-10 --fixtures my-fixtures.csv
```

This hypothetical historical-date example uses the included stale snapshot and does not claim to use information current to that fixture date. The default model and predictions are written under `work/`; `--output`, `--predictions`, and `--input` select alternatives. No network request is made. Model files must be loaded only from trusted sources.

## Evaluation boundary

These probabilities are logistic-only or baseline forecasts, not the original 50/50 ensemble and not expected goals. This stage performs no accuracy comparison, validation sweep, calibration assessment, or walk-forward backtest. The later evaluation stage will keep hyperparameter selection separate from the already-inspected holdout and retain the original monthly chronology.
