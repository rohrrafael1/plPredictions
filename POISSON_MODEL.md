# Poisson goal model

This stage publishes the existing `GoalModel` implementation with stricter club-name and boolean-score input checks, plus a standalone snapshot command. It preserves the original numerical fitting objective and probability calculations. It does not select settings, blend models, or add new accuracy claims.

## Expected goals and score probabilities

The model estimates home and away goal rates using:

```text
lambda_home = exp(intercept + home_advantage + attack_home + defence_away)
lambda_away = exp(intercept + attack_away + defence_home)
```

A positive defence effect means more goals conceded, not a stronger defence. The exponential keeps the expected goal rates positive. These rates are forecasts from historical scores, not shot-based expected-goals measurements.

Home and away goal counts are modeled as independent Poisson variables. The probability of a scoreline is the product of the two individual count probabilities. The implementation builds an adaptive score grid, omitting at most approximately 2e-13 total tail mass and renormalizing the grid. It sums below the diagonal for home wins, on the diagonal for draws, and above the diagonal for away wins. The returned outcome order is H, D, A.

The same grid yields the highest-probability individual scoreline, its probability, both teams scoring, and total goals exceeding 2.5. A modal scoreline is one specific score; it need not represent the most likely aggregated outcome. A single score often has a modest probability even when one team is strongly favored.

## Training

`GoalModel(half_life, ridge).fit(completed_history, cutoff)` requires at least 20 completed matches and all training dates strictly before the cutoff. It accepts date, home, away, hg, and ag columns. Goals must be finite nonnegative integers; boolean goal columns are rejected. Team names must be nonempty strings, and a club cannot play itself.

Weights are `2 ** (-age_days / half_life)`, normalized to sum to one. A match one half-life old therefore has half the weight of a newly observed match. The objective is weighted mean negative log likelihood plus `ridge / 2 * sum(team_effect ** 2)`; the intercept and home advantage are unpenalized. The L-BFGS-B optimizer uses the original bounds and convergence settings and raises an error if it fails to converge.

Regularization shrinks attack/defence effects toward zero, particularly for teams with little recent evidence. Unknown clubs have zero effects and are flagged in prediction details. This is a conservative prior, not evidence about a promoted club's actual strength.

The bare class retains the original default ridge of 0.03. `train_poisson.py` explicitly uses the previously selected component settings: half-life 365 days and ridge 0.005. It validates the supplied completed history, then fits the goal model on seasons from 2012/13 onward, consistent with the original production fit. Earlier matches do not contribute to its likelihood. These settings have not been reselected during publication.

## API and snapshot command

`GoalModel.predict_proba(fixtures)` returns an array of H/D/A probabilities; `predict_details(fixtures)` returns goal rates, modal score, event probabilities, and unknown-club flags. These low-level methods accept home and away columns only. They do not enforce forecast dates; a walk-forward caller must enforce its own chronology.

For dated forecasts, use `train_poisson.fit_snapshot(matches, as_of)` and `train_poisson.predict_snapshot(bundle, fixtures)`. The snapshot constructor excludes incomplete matches and results after the fitting date, validates completed history, and stores the actual latest observed date. The prediction wrapper requires date, season, home, and away columns and rejects dates on or before the saved fitting date. Every fixture is an independent scenario; neither future dates nor earlier forecast rows create new match results or update team strengths.

```sh
python train_poisson.py --as-of 2026-11-10 --output work/poisson.joblib
python train_poisson.py --as-of 2026-11-10 --fixtures my-fixtures.csv
```

Run with your environment's Python. A fixture CSV can contain `2026-11-21,2026-27,Arsenal,Chelsea` under `date,season,home,away`. This is a hypothetical historical-date example using the saved snapshot, whose last completed result is September 20, 2026. Default forecasts are saved to `work/poisson_predictions.csv`. Load only trusted model files; joblib uses pickle-based serialization.

## Limits and verification

The independent-goal assumption omits tactical dependence between teams, game-state changes, and extra low-score correlation. Inputs omit lineups, injuries, transfers, shot-based xG, and bookmaker prices. A successful optimizer and valid probability vectors do not establish calibration or predictive value. Scoreline, totals, and both-teams-to-score forecasts have not been separately backtested.

All 36 data, feature, logistic, and Poisson checks passed at publication of this stage. Poisson checks cover probability sums/ranges, symmetry, direction when home scoring strength increases, analytical event probabilities, cutoff violations, invalid inputs, neutral unknown-club effects, serialization, independence of batch scenarios, and exclusion of later outcomes. A separate reproduction check matched the original Poisson parameters fitted to 5,370 snapshot training matches and matched its outcome and score-detail forecasts. These are implementation checks, not new backtest results. See EVALUATION.md for the reproduced ensemble and monthly walk-forward evaluation.
