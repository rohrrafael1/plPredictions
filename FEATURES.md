# Chronological match features

`features.py` introduces the original implementation's feature calculations with explicit input checks and a command-line exporter. It does not fit a model or choose settings using the test season.

## Feature meanings

Only the following 11 columns are model inputs, in the order exposed by `FEATURE_COLUMNS`:

- `elo_diff`: home minus away Elo, divided by 400.
- `home_gf`, `home_ga`: the home team's moving averages of goals scored and conceded, across both venues.
- `away_gf`, `away_ga`: the corresponding averages for the away team.
- `form_points`: home minus away moving-average points (3 for a win, 1 for a draw, 0 for a loss).
- `fast_gd`: home minus away recent goal difference, using faster scoring/conceding averages.
- `venue_edge`: home team's home-only goal-difference form minus away team's away-only goal-difference form.
- `rest_diff`: home minus away days since the previous observed Premier League match, divided by 7. Each rest estimate is clipped to 1–21 days, or initialized to 14 days without prior history. Cup and international games are absent.
- `home_experience`, `away_experience`: each team's accumulated observed match count, capped at 38 and divided by 38. This is a history-availability indicator, not current-season appearances.

## Initialization and updates

New clubs start with Elo 1450, goals-for 1.2, goals-against 1.5, points 1.1, zero venue form, and zero observed matches. The faster goals averages use the same starting values. These are inherited modeling choices, not fitted estimates in this module.

After each completed match, ordinary goals and points averages give the latest observation 10% weight; fast goals averages give it 25%; the relevant venue average gives match goal difference 15%.

The Elo expected home result is `1 / (1 + 10 ** (-(home_elo - away_elo + 65) / 400))`. The observed result is 1, 0.5, or 0 for a home win, draw, or away win. The home change is `20 * (1 + 0.3 * log1p(abs(goal_difference))) * (observed - expected)`; the away change is its negative.

When a team next appears in a different season, the module uses `decay = 0.8 ** elapsed_seasons`. Elo moves toward 1500; goals and points averages move toward 1.35; venue form decays toward zero. Observed counts and previous-match dates persist. Long-absent clubs retain less of their previous strength. These defaults are preserved for reproducibility and have not been newly tuned during publication.

## Chronology contract

`build_features(completed_matches)` sorts by date, home team, and away team. It generates features for every fixture on a date before applying any of that date's results. Elo changes are also computed using pre-day strengths. This conservative rule requires no assumptions about kickoff ordering when only calendar dates are known.

Inputs must include `date`, `season`, `home`, `away`, `hg`, and `ag`. Parse dates as pandas datetimes first. Dates must be timezone-free calendar dates; seasons use `YYYY-YY`; clubs must differ; goals must be finite nonnegative integers. Remove incomplete fixtures before building history. Multiple appearances by a team on one date are rejected, including duplicate matches. The function returns sorted history, an aligned feature DataFrame, and the final `FeatureState`. It does not mutate the input frame.

`future_features(state, fixtures)` accepts date, season, home, and away columns for dates strictly after the latest observed result. Each row is evaluated against a separate copy of the same saved state. Repeated calls do not change history; a batch is a set of independent hypothetical fixtures, not a simulation with invented intermediate scores. A later model stage must additionally enforce that forecast dates follow its fitting date.

## Export boundary

`python features.py --as-of 2026-11-10 --output work/features.csv` filters completed history at the cutoff and exports match metadata plus the 11 feature columns. Goals and outcomes in that CSV are labels for historical inspection, never features. Scaling must later be fitted on training rows only, and evaluation must respect chronological boundaries.

The included snapshot remains limited to completed results through September 20, 2026. These features do not include lineups, injuries, transfers, shot-based xG, market prices, or unobserved results. A current downloaded archive cannot reconstruct original publication times or historical revisions.
