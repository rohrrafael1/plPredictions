"""Train the original Poisson component as a snapshot, without a backtest or ensemble."""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from features import _validate_fixtures, build_features
from poisson_model import GoalModel

SNAPSHOT_CONFIG = {'half_life': 365, 'ridge': 0.005}


def fit_snapshot(matches, as_of):
    """Use inherited component settings and history no later than as_of."""
    as_of = date.fromisoformat(str(as_of))
    completed = matches[matches.hg.notna() & matches.ag.notna() &
                        (matches.date <= pd.Timestamp(as_of))].copy()
    if completed.empty:
        raise ValueError('No completed history is available on or before as_of')
    # Reuse the completed-history validation and canonical ordering contract.
    data, _, _ = build_features(completed)
    usable = data[data.season >= '2012-13']
    model = GoalModel(**SNAPSHOT_CONFIG).fit(usable, pd.Timestamp(as_of) + pd.Timedelta(days=1))
    return {'kind': 'poisson_snapshot', 'as_of': as_of.isoformat(),
            'latest_result': data.date.max().strftime('%Y-%m-%d'),
            'history_matches': len(data), 'training_matches': len(usable),
            'config': SNAPSHOT_CONFIG.copy(), 'model': model}


def predict_snapshot(bundle, fixtures):
    """Return Poisson-only outcomes and score details for independent future fixtures."""
    if bundle.get('kind') != 'poisson_snapshot':
        raise ValueError('Expected a Poisson-only snapshot bundle')
    _validate_fixtures(fixtures)
    if (fixtures.date <= pd.Timestamp(bundle['as_of'])).any():
        raise ValueError('Forecast dates must be later than the saved fitting date')
    result = fixtures[['date', 'season', 'home', 'away']].reset_index(drop=True).copy()
    probabilities = bundle['model'].predict_proba(fixtures)
    for i, label in enumerate(['home', 'draw', 'away']):
        result[f'p_{label}'] = probabilities[:, i]
    details = pd.DataFrame(bundle['model'].predict_details(fixtures), index=result.index)
    return pd.concat([result, details], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path(__file__).resolve().parent/'data/matches.csv')
    parser.add_argument('--as-of', type=date.fromisoformat, default=date.today())
    parser.add_argument('--output', type=Path, default=Path('work/poisson.joblib'))
    parser.add_argument('--fixtures', type=Path, help='Optional CSV with date, season, home, away')
    parser.add_argument('--predictions', type=Path, default=Path('work/poisson_predictions.csv'))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        bundle = fit_snapshot(pd.read_csv(args.input, parse_dates=['date']), args.as_of)
        predictions = None
        if args.fixtures is not None:
            predictions = predict_snapshot(bundle, pd.read_csv(args.fixtures, parse_dates=['date']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output)
    print(f"Saved Poisson snapshot to {args.output}; fitted {bundle['training_matches']} matches.")
    print(f"Fitting date: {bundle['as_of']}; latest observed result: {bundle['latest_result']}.")
    print('Inherited settings; no validation search, backtest, or ensemble was performed.')
    if predictions is not None:
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(args.predictions, index=False)
        print(f'Wrote {len(predictions)} Poisson-only fixture predictions to {args.predictions}.')


if __name__ == '__main__':
    main()
