"""Fit the original logistic component and simple baselines without evaluating a holdout."""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from features import FEATURE_COLUMNS, build_features, future_features

LABELS = ['H', 'D', 'A']
DEFAULT_CONFIG = {'C': 0.1, 'half_life': 1460}
ELO_CONFIG = {'C': 1.0, 'half_life': 1460, 'elo_only': True}


def _check_training(data, cutoff):
    cutoff = pd.Timestamp(cutoff)
    if pd.isna(cutoff) or cutoff.tzinfo is not None:
        raise ValueError('Cutoff must be a valid timezone-free timestamp')
    if data.empty or not {'date', 'result'}.issubset(data.columns):
        raise ValueError('Training requires nonempty date and result columns')
    if data.date.isna().any() or not (data.date < cutoff).all():
        raise ValueError('Training results must be strictly before cutoff')
    if not data.result.isin(LABELS).all():
        raise ValueError('Training outcomes must be H, D, or A')
    return cutoff


def fit_logistic(data, X, cutoff, config):
    """Return a fitted training-only scaler/classifier and explicit input columns.

    Weight normalization and fitting settings match the original implementation.
    X must already contain chronological pre-match features aligned with data.
    """
    cutoff = _check_training(data, cutoff)
    if not data.index.equals(X.index):
        raise ValueError('Feature rows must have the same index and order as training rows')
    columns = ['elo_diff'] if config.get('elo_only') else FEATURE_COLUMNS.copy()
    if not set(columns).issubset(X.columns):
        raise ValueError('Required model features are missing')
    if not np.isfinite(X[columns].to_numpy(dtype=float)).all():
        raise ValueError('Model features must be finite')
    if set(data.result) != set(LABELS):
        raise ValueError('Logistic training requires examples of H, D, and A')
    if any(not np.isfinite(config[key]) or config[key] <= 0 for key in ['C', 'half_life']):
        raise ValueError('C and half_life must be positive finite numbers')
    model = make_pipeline(StandardScaler(), LogisticRegression(C=config['C'], max_iter=1500))
    weights = np.exp2(-(cutoff - data.date).dt.days.to_numpy() / config['half_life'])
    if not np.isfinite(weights.sum()) or weights.sum() <= 0:
        raise ValueError('Training observations have no usable recency weight')
    weights = weights / weights.mean()
    model.fit(X[columns], data.result, logisticregression__sample_weight=weights)
    return model, columns


def logistic_predict(fitted, X):
    """Return probabilities explicitly ordered home, draw, away."""
    model, columns = fitted
    p = model.predict_proba(X[columns])
    classes = list(model.classes_)
    return p[:, [classes.index(label) for label in LABELS]]


def fit_frequency(data, cutoff):
    """Return add-one-smoothed historical outcome frequencies, in H/D/A order."""
    _check_training(data, cutoff)
    counts = data.result.value_counts()
    return np.array([counts.get(label, 0) + 1 for label in LABELS]) / (len(data) + 3)


def fit_snapshot(matches, as_of):
    """Fit a snapshot with inherited settings; this performs no model selection."""
    as_of = date.fromisoformat(str(as_of))
    completed = matches[matches.hg.notna() & matches.ag.notna() &
                        (matches.date <= pd.Timestamp(as_of))].copy()
    if completed.empty:
        raise ValueError('No completed history is available on or before as_of')
    expected = np.where(completed.hg > completed.ag, 'H', np.where(completed.hg < completed.ag, 'A', 'D'))
    if 'result' in completed and not completed.result.eq(expected).all():
        raise ValueError('Outcome labels must agree with completed scores')
    completed['result'] = expected
    data, X, state = build_features(completed)
    # Earlier seasons initialize history; the original fitting window begins in 2012/13.
    usable = data.index[data.season >= '2012-13']
    training = data.loc[usable]
    cutoff = pd.Timestamp(as_of) + pd.Timedelta(days=1)
    return {
        'kind': 'logistic_snapshot', 'as_of': as_of.isoformat(),
        'latest_result': data.date.max().strftime('%Y-%m-%d'),
        'training_matches': len(training), 'history_matches': len(data),
        'labels': LABELS.copy(), 'config': DEFAULT_CONFIG.copy(),
        'elo_config': ELO_CONFIG.copy(), 'state': state,
        'logistic': fit_logistic(training, X.loc[usable], cutoff, DEFAULT_CONFIG),
        'elo': fit_logistic(training, X.loc[usable], cutoff, ELO_CONFIG),
        'frequency': fit_frequency(training, cutoff),
    }


def predict_snapshot(bundle, fixtures):
    """Predict independent fixtures strictly after the fitting date; no goals forecast."""
    if bundle.get('kind') != 'logistic_snapshot':
        raise ValueError('Expected a logistic-only snapshot bundle')
    X = future_features(bundle['state'], fixtures)
    if (fixtures.date <= pd.Timestamp(bundle['as_of'])).any():
        raise ValueError('Forecast dates must be later than the saved fitting date')
    result = fixtures[['date', 'season', 'home', 'away']].reset_index(drop=True).copy()
    for prefix, fitted in [('p', bundle['logistic']), ('elo_p', bundle['elo'])]:
        p = logistic_predict(fitted, X) if len(X) else np.empty((0, 3))
        for i, outcome in enumerate(['home', 'draw', 'away']):
            result[f'{prefix}_{outcome}'] = p[:, i]
    for i, outcome in enumerate(['home', 'draw', 'away']):
        result[f'frequency_p_{outcome}'] = bundle['frequency'][i]
    for side in ['home', 'away']:
        result[f'unknown_{side}'] = ~result[side].isin(bundle['state'].teams)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path(__file__).resolve().parent/'data/matches.csv')
    parser.add_argument('--as-of', type=date.fromisoformat, default=date.today())
    parser.add_argument('--output', type=Path, default=Path('work/logistic.joblib'))
    parser.add_argument('--fixtures', type=Path, help='Optional CSV with date, season, home, away')
    parser.add_argument('--predictions', type=Path, default=Path('work/logistic_predictions.csv'))
    args = parser.parse_args()
    matches = pd.read_csv(args.input, parse_dates=['date'])
    predictions = None
    with threadpool_limits(limits=1):
        bundle = fit_snapshot(matches, args.as_of)
        if args.fixtures is not None:
            predictions = predict_snapshot(bundle, pd.read_csv(args.fixtures, parse_dates=['date']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output)
    print(f"Saved logistic and baselines to {args.output}; fitted {bundle['training_matches']} matches.")
    print(f"Fitting date: {bundle['as_of']}; latest observed result: {bundle['latest_result']}.")
    print('Inherited settings; no validation search or held-out evaluation was performed.')
    if predictions is not None:
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(args.predictions, index=False)
        print(f'Wrote {len(predictions)} independent fixture predictions to {args.predictions}.')


if __name__ == '__main__':
    main()
