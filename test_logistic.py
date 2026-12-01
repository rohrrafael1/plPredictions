"""Training boundaries, probability ordering, and snapshot behavior."""
import pickle
import unittest

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal

from features import build_features
from logistic_model import (DEFAULT_CONFIG, LABELS, fit_frequency, fit_logistic,
                            fit_snapshot, logistic_predict, predict_snapshot)


def history():
    return pd.DataFrame({
        'date': pd.date_range('2023-01-01', periods=12, freq='7D'),
        'season': ['2022-23'] * 12, 'home': ['A', 'B', 'C', 'D'] * 3,
        'away': ['B', 'C', 'D', 'A'] * 3,
        'hg': [2, 1, 0] * 4, 'ag': [0, 1, 2] * 4,
        'result': ['H', 'D', 'A'] * 4,
    })


class LogisticTests(unittest.TestCase):
    def setUp(self):
        self.data, self.X, _ = build_features(history())
        self.cutoff = pd.Timestamp('2023-04-01')

    def test_cutoff_rejects_own_date_and_future_results(self):
        for cutoff in [self.data.date.max(), self.data.date.min()]:
            with self.subTest(cutoff=cutoff), self.assertRaises(ValueError):
                fit_logistic(self.data, self.X, cutoff, DEFAULT_CONFIG)
            with self.subTest(cutoff=cutoff), self.assertRaises(ValueError):
                fit_frequency(self.data, cutoff)

    def test_scaler_uses_only_training_rows_and_label_columns_are_excluded(self):
        extra = self.X.assign(hg=999999., result=999999.)
        fitted, columns = fit_logistic(self.data, extra, self.cutoff, DEFAULT_CONFIG)
        self.assertNotIn('hg', columns)
        self.assertNotIn('result', columns)
        assert_allclose(fitted.named_steps['standardscaler'].mean_, self.X.mean().to_numpy())
        prediction = logistic_predict((fitted, columns), self.X.iloc[[0]].assign(hg=-999999.))
        assert_allclose(prediction, logistic_predict((fitted, columns), self.X.iloc[[0]]))

    def test_probability_order_matches_classifier_class_names(self):
        fitted = fit_logistic(self.data, self.X, self.cutoff, DEFAULT_CONFIG)
        p = logistic_predict(fitted, self.X)
        model, cols = fitted
        raw = model.predict_proba(self.X[cols])
        for i, label in enumerate(LABELS):
            assert_allclose(p[:, i], raw[:, list(model.classes_).index(label)])
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        assert_allclose(p.sum(axis=1), 1.)

    def test_alignment_missing_classes_and_invalid_settings_fail(self):
        with self.assertRaises(ValueError):
            fit_logistic(self.data, self.X.iloc[::-1], self.cutoff, DEFAULT_CONFIG)
        with self.assertRaises(ValueError):
            fit_logistic(self.data.assign(result='H'), self.X, self.cutoff, DEFAULT_CONFIG)
        for config in [dict(C=0., half_life=1460), dict(C=.1, half_life=np.nan)]:
            with self.subTest(config=config), self.assertRaises(ValueError):
                fit_logistic(self.data, self.X, self.cutoff, config)

    def test_frequency_baseline_smooths_and_orders_missing_outcomes(self):
        data = self.data.iloc[:3].assign(result=['H', 'H', 'A'])
        assert_allclose(fit_frequency(data, self.cutoff), [3/6, 1/6, 2/6])

    def test_elo_only_model_uses_one_feature(self):
        model, columns = fit_logistic(self.data, self.X, self.cutoff, dict(DEFAULT_CONFIG, elo_only=True))
        self.assertEqual(columns, ['elo_diff'])
        self.assertEqual(model.named_steps['standardscaler'].n_features_in_, 1)


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.bundle = fit_snapshot(history(), '2023-04-01')
        self.fixtures = pd.DataFrame([dict(date=pd.Timestamp('2023-04-02'), season='2022-23', home='A', away='B')])

    def test_results_after_cutoff_cannot_change_snapshot_predictions(self):
        changed = history()
        future = changed.iloc[[-1]].copy()
        future['date'] = pd.Timestamp('2023-05-01')
        future[['hg', 'ag', 'result']] = [100, 0, 'H']
        later_bundle = fit_snapshot(pd.concat([changed, future], ignore_index=True), '2023-04-01')
        assert_frame_equal(predict_snapshot(self.bundle, self.fixtures), predict_snapshot(later_bundle, self.fixtures))

    def test_snapshot_rejects_fitting_date_even_when_latest_result_is_older(self):
        for day in ['2023-03-31', '2023-04-01']:
            with self.subTest(day=day), self.assertRaises(ValueError):
                predict_snapshot(self.bundle, self.fixtures.assign(date=pd.Timestamp(day)))

    def test_roundtrip_predictions_do_not_mutate_history_and_unknowns_are_marked(self):
        loaded = pickle.loads(pickle.dumps(self.bundle))
        prior = pickle.dumps(loaded['state'])
        first = predict_snapshot(loaded, self.fixtures)
        assert_frame_equal(first, predict_snapshot(loaded, self.fixtures))
        self.assertEqual(prior, pickle.dumps(loaded['state']))
        unknown = predict_snapshot(loaded, self.fixtures.assign(away='New club'))
        self.assertTrue(unknown.unknown_away.iloc[0])
        for prefix in ['p', 'elo_p', 'frequency_p']:
            assert_allclose(first[[f'{prefix}_{s}' for s in ['home', 'draw', 'away']]].sum(axis=1), 1.)

    def test_incorrect_outcome_label_is_rejected(self):
        data = history()
        data.loc[0, 'result'] = 'D'
        with self.assertRaises(ValueError):
            fit_snapshot(data, '2023-04-01')


if __name__ == '__main__':
    unittest.main(verbosity=2)
