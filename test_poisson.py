"""Poisson probability, input, and forecast-chronology contracts."""
import pickle
import unittest

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal
from scipy.stats import poisson

from poisson_model import GoalModel
from train_poisson import fit_snapshot, predict_snapshot


def history():
    clubs = ['A', 'B', 'C', 'D']
    return pd.DataFrame([
        dict(date=pd.Timestamp('2023-01-01') + pd.Timedelta(days=i), season='2022-23',
             home=clubs[i % 4], away=clubs[(i + 1 + (i // 4) % 3) % 4],
             hg=i % 4, ag=(i * 3 + 1) % 4)
        for i in range(40)
    ])


class GoalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = history()
        cls.model = GoalModel().fit(cls.training, pd.Timestamp('2023-03-01'))

    def test_probability_vectors_and_score_details_are_valid(self):
        fixtures = pd.DataFrame([dict(home='A', away='B'), dict(home='New club', away='D')])
        p = self.model.predict_proba(fixtures)
        self.assertEqual(p.shape, (2, 3))
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        assert_allclose(p.sum(axis=1), 1., atol=1e-12)
        details = self.model.predict_details(fixtures)
        self.assertFalse(details[0]['unknown_home'])
        self.assertTrue(details[1]['unknown_home'])
        for item in details:
            self.assertGreater(item['lambda_home'], 0)
            self.assertGreater(item['lambda_away'], 0)
            for field in ['score_probability', 'over_2_5', 'both_score']:
                self.assertGreaterEqual(item[field], 0)
                self.assertLessEqual(item[field], 1)

    def test_goal_grid_symmetry_direction_and_event_probabilities(self):
        symmetric = GoalModel._score_grid(1.5, 1.5)
        self.assertAlmostEqual(np.tril(symmetric, -1).sum(), np.triu(symmetric, 1).sum())
        stronger_home = GoalModel._score_grid(3., .5)
        self.assertGreater(np.tril(stronger_home, -1).sum(), .7)
        grid = GoalModel._score_grid(1.7, .8)
        h, a = np.indices(grid.shape)
        self.assertAlmostEqual(grid[1:, 1:].sum(), (1 - np.exp(-1.7)) * (1 - np.exp(-.8)), places=11)
        self.assertAlmostEqual(grid[h+a > 2].sum(), poisson.sf(2, 2.5), places=11)

    def test_training_rejects_cutoff_and_invalid_scores(self):
        with self.assertRaises(ValueError):
            GoalModel().fit(self.training, self.training.date.max())
        for value in [-1., 1.5, np.nan, np.inf]:
            changed = self.training.copy()
            changed['hg'] = changed.hg.astype(float)
            changed.loc[0, 'hg'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                GoalModel().fit(changed, pd.Timestamp('2023-03-01'))
        with self.assertRaises(ValueError):
            GoalModel().fit(self.training.assign(hg=True), pd.Timestamp('2023-03-01'))

    def test_invalid_settings_and_club_names_fail(self):
        for kwargs in [dict(half_life=0), dict(ridge=0), dict(ridge=np.nan)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GoalModel(**kwargs)
        for home, away in [('', 'A'), ('A', 'A'), (None, 'A'), (123, 'A')]:
            with self.subTest(home=home, away=away), self.assertRaises(ValueError):
                self.model.predict_proba(pd.DataFrame([dict(home=home, away=away)]))

    def test_unknown_clubs_use_neutral_team_effects(self):
        details = self.model.predict_details(pd.DataFrame([dict(home='New home', away='New away')]))[0]
        self.assertAlmostEqual(details['lambda_home'], np.exp(self.model.intercept_ + self.model.home_advantage_))
        self.assertAlmostEqual(details['lambda_away'], np.exp(self.model.intercept_))
        self.assertTrue(details['unknown_home'] and details['unknown_away'])


class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = fit_snapshot(history(), '2023-03-01')
        cls.fixtures = pd.DataFrame([dict(date=pd.Timestamp('2023-03-02'), season='2022-23', home='A', away='B')])

    def test_dates_on_or_before_fitting_date_are_rejected(self):
        for day in ['2023-02-28', '2023-03-01']:
            with self.subTest(day=day), self.assertRaises(ValueError):
                predict_snapshot(self.bundle, self.fixtures.assign(date=pd.Timestamp(day)))

    def test_future_outcomes_do_not_affect_fitted_snapshot(self):
        future = history().iloc[[-1]].copy()
        future['date'] = pd.Timestamp('2023-04-01')
        future[['hg', 'ag']] = [50, 0]
        changed = fit_snapshot(pd.concat([history(), future], ignore_index=True), '2023-03-01')
        assert_frame_equal(predict_snapshot(self.bundle, self.fixtures), predict_snapshot(changed, self.fixtures))

    def test_roundtrip_and_independent_scenarios_do_not_mutate_model(self):
        restored = pickle.loads(pickle.dumps(self.bundle))
        before = pickle.dumps(restored)
        batch = pd.concat([self.fixtures, self.fixtures.assign(date=pd.Timestamp('2023-04-01'))], ignore_index=True)
        combined = predict_snapshot(restored, batch)
        individual = pd.concat([predict_snapshot(restored, batch.iloc[[i]]) for i in range(2)], ignore_index=True)
        assert_frame_equal(combined, individual)
        self.assertEqual(before, pickle.dumps(restored))


if __name__ == '__main__':
    unittest.main(verbosity=2)
