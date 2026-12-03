"""Run with ``python -m unittest -v tests`` from this folder.

These tests protect chronology, parsing, and probability/evaluation contracts.
They do not assert a particular fitted accuracy or tune model parameters.
"""
from datetime import date
import pickle
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from sklearn.metrics import log_loss

from download_data import canonical, parse_season
from features import build_features, future_features
from poisson_model import GoalModel
from train import calibration, metrics, forecast


def history():
    rows = [
        ('2023-08-01', 'A', 'B', 2, 1),
        ('2023-08-01', 'C', 'D', 0, 0),
        ('2023-08-08', 'A', 'C', 1, 3),
        ('2023-08-08', 'B', 'D', 2, 0),
        ('2023-08-15', 'A', 'D', 0, 1),
        ('2023-08-15', 'B', 'C', 2, 2),
        ('2024-08-01', 'A', 'B', 1, 2),
    ]
    frame = pd.DataFrame(rows, columns=['date', 'home', 'away', 'hg', 'ag'])
    frame['date'] = pd.to_datetime(frame.date)
    frame['season'] = ['2023-24'] * 6 + ['2024-25']
    frame['result'] = np.where(frame.hg > frame.ag, 'H', np.where(frame.hg < frame.ag, 'A', 'D'))
    return frame


class ChronologyTests(unittest.TestCase):
    def test_match_result_cannot_affect_its_own_or_same_day_features(self):
        original = history()
        changed = original.copy()
        changed.loc[2, ['hg', 'ag', 'result']] = [6, 0, 'H']
        rows, before, _ = build_features(original)
        _, after, _ = build_features(changed)
        not_after_match = rows.date <= pd.Timestamp('2023-08-08')
        assert_frame_equal(before[not_after_match], after[not_after_match])
        self.assertFalse(before[~not_after_match].equals(after[~not_after_match]),
                         'The changed result should affect subsequent features')

    def test_altering_future_results_preserves_all_earlier_features(self):
        original = history()
        changed = original.copy()
        later = changed.date >= pd.Timestamp('2023-08-15')
        changed.loc[later, 'hg'] = 8
        changed.loc[later, 'ag'] = 0
        changed.loc[later, 'result'] = 'H'
        rows, before, _ = build_features(original)
        _, after, _ = build_features(changed)
        earlier = rows.date < pd.Timestamp('2023-08-15')
        assert_frame_equal(before[earlier], after[earlier])

    def test_input_and_same_day_order_do_not_change_features(self):
        before_rows, before, _ = build_features(history())
        after_rows, after, _ = build_features(history().sample(frac=1, random_state=42))
        assert_frame_equal(before_rows, after_rows)
        assert_frame_equal(before, after)

    def test_forecast_is_repeatable_and_does_not_mutate_history(self):
        _, _, state = build_features(history())
        snapshot = pickle.dumps(state)
        fixture = pd.DataFrame([dict(date=pd.Timestamp('2024-08-15'),
                                     home='A', away='B', season='2024-25')])
        first = future_features(state, fixture)
        second = future_features(state, fixture)
        assert_frame_equal(first, second)
        self.assertEqual(snapshot, pickle.dumps(state))

    def test_forecast_rejects_dates_already_observed(self):
        _, _, state = build_features(history())
        fixture = pd.DataFrame([dict(date=pd.Timestamp('2024-08-01'),
                                     home='A', away='B', season='2024-25')])
        with self.assertRaises(ValueError):
            future_features(state, fixture)

    def test_future_seasons_are_independent_scenarios(self):
        _, _, state = build_features(history())
        fixtures = pd.DataFrame([
            dict(date=pd.Timestamp('2026-08-01'), home='A', away='B', season='2026-27'),
            dict(date=pd.Timestamp('2025-08-01'), home='A', away='B', season='2025-26')])
        together = future_features(state, fixtures)
        separately = pd.concat([future_features(state, fixtures.iloc[[i]]) for i in range(2)],ignore_index=True)
        assert_frame_equal(together, separately)

    def test_saved_model_cannot_forecast_before_fitting_date(self):
        fixtures = pd.DataFrame([dict(date=pd.Timestamp('2026-01-01'), home='A', away='B')])
        with self.assertRaises(ValueError):
            forecast({'as_of':'2026-02-01'}, fixtures)


class ParsingTests(unittest.TestCase):
    def test_mixed_score_schemas_and_unreported_scores(self):
        payload = dict(matches=[
            dict(date='2024-08-01', team1='Arsenal FC', team2='Chelsea FC', score={'ft': [2, 1]}),
            dict(date='2024-08-02', team1='Chelsea FC', team2='Arsenal FC', score=[0, 0]),
            dict(date='2024-08-03', team1='Fulham FC', team2='Everton FC'),
            dict(date='2024-08-05', team1='Everton FC', team2='Fulham FC', score={'ft': [1, 0]}),
        ])
        frame = parse_season(payload, '2024-25', date(2024, 8, 3))
        self.assertEqual(frame.result[:2].tolist(), ['H', 'D'])
        self.assertTrue(frame.hg[2:].isna().all())
        self.assertTrue(frame.ag[2:].isna().all())
        self.assertEqual(frame.home[0], 'Arsenal')

    def test_legacy_rounds_schema(self):
        fixture = dict(date='2020-08-01', team1='Arsenal', team2='Chelsea', score={'ft': [1, 2]})
        frame = parse_season({'rounds': [{'matches': [fixture]}]}, '2020-21', date(2020, 8, 2))
        self.assertEqual(frame.result.iloc[0], 'A')

    def test_aliases_preserve_club_identity_across_seasons(self):
        pairs = [('Tottenham Hotspur', 'Tottenham Hotspur FC'),
                 ('AFC Bournemouth', 'Bournemouth'),
                 ('Hull City AFC', 'Hull'),
                 ('Brighton & Hove Albion FC', 'Brighton'),
                 ('Wolverhampton Wanderers FC', 'Wolves'),
                 ('West Bromwich Albion FC', 'West Brom')]
        for old, new in pairs:
            with self.subTest(old=old):
                self.assertEqual(canonical(old), canonical(new))

    def test_duplicate_and_invalid_results_are_rejected(self):
        fixture = dict(date='2020-08-01', team1='Arsenal', team2='Chelsea', score=[1, 2])
        with self.assertRaises(ValueError):
            parse_season({'matches': [fixture, fixture]}, '2020-21', date(2020, 8, 2))
        fixture['score'] = [-1, 2]
        with self.assertRaises(ValueError):
            parse_season({'matches': [fixture]}, '2020-21', date(2020, 8, 2))


class ProbabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = []
        clubs = ['A', 'B', 'C', 'D']
        for i in range(40):
            home = clubs[i % 4]
            away = clubs[(i + 1 + (i // 4) % 3) % 4]
            rows.append(dict(date=pd.Timestamp('2023-01-01') + pd.Timedelta(days=i),
                             home=home, away=away, hg=i % 4, ag=(i * 3 + 1) % 4))
        cls.training = pd.DataFrame(rows)
        cls.model = GoalModel().fit(cls.training, pd.Timestamp('2023-03-01'))

    def test_goal_probabilities_and_details_are_valid(self):
        fixtures = pd.DataFrame([dict(home='A', away='B'), dict(home='New club', away='D')])
        p = self.model.predict_proba(fixtures)
        self.assertEqual(p.shape, (2, 3))
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-12)
        details = self.model.predict_details(fixtures)
        self.assertFalse(details[0]['unknown_home'])
        self.assertTrue(details[1]['unknown_home'])
        for item in details:
            self.assertGreater(item['lambda_home'], 0)
            self.assertGreater(item['lambda_away'], 0)
            for field in ['score_probability', 'over_2_5', 'both_score']:
                self.assertGreaterEqual(item[field], 0)
                self.assertLessEqual(item[field], 1)

    def test_goal_grid_has_expected_symmetry_and_direction(self):
        symmetric = GoalModel._score_grid(1.5, 1.5)
        self.assertAlmostEqual(np.tril(symmetric, -1).sum(), np.triu(symmetric, 1).sum())
        stronger_home = GoalModel._score_grid(3, 0.5)
        self.assertGreater(np.tril(stronger_home, -1).sum(), .7)

    def test_fit_refuses_training_outcomes_at_or_after_cutoff(self):
        with self.assertRaises(ValueError):
            GoalModel().fit(self.training, self.training.date.max())

    def test_log_loss_and_brier_class_order(self):
        y = ['H', 'D', 'A']
        p = np.array([[.6, .3, .1], [.2, .5, .3], [.1, .2, .7]])
        result = metrics(y, p, 'example')
        self.assertAlmostEqual(result['log_loss'], log_loss([0, 1, 2], p, labels=[0, 1, 2]))
        expected_brier = ((.4**2 + .3**2 + .1**2) + (.2**2 + .5**2 + .3**2)
                          + (.1**2 + .2**2 + .3**2)) / 3
        self.assertAlmostEqual(result['brier'], expected_brier)
        self.assertEqual(result['accuracy'], 1)

    def test_calibration_bins_count_each_prediction_exactly_once(self):
        p = np.array([[.1, .2, .7], [.2, .3, .5], [1., 0., 0.], [.7, .1, .2]])
        for outcome in calibration(['H', 'D', 'H', 'A'], p):
            with self.subTest(outcome=outcome['outcome']):
                self.assertEqual(sum(b['n'] for b in outcome['bins']), len(p))


if __name__ == '__main__':
    unittest.main(verbosity=2)
