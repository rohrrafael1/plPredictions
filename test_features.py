import pickle
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from features import build_features, future_features, FEATURE_COLUMNS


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
    def test_completed_history_refuses_incomplete_or_invalid_scores(self):
        for value in (np.nan, -1, 1.5, np.inf):
            changed = history()
            changed['hg'] = changed.hg.astype(float)
            changed.loc[0, 'hg'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                build_features(changed)

    def test_invalid_dates_teams_and_duplicate_appearances_are_rejected(self):
        for column, value in [('date', pd.NaT), ('home', ''), ('home', 'B'), ('season', '2023-99')]:
            changed = history()
            changed.loc[0, column] = value
            with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                build_features(changed)
        with self.assertRaises(ValueError):
            build_features(pd.concat([history(), history().iloc[[0]]], ignore_index=True))

    def test_snapshot_features_are_finite_and_have_one_row_per_completed_match(self):
        data = pd.read_csv(Path(__file__).resolve().parent/'data/matches.csv', parse_dates=['date'])
        completed = data[data.hg.notna() & data.ag.notna()]
        rows, features, state = build_features(completed)
        self.assertEqual(features.shape, (len(completed), 11))
        self.assertEqual(features.columns.tolist(), FEATURE_COLUMNS)
        self.assertTrue(np.isfinite(features.to_numpy()).all())
        self.assertEqual(state.last_date, rows.date.max())
        prefix = completed[completed.date <= pd.Timestamp('2023-08-15')]
        prefix_rows, prefix_features, _ = build_features(prefix)
        assert_frame_equal(features.iloc[:len(prefix_rows)], prefix_features)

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
