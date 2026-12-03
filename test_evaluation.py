"""Integration checks for monthly walk-forward boundaries."""
import unittest
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from features import build_features
from train import walk_forward


class WalkForwardTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            'date': pd.to_datetime(['2023-01-01','2023-01-08','2023-01-15',
                                    '2023-02-01','2023-02-08','2023-03-01']),
            'season': ['2022-23']*6, 'home': ['A']*6, 'away': ['B']*6,
            'hg': [2,1,0,3,2,0], 'ag': [0,1,2,0,0,1],
            'result': ['H','D','A','H','H','A']})
        self.data, self.X, _ = build_features(self.data)

    def test_monthly_baseline_uses_only_prior_months(self):
        p = walk_forward(self.data, self.X, [3,4,5], {'kind':'frequency'})
        assert_allclose(p[:2], np.tile([2/6,2/6,2/6], (2,1)))
        assert_allclose(p[2], [4/8,2/8,2/8])

    def test_later_results_do_not_change_earlier_predictions(self):
        changed = self.data.copy()
        changed.loc[5, ['hg','ag','result']] = [50,0,'H']
        changed, features, _ = build_features(changed)
        for config in [{'kind':'frequency'}, {'kind':'logistic','C':.1,'half_life':1460}]:
            with self.subTest(config=config):
                before = walk_forward(self.data, self.X, [3,4,5], config)
                after = walk_forward(changed, features, [3,4,5], config)
                assert_allclose(before, after)

    def test_prediction_row_order_is_preserved(self):
        p = walk_forward(self.data, self.X, [5,3], {'kind':'frequency'})
        assert_allclose(p, [[4/8,2/8,2/8],[2/6,2/6,2/6]])

    def test_prediction_month_without_earlier_training_is_rejected(self):
        with self.assertRaises(ValueError):
            walk_forward(self.data, self.X, [0], {'kind':'frequency'})


if __name__ == '__main__':
    unittest.main(verbosity=2)
