import unittest
from script.evaluate_static_interaction_tradeoff import tradeoff


class TradeoffTest(unittest.TestCase):
    def test_same_action_reversal_and_ties(self):
        def row(dtw, distance, go):
            return dict(trajectory_dtw_mm=dtw, object_min_distance_error_mm=distance,
                        closest_global_orient_mean_deg=go)
        baseline = {'both': row(1, 5, 5), 'distance': row(1, 5, 1),
                    'go': row(1, 1, 5), 'neither': row(1, 1, 1),
                    'dtw_tie': row(2, 5, 5), 'not_static_win': row(3, 5, 5)}
        model = {cid: row(2, 2, 2) for cid in baseline}
        result = tradeoff(baseline, model, 'trajectory_dtw_mm')
        self.assertEqual(result['total'], 6)
        self.assertEqual(result['counts'], dict(baseline_better_dtw=4, distance_reversal=2,
                         go_reversal=2, both_reversal=1, either_reversal=3))
        self.assertEqual(result['ids']['both_reversal'], ['both'])

    def test_unmatched_rejected(self):
        with self.assertRaises(ValueError):
            tradeoff({'a': {}}, {}, 'trajectory_dtw_mm')


if __name__ == '__main__':
    unittest.main()
