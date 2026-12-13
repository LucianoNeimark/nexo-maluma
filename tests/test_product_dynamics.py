import unittest

from nexo.product.dynamics import backtest, predict, valid


def trace(uid, **changes):
    row = dict(run=uid * 64, key="a" * 64, elapsed=[4, 6, 9], correct=[13, 17, 25, 22], total=40)
    return {**row, **changes}


class TestDynamics(unittest.TestCase):
    def setUp(self):
        self.current = trace("c", elapsed=[8], correct=[13, 17])
        self.a = trace("a")
        self.b = trace("b", elapsed=[6, 12, 14], correct=[13, 17, 21, 29])

    def test_median_of_changes_and_relative_latency(self):
        result = predict([self.a, self.b], self.current)
        self.assertEqual(result, dict(round=2, seen=2, total=40, seconds=6, correct=23,
                                      seconds_range=[4, 8], correct_range=[21, 25]))
        prefix = trace("c", elapsed=[30, 32], correct=[13, 17, 25])
        drop = predict([self.a, trace("b")], prefix)
        self.assertEqual((drop["seconds"], drop["correct"]), (3, 22))

    def test_support_requires_distinct_matching_past_runs(self):
        for other in [self.a, trace("c"), trace("b", key="e"*64), trace("b", total=45),
                      trace("b", correct=[13, 18, 25, 22]), dict(self.current, run="d"*64)]:
            self.assertIsNone(predict([self.a, other], self.current))

    def test_backtest_only_uses_prior_runs(self):
        self.assertEqual(backtest([self.a, self.b, self.a]), {"runs": 2, "predictions": 0})
        self.assertEqual(backtest([self.a, self.b, trace("c"), trace("c")]),
                         dict(runs=3, predictions=1, seconds_mae=1, pace_mae=2,
                              correct_mae=2, unchanged_mae=8))

    def test_bad_records_are_not_training_examples(self):
        for bad in [None, {}, trace("g"), trace("a", name="unexpected"),
                    trace("a", total=True), trace("a", correct=[13, -1, 23, 45]),
                    trace("a", elapsed=[]), trace("a", elapsed=[1, float("nan"), 6]),
                    trace("a", elapsed=[1, 2, 2]), trace("a", elapsed=[1, True, 3])]:
            self.assertFalse(valid(bad))
            self.assertIsNone(predict([self.a, bad], self.current))
