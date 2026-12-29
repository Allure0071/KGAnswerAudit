import unittest

from kgaudit.engine import graph
from v2.budget import execute, review, value, CAPS
from v2.router import features


class Anytime(unittest.TestCase):
    def setUp(self):
        self.paths = [["movie", "director", "movie"]]
        self.g = graph([f"M{i}|directed_by|D" for i in range(161)])
        self.w = [1, -0.25, 0.05]
        self.policy = {"tree": [[-1, 0, 0, 0, 1]], "threshold": 0.2}

    def test_resume_without_charging_prefix_twice(self):
        s, n, log = execute(self.g, "M0", self.paths, self.w, self.policy)
        self.assertEqual(n, 162)
        self.assertEqual(len(s.support), 160)
        self.assertEqual([r[0] for r in log], list(CAPS[:5]))
        self.assertEqual(log[-1][-1], "exhausted")

    def test_low_value_and_fixed_override(self):
        self.policy["threshold"] = 2
        for cap in (None, 30, 60, 100):
            s, n, log = execute(self.g, "M0", self.paths, self.w, self.policy, cap)
            self.assertEqual(n, cap or 10)
            self.assertEqual(log[-1][-1], "limit" if cap else "low")
            self.assertTrue(s.queue)

    def test_empty_fallback(self):
        paths = [["movie", "actor", "movie"]] + self.paths
        s, n, log = execute(self.g, "M0", paths, self.w, self.policy)
        self.assertEqual(n, 162)
        self.assertEqual(s.plan, paths[1])

    def test_gate(self):
        m = dict(method="margin", cut=-.2)
        self.assertFalse(review("[]", self.paths, .01, m))
        opts = self.paths * 2
        self.assertTrue(review("[]", opts, .1, m))
        self.assertFalse(review("[]", opts, .3, m))
        x = features("[]", opts, .3)
        self.assertEqual(value("split", x, dict(fix=[0]*18, harm=[0]*18)), 0)
