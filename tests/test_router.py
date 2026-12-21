import unittest
from unittest.mock import patch

from v2 import app as web
from v2.router import features, promote, route, score, target


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.opts = [["actor", "movie", end] for end in ("genre", "year", "language")]
        self.q = "Which types of movies feature []?"
        self.weights = [0.0] * len(features(self.q, self.opts, .5))

    def test_target(self):
        self.assertEqual(target(self.q), "genre")
        self.assertEqual(target("哪一年上映"), "year")
        self.assertIsNone(target("which genres and languages"))
        self.assertIsNone(target("[]"))

    def test_veto_only_explicit_conflict(self):
        self.assertEqual(promote(self.opts, 1, self.q), self.opts)
        self.assertEqual(promote(self.opts, 1, "when?")[0], self.opts[1])
        self.assertEqual(promote(self.opts, 2, "[]")[0], self.opts[2])
        self.assertEqual(self.opts[0][-1], "genre")

    def test_order_and_guard(self):
        self.assertEqual(promote(self.opts, 2), [self.opts[2], *self.opts[:2]])
        self.assertEqual(promote(self.opts, 0), self.opts)
        self.assertEqual(promote(self.opts, 0, "when?"), self.opts)

    def test_boundaries(self):
        policy = dict(weights=self.weights, cut=0)
        self.assertTrue(route(self.q, self.opts, .1, policy))
        self.assertFalse(route(self.q, self.opts[:1], .1, policy))
        policy["cut"] = .1
        self.assertFalse(route(self.q, self.opts, .1, policy))
        with self.assertRaises(ValueError):
            score(self.q, self.opts, .1, [])

    def test_default(self):
        self.assertEqual(web.Query(q=self.q).model, "joint")
        with patch.object(web, "gpu", False), patch.object(web, "decide") as infer:
            web.ask(web.Query(q=web.samples[0]))
            infer.assert_not_called()

    @patch.object(web, "decide")
    def test_live_skip(self, model):
        with patch.object(web, "route", return_value=False):
            plans, _ = web.rerank(self.q, "X", {}, self.opts, "joint", .7)
        self.assertEqual(plans, self.opts)
        model.assert_not_called()

    @patch.object(web, "decide", return_value=[1, 3, 1, 10, 0])
    def test_live_review_and_control(self, model):
        with patch.object(web, "route", return_value=True):
            plans, _ = web.rerank(self.q, "X", {}, self.opts, "joint", .3)
            self.assertEqual(plans, self.opts)
            model.assert_called_once_with(self.q, self.opts, "gemma", "main")
            plans, _ = web.rerank(self.q, "X", {}, self.opts, "gemma", .3)
            self.assertEqual(plans[0], self.opts[1])
            web.rerank(self.q, "X", {}, self.opts, "q35", .3)
            model.assert_called_with(self.q, self.opts, "q35", "plain")

    @patch.object(web, "decide", side_effect=OSError)
    def test_local_outage(self, model):
        with patch.object(web, "route", return_value=True):
            plans, note = web.rerank(self.q, "X", {}, self.opts, "joint", .3)
            self.assertEqual(plans, self.opts)
            self.assertIn("失败", note)
        model.assert_called_once()
