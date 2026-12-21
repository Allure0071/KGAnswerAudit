import unittest
from unittest.mock import patch

from v2 import app as web


class DemoChecks(unittest.TestCase):
    def test_without_gpu(self):
        with patch.object(web, "gpu", False):
            data = web.ask(web.Query(q=web.samples[0], cap=10))
            self.assertTrue(data["answers"])
            self.assertEqual(data["cost"], 10)
            self.assertTrue(data["more"])
            self.assertEqual(len(data["compare"]), 5)
            self.assertTrue(all(v[2] <= 10 for v in data["compare"]))
            for a, n, nodes, edges in data["answers"]:
                self.assertEqual(nodes[-1], a)
                self.assertEqual(len(edges), len(nodes) - 1)
            self.assertIn("error", web.ask(web.Query(q=web.samples[3])))

    def test_reject_unknown_engine(self):
        with self.assertRaises(ValueError):
            web.Query(q="one movie", model="unknown")

    def test_static_result_is_not_a_live_answer(self):
        self.assertAlmostEqual(web.info()["study"]["10"]["ga10"][0], 0.4372)
        self.assertNotIn("study", web.ask(web.Query(q="[X] [Y]")))
