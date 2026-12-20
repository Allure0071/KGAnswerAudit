import unittest
from kgaudit.prepare import get


class Checks(unittest.TestCase):
    def test_summary(self):
        d = get("reproduction/results.json")
        for model in d["models"].values():
            self.assertAlmostEqual(model["curve"][6], model["risk"]["10"]["mean"])
        for row in d["policies"].values():
            self.assertEqual(row["normal"] + row["warn"] + row["refused"], 10000)
        self.assertEqual(
            d["policies"]["graded"]["risk"], d["policies"]["binary"]["risk"]
        )
        self.assertEqual(d["conditions"]["0"]["all"]["em"], 1)
