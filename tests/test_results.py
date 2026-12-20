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

    def test_snapshot_keys(self):
        from kgaudit.risk import snapshot_scores

        scores = snapshot_scores([7, 7, 7], [5, 10, 20], [301]*3, [0.1, 0.4, 0.8])
        self.assertEqual(scores[7, 10, 301], 0.4)
        with self.assertRaises(ValueError):
            snapshot_scores([7, 7], [10, 10], [301, 301], [0.4, 0.8])

    def test_fixed_policy_counts(self):
        report = get("reproduction/results.json")
        audit = get("reproduction/policy_check.json")
        self.assertEqual(sum(audit["nonempty_by_seed"]), report["n"])
        graded = report["policies"]["graded"]
        binary = report["policies"]["binary"]
        self.assertEqual(graded["normal"], 6649)
        self.assertEqual(graded["warn"], 1407)
        self.assertEqual(graded["extra"], binary["lost"])
        self.assertAlmostEqual(graded["retained"] - binary["retained"], 0.0872455672817331)
