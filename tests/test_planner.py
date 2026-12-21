import unittest
from unittest.mock import patch

from kgaudit.engine import Search, graph
from v2.hybrid import search, traverse
from v2.language import Linker
from v2.rerank import candidates, decide


class PlannerCheck(unittest.TestCase):
    def setUp(self):
        self.a = "Start"
        self.plans = [
            ["movie", "director", "movie", "language"],
            ["actor", "movie", "year"],
        ]
        self.g = graph(
            [
                f"{i}|directed_by|{j}"
                for i in ["Start", "B", "C", "D"]
                for j in ["Reed", "Diaz"]
            ]
            + ["B|in_language|French", "C|in_language|French", "D|in_language|English"]
        )

    def test_type_filter(self):
        self.assertEqual(
            candidates(self.plans, ["directed_by"], "main"), self.plans[:1]
        )
        self.assertEqual(candidates(self.plans, ["directed_by"], "open"), self.plans)
        self.assertEqual(candidates(self.plans, [], "main"), self.plans)

    def test_closed_output(self):
        for value, idx, failure in [
            ('"B"', 1, 0),
            ("not a choice", 0, 1),
            ('"F"', 0, 1),
            ("", 0, 1),
        ]:
            with patch(
                "v2.rerank.api",
                return_value={"message": {"content": value}, "total_duration": 2000000},
            ) as api:
                result = decide("a question about []", self.plans, "q35", "main")
                self.assertEqual((result[0], result[-1]), (idx, failure))
                self.assertEqual(api.call_args.args[1]["model"], "qwen3.5:9b")

    def test_tree_budget(self):
        for seed in range(15):
            for cap in (1, 2, 5, 10, 30):
                support, used = search(
                    self.g, self.a, self.plans, [1, -0.2, 0], cap, seed
                )
                self.assertLessEqual(used, cap)
                self.assertTrue(set(support) <= {"French", "English"})

    def test_all_support(self):
        oracle = Search(self.g, self.a, self.plans[0]).run()
        for seed in range(15):
            found, cost = traverse(
                self.g, self.a, self.plans[0], [1, -0.2, 0], 100, seed
            )
            self.assertEqual(oracle.cost, cost)
            self.assertEqual(
                {k: set(v) for k, v in found.items()},
                {k: set(v) for k, v in oracle.support.items()},
            )

    def test_unmarked_pair(self):
        self.assertIsNone(
            Linker(["City Lights", "The Kid"])("Compare City Lights and The Kid")[0]
        )
