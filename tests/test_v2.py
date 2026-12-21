import unittest

from kgaudit.engine import Search, enumerate_all, graph
from kgaudit.prepare import get
from v2.language import Linker, unsupported
from v2.search import Cursor, adaptive, portfolio


class V2Tests(unittest.TestCase):
    def setUp(self):
        self.g = graph(
            [a + "|directed_by|D" for a in ["Start", "B", "C", "D2"]]
            + ["B|in_language|French", "C|in_language|Italian"]
        )
        self.p = ["movie", "director", "movie", "language"]

    def test_exhaustive(self):
        for u in (True, False):
            s = Cursor(self.g, "Start", self.p, uct=u)
            for cap in range(1, 12):
                s.run(cap)
                self.assertLessEqual(s.cost, cap)
            self.assertEqual(set(s.support), enumerate_all(self.g, "Start", self.p))
            self.assertEqual(s.cost, Search(self.g, "Start", self.p).run().cost)

    def test_shared_cap(self):
        for b in range(1, 11):
            s, total = portfolio(
                self.g,
                "Start",
                [["movie", "director", "movie", "actor"], self.p],
                b,
                [1, 0, 0],
            )
            self.assertLessEqual(total, b)
            self.assertGreaterEqual(total, s.cost)

    def test_link(self):
        link = Linker(["Sea", "The Sea Wolf", "High Noon"])
        self.assertEqual(link("the-sea-wolf的导演是谁")[0], "The Sea Wolf")
        self.assertIsNone(link("[Sea] [High Noon]")[0])
        self.assertTrue(unsupported("票房多少"))

    def test_release(self):
        s, _ = adaptive(self.g, "Start", self.p, get("reproduction/v2/policy.json"))
        self.assertEqual(set(s.support), {"French", "Italian"})
        d = get("reproduction/v2/study.json")["10"]
        self.assertEqual(d["ga10"][2], d["bfs10"][2])
        self.assertLessEqual(d["adaptive"][2], d["ga30"][2])
        self.assertEqual(
            get("reproduction/v2/brink.json")["incomplete_union"]["n"], 198
        )
