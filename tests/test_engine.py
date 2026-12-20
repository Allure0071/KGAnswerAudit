import unittest
from kgaudit.engine import Search, graph, enumerate_all, parse


class TestSearch(unittest.TestCase):
    facts = [
        "X|directed_by|D",
        "X|directed_by|E",
        "A|directed_by|D",
        "B|directed_by|D",
        "B|directed_by|E",
        "C|directed_by|E",
    ]
    plan = ["movie", "director", "movie"]

    def test_pause(self):
        g = graph(self.facts)
        a = Search(g, "X", self.plan)
        for cap in range(12):
            a.run(cap)
            b = Search(g, "X", self.plan).run(cap)
            self.assertEqual((a.support, a.cost, a.queue), (b.support, b.cost, b.queue))
        self.assertEqual(set(a.support), {"A", "B", "C"})
        self.assertEqual(len(a.support["B"]), 2)
        self.assertEqual(a.cost, 8)

    def test_dependency(self):
        a = Search(graph(self.facts), "X", self.plan).run()
        loss = [
            len(
                set(a.support)
                - enumerate_all(graph(set(self.facts) - {e}), "X", self.plan)
            )
            for e in self.facts
        ]
        self.assertEqual(a.features()[-3:], [max(loss) / 3, 2 / 3, 1 / 3])

    def test_snapshot(self):
        self.assertFalse(graph(self.facts, 1, 1))
        self.assertEqual(graph(self.facts), graph(self.facts * 2))
        with self.assertRaises(ValueError):
            parse("no entity")
        self.assertFalse(Search({}, "X", self.plan).run().queue)
        self.assertFalse(Search(graph(self.facts), "X", self.plan).run(8).queue)
