"""Paired ablation of progressive widening and the learned priority prior."""

import numpy as np

from kgaudit.engine import Search, graph
from kgaudit.prepare import OUT, get, lines, put, root

from .combined import orders
from .hybrid import search, traverse
from .search import portfolio
from .study import R, ci


def verify():
    rows = get(OUT / "test.json")
    raw = lines(root() / "kb.txt")
    w = get(R + "policy.json")["ga"]
    g = graph(raw, 610, 0.1)
    for i, z in enumerate(rows):
        s = Search(g, z["a"], z["plan"]).run()
        actual, cost = traverse(g, z["a"], z["plan"], w, 100000, i)
        assert cost == s.cost
        assert {k: set(v) for k, v in actual.items()} == {
            k: set(v) for k, v in s.support.items()
        }
    print("Verified all paths on", len(rows), "queries", flush=True)


def run():
    rows = get(OUT / "new_panel.json")
    paths = list(orders(rows, get(R + "selection.json")["config"], "q35"))
    w = get(R + "policy.json")["ga"]
    raw = lines(root() / "kb.txt")
    results = {}
    for cap in (10, 30):
        values = []
        for seed in range(610, 615):
            g = graph(raw, seed, 0.1)
            data = []
            for i, (z, ps) in enumerate(zip(rows, paths)):
                y = set(z["y"])
                ref, cost = portfolio(g, z["a"], ps, cap, w)
                runs = [(ref.support, cost)] + [
                    search(g, z["a"], ps, prior, cap, seed * 10000 + i)
                    for prior in [[0, 0, 0], w]
                ]
                assert all(c <= cap for _, c in runs)
                data.append(
                    [[int(set(s) == y), len(set(s) & y) / len(y), c] for s, c in runs]
                )
            values.append(data)
        x = np.mean(values, axis=0)
        results[cap] = dict(
            means=x.mean(0).tolist(),
            effect=[ci(x[:, 2, j] - x[:, 1, j]) for j in [0, 1]],
        )
    put(R + "integration.json", results)
    print(results)


if __name__ == "__main__":
    verify()
    run()
