"""Complementary diagnostics. Budgeted MCTS with stochastic, paid rollouts."""

import hashlib
import random
from collections import defaultdict
from math import log, sqrt

import numpy as np

from kgaudit.engine import Search, graph, relations
from kgaudit.prepare import OUT, get, lines, put, root
from kgaudit.risk import score

from .search import Cursor
from .study import R, ci, metrics


class Node:
    def __init__(self, edges):
        self.edges = edges
        self.left = len(edges)
        self.swaps = {}
        self.kids = []
        self.n = self.value = 0

    def pop(self, rng):
        i = rng.randrange(self.left)
        self.left -= 1
        j = self.swaps.get(i, i)
        self.swaps[i] = self.swaps.get(self.left, self.left)
        return self.edges[j]


def mcts(g, a, p, seed):
    rng = random.Random(seed)
    chain = relations(p)
    rootnode = Node(g.get((a, chain[0]), ()))
    seen = set()
    reads = 0
    while rootnode.left or rootnode.kids:
        path = [rootnode]
        facts = []
        reward = 0
        node = rootnode
        while node.left or node.kids:
            if not node.left:
                f, nxt = max(
                    node.kids,
                    key=lambda v: (
                        v[1].value / v[1].n + sqrt(2 * log(1 + node.n) / v[1].n)
                    ),
                )
            else:
                t, f = node.pop(rng)
                reads += 1
                if len(path) < len(chain) and not (facts and f == facts[-1]):
                    yield reads, len(seen)
                if facts and f == facts[-1]:
                    break
                if len(path) == len(chain):
                    if (p[0] != p[-1] or t != a) and t not in seen:
                        reward = 1
                        seen.add(t)
                    break
                nxt = Node(g.get((t, chain[len(path)]), ()))
                node.kids.append((f, nxt))
            facts.append(f)
            path.append(nxt)
            node = nxt
        for n in reversed(path):
            n.n += 1
            n.value += reward
            n.kids = [(f, c) for f, c in n.kids if c.left or c.kids]
        yield reads, len(seen)


def run():
    raw = lines(root() / "kb.txt")
    rows = get("local/test.json")
    w = get(R + "policy.json")["ga"]
    caps = [10, 30, 100, 300]
    measurements = defaultdict(list)
    deltas = []
    for seed in range(610, 615):
        g = graph(raw, seed, 0.1)
        delta = []
        for i, z in enumerate(rows):
            a, p, n = z["a"], z["plan"], len(z["y"])
            b = Search(g, a, p).run(10)
            c = Cursor(g, a, p, w).run(10)
            delta.append(
                [
                    int(len(c.support) == n) - int(len(b.support) == n),
                    (len(c.support) - len(b.support)) / n,
                ]
            )
            prev = (0, 0)
            table = {}
            for reads, count in mcts(g, a, p, seed * 10000 + i):
                # Emit counts at every read, including middle of a rollout.
                if reads > prev[0] + 1:
                    raise AssertionError()
                if reads in caps:
                    table[reads] = (reads, count)
                prev = reads, count
            assert prev == (b.run().cost, len(b.support))
            for cap in caps:
                r, k = table.get(cap, prev)
                measurements[cap].append([int(k == n), k / n, r])
        deltas.append(delta)
    info = dict(
        mcts={k: np.mean(v, axis=0).tolist() for k, v in measurements.items()},
        ga_bfs=[ci(x) for x in np.mean(deltas, axis=0).T],
        hashes={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in OUT.glob("?qa_*.txt")
        },
    )
    v1 = get("configs/models.json")
    sample = [r for r in get("local/risk2.json") if not r[-1]]
    v = [
        score(
            x[10:] + [int("/".join(rows[i]["plan"]) == f) for f in v1["families"]],
            v1["models"]["full"],
        )
        for i, _, x, *rest in sample
    ]
    info["legacy"] = metrics(v, [r[3] for r in sample])
    put(R + "checks.json", info)
    print(info)


if __name__ == "__main__":
    run()
