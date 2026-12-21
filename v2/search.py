"""Budgeted retrieval. All algorithms pay one per inspected adjacency entry."""

from collections import defaultdict
from math import log1p, sqrt

from kgaudit.engine import Search


class Cursor(Search):
    def __init__(self, g, a, plan, weights=(1.0, -0.25, 0.05), uct=False):
        super().__init__(g, a, plan)
        self.weights = weights
        self.uct = uct
        self.stats = defaultdict(lambda: [0, 0])
        self.trace = []

    def priority(self, item):
        edges, path, pos = item
        x, y, z = self.weights
        return x * len(path) + y * log1p(len(edges) - pos) + z * pos / len(edges)

    def choose(self):
        if not self.uct:
            return max(
                range(len(self.queue)), key=lambda i: self.priority(self.queue[i])
            )
        # UCT over the prefix tree. At each visited node, either extend
        # its own cursor or enter one of its still active children.
        live = list(range(len(self.queue)))
        depth = 0
        while len(live) > 1:
            groups = defaultdict(list)
            for i in live:
                path = self.queue[i][1]
                groups[
                    path[: depth + 1] if len(path) > depth else path + (None,)
                ].append(i)

            def ucb(key):
                n, r = self.stats[key]
                return (
                    r / n + sqrt(2 * log1p(self.stats[key[:-1]][0]) / n)
                    if n
                    else float("inf")
                )

            live = groups[max(groups, key=ucb)]
            depth += 1
        return live[0]

    def run(self, cap=float("inf")):
        while self.queue and self.cost < cap:
            i = self.choose()
            edges, path, pos = self.queue[i]
            if pos + 1 == len(edges):
                del self.queue[i]
            else:
                self.queue[i] = (edges, path, pos + 1)
            target, fact = edges[pos]
            self.cost += 1
            before = len(self.support)
            if not path or path[-1] != fact:
                via = path + (fact,)
                if len(via) < len(self.chain):
                    self.push(target, via)
                elif self.plan[0] != self.plan[-1] or target != self.start:
                    self.support[target].append(via)
            reward = int(len(self.support) > before)
            if self.uct:
                for key in [path[:j] for j in range(len(path) + 1)] + [path + (None,)]:
                    st = self.stats[key]
                    st[0] += 1
                    st[1] += reward
            if len(self.trace) < 100:
                self.trace.append((self.cost, len(path) + 1, target, reward))
        return self


def state(s):
    return [
        len(s.chain),
        s.cost,
        len(s.support),
        len(s.queue),
        sum(len(e) - i for e, p, i in s.queue),
        max([len(p) for e, p, i in s.queue], default=-1),
        s.degrees[0],
        sum(s.degrees),
        len(s.degrees),
        sum(map(len, s.support.values())),
    ]


def portfolio(g, a, plans, cap, weights):
    # Reserve 70% for top-1, then try alternatives only on empty results.
    used = 0
    for idx, plan in enumerate(plans):
        s = Cursor(g, a, plan, weights).run(
            int(0.7 * cap) if idx == 0 and len(plans) > 1 else cap - used
        )
        if s.support:
            s.run(cap - used)
        used += s.cost
        if s.support or used >= cap:
            break
    return s, used


def predict(tree, x):
    i = 0
    while tree[i][0] >= 0:
        j, t, l, r, _ = tree[i]
        i = l if x[j] <= t else r
    return tree[i][-1]


def export(model):
    t = model.tree_
    return [
        [int(j), float(k), int(l), int(r), float(v.ravel()[-1])]
        for j, k, l, r, v in zip(
            t.feature, t.threshold, t.children_left, t.children_right, t.value
        )
    ]


def adaptive(g, a, plan, model, cap=30):
    s = Cursor(g, a, plan, model["ga"]).run(min(10, cap))
    gain = predict(model["gain"], state(s)) if s.queue else 0.0
    if gain >= model["threshold"]:
        s.run(cap)
    return s, gain
