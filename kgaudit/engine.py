"""Relation-index traversal. The online layer never receives gold labels."""

import hashlib
import math
import re
from collections import defaultdict, deque
from pathlib import Path

REL = dict(
    actor="starred_actors",
    director="directed_by",
    writer="written_by",
    year="release_year",
    language="in_language",
    genre="has_genre",
)
LABEL = dict(
    actor="演员",
    director="导演",
    writer="编剧",
    year="年份",
    language="语言",
    genre="类型",
    movie="电影",
)


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def parse(q):
    fields = re.findall(r"\[([^\]]+)\]", q)
    if len(fields) != 1:
        raise ValueError("请用方括号标记一个实体")
    return fields[0].strip(), " ".join(
        re.sub(r"\[.*?\]", "[]", q).lower().strip(" ?.!").split()
    )


def graph(lines, seed=0, drop=0, relation=None):
    g = defaultdict(list)
    for fact in sorted(set(lines)):
        a, r, b = fact.split("|")
        if r not in REL.values():
            continue
        if drop and (relation is None or r == relation):
            if int(digest(f"{seed}:{fact}")[:12], 16) / 2**48 < drop:
                continue
        g[a, r].append((b, fact))
        g[b, "~" + r].append((a, fact))
    return dict(g)


def relations(plan):
    return [REL[y] if x == "movie" else "~" + REL[x] for x, y in zip(plan, plan[1:])]


class Search:
    """An active frontier holds one cursor per path prefix (depth <= 3)."""

    def __init__(self, g, start, plan):
        self.g, self.start, self.plan = g, start, plan
        self.chain = relations(plan)
        self.queue = deque()
        self.support = defaultdict(list)
        self.degrees = []
        self.cost = 0
        self.push(start, ())

    def push(self, node, path):
        edges = self.g.get((node, self.chain[len(path)]), ())
        self.degrees.append(len(edges))
        if edges:
            self.queue.append((edges, path, 0))

    def run(self, cap=math.inf):
        while self.queue and self.cost < cap:
            edges, path, pos = self.queue[0]
            target, fact = edges[pos]
            self.cost += 1
            if pos + 1 == len(edges):
                self.queue.popleft()
            else:
                self.queue[0] = (edges, path, pos + 1)
            if path and fact == path[-1]:
                continue
            via = path + (fact,)
            if len(via) < len(self.chain):
                self.push(target, via)
            elif self.plan[0] != self.plan[-1] or target != self.start:
                self.support[target].append(via)
        return self

    def features(self):
        from collections import Counter

        full, upstream = Counter(), Counter()
        single = 0
        n = len(self.support)
        assert n and not self.queue
        counts = []
        for paths in self.support.values():
            counts.append(len(paths))
            d = set.intersection(*(set(p) for p in paths))
            u = set.intersection(*(set(p[:-1]) for p in paths))
            full.update(d)
            upstream.update(u)
            single += bool(d)

        def median(x):
            z = sorted(x)
            return (z[len(z) // 2] + z[(len(z) - 1) // 2]) / 2

        return [
            math.log1p(n),
            len(self.chain),
            math.log1p(min(self.degrees)),
            math.log1p(median(self.degrees)),
            self.degrees.count(0) / len(self.degrees),
            math.log1p(median(counts)),
            max(full.values(), default=0) / n,
            single / n,
            max(upstream.values(), default=0) / n,
        ]


def enumerate_all(g, start, plan):
    paths = [(start, ())]
    for r in relations(plan):
        paths = [
            (b, p + (f,))
            for a, p in paths
            for b, f in g.get((a, r), ())
            if not p or p[-1] != f
        ]
    return {b for b, _ in paths if plan[0] != plan[-1] or b != start}
