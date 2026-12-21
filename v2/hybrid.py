"""Monte Carlo tree traversal with progressive expansion and a GA prior.

A rollout samples adjacency entries without replacement. Entry reads, including
a rejected reverse edge and a partial rollout, count against the same budget.
"""

import random
from collections import defaultdict
from math import log1p, sqrt

from kgaudit.engine import relations


class Branch:
    def __init__(self, edges, path):
        self.edges = edges
        self.remaining = len(edges)
        self.path = path
        self.swap = {}
        self.kids = []
        self.visits = 0
        self.reward = 0

    def draw(self, rng):
        j = rng.randrange(self.remaining)
        self.remaining -= 1
        i = self.swap.get(j, j)
        self.swap[j] = self.swap.get(self.remaining, self.remaining)
        return self.edges[i]

    def live(self):
        return self.remaining or self.kids

    def score(self, n, weights):
        depth, degree, progress = weights
        prior = (
            depth * len(self.path)
            + degree * log1p(self.remaining)
            + progress * (1 - self.remaining / len(self.edges))
        )
        return (
            self.reward / self.visits
            + sqrt(2 * log1p(n) / self.visits)
            + prior / (1 + self.visits)
        )


def traverse(g, a, plan, weights, cap, seed, checkpoint=None):
    rng = random.Random(seed)
    chain = relations(plan)
    root = Branch(g.get((a, chain[0]), ()), ())
    support = defaultdict(list)
    cost = 0
    while cost < cap and root.live():
        node = root
        ancestors = [node]
        reward = 0
        while cost < cap and node.live():
            # Progressive widening lets promising prefixes be revisited
            # before high-degree parents exhaust all their actions.
            if node.kids and (
                not node.remaining or len(node.kids) >= sqrt(node.visits + 1)
            ):
                node = max(
                    node.kids, key=lambda child: child.score(node.visits, weights)
                )
            else:
                if checkpoint is not None and cost >= checkpoint and not support:
                    return support, cost
                target, fact = node.draw(rng)
                cost += 1
                if node.path and fact == node.path[-1]:
                    break
                path = node.path + (fact,)
                if len(path) == len(chain):
                    if plan[0] != plan[-1] or a != target:
                        reward = int(target not in support)
                        support[target].append(path)
                    break
                child = Branch(g.get((target, chain[len(path)]), ()), path)
                node.kids.append(child)
                node = child
            ancestors.append(node)
        for node in reversed(ancestors):
            node.visits += 1
            node.reward += reward
            node.kids = [c for c in node.kids if c.live()]
    return support, cost


def search(g, a, plans, weights, cap, seed):
    # Execute to the first-answer checkpoint. The generator has no access
    # to gold labels. Subsequent branches share the remaining budget.
    used = 0
    for i, plan in enumerate(plans):
        checkpoint = int(0.7 * cap) if i == 0 and len(plans) > 1 else cap - used
        support, cost = traverse(g, a, plan, weights, cap - used, seed + i, checkpoint)
        used += cost
        if support or used >= cap:
            break
    return support, used
