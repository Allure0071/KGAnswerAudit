"""Shared runtime for adaptive retrieval. No labels or ML packages required."""
from math import exp
from .router import features
from .search import Cursor, predict, state

CAPS = (10, 30, 60, 100, 200, 300)


def sigmoid(line, x):
    z = sum(w * f for w, f in zip(line, x))
    return 1 / (1 + exp(-max(-50, min(50, z))))


def value(method, x, model):
    if method == "margin":
        return -x[1]
    if method == "ridge":
        return sum(w * f for w, f in zip(model["ridge"], x))
    if method == "forest":
        trees = model["forest"]
        return sum(predict(tree, x) for tree in trees) / len(trees)
    return sigmoid(model["fix"], x) - sigmoid(model["harm"], x)


def review(key, opts, margin, model):
    return len(opts) > 1 and value(model["method"], features(key, opts, margin), model) >= model["cut"]


def indicators(s, cost, last, size):
    return state(s) + [cost, (len(s.support) - size) / max(1, cost - last),
                       len(s.support) / max(1, sum(map(len, s.support.values()))),
                       *[int(s.plan[-1] == a) for a in
                         ("movie", "year", "actor", "genre", "writer", "language")]]


def stages(graph, start, paths, weights):
    """Continue the same cursor. Fall back only after an exhausted empty path."""
    i = used = last = size = 0
    s = Cursor(graph, start, paths[0], weights)
    for cap in CAPS:
        while True:
            s.run(cap - used)
            if s.queue or s.support or i + 1 == len(paths):
                break
            used += s.cost
            i += 1
            s = Cursor(graph, start, paths[i], weights)
        cost = used + s.cost
        yield s, cost, indicators(s, cost, last, size)
        if not s.queue:
            break
        last, size = cost, len(s.support)


def execute(graph, start, paths, weights, model, fixed=None):
    log = []
    for cap, (s, cost, x) in zip(CAPS, stages(graph, start, paths, weights)):
        if not s.queue:
            why = "exhausted"
        elif cap == CAPS[-1] or cap == fixed:
            why = "limit"
        elif fixed is None and predict(model["tree"], x) < model["threshold"]:
            why = "low"
        else:
            why = "more"
        log.append([cap, cost, len(s.support), why])
        if why != "more":
            return s, cost, log
    raise RuntimeError("No stopping decision")
