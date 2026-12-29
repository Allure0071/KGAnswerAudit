"""Select both gates without opening the V2.2 evaluation file."""
import json
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeRegressor

from kgaudit.engine import graph, digest
from kgaudit.prepare import get, put, lines, OUT, root
from .freeze import options
from .router import features, promote
from .budget import stages, execute, review, value
from .search import export, predict
from .study import R

W = get(R + "policy.json")["ga"]


def load(part):
    rows = get(OUT / (part + "_panel.json"))
    return [(z, o, i) for z, (o, i) in zip(rows, options(rows, part, "gemma", "main"))]


def labels(s, z):
    a, b = set(s.support), set(z["y"])
    return int(a == b), 2 * len(a & b) / (len(a) + len(b))


def route_data(g, rows):
    x, y = [], []
    for z, opts, i in rows:
        if len(opts) < 2:
            continue
        x.append(features(z["key"], opts, z["margin"]))
        hits = [labels(execute(g, z["a"], ps[:3], W, {}, 100)[0], z)[0]
                for ps in (opts, promote(opts, i, z["key"]))]
        y.append(hits[1] - hits[0])
    return np.array(x), np.array(y)


def routing(g, train, dev):
    x, y = route_data(g, train)
    dx, dy = route_data(g, dev)
    def logit(label):
        clf = LogisticRegression(max_iter=1000).fit(x[:, 1:], y == label)
        return [float(clf.intercept_[0])] + clf.coef_[0].tolist()
    ridge = Ridge(alpha=5).fit(x[:, 1:], y)
    forest = RandomForestRegressor(n_estimators=24, max_depth=5,
                                   min_samples_leaf=25, random_state=22).fit(x, y)
    model = dict(fix=logit(1), harm=logit(-1),
                 ridge=[float(ridge.intercept_)] + ridge.coef_.tolist(),
                 forest=[export(t) for t in forest.estimators_])
    grid = []
    for method in ("margin", "ridge", "split", "forest"):
        scores = np.array([value(method, a, model) for a in dx])
        for n in (20, 40, 52, 56):
            cut = float(sorted(scores, reverse=True)[n - 1]) - 1e-10
            flag = scores >= cut
            if sum(flag) <= 60:
                grid.append(dict(method=method, cut=cut, calls=int(sum(flag)),
                                 net=int(sum(dy[flag]))))
    best = max(grid, key=lambda a: (a["net"], -a["calls"]))
    model.update(best)
    return model, grid


def plans(rows, model):
    for z, opts, i in rows:
        use = review(z["key"], opts, z["margin"], model)
        yield z, (promote(opts, i, z["key"]) if use else opts)[:3]


def trajectory(g, z, paths):
    return [(x, cost, *labels(s, z)) for s, cost, x in stages(g, z["a"], paths, W)]


def fit(g, train, dev):
    model, grid = routing(g, train, dev)
    x, y = [], []
    for z, ps in plans(train, model):
        steps = trajectory(g, z, ps)
        for j, (vec, cost, em, f1) in enumerate(steps[:-1]):
            # Best reachable improvement per extra read, including delayed gains.
            x.append(vec)
            y.append(max((hit - em + .1 * (score - f1)) / (c - cost)
                         for _, c, hit, score in steps[j+1:]))
    tree = DecisionTreeRegressor(max_depth=8, min_samples_leaf=12, random_state=22)
    model["tree"] = export(tree.fit(x, y))
    curves = [trajectory(g, z, ps) for z, ps in plans(dev, model)]
    thresholds = sorted({0., *[t[4] + 1e-10 for t in model["tree"] if t[0] < 0]})
    frontier = []
    for cut in thresholds:
        out = []
        for curve in curves:
            for vec, cost, em, f1 in curve:
                if predict(model["tree"], vec) < cut:
                    break
            out.append([cost, em, f1])
        c, e, f = np.mean(out, axis=0)
        frontier.append(dict(threshold=cut, cost=float(c), em=float(e), f1=float(f)))
    valid = [a for a in frontier if a["cost"] <= 20]
    chosen = max(valid, key=lambda a: (a["em"], a["f1"], -a["cost"]))
    model["threshold"] = chosen["threshold"]
    model["margin_cut"] = sorted((z["margin"] for z, o, i in dev if len(o)>1))[model["calls"]-1]
    report = dict(dev=chosen, grid=grid, frontier=frontier, train=len(train), tune=len(dev),
                  method=model["method"], calls=model["calls"], states=len(x),
                  ids=digest("|".join(z["uid"] for z, _, _ in dev)))
    put(R + "budget_policy.json", model)
    put(R + "budget_dev.json", report)
    print(chosen, model["method"], grid, flush=True)


if __name__ == "__main__":
    fit(graph(lines(root() / "kb.txt")), load("new") + load("blind"), load("tune22"))
