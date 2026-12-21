"""Train on disjoint topics, lock on dev, then evaluate on fixed graph snapshots."""

import json
import random
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from kgaudit.engine import Search, digest, enumerate_all, graph, relations
from kgaudit.prepare import get, lines, put, root

from .search import Cursor, adaptive, export, predict, state

R = "reproduction/v2/"


def mean(x):
    return float(np.mean(x))


def ci(x):
    x = np.array(x)
    rng = np.random.default_rng(56)
    return np.quantile(
        [x[rng.integers(len(x), size=(100, len(x)))].mean(1) for _ in range(20)],
        [0.025, 0.975],
    ).tolist()


def snapshot(raw, seed, mode):
    if mode == "node":
        return graph(
            [
                f
                for f in raw
                if int(digest(str(seed) + f.split("|")[0])[:8], 16) / 2**32 >= 0.1
            ]
        )
    if mode == "actor":
        return graph(raw, seed, 0.3, "starred_actors")
    return graph(raw, seed, mode / 100)


def optimise(g, rows):
    rng = random.Random(81)

    def sample():
        return [rng.uniform(-1, 1) for _ in range(3)]

    def objective(w):
        vals = []
        for z in rows:
            s = Cursor(g, z["a"], z["plan"], w)
            for b in (10, 30):
                n = len(s.run(b).support)
                vals.append((n == len(z["y"])) + 0.5 * n / len(z["y"]))
        return mean(vals)

    pop = [sample() for _ in range(8)]
    best = []
    for _ in range(5):
        best = sorted(best + [(objective(x), x) for x in pop], reverse=True)[:4]
        pop = [
            [rng.choice(best)[1][j] + rng.gauss(0, 0.18) for j in range(3)]
            for _ in range(8)
        ]
    rand = max((objective(x), x) for x in [sample() for _ in range(40)])
    return dict(ga=best[0][1], random=rand[1], objectives=[best[0][0], rand[0]])


def trajectories(g, rows, w):
    for z in rows:
        s = Cursor(g, z["a"], z["plan"], w).run(10)
        if not s.queue:
            continue
        x = state(s)
        n = len(s.support)
        s.run(30)
        yield (
            x,
            len(s.support) - n,
            int(len(s.support) == len(z["y"]) and n < len(z["y"])),
            s.cost - 10,
        )


def train(raw):
    rows = get("local/train.json")
    g = graph(raw, 410, 0.1)
    m = optimise(g, rows[:400])
    print("opt", m, flush=True)
    traj = list(trajectories(g, rows, m["ga"]))
    x, y, em, cost = map(np.array, zip(*traj))
    # Relative utility of newly exposed answers and completing the set per read
    m["gain"] = export(
        DecisionTreeRegressor(max_depth=6, min_samples_leaf=18, random_state=4).fit(
            x, (np.log1p(y) + 4 * em) / cost
        )
    )
    dev = get("local/dev.json")
    x, y, em, cost = map(
        np.array, zip(*trajectories(graph(raw, 510, 0.1), dev, m["ga"]))
    )
    scores = np.array([predict(m["gain"], a) for a in x])
    m["threshold"] = max(
        float(t) for t in np.unique(scores) if sum(em[scores < t]) <= 0.005 * len(dev)
    )
    X, Y = [], []
    for seed, rate in [(411, 5), (412, 10), (413, 20)]:
        g = graph(raw, seed, rate / 100)
        for z in rows:
            s, _ = adaptive(g, z["a"], z["plan"], m)
            if s.support:
                X.append(features(s))
                Y.append(int(len(s.support) != len(z["y"])))
    m["risk"] = export(
        DecisionTreeRegressor(max_depth=6, min_samples_leaf=80, random_state=5).fit(
            X, Y
        )
    )
    m["basic"] = export(
        DecisionTreeRegressor(max_depth=6, min_samples_leaf=80, random_state=5).fit(
            np.array(X)[:, :10], Y
        )
    )
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X, Y)
    m["lr"] = [
        lr[0].mean_.tolist(),
        lr[0].scale_.tolist(),
        lr[1].coef_[0].tolist(),
        lr[1].intercept_[0],
    ]
    g = graph(raw, 511, 0.1)
    d = []
    for z in dev:
        s, _ = adaptive(g, z["a"], z["plan"], m)
        if s.support and not s.queue:
            d.append(predict(m["risk"], features(s)))
    m["cut"] = float(np.quantile(d, 0.8))
    put(R + "policy.json", m)
    return m


def features(s):
    return state(s) + (s.features() if not s.queue and s.support else [-1] * 9)


def metrics(p, y):
    y = np.array(y)
    p = np.asarray(p)
    order = np.argsort(p, kind="stable")
    return dict(
        n=len(y),
        risk=mean(y),
        r80=mean(y[order[: int(0.8 * len(y))]]),
        r90=mean(y[order[: int(0.9 * len(y))]]),
        brier=mean((p - y) ** 2),
        ece=sum(
            abs((p - y)[np.minimum((p * 10).astype(int), 9) == k].sum())
            for k in range(10)
        )
        / len(y),
    )


def evaluate(raw, m):
    rows = get("local/test.json")
    rec = {}
    risk = []
    per = []
    for mode, seeds in [
        (10, range(610, 615)),
        (5, range(610, 615)),
        (20, range(610, 615)),
        (0, [610]),
        ("node", [610]),
        ("actor", [610]),
        ("first", [610]),
    ]:
        perf = {}
        for seed in seeds:
            g = snapshot(raw, seed, mode if mode != "first" else 0)
            delta = []
            for i, z in enumerate(rows):
                a, p, y = z["a"], z["plan"], z["y"]
                n = len(y)
                if mode == "first":
                    key = a, relations(p)[0]
                    old = g[key]
                    g[key] = old[1:]

                def log(k, s, dt=0):
                    count = len(s.support)
                    perf.setdefault(k, []).append([count == n, count / n, s.cost, dt])

                ad, _ = adaptive(g, a, p, m)
                log("adaptive", ad)
                if mode == 10:
                    for name, new in [
                        ("bfs", lambda: Search(g, a, p)),
                        ("astar", lambda: Cursor(g, a, p)),
                        ("random", lambda: Cursor(g, a, p, m["random"])),
                        ("uct", lambda: Cursor(g, a, p, uct=True)),
                        ("ga", lambda: Cursor(g, a, p, m["ga"])),
                    ]:
                        start = time.perf_counter_ns()
                        s = new().run(10)
                        dt = time.perf_counter_ns() - start
                        log(name + "10", s, dt / 1000)
                        start = time.perf_counter_ns()
                        s.run(30)
                        log(
                            name + "30", s, (dt + time.perf_counter_ns() - start) / 1000
                        )
                        if name == "ga":
                            delta.append(
                                [
                                    int(len(ad.support) == n)
                                    - int(len(s.support) == n),
                                    ad.cost - s.cost,
                                    len(ad.support) / n - len(s.support) / n,
                                ]
                            )
                        for b in (100, 300):
                            log(name + str(b), s.run(b))
                    if ad.support:
                        risk.append(
                            [
                                i,
                                seed,
                                features(ad),
                                int(len(ad.support) != n),
                                len(ad.support) / n,
                                bool(ad.queue),
                            ]
                        )
                full = Search(g, a, p).run()
                assert set(ad.support) <= set(full.support) <= set(y)
                if seed == 610:
                    assert set(full.support) == enumerate_all(g, a, p)
                log("full", full)
                if mode == "first":
                    g[key] = old
            if delta:
                per.append(delta)
            print(mode, seed, flush=True)
        rec[str(mode)] = {k: np.mean(v, axis=0).tolist() for k, v in perf.items()}
    diff = np.mean(per, axis=0)
    rec["paired"] = [[mean(x), ci(x)] for x in diff.T]
    mu, sd, w, b = map(np.array, m["lr"])
    stats = {}
    for label, subset in [
        ("nonempty", risk),
        ("finished", [r for r in risk if not r[-1]]),
    ]:
        x = np.array([r[2] for r in subset])
        y = [r[3] for r in subset]
        stats[label] = {
            k: metrics([predict(m[k], a) for a in x], y) for k in ("basic", "risk")
        }
        stats[label]["logistic"] = metrics(
            1 / (1 + np.exp(-((x - mu) / sd @ w + b))), y
        )
    graded = np.zeros((len(rows), 5))
    for i, seed, x, y, r, q in risk:
        warn = q or predict(m["risk"], x) > m["cut"]
        graded[i] += (
            np.array([not warn, warn, warn and not y, (not warn) and y, r * warn]) / 5
        )
    rec["graded"] = graded.mean(0).tolist() + [ci(graded[:, -1])]
    rec["risk"] = stats
    put(R + "study.json", rec)
    put("local/risk2.json", risk)


if __name__ == "__main__":
    raw = lines(root() / "kb.txt")
    m = train(raw)
    print("frozen", digest(json.dumps(m)), flush=True)
    evaluate(raw, m)
