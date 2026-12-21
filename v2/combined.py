"""Fixed semantic plans under graph damage. Use cached decisions only."""

import json

import numpy as np

from kgaudit.engine import digest, graph
from kgaudit.prepare import OUT, get, lines, put, root

from .rerank import MODELS, candidates
from .search import portfolio
from .study import R, ci


def orders(rows, config, model):
    cache = (
        get(OUT / ("new_" + model + "_" + config + ".json")) if model in MODELS else {}
    )
    for z in rows:
        opts = candidates(z["ids"], z["types"], config)
        i = 0
        if model in MODELS and len(opts) > 1:
            key = digest(json.dumps([z["key"], opts]))
            i = cache[key][0]
        yield ([opts[i]] + opts[:i] + opts[i + 1 :])[:3]


def run():
    rows = get(OUT / "new_panel.json")
    config = get(R + "selection.json")["config"]
    groups = {k: list(orders(rows, config, k)) for k in ["schema", *MODELS]}
    groups["gate"] = [
        q if z["margin"] < 0.35 else b
        for q, b, z in zip(groups["q35"], groups["schema"], rows)
    ]
    raw = lines(root() / "kb.txt")
    w = get(R + "policy.json")["ga"]
    out = {}
    scores = {k: [] for k in groups}
    for seed in [0, *range(610, 615)]:
        g = graph(raw, seed, 0.1 if seed else 0)
        for model, paths in groups.items():
            values = []
            for z, ps in zip(rows, paths):
                s, cost = portfolio(g, z["a"], ps, 30, w)
                y = set(z["y"])
                p = set(s.support)
                values.append(
                    [
                        int(ps[0] == z["plan"]),
                        int(p == y),
                        len(p & y) / len(y),
                        cost,
                        int(bool(p - y)),
                    ]
                )
            scores[model].append(values)
            if not seed and model in MODELS:
                assert np.array_equal(
                    np.load(OUT / (model + "_paired.npy"))[:, 2], np.array(values)[:, 1]
                )
    for k, data in scores.items():
        a = np.array(data)
        out[k] = dict(clean=a[0].mean(0).tolist(), drop=a[1:].mean((0, 1)).tolist())
    out["gate_calls"] = sum(
        z["margin"] < 0.35 and len(ps) > 1 for z, ps in zip(rows, groups["schema"])
    )
    for k in ["schema", "gemma", "q3", "gate"]:
        d = np.array(scores["q35"])[:, :, 1] - np.array(scores[k])[:, :, 1]
        out[k]["q35_minus"] = [ci(d[0]), ci(d[1:].mean(0))]
    put(R + "combined.json", out)
    print(out)


if __name__ == "__main__":
    run()
