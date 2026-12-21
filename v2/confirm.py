"""Run the frozen comparison locally. No tuning or fitting in this module."""
import json
import numpy as np

from kgaudit.engine import digest, graph
from kgaudit.prepare import OUT, get, lines, put, root
from .calibrate import warm
from .freeze import options
from .paired import cluster
from .panel import evaluation
from .rerank import api, MODELS
from .router import promote, route
from .search import portfolio
from .study import R


def validate(rows):
    old = {z["a"] for part in ("train", "test", "dev") for directory in (OUT, OUT / "v1")
           for z in get(directory / (part + ".json"))}
    prev = get(OUT / "new_panel.json")
    old.update(z["a"] for z in prev)
    names = {z["a"] for z in rows}
    assert len(rows) == len(names) == 1000 and not names.intersection(old)
    assert sum(len(z["plan"]) == 3 for z in rows) == 500
    keys = {r["key"] for r in prev}
    return len(old), np.asarray([z["key"] not in keys for z in rows])


def run():
    policy = get(R + "router.json")
    cfg = policy["config"]
    rows = get(OUT / "blind_panel.json")
    old, novel = validate(rows)
    raw = lines(root() / "kb.txt")
    g = graph(raw)
    w = get(R + "policy.json")["ga"]
    groups, idx = np.unique([z["key"] for z in rows], return_inverse=True)
    info = dict(previous=old, repeated=int(sum(~novel)), n=len(rows), clusters=len(groups),
                ids=digest("|".join(z["uid"] for z in rows)),
                policy=digest(json.dumps(policy, sort_keys=True)), engines={})
    for model, variant in [("gemma", cfg), ("q35", "plain")]:
        engine = warm(model)
        info["engines"][model] = dict(engine=engine,
            measured=evaluation(g, rows, model, variant, "blind")[0])
        api("generate", dict(model=MODELS[model], stream=False, keep_alive=0))
    plans = []
    requests = {}
    blocked = 0
    for z, (opts, i), (_, j) in zip(rows, options(rows, "blind", "gemma", cfg),
                                   options(rows, "blind", "q35", "plain")):
        key, margin = z["key"], z["margin"]
        use = route(key, opts, margin, policy)
        full = len(opts) > 1
        gem = promote(opts, i)
        safe = promote(opts, i, key)
        blocked += int(use and safe != gem)
        gate = full and margin < 0.35
        plans.append(dict(schema=opts, gemma=gem, q35=promote(opts, j),
                          margin=gem if gate else opts, guard=safe,
                          learned=gem if use else opts, joint=safe if use else opts))
        for m, on in zip(plans[-1], (False, full, full, gate, full, use, use)):
            requests.setdefault(m, []).extend([digest(json.dumps([key, opts]))] if on else [])
    info["blocked"] = blocked
    result = {}
    for seed in [0, 610, 611, 612, 613, 614]:
        if seed:
            g = graph(raw, seed, 0.1)
        for name in plans[0]:
            values = []
            for z, pool in zip(rows, plans):
                ps = pool[name][:3]
                s, cost = portfolio(g, z["a"], ps, 30, w)
                a, b = set(s.support), set(z["y"])
                values.append([int(ps[0] == z["plan"]), int(a == b),
                               2 * len(a & b) / (len(a) + len(b)), cost, int(bool(a - b))])
            result.setdefault(name, []).append(values)
    scores = {k: np.asarray(v) for k, v in result.items()}
    info["results"] = {}
    for k, a in scores.items():
        delta = a[0, :, 1] - scores["schema"][0, :, 1]
        base = scores["gemma"]
        pair = a[0, :, 1] - base[0, :, 1]
        diff = a[1:, :, 1].mean(0) - base[1:, :, 1].mean(0)
        info["results"][k] = dict(clean=a[0].mean(0).tolist(), drop=a[1:].mean((0, 1)).tolist(),
            unseen=float(a[0, novel, 1].mean()), seen=float(a[0, ~novel, 1].mean()),
            by_hop=[float(x.mean()) for x in np.split(a[0, :, 1], 2)],
            calls=len(requests[k]), unique=len(set(requests[k])),
            gain=int(sum(delta > 0)), loss=int(sum(delta < 0)),
            vs_schema=cluster(delta, idx), vs_gemma=cluster(pair, idx),
            drop_vs_gemma=cluster(diff, idx))
    for k in info["engines"]:
        r = info["engines"][k]["measured"]
        assert np.allclose(np.array(r["mean"])[[0,2,5]], scores[k][0].mean(0)[:3])
        assert r["calls"] == info["results"][k]["unique"]
    reports = info["results"]
    rate = reports["joint"]["calls"] / reports["gemma"]["calls"]
    info["uniform_em"] = reports["schema"]["clean"][1] + rate * (
        reports["guard"]["clean"][1] - reports["schema"]["clean"][1])
    put(R + "confirm.json", info)
    print(info["results"]["joint"])


if __name__ == "__main__":
    run()
