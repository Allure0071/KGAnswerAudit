"""Frozen paired replay and selective risk audit. Export aggregate data only."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from kgaudit.engine import digest, graph
from kgaudit.prepare import get, lines, put, root

from .paired import cluster
from .study import R, features
from .train_budget import W, execute, labels, load, plans, predict


def reliability(records):
    """Ten equal-width bins, with probability 1 in the final bin."""
    if not records:
        return {"n": 0}
    p, y = np.asarray(records).T
    bins = np.minimum((10 * p).astype(int), 9)
    curve = [
        [int(mask.sum()), float(p[mask].mean()), float(y[mask].mean())]
        for mask in (bins == i for i in range(10))
        if mask.any()
    ]
    return {
        "n": len(y),
        "rate": float(y.mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": sum(n * abs(a - b) for n, a, b in curve) / len(y),
        "curve": curve,
        "auc": float(roc_auc_score(y, p)) if y.min() != y.max() else None,
        "ap": float(average_precision_score(y, p)) if y.max() else None,
    }


def shifts(delta):
    """Attribute paired changes by realized read difference."""
    out = []
    for sign in (-1, 0, 1):
        d = delta[np.sign(delta[:, 2]) == sign]
        out.append(
            {
                "n": len(d),
                "wins": int(sum(d[:, 0] > 0)),
                "losses": int(sum(d[:, 0] < 0)),
                "total": d.sum(0).tolist(),
            }
        )
    return out


def run(part):
    """Reuse the same plans across masks and budgets; bootstrap questions by wording."""
    policy = get(R + "policy.json")
    model = get(R + "budget_policy.json")
    rows = list(plans(load(part), model))
    ids = digest("|".join(z["uid"] for z, _ in rows))
    old = part == "final22"
    source = get(R + ("budget_test.json" if old else "audit_engine.json"))
    assert ids == source["ids"]
    keys, idx = np.unique([z["key"] for z, _ in rows], return_inverse=True)
    result = {"n": len(rows), "ids": ids, "clusters": len(keys), "risk": {}}
    raw = lines(root() / "kb.txt")
    for rate in [0, 10, 5, 20] if old else [0, 10]:
        values, scores, stages = [], [], {10: [], 30: []}
        for seed in range(610, 615) if rate else [0]:
            g = graph(raw, seed, rate / 100)
            paired = []
            for z, ps in rows:
                pair = []
                for cap in (None, 100):
                    s, c, log = execute(g, z["a"], ps, W, model, cap)
                    pair.append([*labels(s, z), c])
                    if cap is None and s.support and c <= 30:
                        # The app emits a numeric score only under this condition.
                        item = (
                            predict(policy["risk"], features(s)),
                            int(bool(set(z["y"]) - set(s.support))),
                        )
                        scores.append(item)
                        stages[log[-1][0]].append(item)
                paired.append(pair)
            values.append(paired)
        data = np.mean(values, axis=0)
        delta = data[:, 0] - data[:, 1]
        if rate in (0, 10):
            key = "clean" if not rate else "drop"
            result[key] = {
                "means": data.mean(0).tolist(),
                "delta": delta.mean(0).tolist(),
                "ci": [cluster(v, idx) for v in delta.T],
            }
            if old:
                for j, name in enumerate(["joint", "100"]):
                    np.testing.assert_allclose(
                        data[:, j].mean(0),
                        source["results"][name][key][:3],
                        atol=1e-10,
                        rtol=0,
                    )
        if not rate:
            result["shifts"] = shifts(delta)
        result["risk"][str(rate)] = {
            "total": len(rows) * len(values),
            "all": reliability(scores),
            "stages": {str(k): reliability(v) for k, v in stages.items()},
        }
        print(part, rate, len(scores), flush=True)
    put(R + ("audit_final22.json" if old else "audit_replication.json"), result)


def development():
    """Replay development thresholds without changing either gate."""
    model = get(R + "budget_policy.json")
    rows = list(plans(load("tune22"), model))
    g = graph(lines(root() / "kb.txt"))
    curves = []
    for t in get(R + "budget_dev.json")["frontier"]:
        trial = dict(model, threshold=t["threshold"])
        logs = [execute(g, z["a"], ps, W, trial)[2] for z, ps in rows]
        np.testing.assert_allclose(np.mean([l[-1][1] for l in logs]), t["cost"])
        curves.append(dict(t, early=sum(l[-1][-1] == "low" for l in logs) / len(rows)))
    fixed = []
    for cap in (10, 30, 60, 100, 200, 300):
        a = []
        for z, ps in rows:
            s, c, _ = execute(g, z["a"], ps, W, model, cap)
            a.append([c, *labels(s, z)])
        fixed.append(np.mean(a, axis=0).tolist())
    put(R + "audit_dev.json", {"curves": curves, "fixed": fixed})


if __name__ == "__main__":
    import sys

    if "dev" in sys.argv:
        development()
    for part in ("final22", "audit23"):
        if part in sys.argv:
            run(part)
