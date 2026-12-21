"""Paired counts and sensitivity to repeated masked texts."""

import numpy as np

from kgaudit.engine import graph
from kgaudit.prepare import OUT, get, lines, put, root

from .combined import orders
from .rerank import MODELS
from .search import portfolio
from .study import R


def cluster(y, groups):
    sums = np.bincount(groups, weights=y)
    counts = np.bincount(groups)
    ids = np.random.default_rng(13).integers(len(counts), size=(2000, len(counts)))
    draws = sums[ids].sum(1) / counts[ids].sum(1)
    return np.quantile(draws, [0.025, 0.975]).tolist()


def run():
    rows = get(OUT / "new_panel.json")
    cfg = get(R + "selection.json")["config"]
    g = graph(lines(root() / "kb.txt"))
    w = get(R + "policy.json")["ga"]
    groups, idx = np.unique([z["key"] for z in rows], return_inverse=True)
    out = {"clusters": len(groups)}
    for model in ["schema", *MODELS]:
        correct = []
        for z, paths in zip(rows, orders(rows, cfg, model)):
            s, _ = portfolio(g, z["a"], paths, 30, w)
            correct.append(
                [int(paths[0] == z["plan"]), int(set(s.support) == set(z["y"]))]
            )
        x = np.array(correct)
        if model == "schema":
            reference = x
            continue
        delta = x - reference
        out[model] = [
            dict(
                gain=int(sum(d == 1)),
                loss=int(sum(d == -1)),
                cluster_ci=cluster(d, idx),
            )
            for d in delta.T
        ]
        assert np.array_equal(np.load(OUT / (model + "_paired.npy"))[:, [0, 2]], x)
    put(R + "paired.json", out)
    print(out)


if __name__ == "__main__":
    run()
