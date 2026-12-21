"""Fit on previously inspected extension, select a call budget on dev only."""
import json
import numpy as np

from kgaudit.engine import digest, graph
from kgaudit.prepare import OUT, get, lines, put, root
from .calibrate import dev
from .rerank import candidates
from .router import features, promote
from .search import portfolio
from .study import R


def options(rows, part, model, cfg):
    cache = get(OUT / f"{part}_{model}_{cfg}.json")
    for z in rows:
        opts = candidates(z["ids"], z["types"], cfg)
        i = 0
        if len(opts) > 1:
            i = cache[digest(json.dumps([z["key"], opts]))][0]
        yield opts, i


def design(g, rows, part, cfg):
    w = get(R + "policy.json")["ga"]
    x, y = [], []
    for z, (opts, i) in zip(rows, options(rows, part, "gemma", cfg)):
        if len(opts) == 1:
            continue
        x.append(features(z["key"], opts, z["margin"]))
        correct = []
        for paths in (opts, promote(opts, i, z["key"])):
            s, _ = portfolio(g, z["a"], paths[:3], 30, w)
            correct.append(int(set(s.support) == set(z["y"])))
        y.append(correct[1] - correct[0])
    return np.asarray(x), np.asarray(y)


if __name__ == "__main__":
    cfg = get(R + "calibration.json")["config"]
    history = get(OUT / "new_panel.json")
    rows = dev()
    g = graph(lines(root() / "kb.txt"))
    x, y = design(g, history, "new", cfg)
    reg = np.eye(x.shape[1]) * 5
    reg[0, 0] = 0
    weights = np.linalg.solve(x.T @ x + reg, x.T @ y).tolist()
    dx, dy = design(g, rows, "choose", cfg)
    scores = dx @ weights
    grid = []
    for q in (0.9, 0.8, 0.7, 0.6, 0.5):
        cut = float(np.quantile(scores, q)) - 1e-10
        selected = scores >= cut
        grid.append(dict(cut=cut, calls=int(selected.sum()), gain=int(dy[selected].sum())))
    winner = max(grid, key=lambda r: (r["gain"], -r["calls"]))
    policy = dict(weights=weights, config=cfg, cut=winner["cut"], grid=grid,
                  eligible=[len(x), len(dx)], train=digest("|".join(z["uid"] for z in history)))
    put(R + "router.json", policy)
    print(cfg, grid)
