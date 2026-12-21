"""Post-hoc masked-text overlap and performance diagnostics."""

import numpy as np

from kgaudit.engine import graph
from kgaudit.prepare import OUT, get, lines, put, root

from .combined import orders
from .ntm import ntm
from .rerank import MODELS
from .search import portfolio
from .study import R, ci


def run():
    rows = get(OUT / "new_panel.json")
    keys = (
        {z["key"] for z in ntm("test")}
        | {z["key"] for z in ntm("dev")}
        | set(get(OUT / "plans.json"))
    )
    mask = np.array([r["key"] not in keys for r in rows])
    topics = [
        z["a"]
        for folder in [OUT, OUT / "v1"]
        for p in ["dev", "test", "train"]
        for z in get(folder / (p + ".json"))
    ] + [r["a"] for r in rows]
    assert len(set(topics)) == len(topics) == 15400
    g = graph(lines(root() / "kb.txt"))
    m = get(R + "policy.json")
    cfg = get(R + "selection.json")["config"]
    result = dict(
        novel=int(mask.sum()),
        unique=len({r["key"] for r, x in zip(rows, mask) if x}),
        topics=len(topics),
    )
    for name in ["schema", *MODELS]:
        data = []
        for z, ps in zip(rows, orders(rows, cfg, name)):
            s, c = portfolio(g, z["a"], ps, 30, m["ga"])
            data.append([int(ps[0] == z["plan"]), int(set(s.support) == set(z["y"]))])
        a = np.array(data)
        if name == "schema":
            ref = a
        result[name] = dict(
            novel=a[mask].mean(0).tolist(),
            shared=a[~mask].mean(0).tolist(),
            delta=ci((a - ref)[mask, 1]),
        )
    print(result)
    put(R + "overlap.json", result)


if __name__ == "__main__":
    run()
