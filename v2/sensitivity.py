"""Post-hoc cost stress test. Does not change the web policy."""
import numpy as np
from kgaudit.prepare import get, put, root, lines
from kgaudit.engine import graph
from .budget import execute, review
from .router import promote
from .train_budget import R, W, labels, load


def run():
    model = get(R+"budget_policy.json")
    dev = get(R+"budget_dev.json")
    g = graph(lines(root()/"kb.txt"))
    rows = load("final22")
    results = []
    for allowed in [16, 17, 18, 19, 20]:
        chosen = max((r for r in dev["frontier"] if r["cost"] <= allowed),
                     key=lambda a:(a["em"], a["f1"], -a["cost"]))
        gate = next(r for r in dev["grid"] if r["method"]=="split" and r["calls"]==40)
        trial = dict(model, threshold=chosen["threshold"], cut=gate["cut"])
        values = []
        for z, opts, i in rows:
            call = review(z["key"], opts, z["margin"], trial)
            ps = promote(opts, i, z["key"]) if call else opts
            s, cost, _ = execute(g, z["a"], ps[:3], W, trial)
            values.append([int(call),cost,*labels(s,z)])
        a = np.asarray(values)
        results.append(dict(allowed=allowed, dev=chosen, calls=int(sum(a[:,0])),
                            cost=float(a[:,1].mean()), em=float(a[:,2].mean()),
                            three=float(a[500:,2].mean())))
    put(R+"budget_sensitivity.json",results)
    print([(v["allowed"],v["calls"],v["cost"],v["em"],v["three"]) for v in results])


if __name__ == "__main__":
    run()
