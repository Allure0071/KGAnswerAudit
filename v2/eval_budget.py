"""Fixed protocol with paired, topic-level outcomes and masked-text intervals."""
import json
from collections import Counter
import numpy as np

from kgaudit.engine import digest, graph
from kgaudit.prepare import get, put, lines, OUT, root
from .budget import CAPS, execute, review
from .freeze import options
from .paired import cluster
from .router import promote, route
from .search import portfolio
from .study import R
from .train_budget import W, labels, load


def compare():
    model = get(R + "budget_policy.json")
    capture = get(R + "budget_models.json")
    assert capture["policy"] == digest(json.dumps(model, sort_keys=True))
    old = get(R + "router.json")
    rows = load("final22")
    topics = [z for z, _, _ in rows]
    assert capture["ids"] == digest("|".join(z["uid"] for z in topics))
    past = {r["key"] for name in ("new", "blind", "tune22")
            for r in get(OUT / (name + "_panel.json"))}
    novel = np.array([z["key"] not in past for z in topics])
    keys, idx = np.unique([z["key"] for z in topics], return_inverse=True)
    eligible = [j for j, (_, opts, _) in enumerate(rows) if len(opts) > 1]
    chosen = [review(z["key"], o, z["margin"], model) for z, o, _ in rows]
    matched = set(sorted(eligible, key=lambda j: topics[j]["margin"])[:sum(chosen)])
    methods, calls = [], Counter()
    for j, ((z, opts, i), (_, q)) in enumerate(zip(rows, options(topics, "final22", "q35", "plain"))):
        k, m = z["key"], z["margin"]
        flags = dict(e5=False, gemma=len(opts)>1, q35=len(opts)>1,
                     legacy=route(k, opts, m, old), margin=m<=model["margin_cut"] and len(opts)>1,
                     equal=j in matched, joint=chosen[j])
        calls.update(flags)
        methods.append({name: (promote(opts, q if name=="q35" else i,
                        None if name in ("gemma","q35") else k) if flag else opts)[:3]
                        for name, flag in flags.items()})
    raw = lines(root() / "kb.txt")
    scores = {}
    stops = Counter()
    for seed in (0,610,611,612,613,614):
        g = graph(raw, seed, .1 if seed else 0)
        data = {}
        for z, paths in zip(topics, methods):
            cases = {name:(ps,None) for name,ps in paths.items()}
            for cap in CAPS:
                cases[str(cap)] = (paths["joint"],cap)
            cases["hop"] = (paths["joint"],100 if len(paths["joint"][0])==4 else 30)
            cases["v21"] = (paths["legacy"],-30)
            cases["prior100"] = (paths["legacy"],-100)
            cache = {}
            for name, (ps, cap) in cases.items():
                key = (tuple(map(tuple,ps)),cap)
                if key not in cache:
                    if cap and cap < 0:
                        s,cost = portfolio(g,z["a"],ps,-cap,W)
                        log = []
                    else:
                        s,cost,log = execute(g,z["a"],ps,W,model,cap)
                    cache[key] = ([*labels(s,z), cost, int(bool(set(s.support)-set(z["y"]))),
                                   int(ps[0]==z["plan"])],log)
                vector, log = cache[key]
                if seed==0 and name=="joint":
                    stops[str(log[-1][0])+"_"+log[-1][-1]] += 1
                data.setdefault(name,[]).append(vector)
        for name, a in data.items():
            scores.setdefault(name,[]).append(a)
        print("snapshot",seed,flush=True)
    scores = {k:np.array(v) for k,v in scores.items()}
    main = scores["joint"]
    info = dict(n=len(rows), clusters=len(keys), unseen=int(novel.sum()), stops=stops,
                ids=capture["ids"], results={})
    for name, a in scores.items():
        d = main-a
        delta = a[0,:,0]-scores["e5"][0,:,0]
        info["results"][name] = dict(
            clean=a[0].mean(0).tolist(),drop=a[1:].mean((0,1)).tolist(),
            by_hop=[float(v.mean()) for v in np.split(a[0,:,0],2)],
            calls=int(calls.get(name,calls["legacy" if name in ("v21","prior100") else "joint"])),
            unseen=float(a[0,novel,0].mean()), gains=int(sum(delta>0)), losses=int(sum(delta<0)),
            em_ci=cluster(d[0,:,0],idx), reads_ci=cluster(d[0,:,2],idx),
            drop_ci=cluster(d[1:,:,0].mean(0),idx))
    for lo,hi in zip(CAPS,CAPS[1:]):
        x,y = [scores[str(k)][0] for k in (lo,hi)]
        cost = main[0,:,2].mean()
        if x[:,2].mean() <= cost <= y[:,2].mean():
            rate = float((cost-x[:,2].mean())/(y[:,2]-x[:,2]).mean())
            mix = (1-rate)*x+rate*y
            info["matched"] = dict(lo=lo, hi=hi, rate=rate, clean=mix.mean(0).tolist(),
                                  ci=cluster(main[0,:,0]-mix[:,0],idx))
            break
    put(R+"budget_test.json",info)


if __name__ == "__main__":
    compare()
