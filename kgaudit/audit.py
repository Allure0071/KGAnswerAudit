"""Post-freeze checks. Does not tune the deployed model."""

import time, random, statistics, sys, tracemalloc, json
from .engine import *
from .prepare import get, put, OUT, root, lines
from .risk import vector, score


def check():
    raw = lines(root() / "kb.txt")
    g = graph(raw, 300, 0.1)
    test = get(OUT / "test.json")
    plans = get(OUT / "plans.json")
    topics = [
        {a["a"] for a in get(OUT / f"{k}.json")} for k in ("train", "dev", "test")
    ]
    assert len(set.union(*topics)) == 7200
    pack = get("configs/models.json")
    m = pack["models"]["full"]
    labels = get("reproduction/results.json")
    for a in labels["models"].values():
        assert abs(a["risk"]["10"]["mean"] - a["curve"][6]) < 1e-12
    assert all(plans[parse(z["q"])[1]] == z["plan"] for z in test)
    latency = []
    extra = []
    for row in test:
        a, p = row["a"], row["plan"]
        s = Search(g, a, p).run(10).run(30)
        b = Search(g, a, p).run(30)
        assert s.queue == b.queue and s.support == b.support and s.cost == b.cost
        extra.append(min(s.cost, 10) if s.cost > 10 else 0)
        s.run()
        assert enumerate_all(g, a, p) == set(s.support)
        if s.support:
            x = s.features()
            assert 0 <= x[-1] <= x[-3] <= x[-2] <= 1
    for _ in range(3):
        for row in test:
            start = time.perf_counter_ns()
            s = Search(g, row["a"], row["plan"]).run(30)
            if not s.queue and s.support:
                score(vector(s, pack["families"]), m)
            latency.append((time.perf_counter_ns() - start) / 1000)
    tracemalloc.start()
    for row in test:
        s = Search(g, row["a"], row["plan"]).run(30)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    # Alternate surface forms, written for this diagnostic, not used by the parser.
    forms = {
        "movie/director/movie": [
            "Other titles by the filmmaker behind []",
            "Name sister films sharing a director with []",
            "Whoever directed [] also directed what else",
            "List other works helmed by the director of []",
            "Give the other screen credits as director for the filmmaker of []",
        ],
        "movie/actor/movie": [
            "What else has the cast of [] appeared in",
            "Find other titles sharing performers with []",
            "Where else can I see a cast member of []",
            "Show films featuring someone from []",
            "In what other movies did the cast of [] perform",
        ],
        "movie/writer/movie": [
            "Name other scripts by the writers of []",
            "Whoever penned [] wrote what other films",
            "Other films credited to a screenwriter of []",
            "List movies sharing a writer with []",
            "What else did the people who wrote [] write",
        ],
    }
    probes = []
    for route, phrases in forms.items():
        examples = [r for r in test if "/".join(r["plan"]) == route][:20]
        for i, z in enumerate(examples):
            q = phrases[i % 5].replace("[]", "[" + z["a"] + "]")
            probes.append([q, plans.get(parse(q)[1]) == z["plan"]])
    for i, z in enumerate(test[:30]):
        q = [
            "What was the budget of [{}]",
            "Who scored the soundtrack of [{}]",
            "How many awards did [{}] win",
        ][i % 3].format(z["a"])
        probes.append([q, parse(q)[1] not in plans])
    put(OUT / "probes.json", probes)
    audit = dict(
        n=len(test),
        probes=len(probes),
        paraphrases=sum(v for _, v in probes[:-30]),
        unsupported=sum(v for _, v in probes[-30:]),
        restart_repeat=statistics.mean(extra),
        p50_us=statistics.median(latency),
        p95_us=sorted(latency)[5699],
        peak_bytes=peak,
    )
    print(audit)
    put("reproduction/audit.json", audit)


if __name__ == "__main__":
    check()
