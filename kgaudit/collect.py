"""Paired graph interventions and search checkpoints."""

from .prepare import get, put, OUT, root, lines
from .engine import Search, graph, enumerate_all
import sys, json, gzip, time

SEEDS = {"train": 100, "dev": 200, "test": 300}


def collect(part):
    raw = lines(root() / "kb.txt")
    cases = get(OUT / f"{part}.json")
    base = SEEDS[part]
    configs = [(0, 0)] + [
        (p, base + i)
        for p in ([5, 10, 20] if part == "test" else [5, 10])
        for i in range(5)
    ]
    if part == "test":
        configs += [(30, 399)]
    with gzip.open(OUT / f"{part}.jsonl.gz", "wt", encoding="utf8") as log:
        for p, seed in configs:
            g = graph(raw, seed, p / 100, "starred_actors" if seed == 399 else None)
            for i, row in enumerate(cases):
                a, plan = row["a"], row["plan"]
                search = Search(g, a, plan)
                checkpoints = []
                for cap in (10, 30, 100):
                    search.run(cap)
                    checkpoints.append(
                        [len(search.support), search.cost, bool(search.queue)]
                    )
                search.run()
                v = set(search.support)
                assert v.issubset(row["y"])
                if i < 100 or part == "test":
                    assert v == enumerate_all(g, a, plan)
                x = search.features() if v else None
                # Restart with a 10-edge prefix and only 20 additional reads.
                restart = Search(g, a, plan).run(20) if checkpoints[0][2] else search
                record = [
                    i,
                    p,
                    seed,
                    len(row["y"]),
                    len(v),
                    search.cost,
                    x,
                    checkpoints,
                    len(restart.support),
                    restart.cost + (10 if checkpoints[0][2] else 0),
                ]
                log.write(json.dumps(record) + "\n")
            print(part, p, seed, flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        collect(arg)
