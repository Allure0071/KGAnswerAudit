"""Create topic-disjoint split manifests without copying raw input."""

import collections
import hashlib
import json
import random
from pathlib import Path

from kgaudit.engine import digest, enumerate_all, graph, parse

OUT = Path("local")


def root():
    return Path((OUT / "source.txt").read_text(encoding="utf8").strip())


def lines(p):
    return p.read_text(encoding="utf8").splitlines()


def put(p, obj):
    Path(p).write_text(
        json.dumps(obj, ensure_ascii=False, sort_keys=True), encoding="utf8"
    )


def get(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def prepare():
    data = root()
    g = graph(lines(data / "kb.txt"))
    templates = {}
    for h in (2, 3):
        base = data / f"{h}-hop"
        for row, label in zip(
            lines(base / "qa_train.txt"), lines(base / "qa_train_qtype.txt")
        ):
            q = row.split("\t")[0]
            key = parse(q)[1]
            templates.setdefault(key, collections.Counter())[label] += 1
    plans = {
        k: next(iter(v)).split("_to_") for k, v in templates.items() if len(v) == 1
    }
    put(OUT / "plans.json", plans)
    blocked = set(get("configs/exclude.json"))
    for row in lines(data / "2-hop/qa_dev.txt"):
        if row.startswith("which movies have the same director of ["):
            blocked.add(digest(parse(row.split("\t")[0])[0]))
    for part in ("train", "dev", "test"):
        blocked.update(digest(z["a"]) for z in get(Path("local/v1") / (part + ".json")))
    audit = {
        "templates": len(plans),
        "ambiguous": len(templates) - len(plans),
        "excluded_keys": len(blocked),
    }
    rng = random.Random(20261221)
    for part, n in [("test", 2000), ("dev", 1200), ("train", 4000)]:
        selected = []
        for h in (2, 3):
            pool = collections.defaultdict(list)
            stats = collections.Counter()
            for i, row in enumerate(lines(data / f"{h}-hop/qa_{part}.txt")):
                q, y = row.split("\t")
                a, k = parse(q)
                stats["raw"] += 1
                if digest(a) in blocked:
                    stats["excluded"] += 1
                elif k not in plans:
                    stats["unknown"] += 1
                else:
                    pool[tuple(plans[k])].append(
                        [f"{part}-{h}-{i}", q, sorted(set(y.split("|")))]
                    )
            for bucket in pool.values():
                rng.shuffle(bucket)
            families = sorted(pool)
            while stats["kept"] < n // 2 and any(pool.values()):
                rng.shuffle(families)
                for plan in families:
                    if stats["kept"] >= n // 2:
                        break
                    while pool[plan]:
                        uid, q, y = pool[plan].pop()
                        a, k = parse(q)
                        if digest(a) in blocked:
                            stats["repeat"] += 1
                            continue
                        if enumerate_all(g, a, plan) != set(y):
                            stats["mismatch"] += 1
                            continue
                        blocked.add(digest(a))
                        selected.append(dict(uid=uid, q=q, y=y, a=a, plan=plan))
                        stats["kept"] += 1
                        stats["multi"] += int(len(y) > 1)
                        break
            audit[f"{part}{h}"] = stats
        put(OUT / f"{part}.json", selected)
    audit["inputs"] = {
        str(p.relative_to(data).as_posix()): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in data.rglob("*.txt")
    }
    print(audit)
    put("reproduction/v2/split.json", audit)


if __name__ == "__main__":
    prepare()
