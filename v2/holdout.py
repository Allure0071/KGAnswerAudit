"""Build the extension once. Exclude both earlier cohorts and their entity keys."""

import random

import numpy as np

from kgaudit.engine import digest, enumerate_all, graph, parse, relations
from kgaudit.prepare import OUT, get, lines, put, root

from .ntm import ntm
from .semantic import Encoder, corpus, normalize, soft


def sample(g, fresh=False):
    banned = set(get("configs/exclude.json"))
    banned.update(
        digest(parse(r.split("\t")[0])[0])
        for r in lines(root() / "2-hop/qa_dev.txt")
        if r.startswith("which movies have the same director of [")
    )
    for folder in [OUT, OUT / "v1"]:
        for part in ["train", "dev", "test"]:
            banned.update(digest(z["a"]) for z in get(folder / (part + ".json")))
    plans = get(OUT / "plans.json")
    if fresh:
        banned.update(digest(z["a"]) for z in get(OUT / "new_panel.json"))
    if fresh == "budget":
        banned.update(digest(z["a"]) for z in get(OUT / "blind_panel.json"))
    if fresh == "audit23":
        for part in ("blind", "tune22", "final22"):
            banned.update(digest(z["a"]) for z in get(OUT / (part + "_panel.json")))
    seed, target = {
        "audit23": (230431, 250),
        "budget": (220431, 700),
        True: (122123, 500),
        False: (122122, 500),
    }[fresh]
    rng = random.Random(seed)
    for h in "23":
        data = lines(root() / f"{h}-hop/qa_test.txt")
        paraphrase = lines(OUT / (h + "qa_test.txt"))
        assert len(data) == len(paraphrase)
        indices = list(range(len(data)))
        rng.shuffle(indices)
        count = 0
        for i in indices:
            q, y = data[i].split("\t")
            a, k = parse(q)
            if digest(a) in banned or k not in plans:
                continue
            p = plans[k]
            if enumerate_all(g, a, p) != set(y.split("|")):
                continue
            question, answers = paraphrase[i].split("\t")
            entity, key = parse(question)
            assert entity == a and set(answers.split("|")) == set(y.split("|"))
            banned.add(digest(a))
            yield {
                "uid": ("blind" if fresh else "new") + f"-{h}-{i}",
                "key": key,
                "a": a,
                "y": sorted(set(y.split("|"))),
                "plan": p,
            }
            count += 1
            if count == target:
                break
        assert count == target


def make(fresh=False):
    g = graph(lines(root() / "kb.txt"))
    plans = corpus()[0]
    enc = Encoder()
    model = np.load(OUT / "semantic.npz")
    if fresh == "audit23":
        parts = [(fresh, list(sample(g, fresh)))]
    elif fresh == "budget":
        pool = list(sample(g, "budget"))
        for z in pool:
            z["uid"] = z["uid"].replace("blind-", "budget-")
        parts = [
            ("tune22", pool[:200] + pool[700:900]),
            ("final22", pool[200:700] + pool[900:]),
        ]
    elif fresh:
        parts = [("blind", list(sample(g, True)))]
    else:
        parts = [("dev", list(ntm("dev"))), ("new", list(sample(g)))]
    for part, rows in parts:
        keys = [r["key"] for r in rows]
        score = normalize((enc(keys) - model["center"]) @ model["W"]) @ model["bank"].T
        for z, s in zip(rows, score):
            z["ids"] = [plans[i] for i in np.argsort(-s)[:10]]
            z["types"] = [
                r for r in sorted({relations(p)[0] for p in plans}) if (z["a"], r) in g
            ]
            z["margin"] = float(
                -np.diff(sorted(soft(s[None], 0.1)[0], reverse=True)[:2])[0]
            )
        put(OUT / (part + "_panel.json"), rows)
        print(part, len(rows), len(set(keys)), digest("|".join(z["uid"] for z in rows)))


if __name__ == "__main__":
    make()
