"""Verify the reported policies from fresh snapshot traversal, without score joins."""

import math
from .prepare import get, root, OUT, lines, put
from .engine import Search, graph
from .risk import score, vector


def verify():
    facts = lines(root() / "kb.txt")
    questions = get(OUT / "test.json")
    pack = get("configs/models.json")
    m = pack["models"]["full"]
    report = get("reproduction/results.json")
    summary = {}
    scores = {(i, p, k): s for i, p, k, s in get(OUT / "scores.json")}
    counts = []
    for k in range(300, 305):
        g = graph(facts, k, 0.10)
        eligible = 0
        for i, item in enumerate(questions):
            s = Search(g, item["a"], item["plan"]).run(30)
            pred = set(s.support)
            gold = set(item["y"])
            assert pred <= gold
            cut = bool(s.queue)
            high = cut
            if pred and not cut:
                r = score(vector(s, pack["families"]), m)
                assert math.isclose(r, scores[i, 10, k], abs_tol=1e-12)
                high = r > m["threshold"]
            for key, alert, suppress in [
                ("nonempty", False, False),
                ("progress", cut, False),
                ("strict", cut, True),
                ("binary", high, True),
                ("graded", high, False),
            ]:
                a = summary.setdefault(
                    key,
                    dict.fromkeys(
                        [
                            "normal",
                            "warn",
                            "refused",
                            "correct",
                            "extra",
                            "lost",
                            "retained",
                        ],
                        0,
                    ),
                )
                action = (
                    "refused"
                    if not pred or (suppress and alert)
                    else "warn"
                    if alert
                    else "normal"
                )
                a[action] += 1
                if pred == gold:
                    a[
                        {"normal": "correct", "refused": "lost", "warn": "extra"}[
                            action
                        ]
                    ] += 1
                if action != "refused":
                    a["retained"] += len(pred) / len(gold)
            s.run()
            if s.support:
                eligible += 1
                assert math.isclose(
                    score(vector(s, pack["families"]), m),
                    scores[i, 10, k],
                    abs_tol=1e-12,
                )
        counts.append(eligible)
    for key, a in summary.items():
        a["retained"] /= 5 * len(questions)
        a["risk"] = 1 - a["correct"] / a["normal"]
        for field, value in a.items():
            assert math.isclose(value, report["policies"][key][field], abs_tol=1e-12), (
                key,
                field,
            )
    assert sum(counts) == report["n"]
    put(
        "reproduction/policy_check.json",
        dict(
            nonempty_by_seed=counts,
            pairs=len(questions) * 5,
            conditions_checked=sorted(summary),
        ),
    )
    print(counts, "all policy fields verified")


if __name__ == "__main__":
    verify()
