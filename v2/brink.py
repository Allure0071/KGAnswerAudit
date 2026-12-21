"""Rule-conditioned diagnostic. One direction bit from the supplied head. No answer IDs in inference."""

import ast
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

from kgaudit.prepare import put


def solve(g, subject, entity, rule):
    body, head = rule.split(" => ")
    _, r, _ = head.split()
    r.split("_")[0]

    a, b = ("?a", "?b") if subject else ("?b", "?a")
    direct = g[entity, r if subject else "~" + r]
    terms = body.split()
    edges = [terms[i : i + 3] for i in range(0, len(terms), 3)]
    nodes = {entity}
    while edges:
        edge = next(e for e in edges if a in (e[0], e[2]))
        edges.remove(edge)
        u, p, v = edge
        if u != a:
            u, p, v = v, "~" + p, u
        nodes = {t for x in nodes for t in g[x, p]}
        a = v
    assert a == b
    return direct, nodes - {entity}


def run(path):
    results = {}
    for kind in ("complete", "incomplete"):
        g = defaultdict(set)
        with open(path / f"knowledge_graph_{kind}.tsv", encoding="utf8") as f:
            for a, r, b in csv.reader(f, delimiter="\t"):
                g[a, r].add(b)
                g[b, "~" + r].add(a)
        with open(path / "test.tsv", encoding="utf8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        for mode in ("direct", "union"):
            em = rec = prec = hard = 0
            for row in rows:
                entity = ast.literal_eval(row["q_entity"])[0]
                head = ast.literal_eval(row["grounding"])[0].split(" => ")[1].split()
                assert entity in (head[0], head[2])
                d, x = solve(
                    g, head[0] == entity, entity, ast.literal_eval(row["rule"])[0]
                )
                y = set(ast.literal_eval(row["a_entity"]))
                h = set(ast.literal_eval(row["hard_answer"]))
                pred = d if mode == "direct" else d | x
                em += pred == y
                rec += len(pred & y) / len(y)
                prec += len(pred & y) / max(1, len(pred))
                hard += len(pred & h) / len(h)
            results[kind + "_" + mode] = dict(
                n=len(rows),
                exact=em,
                recall=rec / len(rows),
                precision=prec / len(rows),
                hard=hard / len(rows),
            )
    results["hashes"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.glob("*.tsv")
    }
    print(results)
    put("reproduction/v2/brink.json", results)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
