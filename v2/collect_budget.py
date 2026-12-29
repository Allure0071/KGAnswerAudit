"""Capture the new panel only after the policy file exists."""
import json
from kgaudit.engine import graph, digest
from kgaudit.prepare import OUT, get, put, lines, root
from .calibrate import warm
from .panel import evaluation
from .rerank import api, MODELS
from .study import R


def collect():
    config = get(R + "budget_policy.json")
    rows = get(OUT / "final22_panel.json")
    topics = {z["a"] for d in (OUT, OUT / "v1") for f in ("train", "test", "dev")
              for z in get(d / (f + ".json"))}
    for part in ("new", "blind", "tune22", "final22"):
        cohort = get(OUT / (part + "_panel.json"))
        for z in cohort:
            assert z["a"] not in topics
            topics.add(z["a"])
    assert len(topics) == 17800
    assert [len(z["plan"]) for z in rows] == [3]*500 + [4]*500
    report = dict(topics=len(topics), policy=digest(json.dumps(config, sort_keys=True)),
                  ids=digest("|".join(z["uid"] for z in rows)))
    g = graph(lines(root() / "kb.txt"))
    for m, style in (("gemma", "main"), ("q35", "plain")):
        engine = warm(m)
        measurement = evaluation(g, rows, m, style, "final22")[0]
        report[m] = dict(engine=engine, reference30=measurement)
        api("generate", dict(model=MODELS[m], keep_alive=0, stream=False))
        print(m, measurement["calls"], flush=True)
    put(R + "budget_models.json", report)


if __name__ == "__main__":
    collect()
