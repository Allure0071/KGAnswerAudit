"""Choose Gemma format using development questions only."""
import random

from kgaudit.engine import digest, graph
from kgaudit.prepare import OUT, get, lines, put, root
from .panel import evaluation
from .rerank import MODELS, api, decide
from .study import R


def warm(model):
    decide("Other films by the same director as []?",
           [["movie", "director", "movie"], ["movie", "writer", "movie"]],
           model, "plain")
    entry = next(x for x in api("ps")["models"] if x["name"] == MODELS[model])
    assert entry["size_vram"] > 0
    assert entry["digest"] == get(R + "new_" + model + ".json")["engine"]["digest"]
    return {k: entry[k] for k in ("digest", "name", "size_vram")}


def dev():
    rows = get(OUT / "dev_panel.json")
    rng = random.Random(820)
    return rng.sample(rows[:600], 120) + rng.sample(rows[600:], 120)


if __name__ == "__main__":
    g = graph(lines(root() / "kb.txt"))
    rows = dev()
    engine = warm("gemma")
    scores = {}
    for cfg in ("plain", "main"):
        scores[cfg] = evaluation(g, rows, "gemma", cfg, "choose")[0]
        print(scores[cfg], flush=True)
    best = max(scores, key=lambda k: (scores[k]["mean"][2], scores[k]["mean"][0],
                                      -scores[k]["invalid"]))
    put(R + "calibration.json", dict(engine=engine, config=best, dev=scores,
                                     ids=digest("|".join(z["uid"] for z in rows))))
    if best != "plain":
        evaluation(g, get(OUT / "new_panel.json"), "gemma", best, "new")
    print("Selected", best)
