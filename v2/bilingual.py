"""Secondary cross-language probe. Reuse the frozen extension configuration."""

import sys

from kgaudit.engine import graph, parse, relations
from kgaudit.prepare import OUT, get, lines, put, root

from .language import Linker, challenges
from .panel import evaluation
from .rerank import MODELS, api
from .study import R


def prepare():
    from .semantic import Encoder, corpus, normalize, np

    g = graph(lines(root() / "kb.txt"))
    link = Linker({a for a, r in g})
    old = {z["a"]: z for z in get(OUT / "v1/test.json")}
    data = [z for z in challenges() if z["kind"] == "zh"]
    for q, _ in get(OUT / "v1/probes.json")[:60]:
        a, k = parse(q)
        data.append(dict(**old[a], kind="old", text=q))
    for z in data:
        a, k = link(z["text"])
        assert a == z["a"]
        z["key"] = k
    net = np.load(OUT / "semantic.npz")
    plans = corpus()[0]
    scores = (
        normalize((Encoder()([z["key"] for z in data]) - net["center"]) @ net["W"])
        @ net["bank"].T
    )
    for z, s in zip(data, scores):
        z["ids"] = [plans[i] for i in np.argsort(-s)[:10]]
        z["types"] = [
            r for r in sorted(set(relations(p)[0] for p in plans)) if (z["a"], r) in g
        ]
    put(OUT / "secondary.json", data)


def run(model):
    config = get(R + "selection.json")["config"]
    data = get(OUT / "secondary.json")
    g = graph(lines(root() / "kb.txt"))
    result = {
        kind: evaluation(
            g, [z for z in data if z["kind"] == kind], model, config, kind
        )[0]
        for kind in ["zh", "old"]
    }
    print(model, result)
    put(R + "secondary_" + model + ".json", result)
    if model in MODELS:
        api("generate", dict(model=MODELS[model], keep_alive=0, stream=False))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        run(sys.argv[1])
