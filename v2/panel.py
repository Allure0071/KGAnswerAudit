"""Extension study. Use one Qwen-selected configuration across all three models."""

import json
import random
import sys

import numpy as np

from kgaudit.engine import digest, graph
from kgaudit.prepare import OUT, get, lines, put, root

from .rerank import MODELS, VARIANTS, api, candidates, decide
from .search import portfolio
from .study import R, ci


def evaluation(g, rows, model, config, folder):
    w = get(R + "policy.json")["ga"]
    path = OUT / (folder + "_" + model + "_" + config + ".json")
    cache = get(path) if path.exists() else {}
    values = []
    used = {}
    for z in rows:
        opts = candidates(z["ids"], z["types"], config)
        idx = 0
        if model not in ("raw", "schema") and len(opts) > 1:
            key = digest(json.dumps([z["key"], opts]))
            if key not in cache:
                cache[key] = decide(z["key"], opts, model, config)
                if len(cache) % 25 == 0:
                    print(model, config, len(cache), flush=True)
                    put(path, cache)
            used[key] = cache[key]
            idx = cache[key][0]
        ordered = [opts[idx]] + opts[:idx] + opts[idx + 1 :]
        s, cost = portfolio(g, z["a"], ordered[:3], 30, w)
        y = set(z["y"])
        pred = set(s.support)
        values.append(
            [
                int(ordered[0] == z["plan"]),
                int(z["plan"] in ordered[:3]),
                int(pred == y),
                len(y & pred) / len(y),
                cost,
                2 * len(y & pred) / (len(y) + len(pred)),
                int(z["plan"] in opts),
            ]
        )
    if cache:
        put(path, cache)
    a = np.array(values)
    info = dict(n=len(rows), mean=a.mean(0).tolist(), calls=len(used))
    if used:
        data = np.array(list(used.values()))
        info.update(
            tokens=data[:, 1:3].sum(0).tolist(),
            ms=np.percentile(data[:, 3], [50, 95]).tolist(),
            invalid=int(data[:, 4].sum()),
        )
    return info, a


def run(model, part):
    g = graph(lines(root() / "kb.txt"))
    rows = get(OUT / (part + "_panel.json"))
    if part == "dev":
        rng = random.Random(555)
        rows = rng.sample(rows[:600], 30) + rng.sample(rows[600:], 30)
    report = dict(n=len(rows), ids=digest("|".join(z["uid"] for z in rows)))
    if model in MODELS:
        print("loading", model, flush=True)
        decide(
            "Which films share a director with []?",
            [["movie", "director", "movie"], ["movie", "writer", "movie"]],
            model,
            "main",
        )
        status = next(x for x in api("ps")["models"] if x["name"] == MODELS[model])
        report["engine"] = {
            k: status[k]
            for k in ["name", "size", "size_vram", "digest", "context_length"]
        }
        print(report, flush=True)
        assert status["size_vram"] > 0
    if part == "dev":
        for config in VARIANTS:
            report[config] = evaluation(g, rows, model, config, part)[0]
            print(config, report[config], flush=True)
        # Online latency bound excludes thinking. Select by EM, then top-1,
        # then smaller candidate count, breaking remaining ties by preset order.
        if model == "q35":
            eligible = [
                k for k in VARIANTS if not VARIANTS[k][-1] and not report[k]["invalid"]
            ]
            best = max(
                eligible,
                key=lambda k: (
                    report[k]["mean"][2],
                    report[k]["mean"][0],
                    -VARIANTS[k][0],
                ),
            )
            put(
                R + "selection.json",
                dict(config=best, dev=report["ids"], settings=VARIANTS[best]),
            )
    else:
        config = get(R + "selection.json")["config"]
        report["config"] = config
        report["e5"], ref = evaluation(g, rows, "raw", "open", part)
        report["schema"], base = evaluation(g, rows, "schema", config, part)
        report["selected"], matrix = evaluation(g, rows, model, config, part)
        for name, cmp in [("vs_e5", ref), ("vs_filter", base)]:
            report[name] = [ci(matrix[:, i] - cmp[:, i]) for i in (0, 2)]
        report["hop"] = [m.mean(0).tolist() for m in np.split(matrix, 2)]
        np.save(OUT / (model + "_paired.npy"), matrix)
        print(report, flush=True)
    put(R + part + "_" + model + ".json", report)
    api("generate", dict(model=MODELS[model], keep_alive=0, stream=False))


if __name__ == "__main__":
    run(*sys.argv[1:])
