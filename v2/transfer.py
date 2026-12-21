"""Aligned NTM evaluation. Semantic uncertainty learned on dev only."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from kgaudit.engine import graph
from kgaudit.prepare import get, lines, put, root

from .ntm import ntm
from .search import portfolio, predict
from .semantic import Encoder, R, corpus, normalize, proto, soft
from .study import ci, features, metrics


def run():
    enc = Encoder()
    plans, train, labels = corpus()
    tf = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True)
    ref = proto(tf.fit_transform(train).toarray(), labels)
    model = np.load("local/semantic.npz")
    policy = get(R + "policy.json")
    exact = get("local/plans.json")
    raw = lines(root() / "kb.txt")
    full = graph(raw)
    results = {}
    for part in ["dev", "test"]:
        rows = list(ntm(part))
        keys = [r["key"] for r in rows]
        score = normalize((enc(keys) - model["center"]) @ model["W"]) @ model["bank"].T
        truth = np.array([plans.index(tuple(z["plan"])) for z in rows])
        if part == "dev":
            temp = min(
                [0.02, 0.05, 0.1, 0.2, 0.4],
                key=lambda t: (
                    -np.log(soft(score, t)[np.arange(len(rows)), truth] + 1e-12).mean()
                ),
            )
        p = soft(score, temp)
        top = np.argsort(-score)[:, :3]
        margins = p[np.arange(len(p)), top[:, 0]] - p[np.arange(len(p)), top[:, 1]]
        paths = [[plans[j] for j in ids] for ids in top]

        def assess(candidates):
            vals = []
            for z, ps in zip(rows, candidates):
                y = set(z["y"])
                if not ps:
                    vals.append([0] * 6)
                    continue
                s, c = portfolio(full, z["a"], ps, 30, policy["ga"])
                pred = set(s.support)
                vals.append(
                    [
                        ps[0] == tuple(z["plan"]),
                        tuple(z["plan"]) in ps,
                        pred == y,
                        len(y & pred) / len(y),
                        c,
                        2 * len(y & pred) / (len(y) + len(pred)),
                    ]
                )
            return np.array(vals)

        if part == "test":
            llm = get("local/ntm_llm.json")
            lm = [[tuple(llm[k][0])] if llm[k][0] else [] for k in keys]
            hybrid = []
            calls = 0
            for i, k in enumerate(keys):
                ps = paths[i].copy()
                if k in exact:
                    ps = [tuple(exact[k])]
                elif margins[i] < 0.35:
                    calls += 1
                    if lm[i] and lm[i][0] in ps:
                        ps.sort(key=lambda x: x != lm[i][0])
                hybrid.append(ps)
            tfids = np.argsort(-(tf.transform(keys) @ ref.T))[:, :3]
            for label, candidates in [
                ("exact", [[tuple(exact[k])] if k in exact else [] for k in keys]),
                ("tfidf", [[plans[j] for j in ids] for ids in tfids]),
                ("single", [ps[:1] for ps in paths]),
                ("contrast", paths),
                ("qwen", lm),
                ("hybrid", hybrid),
            ]:
                val = assess(candidates)
                results[label] = val.mean(0).tolist()
                if label == "contrast":
                    base = val
                if label == "hybrid":
                    results["delta"] = ci(val[:, 0] - base[:, 0])
            results["calls"] = calls
            results["llm"] = [
                len(llm),
                np.percentile([v[-1] for v in llm.values()], [50, 95]).tolist(),
                np.sum([v[1:3] for v in llm.values()], axis=0).tolist(),
            ]
        g = graph(raw, 511 if part == "dev" else 610, 0.1)
        X, Y = [], []
        for i, z in enumerate(rows):
            s, c = portfolio(g, z["a"], paths[i], 30, policy["ga"])
            if s.support:
                X.append(
                    [
                        predict(policy["risk"], features(s)),
                        int(bool(s.queue)),
                        margins[i],
                        int(tuple(s.plan) != paths[i][0]),
                    ]
                )
                Y.append(int(set(s.support) != set(z["y"])))
        X = np.array(X)
        if part == "dev":
            models = [LogisticRegression().fit(X[:, :k], Y) for k in [2, 4]]
            put(
                R + "joint.json",
                dict(
                    temp=temp,
                    coef=models[1].coef_[0].tolist(),
                    bias=models[1].intercept_[0],
                ),
            )
        else:
            for key, k, lr in zip(["struct", "joint"], [2, 4], models):
                results[key] = metrics(lr.predict_proba(X[:, :k])[:, 1], Y)
    put(R + "ntm.json", results)
    print(results)


if __name__ == "__main__":
    run()
