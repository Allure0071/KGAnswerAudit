"""Frozen multilingual E5 + supervised metric projection, local GPU only."""

import hashlib
import os
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score

from kgaudit.engine import graph, parse
from kgaudit.prepare import get, lines, put, root

from .language import Linker, challenges, phrase, unsupported
from .search import portfolio

R = "reproduction/v2/"


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


class Encoder:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.t = torch
        path = os.environ["E5_PATH"]
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.net = AutoModel.from_pretrained(path, local_files_only=True).eval().cuda()

    def __call__(self, items):
        t = self.t
        out = []
        with t.inference_mode():
            for i in range(0, len(items), 64):
                b = self.tok(
                    ["query: " + x for x in items[i : i + 64]],
                    padding=True,
                    truncation=True,
                    max_length=96,
                    return_tensors="pt",
                ).to("cuda")
                h = self.net(**b).last_hidden_state
                mask = b.attention_mask.unsqueeze(-1)
                out.append(((h * mask).sum(1) / mask.sum(1)).cpu().numpy())
        return normalize(np.concatenate(out))


def fit(x, y):
    import torch as t

    t.manual_seed(44)
    h = t.tensor(x, device="cuda")
    y = t.tensor(y, device="cuda", dtype=t.long)
    layer = t.nn.Linear(x.shape[1], 128, bias=False, device="cuda")
    optim = t.optim.AdamW(layer.parameters(), lr=0.002)
    same = y[:, None] == y
    pos = same & ~t.eye(len(y), device="cuda", dtype=t.bool)
    for _ in range(100):
        z = t.nn.functional.normalize(layer(h))
        sim = z @ z.T
        hard = sim.masked_fill(same, -2).max(1).values
        good = (sim * pos).sum(1) / pos.sum(1)
        loss = (hard - good + 0.25).relu().mean() - good.mean() * 0.1
        optim.zero_grad()
        loss.backward()
        optim.step()
    return layer.weight.detach().cpu().numpy().T


def proto(x, y):
    return normalize(np.stack([x[y == i].mean(0) for i in range(36)]))


def soft(score, temp):
    exp = np.exp((score - score.max(axis=1, keepdims=True)) / temp)
    return exp / exp.sum(1, keepdims=True)


def corpus():
    templates = get("local/plans.json")
    plans = sorted(set(map(tuple, templates.values())))
    for p in plans:
        for style in ["train", "cntrain", "cn2"]:
            templates[phrase(p, style).lower()] = p
    return (
        plans,
        list(templates),
        np.array([plans.index(tuple(p)) for p in templates.values()]),
    )


def run(fit_only=False):
    enc = Encoder()
    plans, train, labels = corpus()
    x = enc(train)
    center = x.mean(0)
    raw = proto(x, labels)
    W = fit(normalize(x - center), labels)

    def project(h):
        return normalize((h - center) @ W)

    bank = proto(project(x), labels)
    tf = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True)
    base = proto(tf.fit_transform(train).toarray(), labels)
    # Temperature selected on vanilla dev topics with shared templates (no test rewrites).
    dev = get("local/dev.json")
    keys = [parse(z["q"])[1] for z in dev]
    target = [plans.index(tuple(z["plan"])) for z in dev]
    logits = project(enc(keys)) @ bank.T
    temp = min(
        [0.02, 0.05, 0.1, 0.2, 0.4],
        key=lambda t: (
            -np.log(soft(logits, t)[np.arange(len(dev)), target] + 1e-12).mean()
        ),
    )
    np.savez("local/semantic.npz", W=W, center=center, bank=bank, temp=temp)
    if fit_only:
        return
    g = graph(lines(root() / "kb.txt"))
    linker = Linker({a for a, r in g})
    cases = challenges()
    old = {z["a"]: z for z in get("local/v1/test.json")}
    for text, _ in get("local/v1/probes.json")[:60]:
        a, k = parse(text)
        cases.append(dict(**old[a], text=text, kind="old", masked=k))
    found = [linker(z["text"]) for z in cases]
    words = [k or "" for a, k in found]
    t = time.perf_counter()
    h = enc(words)
    ms = 1000 * (time.perf_counter() - t) / len(words)
    scores = project(h) @ bank.T
    p = soft(scores, temp)
    llm = get("local/llm.json")
    exact = get("local/plans.json")
    weights = get(R + "policy.json")["ga"]
    results = {}
    rows = []
    for method, S in [
        ("exact", scores),
        ("tfidf", tf.transform(words) @ base.T),
        ("e5", h @ raw.T),
        ("contrast", scores),
        ("qwen", scores),
        ("hybrid", scores),
    ]:
        output = []
        for i, z in enumerate(cases):
            a, k = found[i]
            ids = np.argsort(-S[i])[:3]
            paths = [plans[j] for j in ids]
            margin = float(p[i, ids[0]] - p[i, ids[1]])
            gold = tuple(z["plan"])
            if not a or unsupported(k):
                paths = []
            elif method == "exact":
                paths = [tuple(exact[k])] if k in exact else []
            elif method in ("qwen", "hybrid"):
                if method == "qwen":
                    ans = llm.get(k, [None])[0]
                    paths = [tuple(ans)] if ans else []
                elif k in exact:
                    paths = [tuple(exact[k])]
                elif margin < 0.35 and k in llm:
                    ans = llm[k][0]
                    if ans and tuple(ans) in paths:
                        paths.sort(key=lambda x: x != tuple(ans))
            if method == "qwen" and z["kind"] == "old":
                continue
            valid = z["kind"] not in ("ood", "ambiguous")
            top = bool(paths and paths[0] == gold and a == z["a"])
            em = rec = cost = 0
            if paths and valid:
                s, cost = portfolio(g, a, paths, 30, weights)
                em = int(set(s.support) == set(z["y"]))
                rec = len(set(s.support) & set(z["y"])) / len(z["y"])
            output.append(
                (
                    z["kind"],
                    a == z["a"],
                    top if valid else not paths,
                    valid and gold in paths and a == z["a"],
                    em,
                    rec,
                    cost,
                    plans.index(gold),
                    plans.index(paths[0]) if paths else -1,
                )
            )
            if method == "hybrid" and valid and z["kind"] != "old":
                rows.append(
                    dict(
                        a=a,
                        paths=paths,
                        margin=margin,
                        y=z["y"],
                        kind=z["kind"],
                        correct=top,
                    )
                )

        def summary(data):
            return dict(
                n=len(data),
                values=np.mean([x[1:7] for x in data], axis=0).tolist(),
                f1=f1_score(
                    [x[7] for x in data],
                    [x[8] for x in data],
                    average="macro",
                    labels=list(range(36)),
                    zero_division=0,
                ),
            )

        results[method] = {
            kind: summary([x for x in output if x[0] == kind])
            for kind in sorted(set(x[0] for x in output))
        }
        results[method]["all"] = summary(
            [x for x in output if x[0] not in ("old", "ood", "ambiguous")]
        )
        print(method, results[method]["all"], flush=True)
    results["meta"] = dict(
        gpu=enc.t.cuda.get_device_name(),
        torch=enc.t.__version__,
        peak=enc.t.cuda.max_memory_allocated(),
        batch_ms=ms,
        temp=temp,
        prompts=len(llm),
        llm_ms=np.percentile([v[-1] for v in llm.values()], [50, 95]).tolist(),
        tokens=np.sum([v[1:3] for v in llm.values()], axis=0).tolist(),
        templates=len(set(z["masked"] for z in cases[:400])),
        overlap=len(set(z["masked"] for z in cases[:400]) & set(train)),
        hash=hashlib.sha256(Path("local/semantic.npz").read_bytes()).hexdigest(),
    )
    put("local/semantic_eval.json", rows)
    put(R + "semantic.json", results)


if __name__ == "__main__":
    import sys

    run("--fit-only" in sys.argv)
