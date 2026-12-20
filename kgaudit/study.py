"""Training, calibration, paired inference and model comparisons."""

import gzip, json, sys, hashlib
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, average_precision_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from .prepare import OUT, get, put
from .engine import digest
from .risk import score, snapshot_scores

threadpool_limits(limits=1)
families = sorted(set("/".join(r["plan"]) for r in get(OUT / "train.json")))
groups = list(range(9, 9 + len(families)))
spec = {
    "size": [0],
    "family": [0, 1] + groups,
    "basic": list(range(6)) + groups,
    "full": list(range(9)) + groups,
    "no_degree": [0, 1, 5, 6, 7, 8] + groups,
}


def dataset(part):
    cases = get(OUT / f"{part}.json")
    routes = ["/".join(c["plan"]) for c in cases]
    ties = [int(digest(c["uid"])[:10], 16) for c in cases]
    records = [json.loads(l) for l in gzip.open(OUT / f"{part}.jsonl.gz", "rt")]
    rows = [r for r in records if r[4]]
    x = np.array([r[6] + [int(routes[r[0]] == f) for f in families] for r in rows])
    y = np.array([int(r[4] < r[3]) for r in rows])
    idx, p, seed = np.array([r[:3] for r in rows]).T
    return x, y, idx, p, seed, np.array(ties)[idx], records


def fit(x, y, ids, c):
    scale = StandardScaler().fit(x)
    w = 1 / np.bincount(ids)[ids]
    lr = LogisticRegression(C=c, max_iter=500).fit(
        scale.transform(x), y, sample_weight=w
    )
    b = lr.coef_[0] / scale.scale_
    return b, float(lr.intercept_[0] - scale.mean_ @ b)


def train():
    x, y, ids, *_ = dataset("train")
    v, t, j, _, _, ties, _ = dataset("dev")
    cal = j % 2 == 0
    models = {}
    for name, cols in spec.items():
        z = x[:, cols]
        losses = {}
        for c in (0.01, 0.1, 1, 10):
            loss = []
            for a, b in GroupKFold(4).split(z, y, ids):
                w, h = fit(z[a], y[a], ids[a], c)
                loss.append(
                    log_loss(y[b], 1 / (1 + np.exp(-np.clip(z[b] @ w + h, -50, 50))))
                )
            losses[c] = float(np.mean(loss))
        c = min(losses, key=losses.get)
        w, h = fit(z, y, ids, c)
        raw = v[:, cols] @ w + h
        lr = LogisticRegression(C=100).fit(raw[cal, None], t[cal])
        pr = lr.predict_proba(raw[:, None])[:, 1]
        m = dict(
            cols=cols,
            weights=w.tolist(),
            bias=h,
            C=c,
            scale=float(lr.coef_[0, 0]),
            offset=float(lr.intercept_[0]),
            threshold=float(np.quantile(pr[~cal], 0.8)),
            cv=losses,
        )
        models[name] = m
        print(name, c, m["threshold"], flush=True)
    put("configs/models.json", dict(models=models, families=families))
    files = (
        list(Path("kgaudit").glob("*.py"))
        + list(Path("configs").glob("*.json"))
        + list(OUT.glob("*.json"))
    )
    put(
        "reproduction/freeze.json",
        {f.as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    )


def rankrisk(r, y, tie, f=0.8):
    order = np.lexsort((tie, r))
    return float(y[order[: int(len(y) * f)]].mean())


def bootstrap(ids, seed, mask, y, ties, scores):
    # Multiplicity-weighted sorted prefixes avoid refitting in 2,000 replicates.
    orders = []
    for k in range(300, 305):
        a = np.where(mask & (seed == k))[0]
        for name in ["full", "basic"]:
            b = a[np.lexsort((ties[a], scores[name][a]))]
            orders.append((ids[b], y[b]))
    rng = np.random.default_rng(121)
    draws = []
    for _ in range(2000):
        counts = np.bincount(rng.integers(2000, size=2000), minlength=2000)
        rr = []
        for ix, yy in orders:
            n = counts[ix]
            end = np.cumsum(n)
            top = int(0.8 * end[-1])
            pos = end.searchsorted(top)
            rr.append((n[: pos + 1] @ yy[: pos + 1] - (end[pos] - top) * yy[pos]) / top)
        draws.append(np.mean(np.subtract(rr[::2], rr[1::2])))
    return np.quantile(draws, [0.025, 0.975]).tolist()


def evaluate():
    x, y, ids, p, seed, ties, records = dataset("test")
    models = get("configs/models.json")["models"]
    scores = {name: np.array([score(a, m) for a in x]) for name, m in models.items()}
    scores["random"] = np.random.default_rng(505).random(len(y))
    primary = p == 10
    report = {
        "n": int(primary.sum()),
        "prevalence": float(y[primary].mean()),
        "models": {},
    }
    for name, r in scores.items():
        by = {}
        for pct in (0, 5, 10, 20, 30):
            masks = [(p == pct) & (seed == k) for k in np.unique(seed[p == pct])]
            rr = [rankrisk(r[a], y[a], ties[a]) for a in masks]
            by[pct] = dict(mean=float(np.mean(rr)), seeds=rr)
        a = primary
        curve = [
            float(
                np.mean(
                    [
                        rankrisk(r[b], y[b], ties[b], f / 100)
                        for b in (primary & (seed == k) for k in range(300, 305))
                    ]
                )
            )
            for f in range(50, 101, 5)
        ]
        report["models"][name] = dict(
            risk=by,
            curve=curve,
            ap=float(average_precision_score(y[a], r[a])),
            brier=float(np.mean((y[a] - r[a]) ** 2)),
        )
    r = scores["full"]
    report["ci"] = bootstrap(ids, seed, primary, y, ties, scores)
    report["uncalibrated_brier"] = float(
        np.mean(
            (
                np.array([score(z, models["full"], False) for z in x[primary]])
                - y[primary]
            )
            ** 2
        )
    )
    report["coverage_bins"] = [
        [int(b.sum()), float(r[b].mean()), float(y[b].mean())]
        for i in range(10)
        for b in [primary & (r >= i / 10) & (r < (i + 1) / 10)]
        if b.any()
    ]
    report["conditions"] = {}
    for pct in (0, 5, 10, 20, 30):
        rr = [v for v in records if v[1] == pct]
        gold = np.array([v[3] for v in rr])
        visible = np.array([v[4] for v in rr])
        sub = {}
        for k, cap in enumerate(["10", "30", "100", "all", "restart"]):
            if k < 3:
                n, c, cut = np.array([v[7][k] for v in rr]).T
            elif k == 3:
                n, c, cut = visible, np.array([v[5] for v in rr]), np.zeros(len(rr))
            else:
                n, c = np.array([v[-2:] for v in rr]).T
                cut = np.array([v[5] > 20 for v in rr])
            sub[cap] = dict(
                em=float(np.mean(n == gold)),
                recall=float(np.mean(n / gold)),
                f1=float(np.mean(2 * n / (n + gold))),
                empty=int(sum(n == 0)),
                cost=float(c.mean()),
                partial=int(sum((n > 0) & (n < gold))),
                budget_only=int(sum((n < visible) & (visible == gold))),
                graph_only=int(sum((n == visible) & (visible < gold))),
                both=int(sum((n < visible) & (visible < gold))),
                unfinished=int(cut.sum()),
            )
        report["conditions"][pct] = sub
    # Fixed deployed rule with a 30-read cap. Score only exhausted lists.
    risks = snapshot_scores(ids, p, seed, r)
    rr = [v for v in records if v[1] == 10]
    gold = np.array([v[3] for v in rr])
    n, c, cut = np.array([v[7][1] for v in rr]).T
    hi = np.array(
        [v[4] > 0 and risks[tuple(v[:3])] > models["full"]["threshold"] for v in rr]
    )
    report["policies"] = {}
    for name, normal, warn in [
        ("nonempty", n > 0, n < 0),
        ("progress", (n > 0) & (cut == 0), cut > 0),
        ("strict", (n > 0) & (cut == 0), n < 0),
        ("binary", (n > 0) & (cut == 0) & ~hi, n < 0),
        ("graded", (n > 0) & (cut == 0) & ~hi, (cut > 0) | hi),
    ]:
        warn = warn & (n > 0)
        show = normal | warn
        report["policies"][name] = dict(
            normal=int(normal.sum()),
            warn=int(warn.sum()),
            refused=int(sum(~show)),
            risk=float(np.mean(n[normal] != gold[normal])),
            extra=int(sum(warn & (n == gold))),
            lost=int(sum(~show & (n == gold))),
            retained=float(np.mean(n * show / gold)),
            correct=int(sum(normal & (n == gold))),
        )
    # Few-shot variants: fixed regularization and raw ranking; dev not used.
    xx, yy, ii, *_ = dataset("train")
    rng = np.random.default_rng(77)
    report["few"] = {}
    for amount in (25, 50, 100):
        trials = []
        for _ in range(10):
            take = np.isin(ii, rng.choice(4000, amount, replace=False))
            if len(np.unique(yy[take])) < 2:
                continue
            w, h = fit(xx[take], yy[take], ii[take], 1)
            z = x @ w + h
            trials.append(
                float(
                    np.mean(
                        [
                            rankrisk(z[b], y[b], ties[b])
                            for b in (primary & (seed == k) for k in range(300, 305))
                        ]
                    )
                )
            )
        report["few"][amount] = trials
    put("reproduction/results.json", report)
    put(
        OUT / "scores.json",
        [[int(i), int(pct), int(k), float(s)] for (i, pct, k), s in risks.items()],
    )
    print(
        "R80",
        [(n, b["risk"][10]["mean"]) for n, b in report["models"].items()],
        report["ci"],
    )


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
    else:
        evaluate()
