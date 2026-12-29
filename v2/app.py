"""Local web app. No reference labels in retrieval or online risk."""

import os
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from kgaudit.engine import LABEL, Search, graph, relations
from kgaudit.prepare import OUT, get, lines, root

from .hybrid import traverse
from .router import promote
from .budget import execute, review as route, CAPS
from .language import Linker, unsupported
from .rerank import candidates, decide
from .search import Cursor, predict, state

app = FastAPI(title="映迹 · KGAnswerAudit V2")
real = (OUT / "source.txt").exists() and (OUT / "plans.json").exists()
film = "The Sea Wolf" if real else "Harbor"
alt = "Inception" if real else "Lighthouse"
samples = [
    f"{film} 的导演还执导过哪些电影？请列出电影名称",
    f"Other movies sharing a director with {alt}",
    f"{alt}的导演还执导过的其他电影的语言是什么",
    f"[{film}] 的票房是多少",
]
raw = (
    lines(root() / "kb.txt")
    if real
    else [
        f"{x}|{r}|{b}"
        for j, x in enumerate(
            [film, alt]
            + [
                f"{place} {season}"
                for place in (
                    "Harbor",
                    "Cedar",
                    "Lake",
                    "Canyon",
                    "River",
                    "Silver",
                    "Copper",
                    "Dawn",
                )
                for season in ("Winter", "Summer", "Autumn", "Spring")
            ]
        )
        for r, b in [
            ("directed_by", "Reed"),
            ("in_language", ["French", "English", "Italian"][j % 3]),
        ]
    ]
)


@lru_cache(4)
def snapshot(drop):
    return graph(raw, 610, drop / 100)


link = Linker({a for a, r in snapshot(0)})
policy = get("reproduction/v2/policy.json")
exact = get(OUT / "plans.json") if real else {}
gpu = bool(real and os.getenv("E5_PATH") and (OUT / "semantic.npz").exists())
lock = threading.Lock()
if gpu:
    from .semantic import Encoder, corpus, normalize, np, soft

    samples.append(f"Which languages are spoken in other films with the same director as {alt}?")
    encoder = Encoder()
    net = np.load(OUT / "semantic.npz")
    plans = corpus()[0]


@lru_cache(1)
def routing_policy():
    return get("reproduction/v2/budget_policy.json")


@lru_cache(1)
def lean_policy():
    dev = get("reproduction/v2/budget_dev.json")
    gate = next(r for r in dev["grid"] if r["method"] == "split" and r["calls"] == 40)
    step = max((r for r in dev["frontier"] if r["cost"] <= 18),
               key=lambda r: (r["em"], r["f1"], -r["cost"]))
    return dict(routing_policy(), cut=gate["cut"], threshold=step["threshold"])


def rerank(k, a, g, ordered, model, margin):
    mode = "E5"
    router = lean_policy() if model == "lean" else routing_policy()
    if model == "lean":
        mode += " · 节省模式"
        model = "joint"
    cfg = "main" if model in ("joint", "gemma") else "plain"
    types = {
        relations(plan)[0] for plan in ordered if (a, relations(plan)[0]) in g
    }
    opts = candidates(ordered, types, cfg)
    if model == "schema":
        ordered = opts
        mode += " · 类型过滤"
    elif len(opts) == 1:
        ordered = opts
        mode += " · 唯一可行链"
    elif model == "joint" and not route(k, opts, margin, router):
        ordered = opts
        mode += " · 保留首选，跳过 Gemma"
    else:
        engine = "gemma" if model == "joint" else model
        try:
            with lock:
                idx, _, _, _, failed = decide(k, opts, engine, cfg)
            if failed:
                raise ValueError("invalid selection")
            mode += (
                " + "
                + {
                    "q35": "Qwen3.5-9B",
                    "gemma": "Gemma 4 12B",
                    "q3": "Qwen3-8B",
                }[engine]
            )
            ordered = promote(opts, idx, k if model == "joint" else None)
            if model == "joint":
                mode += " · 目标冲突，保留首选" if ordered[0] != opts[idx] else " · 协同复核"
        except (OSError, ValueError, KeyError):
            ordered = opts
            mode += " · 重排失败，保留候选顺序"
    return ordered, mode


def resolve(k, a, g, model):
    if unsupported(k):
        return None, "未收录这类关系，请改问导演、演员、编剧、年份、语言或类型。", None
    if k in exact:
        return exact[k], "模板匹配", 1
    if gpu:
        with lock:
            score = normalize((encoder([k]) - net["center"]) @ net["W"]) @ net["bank"].T
        p = soft(score, 0.1)[0]
        ids = np.argsort(-score[0])[:10]
        margin = float(p[ids[0]] - p[ids[1]])
        ordered = [plans[i] for i in ids]
        mode = "E5"
        if model != "e5":
            ordered, mode = rerank(k, a, g, ordered, model, margin)
        if (
            margin < 0.08
            and ("失败" in mode or model in ("schema", "e5"))
            and len(ordered) > 1
        ):
            return None, "意图接近，请说明要查哪种关系。", margin
        return ordered[0], mode, margin, ordered[:3]
    if "导演" in k or "director" in k:
        return (
            ["movie", "director", "movie"] + (["language"] if "语言" in k else []),
            "轻量规则",
            None,
        )
    return None, "轻量模式仅支持同导演示例，请参考上方问法。", None


class Query(BaseModel):
    q: str = Field(min_length=1, max_length=300)
    drop: int = Field(0, ge=0, le=30)
    cap: int = Field(10, ge=1, le=300)
    auto: bool = False
    model: Literal["lean", "joint", "q35", "gemma", "q3", "e5", "schema"] = "joint"


@app.get("/")
def index():
    return FileResponse("assets/v2.html")


@app.get("/info")
def info():
    return dict(
        real=real,
        gpu=gpu,
        samples=samples,
        budgets=get("reproduction/v2/budget_test.json")["results"]
        if Path("reproduction/v2/budget_test.json").exists() else {},
        confirm=get("reproduction/v2/confirm.json")["results"]
        if Path("reproduction/v2/confirm.json").exists() else {},
        baseline=get("reproduction/v2/new_q35.json")["schema"]["mean"]
        if Path("reproduction/v2/new_q35.json").exists()
        else None,
        panel={
            m: get("reproduction/v2/new_" + m + ".json")["selected"]["mean"]
            for m in ["q35", "gemma", "q3"]
            if Path("reproduction/v2/new_" + m + ".json").exists()
        },
        study=get("reproduction/v2/study.json"),
        semantic=get("reproduction/v2/semantic.json")["hybrid"]["all"],
    )


@app.post("/ask")
def ask(req: Query):
    start = time.perf_counter()
    a, k = link(req.q)
    if not a:
        return dict(error="请指定一个明确的实体，可用方括号标注英文片名或人名。")
    g = snapshot(req.drop)
    result = resolve(k, a, g, req.model)
    plan, mode, margin = result[:3]
    paths = result[3] if len(result) > 3 else [plan]
    if not plan:
        return dict(error=mode)
    gain = None
    if req.auto or req.cap in CAPS:
        budget = lean_policy() if req.model == "lean" else routing_policy()
        s, total, stages = execute(g, a, paths, policy["ga"], budget,
                                   None if req.auto else req.cap)
    else:
        s = Cursor(g, a, plan, policy["ga"]).run(req.cap)
        total = s.cost
        stages = [[req.cap, total, len(s.support), "limit" if s.queue else "exhausted"]]
    if s.plan != plan:
        mode += " · 候选回退"
    plan = s.plan
    risk = None
    if real and s.support and total <= 30:
        risk = predict(
            policy["risk"], state(s) + (s.features() if not s.queue else [-1] * 9)
        )
    status = (
        "仍有分支待查"
        if s.queue
        else "未找到证据"
        if not s.support
        else "名单可能不全"
        if risk is not None and risk > policy["cut"]
        else "当前图已查完"
    )
    if margin is not None and margin < 0.35:
        status += " · 请核对意图"
    elapsed = (time.perf_counter() - start) * 1000
    cap = stages[-1][0]
    compare = []
    for name, obj in [
        ("BFS", Search(g, a, plan)),
        ("启发式", Cursor(g, a, plan)),
        ("UCT", Cursor(g, a, plan, uct=True)),
        ("遗传权重", Cursor(g, a, plan, policy["ga"])),
    ]:
        obj.run(cap)
        compare.append([name, len(obj.support), obj.cost])
    mc, reads = traverse(g, a, plan, policy["ga"], cap, 610)
    compare.append(["MCTS + GA", len(mc), reads])
    if req.auto:
        compare.append(["自适应", len(s.support), total])
    answers = []
    for target, paths in s.support.items():
        path = paths[0]
        nodes = [a]
        for r, f in zip(relations(plan), path):
            nodes.append(f.split("|")[0 if r.startswith("~") else 2])
        answers.append([target, len(paths), nodes, path])
    return dict(
        mode=mode,
        margin=margin,
        plan=[LABEL[x] for x in plan],
        a=a,
        risk=risk,
        status=status,
        stages=stages,
        cost=total,
        more=bool(s.queue),
        trace=s.trace,
        answers=answers,
        compare=compare,
        ms=elapsed,
        gain=gain,
    )
