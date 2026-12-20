"""Local, single-process interactive explorer."""

from collections import OrderedDict
from uuid import uuid4
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from .engine import Search, graph, parse, LABEL
from .prepare import OUT, root, get, lines
from .risk import vector, score

app = FastAPI(title="KGAnswerAudit")
real = (OUT / "source.txt").exists()
samples = [
    "which movies have the same director of [The Sea Wolf]",
    "the films that share directors with the film [The Incredibles] were in which languages",
    "which person directed the films acted by the actors in [Down to Earth]",
]
if real:
    facts = lines(root() / "kb.txt")
    plans = get(OUT / "plans.json")
else:
    samples = ["which movies have the same director of [Harbor]"]
    facts = [
        f"{t}|directed_by|Reed"
        for t in ["Harbor"] + [f"Film {n:02}" for n in range(1, 27)]
    ]
    plans = {parse(samples[0])[1]: ["movie", "director", "movie"]}
graphs = [graph(facts), graph(facts, 300, 0.1)]
pack = get("configs/models.json")
model = pack["models"]["full"]
store = OrderedDict()


class Request(BaseModel):
    q: str = Field(max_length=350)
    snapshot: int = Field(0, ge=0, le=1)
    cap: int = Field(10, ge=1, le=100000)


@app.get("/")
async def index():
    return FileResponse("assets/index.html")


@app.get("/api/info")
async def info():
    return dict(samples=samples, real=real, templates=sorted(plans), labels=LABEL)


@app.get("/api/results")
async def results():
    return get("reproduction/results.json")


def current(uid):
    if uid not in store:
        raise HTTPException(404, "会话已过期，请重新检索")
    return store[uid]


def render(uid):
    s, cap, snapshot = current(uid)
    risk = None
    if s.queue:
        status = "检索未完成"
    elif not s.support:
        status = "当前资料没有可用证据"
    elif not real:
        status = "示例图已查完 · 风险未知"
    else:
        risk = score(vector(s, pack["families"]), model)
        status = "名单可能不全" if risk > model["threshold"] else "当前库已查完"
    return dict(
        id=uid,
        cap=cap,
        cost=s.cost,
        more=bool(s.queue),
        status=status,
        risk=risk,
        start=s.start,
        plan=[LABEL[k] for k in s.plan],
        snapshot=snapshot,
        answers=[(x, len(v)) for x, v in s.support.items()],
    )


@app.post("/api/query")
async def query(req: Request):
    try:
        a, k = parse(req.q)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    if k not in plans:
        raise HTTPException(422, "未覆盖这种问法，请从模板中选择并保留方括号")
    uid = uuid4().hex
    store[uid] = (
        Search(graphs[req.snapshot], a, plans[k]).run(req.cap),
        req.cap,
        req.snapshot,
    )
    if len(store) > 32:
        store.popitem(last=False)
    return render(uid)


@app.post("/api/query/{uid}/continue")
async def resume(uid: str, cap: int):
    s, old, i = current(uid)
    if cap < old or cap > 100000:
        raise HTTPException(409, "累计预算超出范围")
    store[uid] = (s.run(cap), cap, i)
    return render(uid)


@app.get("/api/query/{uid}/evidence")
async def evidence(uid: str, name: str):
    s, _, _ = current(uid)
    paths = s.support.get(name)
    if not paths:
        raise HTTPException(404, "没有这条记录")
    return dict(paths=paths[:5], total=len(paths), relations=s.chain)


@app.get("/api/compare/{uid}")
async def compare(uid: str):
    # Only this offline view may consult the reference snapshot.
    s, _, i = current(uid)
    full = set(Search(graphs[0], s.start, s.plan).run().support)
    visible = set(Search(graphs[i], s.start, s.plan).run().support)
    return dict(
        total=len(full),
        recover=sorted(visible - set(s.support)),
        missing=sorted(full - visible),
    )
