"""Bilingual grammar and controlled challenges. Generated, not human evaluation."""

import json
import random
import re
import urllib.request

from kgaudit.engine import parse
from kgaudit.prepare import get, put

roles = ["actor", "director", "writer"]


def phrase(plan, style):
    m = plan[0] == "movie"
    r = plan[int(m)]
    i = roles.index(r)
    end = plan[-1]
    j = ["actor", "director", "writer", "year", "genre", "language", "movie"].index(end)
    if style in ("zh", "contrast", "cntrain", "cn2"):
        a = ["演员", "导演", "编剧"][i]
        b = ["出演", "执导", "编写剧本"][i]
        c = ["演员", "导演", "编剧", "上映年份", "类型", "语言", "电影"][j]
        base = f"[]的{a}还{b}过的其他电影" if m else f"[]{b}的电影"
        if style == "cntrain":
            return base + ("有哪些" if j == 6 else "的" + c + "是什么")
        if style == "cn2":
            return ("查找其他作品" if j == 6 else "我想知道" + c) + "，范围是" + base
        verb = ["参演", "导演", "担任编剧"][i]
        scope = "与[]有相同" + a + "的其他片子" if m else "由[]" + verb + "的片子"
        target = [
            "谁参演了",
            "谁执导了",
            "谁给它们写了剧本",
            "哪年公映",
            "算哪类影片",
            "用什么语言拍摄",
            "片名是什么",
        ][j]
        if style == "contrast":
            return "请列出" + scope + ("的" + c if j != 6 else "的名字")
        return scope + "，" + target + "？"
    role = ["cast member", "director", "screenwriter"][i]
    verb = ["featuring", "directed by", "written by"][i]
    want = [
        "cast",
        "directors",
        "writers",
        "release years",
        "genres",
        "languages",
        "titles",
    ][j]
    base = (
        "other movies sharing a " + role + " with []" if m else "movies " + verb + " []"
    )
    if style == "train":
        return "list the " + want + " of " + base
    if style == "order":
        return "For " + base + ", could you give me the " + want + "?"
    src = (
        "other films with the same " + role + " as []"
        if m
        else "films " + ["starring", "helmed by", "scripted by"][i] + " []"
    )
    return (
        [
            "Who acted in ",
            "Who directed ",
            "Who wrote ",
            "What were the premiere years for ",
            "What categories describe ",
            "Which languages are spoken in ",
            "Can you identify ",
        ][j]
        + src
        + "?"
    )


def challenges(part="test"):
    pool = get("local/" + part + ".json")
    random.Random(708).shuffle(pool)
    out = []
    for kind, n in zip(
        ["en", "zh", "order", "alias", "contrast", "ood", "ambiguous"],
        [120, 100, 60, 60, 60, 60, 40],
    ):
        for i in range(n):
            if kind == "alias":
                k = next(
                    k for k, x in enumerate(pool) if " " in x["a"] and len(x["a"]) >= 7
                )
                z = pool.pop(k)
            else:
                z = pool.pop()
            a = z["a"]
            form = phrase(z["plan"], kind)
            name = a
            if kind == "alias":
                name = a.lower().replace(" ", "-")
            if kind == "ood":
                form = [
                    "Where was [] filmed?",
                    "[]的票房是多少",
                    "What is the rating for []",
                    "[]获得哪些奖项",
                    "Who composed music for []",
                    "[]的制片人是谁",
                ][i % 6]
            if kind == "ambiguous":
                form = "比较[" + pool[i]["a"] + "]与[]的相关作品"
                name = "[" + a + "]"
            out.append(
                dict(
                    **z,
                    kind=kind,
                    masked=None
                    if kind == "ambiguous"
                    else parse(form.replace("[]", "[X]"))[1],
                    text=form.replace("[]", name),
                )
            )
    return out


class Linker:
    def __init__(self, names):
        self.lookup = {}
        for a in names:
            key = self.norm(a)
            if key:
                self.lookup.setdefault(key, set()).add(a)

    @staticmethod
    def norm(s):
        return " ".join(re.findall(r"[a-z0-9À-ɏ]+", s.lower()))

    def __call__(self, q):
        if "[" in q or "]" in q:
            try:
                a, k = parse(q)
                if q.count("[") != 1 or q.count("]") != 1:
                    return None, None
                names = self.lookup.get(self.norm(a), set())
                if a in names:
                    return a, k
                return (next(iter(names)), k) if len(names) == 1 else (None, None)
            except ValueError:
                return None, None
        tokens = list(re.finditer(r"[a-z0-9À-ɏ]+", q.lower()))
        hits = []
        for i, t in enumerate(tokens):
            for u in tokens[i : i + 14]:
                s = q[t.start() : u.end()]
                if re.search("[一-龥]", s):
                    break
                key = self.norm(s)
                if len(key) >= 3 and key in self.lookup:
                    hits.append((len(key), t.start(), u.end(), self.lookup[key]))
        if not hits:
            return None, None
        n, i, j, names = max(hits, key=lambda x: x[0])
        comparison = re.search(r"\b(compare|versus|vs)\b|比较|对比", q, re.I)
        if comparison and any(e <= i or b >= j for _, b, e, _ in hits):
            return None, None
        if len(names) != 1 or any(
            l >= max(5, n * 0.65) and (e <= i or b >= j) for l, b, e, _ in hits
        ):
            return None, None
        return next(iter(names)), parse(q[:i] + "[X]" + q[j:])[1]


def unsupported(k):
    return bool(
        re.search(
            "budget|awards?|soundtrack|rating|composed|filmed|票房|奖项|制片|配乐|评分|票价|片长|running time",
            k,
            re.I,
        )
    )


def qwen(k, options):
    choices = {str(i): " → ".join(p) for i, p in enumerate(options)}
    prompt = (
        "Select the path from [] to the requested field. movie → actor → movie means OTHER movies sharing cast. Keep all hops. Use x for unsupported. "
        + json.dumps(choices, ensure_ascii=False)
        + "\nQuestion: "
        + k
    )
    data = dict(
        model="qwen3:8b-q4_K_M",
        think=False,
        stream=False,
        keep_alive="2m",
        format=dict(
            type="object",
            properties=dict(id=dict(type="string", enum=list(choices) + ["x"])),
            required=["id"],
        ),
        messages=[dict(role="user", content=prompt)],
        options=dict(temperature=0, seed=71, num_ctx=2048, num_predict=24),
    )
    with urllib.request.urlopen(
        "http://127.0.0.1:11439/api/chat", json.dumps(data).encode(), timeout=90
    ) as res:
        r = json.load(res)
    idx = json.loads(r["message"]["content"])["id"]
    return (
        (options[int(idx)] if idx in choices else None),
        r["prompt_eval_count"],
        r["eval_count"],
        r["total_duration"] / 1e6,
    )


if __name__ == "__main__":
    plans = sorted(set(map(tuple, get("local/plans.json").values())))
    cache = {}
    for z in challenges():
        if z["kind"] == "ambiguous":
            continue
        key = z["masked"]
        if key not in cache:
            cache[key] = qwen(key, plans)
            put("local/llm.json", cache)
            if len(cache) % 20 == 1:
                print(len(cache), cache[key], flush=True)
