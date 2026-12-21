from kgaudit.engine import parse
from kgaudit.prepare import OUT, get, lines, put

from .language import qwen


def ntm(part):
    data = {h: lines(OUT / (h + "qa_" + part + ".txt")) for h in "23"}
    for z in get(OUT / (part + ".json")):
        _, h, i = z["uid"].split("-")
        q, y = data[h][int(i)].split("\t")
        a, k = parse(q)
        assert a == z["a"] and set(y.split("|")) == set(z["y"])
        yield dict(**z, key=k)


if __name__ == "__main__":
    plans = sorted(set(map(tuple, get("local/plans.json").values())))
    path = OUT / "ntm_llm.json"
    cache = get(path) if path.exists() else {}
    for z in ntm("test"):
        k = z["key"]
        if k not in cache:
            cache[k] = qwen(k, plans)
            if len(cache) % 25 == 0:
                put(path, cache)
                print(len(cache), flush=True)
    put(path, cache)
