"""Warm loopback HTTP benchmark with bracketed entities, including comparison tabs."""
import json
import random
import threading
import time
import urllib.request
from socket import socket

import numpy as np
import uvicorn

from kgaudit.prepare import OUT, get, put
from .app import app, gpu, real, samples
from .study import R


def run(url):
    def post(q, model, auto=True):
        data = json.dumps(dict(q=q, model=model, auto=auto, cap=100)).encode()
        req = urllib.request.Request(url, data, {"Content-Type":"application/json"})
        start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=120) as resp:
            item = json.load(resp)
        return item, 1000*(time.perf_counter()-start)

    assert "Gemma 4" in post(samples[0], "gemma")[0]["mode"]
    rows = get(OUT / "final22_panel.json")
    rng = random.Random(228)
    chosen = rng.sample(rows[:500],30) + rng.sample(rows[500:],30)
    modes = {"gemma":("gemma",True), "joint":("joint",True), "fixed":("joint",False)}
    stats = {k:[] for k in modes}
    for z in chosen:
        q = z["key"].replace("[]", "["+z["a"]+"]")
        for k in rng.sample(list(modes),len(modes)):
            r, ms = post(q, *modes[k])
            assert "失败" not in r.get("mode","")
            stats[k].append([ms, int("Gemma 4" in r.get("mode","")), int("error" in r),
                             int({a[0] for a in r.get("answers",[])} == set(z["y"]))])
    out = {}
    for k, records in stats.items():
        a = np.asarray(records)
        out[k] = dict(n=len(a), mean=float(a[:,0].mean()),
                      ms=np.percentile(a[:,0],[50,95]).tolist(),
                      counts=a[:,1:].sum(0).astype(int).tolist())
    # Regression only. These are programmatic rewrites, not user queries.
    chinese = [z for z in get(OUT / "secondary.json") if z["kind"] == "zh"]
    out["zh"] = {}
    for k in ("joint", "gemma"):
        count = hit = errors = 0
        for z in chinese:
            item, _ = post(z["text"], k)
            assert "失败" not in item.get("mode", "")
            count += int("Gemma 4" in item.get("mode", ""))
            hit += int({a[0] for a in item.get("answers", [])} == set(z["y"]))
            errors += int("error" in item)
        out["zh"][k] = dict(n=len(chinese), count=count, hit=hit, errors=errors)
    put(R+"budget_latency.json",out)
    print(out)


if __name__ == "__main__":
    assert gpu and real
    with socket() as sock:
        sock.bind(("127.0.0.1",0))
        srv = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        job = threading.Thread(target=srv.run, kwargs={"sockets":[sock]},daemon=True)
        job.start()
        try:
            while not srv.started:
                if not job.is_alive():
                    raise RuntimeError("HTTP benchmark failed to start")
                time.sleep(.05)
            run(f"http://127.0.0.1:{sock.getsockname()[1]}/ask")
        finally:
            srv.should_exit=True
            job.join(5)
