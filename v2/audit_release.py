"""Validate published aggregates without private inputs or model runtimes."""

import json
from math import isclose
from pathlib import Path

ROOT = Path("reproduction/v2")


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf8"))


def audit():
    study = read("study")
    split = read("split")
    assert all(
        split[k + h]["kept"] == n
        for k, n in [("test", 1000), ("train", 2000), ("dev", 600)]
        for h in "23"
    )
    main = study["10"]
    for cap in (10, 30, 100, 300):
        names = ["ga", "random", "astar", "bfs", "uct"]
        metrics = [main[k + str(cap)] for k in names] + [
            read("checks")["mcts"][str(cap)]
        ]
        assert all(isclose(v[2], metrics[0][2]) and v[2] <= cap for v in metrics)
        assert all(0 <= v[0] <= v[1] <= main["full"][1] for v in metrics)
    assert isclose(main["adaptive"][0] - main["ga30"][0], study["paired"][0][0])
    expected = round(sum(study["graded"][:2]) * 10000)
    for key in ("basic", "logistic", "risk"):
        assert study["risk"]["nonempty"][key]["n"] == expected
    dev = read("dev_q35")
    best = read("selection")
    assert best["dev"] == dev["ids"]
    assert dev[best["config"]]["invalid"] == 0
    combined = read("combined")
    assert read("overlap")["topics"] == 15400
    ref = read("new_q35")
    for m in ["q35", "gemma", "q3"]:
        new = read("new_" + m)
        pilot = read("dev_" + m)
        assert new["n"] == 1000 and pilot["n"] == 60
        assert new["ids"] == ref["ids"] and pilot["ids"] == dev["ids"]
        assert pilot["engine"]["digest"] == new["engine"]["digest"]
        assert new["engine"]["size_vram"] > 0
        assert new["schema"] == ref["schema"] and new["config"] == best["config"]
        for j, t in enumerate(new["selected"]["mean"]):
            assert isclose(t, sum(v[j] for v in new["hop"]) / 2)
        assert isclose(combined[m]["clean"][1], new["selected"]["mean"][2])
        secondary = read("secondary_" + m)
        assert secondary["old"]["n"] == 60 and secondary["zh"]["n"] == 100
    assert read("brink")["incomplete_union"]["n"] == 198
    assert all(
        row[2] <= int(b) for b, d in read("integration").items() for row in d["means"]
    )
    cfg = read("calibration")
    policy = read("router")
    confirm = read("confirm")
    assert policy["config"] == cfg["config"]
    assert len(policy["weights"]) == 18
    assert policy["train"] == ref["ids"]
    assert cfg["config"] == max(
        ("plain", "main"),
        key=lambda k: (
            cfg["dev"][k]["mean"][2],
            cfg["dev"][k]["mean"][0],
            -cfg["dev"][k]["invalid"],
        ),
    )
    assert policy["cut"] == max(
        policy["grid"], key=lambda row: (row["gain"], -row["calls"])
    )["cut"]
    assert confirm["n"] == 1000 and confirm["previous"] == 15400
    assert confirm["ids"] != ref["ids"]
    from kgaudit.engine import digest

    assert confirm["policy"] == digest(json.dumps(policy, sort_keys=True))
    scored = confirm["results"]
    assert scored["joint"]["calls"] == scored["learned"]["calls"]
    assert scored["guard"]["calls"] == scored["gemma"]["calls"]
    for name, runs in confirm["engines"].items():
        assert runs["engine"]["digest"] == read("new_" + name)["engine"]["digest"]
        assert runs["engine"]["size_vram"] > 0
        assert runs["measured"]["calls"] == scored[name]["unique"]
        assert isclose(runs["measured"]["mean"][2], scored[name]["clean"][1])
    for key, record in scored.items():
        assert record["unique"] <= record["calls"] <= scored["gemma"]["calls"]
        for condition in ["clean", "drop"]:
            top, em, f1, cost, false = record[condition]
            assert 0 <= em <= f1 <= 1 and 0 <= cost <= 30
            assert 0 <= top <= 1 and 0 <= false <= 1
        em = record["clean"][1]
        assert isclose(sum(record["by_hop"]) / 2, em)
        n = confirm["repeated"]
        assert isclose((record["seen"] * n + record["unseen"] * (1000 - n)) / 1000, em)
        gap = em - scored["schema"]["clean"][1]
        assert round(gap * 1000) == record["gain"] - record["loss"]
    frozen = read("budget_policy")
    tuning = read("budget_dev")
    engines = read("budget_models")
    benchmark = read("budget_test")
    assert engines["policy"] == digest(json.dumps(frozen, sort_keys=True))
    assert engines["topics"] == 17800 and benchmark["n"] == 1000
    assert engines["ids"] == benchmark["ids"] != confirm["ids"]
    assert tuning["train"] == 2000 and tuning["tune"] == 400
    assert tuning["dev"]["cost"] <= 20 and tuning["calls"] <= 60
    assert sum(benchmark["stops"].values()) == 1000
    rows = benchmark["results"]
    assert rows["joint"]["calls"] == rows["equal"]["calls"]
    assert isclose(rows["joint"]["clean"][2], benchmark["matched"]["clean"][2])
    for name, item in rows.items():
        assert item["calls"] <= rows["gemma"]["calls"]
        for condition in ("clean", "drop"):
            e, f, cost, fp, first = item[condition]
            assert 0 <= e <= f <= 1 and 0 <= cost <= (int(name) if name.isdigit() else 300)
            assert 0 <= fp <= 1 and 0 <= first <= 1
        assert isclose(sum(item["by_hop"]) / 2, item["clean"][0])
        gap = item["clean"][0] - rows["e5"]["clean"][0]
        assert round(gap * 1000) == item["gains"] - item["losses"]
    # Reconcile group sums, replayed scores and reliability denominators.
    for name, source, count in (("audit_final22", benchmark, 1000),
                                ("audit_replication", read("audit_engine"), 500)):
        panel = read(name)
        assert panel["ids"] == source["ids"] and panel["n"] == count
        assert sum(r["n"] for r in panel["shifts"]) == count
        for i, diff in enumerate(panel["clean"]["delta"]):
            total = sum(r["total"][i] for r in panel["shifts"])
            assert isclose(total / count, diff, abs_tol=1e-10)
            if count == 1000:
                assert isclose(diff, rows["joint"]["clean"][i] - rows["100"]["clean"][i])
        for rate, risk in panel["risk"].items():
            scored = risk["all"]
            assert scored["n"] <= risk["total"] == count * (5 if int(rate) else 1)
            assert sum(r["n"] for r in risk["stages"].values()) == scored["n"]
            assert sum(r[0] for r in scored["curve"]) == scored["n"]
            assert all(0 <= scored[k] <= 1 for k in ("auc", "ap", "brier", "ece"))
    assert read("audit_engine")["ids"] != benchmark["ids"]
    timings = read("budget_latency")
    for name in ("joint", "gemma", "fixed"):
        assert timings[name]["n"] == 60 and min(timings[name]["ms"]) > 0
    print("V2 aggregates agree across splits, budgets, controls and paired snapshots.")


if __name__ == "__main__":
    audit()
