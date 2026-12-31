"""Independent replication, fixed before reading the extra 250+250 outcomes."""

from hashlib import sha256
from pathlib import Path

from kgaudit.engine import digest, graph
from kgaudit.prepare import OUT, get, lines, put, root

from .calibrate import warm
from .panel import evaluation
from .rerank import MODELS, api
from .study import R


def collect():
    """Preserve V2.2 policy and lock entity identities before Gemma inference."""
    assert (
        sha256(
            Path(R + "budget_policy.json").read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        == "22d3d0050af44ac260c1f39f06f2878db4bb69362de88505b13a57d7ea8341ed"
    )
    rows = get(OUT / "audit23_panel.json")
    past = {
        z["a"]
        for k in ("new", "blind", "tune22", "final22")
        for z in get(OUT / (k + "_panel.json"))
    }
    assert len({z["a"] for z in rows} - past) == len(rows) == 500
    engine = warm("gemma")
    try:
        evaluation(graph(lines(root() / "kb.txt")), rows, "gemma", "main", "audit23")
        put(
            R + "audit_engine.json",
            {"engine": engine, "ids": digest("|".join(z["uid"] for z in rows))},
        )
    finally:
        api("generate", {"model": MODELS["gemma"], "keep_alive": 0, "stream": False})


if __name__ == "__main__":
    collect()
