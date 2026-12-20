"""Small, portable inference model. No serialized Python objects."""

import math


def vector(search, families):
    return search.features() + [int("/".join(search.plan) == f) for f in families]


def score(x, m, calibrated=True):
    z = sum(x[i] * b for i, b in zip(m["cols"], m["weights"])) + m["bias"]
    if calibrated:
        z = m["scale"] * z + m["offset"]
    return 1 / (1 + math.exp(-max(-50, min(50, z))))
