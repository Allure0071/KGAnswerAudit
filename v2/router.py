"""Label-free routing functions shared between the demo and evaluation."""
import re

# Only explicit targets are guarded. Ambiguous roles stay unconstrained.
PATTERNS = {
    "year": r"\b(?:when|years?)\b|哪年|哪一年|年份|何时",
    "genre": r"\b(?:genres?|types?|kinds?)\b|类型|哪类",
    "language": r"\blanguages?\b|语言|语种",
    "movie": r"\b(?:which|what) (?:other )?(?:films?|movies?|titles?)\b|片名|电影名称|哪些电影",
    "actor": r"\bwho (?:starred|acted|appeared|played)\b|谁参演|演员是谁",
    "director": r"\bwho directed\b|谁执导|导演是谁",
    "writer": r"\bwho (?:wrote|penned)\b|谁编写|编剧是谁",
}


def target(key):
    hits = [t for t, p in PATTERNS.items() if re.search(p, key, re.I)]
    return hits[0] if len(hits) == 1 else None


def features(key, opts, margin):
    first = opts[0]
    end = target(key)
    return [
        1.0, margin, float(margin < 0.35), len(opts) / 5,
        float(end is None), float(bool(end) and first[-1] != end),
        float(len(first) == 4), float(first[0] == "movie"),
        len({p[-1] for p in opts}) / len(opts),
        len({p[0] for p in opts}) / len(opts),
        float(len(opts) > 1 and first[-1] == opts[1][-1]),
        *[float(first[-1] == t) for t in PATTERNS],
    ]


def score(key, opts, margin, weights):
    x = features(key, opts, margin)
    if len(x) != len(weights):
        raise ValueError("Incompatible router weights")
    return sum(a * b for a, b in zip(x, weights))


def route(key, opts, margin, policy):
    return len(opts) > 1 and score(key, opts, margin, policy["weights"]) >= policy["cut"]


def promote(opts, index, key=None):
    if key:
        end = target(key)
        if end and opts[0][-1] == end and opts[index][-1] != end:
            index = 0
    return [opts[index]] + opts[:index] + opts[index + 1:]
