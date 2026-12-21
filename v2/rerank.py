"""Local-only semantic path selection. Candidate set and graph budget are explicit."""

import json
import urllib.request

from kgaudit.engine import relations

from .language import phrase

MODELS = {"q35": "qwen3.5:9b", "gemma": "gemma4:12b", "q3": "qwen3:8b-q4_K_M"}
# (candidate count, demonstrations, schema filter, thinking)
VARIANTS = {
    "main": (5, True, True, False),
    "zero": (5, False, True, False),
    "open": (5, True, False, False),
    "k3": (3, True, True, False),
    "k10": (10, True, True, False),
    "plain": (5, True, True, False),
    "plain3": (3, True, True, False),
    "think": (5, True, True, True),
}


def api(endpoint, data=None):
    url = "http://127.0.0.1:11439/api/" + endpoint
    with urllib.request.urlopen(
        url, None if data is None else json.dumps(data).encode(), timeout=180
    ) as f:
        return json.load(f)


def candidates(ids, types, variant):
    k, _, schema, _ = VARIANTS[variant]
    filtered = [p for p in ids if relations(p)[0] in types] if schema else ids
    return (filtered or ids)[:k]


def decide(key, choices, model, variant):
    _, few, _, think = VARIANTS[variant]
    instruction = "Choose the closest paraphrase for the question. [] is a single anonymized name. Translation may be noisy. Preserve the role, shared credits and the final requested attribute. Return the letter only."
    if few:
        instruction += "\nExamples: Who penned films starring []? means writers of movies featuring []. In what years did other titles with the director of [] come out? means release years of other movies sharing a director with []."
    letters = "ABCDEFGHIJ"[: len(choices)]
    prompt = (
        instruction
        + "\n"
        + "\n".join(l + " = " + phrase(p, "train") for l, p in zip(letters, choices))
        + "\nQuestion: "
        + key
    )
    result = api(
        "chat",
        dict(
            model=MODELS[model],
            stream=False,
            think=think,
            keep_alive="6m",
            messages=[dict(role="user", content=prompt)],
            **(
                {}
                if variant.startswith("plain")
                else {"format": {"type": "string", "enum": list(letters)}}
            ),
            options=dict(
                num_ctx=2048, num_predict=160 if think else 12, temperature=0, seed=71
            ),
        ),
    )
    value = result["message"]["content"].strip().strip('"')
    valid = len(value) == 1 and value in letters
    return [
        letters.index(value) if valid else 0,
        result.get("prompt_eval_count", 0),
        result.get("eval_count", 0),
        result["total_duration"] / 1e6,
        int(not valid),
    ]
