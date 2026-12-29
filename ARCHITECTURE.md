# V2 | Execution path

1. The FastAPI entry point in [app.py](v2/app.py) serves assets/v2.html and exposes GET /info and POST /ask.
2. [language.py](v2/language.py) links a name and masks it. The exact lookup or [semantic.py](v2/semantic.py) produces path candidates.
3. [rerank.py](v2/rerank.py) filters candidates. [router.py](v2/router.py) extracts features and guards explicit attributes. [budget.py](v2/budget.py) decides whether to review and continues one search across up to six stages. Only the masked question and options go to loopback. Both offline and online paths use the same feature extraction and attribute veto. The web server serializes GPU calls.
4. [search.py](v2/search.py) budgets each inspected entry. [hybrid.py](v2/hybrid.py) adds progressive widening and a decaying learned prior. A separate comparison replays the final plan. Changing the interactive budget reruns a query.
5. The UI renders raw evidence as text. Training and evaluation read labels offline. [The study guide](reproduction/v2/README.md) maps reports to experiments.

## Archived V1 architecture

<!-- V1 -->

# Architecture

1. `prepare` maps bracketed training questions to unique relation templates and samples disjoint start entities. Reference mismatch screening is offline.
2. `engine.Search` stores a FIFO queue of path prefixes and next-edge offsets. An immediate reversal of the same fact is invalid. Every read is charged before filtering. Paths are materialized for at most three hops, with no merging across distinct prefixes.
3. `risk` receives a numeric vector from an exhausted, nonempty search. It uses exported coefficients rather than a Python pickle. No reference answer or deletion identifier is a feature.
4. `server` runs a single local worker with up to 32 cursors. An explicit comparison endpoint alone reads both snapshots for a query. This is logical separation in one application, not an access-control boundary.
5. `collect` and `study` evaluate interventions offline. All metrics use the exported summaries. The browser never retrains a model.

A query consumes O(C) reads. With depth bounded by three, memory is linear in retained prefixes and paths. Large unrestricted graphs may require compressed predecessor tables.
