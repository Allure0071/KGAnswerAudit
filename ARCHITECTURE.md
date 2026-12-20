# Architecture

1. `prepare` maps bracketed training questions to unique relation templates and samples disjoint start entities. Reference mismatch screening is offline.
2. `engine.Search` stores a FIFO queue of path prefixes and next-edge offsets. An immediate reversal of the same fact is invalid. Every read is charged before filtering. Paths are materialized for at most three hops, with no merging across distinct prefixes.
3. `risk` receives a numeric vector from an exhausted, nonempty search. It uses exported coefficients rather than a Python pickle. No reference answer or deletion identifier is a feature.
4. `server` runs a single local worker with up to 32 cursors. An explicit comparison endpoint alone reads both snapshots for a query. This is logical separation in one application, not an access-control boundary.
5. `collect` and `study` evaluate interventions offline. All metrics use the exported summaries. The browser never retrains a model.

A query consumes O(C) reads. With depth bounded by three, memory is linear in retained prefixes and paths. Large unrestricted graphs may require compressed predecessor tables.
