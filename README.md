![KGAnswerAudit](assets/header.svg)

<div align="center">

**English** · [简体中文](README_CN.md)

[Model card](MODEL_CARD.md) · [Results](RESULTS.md) · [Reproduction](reproduction/v2/README.md) · [Architecture](ARCHITECTURE.md) · [Docs](docs/README.md)

![Python](https://img.shields.io/badge/Python-3.9%2B-3068ba) ![Version](https://img.shields.io/badge/Version-2.0.0-13795e) [![Checks](https://github.com/Allure0071/KGAnswerAudit/actions/workflows/checks.yml/badge.svg)](https://github.com/Allure0071/KGAnswerAudit/actions/workflows/checks.yml)

</div>

**KGAnswerAudit V2** explores incomplete answers to multi-hop movie questions. Choose a local reranker, inspect the supporting facts for each title and test what happens when the graph loses edges. The app distinguishes an unfinished search from an exhausted graph.

**Start locally** from the repository root in a fresh virtual environment.

```bash
python -m pip install -e .
python -m uvicorn v2.app:app --host 127.0.0.1 --port 8778
```

Open [the explorer](http://127.0.0.1:8778). The Chinese interface starts with a small synthetic teaching graph. [Set up real data, CUDA and local models](reproduction/v2/README.md) to enable E5, Qwen3.5-9B, Gemma 4 12B and Qwen3-8B. The chart tab shows archived measurements independently of the demo graph.

### Evidence from V2

On 2,000 topic-disjoint MetaQA back-translations, trying another path after an empty search raised exact match from **59.95% to 70.55%** under a shared 30-read limit. With known paths and five 10% deletion masks, priority traversal gained 3.10 percentage points over BFS at 10 reads. Genetic tuning tied the fixed heuristic on that metric.

The table uses a further 1,000 questions with new starting entities, the original graph and at most 30 reads. It compares a common shortlist. The original 36-way Qwen3 prompt remains [separately reported](reproduction/v2/ntm.json).

| Reranker | Top-1 | Exact match | Reads |
|---|---:|---:|---:|
| No reranking | 90.40% | 72.30% | 13.58 |
| Qwen3.5-9B | 82.40% | 65.80% | 13.21 |
| Gemma 4 12B | 90.80% | 72.90% | 13.44 |
| Qwen3-8B | 63.40% | 56.40% | 12.91 |

[Results](RESULTS.md) · [Availability](AVAILABILITY.md) · [Changelog](CHANGELOG.md) · [Tests](tests) · [V1 release snapshot](https://github.com/Allure0071/KGAnswerAudit/tree/v1.0.1)

Run `python -m unittest discover -s tests -v` for CPU smoke tests. Full replication needs local model and dataset downloads.
