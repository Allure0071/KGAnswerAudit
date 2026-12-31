![KGAnswerAudit](assets/header.svg)

<div align="center">

**English** · [简体中文](README_CN.md)

[Model card](MODEL_CARD.md) · [Results](RESULTS.md) · [Reproduction](reproduction/v2/README.md) · [Architecture](ARCHITECTURE.md) · [Docs](docs/README.md)

![Python](https://img.shields.io/badge/Python-3.9%2B-3068ba) ![Version](https://img.shields.io/badge/Version-2.3.0-13795e) [![Checks](https://github.com/Allure0071/KGAnswerAudit/actions/workflows/checks.yml/badge.svg)](https://github.com/Allure0071/KGAnswerAudit/actions/workflows/checks.yml)

</div>

**KGAnswerAudit V2** explores incomplete answers to multi-hop movie questions. Choose a local reranker, inspect the supporting facts for each title and test what happens when the graph loses edges. The app distinguishes an unfinished search from an exhausted graph.

**Start locally** from the repository root in a fresh virtual environment.

```bash
python -m pip install -e .
python -m uvicorn v2.app:app --host 127.0.0.1 --port 8778
```

Open [the explorer](http://127.0.0.1:8778). The Chinese interface starts with a small synthetic teaching graph. [Set up real data, CUDA and local models](reproduction/v2/README.md) to enable E5, Qwen3.5-9B, Gemma 4 12B and Qwen3-8B. The chart tab shows archived measurements independently of the demo graph.

### V2.3 | Replication and risk coverage

With the V2.2 policy frozen, 500 additional entities yielded 92.00% exact match versus 90.20% for fixed 100. The difference was +1.80 percentage points (paired 95% interval +0.40 to +3.37). Neither average savings nor gains on the 10% deletion snapshots were established. [Paired replay, F1 and risk calibration](docs/AUDIT.md).

### V2.2 | When to review and when to stop

Two logistic regressions estimate corrections and harmful changes. A separate regression tree decides whether another block of reads is worthwhile. The previous two extensions are training data. The new evaluation uses 400 tuning topics and 1,000 additional test topics, disjoint by starting entity.

| Policy | Reviews | Reads | EM | Three-hop EM | EM at 10% deletion |
|---|---:|---:|---:|---:|---:|
| V2.1 replay | 113 | 13.29 | 74.80% | 61.80% | 46.36% |
| Fixed 30 | 154 | 13.29 | 75.40% | 62.40% | 46.66% |
| Fixed 100 | 154 | 21.23 | 89.30% | 85.60% | 48.34% |
| E5 only, dynamic | 0 | 21.18 | 91.30% | 90.60% | 47.96% |
| Full Gemma, dynamic | 977 | 21.15 | 90.50% | 91.00% | 47.62% |
| Full Qwen3.5, dynamic | 977 | 20.71 | 79.90% | 78.60% | 42.48% |
| Matched margin, dynamic | 154 | 21.18 | 91.80% | 91.20% | 48.20% |
| **V2.2 dynamic** | 154 | 21.15 | 92.10% | 91.60% | 48.30% |

Fixed 30 and 100 share the V2.2 router. Dynamic search gained 2.80 points over fixed 100 (95% paired interval 1.65 to 3.98) at roughly the same mean cost. With missing facts the gap was −0.04 points. The test exceeded development targets of 20 reads and 15% reviews. A post-hoc lean option reached 89.6% EM with 19.25 reads and 112 reviews. [Protocol](reproduction/v2/README.md) · [Test results](reproduction/v2/budget_test.json) · [Warm HTTP timings](reproduction/v2/budget_latency.json).

### V2.1 | Selective Gemma review

The GPU app now uses E5 and calls Gemma 4 12B when a fitted model predicts enough benefit. Qwen3.5-9B serves as a control. The historical Qwen3-8B comparisons remain below. Training used the previously inspected extension. The new evaluation excludes all 15,400 earlier starting entities.

| Method | Questions reviewed | Fixed / spoiled vs E5 | Exact match | EM at 10% deletion |
|---|---:|---:|---:|---:|
| E5 + types | 0 | 0 / 0 | 74.00% | 47.06% |
| Qwen3.5-9B | 963 | 14 / 94 | 66.00% | 42.66% |
| Gemma 4 12B | 963 | 10 / 11 | 73.90% | 47.22% |
| Margin < 0.35 | 176 | 9 / 5 | 74.40% | 47.46% |
| Guard only | 963 | 10 / 10 | 74.00% | 47.30% |
| Learned routing | 113 | 3 / 0 | 74.30% | 47.26% |
| **Routing + guard** | 113 | 3 / 0 | 74.30% | 47.26% |

Review volume fell by 88.27% compared with full Gemma on 1,000 new topics. The paired EM difference was +0.40 percentage points with a masked-text cluster bootstrap 95% interval of [-0.82, +1.50]. Counts describe offline replay before deduplication. They do not measure end-to-end speed. See [the full report](reproduction/v2/confirm.json).

Margin gating answered one more question exactly with 63 more reviews. The learned policy triggered no vetoes. On the 320 questions whose masked texts were absent from the historical extension, E5, full Gemma and selective review each answered 234 exactly.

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
