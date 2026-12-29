# V2.2 | When to review and when to stop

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

# V2.1 | Selective Gemma review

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

The margin and learned ablations use Gemma. The uniform expectation at matched review volume with the guard was 74.00%. The explicit target veto fired 0 times under routing. Of 552 masked forms, multiple topics may share wording. There were 680 questions with forms seen in the historical extension. On remaining topics, routed EM was 73.12% versus 73.12% with full Gemma. The deletion interval versus full Gemma was [-0.79, +0.75] percentage points. These are within-benchmark comparisons on a shared graph. No equivalence margin was specified.

# V2 | Paired benchmarks

The 1,000 additional NTM questions have unique starting entities excluded from both earlier cohorts. Each planner receives the same ordered shortlist. At most three paths share 30 edge reads. The first nonempty result takes priority.

| Reranker | Top-1 | Exact match | Reads |
|---|---:|---:|---:|
| No reranking | 90.40% | 72.30% | 13.58 |
| Qwen3.5-9B | 82.40% | 65.80% | 13.21 |
| Gemma 4 12B | 90.80% | 72.90% | 13.44 |
| Qwen3-8B | 63.40% | 56.40% | 12.91 |

See [configuration selection](reproduction/v2/selection.json), [graph damage](reproduction/v2/combined.json), [MCTS ablation](reproduction/v2/integration.json) and [all metric definitions](reproduction/v2/README.md).

The original V2 study uses 2,000 topics and five fixed 10% masks. Adaptive search saved 9.68% of reads relative to the fixed cap of 30 with a 0.42 percentage point EM loss. It missed the 15% cost target. On BRINK-family the supplied rule and query direction restored every hard target in the damaged graph but only 45/198 whole answer sets were correct.

## Archived V1 results

<!-- V1 -->

# Results

The benchmark uses 2,000 distinct starting entities, with equal counts of two- and three-hop queries. At 10% random deletion, 8,904 of 10,000 question-snapshot pairs retained at least one answer after traversal. Of those, 40.11% were proper subsets. All 10,000 pairs count in the budget and policy tables.

## Miss risk among the lowest-scoring 80% of nonempty lists

| Features | 5% deletion | 10% | 20% |
| --- | ---: | ---: | ---: |
| Random | 27.43% | 40.41% | 55.03% |
| Count | 15.61% | 27.69% | 44.30% |
| Count, depth and family | 15.44% | 27.44% | 44.03% |
| Basic structure | 15.53% | 27.54% | 44.08% |
| Full | 15.24% | 27.34% | 44.13% |

The paired full-minus-basic difference at 10% is −0.197 percentage points. A 2,000-draw bootstrap by starting entity gives [−0.294, +0.056] percentage points. Five masks share the same questions. The new features do not establish a reliable gain.

## Budget and display

At a cumulative cap of 30 reads, checkpointing after ten reads yields 50.25% exact match compared with 47.74% for restarting with the remaining budget. The endpoint is identical to a single uninterrupted scan. Showing uncertain lists with a warning retains 69.13% of reference items on average versus 60.41% under binary rejection. Of 1,407 warnings, 142 concern already complete lists.

## Interpretation

The exact template parser accepted 0 of 60 alternate phrasings from 15 new patterns and rejected all 30 unsupported examples. These are constructed probes, not a natural-language benchmark. Primary scores condition on a correct plan and an exact reference-graph match.

[Detailed metrics](reproduction/results.json) · [Split audit](reproduction/split.json) · [Implementation audit](reproduction/audit.json)

## Fixed threshold audit

With 30 reads, 6,649 of 10,000 cases receive ordinary answers, including 4,883 exact lists. Their miss risk is 26.56%. Another 1,407 lists receive warnings, and 1,944 queries have no answer to show. Binary rejection suppresses the warned lists as well. The displayed recall difference is 8.72 percentage points. See the [direct replay check](reproduction/policy_check.json).
