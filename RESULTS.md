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
