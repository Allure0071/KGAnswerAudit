# V2 | Model scope

The browser uses multilingual-e5-small with a learned 128-dimensional projection and class prototypes. V2.2 compares predicted correction and harm probabilities for Gemma 4 12B. The archived V2.1 router used ridge regression. The default policy can skip review or veto a conflicting attribute. The new selector uses both previously inspected extensions. A depth-eight tree estimates the marginal utility of continued traversal. Thresholds target average development cost and impose no per-request latency guarantee. Its score is a predicted difference in exact match, not a probability. Full Gemma and Qwen3.5-9B are selectable, alongside historical Qwen3-8B. All foundation models are frozen. Generation failures retain the original order. An unsupported-term list and a small entity linker cover a finite scope. The challenge set is programmatic.

The deployed structural tree estimates the risk of a partial list from search state and support features. Training uses known paths. Scores are advisory under plan errors and distribution shift. The joint semantic calibrator is an offline diagnostic. See [training and inference](reproduction/v2/README.md).

## Archived V1 model

<!-- V1 -->

# Completeness risk model

**Intended use.** Rank the likelihood of an incomplete nonempty list after exhaustive execution of a validated, positive 2-hop or 3-hop movie query. A high score triggers a warning. It cannot prove that an individual fact is absent.

**Training.** Logistic regression with L2 regularization, four grouped folds, equal aggregate weight per question, then one-dimensional sigmoid calibration. Training covers the original graph and five masks each at 5% and 10%. Development uses new seeds, with alternating question indices for calibration and threshold selection. The operating threshold is the development 80th percentile, about 0.585. Ranking at fixed coverage is a separate offline calculation.

**Inputs.** Log answer count, depth, log minimum and median visited degree, empty-branch rate, log median path multiplicity, maximum shared dependency, proportion of answers with a mandatory fact, maximum upstream dependency and relation-family indicators. See [weights](configs/models.json).

**Limits.** The graph cannot expose facts that have disappeared completely. The model can over-warn for long lists and miss plausible short lists. The 20% intervention is outside training. Synthetic mode disables inference. Unknown templates elicit a clarification. These estimates do not represent factual correctness or free-form comprehension.
