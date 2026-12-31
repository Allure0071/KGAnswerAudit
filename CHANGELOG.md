# V2.3.0

Added a 500-entity replication, paired budget decomposition, development curves and selective risk diagnostics. The [V2.2 policy](https://github.com/Allure0071/KGAnswerAudit/tree/ca135fb) is unchanged.

# V2.2.0

Added a correction-versus-harm gate, resumable search, staged cost decisions, a fresh holdout, matched-cost controls, a post-hoc sensitivity sweep and HTTP timing. [V2.1](https://github.com/Allure0071/KGAnswerAudit/tree/e0c62c17d0e7f43346b31617762982946f77f212) preserves the previous implementation.

# V2.1.0

Added a Gemma 4 12B review policy, attribute checks, full Qwen3.5 control and a separate topic holdout. The previous multi-model comparison is preserved at [41ac48b](https://github.com/Allure0071/KGAnswerAudit/commit/41ac48bf22f8c7c97c3de98b5075c1eb77eb29b8).

# V2.0.0

Added multilingual planning, constrained local reranking, a held-out comparison of three models, budgeted tree search, graded display, a BRINK diagnostic and an interactive explorer. [V1.0.1](https://github.com/Allure0071/KGAnswerAudit/tree/v1.0.1) preserves the previous code and reports.

<!-- V1 -->

# Changelog

## 1.0.1

The policy evaluation previously keyed scores by question and seed, allowing 20% deletion runs to overwrite 10% runs. The key now includes the deletion rate. At 30 reads the graded rule gives 6,649 ordinary answers and 1,407 warnings, with 142 unnecessary warnings. Binary displayed recall is 60.41%. R80, intervals, model weights and traversal results are unchanged. A separate traversal verifies all five policies.

## 1.0.0

Initial research snapshot. The risk curve and the few-shot diagnostic originally pooled equal seed numbers across deletion rates. The evaluator now restricts both to 10% deletion. No weights, primary R80 values, bootstrap intervals or policy results changed. The archived training manifest preserves the pre-correction study.py digest. The regression check verifies that the curve and primary estimates agree.
