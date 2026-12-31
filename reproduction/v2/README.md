# Reproduce the second study

Run from a fresh checkout in the repository root. Rebuilding overwrites derived files and reports. Keep the original reports in Git for comparison. Use Python 3.9, a compatible NVIDIA driver and a CUDA build of PyTorch for the encoder. Other versions can change timings and model decisions. No model API keys are needed.

## Web demo

```bash
python -m pip install -e .
python -m uvicorn v2.app:app --host 127.0.0.1 --port 8778
```

Without data this opens a small constructed teaching graph. Its two- and three-hop examples illustrate evidence and budgets. The chart tab always shows historical MetaQA results. Stop the web process before changing data or fitting models.

## Restore data

1. Obtain [MetaQA](https://github.com/yuyuz/MetaQA) under its original terms. The source directory must contain kb.txt and the 2-hop and 3-hop folders. Each needs qa_train_qtype.txt and vanilla train/dev/test files. Verify SHA-256 against [split.json](split.json).
2. Run the commands below. The bootstrap rebuilds both V1 exclusion manifests and V2 cohorts. The latter contain 4,000 training, 1,200 development and 2,000 test topics. No previous package of private examples is required.
3. For paraphrase evaluation, copy 2-hop/ntm/qa_dev.txt and qa_test.txt to local/2qa_dev.txt and local/2qa_test.txt. Repeat for 3-hop using the prefix 3. Check against [checks.json](checks.json).
4. For the rule-conditioned diagnostic obtain test.tsv and both knowledge_graph_*.tsv files from [BRINK-family](https://huggingface.co/datasets/ZDZR/BRINK-family). The rule and direction bit are supplied. The solver receives no answer IDs.

```bash
python -m pip install -e ".[study]"
python scripts/configure.py PATH_TO_METAQA
python -m v2.bootstrap
python -m v2.study
python -m v2.checks
python -m v2.brink PATH_TO_BRINK
```

## Run the enhanced app

The study used [multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small) from a local directory containing the tokenizer, configuration and model.safetensors. Set E5_PATH in the shell that runs Python. Projection weights are fitted locally. To use the reported search and risk policy you can keep the committed policy.json.

```powershell
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==4.53.3 sentencepiece
$env:E5_PATH = 'E:\models\multilingual-e5-small'
python -m v2.semantic --fit-only
$env:OLLAMA_HOST = '127.0.0.1:11439'
$env:OLLAMA_NUM_PARALLEL = '1'
$env:OLLAMA_NO_CLOUD = '1'
ollama serve
```

In a second PowerShell window with the same Python environment, set E5_PATH and OLLAMA_HOST again. Use Ollama 0.40.16 or a compatible release. Models are loaded individually. For the main model alone only the first pull is needed. For the full study obtain all three. Match the digests in the dev reports because model tags may change.

```powershell
ollama pull gemma4:12b
ollama pull qwen3.5:9b
ollama pull qwen3:8b-q4_K_M
python -m uvicorn v2.app:app --host 127.0.0.1 --port 8778
```

The app sends a masked question and candidates to the loopback endpoint. The default uses two demonstrations and enumerated letter choices for Gemma 4 12B. Qwen3.5 and the historical Qwen3 control validate the letter after decoding. Each method considers at most five candidates with compatible first relations. With no compatible paths it retains the top raw candidates. The information panel shows the E5 score margin before reranking. A failed local call triggers an explicit E5 fallback. The exact-template route and structurally unique candidates can bypass generation. E5 and the short-list experiments use known English graph names. A model cannot return arbitrary factual answers.

## Rebuild all language comparisons

Stop the web app, keep the loopback model service running, and use an empty local cache for new runs. A partially completed run with identical prompts, engine, seed and model digests may be resumed. Cached runs replay original latency observations. Never carry caches across changes to the protocol.

```bash
python -m v2.language
python -m v2.ntm
python -m v2.semantic
python -m v2.transfer
python -m v2.holdout
python -m v2.panel q3 dev
python -m v2.panel q35 dev
python -m v2.panel gemma dev
python -m v2.panel q35 new
python -m v2.panel gemma new
python -m v2.panel q3 new
python -m v2.combined
python -m v2.integration
python -m v2.robustness
python -m v2.paired
python -m v2.bilingual prepare
python -m v2.bilingual schema
python -m v2.bilingual q35
python -m v2.bilingual gemma
python -m v2.bilingual q3
python -c "from v2.holdout import make; make(True)"
python -m v2.calibrate
python -m v2.freeze
python -m v2.confirm
python -c "from v2.holdout import make; make('budget')"
python -m v2.train_budget
python -m v2.collect_budget
python -m v2.eval_budget
python -m v2.sensitivity
python -m v2.latency
python -m v2.audit_release
python -m unittest discover -s tests -v
```

The first four commands reproduce the original Qwen3 design, including its full 36-way prompt. The additional cohort excludes every earlier topic. Two post-validation options were added during development after observing sensitivity to constrained string decoding. The prompt stays fixed, and a single allowed letter is checked after generation. The Qwen3.5 development run selects a common non-thinking configuration by exact match, then first-choice accuracy and smaller candidate count. Configuration and exact topic-order digests are recorded in the released reports. Thinking trials have a 160-token generation cap. Inspect invalid counts before attributing any decisions to the model. An invalid choice retains the first candidate. The web app can also request clarification when falling back with a very small margin. The panel estimates forced choices and bypasses the web template shortcut.

## Budget study in V2.2

Use the GPU environment and local model service above. Seed 220431 samples 700 fresh entities per hop, reserving the first 200 of each for development. All 17,800 starting entities across the split files are unique. Intermediate entities and masked wording can repeat.

- **budget_dev.json** and **budget_policy.json** freeze a 100-read review target and staged retrieval before evaluation. Training reuses the 2,000 extension questions from V2 and V2.1. The review grid compares margin, ridge, random forest and separate logistic models. The utility target is the best future increase in EM plus 0.1 times F1 per extra read. Tune for highest development EM under 20 mean reads, then F1 and cost.
- **budget_models.json** records the two local model digests and a 30-read legacy reference from cache creation. The matched experiment is in **budget_test.json**. Vectors give EM, F1, reads, false-answer incidence and first-choice accuracy. The V2.1 replay retains its original fallback. Other strategies share cumulative cursors. Empty exhausted paths may fall back. Five masks reuse original plans. Intervals are dynamic minus comparator, with 2,000 paired masked-text cluster draws. The matched cost mixture is descriptive with a fixed mixing coefficient. The matched margin policy ranks this test batch without labels.
- **budget_sensitivity.json** sweeps five development ceilings with 40 development reviews after inspecting the test. The optional lean setting uses 18. These rows are exploratory.
- **budget_latency.json** reports warmed sequential loopback trials with no simultaneous study job. The 60 questions are shared across three configurations. Counts give actual model calls, errors and exact sets. Chinese probes replay 100 constructed examples. The live API may use a template shortcut or request clarification. Timings are hardware-dependent.

## Selective review in V2.1

Use a clean local directory for a new run. Cache entries depend on the prompt, engine, configuration and candidate order. Keep the historical extension for fitting. A second holdout (seed 122123) excludes all 15,400 preceding starting entities, including the first extension. Each hop count contributes 500 answer-verified topics. Templates, facts and intermediate entities may overlap.

1. **calibration.json** compares enum decoding and letter validation for Gemma on 120 development questions per hop (seed 820). Select higher exact match, then top-1 accuracy, then fewer invalid outputs. Rerun the historical extension with the winning format if needed. Qwen3.5 keeps its original validated-letter mode. This compares deployment recipes.
2. **router.json** fits a ridge model to the paired change in exact match for guarded Gemma versus type-filtered E5. The 18 inputs include an intercept, ambiguity, path diversity and explicit target agreement. The unpenalized intercept and squared-error penalty of 5 are fixed. The development grid covers 10–50% of eligible cases. Ties in net wins favor fewer calls. No new holdout scores enter this step.
3. **confirm.json** replays stored full-model choices, with original-graph plans held fixed across five 10% deletion masks. Each clean/drop vector contains top-1, exact match, set F1, reads and false-positive incidence. Calls count triggered questions before deduplication. Unique counts refer to distinct question/shortlist pairs. Compare GPU timings only within the same run. The uniform expectation allocates the same question count at random among eligible cases with the target guard. The guard vetoes changes away from a single explicit target already matched by E5.
4. Confidence intervals resample masked-text clusters 2,000 times. The graph masks are averaged within topics. Seen/unseen refer only to the historical extension. Offline evaluation uses supplied starting entities. The app links raw input, shortcuts exact templates and may ask for clarification. No user study is implied.

## Reading the data

- **study.json** stores exact match, mean recall, mean reads and search time in microseconds. A zero in the last column marks an untimed run. Deletion seeds are 610 through 614. The graded vector contains ordinary coverage, warning coverage, unnecessary warning fraction, ordinary error fraction, displayed recall gain and its interval. Fractions use all test observations.
- **semantic.json** stores link success, top-1, top-3, exact match, recall and reads for constructed prompts. Negative groups use refusal success in the second column. The old subset is regression only. A common unsupported-term filter precedes classification.
- **ntm.json** and the new panel means start with top-1, top-3, exact match, recall, reads and answer F1. Panel means append candidate coverage. The E5-only and type-filtered controls differ in candidate pruning. Timings are request median and 95th percentile in ms. Inference request counts are deduplicated by masked question and ordered choices.
- **combined.json** uses a frozen clean-graph plan for each topic and reports top-1, exact match, recall, reads and any false answer. The confidence gate uses a margin of 0.35. The interactive app instead reads available types from the current graph.
- **integration.json** compares Qwen3.5 with priority traversal, progressive MCTS and progressive MCTS with a decaying genetic prior, in that order. Each vector gives exact match, recall and reads. Intervals are paired percentile estimates over topics after averaging over five fixed masks.
- **secondary_*.json** replays 100 constructed Chinese questions and 60 legacy paraphrases with the frozen choices. All rows are regression probes.
- **paired.json** counts paired wins and losses and resamples 553 masked-text clusters, preserving within-cluster topic counts. The optional Windows sampler in scripts/gpu_v2.ps1 records dedicated and shared process memory maxima while running the panels. Start it separately while serving one model at a time. The service-reported size_vram can differ from these WDDM readings.
- **overlap.json** separates the additional sample by masked-text overlap with the earlier NTM test, NTM development and vanilla training templates. This exploratory subset analysis uses the same predictions.
- **brink.json** reports counts of exact sets, mean recall, precision (zero on empty) and hard answer recall. It does not measure open-ended QA.

## V2.3 replication

[Protocol, commands, output schema and limitations](../../docs/AUDIT.md).
