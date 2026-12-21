# Study index

Use [V2 replication](v2/README.md) for the current study. The procedures below regenerate V1 in a separate checkout.

<!-- V1 -->

# Reproduce the study

Use Python 3.9 as in the original run. From the checkout root install `python -m pip install -r requirements.txt`. Obtain the [MetaQA text release](https://github.com/yuyuz/MetaQA) with `kb.txt` and `2-hop` and `3-hop` folders. Each needs qa_train.txt, qa_train_qtype.txt, qa_dev.txt and qa_test.txt under the hop folder or its vanilla subfolder. Compare source hashes with [split.json](split.json).

```bash
python scripts/configure.py PATH_TO_METAQA
python -m kgaudit.prepare
python -m uvicorn kgaudit.server:app --host 127.0.0.1 --port 8764
```

Stop the local server before rerunning the full study in a fresh checkout. The following commands replace generated models and summaries in that checkout.

```bash
python -m kgaudit.collect train dev
python -m kgaudit.study train
python -m kgaudit.collect test
python -m kgaudit.study evaluate
python -m kgaudit.verify_policy
python -m kgaudit.audit
```

Training, development and test use seed ranges 100–104, 200–204 and 300–304. Keys 5, 10 and 20 denote random deletion percentages. Key 30 is a separate actor-edge stress condition (one seed, 399). For each question the local gzip row stores index, condition, seed, gold and visible counts, traversal cost, features, checkpoints and restart statistics. Outputs stay under local/. Small numeric differences can occur across numerical libraries.

The initial freeze manifest predates a reporting correction in study.py. Its original hash is retained. See CHANGELOG.md for the scope. Use the corrected evaluator for reproduction.
The byte hashes in initial-freeze.json cover the original pre-format source files. The release run uses the formatted sources and the corrected evaluator in freeze.json.

The local scores.json columns are question index, deletion percentage, seed and score. The archived freeze.json predates the 1.0.1 reporting fix. policy_check.json records independent counts obtained directly from the five 10% graphs.
