![KGAnswerAudit](assets/header.svg)

<div align="center">

**English** · [简体中文](README_CN.md)

[Model card](MODEL_CARD.md) · [Results](RESULTS.md) · [Reproduction](reproduction/README.md) · [Architecture](ARCHITECTURE.md) · [Docs](docs/README.md)

![Python](https://img.shields.io/badge/Python-3.9%2B-3068ba) ![Version](https://img.shields.io/badge/Version-1.0.0-13795e) [![Checks](https://github.com/Allure0071/KGAnswerAudit/actions/workflows/checks.yml/badge.svg)](https://github.com/Allure0071/KGAnswerAudit/actions/workflows/checks.yml)

</div>

**KGAnswerAudit** measures two reasons an evidence-backed list may be incomplete. A query can stop before reaching all branches, or a fact may be missing from the graph itself. The browser demo lets you pause a search, inspect its evidence and compare the result with a separate reference snapshot.

| Experiment | Evidence | Interpretation |
| --- | --- | --- |
| Resume vs restart, 30 reads | 50.25% vs 47.74% exact match | Reusing the frontier avoids a repeated prefix |
| Risk at 80% coverage | 27.34% vs 27.54% for basic features | The paired interval includes zero |
| Show with a warning vs suppress | 69.13% vs 61.15% displayed recall | Same set of ordinary answers |

These results use validated relation plans, 2,000 selected MetaQA questions and five 10% deletion snapshots. They do not measure unrestricted language understanding.

## Run the explorer

From the repository root with Python 3.9–3.12 in an isolated environment:

```bash
python -m pip install -e .
python -m uvicorn kgaudit.server:app --host 127.0.0.1 --port 8764
```

Open [the local app](http://127.0.0.1:8764). The default synthetic graph needs no download. The Chinese UI includes a question template selector, an evidence viewer, a reference comparison and the archived experiment summary. Follow the [reproduction guide](reproduction/README.md) to enable MetaQA.

## Verify

```bash
python -m unittest discover -s tests -v
```

[Data availability](AVAILABILITY.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Roadmap](ROADMAP.md)
