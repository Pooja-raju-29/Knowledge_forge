# M0 End-to-End Evaluation Harness

This directory contains the M0 benchmark harness for KnowledgeForge's research workbench.

## Files
- `fetch_corpus.py` — Downloads ~25 efficient-attention arXiv abstracts + 5 open educational texts + 2 non-ML texts into `benchmarks/e2e/corpus/manifest.json` (gitignored). Verifies and records license metadata.
- `gold_v0.jsonl` — Seed gold set (14 annotated passages across ML research, statistics/linear algebra education, biology, and economics, plus 1 planted numeric error case).
- `run.py` — Single-command runner (`ingest -> extract -> resolve -> truth -> evaluate -> report`).

## Usage

Run on the offline seed gold set (no network required):
```bash
python -m benchmarks.e2e.run --extractor pattern
```

Download the full ~32-source corpus and evaluate on it:
```bash
python -m benchmarks.e2e.fetch_corpus
python -m benchmarks.e2e.run --extractor pattern --corpus benchmarks/e2e/corpus/manifest.json
```

Reports are written to `benchmarks/e2e/reports/latest.json` and `benchmarks/e2e/reports/latest.md` (gitignored).
