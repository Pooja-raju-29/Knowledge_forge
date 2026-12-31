# Fresh Contributor Issues

Looking to contribute to KnowledgeForge? Below are self-contained, ready-to-claim issues across the research workbench, `forge-extract`, evaluation, and UI. See [CONTRIBUTING.md](../CONTRIBUTING.md) for dev setup (`ruff check .` and `pytest -q`).

---

## M0 — Evaluation & Gold Data
- **`[Good First Issue]` Expand `benchmarks/e2e/gold_v0.jsonl` with non-ML passages**
  - Add 15–20 annotated passages from OpenStax (physics, biology, macroeconomics) using the `gold_v0.jsonl` schema so evaluation doesn't overfit to ML papers.
- **`[Benchmark]` Add QASPER-style QA evaluation vs. plain RAG**
  - Compare `research.analysis.retrieve()` against `KnowledgeBase.search()` on 15 multi-paper questions over the `benchmarks/e2e/corpus/` set.

## M1 — Section-Aware Parsing & Provenance
- **`[M1]` Table & figure-caption extraction into structured result tuples**
  - Extend `knowledge_forge/research/parser.py` (`parse_pdf_sections`) to emit normalized `(method, dataset, metric, value)` rows from extracted Markdown tables and figure captions.
- **`[M1]` Wire `parser.parse_sections` & `extract_abbreviations` into `workbench.passages_from_kb`**
  - Preserve section headings and character offsets per passage, and feed in-document abbreviation pairs into `resolve.resolve()`.

## M2 — Entity Resolution & Dedup v2
- **`[M2]` FAISS embedding blocking in `knowledge_forge/research/resolve.py`**
  - Add nearest-neighbor candidate blocking using `faiss-cpu` alongside the existing rare-token blocker.
- **`[M2]` Constrained clustering & `variant_of` edges**
  - Replace transitive `_UF` union-find with constrained correlation clustering so `BERT-base` and `BERT-large` stay separate and link via `variant_of` to `BERT`.
- **`[M2]` External KB linkers (OpenAlex, Wikidata, Papers With Code) + NIL**
  - Add optional external ID linking with an explicit `NIL` ("not in KB") fallback.

## M3 — `forge-extract` Compact Model (CPU ONNX + Contributor GPU Runs)
- **`[M3]` Standalone `forge-extract` package skeleton + `knowledge_forge.extractors` entry point**
  - Create a standalone `pip`-installable package with ONNX int8 CPU inference and register it via `knowledge_forge.extractors`.
- **`[M3]` Reproducible GPU training recipe (GLiNER-style multi-head on SciERC/SciER/SciREX/ScienceIE)**
  - Publish training scripts & config for contributors with GPUs to train the ~150M-param encoder and export ONNX int8 weights.

## M4 — Bayesian Truth Layer v2
- **`[M4]` Random-effects numeric pooling for competing benchmark values**
  - Pool numeric results (e.g., `87.2` vs `88.1` on the same dataset/metric) in `knowledge_forge/research/truth.py` instead of treating normal variance as a hard conflict.
- **`[M4]` Citation-aware discounting & copy detection**
  - Discount dependent citations so `Paper B` citing `Paper A` does not count as independent confirmation.

## M5 & UI
- **`[UI]` Research Workbench Review Queue & Entity Dossier Drawer**
  - Extend `static/research.js` so users can approve/reject `ambiguous_queue` pairs (`must-link` / `cannot-link`) and inspect per-entity dossiers from `/api/research/entity`.
- **`[M5]` Bridge `prerequisite_of` claims into the Legacy Tutor**
  - Feed resolved `prerequisite_of` edges from `research/workbench.py` into `learning.py` / `belief.py` so the Learn tab can teach directly from newly ingested papers.
