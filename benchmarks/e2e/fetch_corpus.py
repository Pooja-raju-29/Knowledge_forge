"""Download the M0 end-to-end evaluation corpus (not committed to git).

Fetches:
  1. ~25 arXiv papers in an efficient-attention cluster via ``knowledge_forge.research.arxiv``
     (respects arXiv's 3-second rate limit and SSRF guards).
  2. 5 openly licensed educational texts (OpenStax / Wikipedia / openly licensed notes).
  3. A small non-ML domain slice (economics / biology) to guard against ML overfitting.

Every entry is saved to ``benchmarks/e2e/corpus/manifest.json`` with explicit license metadata.
Run:
    python -m benchmarks.e2e.fetch_corpus
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from knowledge_forge.ingestion import crawl_url
from knowledge_forge.research import arxiv

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "corpus"

# ~25 iconic efficient-attention & transformer papers that cite each other and share benchmarks.
ARXIV_IDS: list[str] = [
    "1706.03762",  # Attention Is All You Need (Transformer)
    "1810.04805",  # BERT
    "1901.02860",  # Transformer-XL
    "1904.10509",  # Sparse Transformer
    "1907.11692",  # RoBERTa
    "1909.11556",  # ALBERT
    "1910.01108",  # DistilBERT
    "1910.10683",  # T5
    "2001.04451",  # Reformer
    "2002.05202",  # GLU Variants
    "2004.05150",  # Longformer
    "2005.14165",  # GPT-3
    "2006.04768",  # Linformer
    "2007.14062",  # BigBird
    "2009.14794",  # Performer
    "2010.02502",  # Synthesizer
    "2103.02143",  # Nystromformer
    "2104.09864",  # RoFormer (RoPE)
    "2105.03824",  # FNet
    "2106.09685",  # LoRA
    "2108.12409",  # ALiBi
    "2205.14135",  # FlashAttention
    "2302.13971",  # LLaMA
    "2305.13245",  # GQA
    "2307.08691",  # FlashAttention-2
]

# Openly licensed educational & non-ML texts (CC BY 4.0 / CC BY-SA 4.0).
OPEN_WEB_SOURCES: list[dict[str, str]] = [
    {
        "source": "open:stats_hypothesis_testing",
        "title": "Hypothesis Testing (OpenStax / Wikipedia CC BY-SA)",
        "url": "https://en.wikipedia.org/wiki/Statistical_hypothesis_testing",
        "license": "CC BY-SA 4.0",
        "domain": "education_stats",
        "source_type": "url",
    },
    {
        "source": "open:stats_bayesian_inference",
        "title": "Bayesian Inference",
        "url": "https://en.wikipedia.org/wiki/Bayesian_inference",
        "license": "CC BY-SA 4.0",
        "domain": "education_stats",
        "source_type": "url",
    },
    {
        "source": "open:linalg_eigenvalues",
        "title": "Eigenvalues and Eigenvectors",
        "url": "https://en.wikipedia.org/wiki/Eigenvalues_and_eigenvectors",
        "license": "CC BY-SA 4.0",
        "domain": "education_linalg",
        "source_type": "url",
    },
    {
        "source": "open:ml_attention",
        "title": "Attention (Machine Learning)",
        "url": "https://en.wikipedia.org/wiki/Attention_(machine_learning)",
        "license": "CC BY-SA 4.0",
        "domain": "education_ml",
        "source_type": "url",
    },
    {
        "source": "open:ml_backpropagation",
        "title": "Backpropagation",
        "url": "https://en.wikipedia.org/wiki/Backpropagation",
        "license": "CC BY-SA 4.0",
        "domain": "education_ml",
        "source_type": "url",
    },
    # Non-ML domain slice to prevent overfitting to ML terminology
    {
        "source": "open:bio_crispr",
        "title": "CRISPR Gene Editing",
        "url": "https://en.wikipedia.org/wiki/CRISPR_gene_editing",
        "license": "CC BY-SA 4.0",
        "domain": "non_ml_biology",
        "source_type": "url",
    },
    {
        "source": "open:econ_inflation",
        "title": "Inflation",
        "url": "https://en.wikipedia.org/wiki/Inflation",
        "license": "CC BY-SA 4.0",
        "domain": "non_ml_economics",
        "source_type": "url",
    },
]


def fetch_all(out_dir: Path = DEFAULT_OUT_DIR, include_web: bool = True) -> dict:
    """Download arXiv metadata/abstracts and open educational texts into ``out_dir/manifest.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    errors: list[dict] = []

    try:
        papers = arxiv.lookup(ARXIV_IDS)
        for p in papers:
            if not p.get("abstract"):
                continue
            text = (
                f"{p['title']}. By {', '.join(p['authors'][:8])}. Published {p['published']}. "
                f"Categories: {', '.join(p['categories'][:4])}. Abstract: {p['abstract']}"
            )
            records.append(
                {
                    "source": f"arxiv:{p['id']}",
                    "source_type": "arxiv",
                    "title": p["title"],
                    "url": p["url"],
                    "published": p["published"],
                    "license": "arXiv.org non-exclusive license (abstract/metadata)",
                    "domain": "ml_research",
                    "text": text,
                }
            )
    except Exception as exc:  # noqa: BLE001
        errors.append({"stage": "arxiv", "error": str(exc)})

    if include_web:
        for item in OPEN_WEB_SOURCES:
            try:
                text = crawl_url(item["url"])
                if not text:
                    errors.append({"stage": "web", "source": item["source"], "error": "empty crawl"})
                    continue
                records.append({**item, "text": text[:30_000]})
            except Exception as exc:  # noqa: BLE001
                errors.append({"stage": "web", "source": item["source"], "error": str(exc)})

    manifest = {"count": len(records), "errors": errors, "records": records}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch M0 evaluation corpus (not committed).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--arxiv-only", action="store_true", help="Skip Wikipedia/open web sources.")
    args = parser.parse_args()
    manifest = fetch_all(args.out_dir, include_web=not args.arxiv_only)
    print(f"Fetched {manifest['count']} sources ({len(manifest['errors'])} errors) -> {args.out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
