"""Single-command end-to-end benchmark harness for KnowledgeForge M0.

Pipeline:
    ingest (gold_v0 + optional corpus manifest) -> extract -> resolve -> truth -> evaluate -> report

Usage:
    python -m benchmarks.e2e.run --extractor pattern
    python -m benchmarks.e2e.run --extractor ner --corpus benchmarks/e2e/corpus/manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from knowledge_forge.config import get_settings
from knowledge_forge.research import extractors, resolve, store, workbench

DEFAULT_GOLD = Path(__file__).resolve().parent / "gold_v0.jsonl"
DEFAULT_REPORTS_DIR = Path(__file__).resolve().parent / "reports"


def load_gold(path: Path = DEFAULT_GOLD) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def _norm(text: str) -> str:
    return resolve.fold(text or "")


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def evaluate_extraction(gold: list[dict], result: dict) -> dict:
    """Compute entity mention and relation F1 against ``gold_v0``."""
    gold_ents = {_norm(e["text"]) for row in gold if not row.get("planted_error") for e in row["entities"]}
    pred_ents = {_norm(e["name"]) for e in result["entities"]}
    for e in result["entities"]:
        for a in e.get("aliases", []):
            pred_ents.add(_norm(a))

    ent_tp = len(gold_ents & pred_ents)
    ent_metrics = _prf(ent_tp, len(pred_ents - gold_ents), len(gold_ents - pred_ents))

    gold_rels = {
        (_norm(r["s"]), _norm(r["p"]), _norm(r["o"]))
        for row in gold
        if not row.get("planted_error")
        for r in row["relations"]
    }
    pred_rels = {(_norm(c["s_name"]), _norm(c["p"]), _norm(c["o_name"])) for c in result["claims"]}
    rel_tp = len(gold_rels & pred_rels)
    rel_metrics = _prf(rel_tp, len(pred_rels - gold_rels), len(gold_rels - pred_rels))
    return {"entities": ent_metrics, "relations": rel_metrics, "gold_entities": len(gold_ents),
            "gold_relations": len(gold_rels)}


def evaluate_resolution(gold: list[dict], result: dict) -> dict:
    """Compute pairwise and B-cubed F1 on gold entity clusters, plus deterministic sanity checks."""
    lookup = result["lookup"]
    gold_mentions: list[tuple[str, str]] = []
    for row in gold:
        if row.get("planted_error"):
            continue
        for e in row["entities"]:
            gold_mentions.append((_norm(e["text"]), e["cluster_id"]))

    # Deduplicate by (folded_name, cluster_id) so each surface form counts once
    uniq = sorted(set(gold_mentions))
    pred_clusters = [lookup.get(name, f"unmatched:{name}") for name, _ in uniq]
    gold_clusters = [cid for _, cid in uniq]

    n = len(uniq)
    tp = fp = fn = 0
    for i in range(n):
        for j in range(i + 1, n):
            same_g = gold_clusters[i] == gold_clusters[j]
            same_p = pred_clusters[i] == pred_clusters[j]
            if same_g and same_p:
                tp += 1
            elif same_p and not same_g:
                fp += 1
            elif same_g and not same_p:
                fn += 1
    pairwise = _prf(tp, fp, fn)

    # B-cubed
    by_g: dict[str, set[int]] = defaultdict(set)
    by_p: dict[str, set[int]] = defaultdict(set)
    for idx, (g, p) in enumerate(zip(gold_clusters, pred_clusters)):
        by_g[g].add(idx)
        by_p[p].add(idx)
    b3_p = sum(len(by_g[g] & by_p[p]) / len(by_p[p]) for g, p in zip(gold_clusters, pred_clusters)) / max(n, 1)
    b3_r = sum(len(by_g[g] & by_p[p]) / len(by_g[g]) for g, p in zip(gold_clusters, pred_clusters)) / max(n, 1)
    b3_f1 = (2 * b3_p * b3_r / (b3_p + b3_r)) if (b3_p + b3_r) else 0.0

    # Deterministic sanity checks
    t_id = lookup.get(_norm("Transformer"))
    tm_id = lookup.get(_norm("the Transformer model"))
    bb_id = lookup.get(_norm("BERT-base"))
    bl_id = lookup.get(_norm("BERT-large"))
    checks = {
        "transformer_merge": bool(t_id and tm_id and t_id == tm_id),
        "bert_variant_split": bool(bb_id != bl_id) if (bb_id and bl_id) else None,
    }
    return {
        "pairwise": pairwise,
        "b_cubed": {"precision": round(b3_p, 4), "recall": round(b3_r, 4), "f1": round(b3_f1, 4)},
        "checks": checks,
    }


def evaluate_calibration_and_planted(gold: list[dict], result: dict, n_bins: int = 5) -> dict:
    """Compute ECE on predicted claim probabilities and check if the planted numeric error was surfaced."""
    gold_rels = {
        (_norm(r["s"]), _norm(r["p"]), _norm(r["o"]))
        for row in gold
        if not row.get("planted_error")
        for r in row["relations"]
    }
    claims = result["claims"]
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for c in claims:
        p = float(c["p_true"])
        hit = int((_norm(c["s_name"]), _norm(c["p"]), _norm(c["o_name"])) in gold_rels)
        idx = min(int(p * n_bins), n_bins - 1)
        bins[idx].append((p, hit))
    total = max(len(claims), 1)
    ece = sum((len(b) / total) * abs(sum(x[0] for x in b) / len(b) - sum(x[1] for x in b) / len(b))
              for b in bins if b)

    # Planted error check: did we detect competing/conflicting evidence or the mutated 61.4 claim?
    planted_flagged = any(
        "61.4" in str(c.get("o_name", "")) or "61.4" in str(ev.get("quote", ""))
        for c in claims
        for ev in c.get("evidence", [])
    ) or bool(result["conflicts"])
    return {"ece": round(ece, 4), "planted_error_detected": planted_flagged}


def _build_passages(gold: list[dict], corpus_path: Path | None, limit: int | None) -> list[dict]:
    passages: list[dict] = []
    for row in gold:
        text = row["text"]
        h = hashlib.sha1(f"{row['source']}\x00{text}".encode()).hexdigest()
        passages.append(
            {
                "id": row["id"],
                "source": row["source"],
                "source_type": row.get("source_type", "text"),
                "text": text,
                "hash": h,
            }
        )
    if corpus_path and corpus_path.exists():
        manifest = json.loads(corpus_path.read_text(encoding="utf-8"))
        for idx, rec in enumerate(manifest.get("records", []), 1):
            text = rec.get("text", "")
            if not text:
                continue
            h = hashlib.sha1(f"{rec['source']}\x00{text}".encode()).hexdigest()
            passages.append(
                {
                    "id": f"corpus#{idx}",
                    "source": rec["source"],
                    "source_type": rec.get("source_type", "text"),
                    "text": text[:4000],
                    "hash": h,
                }
            )
    return passages[:limit] if limit else passages


def run_benchmark(
    extractor_name: str = "pattern",
    gold_path: Path = DEFAULT_GOLD,
    corpus_path: Path | None = None,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    limit: int | None = None,
) -> dict:
    """Execute the full M0 pipeline in an isolated temporary DATA_DIR and return the report dict."""
    gold = load_gold(gold_path)
    passages = _build_passages(gold, corpus_path, limit)

    prev_data_dir = os.environ.get("DATA_DIR")
    with tempfile.TemporaryDirectory(prefix="kf_e2e_") as tmp:
        os.environ["DATA_DIR"] = tmp
        get_settings.cache_clear()
        workbench.reset_cache()
        store.clear()

        gen_fn = None
        if extractor_name in ("llm", "hybrid", "auto"):
            try:
                from knowledge_forge.llm import generate_content
                gen_fn = lambda p: generate_content(p, json_mode=True)  # noqa: E731
            except Exception:  # noqa: BLE001
                gen_fn = None

        ext = extractors.build(extractor_name, generate=gen_fn)
        t0 = time.perf_counter()
        workbench.run_extraction(passages, ext, refresh=True, limit=len(passages))
        t_extract = time.perf_counter() - t0

        t1 = time.perf_counter()
        result = workbench.analyze()
        t_analyze = time.perf_counter() - t1

    if prev_data_dir is None:
        os.environ.pop("DATA_DIR", None)
    else:
        os.environ["DATA_DIR"] = prev_data_dir
    get_settings.cache_clear()
    workbench.reset_cache()

    n_p = max(len(passages), 1)
    report = {
        "extractor": ext.name,
        "counts": {
            "passages": len(passages),
            "quads": result["quads"],
            "fallback_quads": result["fallback_quads"],
            "entities": len(result["entities"]),
            "claims": len(result["claims"]),
            "conflicts": len(result["conflicts"]),
            "merges": len(result["merges"]),
            "ambiguous": len(result["ambiguous"]),
        },
        "timings": {
            "extract_sec": round(t_extract, 4),
            "analyze_sec": round(t_analyze, 4),
            "passages_per_sec": round(n_p / max(t_extract, 1e-6), 2),
        },
        "extraction": evaluate_extraction(gold, result),
        "resolution": evaluate_resolution(gold, result),
        "truth": evaluate_calibration_and_planted(gold, result),
        "top_merges": result["merges"][:10],
        "ambiguous_queue": result["ambiguous"][:10],
        "contested_claims": result["conflicts"][:10],
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "latest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (reports_dir / "latest.md").write_text(_format_md(report), encoding="utf-8")
    return report


def _format_md(r: dict) -> str:
    c, t, ex, res, tr = r["counts"], r["timings"], r["extraction"], r["resolution"], r["truth"]
    lines = [
        f"# E2E Benchmark Report (`{r['extractor']}`)",
        "",
        "## Counts & Timings",
        f"- Passages: **{c['passages']}** | Quads: **{c['quads']}** (fallback: {c['fallback_quads']}) | "
        f"Entities: **{c['entities']}** | Claims: **{c['claims']}** | Conflicts: **{c['conflicts']}**",
        f"- Merges: **{c['merges']}** | Ambiguous queue: **{c['ambiguous']}**",
        f"- Extract: **{t['extract_sec']}s** ({t['passages_per_sec']} passages/s) | Analyze: **{t['analyze_sec']}s**",
        "",
        "## Metrics vs. `gold_v0`",
        f"- Entity F1: **{ex['entities']['f1']}** (P={ex['entities']['precision']}, R={ex['entities']['recall']})",
        f"- Relation F1: **{ex['relations']['f1']}** (P={ex['relations']['precision']}, R={ex['relations']['recall']})",
        f"- Resolution Pairwise F1: **{res['pairwise']['f1']}** | B-cubed F1: **{res['b_cubed']['f1']}**",
        f"- Calibration ECE: **{tr['ece']}** | Planted error surfaced: **{tr['planted_error_detected']}**",
        f"- Sanity checks: `transformer_merge={res['checks']['transformer_merge']}`, "
        f"`bert_variant_split={res['checks']['bert_variant_split']}`",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run KnowledgeForge M0 end-to-end benchmark.")
    parser.add_argument("--extractor", default="pattern", help="pattern | ner | llm | hybrid | auto")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    report = run_benchmark(
        extractor_name=args.extractor,
        gold_path=args.gold,
        corpus_path=args.corpus,
        reports_dir=args.reports_dir,
        limit=args.limit,
    )
    print(_format_md(report))


if __name__ == "__main__":
    main()
