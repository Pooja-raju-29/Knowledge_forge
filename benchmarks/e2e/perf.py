"""CPU performance & scalability benchmark for KnowledgeForge research stages.

Measures wall-clock latency at 500 passages / 2,000 quads / 1,000 claims:
    python -m benchmarks.e2e.perf
"""
from __future__ import annotations

import os
import tempfile
import time

from knowledge_forge.config import get_settings
from knowledge_forge.research import analysis, resolve, store, truth, workbench


def run_perf(n_passages: int = 500, n_quads: int = 2000) -> dict[str, float]:
    """Benchmark SQLite WAL store, FAISS entity resolution, Bayesian truth, and graph synthesis."""
    passages = [
        {"id": f"src{i % 25}#{i}", "source": f"arxiv:2401.{i % 25:05d}", "source_type": "arxiv",
         "text": f"Method_{i % 60} evaluates on Dataset_{i % 15} with metric {80 + (i % 10)}.", "hash": f"h{i}"}
        for i in range(n_passages)
    ]
    quads = [
        {"s": f"Method_{i % 60}", "p": "evaluates_on", "o": f"Dataset_{i % 15}", "s_type": "Technology",
         "o_type": "Concept", "time": "", "negated": False, "conf": 0.85, "source": f"arxiv:2401.{i % 25:05d}",
         "passage": f"src{i % 25}#{i % n_passages}",
         "quote": f"Unique passage {i} evaluates Method_{i % 60} on Dataset_{i % 15}.", "fallback": False}
        for i in range(n_quads)
    ]
    stypes = {f"arxiv:2401.{i:05d}": "arxiv" for i in range(25)}

    prev = os.environ.get("DATA_DIR")
    with tempfile.TemporaryDirectory(prefix="kf_perf_") as tmp:
        os.environ["DATA_DIR"] = tmp
        get_settings.cache_clear()
        store.clear()

        t0 = time.perf_counter()
        store.add(passages, quads, stypes)
        t_store = time.perf_counter() - t0

        t1 = time.perf_counter()
        mentions = [{"name": q[k], "type": q[t], "source": q["source"]}
                    for q in quads for k, t in (("s", "s_type"), ("o", "o_type"))]
        res = resolve.resolve(mentions)
        t_resolve = time.perf_counter() - t1

        t2 = time.perf_counter()
        claims = [{"s": res["lookup"][resolve.fold(q["s"])], "p": q["p"],
                   "o": res["lookup"][resolve.fold(q["o"])], "time": "", "negated": False,
                   "conf": q["conf"], "source": q["source"], "quote": q["quote"], "speaker": "self_paper"}
                  for q in quads]
        priors = {s: 0.7 for s in stypes}
        tr = truth.discover(claims, priors)
        t_truth = time.perf_counter() - t2

        t3 = time.perf_counter()
        for c in tr["claims"]:
            c["s_name"], c["o_name"], c["status"] = c["s"], c["o"], "likely"
        g_in = {"entities": res["entities"], "claims": tr["claims"], "conflicts": tr["conflicts"]}
        ga = analysis.analyze_graph(g_in)
        syn = analysis.literature_synthesis(g_in)
        t_graph = time.perf_counter() - t3

    if prev is None:
        os.environ.pop("DATA_DIR", None)
    else:
        os.environ["DATA_DIR"] = prev
    get_settings.cache_clear()
    workbench.reset_cache()

    return {
        "passages": n_passages,
        "quads": n_quads,
        "entities": len(res["entities"]),
        "claims": len(tr["claims"]),
        "communities": len(ga["communities"]),
        "gaps": len(syn["research_gaps"]),
        "store_sec": round(t_store, 4),
        "resolve_sec": round(t_resolve, 4),
        "truth_sec": round(t_truth, 4),
        "graph_sec": round(t_graph, 4),
        "total_sec": round(t_store + t_resolve + t_truth + t_graph, 4),
    }


if __name__ == "__main__":
    print(run_perf())
