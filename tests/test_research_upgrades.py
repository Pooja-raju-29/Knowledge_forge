"""Offline tests for M1–M5 non-GPU upgrades (Schwartz-Hearst, tables, FAISS blocking, variants, pooling, EIG)."""
from __future__ import annotations

import pytest

from forge_extract import ForgeExtractor
from forge_extract.onnx_runtime import WeightsNotFoundError
from knowledge_forge.research import parser, quads, resolve, truth, workbench


def test_schwartz_hearst_mixed_case_and_equations() -> None:
    text = (
        "We evaluate on natural language understanding (NLU) and general matrix multiply (GEMM).\n"
        "L = W_0 + BA  (1)\n"
        "Recall ∑_{i} x_i ≈ 1.\n"
    )
    abbrs = parser.extract_abbreviations(text)
    assert abbrs["NLU"] == "natural language understanding"
    assert abbrs["GEMM"] == "general matrix multiply"
    secs = parser.parse_sections(text)
    assert secs and secs[0]["has_equation"] is True


def test_table_quads_and_scientific_patterns() -> None:
    text = (
        "Longformer outperforms RoBERTa on WikiHop.\n\n"
        "| Model | GLUE |\n"
        "| --- | --- |\n"
        "| BERT-base | 80.5 |\n"
        "| BERT-large | 82.1 |\n"
    )
    qs = quads.heuristic_quads({1: {"id": "p1", "source": "s1", "text": text}})
    preds = {(q["s"], q["p"], q["o"]) for q in qs}
    assert ("Longformer", "improves", "RoBERTa") in preds
    assert ("BERT-base", "evaluates_on", "GLUE: 80.5") in preds
    assert ("BERT-large", "evaluates_on", "GLUE: 82.1") in preds


def test_resolve_variant_of_and_abbreviations() -> None:
    mentions = [
        {"name": "BERT", "type": "Method", "source": "s1"},
        {"name": "BERT-base", "type": "Method", "source": "s1"},
        {"name": "BERT-large", "type": "Method", "source": "s1"},
        {"name": "Low-Rank Adaptation", "type": "Method", "source": "s2"},
        {"name": "LoRA", "type": "Method", "source": "s2"},
    ]
    res = resolve.resolve(mentions, abbreviations={"LoRA": "Low-Rank Adaptation"})
    lk = res["lookup"]
    assert lk["bert base"] != lk["bert large"]
    assert lk["lora"] == lk["low rank adaptation"]
    assert any(v["from"] == "BERT-base" and v["to"] == "BERT" for v in res["variants"])


def test_truth_numeric_pooling_eig_and_tutor_bridge() -> None:
    claims = [
        {"s": "e1", "s_name": "Transformer", "p": "achieves", "o": "28.4", "o_name": "28.4",
         "p_true": 0.9, "support": ["p1"], "against": []},
        {"s": "e1", "s_name": "Transformer", "p": "achieves", "o": "28.9", "o_name": "28.9",
         "p_true": 0.85, "support": ["p2"], "against": []},
        {"s": "e1", "s_name": "Transformer", "p": "achieves", "o": "61.4", "o_name": "61.4",
         "p_true": 0.5, "support": ["p3"], "against": []},
        {"s": "e2", "s_name": "Bayesian inference", "p": "requires", "o": "e3", "o_name": "Conditional probability",
         "p_true": 0.85, "support": ["edu1"], "against": []},
    ]
    pools = truth.pool_numeric_results(claims)
    assert len(pools) == 1
    assert any(o["value"] == 61.4 for o in pools[0]["outliers"])
    eig = truth.rank_by_eig(claims, top=2)
    assert eig[0]["p_true"] == 0.5  # highest uncertainty ranks first
    prereqs = workbench.export_tutor_prerequisites({"claims": claims})
    assert prereqs == [("Bayesian inference", "Conditional probability")]


def test_forge_extract_no_silent_download(tmp_path) -> None:
    ext = ForgeExtractor(model_dir=tmp_path)
    assert ext.is_ready() is False
    with pytest.raises(WeightsNotFoundError):
        ext.load()


def test_to_cypher_and_zero_key_kb(tmp_path, monkeypatch) -> None:
    from knowledge_forge.config import get_settings
    from knowledge_forge.knowledge_base import KnowledgeBase

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    get_settings.cache_clear()
    try:
        kb = KnowledgeBase()
        added = kb.add_chunks(
            [
                "Longformer outperforms RoBERTa on WikiHop.",
                "FlashAttention speeds up Transformer training.",
                "Performer uses FAVOR+ random features.",
            ],
            "arxiv:2004.05150",
            "arxiv",
        )
        assert added == 3
        hits = kb.scored_candidates("Longformer")
        assert len(hits) == 1
    finally:
        get_settings.cache_clear()

    cypher = workbench.to_cypher(
        {
            "entities": [{"id": "e1", "name": "Longformer", "type": "Method", "mentions": 2}],
            "claims": [
                {"s": "e1", "p": "improves", "o": "e1", "p_true": 0.85, "status": "well supported", "support": ["s1"]}
            ],
            "variants": [{"from": "BERT-base", "to": "BERT"}],
        }
    )
    assert "MERGE (n:Entity" in cypher
    assert ":IMPROVES" in cypher
    assert "[:VARIANT_OF]" in cypher


def test_literature_synthesis_and_harvest_pagination(monkeypatch) -> None:
    from knowledge_forge.research import analysis, arxiv

    sample = {
        "claims": [
            {"s_name": "Longformer", "p": "evaluates_on", "o_name": "WikiHop", "p_true": 0.9, "support": ["p1", "p2"]},
            {"s_name": "Longformer", "p": "evaluates_on", "o_name": "TriviaQA", "p_true": 0.85, "support": ["p1"]},
            {"s_name": "BigBird", "p": "evaluates_on", "o_name": "WikiHop", "p_true": 0.88, "support": ["p3"]},
        ],
        "numeric_pools": [],
    }
    syn = analysis.literature_synthesis(sample)
    assert len(syn["replicated_claims"]) == 1
    assert len(syn["single_source_claims"]) == 2
    assert any(g["method"] == "BigBird" and g["untested_on"] == "TriviaQA" for g in syn["research_gaps"])

    monkeypatch.setattr(
        arxiv,
        "search",
        lambda q, max_results=25, sort="relevance", start=0: [
            {"id": f"2401.{start + i:05d}", "title": f"Paper {start + i}", "abstract": "abs"}
            for i in range(min(max_results, 25))
        ],
    )
    harvested = arxiv.harvest_topic("efficient attention", max_papers=30)
    assert len(harvested) == 30


def test_echo_discounting_and_source_diff() -> None:
    from knowledge_forge.research import analysis

    # 1 original + 2 copying/citing echoes should NOT inflate like 3 independent sources
    claims_echo = [
        {"s": "e1", "p": "improves", "o": "e2", "time": "", "negated": False, "conf": 0.9, "source": "paper1",
         "quote": "FlashAttention reduces GPU memory reads significantly.", "speaker": "self_paper"},
        {"s": "e1", "p": "improves", "o": "e2", "time": "", "negated": False, "conf": 0.9, "source": "blog1",
         "quote": "FlashAttention reduces GPU memory reads significantly.", "speaker": "self_paper"},
        {"s": "e1", "p": "improves", "o": "e2", "time": "", "negated": False, "conf": 0.9, "source": "paper2",
         "quote": "Dao et al. showed FlashAttention reduces GPU memory reads.", "speaker": "cited_paper"},
    ]
    claims_indep = [
        {**c, "quote": f"Unique independent study {i} confirms speedup.", "speaker": "self_paper"}
        for i, c in enumerate(claims_echo)
    ]
    res_echo = truth.discover(claims_echo, {"paper1": 0.7, "blog1": 0.6, "paper2": 0.7})
    res_indep = truth.discover(claims_indep, {"paper1": 0.7, "blog1": 0.6, "paper2": 0.7})
    assert res_echo["claims"][0]["p_true"] < res_indep["claims"][0]["p_true"]
    assert set(res_echo["claims"][0]["echo_sources"]) == {"blog1", "paper2"}

    diff = analysis.diff_sources(
        {
            "claims": [
                {"s": "e1", "s_name": "Transformer", "p": "achieves", "o": "e2", "o_name": "28.4 BLEU",
                 "support": ["p1"], "against": []},
                {"s": "e1", "s_name": "Transformer", "p": "achieves", "o": "e3", "o_name": "61.4 BLEU",
                 "support": ["p2"], "against": []},
            ]
        },
        "p1",
        "p2",
    )
    assert len(diff["divergences"]) == 1
    assert diff["divergences"][0]["a_values"] == ["28.4 BLEU"]
    assert diff["divergences"][0]["b_values"] == ["61.4 BLEU"]


def test_citation_stance_v1_v2_superseding_and_matrix() -> None:
    from knowledge_forge.research import analysis

    assert parser.classify_citation_stance("Plain sentence without refs.") == "self_paper"
    assert parser.classify_citation_stance("Smith et al. confirm our finding.") == "supporting"
    assert parser.classify_citation_stance("However, Doe et al. contradict this result [2].") == "contrasting"
    assert parser.classify_citation_stance("As noted by Lee et al. [3], attention scales well.") == "mentioning"

    claims = [
        {"s": "e1", "p": "improves", "o": "e2", "time": "", "negated": False, "conf": 0.9,
         "source": "arxiv:2401.00001v1", "quote": "v1 claim", "speaker": "self_paper", "stance": "self_paper"},
        {"s": "e1", "p": "improves", "o": "e2", "time": "", "negated": False, "conf": 0.9,
         "source": "arxiv:2401.00001v2", "quote": "v2 updated claim", "speaker": "self_paper", "stance": "self_paper"},
        {"s": "e1", "p": "improves", "o": "e2", "time": "", "negated": False, "conf": 0.9,
         "source": "arxiv:2402.00002", "quote": "However, Lee et al. contradict this.",
         "speaker": "cited_paper", "stance": "contrasting"},
    ]
    res = truth.discover(claims, {"arxiv:2401.00001v1": 0.7, "arxiv:2401.00001v2": 0.7, "arxiv:2402.00002": 0.7})
    c0 = res["claims"][0]
    assert "arxiv:2401.00001v1" in c0["superseded_sources"]
    assert "arxiv:2401.00001v2" in c0["support"]
    assert "arxiv:2402.00002" in c0["against"]
    assert c0["stances"]["contrasting"] == 1

    mx = analysis.extraction_matrix(
        {
            "claims": [
                {
                    "s_name": "FlashAttention",
                    "p": "improves",
                    "o_name": "Transformer",
                    "p_true": 0.85,
                    "status": "well supported",
                    "evidence": [{"source": "arxiv:2205.14135", "quote": "15% speedup"}],
                }
            ]
        }
    )
    assert len(mx) == 1
    assert mx[0]["paper"] == "arxiv:2205.14135"
    assert mx[0]["subject"] == "FlashAttention"


def test_resolve_human_constraints(tmp_path, monkeypatch) -> None:
    from knowledge_forge.config import get_settings

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        workbench.save_constraint("AlphaNet", "BetaNet", "must_link")
        workbench.save_constraint("Transformer", "the Transformer model", "cannot_link")
        c = workbench.load_constraints()
        res = resolve.resolve(
            [
                {"name": "AlphaNet", "type": "Method", "source": "s1"},
                {"name": "BetaNet", "type": "Method", "source": "s1"},
                {"name": "Transformer", "type": "Method", "source": "s1"},
                {"name": "the Transformer model", "type": "Method", "source": "s1"},
            ],
            constraints=c,
        )
        lk = res["lookup"]
        assert lk["alphanet"] == lk["betanet"]
        assert lk["transformer"] != lk["the transformer model"]
    finally:
        get_settings.cache_clear()
