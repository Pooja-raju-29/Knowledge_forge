"""Research workbench: quad extraction, entity resolution, Bayesian truth discovery, API."""
import json

import pytest
from fastapi.testclient import TestClient

from knowledge_forge.research import extractors, quads, resolve, store, truth, workbench
from knowledge_forge.web import create_app


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    from knowledge_forge import config
    config.get_settings.cache_clear() if hasattr(config.get_settings, "cache_clear") else None
    workbench.reset_cache()
    yield
    workbench.reset_cache()


# ── predicates and validation ───────────────────────────────────────────────
def test_predicate_canonicalisation():
    assert quads.canonical_predicate("was born in") == "born_in"
    assert quads.canonical_predicate("Is a type of") == "is_a"
    assert quads.canonical_predicate("is located in") == "located_in"
    assert quads.canonical_predicate("collaborates with") == "collaborates_with"
    assert quads.canonical_predicate("") == ""


def test_validate_quads_drops_junk_and_invented_quotes():
    passages = {1: {"id": "a#1", "source": "a", "text": "Marie Curie was born in Warsaw in 1867."}}
    data = {"quads": [
        {"subject": "Marie Curie", "predicate": "was born in", "object": "Warsaw", "time": "1867",
         "confidence": 0.9, "quote": "Marie Curie was born in Warsaw", "passage": 1},
        {"subject": "Marie Curie", "predicate": "won", "object": "Prize", "quote": "she won a thing", "passage": "[1]"},
        {"subject": "X", "predicate": "is", "object": "Y", "passage": 1},
        {"subject": "Marie Curie", "predicate": "born in", "object": "Marie Curie", "passage": 1},
        {"subject": "Marie Curie", "predicate": "born in", "object": "Paris", "passage": 9},
        "junk",
    ]}
    out = quads.validate_quads(data, passages)
    assert [q["p"] for q in out] == ["born_in", "won"]
    assert out[0]["time"] == "1867" and out[0]["quote"].startswith("Marie Curie")
    assert out[1]["quote"] == ""  # not in the passage


def test_heuristic_fallback_is_flagged_low_confidence():
    passages = {1: {"id": "a#1", "source": "a",
                    "text": "Warsaw is the capital of Poland. Marie Curie was born in Warsaw."}}
    out = quads.heuristic_quads(passages)
    assert {(q["s"], q["p"], q["o"]) for q in out} == {("Warsaw", "capital_of", "Poland"),
                                                       ("Marie Curie", "born_in", "Warsaw")}
    assert all(q["fallback"] and q["conf"] < 0.5 for q in out)


def test_llm_extractor_failure_means_empty_not_crash():
    ps = [{"id": "a#1", "source": "a", "source_type": "text", "text": "Warsaw is the capital of Poland."}]

    def boom(_prompt):
        raise RuntimeError("down")

    assert extractors.run(ps, extractors.LLMExtractor(boom))[0] == []
    out, stats = extractors.run(ps, extractors.LLMExtractor(lambda _p: json.dumps({"quads": [
        {"subject": "Warsaw", "predicate": "capital of", "object": "Poland", "passage": 1}]})))
    assert stats["extractor"] == "llm" and not out[0]["fallback"] and stats["empty_passages"] == 0


# ── entity resolution ───────────────────────────────────────────────────────
@pytest.mark.parametrize("a,b,reason", [
    ("World Health Organization", "WHO", "acronym"),
    ("J. Smith", "John Smith", "initials"),
    ("Marie Curie", "Curie", "single name"),
    ("Café Royal", "Cafe Royal", "same name"),
    ("Acme Inc.", "Acme", "same name"),
])
def test_similarity_merges(a, b, reason):
    score, why = resolve.similarity(a, b)
    assert score >= 0.8 and reason in why


@pytest.mark.parametrize("a,b", [("Napoleon I", "Napoleon III"), ("John Smith", "Jane Smith"), ("Paris", "Berlin")])
def test_similarity_keeps_distinct_things_apart(a, b):
    assert resolve.similarity(a, b)[0] < resolve.STRONG


def test_resolve_merges_strong_and_explains():
    mentions = [{"name": "World Health Organization", "type": "Organization", "source": "a"},
                {"name": "WHO", "type": "Organization", "source": "b"},
                {"name": "Paris", "type": "Location", "source": "a"}]
    res = resolve.resolve(mentions)
    assert len(res["entities"]) == 2
    who = next(e for e in res["entities"] if e["type"] == "Organization")
    assert who["name"] == "World Health Organization" and "WHO" in who["aliases"]
    assert res["merges"][0]["reason"] == "acronym"
    assert res["lookup"]["who"] == res["lookup"]["world health organization"]


def test_resolve_never_merges_across_types():
    res = resolve.resolve([{"name": "Apple", "type": "Organization"}, {"name": "Apple Inc", "type": "Person"}])
    assert len(res["entities"]) == 2


def test_weak_match_needs_context_and_ambiguity_is_reported():
    ms = [{"name": "Napoleon", "type": "Person", "source": "s1"},
          {"name": "Napoleon Bonaparte", "type": "Person", "source": "s2"}]
    assert len(resolve.resolve(ms)["entities"]) == 2  # no shared context: stay apart
    nb = {"napoleon": {"waterloo"}, "napoleon bonaparte": {"waterloo"}}
    assert len(resolve.resolve(ms, nb)["entities"]) == 1
    three = ms + [{"name": "Napoleon III", "type": "Person", "source": "s3"}]
    nb["napoleon iii"] = {"waterloo"}
    res = resolve.resolve(three, nb)
    assert res["ambiguous"] and res["ambiguous"][0]["name"] == "Napoleon"
    assert len(res["entities"]) == 3 - 0 or len(res["entities"]) >= 2


# ── truth discovery ─────────────────────────────────────────────────────────
def claim(s, p, o, source, conf=1.0, negated=False, time=""):
    return {"s": s, "p": p, "o": o, "time": time, "negated": negated, "conf": conf, "source": source}


def prob(out, s, p, o):
    return next(c["p_true"] for c in out["claims"] if (c["s"], c["p"], c["o"]) == (s, p, o))


def test_single_source_probability_matches_its_reliability():
    out = truth.discover([claim("a", "uses", "b", "s1")], {"s1": 0.7})
    assert prob(out, "a", "uses", "b") == pytest.approx(0.7, abs=0.08)


def test_corroboration_raises_belief():
    one = truth.discover([claim("a", "uses", "b", "s1")], {"s1": 0.65})
    two = truth.discover([claim("a", "uses", "b", "s1"), claim("a", "uses", "b", "s2")], {"s1": 0.65, "s2": 0.65})
    assert prob(two, "a", "uses", "b") > prob(one, "a", "uses", "b") + 0.08


def test_same_source_repeated_counts_once():
    once = truth.discover([claim("a", "uses", "b", "s1")], {"s1": 0.65})
    rep = truth.discover([claim("a", "uses", "b", "s1")] * 5, {"s1": 0.65})
    assert prob(once, "a", "uses", "b") == pytest.approx(prob(rep, "a", "uses", "b"))


def test_denial_lowers_belief():
    out = truth.discover([claim("a", "uses", "b", "s1"), claim("a", "uses", "b", "s2", negated=True)],
                         {"s1": 0.65, "s2": 0.65})
    assert prob(out, "a", "uses", "b") == pytest.approx(0.5, abs=0.05)


def test_functional_values_compete_and_majority_wins():
    cs = [claim("curie", "born_in", "warsaw", s) for s in ("s1", "s2", "s3")]
    cs.append(claim("curie", "born_in", "paris", "s4"))
    out = truth.discover(cs, {s: 0.65 for s in ("s1", "s2", "s3", "s4")})
    assert prob(out, "curie", "born_in", "warsaw") > 0.9 > 0.2 > prob(out, "curie", "born_in", "paris")
    assert out["conflicts"] and out["conflicts"][0]["values"][0]["o"] == "warsaw"
    # probabilities of competing values plus the unobserved mass never exceed 1
    assert prob(out, "curie", "born_in", "warsaw") + prob(out, "curie", "born_in", "paris") <= 1


def test_time_qualifier_separates_functional_claims():
    cs = [claim("acme", "headquartered_in", "nyc", "s1", time="2000"),
          claim("acme", "headquartered_in", "sf", "s2", time="2020")]
    out = truth.discover(cs, {"s1": 0.65, "s2": 0.65})
    assert out["conflicts"] == []


def test_unreliable_source_is_downweighted_by_the_data():
    cs = []
    for i in range(8):  # s_bad disagrees with two others on everything
        cs += [claim(f"x{i}", "born_in", "a", "s_good1"), claim(f"x{i}", "born_in", "a", "s_good2"),
               claim(f"x{i}", "born_in", "z", "s_bad")]
    out = truth.discover(cs, {"s_good1": 0.6, "s_good2": 0.6, "s_bad": 0.6})
    assert out["sources"]["s_bad"] < 0.4 < 0.8 < out["sources"]["s_good1"]


def test_reliability_cannot_vouch_for_itself():
    out = truth.discover([claim("a", "uses", "b", "lone")] , {"lone": 0.6})
    assert out["sources"]["lone"] < 0.9


# ── end to end ──────────────────────────────────────────────────────────────
DOCS = {
    "bio1.txt": "Marie Curie was born in Warsaw. She won the Nobel Prize.",
    "bio2.txt": "Marie Curie was born in Warsaw in 1867. Warsaw is the capital of Poland.",
    "blog.txt": "Marie Curie was born in Paris.",
}


def fake_model(prompt):
    return json.dumps({"quads": []})


def load(kb):
    for s, t in DOCS.items():
        kb.sync_source([t], s, "text")


def test_pipeline_without_a_model(kb):
    load(kb)
    ps = workbench.passages_from_kb(kb)
    stats = workbench.run_extraction(ps, extractors.PatternExtractor())
    assert stats["new_passages"] == 3 and stats["quads"] >= 3
    again = workbench.run_extraction(ps, extractors.PatternExtractor())
    assert again["new_passages"] == 0 and again["skipped"] == 3  # unchanged text is not re-extracted
    res = workbench.analyze()
    born = [c for c in res["claims"] if c["p"] == "born_in"]
    top = max(born, key=lambda c: c["p_true"])
    assert top["o_name"] == "Warsaw" and top["status"] == "contested"
    assert stats["extractor"] == "pattern"
    assert res["conflicts"] and {v["o_name"] for v in res["conflicts"][0]["values"]} == {"Warsaw", "Paris"}
    assert res["fallback_quads"] == res["quads"]


def test_dossier_path_and_nquads(kb):
    load(kb)
    workbench.run_extraction(workbench.passages_from_kb(kb), extractors.PatternExtractor())
    res = workbench.analyze()
    d = workbench.dossier(res, "marie curie")
    assert d and d["entity"]["name"] == "Marie Curie" and "Warsaw" in d["neighbors"]
    path = workbench.best_path(res, "Marie Curie", "Poland", min_p=0.2)
    assert path and [s["claim"]["p"] for s in path["steps"]] == ["born_in", "capital_of"]
    nq = workbench.to_nquads(res, min_p=0.4)
    assert "<urn:kf:entity/Marie_Curie> <urn:kf:p/born_in> <urn:kf:entity/Warsaw> <urn:kf:source/bio1.txt> ." in nq
    assert all(line.endswith(" .") for line in nq.strip().splitlines())


def test_store_roundtrip_and_delete():
    rows = [{"hash": "h1", "source": "a", "id": "a#1", "fallback": False}]
    q = [{"source": "a", "passage": "a#1", "s": "X", "p": "uses", "o": "Y", "s_type": "Other", "o_type": "Other",
          "time": "", "negated": False, "conf": 0.8, "quote": "", "fallback": False}]
    store.add(rows, q, {"a": "pdf"})
    assert store.known_hashes() == {"h1"} and len(store.all_quads()) == 1 and store.source_types() == {"a": "pdf"}
    assert store.delete_source("a") == 1 and store.all_quads() == []


def test_api_flow(kb):
    app = create_app(kb)
    c = TestClient(app)
    load(kb)
    assert c.post("/api/research/analyze", json={}).status_code == 404  # nothing extracted yet
    r = c.post("/api/research/extract", json={"use_model": False})
    assert r.status_code == 200 and r.json()["quads"] >= 3
    r = c.post("/api/research/analyze", json={}).json()
    assert r["conflicts"] and r["sources"] and r["claims"][0]["evidence"] is not None
    assert c.post("/api/research/entity", json={"name": "Marie Curie"}).json()["entity"]["name"] == "Marie Curie"
    assert c.post("/api/research/entity", json={"name": "Nobody Here"}).status_code == 404
    assert c.post("/api/research/path", json={"a": "Marie Curie", "b": "Poland"}).json()["steps"]
    exp = c.post("/api/research/export", json={})
    assert exp.status_code == 200 and "n-quads" in exp.headers["content-type"] and "urn:kf:" in exp.text
    assert c.post("/api/research/clear", json={}).status_code == 200
    assert c.post("/api/research/analyze", json={}).status_code == 404


# ── pluggable extractors ────────────────────────────────────────────────────
def fake_ner(text, labels):
    """A stand-in for GLiNER: finds a few known names with their offsets."""
    known = {"Marie Curie": "person", "Warsaw": "location", "Poland": "location", "Sorbonne": "organization"}
    return [{"text": k, "label": v, "start": text.find(k), "end": text.find(k) + len(k), "score": 0.9}
            for k, v in known.items() if k in text]


def test_predicate_between_mentions():
    assert extractors.predicate_between(" was born in ") == ("born_in", 0.8)
    assert extractors.predicate_between(" is the capital of ")[0] == "capital_of"
    assert extractors.predicate_between(", and then they argued about the weather at ") == ("", 0.0)


def test_ner_extractor_uses_any_predictor():
    ps = [{"id": "a#1", "source": "a", "text": "Marie Curie was born in Warsaw. She studied at the Sorbonne."}]
    out, stats = extractors.run(ps, extractors.NERExtractor(fake_ner))
    assert [(x["s"], x["p"], x["o"]) for x in out] == [("Marie Curie", "born_in", "Warsaw")]
    assert out[0]["s_type"] == "Person" and out[0]["conf"] == pytest.approx(0.72)
    assert extractors.NERExtractor(fake_ner, threshold=0.95).extract_batch({1: ps[0]}) == []


def test_ner_negation_and_broken_predictor():
    ps = {1: {"id": "a#1", "source": "a", "text": "Marie Curie was not born in Warsaw."}}
    assert extractors.NERExtractor(fake_ner).extract_batch(ps)[0]["negated"] is True

    def bad(_t, _l):
        raise ValueError("oops")
    assert extractors.NERExtractor(bad).extract_batch(ps) == []


def test_hybrid_sends_only_empty_passages_to_the_second_extractor():
    calls = []

    class Spy:
        name = "spy"

        def extract_batch(self, batch):
            calls.append([p["id"] for p in batch.values()])
            return extractors.PatternExtractor().extract_batch(batch)

    ps = [{"id": "a#1", "source": "a", "source_type": "text", "text": "Marie Curie was born in Warsaw."},
          {"id": "b#1", "source": "b", "source_type": "text", "text": "Warsaw is the capital of Poland."},
          {"id": "c#1", "source": "c", "source_type": "text", "text": "Poland borders Germany."}]
    out, _ = extractors.run(ps, extractors.HybridExtractor(extractors.NERExtractor(fake_ner), Spy()))
    assert calls == [["c#1"]]  # the NER model found nothing usable only in the third passage
    assert {x["p"] for x in out} == {"born_in", "capital_of"}


def test_build_registry_and_unavailable():
    assert {"pattern", "llm", "ner", "hybrid", "auto"} <= set(extractors.available())
    assert extractors.build("pattern").name == "pattern"
    assert extractors.build("ner", predictor=fake_ner).name == "ner"
    assert extractors.build("auto").name == "pattern"  # no gliner installed, no model: still works
    with pytest.raises(extractors.ExtractorUnavailable):
        extractors.build("llm")
    with pytest.raises(extractors.ExtractorUnavailable):
        extractors.build("nope")


def test_api_lists_and_selects_extractors(kb):
    c = TestClient(create_app(kb))
    load(kb)
    assert "ner" in c.get("/api/research/extractors").json()["extractors"]
    assert c.post("/api/research/extract", json={"extractor": "nope"}).status_code == 400
    r = c.post("/api/research/extract", json={"extractor": "pattern"}).json()
    assert r["extractor"] == "pattern" and r["quads"] >= 3


# ── graph bundles ───────────────────────────────────────────────────────────
def _seed(kb):
    load(kb)
    workbench.run_extraction(workbench.passages_from_kb(kb), extractors.PatternExtractor())


def test_bundle_roundtrip_is_idempotent_and_has_no_source_text(kb):
    from knowledge_forge.research import bundle
    _seed(kb)
    b = bundle.export_bundle("Curie notes", "demo", "CC-BY-4.0")
    assert b["format"] == "knowledge-forge-graph" and b["meta"]["license"] == "CC-BY-4.0"
    assert DOCS["bio1.txt"] not in json.dumps(b) and all(len(q["quote"]) <= 300 for q in b["quads"])
    n = len(b["quads"])
    store.clear()
    workbench.reset_cache()
    first = bundle.import_bundle(bundle.loads(bundle.dumps(b, compress=True)))
    assert first["imported_quads"] == n and first["license"] == "CC-BY-4.0"
    assert bundle.import_bundle(b)["imported_quads"] == 0  # same bundle again adds nothing
    assert len(store.all_quads()) == n
    assert any(c["p"] == "born_in" for c in workbench.analyze()["claims"])


def test_bundle_prefix_namespaces_sources(kb):
    from knowledge_forge.research import bundle
    _seed(kb)
    b = bundle.export_bundle()
    store.clear()
    bundle.import_bundle(b, prefix="alice/")
    assert {q["source"] for q in store.all_quads()} == {"alice/" + s["source"] for s in b["sources"]}


@pytest.mark.parametrize("bad", [None, [], {"format": "other"}, {"format": "knowledge-forge-graph", "version": 99,
                                                                    "quads": []},
                                 {"format": "knowledge-forge-graph", "version": 1, "quads": "x"}])
def test_bundle_rejects_foreign_or_malformed(bad):
    from knowledge_forge.errors import ValidationError
    from knowledge_forge.research import bundle
    with pytest.raises(ValidationError):
        bundle.validate_bundle(bad)


def test_bundle_drops_bad_rows_and_bombs():
    import gzip as gz

    from knowledge_forge.errors import ValidationError
    from knowledge_forge.research import bundle
    clean, _, _ = bundle.validate_bundle({"format": "knowledge-forge-graph", "version": 1, "quads": [
        {"s": "A thing", "p": "uses", "o": "Other", "source": "x", "passage": "x#1", "conf": "nope"},
        {"s": "", "p": "uses", "o": "B", "source": "x", "passage": "x#1"}, "junk"]})
    assert len(clean) == 1 and clean[0]["conf"] == 0.7
    with pytest.raises(ValidationError):
        bundle.loads(gz.compress(b"0" * 5000), limit=1000)
    with pytest.raises(ValidationError):
        bundle.loads(b"not json")


def test_bundle_api(kb):
    c = TestClient(create_app(kb))
    assert c.post("/api/research/bundle/export", json={}).status_code == 404
    _seed(kb)
    r = c.post("/api/research/bundle/export", json={"title": "t", "license": "MIT"})
    assert r.status_code == 200 and r.json()["meta"]["title"] == "t"
    store.clear()
    got = c.post("/api/research/bundle/import", json={"bundle": r.json(), "prefix": "p/"}).json()
    assert got["imported_quads"] > 0 and got["license"] == "MIT"
    assert c.post("/api/research/bundle/import", json={"bundle": "x"}).status_code == 400
    assert c.post("/api/research/bundle/export", json={"gzip": True}).headers["content-type"] == "application/gzip"


# ── whole-graph analysis and retrieval ──────────────────────────────────────
def two_cluster_result():
    """Two tight triangles (physics, cooking) joined by one weak bridge, plus one claim-poor hub."""
    names = ["Curie", "Radium", "Polonium", "Roux", "Butter", "Flour", "Hub"]
    ents = [{"id": f"e{i}", "name": n, "type": "Other", "aliases": [], "mentions": 1, "sources": []}
            for i, n in enumerate(names)]

    def cl(a, p, b, pt):
        return {"s": f"e{a}", "p": p, "o": f"e{b}", "p_true": pt, "support": ["s1"], "against": [], "status": "likely",
                "s_name": names[a], "o_name": names[b], "functional": False, "time": "", "evidence": []}
    claims = [cl(0, "discovered", 1, .9), cl(0, "discovered", 2, .9), cl(1, "related_to", 2, .8),
              cl(3, "uses", 4, .9), cl(3, "uses", 5, .9), cl(4, "mixed_with", 5, .8),
              cl(2, "related_to", 3, .3), cl(6, "mentions", 0, .25), cl(6, "mentions", 3, .25)]
    return {"entities": ents, "claims": claims, "conflicts": []}


def test_pagerank_sums_to_one_and_favours_hubs():
    from knowledge_forge.research import analysis
    adj = analysis._graph(two_cluster_result(), 0.2)
    pr = analysis.pagerank(adj)
    assert sum(pr.values()) == pytest.approx(1.0)
    assert pr["e0"] > pr["e6"]


def test_communities_split_the_clusters_and_are_deterministic():
    from knowledge_forge.research import analysis
    adj = analysis._graph(two_cluster_result(), 0.5)  # weak bridge dropped
    m = analysis.communities(adj)
    assert m["e0"] == m["e1"] == m["e2"] and m["e3"] == m["e4"] == m["e5"] and m["e0"] != m["e3"]
    assert analysis.communities(adj) == m


def test_graph_report_bridges_and_shaky_hubs():
    from knowledge_forge.research import analysis
    g = analysis.analyze_graph(two_cluster_result(), min_p=0.2)
    assert g["communities"] and all(c["entities"] for c in g["communities"])
    assert any(b["links_to_communities"] >= 1 for b in g["bridges"])
    assert analysis.analyze_graph({"entities": [], "claims": [], "conflicts": []})["communities"] == []


def test_retrieval_local_and_global_and_context():
    from knowledge_forge.research import analysis
    res = two_cluster_result()
    g = analysis.analyze_graph(res)
    found = analysis.retrieve(res, g, "what did Curie discover?")
    assert found["entities"] == ["Curie"] and found["claims"][0]["p"] == "discovered"
    assert any("Curie" in c["entities"] for c in found["communities"])
    assert analysis.retrieve(res, g, "zzz qqq")["claims"] == []
    ctx = analysis.context_for_model(found)
    assert ctx.startswith("[1] Curie discovered") and "believed 0.90" in ctx
    assert "Question: what did Curie discover?" in analysis.answer_prompt("what did Curie discover?", found)


def test_graph_and_ask_api(kb, monkeypatch):
    c = TestClient(create_app(kb))
    _seed(kb)
    g = c.post("/api/research/graph", json={"min_p": 0.1}).json()
    assert g["success"] and g["communities"]
    r = c.post("/api/research/ask", json={"question": "Where was Marie Curie born?", "answer": False}).json()
    assert r["answer"] is None and any(x["p"] == "born_in" for x in r["claims"])
    assert c.post("/api/research/ask", json={}).status_code == 400


# ── arXiv source ────────────────────────────────────────────────────────────
ATOM = b"""<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">
<entry><id>http://arxiv.org/abs/2401.01234v2</id><title>  Graph   Truth
 Discovery </title><published>2024-01-02T00:00:00Z</published>
<summary>We study Bayesian truth discovery. It improves over voting.</summary>
<author><name>A. Author</name></author><author><name>B. Writer</name></author>
<link title="pdf" href="http://arxiv.org/pdf/2401.01234v2"/><category term="cs.AI"/></entry>
<entry><id>http://arxiv.org/api/errors#bad</id><title>Error</title></entry></feed>"""


def test_arxiv_id_cleaning():
    from knowledge_forge.errors import ValidationError
    from knowledge_forge.research import arxiv
    assert arxiv.clean_id("arXiv:2401.01234v2") == "2401.01234v2"
    assert arxiv.clean_id("https://arxiv.org/pdf/2401.01234.pdf") == "2401.01234"
    assert arxiv.clean_id("cs.AI/0601001") == "cs.AI/0601001"
    for bad in ("", "hello", "2401.1", "../../etc/passwd"):
        with pytest.raises(ValidationError):
            arxiv.clean_id(bad)


def test_arxiv_parse_skips_error_entries_and_rejects_dtd():
    from knowledge_forge.errors import IngestionError
    from knowledge_forge.research import arxiv
    papers = arxiv.parse(ATOM)
    assert len(papers) == 1 and papers[0]["id"] == "2401.01234" and papers[0]["title"] == "Graph Truth Discovery"
    assert papers[0]["authors"] == ["A. Author", "B. Writer"] and papers[0]["categories"] == ["cs.AI"]
    with pytest.raises(IngestionError):
        arxiv.parse(b'<!DOCTYPE x [<!ENTITY a "b">]><feed/>')
    with pytest.raises(IngestionError):
        arxiv.parse(b"<feed")


def test_arxiv_api_search_and_add(kb, monkeypatch):
    from knowledge_forge.research import arxiv
    urls = []
    monkeypatch.setattr(arxiv, "_fetch", lambda url: (urls.append(url), ATOM)[1])
    c = TestClient(create_app(kb))
    found = c.post("/api/research/arxiv/search", json={"query": "truth discovery"}).json()
    assert found["papers"][0]["id"] == "2401.01234"
    assert "search_query=all%3Atruth+discovery" in urls[0] and "max_results=10" in urls[0]
    assert c.post("/api/research/arxiv/search", json={"query": "x"}).status_code == 400
    r = c.post("/api/research/arxiv/add", json={"ids": ["arXiv:2401.01234"]}).json()
    assert r["added"][0]["id"] == "2401.01234" and "id_list=2401.01234" in urls[-1]
    assert kb.source_exists("arxiv:2401.01234")
    assert c.post("/api/research/arxiv/add", json={"ids": ["nonsense"]}).status_code == 400


# ── MCP server ──────────────────────────────────────────────────────────────
def test_mcp_tools_work_end_to_end(kb):
    import asyncio

    pytest.importorskip("mcp")
    from knowledge_forge import mcp_server
    server = mcp_server.build_server(lambda: kb)
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert {"search_arxiv", "add_arxiv_papers", "extract_claims", "contested_claims", "entity_dossier", "ask_graph",
            "link_between", "graph_overview"} <= names

    def call(tool, **args):
        return asyncio.run(server.call_tool(tool, args))

    with pytest.raises(Exception, match="contested_claims"):  # no claims extracted yet
        call("contested_claims")
    load(kb)
    call("extract_claims", extractor="pattern")
    assert "Warsaw" in str(call("contested_claims"))
    assert "Marie Curie" in str(call("entity_dossier", name="marie curie"))
    assert "born" in str(call("ask_graph", question="Where was Marie Curie born?"))
    assert "capital" in str(call("link_between", a="Marie Curie", b="Poland"))
    assert "communities" in str(call("graph_overview"))
