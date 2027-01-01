"""Model Context Protocol server: lets Claude, Cursor or any MCP client use the research workbench.

Run it over stdio (the default for desktop clients)::

    python -m knowledge_forge.mcp_server

It works on the same data folder as the web app (``DATA_DIR``), so what the agent extracts shows up in the
browser and the other way round. The MCP SDK is optional: ``pip install mcp``. Tools only read and extend
your own graph; nothing here deletes data or reaches the network except arXiv search/add.
"""
from __future__ import annotations

from knowledge_forge.config import get_settings
from knowledge_forge.research import analysis, arxiv, extractors, workbench


def _server_class():
    try:  # mcp 1.x
        from mcp.server.fastmcp import FastMCP
        return FastMCP
    except ImportError:
        pass
    try:  # mcp 2.x renamed it
        from mcp.server.mcpserver import MCPServer
        return MCPServer
    except ImportError as exc:
        raise RuntimeError("The MCP server needs the MCP SDK: pip install mcp") from exc


def _generate():
    from knowledge_forge.llm import generate_content
    if not get_settings().model_configured:
        return None
    return lambda prompt: generate_content(prompt, json_mode=True)


def _brief(c: dict) -> dict:
    return {"claim": f"{c['s_name']} {c['p'].replace('_', ' ')} {c['o_name']}", "probability": c["p_true"],
            "status": c["status"], "sources": c["support"], "against": c["against"]}


def build_server(get_kb=None):
    """Create the server. ``get_kb`` returns the KnowledgeBase to use (defaults to the app's own)."""
    if get_kb is None:
        from knowledge_forge.knowledge_base import get_knowledge_base as get_kb
    server = _server_class()("knowledge-forge")

    def _result():
        res = workbench.analyze()
        if not res["claims"]:
            raise ValueError("No claims yet. Add sources, then call extract_claims.")
        return res

    @server.tool()
    def search_arxiv(query: str, max_results: int = 5) -> list[dict]:
        """Search arXiv. Returns id, title, authors, date and abstract for each paper."""
        return [{k: p[k] for k in ("id", "title", "authors", "published", "abstract", "url")}
                for p in arxiv.search(query, max_results)]

    @server.tool()
    def add_arxiv_papers(ids: list[str]) -> list[dict]:
        """Add arXiv papers (ids or links) to the knowledge base as abstract-level sources."""
        return arxiv.add_to_kb(get_kb(), arxiv.lookup(ids))

    @server.tool()
    def extract_claims(extractor: str = "auto", limit: int = 200) -> dict:
        """Extract (subject, predicate, object) claims from sources not yet processed.
        extractor: auto, pattern, llm, ner, hybrid, or an installed add-on."""
        gen = _generate() if extractor in ("auto", "llm", "hybrid") else None
        ex = extractors.build(extractor, generate=gen)
        return workbench.run_extraction(workbench.passages_from_kb(get_kb()), ex, limit=max(1, min(limit, 2000)))

    @server.tool()
    def contested_claims(top: int = 10) -> list[dict]:
        """Claims where sources disagree about the value, with how likely each value is."""
        return [{"subject": g["s_name"], "predicate": g["p"],
                 "values": [{"value": v["o_name"], "probability": v["p_true"], "sources": v["support"]}
                            for v in g["values"]]} for g in _result()["conflicts"][:max(1, min(top, 50))]]

    @server.tool()
    def entity_dossier(name: str) -> dict:
        """Everything known about one entity: aliases, claims with probabilities and sources, disputes."""
        d = workbench.dossier(_result(), name)
        if not d:
            raise ValueError(f"No entity called '{name}'.")
        return {"name": d["entity"]["name"], "aliases": d["entity"]["aliases"], "type": d["entity"]["type"],
                "claims": [_brief(c) for c in d["claims"][:50]], "disputes": len(d["conflicts"])}

    @server.tool()
    def ask_graph(question: str, k: int = 10) -> dict:
        """Retrieve the claims most relevant to a question, with probabilities, for you to reason over."""
        res = _result()
        found = analysis.retrieve(res, analysis.analyze_graph(res), question, max(1, min(k, 50)))
        return {"entities": found["entities"], "claims": [_brief(c) for c in found["claims"]],
                "communities": [{"entities": c["entities"], "mean_belief": c["mean_belief"]}
                                for c in found["communities"]]}

    @server.tool()
    def link_between(a: str, b: str) -> dict:
        """The most believable chain of claims connecting two entities."""
        p = workbench.best_path(_result(), a, b, min_p=0.2)
        if not p:
            raise ValueError("No believable chain of claims links those two.")
        return {"probability": p["p"], "steps": [{"from": s["from"], **_brief(s["claim"])} for s in p["steps"]]}

    @server.tool()
    def graph_overview() -> dict:
        """Communities, bridge entities and central-but-poorly-supported entities across the whole graph."""
        g = analysis.analyze_graph(_result())
        return {"communities": g["communities"][:10], "bridges": g["bridges"][:10], "shaky_hubs": g["shaky_hubs"][:10]}

    @server.tool()
    def harvest_topic(query: str, max_papers: int = 25, provider: str = "arxiv") -> dict:
        """Bulk-harvest papers for a research topic from arXiv or OpenAlex and add them to the KB."""
        papers = []
        if provider in ("arxiv", "both"):
            papers.extend(arxiv.harvest_topic(query, max_papers=max(1, min(max_papers, 100))))
        if provider in ("openalex", "both"):
            papers.extend(arxiv.search_openalex(query, max_results=min(max_papers, 50)))
        added = arxiv.add_to_kb(get_kb(), papers)
        return {"harvested": len(papers), "added": len(added), "papers": added[:25]}

    @server.tool()
    def literature_synthesis(min_p: float = 0.3) -> dict:
        """Replicated claims, single-source claims, numeric pools, and untested method-dataset research gaps."""
        return analysis.literature_synthesis(_result(), min_p=min_p)

    @server.tool()
    def diff_sources(source_a: str, source_b: str) -> dict:
        """Compare two papers at the resolved-claim level (shared, divergent, and unique claims)."""
        return analysis.diff_sources(_result(), source_a, source_b)

    @server.tool()
    def extraction_matrix(min_p: float = 0.0, limit: int = 50) -> list[dict]:
        """Elicit-style structured extraction matrix across all papers."""
        return analysis.extraction_matrix(_result(), min_p=min_p, limit=max(1, min(limit, 200)))

    @server.tool()
    def export_cypher(min_p: float = 0.0) -> str:
        """Export resolved entities, claims, and variant_of edges as idempotent Neo4j Cypher."""
        return workbench.to_cypher(_result(), min_p=min_p)

    return server


def main() -> None:
    build_server().run()


if __name__ == "__main__":
    main()
