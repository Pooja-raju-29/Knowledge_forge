"""The research workbench: extract -> resolve -> believe, plus the questions a researcher asks of the result."""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import os
import re
from collections import defaultdict

from knowledge_forge.config import get_settings
from knowledge_forge.research import extractors, parser, resolve, store, truth
from knowledge_forge.research import quads as quads_mod

_cache: dict = {}


def reset_cache() -> None:
    _cache.clear()


def passages_from_kb(kb, sources: set[str] | None = None) -> list[dict]:
    """Chunks as numbered passages with a stable content hash (so unchanged text is never re-extracted)."""
    seen: dict[str, int] = defaultdict(int)
    out = []
    for c in kb.list_chunks():
        if sources and c["source"] not in sources:
            continue
        seen[c["source"]] += 1
        text = c["text"]
        title = (c.get("metadata") or {}).get("title") or ""
        if title:
            text = parser.resolve_self_references(text, title)
        h = hashlib.sha1(f"{c['source']}\x00{text}".encode()).hexdigest()
        out.append({"id": f"{c['source']}#{seen[c['source']]}", "source": c["source"],
                    "source_type": c.get("source_type", "text"), "text": text, "hash": h})
    return out


def run_extraction(passages: list[dict], extractor, *, refresh: bool = False, limit: int = 200) -> dict:
    known = set() if refresh else store.known_hashes()
    todo = [p for p in passages if p["hash"] not in known][:limit]
    if not todo:
        return {"new_passages": 0, "skipped": len(passages), "quads": 0, "extractor": extractor.name,
                "empty_passages": 0}
    quads, stats = extractors.run(todo, extractor)
    by_pid = {p["id"]: p for p in todo}
    fb = {q["passage"] for q in quads if q["fallback"]}
    rows = [{**p, "fallback": p["id"] in fb} for p in todo]
    store.add(rows, [q for q in quads if q["passage"] in by_pid], {p["source"]: p["source_type"] for p in todo})
    _cache.clear()
    return {"new_passages": len(todo), "skipped": len(passages) - len(todo), "quads": len(quads),
            "extractor": stats["extractor"], "empty_passages": stats["empty_passages"]}


def _constraints_path() -> str:
    return os.path.join(get_settings().data_dir, "resolve_constraints.json")


def load_constraints() -> dict[str, list[list[str]]]:
    p = _constraints_path()
    if not os.path.isfile(p):
        return {"must_link": [], "cannot_link": []}
    try:
        data = json.loads(open(p, encoding="utf-8").read())
        return {
            "must_link": list(data.get("must_link", [])),
            "cannot_link": list(data.get("cannot_link", [])),
        }
    except Exception:  # noqa: BLE001
        return {"must_link": [], "cannot_link": []}


def save_constraint(a: str, b: str, decision: str) -> dict[str, list[list[str]]]:
    if decision not in ("must_link", "cannot_link"):
        raise ValueError("decision must be 'must_link' or 'cannot_link'")
    cur = load_constraints()
    other = "cannot_link" if decision == "must_link" else "must_link"
    pair = sorted([a.strip(), b.strip()])
    cur[other] = [p for p in cur[other] if sorted(p) != pair]
    if not any(sorted(p) == pair for p in cur[decision]):
        cur[decision].append(pair)
    p = _constraints_path()
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(cur, f, indent=2)
    _cache.clear()
    return cur


def analyze(sources: set[str] | None = None) -> dict:
    key = (store.version(), frozenset(sources) if sources else None)
    if key in _cache:
        return _cache[key]
    qs = store.all_quads(sources)
    mentions = [{"name": q[k], "type": q[t], "source": q["source"]}
                for q in qs for k, t in (("s", "s_type"), ("o", "o_type"))]
    nb: dict[str, set[str]] = defaultdict(set)
    abbrs: dict[str, str] = {}
    for q in qs:
        a, b = resolve.fold(q["s"]), resolve.fold(q["o"])
        nb[a].add(b)
        nb[b].add(a)
        if q.get("quote"):
            abbrs.update(parser.extract_abbreviations(q["quote"]))
    res = resolve.resolve(mentions, nb, abbreviations=abbrs, constraints=load_constraints())
    ents = {e["id"]: e for e in res["entities"]}
    claims = []
    for q in qs:
        s, o = res["lookup"].get(resolve.fold(q["s"])), res["lookup"].get(resolve.fold(q["o"]))
        if s and o and s != o:
            quote = q.get("quote", "")
            claims.append({"s": s, "p": q["p"], "o": o,
                           "time": "" if q["p"] in quads_mod.TIME_INVARIANT else q["time"], "negated": q["negated"],
                           "conf": q["conf"], "source": q["source"], "quote": quote, "passage": q["passage"],
                           "speaker": parser.speaker_attribution(quote),
                           "stance": parser.classify_citation_stance(quote)})
    stypes = store.source_types()
    priors = {s: truth.source_prior(stypes.get(s, "")) for s in {c["source"] for c in claims}}
    out = truth.discover(claims, priors)
    contested = {(g["s"], g["p"], g["time"]): g["values"][1]["p_true"] >= truth.CONTESTED_MIN for g in out["conflicts"]}
    evidence: dict[tuple, list[dict]] = defaultdict(list)
    for c in claims:
        evidence[(c["s"], c["p"], c["o"], c["time"])].append(
            {"source": c["source"], "passage": c["passage"], "quote": c["quote"], "negated": c["negated"]})
    for c in out["claims"]:
        c["status"] = truth.status(c["p_true"], c["functional"] and contested.get((c["s"], c["p"], c["time"]), False))
        c["evidence"] = evidence[(c["s"], c["p"], c["o"], c["time"])]
        c["s_name"], c["o_name"] = ents[c["s"]]["name"], ents[c["o"]]["name"]
    for g in out["conflicts"]:
        g["s_name"] = ents[g["s"]]["name"]
        for v in g["values"]:
            v["o_name"] = ents[v["o"]]["name"]
    out["conflicts"] = [g for g in out["conflicts"] if contested[(g["s"], g["p"], g["time"])]]
    result = {"entities": res["entities"], "claims": out["claims"], "conflicts": out["conflicts"],
              "sources": out["sources"], "merges": res["merges"], "ambiguous": res["ambiguous"],
              "variants": res.get("variants", []), "numeric_pools": truth.pool_numeric_results(out["claims"]),
              "eig_queue": truth.rank_by_eig(out["claims"], top=10), "lookup": res["lookup"],
              "quads": len(qs), "fallback_quads": sum(q["fallback"] for q in qs)}
    _cache.clear()
    _cache[key] = result
    return result


def find_entity(result: dict, name: str) -> dict | None:
    eid = result["lookup"].get(resolve.fold(name))
    if eid:
        return next(e for e in result["entities"] if e["id"] == eid)
    best, score = None, 0.0
    for e in result["entities"]:
        for form in [e["name"], *e["aliases"]]:
            s, _ = resolve.similarity(name, form)
            if s > score:
                best, score = e, s
    return best if score >= 0.8 else None


def dossier(result: dict, name: str) -> dict | None:
    e = find_entity(result, name)
    if not e:
        return None
    mine = [c for c in result["claims"] if e["id"] in (c["s"], c["o"])]
    return {"entity": e, "claims": mine,
            "conflicts": [g for g in result["conflicts"] if g["s"] == e["id"]],
            "neighbors": sorted({c["o_name"] if c["s"] == e["id"] else c["s_name"] for c in mine})}


def best_path(result: dict, a: str, b: str, min_p: float = 0.3, max_hops: int = 5) -> dict | None:
    """Most believable chain of claims linking two entities (maximises the product of claim probabilities)."""
    ea, eb = find_entity(result, a), find_entity(result, b)
    if not ea or not eb or ea["id"] == eb["id"]:
        return None
    adj: dict[str, list] = defaultdict(list)
    for c in result["claims"]:
        if c["p_true"] >= min_p:
            adj[c["s"]].append((c["o"], c))
            adj[c["o"]].append((c["s"], c))
    dist = {ea["id"]: 0.0}
    prev: dict[str, tuple[str, dict]] = {}
    heap = [(0.0, 0, ea["id"])]
    while heap:
        d, hops, u = heapq.heappop(heap)
        if u == eb["id"]:
            break
        if d > dist.get(u, math.inf) or hops >= max_hops:
            continue
        for v, c in adj[u]:
            nd = d - math.log(max(c["p_true"], 1e-6))
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                prev[v] = (u, c)
                heapq.heappush(heap, (nd, hops + 1, v))
    if eb["id"] not in prev:
        return None
    by_id = {e["id"]: e["name"] for e in result["entities"]}
    steps, node = [], eb["id"]
    while node != ea["id"]:
        u, c = prev[node]
        steps.append({"from": by_id.get(u, u), "claim": c})
        node = u
    steps.reverse()
    return {"from": ea["name"], "to": eb["name"], "steps": steps, "p": round(math.exp(-dist[eb["id"]]), 4)}


def export_tutor_prerequisites(result: dict, min_p: float = 0.5) -> list[tuple[str, str]]:
    """M5 bridge: export ``(concept, prerequisite)`` pairs from resolved research claims for the legacy tutor."""
    edges: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for c in result.get("claims", []):
        if c.get("p_true", 0.0) < min_p:
            continue
        p = c.get("p", "")
        if p == "requires":
            pair = (c["s_name"], c["o_name"])
        elif p == "prerequisite_of":
            pair = (c["o_name"], c["s_name"])
        else:
            continue
        if pair[0] != pair[1] and pair not in seen:
            seen.add(pair)
            edges.append(pair)
    return edges


def _iri(kind: str, text: str) -> str:
    return f"<urn:kf:{kind}/" + re.sub(r"[^A-Za-z0-9_.~-]+", "_", text.strip())[:120] + ">"


def to_nquads(result: dict, min_p: float = 0.0) -> str:
    """Resolved claims as N-Quads: subject, predicate, object, graph = the asserting source.
    Denials are left out. ``min_p`` keeps only claims believed at least that strongly."""
    names = {e["id"]: e["name"] for e in result["entities"]}
    lines = []
    for c in result["claims"]:
        if c["p_true"] < min_p:
            continue
        s, p, o = _iri("entity", names[c["s"]]), _iri("p", c["p"]), _iri("entity", names[c["o"]])
        for ev in c["evidence"]:
            if not ev["negated"]:
                lines.append(f"{s} {p} {o} {_iri('source', ev['source'])} .")
    return "\n".join(lines) + ("\n" if lines else "")


def _cypher_str(value: str) -> str:
    return "'" + str(value or "").replace("\\", "\\\\").replace("'", "\\'") + "'"


def to_cypher(result: dict, min_p: float = 0.0) -> str:
    """Export resolved entities, Bayesian claims, and ``variant_of`` edges as idempotent Neo4j Cypher."""
    lines: list[str] = []
    for e in result.get("entities", []):
        lines.append(
            f"MERGE (n:Entity {{id: {_cypher_str(e['id'])}}}) "
            f"SET n.name = {_cypher_str(e['name'])}, n.type = {_cypher_str(e.get('type', 'Other'))}, "
            f"n.mentions = {int(e.get('mentions', 1))};"
        )
    for c in result.get("claims", []):
        if c.get("p_true", 0.0) < min_p:
            continue
        rel = re.sub(r"[^A-Za-z0-9_]", "_", c.get("p", "RELATED").upper()) or "RELATED"
        srcs = ", ".join(_cypher_str(s) for s in c.get("support", []))
        lines.append(
            f"MATCH (a:Entity {{id: {_cypher_str(c['s'])}}}), (b:Entity {{id: {_cypher_str(c['o'])}}}) "
            f"MERGE (a)-[r:{rel} {{predicate: {_cypher_str(c['p'])}}}]->(b) "
            f"SET r.p_true = {float(c['p_true'])}, r.status = {_cypher_str(c.get('status', ''))}, "
            f"r.sources = [{srcs}];"
        )
    for v in result.get("variants", []):
        lines.append(
            f"MERGE (a:Entity {{name: {_cypher_str(v['from'])}}}) "
            f"MERGE (b:Entity {{name: {_cypher_str(v['to'])}}}) "
            f"MERGE (a)-[:VARIANT_OF]->(b);"
        )
    return "\n".join(lines) + ("\n" if lines else "")
