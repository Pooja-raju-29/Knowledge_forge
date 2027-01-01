"""Whole-graph analysis and two-level retrieval (entity-local and community-global, in the spirit of LightRAG).

Everything here is plain Python on the claim list, so it runs anywhere. Edge weight is the believed
probability of the claim, so shaky claims pull communities together less than well-supported ones.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from knowledge_forge.research import resolve

MIN_P = 0.2


def _graph(result: dict, min_p: float) -> dict[str, dict[str, float]]:
    adj: dict[str, dict[str, float]] = defaultdict(dict)
    for c in result["claims"]:
        if c["p_true"] >= min_p and c["s"] != c["o"]:
            for a, b in ((c["s"], c["o"]), (c["o"], c["s"])):
                adj[a][b] = max(adj[a].get(b, 0.0), c["p_true"])
    return adj


def pagerank(adj: dict[str, dict[str, float]], damping: float = 0.85, iterations: int = 60) -> dict[str, float]:
    nodes = list(adj)
    if not nodes:
        return {}
    n = len(nodes)
    rank = dict.fromkeys(nodes, 1 / n)
    out_w = {u: sum(adj[u].values()) or 1.0 for u in nodes}
    for _ in range(iterations):
        new = dict.fromkeys(nodes, (1 - damping) / n)
        for u in nodes:
            share = damping * rank[u] / out_w[u]
            for v, w in adj[u].items():
                new[v] += share * w
        delta = sum(abs(new[u] - rank[u]) for u in nodes)
        rank = new
        if delta < 1e-9:
            break
    total = sum(rank.values()) or 1.0
    return {u: r / total for u, r in rank.items()}


def communities(adj: dict[str, dict[str, float]], rounds: int = 30) -> dict[str, int]:
    """Weighted label propagation. Deterministic: fixed visiting order, ties go to the smallest label."""
    nodes = sorted(adj)
    label = {u: i for i, u in enumerate(nodes)}
    for _ in range(rounds):
        changed = False
        for u in nodes:
            score: dict[int, float] = defaultdict(float)
            for v, w in adj[u].items():
                score[label[v]] += w
            if not score:
                continue
            best = min(score, key=lambda lab: (-round(score[lab], 9), lab))
            if best != label[u] and score[best] > score.get(label[u], 0.0) + 1e-12:
                label[u] = best
                changed = True
        if not changed:
            break
    remap = {old: new for new, old in enumerate(sorted(set(label.values()), key=lambda lab: min(
        u for u in nodes if label[u] == lab)))}
    return {u: remap[lab] for u, lab in label.items()}


def analyze_graph(result: dict, min_p: float = MIN_P) -> dict:
    """Centrality, communities with reports, bridge entities and shaky hubs."""
    adj = _graph(result, min_p)
    names = {e["id"]: e["name"] for e in result["entities"]}
    if not adj:
        return {"communities": [], "bridges": [], "shaky_hubs": [], "pagerank": {}, "membership": {}}
    pr = pagerank(adj)
    member = communities(adj)
    claims_by_entity: dict[str, list[dict]] = defaultdict(list)
    for c in result["claims"]:
        claims_by_entity[c["s"]].append(c)
        claims_by_entity[c["o"]].append(c)
    groups: dict[int, list[str]] = defaultdict(list)
    for u, k in member.items():
        groups[k].append(u)
    conflicted = {g["s"] for g in result["conflicts"]}
    comms = []
    for k, ids in groups.items():
        inside = {c["s"] + "|" + c["p"] + "|" + c["o"]: c for u in ids for c in claims_by_entity[u]
                  if member.get(c["s"]) == k and member.get(c["o"]) == k}
        preds = Counter(c["p"] for c in inside.values())
        top = sorted(ids, key=lambda u: -pr[u])
        comms.append({"id": k, "size": len(ids), "entities": [names[u] for u in top[:8]],
                      "claims": len(inside), "top_predicates": [p for p, _ in preds.most_common(3)],
                      "mean_belief": (round(sum(c["p_true"] for c in inside.values()) / len(inside), 3)
                                      if inside else None),
                      "disputes": sum(1 for u in ids if u in conflicted),
                      "sources": sorted({s for c in inside.values() for s in c["support"]})})
    comms.sort(key=lambda c: (-c["size"], c["id"]))
    bridges = []
    for u, nbrs in adj.items():
        spans = {member[v] for v in nbrs} - {member[u]}
        if spans:
            bridges.append({"entity": names[u], "links_to_communities": len(spans), "pagerank": round(pr[u], 5)})
    bridges.sort(key=lambda b: (-b["links_to_communities"], -b["pagerank"]))
    # central entities whose claims are mostly weakly believed: the graph leans on them but cannot vouch for them
    shaky = []
    for u in sorted(pr, key=lambda x: -pr[x])[:max(5, len(pr) // 5)]:
        ps = [c["p_true"] for c in claims_by_entity[u]]
        if len(ps) >= 2 and sum(ps) / len(ps) < 0.5:
            shaky.append({"entity": names[u], "pagerank": round(pr[u], 5), "mean_belief": round(sum(ps) / len(ps), 3),
                          "claims": len(ps)})
    return {"communities": comms, "bridges": bridges[:20], "shaky_hubs": shaky,
            "pagerank": {names[u]: round(r, 5) for u, r in sorted(pr.items(), key=lambda x: -x[1])[:50]},
            "membership": member}


_WORD = re.compile(r"\w+")


def _terms(text: str) -> set[str]:
    return {w for w in _WORD.findall(resolve.fold(text)) if len(w) > 2}


def retrieve(result: dict, graph: dict, query: str, k: int = 12) -> dict:
    """Two-level retrieval. Local: claims around entities the query names. Global: communities whose members
    or relations match it. Claims are ranked by term overlap x believed probability x entity importance."""
    q = _terms(query)
    if not q:
        return {"entities": [], "communities": [], "claims": []}
    names = {e["id"]: e["name"] for e in result["entities"]}
    pr = {e["id"]: 0.0 for e in result["entities"]}
    name_to_id = {n: i for i, n in names.items()}
    for n, r in graph["pagerank"].items():
        pr[name_to_id[n]] = r
    hit = {i for i, n in names.items() if _terms(n) & q or any(_terms(a) & q for a in next(
        e["aliases"] for e in result["entities"] if e["id"] == i))}
    scored = []
    for c in result["claims"]:
        local = len({c["s"], c["o"]} & hit)
        lex = len(_terms(f"{c['p'].replace('_', ' ')} {c['s_name']} {c['o_name']}") & q)
        if not local and not lex:
            continue
        importance = 1 + 10 * (pr.get(c["s"], 0) + pr.get(c["o"], 0))
        scored.append(((local * 2 + lex) * c["p_true"] * importance, c))
    scored.sort(key=lambda x: -x[0])
    comm_hits = []
    for cm in graph["communities"]:
        overlap = len(_terms(" ".join(cm["entities"] + cm["top_predicates"])) & q)
        if overlap:
            comm_hits.append((overlap, cm))
    comm_hits.sort(key=lambda x: (-x[0], x[1]["id"]))
    return {"entities": sorted(names[i] for i in hit)[:10],
            "communities": [cm for _, cm in comm_hits[:3]],
            "claims": [c for _, c in scored[:k]]}


def context_for_model(found: dict) -> str:
    """Retrieved claims as numbered lines with their probability and source, for grounding an answer."""
    lines = []
    for i, c in enumerate(found["claims"], 1):
        src = ", ".join(c["support"][:3]) or "unknown"
        neg = " (denied by some sources)" if c["against"] else ""
        lines.append(f"[{i}] {c['s_name']} {c['p'].replace('_', ' ')} {c['o_name']} "
                     f"(believed {c['p_true']:.2f}, {c['status']}; sources: {src}){neg}")
    return "\n".join(lines)


def answer_prompt(question: str, found: dict) -> str:
    return ("Answer the question using ONLY the numbered claims below. Each claim has a believed probability; "
            "state uncertainty when a relevant claim is contested or weak, cite claim numbers like [2], and say so "
            "if the claims do not answer the question.\n\n"
            f"Claims:\n{context_for_model(found)}\n\nQuestion: {question}")


def literature_synthesis(result: dict, min_p: float = 0.3) -> dict:
    """Synthesize a multi-paper graph into replicated claims, single-source claims, and research gaps."""
    claims = [c for c in result.get("claims", []) if c.get("p_true", 0.0) >= min_p]
    replicated = [c for c in claims if len(c.get("support", [])) >= 2]
    single_source = [c for c in claims if len(c.get("support", [])) == 1]

    eval_preds = {"evaluates_on", "uses", "achieves", "improves"}
    by_method: dict[str, set[str]] = defaultdict(set)
    for c in claims:
        if c.get("p") in eval_preds:
            by_method[c["s_name"]].add(c["o_name"])

    gaps: list[dict] = []
    methods = sorted(by_method)
    for i, m1 in enumerate(methods):
        for m2 in methods[i + 1:]:
            shared = by_method[m1] & by_method[m2]
            if not shared:
                continue
            for missing in sorted(by_method[m2] - by_method[m1])[:3]:
                gaps.append({"method": m1, "untested_on": missing, "peer_method": m2, "shared": sorted(shared)[:3]})
            for missing in sorted(by_method[m1] - by_method[m2])[:3]:
                gaps.append({"method": m2, "untested_on": missing, "peer_method": m1, "shared": sorted(shared)[:3]})
    return {
        "replicated_claims": replicated[:20],
        "single_source_claims": single_source[:20],
        "research_gaps": gaps[:20],
        "numeric_pools": result.get("numeric_pools", [])[:15],
    }


def diff_sources(result: dict, source_a: str, source_b: str) -> dict:
    """Compare two sources at the resolved-claim level: shared, conflicting, and unique claims."""
    claims = result.get("claims", [])
    by_a: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_b: dict[tuple[str, str], list[dict]] = defaultdict(list)
    exact_a: dict[tuple[str, str, str], dict] = {}
    exact_b: dict[tuple[str, str, str], dict] = {}

    for c in claims:
        k3 = (c["s"], c["p"], c["o"])
        k2 = (c["s"], c["p"])
        if source_a in c.get("support", []) or source_a in c.get("against", []):
            exact_a[k3] = c
            by_a[k2].append(c)
        if source_b in c.get("support", []) or source_b in c.get("against", []):
            exact_b[k3] = c
            by_b[k2].append(c)

    shared = [c for k, c in exact_a.items() if k in exact_b]
    only_a = [c for k, c in exact_a.items() if k not in exact_b]
    only_b = [c for k, c in exact_b.items() if k not in exact_a]
    divergences = []
    for k2 in sorted(set(by_a) & set(by_b)):
        objs_a = {c["o_name"] for c in by_a[k2]}
        objs_b = {c["o_name"] for c in by_b[k2]}
        if objs_a != objs_b:
            divergences.append(
                {
                    "s_name": by_a[k2][0]["s_name"],
                    "p": k2[1],
                    "a_values": sorted(objs_a),
                    "b_values": sorted(objs_b),
                }
            )
    return {
        "source_a": source_a,
        "source_b": source_b,
        "shared": shared[:20],
        "only_a": only_a[:20],
        "only_b": only_b[:20],
        "divergences": divergences[:20],
    }


def extraction_matrix(result: dict, min_p: float = 0.0, limit: int = 100) -> list[dict]:
    """Elicit-style structured extraction matrix across papers: (paper, subject, predicate, object, p_true, quote)."""
    rows: list[dict] = []
    for c in result.get("claims", []):
        if c.get("p_true", 0.0) < min_p:
            continue
        ev_list = c.get("evidence") or [{"source": s, "quote": ""} for s in c.get("support", [])]
        for ev in ev_list:
            rows.append(
                {
                    "paper": ev.get("source", ""),
                    "subject": c["s_name"],
                    "predicate": c["p"],
                    "object": c["o_name"],
                    "p_true": c["p_true"],
                    "status": c.get("status", ""),
                    "quote": ev.get("quote", ""),
                }
            )
            if len(rows) >= limit:
                return rows
    return rows


__all__ = [
    "analyze_graph",
    "answer_prompt",
    "communities",
    "context_for_model",
    "diff_sources",
    "extraction_matrix",
    "literature_synthesis",
    "pagerank",
    "retrieve",
]
