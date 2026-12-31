"""Entity resolution: decide which mentions refer to the same thing, and say why.

Mentions are blocked by shared rare tokens (so cost stays near-linear), scored pairwise by name
similarity, and merged when the evidence is strong. Weaker matches (a bare surname or first name)
are merged only if exactly one candidate exists and shared context supports it; otherwise they stay
separate and are reported as ambiguous. Every merge keeps its score and reason.
"""
from __future__ import annotations

import difflib
import math
import re
import unicodedata
from collections import defaultdict

_TITLES = frozenset("mr mrs ms dr prof professor sir lord lady president general king queen".split())
_ORG_SUFFIX = frozenset("inc ltd llc corp corporation co company gmbh plc ag sa".split())
_STOP = frozenset("the of and de von van la le".split())
_ROMAN = re.compile(r"^(?:[ivxlc]+|\d+)$")
STRONG = 0.85
MERGE_P = 0.85


def fold(text: str) -> str:
    s = unicodedata.normalize("NFKD", text or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())


def name_tokens(name: str) -> list[str]:
    return [t for t in fold(name).split() if t not in _TITLES and t not in _ORG_SUFFIX and t not in _STOP]


def _compatible(a: str, b: str) -> bool:
    return a == b or "Other" in (a, b) or not a or not b


def _initials(tokens: list[str]) -> str:
    return "".join(t[0] for t in tokens)


def similarity(a: str, b: str) -> tuple[float, str]:
    """Name similarity in [0, 1] and the rule that produced it."""
    ta, tb = name_tokens(a), name_tokens(b)
    if not ta or not tb:
        return 0.0, "empty"
    if ta == tb:
        return 1.0, "same name"
    na = [t for t in ta if _ROMAN.match(t)]
    nb = [t for t in tb if _ROMAN.match(t)]
    if na and nb and na != nb:
        return 0.0, "different numerals"
    short, long_ = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    if len(short) == 1 and 2 <= len(short[0]) <= 6 and len(long_) >= 2 and short[0] == _initials(long_):
        return 0.9, "acronym"
    if len(short) == len(long_) and len(short) >= 2 and short[-1] == long_[-1]:
        if all(x == y or (len(x) == 1 and y.startswith(x)) or (len(y) == 1 and x.startswith(y))
               for x, y in zip(short[:-1], long_[:-1])):
            return 0.92, "initials"
    if set(short) < set(long_):
        return (0.8, "single name inside a longer one") if len(short) == 1 else (0.9, "name contained in longer name")
    joined_a, joined_b = " ".join(ta), " ".join(tb)
    if min(len(joined_a), len(joined_b)) >= 6:
        ratio = difflib.SequenceMatcher(None, joined_a, joined_b).ratio()
        if ratio >= 0.88:
            return round(ratio, 3), "near-identical spelling"
    return 0.0, "different"


class _UF:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        self.p[self.find(a)] = self.find(b)


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def resolve(mentions: list[dict], neighbors: dict[str, set[str]] | None = None) -> dict:
    """Cluster ``mentions`` (``{"name", "type", "source"}``; duplicates allowed).

    ``neighbors`` maps a folded name to the folded names it is related to anywhere in the data; shared
    neighbours raise the odds that two weakly similar names are one entity.
    Returns ``{"entities": [...], "lookup": {folded name: entity id}, "merges": [...], "ambiguous": [...]}``.
    """
    neighbors = neighbors or {}
    uniq: dict[tuple[str, str], dict] = {}
    for m in mentions:
        name = " ".join(str(m.get("name", "")).split())
        if len(name) < 2:
            continue
        key = (fold(name), m.get("type") or "Other")
        u = uniq.setdefault(key, {"name": name, "type": key[1], "count": 0, "sources": set(), "forms": set()})
        u["count"] += 1
        u["forms"].add(name)
        if m.get("source"):
            u["sources"].add(m["source"])
        if len(name) > len(u["name"]):
            u["name"] = name
    items = list(uniq.values())
    n = len(items)
    uf = _UF(n)

    blocks: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(items):
        toks = name_tokens(it["name"])
        for t in set(toks):
            blocks[t].append(i)
        if len(toks) >= 2:
            blocks[_initials(toks)].append(i)
    pairs: set[tuple[int, int]] = set()
    for members in blocks.values():
        if len(members) > 60:  # a token shared by dozens of names says nothing
            continue
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                pairs.add((members[x], members[y]))

    scored = []
    for i, j in pairs:
        if not _compatible(items[i]["type"], items[j]["type"]):
            continue
        s, why = similarity(items[i]["name"], items[j]["name"])
        if s > 0:
            scored.append((s, why, i, j))
    scored.sort(reverse=True)

    merges: list[dict] = []
    weak: list[tuple[float, str, int, int]] = []
    for s, why, i, j in scored:
        if s >= STRONG:
            if uf.find(i) != uf.find(j):
                uf.union(i, j)
                merges.append({"a": items[i]["name"], "b": items[j]["name"], "score": round(s, 3), "reason": why})
        else:
            weak.append((s, why, i, j))

    ambiguous: list[dict] = []
    by_short: dict[int, list[tuple[float, str, int, int]]] = defaultdict(list)
    for s, why, i, j in weak:
        short = i if len(name_tokens(items[i]["name"])) <= len(name_tokens(items[j]["name"])) else j
        by_short[short].append((s, why, i, j))
    for short, cands in by_short.items():
        clusters: dict[int, tuple[float, str, int]] = {}
        for s, why, i, j in cands:
            other = j if short == i else i
            root = uf.find(other)
            if root == uf.find(short):
                continue
            ctx = _context(items[short]["name"], items[other]["name"], neighbors, items[short], items[other])
            post = 1 / (1 + math.exp(-(_logit(s) + ctx)))
            if post >= MERGE_P and (root not in clusters or post > clusters[root][0]):
                clusters[root] = (post, why, other)
        if len(clusters) == 1:
            (root, (post, why, other)), = clusters.items()
            uf.union(short, other)
            merges.append({"a": items[short]["name"], "b": items[other]["name"], "score": round(post, 3),
                           "reason": why + " + shared context"})
        elif len(clusters) > 1:
            ambiguous.append({"name": items[short]["name"],
                              "candidates": sorted({items[o]["name"] for _, _, o in clusters.values()})})

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    entities, lookup = [], {}
    for k, members in enumerate(sorted(groups.values(), key=lambda g: -sum(items[i]["count"] for i in g))):
        best = max(members, key=lambda i: (len(name_tokens(items[i]["name"])), items[i]["count"]))
        types = [items[i]["type"] for i in members if items[i]["type"] != "Other"]
        ent = {"id": f"e{k + 1}", "name": items[best]["name"],
               "type": max(set(types), key=types.count) if types else "Other",
               "aliases": sorted({f for i in members for f in items[i]["forms"]} - {items[best]["name"]}),
               "mentions": sum(items[i]["count"] for i in members),
               "sources": sorted({s for i in members for s in items[i]["sources"]})}
        entities.append(ent)
        for i in members:
            lookup.setdefault(fold(items[i]["name"]), ent["id"])
    return {"entities": entities, "lookup": lookup, "merges": merges, "ambiguous": ambiguous}


def _context(name_a: str, name_b: str, neighbors: dict[str, set[str]], a: dict, b: dict) -> float:
    """Log-odds boost from shared neighbours and shared sources."""
    na, nb = neighbors.get(fold(name_a), set()), neighbors.get(fold(name_b), set())
    shared = len((na & nb) - {fold(name_a), fold(name_b)})
    return 0.9 * min(shared, 3) + (0.4 if a["sources"] & b["sources"] else 0.0)
