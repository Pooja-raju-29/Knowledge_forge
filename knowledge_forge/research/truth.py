"""Bayesian truth discovery over quads: how likely is each claim, and how far to trust each source.

The model follows the Accu family of truth-discovery methods (Dong, Berti-Equille, Srivastava 2009):

* A source with reliability ``r`` that states a value contributes a vote ``ln(n * r / (1 - r))``,
  where ``n`` is the assumed number of plausible wrong values.
* For predicates where a subject has one object (born in, capital of), the candidate objects compete:
  ``P(value) = exp(votes) / (sum of exp(votes) + unobserved values)``.
* For other predicates a claim stands alone: its log-odds are the sum of support votes minus denial votes.
* Source reliability is then re-estimated from how believable the claims it makes are, with a Beta prior
  (strength ``PRIOR_STRENGTH``) so one source cannot vouch for itself, and the two steps repeat until stable.

Limits, stated plainly: sources are treated as independent (copying is only partly handled, by counting
a source once per claim), and text that sounds sure is not text that is right. Treat the numbers as a
ranking of what to check first, not as ground truth.
"""
from __future__ import annotations

import math
from collections import defaultdict

from knowledge_forge.research.quads import FUNCTIONAL

N_FALSE = 10
PRIOR_STRENGTH = 4.0
R_MIN, R_MAX = 0.05, 0.95
CONTESTED_MIN = 0.1  # runner-up belief at which competing values count as a real dispute
TYPE_PRIOR = {"pdf": 0.75, "arxiv": 0.7, "url": 0.65, "youtube": 0.55, "text": 0.6, "anki": 0.55, "note": 0.5}
DEFAULT_PRIOR = 0.6


def source_prior(source_type: str) -> float:
    return TYPE_PRIOR.get(source_type or "", DEFAULT_PRIOR)


def _vote(r: float, n: int = N_FALSE) -> float:
    r = min(max(r, R_MIN), R_MAX)
    return math.log(n * r / (1 - r))


def _logodds_vote(r: float) -> float:
    r = min(max(r, R_MIN), R_MAX)
    return math.log(r / (1 - r))


def discover(claims: list[dict], priors: dict[str, float], iterations: int = 25) -> dict:
    """Run truth discovery.

    ``claims``: one item per assertion with entity ids already resolved:
    ``{"s", "p", "o", "time", "negated", "conf", "source"}``. ``priors``: source -> prior reliability.
    Returns ``{"claims": [...], "sources": {source: reliability}, "groups": [...], "iterations": k}``.
    """
    # one vote per (source, claim): the strongest assertion wins, a denial and an assertion cancel by weight
    votes: dict[tuple, dict[str, float]] = defaultdict(dict)
    for c in claims:
        key = (c["s"], c["p"], c["o"], c.get("time", ""))
        w = c["conf"] * (-1.0 if c.get("negated") else 1.0)
        cur = votes[key].get(c["source"])
        if cur is None or abs(w) > abs(cur):
            votes[key][c["source"]] = w
    sources = sorted({s for v in votes.values() for s in v})
    rel = {s: min(max(priors.get(s, DEFAULT_PRIOR), R_MIN), R_MAX) for s in sources}
    prior = dict(rel)

    groups: dict[tuple, list[tuple]] = defaultdict(list)  # competing values for functional predicates
    for key in votes:
        s, p, _o, t = key
        if p in FUNCTIONAL:
            groups[(s, p, t)].append(key)

    belief: dict[tuple, float] = {}
    it = 0
    for it in range(1, iterations + 1):  # noqa: B007 - read after the loop
        belief = {}
        done: set[tuple] = set()
        for members in groups.values():
            scores = {k: sum(w * _vote(rel[src]) for src, w in votes[k].items()) for k in members}
            unseen = max(N_FALSE + 1 - len(members), 0)
            top = max(max(scores.values()), 0.0)
            z = sum(math.exp(sc - top) for sc in scores.values()) + unseen * math.exp(-top)
            for k, sc in scores.items():
                belief[k] = math.exp(sc - top) / z
            done.update(members)
        for key, vs in votes.items():
            if key in done:
                continue
            lo = sum(w * _logodds_vote(rel[src]) for src, w in vs.items())
            belief[key] = 1 / (1 + math.exp(-max(min(lo, 30), -30)))
        new_rel = {}
        for s in sources:
            a0, b0 = PRIOR_STRENGTH * prior[s], PRIOR_STRENGTH * (1 - prior[s])
            num = den = 0.0
            for key, vs in votes.items():
                if s in vs:
                    w = abs(vs[s])
                    num += w * (belief[key] if vs[s] > 0 else 1 - belief[key])
                    den += w
            new_rel[s] = min(max((a0 + num) / (a0 + b0 + den), R_MIN), R_MAX)
        delta = max((abs(new_rel[s] - rel[s]) for s in sources), default=0.0)
        rel = new_rel
        if delta < 1e-4:
            break

    out = []
    for key, vs in votes.items():
        s, p, o, t = key
        out.append({"s": s, "p": p, "o": o, "time": t, "p_true": round(belief[key], 4),
                    "support": sorted(src for src, w in vs.items() if w > 0),
                    "against": sorted(src for src, w in vs.items() if w < 0),
                    "functional": p in FUNCTIONAL})
    out.sort(key=lambda c: -c["p_true"])

    conflicts = []
    for (s, p, t), members in groups.items():
        if len(members) < 2:
            continue
        ranked = sorted(members, key=lambda k: -belief[k])
        probs = [belief[k] for k in ranked]
        ent = -sum(x * math.log(x) for x in probs if x > 0)
        conflicts.append({"s": s, "p": p, "time": t, "entropy": round(ent, 4),
                          "values": [{"o": k[2], "p_true": round(belief[k], 4),
                                      "support": sorted(src for src, w in votes[k].items() if w > 0)}
                                     for k in ranked]})
    conflicts.sort(key=lambda g: -g["entropy"])
    return {"claims": out, "sources": {s: round(r, 4) for s, r in rel.items()}, "conflicts": conflicts,
            "iterations": it}


def status(p_true: float, contested: bool) -> str:
    if contested:
        return "contested"
    if p_true >= 0.85:
        return "well supported"
    if p_true >= 0.6:
        return "likely"
    return "weak"
