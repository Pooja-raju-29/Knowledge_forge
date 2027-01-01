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
import re
from collections import defaultdict

from knowledge_forge.research.quads import FUNCTIONAL

_NUM_PREFIX = re.compile(r"^\s*([-+]?\d+(?:\.\d+)?)")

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


def _token_set(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", (text or "").lower()) if len(w) > 2 or w.isdigit()}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


_ARXIV_VER = re.compile(r"^(arxiv:\d{4}\.\d{4,5})(?:v(\d+))?$")


def _base_source_and_ver(source: str) -> tuple[str, int]:
    m = _ARXIV_VER.match(source or "")
    if not m:
        return source or "", 0
    return m.group(1), int(m.group(2) or 1)


def discover(claims: list[dict], priors: dict[str, float], iterations: int = 25) -> dict:
    """Run truth discovery with citation/copy echo discounting, stance tracking, and v1->v2 superseding.

    ``claims``: one item per assertion with entity ids already resolved:
    ``{"s", "p", "o", "time", "negated", "conf", "source", ...}``. ``priors``: source -> prior reliability.
    Returns ``{"claims": [...], "sources": {source: reliability}, "conflicts": [...], "iterations": k}``.
    """
    # Supersede older arXiv versions (e.g. v1 when v2 of the same paper exists)
    max_ver: dict[str, int] = {}
    for c in claims:
        base, ver = _base_source_and_ver(c.get("source", ""))
        if ver > max_ver.get(base, 0):
            max_ver[base] = ver

    # one vote per (source, claim): the strongest assertion wins, discounted if cited/copied echo
    votes: dict[tuple, dict[str, float]] = defaultdict(dict)
    seen_quotes: dict[tuple, list[tuple[str, set[str]]]] = defaultdict(list)
    echoes: dict[tuple, set[str]] = defaultdict(set)
    superseded: dict[tuple, set[str]] = defaultdict(set)
    stances: dict[tuple, dict[str, int]] = defaultdict(lambda: {"supporting": 0, "contrasting": 0, "mentioning": 0})

    for c in claims:
        key = (c["s"], c["p"], c["o"], c.get("time", ""))
        base, ver = _base_source_and_ver(c.get("source", ""))
        if ver and ver < max_ver.get(base, 0):
            superseded[key].add(c["source"])
            continue  # newer version of the same paper supersedes older version

        quote = c.get("quote", "")
        stance = c.get("stance") or ("mentioning" if c.get("speaker") == "cited_paper" else "self_paper")
        if stance in stances[key]:
            stances[key][stance] += 1

        discount = 1.0
        if c.get("speaker") == "cited_paper":
            discount = 0.5 if stance in ("supporting", "contrasting") else 0.35
            echoes[key].add(c["source"])
        else:
            q_toks = _token_set(quote)
            if len(q_toks) >= 6:
                for prev_src, prev_toks in seen_quotes[key]:
                    if prev_src != c["source"] and len(prev_toks) >= 6 and _jaccard(q_toks, prev_toks) >= 0.75:
                        discount = 0.15
                        echoes[key].add(c["source"])
                        break
                if len(seen_quotes[key]) < 12:
                    seen_quotes[key].append((c["source"], q_toks))

        is_neg = bool(c.get("negated")) or stance == "contrasting"
        w = c["conf"] * discount * (-1.0 if is_neg else 1.0)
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
                    "echo_sources": sorted(echoes.get(key, set())),
                    "superseded_sources": sorted(superseded.get(key, set())),
                    "stances": dict(stances[key]),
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


def pool_numeric_results(claims: list[dict]) -> list[dict]:
    """Pool numeric claims sharing ``(s, p)`` and flag outliers vs. normal heterogeneity (I^2)."""
    buckets: dict[tuple[str, str], list[tuple[float, dict]]] = defaultdict(list)
    for c in claims:
        m = _NUM_PREFIX.match(str(c.get("o_name") or c.get("o") or ""))
        if m:
            buckets[(c.get("s", ""), c.get("p", ""))].append((float(m.group(1)), c))
    pooled: list[dict] = []
    for (s, p), items in buckets.items():
        if len(items) < 2:
            continue
        vals = sorted(v for v, _ in items)
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / max(len(vals) - 1, 1)
        std = math.sqrt(var)
        median = vals[len(vals) // 2]
        devs = sorted(abs(v - median) for v in vals)
        mad = devs[len(devs) // 2]
        outliers = [
            {"o": c.get("o_name") or c.get("o"), "value": v, "support": c.get("support", [])}
            for v, c in items
            if abs(v - median) > max(3.0 * mad, 0.2 * abs(median), 1e-6)
        ]
        # Simple I^2 proxy: relative spread vs mean
        cv = std / max(abs(mean), 1e-6)
        i2 = round(min(1.0, cv / (cv + 0.05)), 4)
        pooled.append(
            {
                "s": s,
                "s_name": items[0][1].get("s_name", s),
                "p": p,
                "n": len(vals),
                "pooled_mean": round(mean, 4),
                "std": round(std, 4),
                "i2": i2,
                "outliers": outliers,
            }
        )
    return pooled


def rank_by_eig(claims: list[dict], top: int = 10) -> list[dict]:
    """Rank claims by Expected Information Gain (high entropy + low evidence count first)."""
    ranked = []
    for c in claims:
        p = min(max(float(c.get("p_true", 0.5)), 1e-6), 1 - 1e-6)
        entropy = -(p * math.log2(p) + (1 - p) * math.log2(1 - p))
        n_ev = len(c.get("support", [])) + len(c.get("against", []))
        eig = entropy / math.sqrt(1.0 + n_ev)
        ranked.append({**c, "eig": round(eig, 4)})
    ranked.sort(key=lambda x: -x["eig"])
    return ranked[:top]
