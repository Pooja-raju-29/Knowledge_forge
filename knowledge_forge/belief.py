"""Bayesian reasoning over the prerequisite graph.

Plain Bayesian Knowledge Tracing treats every concept as independent: a miss on "Backpropagation"
only lowers "Backpropagation". But the graph says it rests on the chain rule and gradients, so the
miss is also evidence about *them*. This module uses that structure.

* **Evidence spreads along prerequisites.** A correct answer raises belief in the concepts it
  rests on (weaker per hop). Inferred belief can unlock the next step but never certifies
  mastery on its own: it is capped below ``MASTERED`` until the learner answers on that concept.
* **A miss is traced to its most likely root.** The posterior that concept ``r`` is the *first
  broken link* is proportional to P(r unknown) x P(every prerequisite of r known). It is
  explainable ("you probably need X, not Y") and is what the remediation step points to.
* **Uncertainty is explicit.** Each concept carries an evidence count; the probe picker asks
  where the model knows least and where one answer would teach it the most.
* **Load is modelled, gently.** A two-state filter (fine / overloaded) reads recent accuracy and,
  if supplied, answer time against the learner's own median. It only ever shrinks and softens the
  next block. It never scores, times or ranks the learner. It is a design aid, not a diagnosis.

Everything here is pure arithmetic on the learner dict, so it runs offline and is easy to test.
"""
from __future__ import annotations

import math
from statistics import median

from knowledge_forge import learning
from knowledge_forge.knowledge_base import tokenize

HOP_DECAY = 0.6        # evidence weight per hop up the prerequisite chain
MAX_HOPS = 4
UP_LR = 3.0            # likelihood ratio for "knows the prerequisite" after a correct answer downstream
DOWN_LR = 1.8          # likelihood ratio against it, scaled by its share of blame for a miss
INFERRED_CAP = 0.8     # below MASTERED: inference alone cannot certify mastery
MAX_CANDIDATES = 12
PLACEMENT_QUESTIONS = 5
PLACEMENT_STOP = 0.3   # an untouched concept scores 0.72 or more, so only settled ones end the quiz

# Overload filter: hidden state "overloaded", observed through accuracy and slowness.
STAY_FINE, TO_OVERLOADED, RECOVER = 0.9, 0.1, 0.3
P_CORRECT = {False: 0.8, True: 0.45}     # P(correct | overloaded?)
P_SLOW = {False: 0.15, True: 0.5}        # P(slow | overloaded?)
SLOW_FACTOR = 2.0
OVERLOAD_AT = 0.6


# ─── Belief helpers ─────────────────────────────────────────────────────────
def belief(data: dict, cid: str) -> float:
    """Current P(knows). Concepts never seen sit at the BKT prior rather than at zero."""
    s = data["concepts"].get(cid)
    return s["p"] if s else learning.P_INIT


def evidence(data: dict, cid: str) -> float:
    s = data["concepts"].get(cid)
    return (s["attempts"] + s.get("ev", 0.0)) if s else 0.0


def uncertainty(data: dict, cid: str) -> float:
    """Standard deviation of a Beta-like belief with the concept's effective evidence."""
    p = belief(data, cid)
    return math.sqrt(p * (1 - p) / (evidence(data, cid) + 2))


def _odds_shift(p: float, lr: float, weight: float) -> float:
    odds = p / (1 - p) * lr ** weight
    return odds / (1 + odds)


def ancestors(path: dict, cid: str, max_hops: int = MAX_HOPS) -> dict[str, int]:
    """Every concept ``cid`` rests on, with its distance in hops (nearest path wins)."""
    seen: dict[str, int] = {}
    frontier = [cid]
    for hop in range(1, max_hops + 1):
        nxt = []
        for c in frontier:
            for p in path["requires"].get(c, ()):
                if p != cid and p not in seen:
                    seen[p] = hop
                    nxt.append(p)
        frontier = nxt
    return seen


# ─── Root cause of a miss ───────────────────────────────────────────────────
def root_cause(path: dict, data: dict, cid: str) -> list[dict]:
    """Posterior over which concept is the first broken link behind a miss on ``cid``."""
    cands = [cid] + sorted(ancestors(path, cid), key=lambda a: belief(data, a))[:MAX_CANDIDATES - 1]
    raw = {}
    for r in cands:
        score = 1 - belief(data, r)
        for a in ancestors(path, r):
            score *= belief(data, a)
        raw[r] = score
    total = sum(raw.values()) or 1.0
    names = path["concepts"]
    out = [{"concept": r, "name": names[r]["name"], "probability": round(v / total, 3)}
           for r, v in raw.items() if r in names]
    return sorted(out, key=lambda d: -d["probability"])


# ─── Spreading evidence ─────────────────────────────────────────────────────
def spread(path: dict, data: dict, cid: str, correct: bool) -> list[dict]:
    """Update the prerequisites of ``cid`` after an answer. Returns what changed, for display."""
    changed = []
    blame = {} if correct else {d["concept"]: d["probability"] for d in root_cause(path, data, cid)}
    for a, hop in ancestors(path, cid).items():
        if a not in path["concepts"]:
            continue
        weight = HOP_DECAY ** hop if correct else blame.get(a, 0.0)
        if weight <= 0.01:
            continue
        s = learning.concept_state(data, a)
        before = s["p"]
        after = _odds_shift(before, UP_LR if correct else 1 / DOWN_LR, weight)
        if s["attempts"] == 0:
            after = min(after, INFERRED_CAP)
        s["p"] = round(min(0.999, max(0.001, after)), 4)
        s["ev"] = round(s.get("ev", 0.0) + weight, 3)
        if abs(s["p"] - before) >= 0.005:
            changed.append({"concept": a, "name": path["concepts"][a]["name"], "from": before, "to": s["p"]})
    return changed


# ─── What to ask next ───────────────────────────────────────────────────────
def _entropy(p: float) -> float:
    p = min(0.999, max(0.001, p))
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def next_probe(path: dict, data: dict, k: int = 3) -> list[dict]:
    """Concepts where one answer would tell the model the most.

    Score = entropy of the belief x how much a correct answer would carry upstream, discounted by
    evidence already held. A deep, unsure concept scores high: answering it settles many others.
    """
    out = []
    for cid, c in path["concepts"].items():
        p = belief(data, cid)
        if p >= learning.MASTERED:
            continue
        reach = 1 + sum(HOP_DECAY ** h for h in ancestors(path, cid).values())
        score = _entropy(p) * reach / (1 + evidence(data, cid))
        out.append({"concept": cid, "name": c["name"], "score": round(score, 3), "belief": round(p, 3),
                    "reason": (f"Not sure yet ({p:.0%}); an answer here also tells us about "
                               f"{len(ancestors(path, cid))} concept(s) it rests on.")})
    return sorted(out, key=lambda d: -d["score"])[:k]


def next_placement(path: dict, data: dict, asked: list[str]) -> dict | None:
    """The next question of the placement quiz, one per concept, or None when it is finished.

    It ends after PLACEMENT_QUESTIONS, or as soon as no answer would score PLACEMENT_STOP or more.
    """
    if len(asked) >= PLACEMENT_QUESTIONS:
        return None
    probes = next_probe(path, data, len(path["concepts"]))
    best = next((p for p in probes if p["concept"] not in asked), None)
    return best if best and best["score"] >= PLACEMENT_STOP else None


# ─── Load filter (calm mode) ────────────────────────────────────────────────
def load_state(data: dict) -> dict:
    return data.setdefault("load", {"p": 0.1, "ms": []})


def update_load(data: dict, correct: bool, ms: float | None = None) -> float:
    """Filter step: returns P(overloaded) after one answer. ``ms`` is optional answer time."""
    st = load_state(data)
    slow = None
    hist = [m for m in st["ms"] if m > 0]
    if ms and ms > 0:
        if len(hist) >= 5:
            slow = ms > SLOW_FACTOR * median(hist)
        st["ms"] = (st["ms"] + [round(ms)])[-20:]
    prior = st["p"] * (1 - RECOVER) + (1 - st["p"]) * TO_OVERLOADED
    like = {}
    for over in (False, True):
        v = P_CORRECT[over] if correct else 1 - P_CORRECT[over]
        if slow is not None:
            v *= P_SLOW[over] if slow else 1 - P_SLOW[over]
        like[over] = v
    num = prior * like[True]
    st["p"] = round(num / (num + (1 - prior) * like[False]), 4)
    return st["p"]


def is_overloaded(data: dict) -> bool:
    return load_state(data)["p"] >= OVERLOAD_AT


# ─── Calm profile ───────────────────────────────────────────────────────────
def profile(data: dict) -> dict:
    p = data.setdefault("profile", {})
    p.setdefault("calm", False)
    p.setdefault("interests", [])
    return p


def set_profile(data: dict, calm: bool | None = None, interests: list | None = None) -> dict:
    p = profile(data)
    if calm is not None:
        p["calm"] = bool(calm)
    if interests is not None:
        clean = []
        for i in interests[:10]:
            t = " ".join(str(i).split())[:40]
            if t and t.lower() not in [c.lower() for c in clean]:
                clean.append(t)
        p["interests"] = clean
    return p


def interest_score(concept: dict, interests: list[str]) -> int:
    """How many interest words appear in a concept's name or description."""
    if not interests:
        return 0
    want = {t for i in interests for t in tokenize(i) if len(t) > 2}
    have = set(tokenize(f"{concept.get('name', '')} {concept.get('description', '')}"))
    return len(want & have)


def calm_plan(path: dict, data: dict, minutes: int = 20, now: float | None = None) -> list[dict]:
    """A smaller, predictable block: reviews first, at most one new concept, shorter if overloaded.

    Same ingredients as ``learning.plan_block`` so nothing is hidden; just fewer of them, in a
    fixed order (review, fix a gap, one new thing), and among equally ready new concepts the
    ones that match the learner's interests come first.
    """
    cap = 2 if is_overloaded(data) else 3
    items = learning.plan_block(path, data, minutes, now)
    interests = profile(data)["interests"]
    kept, new = [], []
    for i in items:
        (new if i["kind"] == "learn" else kept).append(i)
    if interests:
        new.sort(key=lambda i: -interest_score(path["concepts"][i["concept"]], interests))
        for i in new[:1]:
            if interest_score(path["concepts"][i["concept"]], interests):
                i["reason"] += " Picked because it matches your interests."
    block = (kept + new[:1])[:cap]
    for i in block:
        i["calm"] = True
    return block
