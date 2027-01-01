"""Quads: (subject, predicate, object) plus the context they were stated in.

A quad is one statement a source makes, not a fact. The context records where it came from
(source, passage, quote), when it holds (``time``), whether the source denies it (``negated``)
and how sure the extractor was (``conf``). Whether the statement is *true* is decided later,
by :mod:`knowledge_forge.research.truth`, from all the quads together.
"""
from __future__ import annotations

import re

from knowledge_forge import studio
from knowledge_forge.graph import ENTITY_TYPES, norm_type

# canonical predicate -> surface forms. Anything not listed keeps a snake_case form of its own.
PREDICATES: dict[str, tuple[str, ...]] = {
    "is_a": ("is a", "is an", "type of", "kind of", "is a type of", "is a kind of", "instance of", "is an instance of"),
    "part_of": ("part of", "is part of", "belongs to", "component of", "is a component of", "subset of"),
    "located_in": ("located in", "based in", "situated in", "lies in", "found in"),
    "born_in": ("born in", "was born in", "birthplace"),
    "died_in": ("died in", "death place"),
    "founded_in": ("founded in", "established in", "created in", "started in"),
    "founded_by": ("founded by", "established by", "started by"),
    "capital_of": ("capital of", "is the capital of"),
    "headquartered_in": ("headquartered in", "has headquarters in", "headquarters in"),
    "works_at": ("works at", "works for", "employed by", "employed at"),
    "causes": ("causes", "leads to", "results in", "triggers", "gives rise to"),
    "requires": ("requires", "needs", "depends on", "relies on", "is based on"),
    "uses": ("uses", "employs", "utilizes", "utilises", "applies"),
    "enables": ("enables", "allows", "makes possible"),
    "improves": ("improves", "outperforms", "is better than"),
    "defeated": ("defeated", "beat", "won against"),
    "wrote": ("wrote", "authored", "is the author of"),
    "published_in": ("published in", "appeared in"),
    "cites": ("cites", "references"),
    "supports": ("supports", "confirms", "corroborates", "provides evidence for"),
    "contradicts": ("contradicts", "disputes", "refutes", "challenges"),
    "evaluates_on": ("evaluates on", "evaluated on", "tested on", "benchmarked on"),
    "extends": ("extends", "builds on", "generalizes"),
    "variant_of": ("variant of", "version of"),
    "defines": ("defines", "is defined as"),
}
# A subject has at most one object for these (at a given time), so different objects compete.
FUNCTIONAL = frozenset({"born_in", "died_in", "founded_in", "capital_of", "headquartered_in", "published_in"})

# The date belongs to the event, not to which claim is true, so it must not split competing values.
TIME_INVARIANT = frozenset({"born_in", "died_in", "founded_in", "capital_of", "published_in"})

_SURFACE = {form: canon for canon, forms in PREDICATES.items() for form in forms}
_AUX = re.compile(r"^(?:was|were|is|are|been|has been|have been|had been|also|later|then)\s+")
_YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")


def canonical_predicate(label: str) -> str:
    raw = " ".join(re.sub(r"[^\w\s]", " ", (label or "").lower()).split())
    if not raw:
        return ""
    if raw in _SURFACE:
        return _SURFACE[raw]
    stripped = _AUX.sub("", raw)
    if stripped in _SURFACE:
        return _SURFACE[stripped]
    return re.sub(r"\s+", "_", stripped or raw)[:40]


def norm_time(value) -> str:
    """A year if one is present, else empty. Time only separates claims, it is never required."""
    m = _YEAR.search(str(value or ""))
    return m.group(1) if m else ""


def _conf(value, default: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return min(1.0, max(0.05, v)) if v == v else default


def validate_quads(data, passages: dict[int, dict]) -> list[dict]:
    """Schema-check model output. Drops malformed items, ties each quad to a real passage."""
    items = data.get("quads") if isinstance(data, dict) else data
    out: list[dict] = []
    for q in items if isinstance(items, list) else []:
        if not isinstance(q, dict):
            continue
        s = studio.text_field(q.get("subject"), 120)
        o = studio.text_field(q.get("object"), 120)
        p = canonical_predicate(studio.text_field(q.get("predicate"), 80))
        if len(s) < 2 or len(o) < 1 or not p or s.lower() == o.lower():
            continue
        pn = q.get("passage")
        pn = str(pn).strip().strip("[]") if isinstance(pn, int | str) and not isinstance(pn, bool) else ""
        if not pn.isdigit() or int(pn) not in passages:
            continue
        pn = int(pn)
        quote = studio.text_field(q.get("quote"), 300)
        src = passages[pn]
        # a quote the model made up is dropped rather than shown as evidence
        if quote and quote.lower()[:60] not in " ".join(src["text"].lower().split()):
            quote = ""
        out.append({
            "s": s, "p": p, "o": o,
            "s_type": norm_type(q.get("subject_type")), "o_type": norm_type(q.get("object_type")),
            "time": norm_time(q.get("time")), "negated": bool(q.get("negated")),
            "conf": _conf(q.get("confidence"), 0.7), "source": src["source"], "passage": src["id"],
            "quote": quote, "fallback": False,
        })
    return out


def extraction_prompt(context: str, max_quads: int) -> str:
    preds = ", ".join(PREDICATES)
    return (
        f"Extract at most {max_quads} factual statements from the numbered passages as quads. Each quad is one "
        "claim the text makes about the world, even if you doubt it; do not correct the text. Return ONLY JSON: "
        '{"quads": [{"subject": full name, "subject_type": one of ' + ", ".join(ENTITY_TYPES) + ', "predicate": '
        f"short verb phrase, preferably one of: {preds}, "
        '"object": full name or value, "object_type": same list, "time": year or "", "negated": true only if the '
        'text says the relation does NOT hold, "confidence": 0-1 for how clearly the text states it, '
        '"quote": a short exact quote supporting it, "passage": passage number}]}. Use full names, never '
        "pronouns. Skip opinions, questions and vague statements.\n\n"
        f"Passages:\n{context}"
    )


_NP = r"(?:(?:[Tt]he\s+)?[A-Z][\w\-+']+(?:\s+(?:of|the|de|and|model)?\s*[A-Z0-9][\w\-+']+){0,4})"
_OBJ = r"(?:[A-Za-z0-9][\w\-+']+(?:\s+(?!on\b|in\b|for\b|with\b|using\b)[A-Za-z0-9][\w\-+']+){0,4})"
_PATTERNS = [
    (re.compile(rf"^(?P<s>{_NP}) (?:was|is) born in (?P<o>{_NP})"), "born_in"),
    (re.compile(rf"^(?P<s>{_NP}) (?:died|passed away) in (?P<o>{_NP})"), "died_in"),
    (re.compile(rf"^(?P<s>{_NP}) (?:was|were) founded by (?P<o>{_NP})"), "founded_by"),
    (re.compile(rf"^(?P<s>{_NP}) founded (?P<o>{_NP})"), "founded"),
    (re.compile(rf"^(?P<s>{_NP}) (?:is|was) the capital of (?P<o>{_NP})"), "capital_of"),
    (re.compile(rf"^(?P<s>{_NP}) (?:is|are) (?:located|based|situated) in (?P<o>{_NP})"), "located_in"),
    (re.compile(rf"^(?P<s>{_NP}) (?:is|are) a prerequisite for (?P<o>{_OBJ})(?:\s+(?:on|in|for)\b|[.,;]|$)"),
     "prerequisite_of"),
    (re.compile(rf"^(?P<s>{_NP}) (?:achieves|reaches|obtains) (?P<o>\d+(?:\.\d+)?%?(?:\s+[A-Za-z0-9\-]+)?)"),
     "achieves"),
    (re.compile(rf"^(?P<s>{_NP}) (?:is|was) (?:a|an) (?P<o>[a-z][\w\- ]{{2,40}}?)(?:[.,;]| that | which | who |$)"),
     "is_a"),
    (re.compile(rf"^(?P<s>{_NP}) (?P<v>causes|requires|enables|uses|improves|outperforms|extends|approximates|"
                rf"introduces|relies on|defeated|wrote|cites|contradicts|supports) (?P<o>{_OBJ})"
                rf"(?:\s+(?:on|in|for|with|using)\b|[.,;]|$)"), None),
]


def heuristic_quads(passages: dict[int, dict]) -> list[dict]:
    """Pattern + table fallback for when no model is available. Low confidence, flagged ``fallback``."""
    from knowledge_forge.research import parser as _parser

    out: list[dict] = []
    for p in passages.values():
        out.extend(_parser.extract_table_quads(p["text"], p["source"], p["id"]))
        for sent in studio.sentences(p["text"]):
            for rx, pred in _PATTERNS:
                m = rx.match(sent)
                if not m:
                    continue
                gd = m.groupdict()
                canon = pred or canonical_predicate(gd.get("v", ""))
                o = gd["o"].strip()
                if o.lower() != gd["s"].strip().lower():
                    denied = bool(re.search(r"\b(?:not|never|no longer)\b", sent))
                    out.append({"s": gd["s"].strip(), "p": canon, "o": o, "s_type": "Other", "o_type": "Other",
                                "time": norm_time(sent), "negated": denied, "conf": 0.45, "source": p["source"],
                                "passage": p["id"], "quote": sent[:300], "fallback": True})
                break
    return out


def batches(passages: list[dict], budget: int = 6000, per_batch: int = 8) -> list[dict[int, dict]]:
    """Group passages into model-sized batches, numbered from 1 inside each batch."""
    out, cur, used = [], {}, 0
    for p in passages:
        if cur and (used + len(p["text"]) > budget or len(cur) >= per_batch):
            out.append(cur)
            cur, used = {}, 0
        cur[len(cur) + 1] = p
        used += len(p["text"])
    if cur:
        out.append(cur)
    return out
