"""Pluggable extractors: anything that turns a batch of passages into quads.

Built in: ``pattern`` (no model), ``llm`` (Gemini or Ollama through the existing client) and ``ner`` (a small
local entity model such as GLiNER, run on CPU). ``hybrid`` runs a cheap extractor first and sends only the
passages it found nothing in to a stronger one.

Bring your own model in one of two ways:

* pass any ``predictor(text, labels) -> [{"text", "label", "start", "end", "score"}]`` to :class:`NERExtractor`
  (this is GLiNER's ``predict_entities`` shape, and easy to wrap around spaCy, a fine-tuned token classifier or
  an ONNX model);
* publish a package that exposes an entry point in the ``knowledge_forge.extractors`` group pointing at a
  factory ``factory(**context) -> extractor``; it then shows up in :func:`available` by name.
"""
from __future__ import annotations

import os
import re
from collections.abc import Callable
from importlib import metadata
from typing import Protocol

from knowledge_forge import studio
from knowledge_forge.graph import ENTITY_TYPES, norm_type
from knowledge_forge.research import quads as q

DEFAULT_LABELS = ("person", "organization", "location", "concept", "event", "technology", "date", "work")
DEFAULT_NER_MODEL = "urchade/gliner_small-v2.1"
ENTRY_POINT_GROUP = "knowledge_forge.extractors"


class ExtractorUnavailable(RuntimeError):
    """The extractor needs something that is not installed or configured."""


class Extractor(Protocol):
    name: str

    def extract_batch(self, batch: dict[int, dict]) -> list[dict]:
        """Quads for ``{n: {"id", "source", "text", ...}}``; ``[]`` when nothing was found."""


class PatternExtractor:
    name = "pattern"

    def extract_batch(self, batch: dict[int, dict]) -> list[dict]:
        return q.heuristic_quads(batch)


class LLMExtractor:
    name = "llm"

    def __init__(self, generate: Callable[[str], str], max_quads: int = 12) -> None:
        self.generate, self.max_quads = generate, max_quads

    def extract_batch(self, batch: dict[int, dict]) -> list[dict]:
        from knowledge_forge.llm import parse_json_output  # keeps this module importable without the model stack

        context = "\n\n".join(f"[{n}] {p['text']}" for n, p in batch.items())
        try:
            raw = self.generate(q.extraction_prompt(context, self.max_quads))
            return q.validate_quads(parse_json_output(raw), batch)
        except Exception:  # noqa: BLE001 - any model or parse failure means "found nothing"
            return []


_SURFACE_BY_LENGTH = sorted(q._SURFACE, key=len, reverse=True)  # noqa: SLF001 - longest phrase wins


def predicate_between(text: str) -> tuple[str, float]:
    """Canonical predicate for the words between two mentions: (predicate, confidence), or ("", 0)."""
    t = " " + " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split()) + " "
    for form in _SURFACE_BY_LENGTH:
        if f" {form} " in t:
            return q._SURFACE[form], 0.8  # noqa: SLF001
    words = t.split()
    if 1 <= len(words) <= 3 and all(len(w) > 2 for w in words) and not set(words) & {"and", "the", "with", "but", "or"}:
        return q.canonical_predicate(t), 0.45
    return "", 0.0


class NERExtractor:
    """Entities from a small model, relations from the words between neighbouring mentions."""

    name = "ner"

    def __init__(self, predictor: Callable[[str, list[str]], list[dict]], labels=DEFAULT_LABELS,
                 threshold: float = 0.5, window: int = 2) -> None:
        self.predictor, self.labels, self.threshold, self.window = predictor, list(labels), threshold, window

    def extract_batch(self, batch: dict[int, dict]) -> list[dict]:
        out: list[dict] = []
        for p in batch.values():
            for sent in studio.sentences(p["text"]):
                try:
                    ents = [e for e in self.predictor(sent, self.labels) if e.get("score", 1.0) >= self.threshold]
                except Exception:  # noqa: BLE001 - a bad sentence must not sink the batch
                    continue
                ents.sort(key=lambda e: e["start"])
                for i, a in enumerate(ents):
                    for b in ents[i + 1:i + 1 + self.window]:
                        if b["start"] < a["end"] or a["text"].lower() == b["text"].lower():
                            continue
                        pred, strength = predicate_between(sent[a["end"]:b["start"]])
                        if not pred:
                            continue
                        negated = bool(re.search(r"\b(?:not|never|no longer)\b", sent[a["end"]:b["start"]]))
                        out.append({"s": a["text"], "p": pred, "o": b["text"], "s_type": norm_type(a["label"]),
                                    "o_type": norm_type(b["label"]), "time": q.norm_time(sent), "negated": negated,
                                    "conf": round(min(a.get("score", 1.0), b.get("score", 1.0)) * strength, 3),
                                    "source": p["source"], "passage": p["id"], "quote": sent[:300],
                                    "fallback": False})
        return out


class HybridExtractor:
    """``primary`` on everything; ``secondary`` only on passages the primary left empty."""

    def __init__(self, primary: Extractor, secondary: Extractor) -> None:
        self.primary, self.secondary = primary, secondary
        self.name = f"{primary.name}+{secondary.name}"

    def extract_batch(self, batch: dict[int, dict]) -> list[dict]:
        got = self.primary.extract_batch(batch)
        have = {x["passage"] for x in got}
        rest = {n: p for n, p in batch.items() if p["id"] not in have}
        return got + (self.secondary.extract_batch({i + 1: p for i, p in enumerate(rest.values())}) if rest else [])


def load_gliner(model: str | None = None) -> Callable[[str, list[str]], list[dict]]:
    """A predictor backed by GLiNER. ``model`` is a Hugging Face id or a local folder (your own fine-tune)."""
    try:
        from gliner import GLiNER
    except ImportError as exc:
        raise ExtractorUnavailable("Install GLiNER to use the local entity model: pip install gliner") from exc
    name = model or os.environ.get("KF_NER_MODEL") or DEFAULT_NER_MODEL
    net = GLiNER.from_pretrained(name)
    return lambda text, labels: net.predict_entities(text, labels, threshold=0.3)


def _from_entry_points() -> dict[str, Callable]:
    try:
        return {ep.name: ep for ep in metadata.entry_points(group=ENTRY_POINT_GROUP)}
    except Exception:  # noqa: BLE001
        return {}


def available() -> list[str]:
    return sorted({"pattern", "llm", "ner", "hybrid", "auto", *_from_entry_points()})


def build(name: str, *, generate: Callable[[str], str] | None = None, predictor=None,
          model: str | None = None) -> Extractor:
    """Create an extractor by name. ``auto`` = local NER when installed, else the model, else patterns."""
    name = (name or "auto").lower()
    if name == "pattern":
        return PatternExtractor()
    if name == "llm":
        if generate is None:
            raise ExtractorUnavailable("The llm extractor needs a configured model.")
        return LLMExtractor(generate)
    if name == "ner":
        return NERExtractor(predictor or load_gliner(model))
    if name == "hybrid":
        return HybridExtractor(NERExtractor(predictor or load_gliner(model)), LLMExtractor(generate) if generate
                               else PatternExtractor())
    if name == "auto":
        try:
            return build("hybrid", generate=generate, predictor=predictor, model=model)
        except ExtractorUnavailable:
            return LLMExtractor(generate) if generate else PatternExtractor()
    ep = _from_entry_points().get(name)
    if ep is None:
        raise ExtractorUnavailable(f"Unknown extractor '{name}'. Available: {', '.join(available())}.")
    return ep.load()(generate=generate, predictor=predictor, model=model)


def run(passages: list[dict], extractor: Extractor) -> tuple[list[dict], dict]:
    """Extract from ``passages`` batch by batch. Returns (quads, stats)."""
    out: list[dict] = []
    empty = 0
    for batch in q.batches(passages):
        got = extractor.extract_batch(batch)
        have = {x["passage"] for x in got}
        empty += sum(1 for p in batch.values() if p["id"] not in have)
        out.extend(got)
    return out, {"extractor": extractor.name, "passages": len(passages), "quads": len(out),
                 "empty_passages": empty}


__all__ = ["Extractor", "ExtractorUnavailable", "HybridExtractor", "LLMExtractor", "NERExtractor", "PatternExtractor",
           "available", "build", "load_gliner", "predicate_between", "run", "ENTITY_TYPES"]
