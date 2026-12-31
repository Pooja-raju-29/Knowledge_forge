"""Graph bundles: a research graph as one portable, diffable file you can publish, fork and merge.

A bundle holds the extracted quads with their provenance (source, passage, short quote) and the source
list. It does **not** hold source text, so publishing one does not republish the documents it came from.
Importing is idempotent: the same bundle imported twice adds nothing the second time.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
from datetime import datetime, timezone

from knowledge_forge import __version__, studio
from knowledge_forge.errors import ValidationError
from knowledge_forge.research import quads as quads_mod
from knowledge_forge.research import store

FORMAT = "knowledge-forge-graph"
VERSION = 1
MAX_QUADS = 200_000


def export_bundle(title: str = "", description: str = "", license_: str = "", sources: set[str] | None = None) -> dict:
    qs = store.all_quads(sources)
    stypes = store.source_types()
    used = sorted({q["source"] for q in qs})
    return {
        "format": FORMAT, "version": VERSION,
        "meta": {"title": title[:200], "description": description[:2000], "license": license_[:80],
                 "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "generator": f"knowledge-forge {__version__}"},
        "sources": [{"source": s, "type": stypes.get(s, "text")} for s in used],
        "quads": [{"s": q["s"], "p": q["p"], "o": q["o"], "s_type": q["s_type"], "o_type": q["o_type"],
                   "time": q["time"], "negated": q["negated"], "conf": q["conf"], "source": q["source"],
                   "passage": q["passage"], "quote": q["quote"] or "", "fallback": q["fallback"]} for q in qs],
    }


def dumps(bundle: dict, compress: bool = False) -> bytes:
    raw = json.dumps(bundle, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return gzip.compress(raw) if compress else raw


def loads(raw: bytes, limit: int = 100 * 1024 * 1024) -> dict:
    """Parse a bundle, plain or gzipped, refusing anything that inflates past ``limit`` bytes."""
    if raw[:2] == b"\x1f\x8b":
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
            raw = f.read(limit + 1)
        if len(raw) > limit:
            raise ValidationError("That bundle is too large once unpacked.")
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise ValidationError("That file is not a valid graph bundle.") from exc


def validate_bundle(data) -> tuple[list[dict], dict[str, str], dict]:
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValidationError("That is not a Knowledge Forge graph bundle.")
    if not isinstance(data.get("version"), int) or data["version"] > VERSION:
        raise ValidationError("This bundle was made by a newer version. Update Knowledge Forge to import it.")
    raw = data.get("quads")
    if not isinstance(raw, list) or len(raw) > MAX_QUADS:
        raise ValidationError(f"A bundle needs a list of at most {MAX_QUADS} quads.")
    types = {}
    for s in data.get("sources") or []:
        if isinstance(s, dict) and isinstance(s.get("source"), str):
            types[studio.text_field(s["source"], 300)] = studio.text_field(s.get("type"), 20) or "text"
    clean = []
    for q in raw:
        if not isinstance(q, dict):
            continue
        s, o = studio.text_field(q.get("s"), 120), studio.text_field(q.get("o"), 120)
        p = quads_mod.canonical_predicate(studio.text_field(q.get("p"), 80))
        src, passage = studio.text_field(q.get("source"), 300), studio.text_field(q.get("passage"), 320)
        if len(s) < 2 or not o or not p or not src or not passage:
            continue
        try:
            conf = min(1.0, max(0.05, float(q.get("conf", 0.7))))
        except (TypeError, ValueError):
            conf = 0.7
        clean.append({"s": s, "p": p, "o": o, "s_type": studio.text_field(q.get("s_type"), 20) or "Other",
                      "o_type": studio.text_field(q.get("o_type"), 20) or "Other",
                      "time": quads_mod.norm_time(q.get("time")), "negated": bool(q.get("negated")), "conf": conf,
                      "source": src, "passage": passage, "quote": studio.text_field(q.get("quote"), 300),
                      "fallback": bool(q.get("fallback"))})
    meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    keep = ("title", "description", "license", "created")
    return clean, types, {k: studio.text_field(meta.get(k), 2000) for k in keep}


def import_bundle(data, prefix: str = "") -> dict:
    """Add a bundle's quads to the local store. ``prefix`` namespaces its sources (e.g. ``"alice/"``)."""
    clean, types, meta = validate_bundle(data)
    prefix = prefix[:60]
    bid = hashlib.sha1(json.dumps([meta.get("title"), meta.get("created"), len(clean)]).encode()).hexdigest()[:12]
    by_passage: dict[tuple, list[dict]] = {}
    for q in clean:
        q = {**q, "source": prefix + q["source"], "passage": prefix + q["passage"]}
        by_passage.setdefault((q["source"], q["passage"]), []).append(q)
    known = store.known_hashes()
    rows, quads = [], []
    for (source, passage), qs in by_passage.items():
        h = hashlib.sha1(f"bundle\x00{bid}\x00{source}\x00{passage}".encode()).hexdigest()
        if h in known:
            continue
        rows.append({"hash": h, "source": source, "id": passage, "fallback": any(q["fallback"] for q in qs)})
        quads.extend(qs)
    store.add(rows, quads, {prefix + s: t for s, t in types.items()})
    return {"imported_quads": len(quads), "skipped_quads": len(clean) - len(quads), "title": meta.get("title", ""),
            "license": meta.get("license", "")}
