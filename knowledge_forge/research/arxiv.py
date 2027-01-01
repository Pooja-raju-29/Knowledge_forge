"""arXiv as a source: search papers, pull their metadata and abstracts into the knowledge base.

Uses the public arXiv API through the app's guarded fetcher (public hosts only, size-capped, redirects
re-checked). arXiv asks clients to make at most one request every three seconds, so calls are spaced.
Only the abstract and metadata are stored. Papers are preprints, so they get a modest reliability prior.
"""
from __future__ import annotations

import re
import threading
import time
import xml.etree.ElementTree as ET
from urllib.parse import urlencode

from knowledge_forge import studio
from knowledge_forge.errors import IngestionError, ValidationError
from knowledge_forge.ingestion import fetch_url

API = "https://export.arxiv.org/api/query"
_NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
_ID = re.compile(r"^(?:\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?$")
_XML_TYPES = ("application/atom+xml", "application/xml", "text/xml")
MIN_INTERVAL = 3.0
_gate = threading.Lock()
_last = [0.0]


def clean_id(raw: str) -> str:
    """Accept ``2401.01234``, ``arXiv:2401.01234v2`` or an abs/pdf URL; return the bare id or raise."""
    s = (raw or "").strip()
    s = re.sub(r"^https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/", "", s, flags=re.I)
    s = re.sub(r"^arxiv:", "", s, flags=re.I)
    s = re.sub(r"\.pdf$", "", s)
    if not _ID.match(s):
        raise ValidationError(f"'{studio.text_field(raw, 40)}' is not an arXiv id.")
    return s


def _fetch(url: str) -> bytes:
    with _gate:
        wait = MIN_INTERVAL - (time.monotonic() - _last[0])
        if wait > 0:
            time.sleep(wait)
        r = fetch_url(url, allowed_types=_XML_TYPES, max_bytes=2_000_000, accept="application/atom+xml")
        _last[0] = time.monotonic()
    if not r["body"]:
        raise IngestionError(r["error"] or "arXiv did not respond.")
    return r["body"]


def parse(body: bytes) -> list[dict]:
    if b"<!DOCTYPE" in body[:2000].upper() or b"<!ENTITY" in body.upper():
        raise IngestionError("arXiv returned an unexpected document.")
    try:
        root = ET.fromstring(body)  # noqa: S314 - DTDs rejected above
    except ET.ParseError as exc:
        raise IngestionError("arXiv returned something unreadable.") from exc
    papers = []
    for e in root.findall("a:entry", _NS):
        url = (e.findtext("a:id", "", _NS) or "").strip()
        if "/abs/" not in url:
            continue  # an error entry
        pid = url.split("/abs/")[-1]
        pdf = next((link.get("href") for link in e.findall("a:link", _NS) if link.get("title") == "pdf"), "")
        papers.append({
            "id": re.sub(r"v\d+$", "", pid), "version": pid,
            "title": " ".join((e.findtext("a:title", "", _NS) or "").split()),
            "authors": [" ".join((a.findtext("a:name", "", _NS) or "").split()) for a in e.findall("a:author", _NS)],
            "abstract": " ".join((e.findtext("a:summary", "", _NS) or "").split()),
            "published": (e.findtext("a:published", "", _NS) or "")[:10],
            "categories": [c.get("term") for c in e.findall("a:category", _NS) if c.get("term")],
            "pdf_url": pdf, "url": f"https://arxiv.org/abs/{pid}",
        })
    return papers


def search(query: str, max_results: int = 10, sort: str = "relevance", start: int = 0) -> list[dict]:
    query = " ".join((query or "").split())[:300]
    if len(query) < 2:
        raise ValidationError("Enter something to search for.")
    order = {"relevance": "relevance", "newest": "submittedDate"}.get(sort, "relevance")
    qs = urlencode({"search_query": query if ":" in query else f"all:{query}", "start": max(0, int(start)),
                    "max_results": max(1, min(int(max_results), 25)), "sortBy": order, "sortOrder": "descending"})
    return parse(_fetch(f"{API}?{qs}"))


def harvest_topic(query: str, max_papers: int = 50, sort: str = "relevance") -> list[dict]:
    """Paginate arXiv to collect up to ``max_papers`` unique papers for a research topic."""
    target = max(1, min(int(max_papers), 100))
    seen: set[str] = set()
    collected: list[dict] = []
    start = 0
    while len(collected) < target:
        batch_size = min(25, target - len(collected))
        batch = search(query, max_results=batch_size, sort=sort, start=start)
        if not batch:
            break
        for p in batch:
            if p["id"] not in seen:
                seen.add(p["id"])
                collected.append(p)
        if len(batch) < batch_size:
            break
        start += len(batch)
    return collected[:target]


def _reconstruct_abstract(inv: dict | None) -> str:
    if not isinstance(inv, dict) or not inv:
        return ""
    words: dict[int, str] = {}
    for token, positions in inv.items():
        if isinstance(positions, list):
            for pos in positions:
                if isinstance(pos, int):
                    words[pos] = token
    return " ".join(words[i] for i in sorted(words))


def search_openalex(query: str, max_results: int = 25) -> list[dict]:
    """Query the public OpenAlex API for peer-reviewed papers with citation counts and abstracts."""
    import json

    query = " ".join((query or "").split())[:300]
    if len(query) < 2:
        raise ValidationError("Enter something to search for.")
    qs = urlencode({"search": query, "per-page": max(1, min(int(max_results), 50)), "sort": "cited_by_count:desc"})
    r = fetch_url(
        f"https://api.openalex.org/works?{qs}",
        allowed_types=("application/json",),
        max_bytes=2_000_000,
        accept="application/json",
    )
    if not r["body"]:
        raise IngestionError(r["error"] or "OpenAlex did not respond.")
    data = json.loads(r["body"].decode("utf-8", errors="replace"))
    papers = []
    for w in data.get("results") or []:
        abstract = _reconstruct_abstract(w.get("abstract_inverted_index"))
        if not abstract:
            continue
        authors = [
            ((a.get("author") or {}).get("display_name") or "").strip()
            for a in (w.get("authorships") or [])[:8]
        ]
        venue = (((w.get("primary_location") or {}).get("source") or {}).get("display_name") or "").strip()
        oid = (w.get("id") or "").rsplit("/", 1)[-1]
        papers.append(
            {
                "id": f"openalex:{oid}",
                "title": " ".join((w.get("title") or "").split()),
                "authors": [a for a in authors if a],
                "abstract": abstract,
                "published": str(w.get("publication_year") or ""),
                "categories": [venue] if venue else [],
                "cited_by_count": int(w.get("cited_by_count") or 0),
                "url": w.get("doi") or w.get("id") or "",
            }
        )
    return papers


def lookup(ids: list[str]) -> list[dict]:
    clean = [clean_id(i) for i in ids][:25]
    if not clean:
        raise ValidationError("Give at least one arXiv id.")
    return parse(_fetch(f"{API}?{urlencode({'id_list': ','.join(clean), 'max_results': len(clean)})}"))


def add_to_kb(kb, papers: list[dict]) -> list[dict]:
    """Store each paper's metadata and abstract as source ``arxiv:<id>``."""
    from knowledge_forge.crawler import store_text  # local import: crawler pulls in the heavy ingestion stack

    out = []
    for p in papers:
        if not p["abstract"]:
            continue
        text = (f"{p['title']}. By {', '.join(p['authors'][:8])}. Published {p['published']}. "
                f"Categories: {', '.join(p['categories'][:4])}. Abstract: {p['abstract']}")
        res = store_text(kb, text, f"arxiv:{p['id']}", "arxiv", {"title": p["title"], "url": p["url"]})
        out.append({"id": p["id"], "title": p["title"], "chunks": res["added"]})
    return out
