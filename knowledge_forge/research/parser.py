"""Section-aware parsing, abbreviation pairing, and self-reference resolution (M1).

Preserves document structure (headings, tables, equations, references) with character offsets
for exact provenance, pairs inline abbreviations like ``Graph Neural Network (GNN)``, and
resolves paper self-references (``"our model"``, ``"this paper"``, ``"we"``) to the paper entity.
"""
from __future__ import annotations

import re

_HEADING_MD = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_HEADING_NUM = re.compile(r"^(\d+(?:\.\d+)*\.?)\s+([A-Z][^\n]{1,80})$")
_ABBR_LONG_SHORT = re.compile(
    r"\b([A-Z][A-Za-z0-9\-]*(?:\s+(?:[A-Z][A-Za-z0-9\-]*|of|and|for|via|with|in|the|to|on)){1,8})\s*"
    r"\(([A-Z][A-Za-z0-9\-+]{1,12})\)"
)
_ABBR_SHORT_LONG = re.compile(
    r"\b([A-Z][A-Za-z0-9\-+]{1,12})\s*\(([A-Z][A-Za-z0-9\-]*(?:\s+[A-Za-z0-9\-]+){1,8})\)"
)
_SELF_REF = re.compile(
    r"\b(?:this\s+(?:paper|work|study|article)|our\s+(?:method|model|approach|system|framework|architecture))\b",
    re.I,
)
_CITED = re.compile(r"(?:\b[A-Z][a-z]+\s+et\s+al\.|\[\d+(?:\s*,\s*\d+)*\])")
_EQUATION = re.compile(
    r"(?:\$\$[\s\S]+?\$\$|\\begin\{equation\}|\\\[[\s\S]+?\\\]|"
    r"[∑∫∆≈≤≥∈∉∀∃√∂∇×⊗⊕]|"
    r"^\s*[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?\s*=\s*[^=\n]{3,}\s*\(\d+\)\s*$)",
    re.M,
)
_TABLE_LINE = re.compile(r"^\s*\|.+\|\s*$", re.M)
_NUMBER_RE = re.compile(r"^\s*[-+]?\d+(?:\.\d+)?%?\s*$")


def parse_sections(text: str) -> list[dict]:
    """Split text into sections with exact ``char_start`` / ``char_end`` offsets."""
    if not text:
        return []
    lines = text.splitlines(keepends=True)
    sections: list[dict] = []
    cur_heading = "Introduction"
    cur_level = 1
    cur_start = 0
    buf: list[str] = []
    offset = 0

    def _flush(end_offset: int) -> None:
        body = "".join(buf).strip()
        if not body:
            return
        sections.append(
            {
                "heading": cur_heading,
                "level": cur_level,
                "text": body,
                "char_start": cur_start,
                "char_end": end_offset,
                "has_table": bool(_TABLE_LINE.search(body)),
                "has_equation": bool(_EQUATION.search(body)),
            }
        )

    for line in lines:
        stripped = line.strip()
        m_md = _HEADING_MD.match(stripped)
        m_num = _HEADING_NUM.match(stripped) if not m_md else None
        if m_md or m_num:
            _flush(offset)
            buf.clear()
            cur_start = offset
            if m_md:
                cur_level = len(m_md.group(1))
                cur_heading = m_md.group(2).strip()
            else:
                assert m_num is not None
                cur_level = m_num.group(1).count(".") + 1
                cur_heading = f"{m_num.group(1)} {m_num.group(2)}".strip()
        else:
            buf.append(line)
        offset += len(line)

    _flush(offset)
    if not sections and text.strip():
        sections.append(
            {
                "heading": "Document",
                "level": 1,
                "text": text.strip(),
                "char_start": 0,
                "char_end": len(text),
                "has_table": bool(_TABLE_LINE.search(text)),
                "has_equation": bool(_EQUATION.search(text)),
            }
        )
    return sections


def parse_pdf_sections(data: bytes) -> list[dict]:
    """Extract section-aware text and tables from PDF bytes using PyMuPDF."""
    if not data:
        return []
    import pymupdf

    chunks: list[str] = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            page_text = page.get_text("text") or ""
            tables_md: list[str] = []
            if hasattr(page, "find_tables"):
                try:
                    for tab in page.find_tables():
                        rows = tab.extract() or []
                        if rows:
                            header = " | ".join(str(c or "").replace("\n", " ").strip() for c in rows[0])
                            sep = " | ".join("---" for _ in rows[0])
                            body = "\n".join(
                                "| " + " | ".join(str(c or "").replace("\n", " ").strip() for c in r) + " |"
                                for r in rows[1:]
                            )
                            tables_md.append(f"| {header} |\n| {sep} |\n{body}".strip())
                except Exception:  # noqa: BLE001 - table extraction is best-effort per page
                    pass
            combined = page_text.strip()
            if tables_md:
                combined = f"{combined}\n\n" + "\n\n".join(tables_md)
            if combined:
                chunks.append(combined)
    return parse_sections("\n\n".join(chunks))


def _is_valid_abbr(short: str, long_form: str) -> bool:
    words = [w for w in re.split(r"[\s\-]+", long_form) if w]
    if len(words) < 2 or len(short) < 2:
        return False
    if short[0].upper() != words[0][0].upper():
        return False
    # Every alphanumeric char of the abbreviation should appear in order inside the long form.
    it = iter(long_form.lower())
    return all(c in it for c in short.lower() if c.isalnum())


def _find_long_form(before: str, short: str) -> str | None:
    """Schwartz-Hearst backward matching from ``short`` into preceding ``before`` tokens."""
    words = before.split()
    max_words = min(len(words), min(len(short) + 5, len(short) * 2))
    window = words[-max_words:]
    if len(window) < 2:
        return None
    # Try matching from the earliest plausible start word so we capture the full phrase
    for start in range(len(window)):
        cand = " ".join(window[start:]).strip(" ,;:-")
        cand_words = [w for w in re.split(r"[\s\-]+", cand) if w]
        if len(cand_words) < 2:
            continue
        if short[0].lower() != cand_words[0][0].lower():
            continue
        it = iter(cand.lower())
        if all(c in it for c in short.lower() if c.isalnum()):
            return cand
    return None


def extract_abbreviations(text: str) -> dict[str, str]:
    """Return ``{abbreviation: long_form}`` pairs using the Schwartz-Hearst algorithm."""
    pairs: dict[str, str] = {}
    if not text:
        return pairs
    # 1. Standard: "long form (ABBR)"
    for m in re.finditer(r"\(([A-Za-z][A-Za-z0-9\-+]{1,11})\)", text):
        short = m.group(1).strip()
        if not any(c.isupper() for c in short):
            continue
        before = text[max(0, m.start() - 160):m.start()]
        sentence_start = max(before.rfind("."), before.rfind("\n"), before.rfind(";"))
        if sentence_start != -1:
            before = before[sentence_start + 1:]
        long_form = _find_long_form(before, short)
        if long_form and len(long_form) > len(short):
            pairs.setdefault(short, long_form)
    # 2. Reversed: "ABBR (long form)"
    for m in _ABBR_SHORT_LONG.finditer(text):
        short, long_form = m.group(1).strip(), " ".join(m.group(2).split())
        if _is_valid_abbr(short, long_form):
            pairs.setdefault(short, long_form)
    return pairs


def extract_table_quads(text: str, source: str, passage_id: str) -> list[dict]:
    """Extract structured ``evaluates_on`` / numeric result quads from Markdown tables."""
    out: list[dict] = []
    lines = (text or "").splitlines()
    i = 0
    while i < len(lines) - 2:
        if lines[i].strip().startswith("|") and lines[i + 1].strip().startswith("|") and "---" in lines[i + 1]:
            headers = [h.strip() for h in lines[i].strip().strip("|").split("|")]
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                cells = [c.strip() for c in lines[j].strip().strip("|").split("|")]
                if len(cells) >= 2 and len(headers) >= 2:
                    subj = cells[0]
                    if subj and len(subj) >= 2 and not _NUMBER_RE.match(subj):
                        for col_idx in range(1, min(len(headers), len(cells))):
                            metric = headers[col_idx]
                            val = cells[col_idx]
                            if metric and val and _NUMBER_RE.match(val):
                                out.append(
                                    {
                                        "s": subj[:120],
                                        "p": "evaluates_on",
                                        "o": f"{metric}: {val}"[:120],
                                        "s_type": "Technology",
                                        "o_type": "Concept",
                                        "time": "",
                                        "negated": False,
                                        "conf": 0.72,
                                        "source": source,
                                        "passage": passage_id,
                                        "quote": lines[j].strip()[:300],
                                        "fallback": True,
                                    }
                                )
                j += 1
            i = j
        else:
            i += 1
    return out


def resolve_self_references(text: str, paper_name: str) -> str:
    """Replace phrases like ``our method`` or ``this paper`` with ``paper_name``."""
    if not text or not paper_name:
        return text
    return _SELF_REF.sub(paper_name, text)


_CONTRAST_CUES = re.compile(
    r"\b(?:however|contrary to|contradicts?|refutes?|disputes?|fails? to|unlike|in contrast|challenges?|does not)\b",
    re.I,
)
_SUPPORT_CUES = re.compile(
    r"\b(?:confirms?|corroborates?|consistent with|replicates?|agrees? with|in line with|supports?|validates?)\b",
    re.I,
)


def speaker_attribution(sentence: str) -> str:
    """Classify whether a sentence is attributed to the paper itself or a cited work."""
    return "cited_paper" if _CITED.search(sentence or "") else "self_paper"


def classify_citation_stance(sentence: str) -> str:
    """Scite-style citation stance: ``contrasting``, ``supporting``, ``mentioning``, or ``self_paper``."""
    s = sentence or ""
    if not _CITED.search(s):
        return "self_paper"
    if _CONTRAST_CUES.search(s):
        return "contrasting"
    if _SUPPORT_CUES.search(s):
        return "supporting"
    return "mentioning"
