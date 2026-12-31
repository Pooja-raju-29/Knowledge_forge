"""Offline tests for M1 section-aware parsing, abbreviations, and self-reference resolution."""
from __future__ import annotations

from knowledge_forge.research import parser


def test_parse_sections_offsets_and_flags() -> None:
    doc = (
        "# 1 Introduction\n"
        "Self-attention connects all positions.\n\n"
        "## 2 Results\n"
        "| Model | BLEU |\n"
        "| --- | --- |\n"
        "| Transformer | 28.4 |\n\n"
        "$$E = mc^2$$\n"
    )
    secs = parser.parse_sections(doc)
    assert len(secs) == 2
    assert secs[0]["heading"] == "1 Introduction"
    assert secs[0]["has_table"] is False
    assert secs[1]["heading"] == "2 Results"
    assert secs[1]["has_table"] is True
    assert secs[1]["has_equation"] is True
    assert secs[0]["char_start"] < secs[0]["char_end"] <= secs[1]["char_start"] < secs[1]["char_end"]


def test_extract_abbreviations() -> None:
    text = (
        "We study Graph Neural Network (GNN) architectures and Low-Rank Adaptation (LoRA). "
        "Earlier, FAVOR+ (Fast Attention Via positive Orthogonal Random features) was proposed."
    )
    abbrs = parser.extract_abbreviations(text)
    assert abbrs["GNN"] == "Graph Neural Network"
    assert abbrs["LoRA"] == "Low-Rank Adaptation"
    assert abbrs["FAVOR+"] == "Fast Attention Via positive Orthogonal Random features"


def test_self_reference_and_speaker() -> None:
    s1 = "Our method achieves 28.4 BLEU on WMT 2014."
    s2 = "Vaswani et al. showed that self-attention replaces recurrence [1]."
    assert parser.resolve_self_references(s1, "Transformer") == "Transformer achieves 28.4 BLEU on WMT 2014."
    assert parser.speaker_attribution(s1) == "self_paper"
    assert parser.speaker_attribution(s2) == "cited_paper"
