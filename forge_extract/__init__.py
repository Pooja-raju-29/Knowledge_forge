"""forge-extract: compact CPU-first scientific & educational claim extractor.

Standalone library usage (no KnowledgeForge dependency required):
    from forge_extract import ForgeExtractor
    ext = ForgeExtractor()  # uses ONNX int8 weights if present locally
"""
from __future__ import annotations

from forge_extract.onnx_runtime import DEFAULT_LABELS, ForgeExtractor

__all__ = ["DEFAULT_LABELS", "ForgeExtractor"]
__version__ = "0.1.0"
