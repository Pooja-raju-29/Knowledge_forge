"""KnowledgeForge ``knowledge_forge.extractors`` entry-point adapter for ``forge-extract``."""
from __future__ import annotations

from forge_extract.onnx_runtime import ForgeExtractor
from knowledge_forge.research.extractors import ExtractorUnavailable, NERExtractor


def factory(**context):
    """Entry-point factory registered under ``knowledge_forge.extractors``."""
    model_dir = context.get("model")
    ext = ForgeExtractor(model_dir=model_dir)
    if not ext.is_ready():
        raise ExtractorUnavailable(
            f"forge-extract ONNX weights not found in '{ext.model_dir}'. "
            "Weights are never downloaded automatically; see forge_extract/TRAIN_RECIPE.md."
        )
    ext.load()
    return NERExtractor(predictor=ext.predict_entities, labels=ext.labels)
