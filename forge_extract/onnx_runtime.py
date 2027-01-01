"""CPU-only ONNX Runtime wrapper for forge-extract (no PyTorch runtime required)."""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_LABELS = ("Task", "Method", "Dataset", "Metric", "Concept", "Definition", "Theorem", "Quantity")


class WeightsNotFoundError(FileNotFoundError):
    """Raised when local ONNX weights are not present (weights are never downloaded without consent)."""


class ForgeExtractor:
    """Compact ONNX Runtime CPU extractor (GLiNER-Relex / GLiNER2 multi-head format)."""

    def __init__(self, model_dir: str | Path | None = None, labels: tuple[str, ...] = DEFAULT_LABELS) -> None:
        default_dir = os.environ.get("FORGE_EXTRACT_DIR", "models/forge-extract")
        self.model_dir = Path(model_dir) if model_dir else Path(default_dir)
        self.labels = list(labels)
        self._session = None

    def is_ready(self) -> bool:
        """Return True when local ONNX int8 weights exist on disk."""
        return (self.model_dir / "encoder.int8.onnx").is_file()

    def load(self) -> None:
        """Load the ONNX Runtime CPU session (never downloads weights automatically)."""
        onnx_path = self.model_dir / "encoder.int8.onnx"
        if not onnx_path.is_file():
            raise WeightsNotFoundError(
                f"ONNX weights not found at '{onnx_path}'. "
                "See forge_extract/TRAIN_RECIPE.md to train or download weights explicitly."
            )
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])

    def predict_entities(self, text: str, labels: list[str] | None = None) -> list[dict]:
        """Predict entity spans in GLiNER's ``[{text, label, start, end, score}]`` shape."""
        if self._session is None:
            self.load()
        # Inference wiring is completed once trained ONNX tokenizer/heads are exported (see TRAIN_RECIPE.md).
        return []
