# `forge-extract` GPU Training & Selective INT8 ONNX Recipe

> **Note for contributors:** Local CPU-only machines do **not** run training. Contributors with GPUs can run this recipe to produce the `encoder.int8.onnx` weights consumed by `forge_extract`.

## 1. Base Checkpoint & License Check
- Start from a **GLiNER-Relex / GLiNER2** checkpoint (~150M-parameter DeBERTa-v3-small or ModernBERT-base class) with an Apache-2.0 / MIT compatible license.

## 2. Silver-Label Generation & Filtering
- Run a strong teacher model over unlabeled arXiv + OpenStax passages.
- Keep only labels that pass:
  1. Exact span existence in the source passage;
  2. Agreement across two independent teacher passes.

## 3. Gold Fine-Tuning
- Fine-tune jointly on **SciERC**, **SciER**, **SciREX**, **ScienceIE**, and `benchmarks/e2e/gold_v0.jsonl` (expanded) with 4 heads:
  - Entity spans (`Task, Method, Dataset, Metric, Concept, Definition, Theorem, Quantity`)
  - Joint directed relations (`outperforms, evaluates_on, uses, extends, requires, defines, variant_of`)
  - Claim context (`claim_type, negated, hedged, self_vs_cited`)
  - Name embedding projection (for FAISS blocking)

## 4. Selective INT8 ONNX Export
Quantize `MatMul` and `Gemm` layers to INT8 while keeping span-boundary layers in FP32 to prevent trailing boundary drift on hyphenated scientific terms (`BERT-base`, `FlashAttention-2`):

```python
from onnxruntime.quantization import QuantType, quantize_dynamic

quantize_dynamic(
    model_input="models/forge-extract/encoder.onnx",
    model_output="models/forge-extract/encoder.int8.onnx",
    weight_type=QuantType.QInt8,
    op_types_to_quantize=["MatMul", "Gemm"],
)
```

## 5. Benchmark on CPU
Validate against the `pattern`, `gliner_small-v2.1`, Gemma-CPU, and Gemini baselines using:
```bash
python -m benchmarks.e2e.run --extractor forge_extract --corpus benchmarks/e2e/corpus/manifest.json
```
