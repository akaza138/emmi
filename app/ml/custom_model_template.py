"""Template for plugging your own neural network into Emmi.

Copy this file to `app/ml/custom_model.py` and customize `CustomEmmiModel`.
Emmi automatically detects `CustomEmmiModel` at startup and routes:
- `/api/model/predict` (single glyph: digits, alphabets, math symbols)
- `/api/model/predict-formula` (multi-character handwritten formulas / words on Draw pad)
- `/api/upload/analyze` (uploaded Notes, Math formulas, and Diagrams)
"""

from __future__ import annotations

from typing import Any

from app.ml.adapter import BuiltinModelAdapter, EmmiModelAdapter


class CustomEmmiModel(EmmiModelAdapter):
    """Example custom neural network adapter supporting digits, alphabets, symbols & formulas."""

    name = "My Custom Neural Network"
    description = "User-connected neural network for Digits, Alphabets, Math Symbols, Formulas & Diagrams."
    is_custom = True

    def __init__(self) -> None:
        # Load your PyTorch / ONNX / TensorFlow checkpoint here once at startup.
        self._fallback = BuiltinModelAdapter()

    def model_info(self) -> dict[str, Any]:
        return {
            "adapter_name": self.name,
            "is_custom": self.is_custom,
            "description": self.description,
            "supported_modes": ["notes", "math", "diagram", "formula", "glyph"],
            "labels": self._fallback.mlp.labels,
            "digit_model": self._fallback.mlp.meta,
        }

    def predict_digit(self, pixels_784: list[float], scope: str = "auto") -> dict[str, Any]:
        # Replace with your own single-glyph forward pass (digits, letters, symbols):
        return self._fallback.predict_digit(pixels_784, scope=scope)

    def predict_formula(
        self,
        image_data_url: str,
        scope: str = "formula",
        strokes: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        # Replace with your own sequence / LaTeX / OCR formula model (e.g. TrOCR, Pix2Tex, CRNN):
        result = self._fallback.predict_formula(image_data_url, scope=scope, strokes=strokes)
        result["model_name"] = self.name
        result["is_custom_model"] = True
        return result

    def analyze_upload(
        self,
        file_bytes: bytes,
        filename: str,
        content_type: str,
        mode: str = "auto",
    ) -> dict[str, Any]:
        # Replace with your own auto-identifying Notes / Math / Diagram model inference:
        result = self._fallback.analyze_upload(file_bytes, filename, content_type, mode)
        result["model_name"] = self.name
        result["is_custom_model"] = True
        return result
