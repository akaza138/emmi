"""Pluggable model adapter interface for Emmi.

Supports single-glyph classification (digits, alphabets, math symbols),
multi-character math/expression decoding on the Draw pad, and full-page
Upload analysis (Notes, Math formulas, Diagrams).
"""

from __future__ import annotations

import importlib
import logging
import os
from abc import ABC, abstractmethod
from typing import Any

from app.ml.digit_mlp import (
    GlyphMLP,
    decode_data_url_image,
    detect_upload_kind,
    extract_image_components,
    format_expression,
    image_to_preview_data_url,
    load_upload_visual,
    segment_strokes,
)

logger = logging.getLogger(__name__)


class EmmiModelAdapter(ABC):
    """Contract between Emmi's API routes and any recognition model."""

    name: str = "Emmi Model"
    description: str = "Base Emmi model adapter"
    is_custom: bool = False

    @abstractmethod
    def model_info(self) -> dict[str, Any]:
        """Return metadata displayed on the How It Works & Upload views."""

    @abstractmethod
    def predict_digit(self, pixels_784: list[float], scope: str = "auto") -> dict[str, Any]:
        """Predict a single 28x28 normalized glyph vector (digits, letters, or symbols)."""

    @abstractmethod
    def predict_formula(
        self,
        image_data_url: str,
        scope: str = "formula",
        strokes: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Recognize a multi-character handwritten formula or expression from canvas image/strokes."""

    @abstractmethod
    def analyze_upload(
        self,
        file_bytes: bytes,
        filename: str,
        content_type: str,
        mode: str,
    ) -> dict[str, Any]:
        """Analyze an uploaded image or PDF under `notes`, `math`, or `diagram` mode."""


class BuiltinModelAdapter(EmmiModelAdapter):
    """Built-in baseline using Emmi's trained 60-class MLP + component segmentation."""

    name = "Emmi Multi-Glyph Baseline (784->192->60 MLP)"
    description = (
        "Recognizes Digits (0-9), Alphabets (A-Z, a-t), Math Symbols (+ - × ÷ = ( ) < > √ π ∑ ∫), "
        "and segmented expressions. Connect your own neural network in app/ml/custom_model.py "
        "for end-to-end LaTeX formulas, full-word notes, and diagrams."
    )
    is_custom = False

    def __init__(self) -> None:
        self.mlp = GlyphMLP()

    def model_info(self) -> dict[str, Any]:
        meta = dict(self.mlp.meta)
        return {
            "adapter_name": self.name,
            "is_custom": self.is_custom,
            "description": self.description,
            "supported_modes": ["notes", "math", "diagram", "formula", "glyph"],
            "labels": self.mlp.labels,
            "digit_model": meta,
            "integration_hint": "Create app/ml/custom_model.py with CustomEmmiModel(EmmiModelAdapter) to plug in your own model.",
        }

    def predict_digit(self, pixels_784: list[float], scope: str = "auto") -> dict[str, Any]:
        return self.mlp.predict(pixels_784, scope=scope)

    def predict_formula(
        self,
        image_data_url: str,
        scope: str = "formula",
        strokes: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        pred_scope = scope if scope in ("digit", "alphabet", "symbol") else "auto"
        if strokes:
            segments = segment_strokes(strokes, self.mlp, max_items=32, scope=pred_scope)
            img_size = [560, 560]
        else:
            img = decode_data_url_image(image_data_url)
            segments = extract_image_components(img, self.mlp, max_items=32, scope=pred_scope)
            img_size = list(img.size)
        tokens = [s["label"] for s in segments]
        expr, latex = format_expression(tokens, segments)
        avg_conf = (
            round(sum(s["confidence"] for s in segments) / len(segments), 4)
            if segments
            else 0.0
        )
        return {
            "expression": expr,
            "latex": latex,
            "model_name": self.name,
            "is_custom_model": self.is_custom,
            "confidence": avg_conf,
            "symbols": segments,
            "image_size": img_size,
            "note": (
                f"Found {len(segments)} character(s) one at a time."
                if segments
                else "Draw a glyph or expression on the pad."
            ),
        }

    def analyze_upload(
        self,
        file_bytes: bytes,
        filename: str,
        content_type: str,
        mode: str = "auto",
    ) -> dict[str, Any]:
        img, pdf_text = load_upload_visual(file_bytes, content_type, filename)
        preview_url = image_to_preview_data_url(img) if img is not None else None
        segments = extract_image_components(img, self.mlp) if img is not None else []
        detected_mode = detect_upload_kind(img, pdf_text, segments) if mode == "auto" else mode
        tokens = [seg["label"] for seg in segments]
        expr, latex = format_expression(tokens, segments)

        if detected_mode == "math":
            if pdf_text and not segments:
                extracted = pdf_text
            elif segments:
                extracted = f"Expression: {expr}\nLaTeX: {latex}"
            else:
                extracted = "No isolated symbols detected."
            summary = (
                f"Auto-detected Math formula ({len(segments)} symbol(s))"
                + (f": {expr}" if expr else ".")
                + " Connect your custom math/LaTeX neural network in app/ml/custom_model.py for 2D layout & fractions."
            )
        elif detected_mode == "diagram":
            summary = (
                f"Auto-detected Diagram ({len(segments)} connected component(s))."
                " Bounding boxes and character guesses are extracted for your diagram model."
            )
            extracted = (
                pdf_text
                if pdf_text
                else (
                    "\n".join(
                        f"Region #{s['index']}: box={s['bbox']} · match='{s['label']}' ({s['confidence']*100:.1f}%)"
                        for s in segments
                    )
                    or "No foreground components detected."
                )
            )
        elif detected_mode == "glyph":
            top = segments[0]
            extracted = top["label"]
            summary = (
                f"Auto-detected single {top.get('category', 'glyph')}: '{top['label']}' "
                f"({top['confidence']*100:.1f}% confidence)."
            )
        else:  # notes
            seq = "".join(tokens)
            if pdf_text:
                extracted = pdf_text
                summary = (
                    f"Auto-detected Notes/Document ({len(pdf_text)} chars extracted) with "
                    f"{len(segments)} visual region(s) on page 1."
                )
            elif segments:
                extracted = seq
                summary = (
                    f"Auto-detected Notes ({len(segments)} character(s)): {seq}. "
                    "Connect your custom handwriting sequence model for cursive/word notes."
                )
            else:
                extracted = "No legible ink regions found in this file."
                summary = "Upload processed, but no high-contrast ink strokes or text regions were detected."

        return {
            "filename": filename,
            "content_type": content_type,
            "mode": detected_mode,
            "model_name": self.name,
            "is_custom_model": self.is_custom,
            "summary": summary,
            "extracted_text": extracted,
            "segments": segments,
            "preview_data_url": preview_url,
        }


_CACHED_ADAPTER: EmmiModelAdapter | None = None


def get_model_adapter(force_reload: bool = False) -> EmmiModelAdapter:
    """Load user's CustomEmmiModel if present, otherwise return BuiltinModelAdapter."""
    global _CACHED_ADAPTER
    if _CACHED_ADAPTER is not None and not force_reload:
        return _CACHED_ADAPTER

    module_name = os.environ.get("EMMI_MODEL_MODULE", "app.ml.custom_model")
    try:
        mod = importlib.import_module(module_name)
        cls = getattr(mod, "CustomEmmiModel", None)
        if cls is not None and issubclass(cls, EmmiModelAdapter):
            adapter = cls()
            _CACHED_ADAPTER = adapter
            logger.info("Loaded custom Emmi model adapter: %s", adapter.name)
            return adapter
    except ModuleNotFoundError:
        pass
    except Exception as exc:
        logger.warning("Failed loading custom model from %s (%s); falling back to built-in.", module_name, exc)

    _CACHED_ADAPTER = BuiltinModelAdapter()
    return _CACHED_ADAPTER
