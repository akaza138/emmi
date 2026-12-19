"""Connects the Colab notebook's trained networks to Emmi.

Put the notebook's files in `models/` (or point EMMI_CHECKPOINT_DIR elsewhere). For each
network Emmi uses the ONNX file if onnxruntime is installed, else the PyTorch checkpoint:

    char_cnn.onnx | char_cnn.pt          -> single glyphs (digits + letters)        Phase 2
    crnn.onnx     | crnn.pt              -> Notes uploads (page -> text)             Phase 3
    formula_encoder.onnx + formula_decoder.onnx + formula_vocab.json
                  | formula_model.pt     -> Draw-pad formulas + Math uploads (LaTeX) Phase 4

Make the ONNX files with `python -m app.ml.notebook_nets` (needs torch) or the notebook's
Phase 6 cell. Each network is optional; whatever is missing stays on Emmi's built-in MLP.

EMMI_CRNN_MODE=lines   if your CRNN was trained on IAM lines (default: words)
EMMI_FORMULA_BEAM=1    greedy decoding, fastest on a free-tier CPU (default: 3)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from app.config import BASE_DIR
from app.ml.adapter import BuiltinModelAdapter, EmmiModelAdapter
from app.ml.digit_mlp import decode_data_url_image, load_upload_visual

logger = logging.getLogger(__name__)

CHECKPOINT_DIR = Path(os.environ.get("EMMI_CHECKPOINT_DIR", str(BASE_DIR / "models")))
CHAR_CKPT = CHECKPOINT_DIR / "char_cnn.pt"
CRNN_CKPT = CHECKPOINT_DIR / "crnn.pt"
FORMULA_CKPT = CHECKPOINT_DIR / "formula_model.pt"
CHAR_ONNX = CHECKPOINT_DIR / "char_cnn.onnx"
CRNN_ONNX = CHECKPOINT_DIR / "crnn.onnx"
FORMULA_ONNX = CHECKPOINT_DIR / "formula_decoder.onnx"  # + formula_encoder.onnx, formula_vocab.json


def _backend(onnx_path: Path, pt_path: Path):
    """Pick the module that will load this network: nb_onnx, notebook_nets (torch), or None."""
    if onnx_path.exists():
        try:
            from app.ml import nb_onnx
            return nb_onnx, onnx_path
        except ImportError:
            pass
    if pt_path.exists():
        try:
            from app.ml import notebook_nets
            return notebook_nets, pt_path
        except ImportError:
            pass
    return None, None


class CustomEmmiModel(EmmiModelAdapter):
    name = "Emmi + notebook networks"
    is_custom = True

    def __init__(self) -> None:
        self._fallback = BuiltinModelAdapter()
        self.char = self.lines = self.formula = None
        self.load_errors: dict[str, str] = {}
        self.backends: dict[str, str] = {}
        beam = int(os.environ.get("EMMI_FORMULA_BEAM", "3"))
        by_words = os.environ.get("EMMI_CRNN_MODE", "words").lower() != "lines"

        def _load(key: str, onnx_path: Path, pt_path: Path, loader):
            mod, path = _backend(onnx_path, pt_path)
            if mod is None:
                return None
            try:
                obj = loader(mod, path)
                self.backends[key] = "onnx" if path.suffix == ".onnx" else "torch"
                return obj
            except Exception as exc:  # a bad file should not take the whole server down
                self.load_errors[path.name] = str(exc)
                logger.warning("Could not load %s: %s", path.name, exc)
                return None

        self.char = _load("char_cnn", CHAR_ONNX, CHAR_CKPT, lambda m, p: m.load_char(p))
        self.lines = _load("crnn", CRNN_ONNX, CRNN_CKPT, lambda m, p: m.load_crnn(p, by_words=by_words))
        self.formula = _load(
            "formula", FORMULA_ONNX, FORMULA_CKPT,
            lambda m, p: m.load_formula(p.parent if p.suffix == ".onnx" else p, beam=beam),
        )

        if not (self.char or self.lines or self.formula):
            # Raising makes get_model_adapter() fall back to the built-in adapter.
            raise RuntimeError(f"no notebook models loaded from {CHECKPOINT_DIR}: {self.load_errors or 'none found'}")

        parts = []
        if self.char:
            parts.append("CharCNN (glyphs)")
        if self.lines:
            parts.append("CRNN + CTC (notes)")
        if self.formula:
            parts.append("Im2LaTeX Transformer (formulas)")
        self.description = (
            "Your notebook's networks: " + ", ".join(parts) + ". "
            "Math symbols, diagrams and anything not covered fall back to Emmi's built-in 784→192→60 MLP."
        )
        logger.info("Notebook models loaded: %s", ", ".join(parts))

    # ------------------------------------------------------------------ info
    def model_info(self) -> dict[str, Any]:
        base = self._fallback.model_info()
        meta = dict(base.get("digit_model") or {})
        if self.char:
            meta = {"name": "CharCNN (EMNIST balanced)", "architecture": "CNN 32-32-64-64-128 → 128 → 47"}
        return {
            "adapter_name": self.name,
            "is_custom": True,
            "description": self.description,
            "supported_modes": ["notes", "math", "diagram", "formula", "glyph"],
            "labels": self.char.labels if self.char else base.get("labels"),
            "digit_model": meta,
            "notebook_models": {
                "char_cnn": bool(self.char),
                "crnn": bool(self.lines),
                "formula": bool(self.formula),
                "checkpoint_dir": str(CHECKPOINT_DIR),
                "backends": self.backends,
                "load_errors": self.load_errors,
            },
        }

    # ---------------------------------------------------------------- glyphs
    def predict_digit(self, pixels_784: list[float], scope: str = "auto") -> dict[str, Any]:
        # EMNIST has no math symbols, so the symbol scope stays on the built-in MLP.
        if self.char and scope in ("auto", "digit", "alphabet"):
            return self.char.predict(pixels_784, scope=scope)
        return self._fallback.predict_digit(pixels_784, scope=scope)

    # -------------------------------------------------------------- formulas
    def predict_formula(
        self,
        image_data_url: str,
        scope: str = "formula",
        strokes: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        # The built-in pass still gives the per-symbol boxes the network view needs.
        result = self._fallback.predict_formula(image_data_url, scope=scope, strokes=strokes)
        result["model_name"] = self.name
        result["is_custom_model"] = True
        # The pad treats 0-1 symbols as a single glyph (browser MLP), so only read 2+ as a formula.
        if self.formula and scope in ("auto", "formula", "math") and len(result.get("symbols") or []) >= 2:
            latex, conf = self.formula.read(decode_data_url_image(image_data_url))
            if latex:
                result["latex"] = latex
                result["expression"] = latex
                result["confidence"] = round(conf, 4)
                result["note"] = (
                    f"Im2LaTeX read the whole formula; the {len(result['symbols'])} boxes below are "
                    "the built-in per-symbol view."
                )
        return result

    # --------------------------------------------------------------- uploads
    def analyze_upload(
        self,
        file_bytes: bytes,
        filename: str,
        content_type: str,
        mode: str = "auto",
    ) -> dict[str, Any]:
        result = self._fallback.analyze_upload(file_bytes, filename, content_type, mode)
        result["model_name"] = self.name
        result["is_custom_model"] = True

        img, pdf_text = load_upload_visual(file_bytes, content_type, filename)
        if img is None or pdf_text:  # a PDF with real text: the embedded text beats OCR
            return result

        kind = result.get("mode")
        if kind == "notes" and self.lines:
            text, info = self.lines.read_page(img)
            if text.strip():
                result["extracted_text"] = text
                result["summary"] = (
                    f"Read {info['lines']} line(s) with the CRNN + CTC network "
                    f"(deskewed {info['deskew_angle']}°)."
                )
        elif kind == "math" and self.formula:
            latex, conf = self.formula.read(img)
            if latex:
                result["extracted_text"] = f"LaTeX: {latex}"
                result["summary"] = f"Im2LaTeX read the formula ({conf * 100:.0f}% mean token confidence)."
        elif kind == "glyph" and self.char and result.get("segments"):
            seg = result["segments"][0]
            if seg.get("preview_28x28") and seg.get("category") != "symbol":
                pred = self.char.predict(seg["preview_28x28"])
                seg.update(label=pred["label"], category=pred["category"],
                           confidence=round(pred["confidence"], 4), top3=pred["top3"])
                result["extracted_text"] = pred["label"]
                result["summary"] = (
                    f"CharCNN: '{pred['label']}' ({pred['confidence'] * 100:.1f}% confidence)."
                )
        return result
